#include "weights/residency.h"

#include <algorithm>
#include <chrono>
#include <thread>
#include <unordered_set>

#include "weights/memory_budget.h"
#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "weights/accounting.h"
#include "weights/capacity.h"

// Device and RAM capacity: the bytes weights and runtime buffers hold on each device, the bytes a
// request still needs, and the configured budgets. Capacity checks evaluate a snapshot and count
// the same reclaimable bytes reclaim executes.

namespace sd::weights {
    AllocStatus Residency::reserve_device_capacity(const DeviceMemoryRequest& request,
                                                          const std::vector<ggml_tensor*>& required_params,
                                                          const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                                                          const std::vector<ggml_tensor*>& protected_params,
                                                          std::string* device_memory_error) {
        auto* prefetch_buffer = request.prefetch_buffer;
        if (prefetch_buffer != nullptr && !prefetch_buffer->buffer) {
            prefetch_buffer->buffer.reset(sd_backend_try_alloc_buffer_from_cache(prefetch_buffer->type, prefetch_buffer->bytes));
        }
        auto capacity = [&]() {
            trim_buffer_pool(request, required_params);
            return inspect_compute_backend_capacity(request, required_params, DeviceMemoryCheck::Inspect);
        };
        auto initial = capacity();
        if (!initial.valid) {
            return AllocStatus::Failed;
        }
        if (initial.fits()) {
            return AllocStatus::Success;
        }
        // A speculative handoff must not cancel an earlier segment's upload.
        while (!prefetch_buffer && prefetcher_.revoke_device(request.compute_backend)) {
            initial = capacity();
            if (initial.fits())
                return AllocStatus::Success;
        }
        // Weight copies go first: a copy demoted once is cheap to drop later, while compute
        // buffers are reused by every graph.
        const auto candidates = plan_reclaim(request, required_params, preferred_eviction_order, protected_params);
        auto protected_weights = protected_params;
        protected_weights.insert(protected_weights.end(), required_params.begin(), required_params.end());
        const bool track_release = initial.pools.size() == 1 && initial.pools.front().accounted &&
                                   sd_backend_is(request.compute_backend, "Vulkan") &&
                                   ggml_backend_dev_type(initial.pools.front().device) == GGML_BACKEND_DEVICE_TYPE_GPU;
        for (const auto& block : candidates) {
            // Storage blocks are freed through the backend, unlike staging blocks
            // which can hand off their buffer directly. Reclaim the exact allocation
            // before the next capacity check trims the pool.
            const bool reuse = track_release && block.action != ReclaimAction::Drop && prefetch_buffer &&
                               !prefetch_buffer->buffer && prefetch_buffer->bytes == block.bytes;
            if (reuse)
                sd_backend_set_buffer_cache_limit(initial.pools.front().device, block.bytes);
            if (!evict_compute_backend_block(block, prefetch_buffer, &protected_weights)) {
                if (reuse)
                    trim_buffer_pool(request, required_params);
                continue;
            }
            if (reuse && !prefetch_buffer->buffer)
                prefetch_buffer->buffer.reset(sd_backend_try_alloc_buffer_from_cache(prefetch_buffer->type, block.bytes));
            const auto current = capacity();
            if (current.fits(true))
                return AllocStatus::Success;
            // Vulkan heap usage can lag frees by several submissions. Estimate from
            // the pre-eviction snapshot only, so a reported free is never counted twice.
            if (!track_release || !current.fits_budget() || current.pools.size() != 1)
                continue;
            const auto& before = initial.pools.front();
            const auto& after  = current.pools.front();
            if (before.device != after.device || before.resident <= after.resident || !before.total_bytes ||
                before.free_bytes > before.total_bytes || (prefetch_buffer && prefetch_buffer->buffer))
                continue;
            const size_t released = before.resident - after.resident;
            const size_t cached   = after.cached_bytes - std::min(before.cached_bytes, after.cached_bytes);
            const size_t deficit  = current.required_device_bytes - std::min(current.required_device_bytes, initial.available_device_bytes);
            if (cached < released && deficit <= released - cached)
                return AllocStatus::Success;
        }
        if (auto runtime = runtime_memory_.lock();
            runtime && runtime->release_idle_workspaces(request.owner_id, [&] { return capacity().fits(true); })) {
            return AllocStatus::Success;
        }
        auto available = capacity();
        if (available.fits(true)) {
            return AllocStatus::Success;
        }
        // A speculative handoff can still be waiting on the previous segment.
        // Draining the queue here would stall submission of the current segment.
        const bool busy_handoff = prefetch_buffer && prefetch_buffer->last_use;
        if (!busy_handoff && sd_backend_is(request.compute_backend, "Vulkan") && available.fits_budget()) {
            ggml_backend_synchronize(request.compute_backend);
            sd_backend_clear_buffer_cache(request.compute_backend);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
            do {
                available = capacity();
                if (available.fits(true)) {
                    return AllocStatus::Success;
                }
                if (!available.fits_budget()) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            } while (std::chrono::steady_clock::now() < deadline);
        }
        if (request.quiet) {
            return available.valid ? backend_alloc_failure(request.compute_backend) : AllocStatus::Failed;
        }
        available = inspect_compute_backend_capacity(request, required_params, DeviceMemoryCheck::Inspect, !request.recoverable);
        if (!available.valid) {
            return AllocStatus::Failed;
        }
        if (available.fits(true))
            return AllocStatus::Success;
        const bool budget_allows = available.fits_budget();
        const auto device_bytes  = available.available_device_bytes == SIZE_MAX
                                       ? std::string("unknown")
                                       : sd_format("%.2f MB", available.available_device_bytes / (1024.0 * 1024.0));
        const auto budget_bytes  = available.available_budget_bytes == SIZE_MAX
                                       ? std::string("unlimited")
                                       : sd_format("%.2f MB", available.available_budget_bytes / (1024.0 * 1024.0));
        auto message             = sd_format("device memory precheck on %s: need %.2f MB device / %.2f MB budget, available %s device / %s budget",
                                             ggml_backend_name(request.compute_backend),
                                             available.required_device_bytes / (1024.0 * 1024.0),
                                             available.required_budget_bytes / (1024.0 * 1024.0), device_bytes.c_str(), budget_bytes.c_str());
        // Retry before execution, when an in-place LoRA merge has not yet written any weights.
        if (budget_allows && !request.can_retry_with_less_work) {
            LOG_WARN("%s. Continuing with the backend allocation", message.c_str());
            return AllocStatus::Success;
        }
        if (request.recoverable)
            LOG_INFO("%s", message.c_str());
        else
            LOG_WARN("%s", message.c_str());
        if (device_memory_error != nullptr) {
            *device_memory_error = std::move(message);
        }
        return backend_alloc_failure(request.compute_backend);
    }

    void Residency::trim_buffer_pool(const DeviceMemoryRequest& request, const std::vector<ggml_tensor*>& params) const {
        if (request.compute_backend == nullptr || sd_backend_is_cpu(request.compute_backend))
            return;
        const auto capacity = inspect_compute_backend_capacity(request, params, DeviceMemoryCheck::Inspect);
        auto add            = [](size_t a, size_t b) { return b > SIZE_MAX - a ? SIZE_MAX : a + b; };
        for (const auto& pool : capacity.pools) {
            if (!pool.accounted) {
                // An older backend may expose reuse without exposing the retained bytes.
                if (pool.limit > 0)
                    sd_backend_set_buffer_cache_enabled(pool.backend, false);
                continue;
            }
            const size_t in_use = add(pool.resident, request.runtime_resident_bytes);
            const size_t peak   = add(pool.resident, capacity.required_budget_bytes);
            // If trimming alone cannot admit a prefetch, an evicted weight buffer may satisfy it without growing the pool.
            const bool wait_for_eviction = request.prefetch_buffer && !request.prefetch_buffer->buffer && pool.limit > 0 &&
                                           peak > pool.limit && add(in_use, pool.cached_bytes) <= pool.limit;
            size_t cache_limit           = pool.limit == 0 ? SIZE_MAX : pool.limit - std::min(pool.limit, wait_for_eviction ? in_use : peak);
            if (!wait_for_eviction && pool.total_bytes > 0 && pool.free_bytes < capacity.required_device_bytes) {
                const size_t shortfall = capacity.required_device_bytes - pool.free_bytes;
                cache_limit            = std::min(cache_limit, pool.cached_bytes - std::min(pool.cached_bytes, shortfall));
            }
            sd_backend_set_buffer_cache_limit(pool.device, cache_limit);
            if (pool.cached_bytes <= cache_limit)
                continue;
            size_t free_bytes = 0, total_bytes = 0, cached_bytes = 0;
            sd_backend_get_buffer_cache_memory(pool.device, free_bytes, total_bytes, cached_bytes);
            // Virtual CUDA devices may regain only a fraction of the bytes released.
            if (cached_bytes > 0 && free_bytes < capacity.required_device_bytes) {
                sd_backend_set_buffer_cache_limit(pool.device, 0);
                sd_backend_get_buffer_cache_memory(pool.device, free_bytes, total_bytes, cached_bytes);
            }
            LOG_DEBUG("weight residency trimmed the idle buffer pool on %s from %.2f MiB to %.2f MiB",
                      ggml_backend_name(pool.backend), pool.cached_bytes / (1024.0 * 1024.0), cached_bytes / (1024.0 * 1024.0));
        }
    }

    size_t Residency::cached_lora_bytes() const {
        std::unordered_set<ggml_backend_buffer_t> buffers;
        size_t bytes = 0;
        for (const auto& state : store_.tensor_states()) {
            if (state->cached_lora() && buffers.insert(state->cached_lora()->tensor.buffer).second) {
                const auto size = ggml_backend_buffer_get_size(state->cached_lora()->tensor.buffer);
                bytes += std::min(size, SIZE_MAX - bytes);
            }
        }
        return bytes;
    }

    size_t Residency::host_weight_bytes(bool include_prefetch) const {
        size_t bytes    = cached_lora_bytes();
        auto add        = [&](size_t size) { bytes += std::min(size, SIZE_MAX - bytes); };
        auto add_buffer = [&](ggml_backend_buffer_t buffer) {
            if (buffer && ggml_backend_buffer_is_host(buffer))
                add(ggml_backend_buffer_get_size(buffer));
        };
        for (const auto& block : store_.storage_blocks()) {
            add_buffer(block->buffer);
            // Private writable mappings can hold anonymous pages after merging a LoRA.
            if (!block->mmap_tensor_stores.empty() && block->states.front()->resource->writable_mmap_) {
                for (auto* state : block->states)
                    add(ggml_nbytes(state->tensor));
            }
        }
        for (const auto& block : store_.compute_blocks())
            add_buffer(block->buffer);
        if (include_prefetch)
            add(prefetcher_.reservations().committed_host_bytes());
        return bytes;
    }

    bool Residency::fits_host_capacity(size_t pending, bool weight_allocation, size_t pending_device_commit, size_t& available) const {
        const size_t resident     = max_ram_bytes_ ? host_weight_bytes() : 0;
        available                 = weight_allocation && max_ram_bytes_ ? max_ram_bytes_ - std::min(max_ram_bytes_, resident) : SIZE_MAX;
        return prefetcher_.reservations().fits_system(pending, pending_device_commit, available) &&
               (!max_ram_bytes_ || resident <= max_ram_bytes_);
    }

    bool Residency::ensure_host_capacity(size_t pending, const std::vector<TensorState*>& required_states, bool weight_allocation, size_t pending_device_commit, HostCapacityPolicy policy, const PriorityLimit* limit) {
        size_t available    = 0;
        auto fits           = [&] { return fits_host_capacity(pending, weight_allocation, pending_device_commit, available); };
        const bool optional = policy == HostCapacityPolicy::Optional;
        host_memory_error_.clear();
        if (fits_host_capacity_after_prefetch_reclaim(pending, weight_allocation, pending_device_commit, available))
            return true;

        if (!optional) {
            while (prefetcher_.reclaim_queued_host()) {
                if (fits())
                    return true;
            }
        }

        if (!weight_allocation || !max_ram_bytes_ || pending <= max_ram_bytes_) {
            Request request;
            request.tier           = Tier::Host;
            request.priority_limit = limit;
            for (auto* state : required_states)
                request.protected_weights.insert(reinterpret_cast<WeightId>(state));
            while (evict_host_weight_block(request) ||
                   (!optional && evict_idle_resource_ && evict_idle_resource_())) {
                if (fits())
                    return true;
            }
        }
        if (optional) {
            return false;
        }
        const size_t resident            = host_weight_bytes();
        const size_t pending_weights     = weight_allocation ? pending : 0;
        const bool fits_configured_limit = max_ram_bytes_ == 0 ||
                                           (resident <= max_ram_bytes_ && pending_weights <= max_ram_bytes_ - resident);
        if (fits_configured_limit) {
            const auto memory   = available_host_memory();
            const auto raw_free = memory.available_bytes();
            // GGML's scheduler cannot report failure for all of its host allocations.
            if (policy == HostCapacityPolicy::Advisory || raw_free < 0 || static_cast<uint64_t>(raw_free) >= pending) {
                if (pending == 0 && pending_device_commit == 0)
                    return true;
                LOG_WARN(
                    "host memory precheck estimated %zu bytes available for %zu host bytes and %zu pending device commit bytes "
                    "(latest available physical RAM %lld bytes, process commit %lld bytes). Trying allocation",
                    available, pending, pending_device_commit, static_cast<long long>(memory.physical_bytes),
                    static_cast<long long>(memory.commit_bytes));
                return true;
            }
            available = static_cast<size_t>(raw_free);
        }
        const char* reason = policy == HostCapacityPolicy::Required && fits_configured_limit
                                 ? "Insufficient reported host memory for scheduler metadata"
                                 : "Configured host weight limit exceeded";
        host_memory_error_ = std::string(reason) + ". Requested " + std::to_string(pending) +
                             " bytes, " + std::to_string(available) + " bytes available, " +
                             std::to_string(resident) + " bytes resident";
        if (max_ram_bytes_)
            host_memory_error_ += ", max_ram is " + std::to_string(max_ram_bytes_) + " bytes";
        if (pending_device_commit)
            host_memory_error_ += ", pending device commit is " + std::to_string(pending_device_commit) + " bytes";
        if (fits_configured_limit)
            LOG_WARN("%s", host_memory_error_.c_str());
        else
            LOG_ERROR("%s", host_memory_error_.c_str());
        return false;
    }

    bool Residency::set_max_ram(size_t bytes) {
        const auto previous = max_ram_bytes_;
        max_ram_bytes_      = bytes;
        if (ensure_host_capacity(0, {}))
            return true;
        max_ram_bytes_ = previous;
        return false;
    }

    bool Residency::host_memory_available(size_t pending) const {
        size_t available = 0;
        if (fits_host_capacity(pending, false, 0, available))
            return true;
        const auto raw_free = available_host_memory().available_bytes();
        return raw_free < 0 || static_cast<uint64_t>(raw_free) >= pending;
    }

    bool Residency::ensure_host_memory(size_t pending, const std::vector<ggml_tensor*>& protected_params, size_t pending_device_commit, bool require_available) {
        std::vector<TensorState*> states;
        const auto policy = require_available ? HostCapacityPolicy::Required : HostCapacityPolicy::Advisory;
        return resolve(protected_params, states) && ensure_host_capacity(pending, states, false, pending_device_commit, policy);
    }

    size_t Residency::compute_backend_alloc_size(const std::vector<TensorState*>& states,
                                                 bool missing_only,
                                                 ggml_backend_t planned_backend) const {
        size_t total_size = 0;
        std::unordered_set<TensorState*> seen;
        for (TensorState* state : states) {
            if (state == nullptr || state->tensor == nullptr) {
                continue;
            }
            const auto backend = planned_backend ? planned_backend : state->compute_backend;
            if (state->usage_op == GGML_OP_CUSTOM && !sd_backend_is_cpu(backend) && !needs_lora_staging(*state)) {
                continue;
            }
            const bool moving = backend != state->compute_backend;
            if (missing_only && !moving) {
                if (compute_params_resident(*state))
                    continue;
                // Estimation credits a reserved destination. Actual allocations charge their
                // full buffer size, including when another session owns that destination.
                if (state->compute_backend && prefetcher_.reservations().has_device_copy(*state, ggml_backend_get_device(state->compute_backend)))
                    continue;
            }
            if (!seen.insert(state).second || should_ignore(*state) || (state->sources.empty() && is_optional_missing_tensor(state->name))) {
                continue;
            }

            ggml_backend_buffer_type_t buffer_type = nullptr;
            if (moving) {
                buffer_type = ggml_backend_get_default_buffer_type(backend);
            } else if (state->compute_backend == state->params_backend() && !needs_lora_staging(*state) &&
                       state->param_source() == ParamSource::Backend && !state->staged()) {
                buffer_type = params_buffer_type_for(*state);
            } else {
                buffer_type = split_buffer_type_for(*state);
                if (buffer_type == nullptr && state->compute_backend != nullptr) {
                    buffer_type = ggml_backend_get_default_buffer_type(state->compute_backend);
                }
            }
            if (buffer_type == nullptr) {
                continue;
            }
            const size_t alignment   = ggml_backend_buft_get_alignment(buffer_type);
            const size_t tensor_size = ggml_backend_buft_get_alloc_size(buffer_type, state->tensor);
            const size_t alloc_size  = GGML_PAD(tensor_size, alignment);
            if (alloc_size > SIZE_MAX - total_size) {
                return SIZE_MAX;
            }
            total_size += alloc_size;
        }
        return total_size;
    }

    size_t Residency::compute_backend_resident_bytes(ggml_backend_t compute_backend) const {
        if (compute_backend == nullptr) {
            return 0;
        }
        ggml_backend_dev_t compute_device = ggml_backend_get_device(compute_backend);
        if (compute_device == nullptr) {
            return 0;
        }

        size_t total_size = 0;
        std::unordered_set<ggml_backend_buffer_t> seen;
        auto add_buffer = [&](ggml_backend_buffer_t buffer) {
            if (buffer == nullptr || ggml_backend_buffer_is_host(buffer) || !seen.insert(buffer).second) {
                return;
            }
            ggml_backend_buffer_type_t buffer_type = ggml_backend_buffer_get_type(buffer);
            auto split_devices                     = split_buffer_devices_.find(buffer_type);
            const bool on_device                   = split_devices == split_buffer_devices_.end()
                                                         ? buffer_type != nullptr && ggml_backend_buft_get_device(buffer_type) == compute_device
                                                         : std::any_of(split_devices->second.begin(), split_devices->second.end(), [&](const auto& entry) {
                                             return ggml_backend_get_device(entry.first) == compute_device;
                                                           });
            if (!on_device) {
                return;
            }
            const size_t buffer_size = ggml_backend_buffer_get_size(buffer);
            total_size               = buffer_size > SIZE_MAX - total_size ? SIZE_MAX : total_size + buffer_size;
        };

        // The loader may retain device mappings after their parameter blocks are released.
        for (const auto* resource : resources_) {
            for (auto buffer : resource->model_loader_.get_device_mmap_buffers())
                add_buffer(buffer);
        }
        for (const auto& block : store_.storage_blocks()) {
            if (block != nullptr) {
                add_buffer(block->buffer);
                for (const auto& store : block->mmap_tensor_stores) {
                    add_buffer(store.mmbuffer.get());
                }
            }
        }
        for (const auto& block : store_.compute_blocks()) {
            if (block != nullptr) {
                add_buffer(block->buffer);
            }
        }
        total_size += std::min(prefetcher_.reservations().device_bytes(compute_device), SIZE_MAX - total_size);
        return total_size;
    }

    Residency::RAMBudget Residency::available_ram_for_fit() const {
        // RAM the planner could reclaim for weights, by the same rules as a real reclaim.
        Request request;
        request.tier             = Tier::Host;
        const size_t reclaimable = sd::weights::reclaimable_bytes(residency_snapshot(request, nullptr), request);
        const auto resident      = host_weight_bytes();
        const auto fixed         = resident - std::min(resident, reclaimable);
        const int64_t free       = available_host_memory().available_bytes();
        constexpr size_t reserve = 1024ULL * 1024 * 1024;
        size_t available         = free < 0 ? 0 : size_t(std::max<int64_t>(free - reserve, 0));
        available += std::min(reclaimable, SIZE_MAX - available);
        const auto weights = max_ram_bytes_ ? std::min(available, max_ram_bytes_ > fixed ? max_ram_bytes_ - fixed : 0) : available;
        return {weights, available};
    }

    size_t Residency::available_vram_for_fit(ggml_backend_t backend, size_t free_bytes, size_t total_bytes) const {
        if (backend == nullptr || total_bytes == 0 || free_bytes > total_bytes)
            return free_bytes;
        const size_t reclaimable = std::min(reclaimable_bytes({backend}, backend, {}, {}), total_bytes);
        const auto resident      = compute_backend_resident_bytes(backend);
        const auto limit         = max_vram_.bytes_for_backend(backend);
        const auto remaining     = resident - std::min(resident, reclaimable) + other_runtime_resident_bytes(0, backend);
        size_t available         = free_bytes + std::min(reclaimable, total_bytes - free_bytes);
        if (limit > 0)
            available = std::min(available, limit > remaining ? limit - remaining : 0);
        return available;
    }

    void Residency::update_runtime_residency(uintptr_t owner_id,
                                                ggml_backend_t compute_backend,
                                                size_t resident_bytes) {
        if (owner_id == 0) {
            return;
        }
        if (compute_backend == nullptr || resident_bytes == 0) {
            runtime_residencies_.erase({owner_id, compute_backend});
            return;
        }
        runtime_residencies_[{owner_id, compute_backend}] = {compute_backend, resident_bytes};
    }

    size_t Residency::other_runtime_resident_bytes(uintptr_t owner_id,
                                                      ggml_backend_t compute_backend) const {
        if (compute_backend == nullptr) {
            return 0;
        }
        ggml_backend_dev_t compute_device = ggml_backend_get_device(compute_backend);
        if (compute_device == nullptr) {
            return 0;
        }
        size_t total_size = 0;
        for (const auto& entry : runtime_residencies_) {
            if (entry.first.first == owner_id || entry.second.compute_backend == nullptr ||
                ggml_backend_get_device(entry.second.compute_backend) != compute_device) {
                continue;
            }
            total_size = entry.second.resident_bytes > SIZE_MAX - total_size
                             ? SIZE_MAX
                             : total_size + entry.second.resident_bytes;
        }
        return total_size;
    }

    void Residency::remove_runtime_owner(uintptr_t owner_id) {
        runtime_owners_.erase(owner_id);
        for (auto it = runtime_residencies_.begin(); it != runtime_residencies_.end();) {
            if (it->first.first == owner_id) {
                it = runtime_residencies_.erase(it);
            } else {
                ++it;
            }
        }
    }

    std::map<ggml_backend_t, size_t> Residency::split_devices_for(const std::vector<TensorState*>& states) const {
        std::map<ggml_backend_t, size_t> devices;
        for (const auto* state : states) {
            const auto& placements = state->resource->split_buffer_limits_;
            auto placement         = placements.find(split_buffer_type_for(*state));
            if (placement == placements.end())
                continue;
            for (const auto& [backend, limit] : placement->second) {
                auto [it, inserted] = devices.emplace(backend, limit);
                if (!inserted && limit > 0)
                    it->second = it->second == 0 ? limit : std::min(it->second, limit);
            }
        }
        return devices;
    }

    size_t Residency::revocable_prefetch_bytes(ggml_backend_t backend, const std::vector<TensorState*>& states) const {
        const auto revocable = prefetcher_.revocable_device(backend);
        if (revocable.bytes == 0)
            return 0;
        // A request weight credited for a prefetched copy is allocated again once the copy is revoked.
        const auto device = ggml_backend_get_device(backend);
        std::vector<TensorState*> reload;
        for (auto* state : states) {
            if (state && state->compute_backend && ggml_backend_get_device(state->compute_backend) == device &&
                revocable.released_copies.count(state) && !compute_params_resident(*state))
                reload.push_back(state);
        }
        const size_t reload_bytes = compute_backend_alloc_size(reload, false);
        return revocable.bytes - std::min(revocable.bytes, reload_bytes);
    }

    static bool needs_staging_margin(const DeviceSnapshot& device, enum ggml_backend_dev_type type) {
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU || device.total_bytes < 8ULL * 1024 * 1024 * 1024)
            return false;
#if defined(_WIN32)
        // WDDM can page out live buffers when transient allocations compete with staging.
        return device.vulkan || sd_backend_is(device.backend, "CUDA");
#elif defined(__linux__)
        // RADV can still have the previous block in flight when its replacement is allocated.
        return device.vulkan && sd_backend_is_amd_vulkan(device.device);
#else
        return false;
#endif
    }

    DeviceMemoryCapacity Residency::check_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<TensorState*>& states,
        DeviceMemoryCheck check,
        bool log_details,
        const ReclaimScope& scope) const {
        if (request.compute_backend == nullptr || sd_backend_is_cpu(request.compute_backend))
            return {};
        auto add = [](size_t a, size_t b) { return b > SIZE_MAX - a ? SIZE_MAX : a + b; };
        CapacityDemand demand;
        demand.missing_weights   = compute_backend_alloc_size(states, true, request.planned_placement ? request.compute_backend : nullptr);
        demand.pending_runtime   = request.pending_allocation_bytes;
        demand.resident_runtime  = request.runtime_resident_bytes;
        demand.reused_allocation = add(request.reused_buffer_bytes,
                                       request.prefetch_buffer && request.prefetch_buffer->buffer ? request.prefetch_buffer->bytes : 0);
        demand.reclaim           = check == DeviceMemoryCheck::Reclaimable;

        // Snapshot every device the request touches; the evaluation itself reads no live state.
        std::vector<DeviceSnapshot> snapshots;
        bool reserve_block = true;
        auto snapshot = [&](ggml_backend_t backend, size_t limit) {
            auto device = ggml_backend_get_device(backend);
            if (device == nullptr)
                return;
            DeviceSnapshot item;
            item.backend          = backend;
            item.device           = device;
            item.weights_resident = compute_backend_resident_bytes(backend);
            item.other_runtime    = other_runtime_resident_bytes(request.owner_id, backend);
            if (demand.reclaim) {
                // The same actions plan_reclaim() executes; weights that load again count against them.
                item.reclaimable = reclaimable_bytes(request, backend, states, states, scope);
                if (backend == request.compute_backend)
                    item.reclaimable = add(item.reclaimable, revocable_prefetch_bytes(backend, states));
            }
            const auto shared_limit = max_vram_.bytes_for_backend(backend);
            item.limit              = shared_limit > 0 ? (limit == 0 ? shared_limit : std::min(limit, shared_limit)) : limit;
            item.pool_accounted     = sd_backend_get_buffer_cache_memory(device, item.free_bytes, item.total_bytes, item.pool_bytes);
            if (demand.reclaim && item.pool_bytes > 0)
                ggml_backend_dev_memory(device, &item.free_without_pool, &item.total_without_pool);
            const auto device_type = ggml_backend_dev_type(device);
            item.vulkan            = sd_backend_is(backend, "Vulkan");
            item.integrated        = device_type == GGML_BACKEND_DEVICE_TYPE_IGPU;
            reserve_block          = reserve_block && needs_staging_margin(item, device_type);
            snapshots.push_back(item);
        };
        // GGML exposes only the split buffer's total size, so charge it on each participant.
        auto devices         = split_devices_for(states);
        auto primary         = devices.find(request.compute_backend);
        size_t primary_limit = request.max_backend_bytes;
        if (primary != devices.end()) {
            if (primary->second > 0)
                primary_limit = primary_limit == 0 ? primary->second : std::min(primary_limit, primary->second);
            devices.erase(primary);
        }
        snapshot(request.compute_backend, primary_limit);
        for (const auto& [backend, limit] : devices)
            snapshot(backend, limit);

        // A split allocation uses one margin across all participating devices.
        demand.safety_margin = reserve_block && !snapshots.empty() ? MAX_WEIGHT_BLOCK_BYTES : 512ULL * 1024 * 1024;
        // Two large uploads can be in flight on AMD Vulkan even when the next
        // buffer is handed off in place and skips the allocation margin.
        if (reserve_block && snapshots.size() == 1 && request.prefetch_buffer &&
            request.prefetch_buffer->bytes > MAX_WEIGHT_BLOCK_BYTES / 2 &&
            sd_backend_is_amd_vulkan(snapshots.front().device)) {
            auto& device       = snapshots.front();
            const size_t limit = device.total_bytes - 2 * std::min(request.prefetch_buffer->bytes, MAX_WEIGHT_BLOCK_BYTES);
            device.limit       = device.limit ? std::min(device.limit, limit) : limit;
        }
        auto result = evaluate_capacity(demand, snapshots);
        for (const auto& item : snapshots) {
            if (log_details) {
                LOG_WARN("weight residency memory on %s: reported free %.2f MiB / total %.2f MiB, tracked weights %.2f MiB / other runtime %.2f MiB / current runtime %.2f MiB / idle buffer pool %.2f MiB",
                         ggml_backend_name(item.backend), item.free_bytes / (1024.0 * 1024.0), item.total_bytes / (1024.0 * 1024.0),
                         item.weights_resident / (1024.0 * 1024.0), item.other_runtime / (1024.0 * 1024.0),
                         request.runtime_resident_bytes / (1024.0 * 1024.0), item.pool_bytes / (1024.0 * 1024.0));
            }
            if (item.vulkan && item.integrated && item.total_bytes > 0 && item.free_bytes > item.total_bytes)
                LOG_VERBOSE("ignoring impossible free memory report on %s (%.2f MB free / %.2f MB total), using tracked residency",
                            ggml_backend_name(item.backend), item.free_bytes / (1024.0 * 1024.0), item.total_bytes / (1024.0 * 1024.0));
        }
        return result;
    }

    DeviceMemoryCapacity Residency::inspect_compute_backend_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& params,
        DeviceMemoryCheck check,
        bool log_details) const {
        std::vector<TensorState*> states;
        if (request.compute_backend == nullptr || !resolve(params, states, request.compute_backend)) {
            DeviceMemoryCapacity result;
            result.valid = false;
            return result;
        }
        return check_capacity(request, states, check, log_details);
    }

    bool Residency::fits_compute_backend_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& required_params,
        DeviceMemoryCheck check) const {
        std::vector<TensorState*> states;
        if (!resolve(required_params, states, request.planned_placement ? nullptr : request.compute_backend)) {
            return false;
        }
        if (check_capacity(request, states, DeviceMemoryCheck::Inspect).fits())
            return true;
        if (check == DeviceMemoryCheck::Inspect)
            return false;
        auto capacity = check_capacity(request, states, check);
        // Each device gains only the idle workspaces it holds itself.
        std::vector<ggml_backend_t> backends;
        for (const auto& device : capacity.devices)
            backends.push_back(device.backend);
        const auto runtime = runtime_memory_.lock();
        for (auto backend : backends)
            capacity.add_reclaimable(backend, runtime ? runtime->idle_workspace_bytes(request.owner_id, backend) : 0);
        return capacity.fits();
    }

    AllocStatus Residency::reserve_compute_backend_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& required_params,
        const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
        const std::vector<ggml_tensor*>& protected_params,
        std::string* device_memory_error) {
        std::vector<TensorState*> states;
        if (!resolve(required_params, states, request.compute_backend))
            return AllocStatus::Failed;
        if (request.compute_backend && !sd_backend_is_cpu(request.compute_backend))
            place_first_loads(request, states);
        const auto devices = split_devices_for(states);
        if (devices.size() > 1) {
            auto protected_weights = protected_params;
            protected_weights.insert(protected_weights.end(), required_params.begin(), required_params.end());
            const auto missing = compute_backend_alloc_size(states, true);
            for (const auto& [backend, limit] : devices) {
                if (backend == request.compute_backend)
                    continue;
                const auto pending = request.pending_allocation_bytes;
                DeviceMemoryRequest peer{backend, request.owner_id,
                                         pending > SIZE_MAX - missing ? SIZE_MAX : pending + missing,
                                         request.runtime_resident_bytes, limit};
                peer.quiet                    = request.quiet;
                peer.recoverable              = request.recoverable;
                peer.can_retry_with_less_work = request.can_retry_with_less_work;
                const auto status = reserve_device_capacity(peer, {}, preferred_eviction_order, protected_weights, device_memory_error);
                if (status != AllocStatus::Success) {
                    return status;
                }
            }
        }
        return reserve_device_capacity(request, required_params, preferred_eviction_order, protected_params, device_memory_error);
    }
}

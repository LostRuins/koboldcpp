#include "weights/residency.h"

#include <algorithm>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>

#include "core/ggml_compat.h"
#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "weights/capacity.h"
#include "weights/weight_copy.h"

// Reclaim: the allocation snapshot the planner orders, and the execution of its actions through the
// store. A move that needs room at its target makes that room with release-only reclaim, so a
// nested reclaim never moves another copy.

namespace sd::weights {
    using HostWeightCopies = WeightCopies;

    Snapshot Residency::residency_snapshot(const Request& plan, ggml_backend_t backend, const HostPins* pins) const {
        using namespace sd::weights;
        const auto tier = plan.tier;
        Snapshot snapshot;
        std::unordered_set<TensorState*> prefetched;
        protect_prefetched_states(prefetched);
        const bool host   = tier == Tier::Host;
        const auto device = backend ? ggml_backend_get_device(backend) : nullptr;
        auto in_tier      = [&](ggml_backend_buffer_t buffer) {
            if (buffer == nullptr || ggml_backend_buffer_is_host(buffer) != host)
                return false;
            if (host)
                return true;
            const auto type  = ggml_backend_buffer_get_type(buffer);
            const auto split = split_buffer_devices_.find(type);
            if (split != split_buffer_devices_.end()) {
                return std::any_of(split->second.begin(), split->second.end(), [&](const auto& entry) {
                    return ggml_backend_get_device(entry.first) == device;
                });
            }
            return ggml_backend_buft_get_device(type) == device;
        };
        auto copy_of = [&](TensorState* state) {
            Copy copy;
            copy.weight     = reinterpret_cast<WeightId>(state);
            copy.resource   = reinterpret_cast<ResourceId>(state->resource);
            copy.next_use   = next_weight_use(*state);
            copy.last_use   = state->last_use_epoch;
            copy.leased     = state->pin_count() != 0;
            copy.prefetched = prefetched.count(state) != 0;
            copy.shared     = !state->resource->shared_weights_key_.empty();
            return copy;
        };
        for (const auto& block : store_.compute_blocks()) {
            if (pins || !in_tier(block->buffer) || block->staged_tensors.empty())
                continue;
            Allocation allocation{reinterpret_cast<uintptr_t>(block->buffer), tier, AllocationKind::Compute,
                                  ggml_backend_buffer_get_size(block->buffer)};
            allocation.has_backing = !host;
            if (plan.prefetch_type)
                allocation.buffer_type = ggml_backend_buffer_get_type(block->buffer);
            for (const auto& entry : block->staged_tensors) {
                if (auto* state = entry.first) {
                    allocation.copies.push_back(copy_of(state));
                    if (allocation.has_backing && !state->loaded() && !reusable_lora_weight(*state))
                        allocation.has_backing = false;
                    if (host && preserves_batch_merge(*state))
                        allocation.fixed = true;
                }
            }
            snapshot.allocations.push_back(std::move(allocation));
        }
        for (const auto& block : store_.storage_blocks()) {
            const auto id = reinterpret_cast<uintptr_t>(block->buffer);
            if (!in_tier(block->buffer) || block->states.empty() || (pins && !pins->count(id)))
                continue;
            Allocation allocation{id, tier, AllocationKind::Storage, ggml_backend_buffer_get_size(block->buffer)};
            // Loader-retained mappings cannot be reclaimed by freeing a device block.
            allocation.fixed = !host && !block->mmap_tensor_stores.empty();
            // A block still being filled holds no copy yet; it stays until its read completes or rolls back.
            allocation.fixed |= std::any_of(block->states.begin(), block->states.end(),
                                            [&](const TensorState* state) { return state && state->storage_copy() != block.get(); });
            for (auto* state : block->states) {
                if (!state)
                    continue;
                // Unregistration preserves in-place merges that cannot be reloaded from disk.
                if (pins) {
                    allocation.copies.push_back(copy_of(state));
                    continue;
                }
                auto copy    = copy_of(state);
                copy.movable = !state->sources.empty() && !state->tensor->view_src &&
                               (host || (!state->split_buffer_type && state->usage_op != GGML_OP_CUSTOM));
                if (host) {
                    // A compute copy no longer reads its RAM original. A merge applied in place cannot be reread.
                    copy.superseded = state->staged();
                    copy.movable &= copy.superseded || state->applied_epoch() == UINT64_MAX;
                } else {
                    // A device original only feeds a separate merged copy, and the adapter weights of an
                    // LoRA merge mode only uses these weights during merges, which reload them as needed.
                    const bool adapter      = state->component == ModelComponent::LoRA && state->resource->has_loras_ &&
                                              state->pin_count() == 0 && !plan.required.count(copy.weight);
                    copy.superseded         = adapter || (needs_lora_staging(*state) && (state->staged() || state->pin_count() == 0));
                    copy.leased             = copy.leased || (state->staged() && !copy.superseded);
                    copy.has_lower_location = next_residency_backend(*state, state->params_backend()) != nullptr;
                    if (!copy.has_lower_location && !state->staged() && preserves_batch_merge(*state))
                        copy.movable = false;
                    // The reload allocates with the device's padding and alignment.
                    if (plan.required.count(copy.weight))
                        copy.reload_bytes = compute_backend_alloc_size({state}, false);
                }
                allocation.copies.push_back(copy);
            }
            snapshot.allocations.push_back(std::move(allocation));
        }
        if (host) {
            std::map<ggml_backend_buffer_t, Allocation> caches;
            for (const auto& state : store_.tensor_states()) {
                if (!state->cached_lora())
                    continue;
                const auto buffer = state->cached_lora()->tensor.buffer;
                const auto id     = reinterpret_cast<uintptr_t>(buffer);
                if (pins && !pins->count(id))
                    continue;
                auto& allocation  = caches[buffer];
                allocation.id     = id;
                allocation.tier   = Tier::Host;
                allocation.kind   = AllocationKind::MergedCache;
                allocation.bytes  = ggml_backend_buffer_get_size(buffer);
                auto copy = copy_of(state.get());
                if (!pins) {
                    allocation.fixed |= lora_batch_spills_ && lora_batch_spills_->count(state.get());
                    // A staged weight already holds its merged copy on the device.
                    copy.superseded = state->staged();
                    copy.leased     = false;
                }
                allocation.copies.push_back(copy);
            }
            for (auto& entry : caches)
                snapshot.allocations.push_back(std::move(entry.second));
        }
        return snapshot;
    }

    size_t Residency::reclaim_pins(const TensorState& state, size_t bytes) {
        HostPins pins;
        for (const auto& block : store_.storage_blocks()) {
            if (block->pin.registered_for(state.compute_backend))
                pins.emplace(reinterpret_cast<uintptr_t>(block->buffer), &block->pin);
        }
        for (const auto& other : store_.tensor_states()) {
            const auto& cached = other->cached_lora();
            if (cached && cached->pin && cached->pin->registered_for(state.compute_backend))
                pins.emplace(reinterpret_cast<uintptr_t>(cached->tensor.buffer), cached->pin);
        }
        if (pins.empty())
            return 0;

        Request request;
        request.tier = Tier::Host;
        const auto next = next_weight_use(state);
        request.filter = [&](const Allocation& allocation) {
            for (const auto& copy : allocation.copies) {
                if (copy.resource == reinterpret_cast<ResourceId>(state.resource) ||
                    (!planned_next_use_.empty() && copy.next_use <= next))
                    return false;
            }
            return true;
        };
        size_t released = 0;
        for (const auto& action : sd::weights::plan_reclaim(residency_snapshot(request, nullptr, &pins), request)) {
            auto& pin = *pins.at(action.allocation);
            pin.wait_upload();
            if (!pin.registration->release())
                continue;
            pin = {};
            released += action.bytes;
            if (released >= bytes)
                break;
        }
        return released;
    }

    void Residency::pin_host(const TensorState& state, ggml_backend_buffer_t buffer, HostPin& pin) {
        // Don't retry a pageable block at every denoising step under sustained pressure.
        if (pin.registration || pin.attempt == pin_epoch_ || !buffer ||
            ggml_backend_buffer_get_type(buffer) != ggml_backend_cpu_buffer_type() ||
            !sd_backend_uses_host_registration(state.compute_backend))
            return;
        pin.attempt = pin_epoch_;
        auto registration = std::make_unique<SDHostRegistration>();
        const auto bytes = ggml_backend_buffer_get_size(buffer);
        auto status = registration->acquire(state.compute_backend, buffer);
        if (status == SDHostRegistration::Result::OutOfMemory) {
            const auto released = reclaim_pins(state, bytes);
            if (released) {
                LOG_VERBOSE("weight residency unregistered %.2f MiB of idle host weights for %.2f MiB on %s",
                            released / (1024.0 * 1024.0), bytes / (1024.0 * 1024.0), ggml_backend_name(state.compute_backend));
                status = registration->acquire(state.compute_backend, buffer);
            }
        }
        if (status == SDHostRegistration::Result::Success)
            pin.registration = std::move(registration);
        else
            LOG_DEBUG("weight residency kept %.2f MiB pageable on %s", bytes / (1024.0 * 1024.0), ggml_backend_name(state.compute_backend));
    }

    bool Residency::make_room_for_host_weights(size_t bytes, size_t& available) {
        if (fits_host_capacity_after_prefetch_reclaim(bytes, true, 0, available))
            return true;

        // Early segments tend to stay on the device. Give their RAM copies to later
        // segments before falling back to loading those weights from file on every pass.
        Request request;
        request.tier = Tier::Host;
        request.filter = [](const Allocation& allocation) {
            return allocation.kind == AllocationKind::Storage &&
                   std::all_of(allocation.copies.begin(), allocation.copies.end(), [](const Copy& copy) {
                       const auto* state = reinterpret_cast<const TensorState*>(copy.weight);
                       return copy.superseded && !copy.leased && !ggml_backend_buffer_is_host(state->compute_copy()->buffer);
                   });
        };
        while (evict_host_weight_block(request)) {
            if (fits_host_capacity(bytes, true, 0, available))
                return true;
        }
        return false;
    }

    bool Residency::evict_host_weight_block(const Request& request) {
        const auto actions = sd::weights::plan_reclaim(residency_snapshot(request, nullptr), request);
        if (actions.empty())
            return false;
        const auto& action = actions.front();
        const auto buffer  = reinterpret_cast<ggml_backend_buffer_t>(action.allocation);
        for (auto& state : store_.tensor_states()) {
            if (state->cached_lora() && state->cached_lora()->tensor.buffer == buffer) {
                LOG_DEBUG("weight residency evicted %.2f MiB of merged LoRA weights from RAM", action.bytes / (1024.0 * 1024.0));
                for (auto& other : store_.tensor_states()) {
                    if (other->cached_lora() && other->cached_lora()->tensor.buffer == buffer)
                        store_.drop_merged_cache(*other);
                }
                return true;
            }
        }
        for (auto it = store_.compute_blocks().begin(); it != store_.compute_blocks().end(); ++it) {
            if ((*it)->buffer == buffer) {
                LOG_VERBOSE("weight residency evicted %.2f MiB of staged weights on %s for RAM",
                            action.bytes / (1024.0 * 1024.0), ggml_backend_name((*it)->compute_backend));
                store_.release_compute(it->get());
                return true;
            }
        }
        for (const auto& block : store_.storage_blocks()) {
            if (block->buffer == buffer) {
                LOG_VERBOSE("weight residency evicted %.2f MiB of weight storage from RAM", action.bytes / (1024.0 * 1024.0));
                // A compute copy no longer needs its RAM original; a later restage reads the model file.
                const bool staged = std::any_of(block->states.begin(), block->states.end(),
                                                [](const auto* state) { return state->staged(); });
                store_.free_params_storage_block(*block, staged);
                store_.erase_params_storage_block(block.get());
                return true;
            }
        }
        return false;
    }

    bool Residency::demote_params_storage_block(ParamsStorageBlock* block, const std::vector<TensorState*>& protected_states) {
        if (!block || !block->buffer || ggml_backend_buffer_is_host(block->buffer) || !block->mmap_tensor_stores.empty() ||
            block->states.empty()) {
            return false;
        }
        std::unordered_set<TensorState*> prefetched;
        protect_prefetched_states(prefetched);
        auto* first       = block->states.front();
        const auto device = first->params_backend() ? ggml_backend_get_device(first->params_backend()) : nullptr;
        for (auto* state : block->states) {
            // Active merged copies do not read their originals.
            const bool merge_source = state->staged() && needs_lora_staging(*state);
            if ((state->pin_count() != 0 && !merge_source) || prefetched.count(state) || state->sources.empty() || !state->params_backend() ||
                ggml_backend_get_device(state->params_backend()) != device || state->split_buffer_type ||
                state->tensor->view_src || state->usage_op == GGML_OP_CUSTOM) {
                return false;
            }
        }
        const auto from = first->params_backend();
        for (auto target = next_residency_backend(*first, from); target; target = next_residency_backend(*first, target)) {
            if (copy_params_storage_block(*block, target, protected_states)) {
                return true;
            }
        }
        if (std::any_of(block->states.begin(), block->states.end(), [&](auto* state) {
                return !state->staged() && preserves_batch_merge(*state);
            }))
            return false;
        LOG_VERBOSE("weight residency released %.2f MiB of weights from %s; they reload from the model file",
                    ggml_backend_buffer_get_size(block->buffer) / (1024.0 * 1024.0), ggml_backend_name(from));
        store_.free_params_storage_block(*block, true);
        store_.erase_params_storage_block(block);
        return true;
    }

    bool Residency::copy_params_storage_block(ParamsStorageBlock& block,
                                                 ggml_backend_t target,
                                                 const std::vector<TensorState*>& protected_states) {
        std::unordered_map<TensorState*, ggml_tensor*> originals;
        for (const auto& staging : store_.compute_blocks()) {
            for (const auto& [state, original] : staging->staged_tensors) {
                originals.emplace(state, original);
            }
        }
        std::map<const void*, ggml_tensor> moved;
        HostWeightCopies copies, bindings;
        size_t next_use   = planned_next_use_.empty() ? 0 : SIZE_MAX;
        uint64_t last_use = 0;
        for (auto* state : block.states) {
            auto* original = state->tensor;
            if (state->staged()) {
                const auto found = originals.find(state);
                if (found == originals.end()) {
                    return false;
                }
                original = found->second;
            }
            if (original->buffer != block.buffer || !original->data) {
                return false;
            }
            auto [entry, inserted] = moved.try_emplace(original->data, *original);
            if (original->type != entry->second.type || !ggml_are_same_shape(original, &entry->second) ||
                !std::equal(original->nb, original->nb + GGML_MAX_DIMS, entry->second.nb)) {
                return false;
            }
            if (inserted) {
                copies.emplace_back(original, &entry->second);
            }
            bindings.emplace_back(original, &entry->second);
            next_use = std::min(next_use, next_weight_use(*state));
            last_use = std::max(last_use, state->last_use_epoch);
        }
        auto* first     = block.states.front();
        const auto buft = params_buffer_type_for(*first, target);
        if (!buft) {
            return false;
        }
        const size_t bytes = weight_copy_bytes(buft, copies);
        if (bytes == SIZE_MAX) {
            return false;
        }
        auto protected_list = protected_states;
        protected_list.insert(protected_list.end(), block.states.begin(), block.states.end());
        const bool host = ggml_backend_buft_is_host(buft);
        {
            bool fits = false;
            if (host) {
                // Keep room for both file queues instead of evicting a RAM block to read back
                // another unmodified block over the same link used by the next upload.
                if (max_ram_bytes_ && !block.shared && first->params_backend() == first->compute_backend &&
                    use_streaming_prefetch(first->compute_backend) &&
                    std::all_of(block.states.begin(), block.states.end(), [](const TensorState* state) {
                        return !state->resource->has_loras_ && state->storage_epoch() == UINT64_MAX;
                    })) {
                    size_t available = 0;
                    // An in-flight upload can still own its source while both readers request new batches.
                    const auto uploading = std::min(bytes, MAX_WEIGHT_BLOCK_BYTES);
                    const auto reserve   = std::min(2 * MAX_WEIGHT_BLOCK_BYTES + uploading, max_ram_bytes_ / 2);
                    // Retaining this layer avoids a file read on every later step.
                    // Idle upload buffers and speculative reads can yield without waiting on I/O.
                    while (!fits_host_capacity(bytes, true, 0, available) || available - bytes < reserve) {
                        if (!prefetcher_.release_spare_host() && !prefetcher_.reclaim_model())
                            return false;
                    }
                }
                const PriorityLimit limit{next_use, last_use};
                fits = ensure_host_capacity(bytes, protected_list, true, 0, HostCapacityPolicy::Optional, &limit);
            } else {
                std::vector<ggml_tensor*> protected_params;
                protected_params.reserve(protected_list.size());
                for (auto* state : protected_list) {
                    protected_params.push_back(state->tensor);
                }
                DeviceMemoryRequest request{target, 0, bytes};
                request.quiet        = true;
                request.release_only = true;
                fits                 = reserve_device_capacity(request, {}, {}, protected_params) == AllocStatus::Success;
            }
            if (!fits) {
                return false;
            }
        }
        auto buffer = copy_weights(buft, first->compute_backend, copies, bytes);
        if (!buffer) {
            return false;
        }
        // Change all aliases and saved staging bindings before returning the source allocation.
        for (const auto& [original, destination] : bindings) {
            original->buffer = destination->buffer;
            original->data   = destination->data;
            original->extra  = destination->extra;
        }
        const auto source = first->params_backend();
        LOG_VERBOSE("weight residency moved %.2f MiB of weights from %s to %s",
                    bytes / (1024.0 * 1024.0), ggml_backend_name(source), host ? "RAM" : ggml_backend_name(target));
        store_.replace_storage_buffer(block, buffer.release(), target);
        return true;
    }

    void Residency::evict_session_copies(const std::vector<ggml_tensor*>& tensors) {
        if (planned_next_use_.empty())
            ++pin_epoch_;
        std::unordered_set<TensorState*> targets;
        std::set<ggml_backend_t> backends;
        // Session cleanup may follow unregistration, after tensor metadata has been freed.
        for (auto* tensor : tensors) {
            const auto found = store_.tensor_index().find(tensor);
            if (found != store_.tensor_index().end() && found->second->compute_backend) {
                targets.insert(found->second);
                backends.insert(found->second->compute_backend);
            }
        }
        // Compute copies of weights stored elsewhere end with the session, as do disk-resident weights.
        for (auto backend : backends) {
            for (const auto& candidate : reclaim_candidates(backend, make_reclaim_request(backend, false))) {
                std::vector<TensorState*> states;
                for (auto* tensor : candidate.tensors)
                    states.push_back(store_.tensor_index().at(tensor));
                if (std::none_of(states.begin(), states.end(), [&](auto* state) { return targets.count(state) != 0; }))
                    continue;
                const bool staging = std::any_of(store_.compute_blocks().begin(), store_.compute_blocks().end(),
                                                 [&](const auto& block) { return block->buffer == candidate.buffer; });
                const bool ends    = std::all_of(states.begin(), states.end(), [&](auto* state) {
                    return staging ? !prefers_compute_residency(*state) : state->residency_mode == ResidencyMode::Disk;
                });
                if (ends)
                    evict_compute_backend_block(candidate);
            }
        }
        std::unordered_set<TensorState*> protected_states;
        protect_prefetched_states(protected_states);
        for (auto* state : targets) {
            if (state->cached_lora() && state->residency_mode == ResidencyMode::Disk && state->pin_count() == 0 &&
                !protected_states.count(state))
                store_.drop_merged_cache(*state);
        }
    }

    Request Residency::make_reclaim_request(ggml_backend_t backend,
                                                            bool allow_moves,
                                                            const std::vector<TensorState*>& required,
                                                            const std::vector<TensorState*>& protected_list,
                                                            const ReclaimScope& scope) {
        Request plan;
        plan.tier           = sd_backend_is_cpu(backend) ? Tier::Host : Tier::Device;
        plan.allow_moves    = allow_moves;
        plan.keep_resources = scope.keep_resources;
        plan.keep_next_use  = scope.keep_next_use;
        for (auto* state : required)
            plan.required.insert(reinterpret_cast<WeightId>(state));
        for (auto* state : protected_list)
            plan.protected_weights.insert(reinterpret_cast<WeightId>(state));
        return plan;
    }

    std::vector<WeightResidencyBlock> Residency::reclaim_candidates(ggml_backend_t backend, const Request& plan) const {
        std::vector<WeightResidencyBlock> result;
        const auto actions = sd::weights::plan_reclaim(residency_snapshot(plan, backend), plan);
        result.reserve(actions.size());
        for (const auto& action : actions)
            result.push_back(reclaim_block(action, backend));
        return result;
    }

    size_t Residency::reclaimable_bytes(const DeviceMemoryRequest& request,
                                           ggml_backend_t backend,
                                           const std::vector<TensorState*>& required,
                                           const std::vector<TensorState*>& protected_list,
                                           const ReclaimScope& scope) const {
        if (backend == nullptr)
            return 0;
        const auto plan = make_reclaim_request(backend, !request.release_only, required, protected_list, scope);
        return sd::weights::reclaimable_bytes(residency_snapshot(plan, backend), plan);
    }

    WeightResidencyBlock Residency::reclaim_block(const Action& action, ggml_backend_t backend) {
        WeightResidencyBlock block;
        block.buffer        = reinterpret_cast<ggml_backend_buffer_t>(action.allocation);
        block.backend       = backend;
        block.bytes         = action.bytes;
        block.restage_bytes = action.reload_bytes;
        block.action        = action.kind == ActionKind::Move      ? ReclaimAction::Move
                              : action.kind == ActionKind::Release ? ReclaimAction::Release
                                                                                : ReclaimAction::Drop;
        for (auto weight : action.weights)
            block.tensors.push_back(reinterpret_cast<TensorState*>(weight)->tensor);
        return block;
    }

    std::vector<WeightResidencyBlock> Residency::evictable_compute_backend_blocks(
        ggml_backend_t backend,
        const std::vector<ggml_tensor*>& protected_params) const {
        return plan_reclaim({backend}, {}, {}, protected_params);
    }

    std::vector<WeightResidencyBlock> Residency::plan_reclaim(const DeviceMemoryRequest& request,
                                                                 const std::vector<ggml_tensor*>& required_params,
                                                                 const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                                                                 const std::vector<ggml_tensor*>& protected_params) const {
        std::vector<TensorState*> required, protected_list;
        if (!request.compute_backend || !resolve(required_params, required) ||
            !resolve(protected_params, protected_list)) {
            return {};
        }
        protected_list.insert(protected_list.end(), required.begin(), required.end());
        if (request.reloadable_params) {
            std::vector<TensorState*> reloadable;
            if (!resolve(*request.reloadable_params, reloadable))
                return {};
            required.insert(required.end(), reloadable.begin(), reloadable.end());
        }
        auto plan = make_reclaim_request(request.compute_backend, !request.release_only, required, protected_list);
        const auto* buffer = request.prefetch_buffer;
        if (buffer && !buffer->buffer && ggml_backend_supports_ordered_submissions(request.compute_backend)) {
            plan.prefetch_type  = buffer->type;
            plan.prefetch_bytes = buffer->bytes;
        }
        for (size_t index = 0; index < preferred_eviction_order.size(); ++index) {
            for (auto* tensor : preferred_eviction_order[index]) {
                const auto found = store_.tensor_index().find(resolve_param_tensor(tensor));
                // The order runs from the last segment back, so a weight used in several segments
                // keeps the position of its earliest use.
                if (found != store_.tensor_index().end())
                    plan.positions.insert_or_assign(reinterpret_cast<WeightId>(found->second), index);
            }
        }
        auto candidates = reclaim_candidates(request.compute_backend, plan);
        if (!buffer || preferred_eviction_order.empty())
            return candidates;
        // The first execution can include setup segments that later passes skip.
        // HIP copy kernels and pageable AMD Vulkan uploads need more time to overlap.
        const bool amd = sd_backend_is(request.compute_backend, "ROCm") ||
                         sd_backend_is_amd_vulkan(ggml_backend_get_device(request.compute_backend));
        const size_t startup_segments = amd ? 8 : 4;
        if (preferred_eviction_order.size() > startup_segments &&
            (amd || sd_backend_is(request.compute_backend, "CUDA") || sd_backend_is(request.compute_backend, "Vulkan"))) {
            std::unordered_set<ggml_tensor*> startup;
            for (auto it = preferred_eviction_order.rbegin(); it != preferred_eviction_order.rbegin() + startup_segments; ++it)
                startup.insert(it->begin(), it->end());
            std::stable_partition(candidates.begin(), candidates.end(), [&](const auto& block) {
                return std::none_of(block.tensors.begin(), block.tensors.end(), [&](auto* tensor) { return startup.count(tensor); });
            });
        }
        return candidates;
    }

    bool Residency::evict_compute_backend_block(const WeightResidencyBlock& block, PrefetchBuffer* prefetch_buffer, const std::vector<ggml_tensor*>* protected_params) {
        for (auto it = store_.compute_blocks().begin(); it != store_.compute_blocks().end(); ++it) {
            if ((*it)->buffer != block.buffer)
                continue;
            if (std::any_of((*it)->staged_tensors.begin(), (*it)->staged_tensors.end(),
                            [](const auto& entry) { return entry.first && entry.first->pin_count() != 0; }))
                return false;
            LOG_DEBUG("weight residency evicted %.2f MiB of staged weights on %s",
                      block.bytes / (1024.0 * 1024.0), ggml_backend_name(block.backend));
            if (!cache_merged_lora_weights(**it))
                return false;
            // The old weights are unpinned. Hand the allocation to the next upload before it can enter the idle pool.
            const bool hand_off = prefetch_buffer != nullptr && !prefetch_buffer->buffer && prefetch_buffer->bytes == block.bytes &&
                                  prefetch_buffer->type == ggml_backend_buffer_get_type(block.buffer);
            if (hand_off) {
                prefetch_buffer->last_use = (*it)->last_use.lock();
                if (prefetch_buffer->last_use) {
                    (*it)->last_use.reset();
                    (*it)->upload.reset();
                }
            }
            auto* kept = store_.release_compute(it->get(), hand_off);
            if (hand_off)
                prefetch_buffer->buffer.reset(kept);
            return true;
        }
        for (auto it = store_.storage_blocks().begin(); it != store_.storage_blocks().end(); ++it) {
            if ((*it)->buffer != block.buffer)
                continue;
            LOG_DEBUG("weight residency evicted %.2f MiB of weight storage on %s",
                      block.bytes / (1024.0 * 1024.0), ggml_backend_name(block.backend));
            if (std::any_of((*it)->states.begin(), (*it)->states.end(), [](const auto* state) {
                    return state->pin_count() != 0 && !(state->staged() && needs_lora_staging(*state));
                }))
                return false;
            if (block.action == ReclaimAction::Drop)
                return false;
            if (block.action == ReclaimAction::Release) {
                if (std::any_of((*it)->states.begin(), (*it)->states.end(), [&](auto* state) {
                        return !state->staged() && preserves_batch_merge(*state);
                    }))
                    return false;
                const bool merge_sources = std::any_of((*it)->states.begin(), (*it)->states.end(),
                                                       [](const auto* state) { return state->staged(); });
                if (!ggml_backend_buffer_is_host((*it)->buffer))
                    LOG_VERBOSE("weight residency released %.2f MiB of weights from %s; they reload from the model file",
                                block.bytes / (1024.0 * 1024.0), ggml_backend_name(block.backend));
                store_.release_storage(it->get(), merge_sources || !ggml_backend_buffer_is_host((*it)->buffer));
                return true;
            }
            std::vector<TensorState*> keep;
            for (auto* tensor : protected_params ? *protected_params : std::vector<ggml_tensor*>{}) {
                for (auto* current = tensor; current; current = current->view_src) {
                    const auto found = store_.tensor_index().find(current);
                    if (found == store_.tensor_index().end())
                        continue;
                    keep.push_back(found->second);
                    if (found->second->lora_int8_partner)
                        keep.push_back(found->second->lora_int8_partner);
                    break;
                }
            }
            return demote_params_storage_block(it->get(), keep);
        }
        return false;
    }
}

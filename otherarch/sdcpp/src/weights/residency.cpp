#include "weights/residency.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <set>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "weights/capacity.h"
#include "weights/sources.h"
#include "weights/weight_copy.h"

namespace sd::weights {
    using HostWeightCopies = WeightCopies;

    static size_t aligned_offset(const void* buffer, size_t offset, size_t alignment) {
        GGML_ASSERT(alignment != 0 && (alignment & (alignment - 1)) == 0);
        size_t align = (alignment - ((reinterpret_cast<uintptr_t>(buffer) + offset) % alignment)) % alignment;
        return offset + align;
    }

    static bool backend_supports_host_buffer(ggml_backend_t backend) {
        if (backend == nullptr) {
            return false;
        }
        if (sd_backend_is_cpu(backend)) {
            return true;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (dev == nullptr) {
            return false;
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        return props.caps.buffer_from_host_ptr;
    }

    static bool device_supports_param_op(ggml_backend_dev_t device,
                                         ggml_tensor* weight,
                                         enum ggml_op op,
                                         ggml_backend_buffer_type_t buft) {
        if (op == GGML_OP_NONE) {
            return true;
        }
        if (device == nullptr || weight == nullptr || buft == nullptr) {
            return false;
        }

        // Probe a detached copy so resident weights can be checked without touching their buffer.
        ggml_tensor probe = *weight;
        probe.buffer      = nullptr;
        probe.view_src    = nullptr;
        probe.view_offs   = 0;
        probe.data        = nullptr;
        probe.extra       = nullptr;

        ggml_init_params params;
        params.mem_size   = ggml_tensor_overhead() * 2;
        params.mem_buffer = nullptr;
        params.no_alloc   = true;
        ggml_context* ctx = ggml_init(params);
        if (ctx == nullptr) {
            return false;
        }

        ggml_tensor* op_tensor = nullptr;
        if (op == GGML_OP_GET_ROWS) {
            ggml_tensor* indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            op_tensor            = ggml_get_rows(ctx, &probe, indices);
        } else if (op == GGML_OP_CUSTOM) {
            op_tensor         = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
            op_tensor->op     = op;
            op_tensor->src[0] = &probe;
        }
        if (op_tensor == nullptr) {
            ggml_free(ctx);
            return false;
        }

        probe.buffer = ggml_backend_buft_alloc_buffer(buft, 0);
        if (probe.buffer == nullptr) {
            ggml_free(ctx);
            return false;
        }
        bool supported = ggml_backend_dev_supports_op(device, op_tensor);
        ggml_backend_buffer_free(probe.buffer);
        ggml_free(ctx);
        return supported;
    }

    Residency::Residency(MergeFactory merges)
        : merges_(std::move(merges)) {}

    Residency::~Residency() {
        release_all();
    }

    void Residency::remove_resource(const Resource& resource) {
        resources_.erase(std::remove(resources_.begin(), resources_.end(), &resource), resources_.end());
    }

    void Residency::set_shared_weights(Resource& resource, std::string key) {
        if (resource.id != 0 && resource.shared_weights_key_ != key) {
            if (!key.empty())
                ++shared_weight_resources_[key];
            if (!resource.shared_weights_key_.empty()) {
                const auto old = shared_weight_resources_.find(resource.shared_weights_key_);
                if (--old->second == 0)
                    shared_weight_resources_.erase(old);
            }
        }
        resource.shared_weights_key_ = std::move(key);
    }

    bool Residency::tensor_shape_supports_split_buffer(const ggml_tensor* tensor) {
        return tensor != nullptr &&
               tensor->view_src == nullptr &&
               ggml_is_contiguous(tensor) &&
               ggml_n_dims(tensor) == 2 &&
               tensor->ne[0] >= 256 &&
               tensor->ne[1] >= 256;
    }

    ggml_backend_buffer_type_t Residency::split_buffer_type_for(const TensorState& state) {
        if (!tensor_shape_supports_split_buffer(state.tensor)) {
            return nullptr;
        }
        return state.split_buffer_type;
    }

    bool Residency::unregister(const std::unordered_set<TensorState*>& target_states,
                                                size_t* registered_tensor_size,
                                                bool keep_registration) {
        size_t released_size = 0;
        for (auto& state : store_.tensor_states()) {
            if (state == nullptr || target_states.count(state.get()) == 0) {
                continue;
            }
            if (state->pin_count() > 0) {
                LOG_ERROR("weight residency cannot unregister active %s tensor '%s'",
                          model_component_name(state->component),
                          state->name.c_str());
                return false;
            }
            if (state->tensor != nullptr) {
                released_size += ggml_nbytes(state->tensor);
            }
        }

        if (target_states.empty()) {
            return true;
        }

        std::vector<ParamsStorageBlock*> storage_blocks_to_release;
        std::unordered_set<TensorState*> affected_storage_states;
        for (const auto& block : store_.storage_blocks()) {
            if (block == nullptr) {
                continue;
            }
            bool has_target_state = false;
            for (TensorState* state : block->states) {
                if (state != nullptr && target_states.count(state) > 0) {
                    has_target_state = true;
                    break;
                }
            }
            if (!has_target_state) {
                continue;
            }
            if (!block->shared ||
                std::all_of(block->states.begin(), block->states.end(), [&](auto* state) { return target_states.count(state); }))
                storage_blocks_to_release.push_back(block.get());
            for (TensorState* state : block->states) {
                if (state != nullptr && (!block->shared || target_states.count(state))) {
                    affected_storage_states.insert(state);
                }
            }
        }

        prefetcher_.invalidate([&](TensorState* state) {
            return target_states.count(state) || affected_storage_states.count(state);
        });
        // An idle staging block must be released as a whole before unregistering any member.
        auto staging_states = target_states;
        for (const auto& block : store_.compute_blocks()) {
            const bool intersects = std::any_of(block->staged_tensors.begin(), block->staged_tensors.end(), [&](const auto& entry) {
                return entry.first && target_states.count(entry.first);
            });
            const bool idle       = std::all_of(block->staged_tensors.begin(), block->staged_tensors.end(), [](const auto& entry) {
                return !entry.first || entry.first->pin_count() == 0;
            });
            if (intersects && idle)
                for (const auto& entry : block->staged_tensors)
                    if (entry.first)
                        staging_states.insert(entry.first);
        }
        store_.release_compute_staging_blocks(false, &staging_states);

        // A target whose staging block another weight still pins keeps its staged copy.
        auto active_states = affected_storage_states;
        active_states.insert(target_states.begin(), target_states.end());
        for (TensorState* state : active_states) {
            if (state == nullptr) {
                continue;
            }
            if (state->pin_count() > 0 || state->staged()) {
                LOG_ERROR("weight residency cannot unregister %s while tensor '%s' is active",
                          model_component_name(state->component),
                          state->name.c_str());
                return false;
            }
        }

        for (ParamsStorageBlock* block : storage_blocks_to_release) {
            if (block != nullptr) {
                store_.free_params_storage_block(*block);
                store_.erase_params_storage_block(block);
            }
        }
        store_.leave_shared_blocks(target_states);

        resolved_tensor_states_.clear();
        if (keep_registration) {
            for (auto* state : target_states) {
                state->tensor->buffer = nullptr;
                state->tensor->data   = nullptr;
                state->tensor->extra  = nullptr;
                store_.forget(*state);
            }
            return true;
        }
        for (auto* state : target_states) {
            if (state->lora_int8_partner) {
                state->lora_int8_partner->lora_int8_partner = nullptr;
                state->lora_int8_partner                    = nullptr;
            }
        }
        store_.remove_states(target_states);

        if (registered_tensor_size != nullptr) {
            if (released_size > *registered_tensor_size) {
                *registered_tensor_size = 0;
            } else {
                *registered_tensor_size -= released_size;
            }
        }
        return true;
    }

    size_t Residency::next_weight_use(const TensorState& state) const {
        if (planned_next_use_.empty())
            return 0;
        const auto found = planned_next_use_.find(state.resource->shared_weights_key_);
        return found == planned_next_use_.end() ? SIZE_MAX : found->second;
    }

    bool Residency::load_eagerly(const Resource& resource) {
        // Eager loading only moves file reads ahead. Weights take the highest location on their
        // residency chain with free capacity and never reclaim resident weights; the rest load on use.
        constexpr size_t compute_reserve = 2048ULL * 1024 * 1024;
        std::map<ggml_backend_t, size_t> device_bytes;
        size_t host_bytes = 0;
        size_t candidates = 0;
        std::vector<TensorState*> placed;
        for (const auto& state : store_.tensor_states()) {
            if (state->resource != &resource || should_ignore(*state) || state->sources.empty() ||
                state->loaded() || state->staged())
                continue;
            ++candidates;
            if (state->split_buffer_type) {
                // The row split is not known yet, so every participant must have room for the whole weight.
                const auto buft = params_buffer_type_for(*state);
                if (!buft)
                    return false;
                const size_t bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, state->tensor), ggml_backend_buft_get_alignment(buft));
                const auto devices = split_devices_for({state.get()});
                const bool fits    = !devices.empty() && std::all_of(devices.begin(), devices.end(), [&](const auto& device) {
                    return check_capacity({device.first, 0, device_bytes[device.first] + bytes + compute_reserve, 0, device.second}, {},
                                          DeviceMemoryCheck::Inspect)
                        .fits();
                });
                if (fits) {
                    for (const auto& device : devices)
                        device_bytes[device.first] += bytes;
                    placed.push_back(state.get());
                }
                continue;
            }
            if (state->tensor->view_src || !state->compute_backend) {
                placed.push_back(state.get());
                continue;
            }
            for (auto backend = home_backend(*state); backend; backend = next_residency_backend(*state, backend)) {
                const auto buft = params_buffer_type_for(*state, backend);
                if (!buft)
                    return false;
                const size_t bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, state->tensor), ggml_backend_buft_get_alignment(buft));
                bool fits          = false;
                if (ggml_backend_buft_is_host(buft)) {
                    size_t available = 0;
                    fits             = fits_host_capacity(host_bytes + bytes, true, 0, available);
                    if (fits)
                        host_bytes += bytes;
                } else {
                    auto& pending = device_bytes[backend];
                    fits          = check_capacity({backend, 0, pending + bytes + compute_reserve}, {}, DeviceMemoryCheck::Inspect).fits();
                    if (fits)
                        pending += bytes;
                }
                if (fits) {
                    store_.move_to(*state, backend);
                    placed.push_back(state.get());
                    break;
                }
            }
        }
        if (placed.size() != candidates)
            LOG_VERBOSE("weight residency eagerly loaded %zu weight tensors; the rest load on first use", placed.size());
        return load_tensors_to_params_backend(placed) == AllocStatus::Success;
    }

    AllocStatus Residency::load_tensors_to_params_backend(const std::vector<TensorState*>& states, bool recoverable) {
        std::vector<TensorState*> need_load;
        need_load.reserve(states.size());
        for (TensorState* state : states) {
            if (state == nullptr || should_ignore(*state) || (state->sources.empty() && is_optional_missing_tensor(state->name))) {
                continue;
            }
            if (!state->metadata_validated) {
                if (!validate_tensor(*state)) {
                    return AllocStatus::Failed;
                }
                state->metadata_validated = true;
            }
            if (!state->loaded() && !state->staged()) {
                need_load.push_back(state);
            }
        }
        reuse_shared_weights(need_load);
        const auto stages_from_file = [](const TensorState* state) { return state->param_source() == ParamSource::ModelFile; };
        need_load.erase(std::remove_if(need_load.begin(), need_load.end(), stages_from_file), need_load.end());
        if (need_load.empty()) {
            return AllocStatus::Success;
        }

        std::vector<ParamsStorageBlock*> created_storage_blocks;
        auto discard_created = [&] {
            for (ParamsStorageBlock* block : created_storage_blocks) {
                if (block != nullptr) {
                    store_.free_params_storage_block(*block);
                    store_.erase_params_storage_block(block);
                }
            }
        };
        if (!mmap_params(need_load, created_storage_blocks)) {
            discard_created();
            return AllocStatus::Failed;
        }

        std::vector<TensorState*> need_alloc;
        need_alloc.reserve(need_load.size());
        for (TensorState* state : need_load) {
            if (state->tensor != nullptr && state->tensor->data == nullptr && state->tensor->view_src == nullptr) {
                need_alloc.push_back(state);
            }
        }

        auto status = alloc_params_buffers(need_alloc, states, created_storage_blocks, recoverable);
        need_load.erase(std::remove_if(need_load.begin(), need_load.end(), stages_from_file), need_load.end());
        if (status == AllocStatus::Success && !load_tensors(need_load, need_alloc))
            status = AllocStatus::Failed;
        if (status != AllocStatus::Success) {
            discard_created();
            return status;
        }
        struct PrepareStats {
            size_t bytes   = 0;
            size_t tensors = 0;
            size_t blocks  = 0;
        };
        std::map<ggml_backend_buffer_type_t, PrepareStats> prepared;
        for (ParamsStorageBlock* block : created_storage_blocks) {
            if (block != nullptr && block->buffer != nullptr) {
                auto& stats = prepared[ggml_backend_buffer_get_type(block->buffer)];
                stats.bytes += ggml_backend_buffer_get_size(block->buffer);
                stats.tensors += block->states.size();
                ++stats.blocks;
            }
        }
        for (const auto& entry : prepared) {
            log_printf(sd::compact_segment_logs() ? SD_LOG_DEBUG : SD_LOG_VERBOSE, __FILE__, __LINE__,
                       "weight residency prepared params backend buffers (%6.2f MB, %zu tensors, %zu blocks, %s) on %s",
                       entry.second.bytes / (1024.f * 1024.f),
                       entry.second.tensors, entry.second.blocks,
                       ggml_backend_buft_is_host(entry.first) ? "RAM" : "VRAM",
                       ggml_backend_buft_name(entry.first));
        }

        std::set<std::string_view> shared_groups;
        bool shared_loras = false;
        for (auto* state : need_load) {
            if (!state->resource->shared_weights_key_.empty()) {
                shared_groups.insert(state->resource->shared_weights_key_);
                shared_loras |= state->component == ModelComponent::LoRA;
            }
        }
        if (!shared_groups.empty()) {
            std::vector<TensorState*> share;
            for (const auto& state : store_.tensor_states()) {
                if (!state->loaded() && !state->staged() && state->metadata_validated &&
                    (shared_groups.count(state->resource->shared_weights_key_) != 0 ||
                     (shared_loras && state->component == ModelComponent::LoRA)))
                    share.push_back(state.get());
            }
            // A sibling can outlive the runner that first read the shared weights.
            reuse_shared_weights(share);
        }

        return AllocStatus::Success;
    }

    bool Residency::has_lora_int8_pair(const TensorState& state) {
        return state.lora_int8_partner &&
               state.resource->lora_targets_.count(state.is_int8_weight ? state.name : state.lora_int8_partner->name) != 0;
    }

    bool Residency::needs_lora_staging(const TensorState& state) {
        return state.component != ModelComponent::LoRA &&
               (has_lora_int8_pair(state) || (!state.resource->shared_weights_key_.empty() &&
                                              state.resource->lora_targets_.count(state.name) != 0));
    }

    bool Residency::compute_params_resident(const TensorState& state) {
        return state.staged() ||
               (state.param_source() == ParamSource::Backend && state.compute_backend == state.params_backend() &&
                !needs_lora_staging(state) && state.loaded());
    }

    const CachedLoraWeight* Residency::reusable_lora_weight(const TensorState& state) {
        auto current = [](const TensorState& tensor) {
            const auto* cached = tensor.cached_lora().get();
            return cached && cached->lora_epoch == tensor.resource->current_lora_epoch_ &&
                           cached->compute_backend == tensor.compute_backend
                       ? cached
                       : nullptr;
        };
        const auto* cached = current(state);
        if (cached && has_lora_int8_pair(state) && !current(*state.lora_int8_partner)) {
            return nullptr;
        }
        return cached;
    }

    bool Residency::preserves_batch_merge(TensorState& state) const {
        return lora_batch_spills_ && lora_batch_spills_->count(&state) &&
               state.applied_epoch() == state.resource->current_lora_epoch_;
    }

    bool Residency::cache_merged_lora_weights(const ComputeStagingBlock& block) {
        if (!block.buffer || ggml_backend_buffer_is_host(block.buffer)) {
            return true;
        }
        auto merged_in_block = [&](const TensorState& state) {
            return state.tensor && !state.tensor->view_src && state.tensor->buffer == block.buffer &&
                   state.storage_epoch() != state.applied_epoch() &&
                   state.applied_epoch() == state.resource->current_lora_epoch_;
        };
        std::vector<TensorState*> states;
        for (const auto& [state, _] : block.staged_tensors) {
            if (!state || !merged_in_block(*state) || reusable_lora_weight(*state))
                continue;
            const bool spill = lora_batch_spills_ && lora_batch_spills_->count(state);
            if (!spill && (lora_batch_spills_ || state->residency_mode == ResidencyMode::Disk))
                continue;
            if (has_lora_int8_pair(*state) && !merged_in_block(*state->lora_int8_partner)) {
                if (spill)
                    return false;
                continue;
            }
            states.push_back(state);
        }
        if (states.empty()) {
            return true;
        }

        struct HostBlock {
            BackendBuffer buffer{nullptr, ggml_backend_buffer_free};
            HostPin pin;
            std::vector<CachedLoraWeight> weights;

            ~HostBlock() { pin.wait_upload(); }
        };
        auto host = std::make_shared<HostBlock>();
        host->weights.resize(states.size());
        HostWeightCopies copies;
        for (size_t i = 0; i < states.size(); ++i) {
            auto& weight           = host->weights[i];
            weight.compute_backend = states[i]->compute_backend;
            weight.lora_epoch      = states[i]->applied_epoch();
            weight.pin             = &host->pin;
            copies.emplace_back(states[i]->tensor, &weight.tensor);
        }
        auto host_buft = ggml_backend_cpu_buffer_type();
        if (auto device = ggml_backend_get_device(block.compute_backend);
            device && !sd_backend_is_amd_vulkan(device) && !sd_backend_uses_host_registration(block.compute_backend)) {
            if (auto pinned = sd_backend_dev_host_buffer_type(device))
                host_buft = pinned;
        }
        const size_t bytes = weight_copy_bytes(host_buft, copies);
        size_t available   = 0;
        const bool spill   = lora_batch_spills_ != nullptr;
        // A completed batch needs its merged copy back. Outside the merge, caching is optional.
        if (bytes == SIZE_MAX || !(spill ? ensure_host_capacity(bytes, {}, true, 0, HostCapacityPolicy::Optional)
                                         : fits_host_capacity(bytes, true, 0, available)))
            return !spill;
        host->buffer = copy_weights(host_buft, block.compute_backend, copies, bytes);
        if (!host->buffer) {
            return !spill;
        }
        for (size_t i = 0; i < states.size(); ++i) {
            store_.cache_merged(*states[i], std::shared_ptr<const CachedLoraWeight>(host, &host->weights[i]));
        }
        LOG_DEBUG("weight residency cached %.2f MiB of merged LoRA weights in RAM", bytes / (1024.0 * 1024.0));
        return true;
    }

    void Residency::place_first_loads(const DeviceMemoryRequest& request, const std::vector<TensorState*>& states) {
        std::vector<TensorState*> candidates;
        size_t next_use = SIZE_MAX;
        std::unordered_set<ResourceId> resources;
        for (auto* state : states) {
            if (!state || should_ignore(*state) || state->sources.empty() || state->loaded() ||
                state->staged() || state->param_source() != ParamSource::Backend ||
                state->residency_mode == ResidencyMode::Disk || state->split_buffer_type || state->tensor->view_src ||
                state->usage_op == GGML_OP_CUSTOM || has_lora_int8_pair(*state) || needs_lora_staging(*state) ||
                state->params_backend() != home_backend(*state) || sd_backend_is_cpu(state->params_backend()))
                continue;
            candidates.push_back(state);
            next_use = std::min(next_use, next_weight_use(*state));
        }
        if (candidates.empty())
            return;
        for (auto* state : states) {
            if (state)
                resources.insert(reinterpret_cast<ResourceId>(state->resource));
        }
        std::map<ggml_backend_t, std::vector<TensorState*>> by_home;
        for (auto* state : candidates)
            by_home[state->params_backend()].push_back(state);
        const ReclaimScope scope{&resources, next_use};
        // Rechecking capacity after reclaim must still exclude placements not allocated yet.
        size_t host_planned = 0;
        size_t host_left    = 0;
        if (!fits_host_capacity(0, true, 0, host_left))
            host_left = 0;
        for (auto& [home, group] : by_home) {
            const bool compute = ggml_backend_get_device(home) == ggml_backend_get_device(request.compute_backend);
            // The compute device must also hold the request's runtime buffers and remaining weights.
            const auto capacity = compute ? check_capacity(request, states, DeviceMemoryCheck::Reclaimable, false, scope)
                                          : check_capacity({home, request.owner_id}, group, DeviceMemoryCheck::Reclaimable, false, scope);
            if (capacity.fits(true))
                continue;
            // Placing new weights in their params backend would displace resident weights.
            // In order, each weight goes to RAM while it has room, otherwise its compute copy reads the model file.
            for (auto* state : group) {
                const auto host   = next_residency_backend(*state, home);
                const auto buft   = host ? params_buffer_type_for(*state, host) : nullptr;
                const bool ram    = buft && ggml_backend_buft_is_host(buft);
                const size_t size = ram ? GGML_PAD(ggml_backend_buft_get_alloc_size(buft, state->tensor), ggml_backend_buft_get_alignment(buft)) : 0;
                while (ram && size > host_left && prefetcher_.reclaim_model()) {
                    fits_host_capacity(host_planned, true, 0, host_left);
                    host_left -= std::min(host_planned, host_left);
                }
                // A compute device without support for the weight's op reads it from RAM, as
                // params_buffer_type_for() would place it, so it cannot read the model file directly.
                const bool supported = device_supports_param_op(ggml_backend_get_device(state->compute_backend), state->tensor,
                                                                state->usage_op, ggml_backend_get_default_buffer_type(state->compute_backend));
                if (ram && (size <= host_left || !supported)) {
                    host_left -= std::min(size, host_left);
                    host_planned += std::min(size, SIZE_MAX - host_planned);
                    store_.move_to(*state, host);
                } else if (!supported) {
                    continue;
                } else {
                    store_.move_to(*state, state->compute_backend);
                    store_.read_from_file(*state, true);
                }
            }
            LOG_DEBUG("weight residency placed %zu new weight tensors below %s to keep resident weights",
                      group.size(), ggml_backend_name(home));
        }
    }

    ggml_backend_t Residency::host_backend_for(const TensorState& state) const {
        if (state.preferred_backend && sd_backend_is_cpu(state.preferred_backend)) {
            return state.preferred_backend;
        }
        if (!host_backend_) {
            host_backend_.reset(sd_backend_cpu_init());
        }
        return host_backend_.get();
    }

    bool Residency::prefers_compute_residency(const TensorState& state) const {
        const auto home = home_backend(state);
        return state.residency_mode != ResidencyMode::Disk &&
               (!home || !state.compute_backend || ggml_backend_get_device(home) == ggml_backend_get_device(state.compute_backend));
    }

    ggml_backend_t Residency::next_residency_backend(const TensorState& state, ggml_backend_t from) const {
        const auto home = home_backend(state);
        if (!from || !home) {
            return nullptr;
        }
        // params backend -> RAM -> model file
        std::vector<ggml_backend_t> chain{home};
        const bool disk = state.residency_mode == ResidencyMode::Disk;
        // A mapped model file already serves reloads from the page cache.
        const bool mapped = state.resource->enable_mmap_ && state.sources.size() == 1 && state.source_file == 0;
        if (!disk && !mapped && !sd_backend_is_cpu(home)) {
            chain.push_back(host_backend_for(state));
        }
        const auto device = ggml_backend_get_device(from);
        for (size_t i = 0; i + 1 < chain.size(); ++i) {
            const bool same = sd_backend_is_cpu(from) ? sd_backend_is_cpu(chain[i]) : ggml_backend_get_device(chain[i]) == device;
            if (same) {
                return chain[i + 1];
            }
        }
        return nullptr;
    }

    AllocStatus Residency::stage_tensors_to_compute_backend(const std::vector<TensorState*>& states) {
        std::map<std::tuple<ggml_backend_t, ggml_backend_buffer_type_t, Resource*, ModelLoader::FileId>, std::vector<TensorState*>> states_by_staging_target;
        for (TensorState* state : states) {
            if (state == nullptr || should_ignore(*state) || (state->sources.empty() && is_optional_missing_tensor(state->name))) {
                continue;
            }
            if (state->compute_backend == nullptr) {
                LOG_ERROR("weight residency compute backend is null for tensor '%s'", state->name.c_str());
                return AllocStatus::Failed;
            }
            if (state->params_backend() == nullptr) {
                LOG_ERROR("weight residency params backend is null for tensor '%s'", state->name.c_str());
                return AllocStatus::Failed;
            }
            // Custom CPU operators must retain host weights even when the runner uses a GPU.
            if (state->staged() ||
                (!needs_lora_staging(*state) &&
                 (state->usage_op == GGML_OP_CUSTOM ||
                  (state->param_source() == ParamSource::Backend && state->compute_backend == state->params_backend())))) {
                if (!state->staged() && !state->tensor->data) {
                    LOG_ERROR("weight residency tensor '%s' is not loaded to params backend", state->name.c_str());
                    return AllocStatus::Failed;
                }
                continue;
            }
            if (state->tensor == nullptr ||
                (state->param_source() != ParamSource::ModelFile &&
                 (!state->loaded() || state->tensor->data == nullptr))) {
                LOG_ERROR("weight residency tensor '%s' is not loaded to params backend", state->name.c_str());
                return AllocStatus::Failed;
            }
            ggml_backend_buffer_type_t staging_buft = split_buffer_type_for(*state);
            if (staging_buft == nullptr) {
                staging_buft = ggml_backend_get_default_buffer_type(state->compute_backend);
            }
            states_by_staging_target[{state->compute_backend, staging_buft, state->resource, state->source_file}].push_back(state);
        }

        for (const auto& pair : states_by_staging_target) {
            ggml_backend_t compute_backend                 = std::get<0>(pair.first);
            ggml_backend_buffer_type_t staging_buft        = std::get<1>(pair.first);
            const std::vector<TensorState*>& target_states = pair.second;
            if (target_states.empty()) {
                continue;
            }

            const size_t alignment = ggml_backend_buft_get_alignment(staging_buft);
            size_t backend_limit   = ggml_backend_buft_get_max_size(staging_buft);
            if (!ggml_backend_buft_is_host(staging_buft) &&
                (backend_limit == 0 || backend_limit > MAX_WEIGHT_BLOCK_BYTES)) {
                backend_limit = MAX_WEIGHT_BLOCK_BYTES;
            }

            if (prefetch_upload_ && !ggml_backend_buft_is_host(staging_buft) &&
                std::all_of(target_states.begin(), target_states.end(), [](const auto* state) {
                    return state->param_source() == ParamSource::Backend && sd_backend_is_cpu(state->params_backend());
                })) {
                prefetch_upload_ = false;
                prefetch_next_model();
            }
            const int64_t t0     = ggml_time_ms();
            size_t staged_bytes  = 0;
            size_t staged_blocks = 0;
            auto stage_chunk     = [&](const std::vector<TensorState*>& chunk, size_t bytes) -> AllocStatus {
                if (chunk.empty()) {
                    return AllocStatus::Success;
                }
                if (ggml_backend_buft_is_host(staging_buft) && !ensure_host_capacity(bytes, states)) {
                    return AllocStatus::AllocFailed;
                }
#ifdef _WIN32
                // WDDM device allocations also consume the system commit budget.
                if (!ggml_backend_buft_is_host(staging_buft) &&
                    sd_backend_is(compute_backend, "CUDA") && !ensure_host_capacity(0, states, false, bytes)) {
                    return AllocStatus::AllocFailed;
                }
#endif
                if (!ggml_backend_buft_is_host(staging_buft) &&
                    (max_vram_.bytes_for_backend(compute_backend) > 0 || std::any_of(chunk.begin(), chunk.end(), [](const auto* state) {
                         return state->param_source() == ParamSource::ModelFile || needs_lora_staging(*state);
                     }))) {
                    std::vector<ggml_tensor*> protected_params;
                    for (auto* state : states)
                        protected_params.push_back(state->tensor);
                    // prepare() loads released weights of this request again after staging.
                    DeviceMemoryRequest request{compute_backend, 0, bytes};
                    request.reloadable_params = &protected_params;
                    const auto status         = reserve_device_capacity(request, {}, {}, protected_params);
                    if (status != AllocStatus::Success)
                        return status;
                }
                ggml_init_params init_params;
                init_params.mem_size   = std::max<size_t>(1, chunk.size()) * ggml_tensor_overhead();
                init_params.mem_buffer = nullptr;
                init_params.no_alloc   = true;

                auto staging_ctx = std::unique_ptr<ggml_context, decltype(&ggml_free)>(ggml_init(init_params), ggml_free);
                GGML_ASSERT(staging_ctx != nullptr);
                std::vector<std::pair<TensorState*, ggml_tensor*>> staged_tensors;
                staged_tensors.reserve(chunk.size());
                for (TensorState* state : chunk) {
                    ggml_tensor* staging_tensor = ggml_dup_tensor(staging_ctx.get(), state->tensor);
                    ggml_set_name(staging_tensor, state->tensor->name);
                    staged_tensors.push_back({state, staging_tensor});
                }

                auto compute_buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(
                    ggml_backend_alloc_ctx_tensors_from_buft(staging_ctx.get(), staging_buft), ggml_backend_buffer_free);
                if (compute_buffer == nullptr) {
                    const bool host    = ggml_backend_buft_is_host(staging_buft);
                    const auto message = sd_format("weight residency failed to allocate a %zu-byte weight staging buffer on %s",
                                                   bytes, ggml_backend_name(compute_backend));
                    if (host)
                        host_memory_error_ = message;
                    LOG_ERROR("%s", message.c_str());
                    return host ? AllocStatus::AllocFailed : AllocStatus::DeviceAllocFailed;
                }
                ggml_backend_buffer_set_usage(compute_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                auto block = std::make_unique<ComputeStagingBlock>();
                block->compute_backend = compute_backend;
                block->buffer = compute_buffer.get();
                block->staging_ctx = staging_ctx.get();
                block->staged_tensors = std::move(staged_tensors);
                ReadBatch load;
                std::vector<uint64_t> epochs;
                epochs.reserve(block->staged_tensors.size());
                for (const auto& [state, destination] : block->staged_tensors) {
                    const auto* cached = reusable_lora_weight(*state);
                    if (!cached && state->param_source() == ParamSource::ModelFile) {
                        load.read(read_target(*state, destination), prefetcher_.host_copy(*state));
                        epochs.push_back(UINT64_MAX);
                    } else {
                        const auto& source = cached ? cached->tensor : *state->tensor;
                        auto* pin = state->host_pin(cached);
                        if (pin)
                            pin_host(*state, source.buffer, *pin);
                        if (pin && pin->registered_for(compute_backend) &&
                            WeightTransfer::submit_registered(compute_backend, source, *destination, false))
                            ggml_backend_synchronize(compute_backend);
                        else
                            load.copy(source, *destination);
                        epochs.push_back(cached ? cached->lora_epoch : state->storage_epoch());
                    }
                }
                if (!load.run())
                    return AllocStatus::Failed;
                ggml_backend_synchronize(compute_backend);
                staged_bytes += ggml_backend_buffer_get_size(compute_buffer.get());
                ++staged_blocks;
                store_.commit_compute(std::move(block), epochs);
                compute_buffer.release();
                staging_ctx.release();
                return AllocStatus::Success;
            };

            std::vector<TensorState*> chunk;
            size_t chunk_size = 0;
            for (TensorState* state : target_states) {
                auto* partner = has_lora_int8_pair(*state) ? state->lora_int8_partner : nullptr;
                if (partner && !state->is_int8_weight)
                    continue;
                size_t tensor_size = GGML_PAD(
                    ggml_backend_buft_get_alloc_size(staging_buft, state->tensor), alignment);
                if (partner) {
                    // Evict and reload the merged weight and its scale together.
                    const size_t scale_size = GGML_PAD(ggml_backend_buft_get_alloc_size(staging_buft, partner->tensor), alignment);
                    tensor_size += std::min(scale_size, SIZE_MAX - tensor_size);
                }
                if (!chunk.empty() && backend_limit > 0 &&
                    tensor_size > backend_limit - std::min(chunk_size, backend_limit)) {
                    if (const auto status = stage_chunk(chunk, chunk_size); status != AllocStatus::Success) {
                        return status;
                    }
                    chunk.clear();
                    chunk_size = 0;
                }
                chunk.push_back(state);
                if (partner)
                    chunk.push_back(partner);
                chunk_size = tensor_size > SIZE_MAX - chunk_size ? SIZE_MAX : chunk_size + tensor_size;
            }
            if (const auto status = stage_chunk(chunk, chunk_size); status != AllocStatus::Success) {
                return status;
            }
            log_printf(sd::compact_segment_logs() ? SD_LOG_DEBUG : SD_LOG_VERBOSE, __FILE__, __LINE__,
                       "weight residency staged compute params (%6.2f MB, %zu tensors, %zu blocks) to %s, taking %.2fs",
                       staged_bytes / (1024.f * 1024.f),
                       target_states.size(), staged_blocks, ggml_backend_name(compute_backend),
                       (ggml_time_ms() - t0) / 1000.f);
        }

        return AllocStatus::Success;
    }

    void Residency::add_weights(std::vector<std::unique_ptr<TensorState>> states) {
        clear_resolved();
        for (auto& state : states) {
            store_.reset_location(*state);
            store_.add_state(std::move(state));
        }
    }

    bool Residency::relocate(const std::unordered_set<TensorState*>& states, ggml_backend_t backend, ResidencyMode mode) {
        if (!states.empty() && !unregister(states, nullptr, true))
            return false;
        for (auto* state : states) {
            state->preferred_backend             = backend;
            state->residency_mode                = mode;
            state->params_follow_compute_backend = mode == ResidencyMode::Disk;
            store_.reset_location(*state);
        }
        return true;
    }

    void Residency::drop_merged_caches(const Resource& resource) {
        for (auto& state : store_.tensor_states()) {
            if (state->resource == &resource)
                store_.drop_merged_cache(*state);
        }
    }

    void Residency::reset_merges(const Resource& resource) {
        // The LoRA targets decide which INT8 scales resolve with their weights.
        clear_resolved();
        std::unordered_set<TensorState*> affected;
        for (auto& state : store_.tensor_states()) {
            if (state->resource != &resource || state->component == ModelComponent::LoRA) {
                continue;
            }
            store_.drop_merged_cache(*state);
            if (state->applied_epoch() != UINT64_MAX) {
                affected.insert(state.get());
            }
        }
        if (!resource.shared_weights_key_.empty()) {
            std::vector<ComputeStagingBlock*> stale;
            for (const auto& block : store_.compute_blocks()) {
                if (std::any_of(block->staged_tensors.begin(), block->staged_tensors.end(),
                                [&](const auto& item) { return affected.count(item.first) != 0; }))
                    stale.push_back(block.get());
            }
            for (auto* block : stale)
                store_.release_compute(block);
        } else {
            invalidate_sources(affected);
        }
    }

    bool Residency::should_ignore(const TensorState& state) const {
        if (state.resource->id != 0 || state.resource->model_sources_.count(state.source_file) != 0) {
            return false;
        }
        for (const auto& ignore_prefix : ignored_prefixes_) {
            if (starts_with(state.name, ignore_prefix)) {
                return true;
            }
        }
        return false;
    }

    bool Residency::is_optional_missing_tensor(const std::string& name) const {
        return name.find("cond_stage_model.transformer.text_model.encoder.layers.23.") != std::string::npos ||
               name.find("alphas_cumprod") != std::string::npos;
    }

    bool Residency::validate_tensor(const TensorState& state) const {
        if (state.tensor == nullptr || should_ignore(state) || (state.sources.empty() && is_optional_missing_tensor(state.name))) {
            return true;
        }

        if (state.sources.empty()) {
            LOG_ERROR("%s tensor '%s' not in model metadata", model_component_name(state.component), state.name.c_str());
            return false;
        }

        TensorStorage tensor_storage = state.sources.front();
        if (state.sources.size() > 1) {
            const int dim = tensor_storage.n_dims - 1;
            if (dim < 0 || dim >= GGML_MAX_DIMS) {
                return false;
            }
            tensor_storage.ne[dim] = 0;
            for (const auto& part : state.sources) {
                if (part.n_dims != tensor_storage.n_dims || part.ne[dim] < 0 ||
                    part.ne[dim] > state.tensor->ne[dim] - tensor_storage.ne[dim]) {
                    LOG_ERROR("invalid tensor part '%s' for '%s'", part.name.c_str(), state.name.c_str());
                    return false;
                }
                for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                    if (i != dim && part.ne[i] != tensor_storage.ne[i]) {
                        LOG_ERROR("incompatible tensor part '%s' for '%s'", part.name.c_str(), state.name.c_str());
                        return false;
                    }
                }
                tensor_storage.ne[dim] += part.ne[dim];
            }
        }
        if (state.tensor->ne[0] != tensor_storage.ne[0] ||
            state.tensor->ne[1] != tensor_storage.ne[1] ||
            state.tensor->ne[2] != tensor_storage.ne[2] ||
            state.tensor->ne[3] != tensor_storage.ne[3]) {
            LOG_ERROR(
                "%s tensor '%s' has wrong shape in model metadata: got [%d, %d, %d, %d], expected [%d, %d, %d, %d]",
                model_component_name(state.component),
                state.name.c_str(),
                (int)tensor_storage.ne[0], (int)tensor_storage.ne[1], (int)tensor_storage.ne[2], (int)tensor_storage.ne[3],
                (int)state.tensor->ne[0], (int)state.tensor->ne[1], (int)state.tensor->ne[2], (int)state.tensor->ne[3]);
            return false;
        }
        return true;
    }

    bool Residency::mmap_params(const std::vector<TensorState*>& states,
                                   std::vector<ParamsStorageBlock*>& created_storage_blocks) {
        // A GPU that computes on mmapped params in place cannot address a CPU buffer, and nothing
        // stages them for it, so they are mapped through a buffer of that GPU's device.
        struct MmapGroup {
            std::map<std::string, ggml_tensor*> candidates;
            std::map<std::string, TensorState*> states;
        };
        std::map<std::pair<Resource*, ggml_backend_dev_t>, MmapGroup> groups;
        for (TensorState* state : states) {
            if (state == nullptr || !can_mmap_storage(*state) || state->tensor == nullptr ||
                state->tensor->data != nullptr || state->tensor->view_src != nullptr) {
                continue;
            }
            ggml_backend_dev_t device = nullptr;
            if (!sd_backend_is_cpu(state->compute_backend) && !sd_backend_is_cpu(state->params_backend())) {
                device = ggml_backend_get_device(state->compute_backend);
            }
            MmapGroup& group              = groups[{state->resource, device}];
            group.candidates[state->name] = state->tensor;
            group.states[state->name]     = state;
        }

        for (auto& [target, group] : groups) {
            auto [resource, device] = target;
            // Device buffers wrap read-only mappings only; params that LoRAs are merged into in place
            // are loaded instead.
            if (device != nullptr && resource->writable_mmap_) {
                continue;
            }
            auto mmap_store = map_weights(resource->model_loader_, group.candidates, resource->writable_mmap_, device);
            if (mmap_store.empty()) {
                continue;
            }

            auto block                = std::make_unique<ParamsStorageBlock>();
            block->mmap_tensor_stores = std::move(mmap_store);
            ParamsStorageBlock* raw   = block.get();
            for (const auto& pair : group.states) {
                TensorState* state = pair.second;
                if (state != nullptr && state->tensor != nullptr && state->tensor->data != nullptr) {
                    block->states.push_back(state);
                }
            }

            if (!block->states.empty()) {
                store_.add_storage(std::move(block));
                created_storage_blocks.push_back(raw);
            }
        }
        return true;
    }

    bool Residency::can_mmap_storage(const TensorState& state) const {
        if (state.sources.size() > 1 || state.source_file != 0 || !state.resource->enable_mmap_ || state.residency_mode != ResidencyMode::ParamBackend) {
            return false;
        }
        if (state.compute_backend == nullptr || state.params_backend() == nullptr) {
            return false;
        }
        if (max_ram_bytes_ != 0 && state.resource->writable_mmap_) {
            return false;
        }
        return sd_backend_is_cpu(state.compute_backend) ||
               sd_backend_is_cpu(state.params_backend()) ||
               backend_supports_host_buffer(state.compute_backend);
    }

    AllocStatus Residency::alloc_params_buffers(const std::vector<TensorState*>& states,
                                                const std::vector<TensorState*>& required_states,
                                                std::vector<ParamsStorageBlock*>& created_storage_blocks,
                                                bool recoverable) {
        // Originals of merged weights get blocks of their own: once merged, compute reads only their
        // merged copies, so reclaim can release the whole block without touching weights still read in place.
        std::map<std::tuple<ggml_backend_buffer_type_t, int, Resource*, ModelLoader::FileId, bool>, std::vector<TensorState*>> states_by_buffer_type;
        std::vector<ggml_tensor*> protected_params;
        std::vector<std::pair<TensorState*, size_t>> host_weights;
        size_t host_bytes = 0;
        for (TensorState* state : states) {
            if (state == nullptr || state->tensor == nullptr) {
                continue;
            }
            ggml_backend_buffer_type_t params_buft = params_buffer_type_for(*state);
            if (params_buft == nullptr) {
                return AllocStatus::Failed;
            }
            if (ggml_backend_buft_is_host(params_buft)) {
                const size_t bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(params_buft, state->tensor),
                                              ggml_backend_buft_get_alignment(params_buft));
                host_bytes += std::min(bytes, SIZE_MAX - host_bytes);
                host_weights.emplace_back(state, bytes);
            }
            states_by_buffer_type[{params_buft, static_cast<int>(state->residency_mode), state->resource, state->source_file,
                                   needs_lora_staging(*state)}]
                .push_back(state);
        }
        size_t host_left = 0;
        if (host_bytes > 0 && !make_room_for_host_weights(host_bytes, host_left)) {
            // Reserve RAM for tensors the compute device cannot read directly from a device buffer.
            std::unordered_set<const ggml_tensor*> view_bases;
            for (auto* state : required_states) {
                for (auto* source = state && state->tensor ? state->tensor->view_src : nullptr; source; source = source->view_src)
                    view_bases.insert(source);
            }
            std::vector<std::pair<TensorState*, size_t>> file_candidates;
            host_bytes = 0;
            for (const auto& [state, bytes] : host_weights) {
                auto compute = state->compute_backend;
                if (sd_backend_is_cpu(state->params_backend()) && compute && !sd_backend_is_cpu(compute) &&
                    !state->sources.empty() && !state->split_buffer_type && state->usage_op != GGML_OP_CUSTOM &&
                    !view_bases.count(state->tensor)) {
                    const auto buft = ggml_backend_get_default_buffer_type(compute);
                    if (buft && !ggml_backend_buft_is_host(buft) &&
                        device_supports_param_op(ggml_backend_get_device(compute), state->tensor, state->usage_op, buft)) {
                        file_candidates.emplace_back(state, bytes);
                        continue;
                    }
                }
                host_bytes += std::min(bytes, SIZE_MAX - host_bytes);
            }
            host_left -= std::min(host_left, host_bytes);
            for (const auto& [state, bytes] : file_candidates) {
                if (bytes <= host_left) {
                    host_bytes += bytes;
                    host_left -= bytes;
                } else {
                    store_.move_to(*state, state->compute_backend);
                    store_.read_from_file(*state, true);
                }
            }
            for (auto& [key, group] : states_by_buffer_type) {
                if (ggml_backend_buft_is_host(std::get<0>(key))) {
                    group.erase(std::remove_if(group.begin(), group.end(), [](const auto* state) {
                                    return state->param_source() == ParamSource::ModelFile;
                                }),
                                group.end());
                }
            }
        }
        if (host_bytes > 0 && !ensure_host_capacity(host_bytes, required_states))
            return AllocStatus::AllocFailed;
        for (auto* state : required_states) {
            if (state)
                protected_params.push_back(state->tensor);
        }

        for (const auto& pair : states_by_buffer_type) {
            ggml_backend_buffer_type_t params_buft  = std::get<0>(pair.first);
            const std::vector<TensorState*>& states = pair.second;
            size_t alignment                        = ggml_backend_buft_get_alignment(params_buft);
            size_t max_size                         = ggml_backend_buft_get_max_size(params_buft);
            if (params_buft == ggml_backend_cpu_buffer_type() && !states.empty() &&
                sd_backend_uses_host_registration(states.front()->compute_backend))
                max_size = HOST_WEIGHT_BLOCK_BYTES;
            if (!ggml_backend_buft_is_host(params_buft) &&
                (max_size == 0 || max_size > MAX_WEIGHT_BLOCK_BYTES)) {
                max_size = MAX_WEIGHT_BLOCK_BYTES;
            }

            auto alloc_chunk = [&](const std::vector<TensorState*>& chunk, size_t chunk_size) -> AllocStatus {
                if (chunk.empty() || chunk_size == 0) {
                    return AllocStatus::Success;
                }

                std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> cached_buffer(nullptr, ggml_backend_buffer_free);
                if (!ggml_backend_buft_is_host(params_buft)) {
                    const auto* state      = chunk.front();
                    auto backend           = state->params_backend();
                    const auto& placements = state->resource->split_buffer_limits_;
                    auto placement         = placements.find(params_buft);
                    const auto devices     = placement == placements.end()
                                                 ? std::vector<std::pair<ggml_backend_t, size_t>>{{backend, 0}}
                                                 : placement->second;
                    if (placement == placements.end() && backend != nullptr &&
                        ggml_backend_get_default_buffer_type(backend) == params_buft) {
                        cached_buffer.reset(sd_backend_try_alloc_buffer_from_cache(params_buft, chunk_size));
                    }
                    const size_t reused_bytes = cached_buffer ? chunk_size : 0;
                    for (const auto& [device, limit] : devices) {
                        DeviceMemoryRequest request{device, 0, chunk_size, 0, limit, reused_bytes};
                        request.recoverable = recoverable;
                        const auto status   = device ? reserve_device_capacity(request, {}, {}, protected_params) : AllocStatus::Success;
                        if (status != AllocStatus::Success) {
                            if (recoverable && status == AllocStatus::DeviceAllocFailed) {
                                LOG_INFO("weight residency cannot fit params buffer on %s", ggml_backend_name(device));
                            } else {
                                LOG_ERROR("weight residency cannot fit params buffer on %s", ggml_backend_name(device));
                            }
                            return status;
                        }
                    }
#ifdef _WIN32
                    if (sd_backend_is(backend, "CUDA") && !ensure_host_capacity(0, required_states, false, chunk_size - reused_bytes))
                        return AllocStatus::AllocFailed;
#endif
                }
                ggml_backend_buffer_t buffer = cached_buffer ? cached_buffer.release() : ggml_backend_buft_alloc_buffer(params_buft, chunk_size);
                if (buffer == nullptr) {
                    const bool host    = ggml_backend_buft_is_host(params_buft);
                    const auto message = sd_format("weight residency failed to allocate a %zu-byte weight buffer from %s",
                                                   chunk_size, ggml_backend_buft_name(params_buft));
                    if (host)
                        host_memory_error_ = message;
                    LOG_ERROR("%s", message.c_str());
                    return host ? AllocStatus::AllocFailed : AllocStatus::DeviceAllocFailed;
                }
                ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

                std::vector<ggml_tensor*> initialized_tensors;
                void* base    = ggml_backend_buffer_get_base(buffer);
                size_t offset = aligned_offset(base, 0, ggml_backend_buffer_get_alignment(buffer));
                for (TensorState* state : chunk) {
                    ggml_tensor* tensor     = state->tensor;
                    size_t tensor_size      = GGML_PAD(ggml_backend_buffer_get_alloc_size(buffer, tensor),
                                                       ggml_backend_buffer_get_alignment(buffer));
                    enum ggml_status status = ggml_backend_tensor_alloc(buffer, tensor, static_cast<char*>(base) + offset);
                    if (status != GGML_STATUS_SUCCESS) {
                        LOG_ERROR("weight residency failed to initialize params tensor '%s'", ggml_get_name(tensor));
                        for (ggml_tensor* initialized : initialized_tensors) {
                            initialized->buffer = nullptr;
                            initialized->data   = nullptr;
                            initialized->extra  = nullptr;
                        }
                        LOG_VERBOSE("weight residency releasing params backend buffer (%6.2f MB, %zu tensors, %s)",
                                    ggml_backend_buffer_get_size(buffer) / (1024.f * 1024.f),
                                    initialized_tensors.size(),
                                    ggml_backend_buffer_is_host(buffer) ? "RAM" : "VRAM");
                        ggml_backend_buffer_free(buffer);
                        return AllocStatus::Failed;
                    }
                    initialized_tensors.push_back(tensor);
                    offset += tensor_size;
                }

                auto block    = std::make_unique<ParamsStorageBlock>();
                block->buffer = buffer;
                block->states = chunk;
                created_storage_blocks.push_back(store_.add_storage(std::move(block)));

                return AllocStatus::Success;
            };

            std::vector<TensorState*> chunk;
            size_t chunk_size = 0;
            for (TensorState* state : states) {
                ggml_tensor* tensor = state->tensor;
                size_t tensor_size  = GGML_PAD(ggml_backend_buft_get_alloc_size(params_buft, tensor), alignment);
                // Some backends, e.g. Vulkan, report a preferred chunk size here rather than a
                // hard per-tensor allocation limit. Oversized tensors are allocated alone.
                if (!chunk.empty() && max_size > 0 && chunk_size + tensor_size > max_size) {
                    if (const auto status = alloc_chunk(chunk, chunk_size); status != AllocStatus::Success) {
                        return status;
                    }
                    chunk.clear();
                    chunk_size = 0;
                }
                chunk.push_back(state);
                chunk_size += tensor_size;
            }

            if (const auto status = alloc_chunk(chunk, chunk_size); status != AllocStatus::Success) {
                return status;
            }
        }

        return AllocStatus::Success;
    }

    ReadTarget Residency::read_target(const TensorState& state, ggml_tensor* destination) {
        auto& resource = *state.resource;
        auto source    = resource.model_sources_.find(state.source_file);
        ReadTarget target;
        target.loader      = source == resource.model_sources_.end() ? &resource.model_loader_ : &source->second;
        target.file        = state.source_file;
        target.version     = state.source_version;
        target.use_mmap    = resource.enable_mmap_;
        target.name        = state.name;
        target.sources     = &state.sources;
        target.destination = destination;
        return target;
    }

    bool Residency::load_tensors(const std::vector<TensorState*>& states,
                                    const std::vector<TensorState*>& need_alloc) {
        // Only newly allocated tensors can consume file bytes. Mappings and shared originals
        // can remain bound to storage that must not be overwritten.
        const std::unordered_set<TensorState*> writable(need_alloc.begin(), need_alloc.end());
        ReadBatch load;
        for (auto* state : states) {
            if (state)
                load.read(read_target(*state, state->tensor), writable.count(state) ? prefetcher_.host_copy(*state) : nullptr);
        }
        if (!load.run())
            return false;
        store_.bind_loaded(states);
        return true;
    }

    ggml_backend_buffer_type_t Residency::params_buffer_type_for(const TensorState& state) const {
        return params_buffer_type_for(state, state.params_backend());
    }

    ggml_backend_buffer_type_t Residency::params_buffer_type_for(const TensorState& state, ggml_backend_t params_backend) const {
        if (params_backend == nullptr) {
            LOG_ERROR("weight residency params backend is null for tensor '%s'", state.name.c_str());
            return nullptr;
        }
        ggml_backend_buffer_type_t params_buft = nullptr;
        if (state.compute_backend != nullptr && params_backend != state.compute_backend &&
            sd_backend_is_cpu(params_backend)) {
            // Keeping offloaded weights in Vulkan host buffers can exhaust AMD's GTT.
            ggml_backend_dev_t compute_dev = ggml_backend_get_device(state.compute_backend);
            if (compute_dev != nullptr && !sd_backend_is_amd_vulkan(compute_dev) &&
                !sd_backend_uses_host_registration(state.compute_backend)) {
                params_buft = sd_backend_dev_host_buffer_type(compute_dev);
            }
        } else if (params_backend == state.compute_backend) {
            params_buft = split_buffer_type_for(state);
        }
        if (params_buft == nullptr) {
            params_buft = ggml_backend_get_default_buffer_type(params_backend);
        }
        if (state.usage_op != GGML_OP_NONE &&
            state.compute_backend != nullptr) {
            ggml_backend_dev_t compute_dev = ggml_backend_get_device(state.compute_backend);
            if (device_supports_param_op(compute_dev, state.tensor, state.usage_op, params_buft)) {
                return params_buft;
            }

            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            params_buft                = cpu_dev != nullptr ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
            if (!device_supports_param_op(cpu_dev, state.tensor, state.usage_op, params_buft)) {
                LOG_ERROR("weight residency has no compatible buffer for tensor '%s' used by %s",
                          state.name.c_str(),
                          ggml_op_name(state.usage_op));
                return nullptr;
            }
        }
        return params_buft;
    }

    void Residency::protect_prefetched_states(std::unordered_set<TensorState*>& states) const {
        prefetcher_.collect_protected(states);
    }

    void Residency::release_all() {
        prefetcher_.clear();
        runtime_residencies_.clear();
        runtime_owners_.clear();
        store_.release_all();
    }

    ggml_tensor* Residency::resolve_param_tensor(ggml_tensor* tensor) const {
        for (auto* current = tensor; current != nullptr; current = current->view_src) {
            if (store_.tensor_index().count(current) != 0)
                return current;
        }
        return nullptr;
    }

    std::string Residency::weights_key(ggml_tensor* tensor) const {
        auto* param = resolve_param_tensor(tensor);
        if (param == nullptr)
            return {};
        const auto* state = store_.tensor_index().at(param);
        if (state->resource == nullptr)
            return {};
        if (state->component != ModelComponent::LoRA && !state->resource->shared_weights_key_.empty())
            return state->resource->shared_weights_key_;
        return "#" + std::to_string(state->resource->id);
    }

    bool Residency::resolve(const std::vector<ggml_tensor*>& tensors,
                                                      std::vector<TensorState*>& required_states,
                                                      ggml_backend_t compute_backend) const {
        required_states.clear();
        required_states.reserve(tensors.size());
        auto append_states = [&](const std::vector<TensorState*>& states) {
            for (TensorState* state : states) {
                if (compute_backend == nullptr || state->compute_backend == nullptr ||
                    state->compute_backend == compute_backend) {
                    required_states.push_back(state);
                }
            }
        };
        for (auto it = resolved_tensor_states_.begin(); it != resolved_tensor_states_.end(); ++it) {
            if (it->tensors == tensors) {
                append_states(it->states);
                resolved_tensor_states_.splice(resolved_tensor_states_.begin(), resolved_tensor_states_, it);
                return true;
            }
        }
        std::vector<TensorState*> states;
        states.reserve(tensors.size());
        std::unordered_set<TensorState*> seen;
        seen.reserve(tensors.size());
        bool cacheable = true;
        for (ggml_tensor* tensor : tensors) {
            if (tensor == nullptr) {
                continue;
            }
            auto found = store_.tensor_index().find(tensor);
            // Unregistered views can be rebound without changing the parameter list.
            cacheable &= found != store_.tensor_index().end();
            for (auto view = tensor->view_src; found == store_.tensor_index().end() && view != nullptr; view = view->view_src) {
                found = store_.tensor_index().find(view);
            }
            if (found == store_.tensor_index().end()) {
                LOG_ERROR("weight residency tensor '%s' is not registered", ggml_get_name(tensor));
                return false;
            }
            TensorState* state = found->second;
            if (seen.insert(state).second) {
                states.push_back(state);
            }
            if (has_lora_int8_pair(*state) && seen.insert(state->lora_int8_partner).second) {
                states.push_back(state->lora_int8_partner);
            }
        }
        append_states(states);
        if (cacheable && !tensors.empty()) {
            static constexpr size_t MAX_RESOLVED_LISTS = 4;
            resolved_tensor_states_.push_front({tensors, std::move(states)});
            if (resolved_tensor_states_.size() > MAX_RESOLVED_LISTS) {
                resolved_tensor_states_.pop_back();
            }
        }
        return true;
    }

    bool Residency::assign_compute_backend(const std::vector<ggml_tensor*>& tensors,
                                              ggml_backend_t compute_backend) {
        if (tensors.empty()) {
            return true;
        }
        if (compute_backend == nullptr) {
            LOG_ERROR("weight residency cannot assign tensors to a null compute backend");
            return false;
        }

        std::vector<TensorState*> required_states;
        if (!resolve(tensors, required_states)) {
            return false;
        }

        prefetcher_.clear();
        for (TensorState* state : required_states) {
            if (state == nullptr || state->tensor == nullptr) {
                continue;
            }

            if (state->compute_backend == compute_backend) {
                if (state->params_follow_compute_backend || state->residency_mode == ResidencyMode::Disk)
                    state->preferred_backend = compute_backend;
                continue;
            }
            const auto old_device  = state->compute_backend ? ggml_backend_get_device(state->compute_backend) : nullptr;
            const bool same_device = old_device == ggml_backend_get_device(compute_backend);
            auto on_old_device     = [&] {
                return !same_device && state->params_backend() && !sd_backend_is_cpu(state->params_backend()) &&
                       ggml_backend_get_device(state->params_backend()) == old_device;
            };
            auto evict_copy = [&](ggml_backend_buffer_t buffer) {
                const auto candidates = evictable_compute_backend_blocks(state->compute_backend, {});
                const auto found      = std::find_if(candidates.begin(), candidates.end(),
                                                     [buffer](const auto& block) { return block.buffer == buffer; });
                if (found != candidates.end())
                    evict_compute_backend_block(*found);
            };
            if (state->pin_count() == 0 && state->staged())
                evict_copy(state->compute_copy()->buffer);
            if (state->pin_count() > 0 || state->staged()) {
                LOG_ERROR("weight residency cannot move active tensor '%s' to another compute backend",
                          state->name.c_str());
                return false;
            }
            // Params stored on the previous compute device do not follow it to another device.
            if (state->loaded() && on_old_device()) {
                if (!state->resource->shared_weights_key_.empty())
                    store_.detach_shared_weight(*state);
                if (state->loaded())
                    evict_copy(state->storage_copy()->buffer);
            }
            // Eviction can move loaded weights to RAM; only weights left on the old device block the move.
            if (state->loaded() && on_old_device()) {
                LOG_ERROR("weight residency cannot move loaded tensor '%s' to another params backend",
                          state->name.c_str());
                return false;
            }

            const bool follows = state->params_follow_compute_backend || state->residency_mode == ResidencyMode::Disk;
            const bool home    = state->params_backend() == state->compute_backend;
            store_.drop_merged_cache(*state);
            state->compute_backend = compute_backend;
            if (follows)
                state->preferred_backend = compute_backend;
            if (!state->loaded() || (same_device && home))
                store_.reset_location(*state);
        }

        return true;
    }

    void Residency::finish_compute_backend_usage(const std::vector<TensorState*>& states) {
        if (states.empty()) {
            return;
        }

        std::unordered_set<TensorState*> target_states;
        for (TensorState* state : states) {
            if (state == nullptr || !target_states.insert(state).second) {
                continue;
            }
            store_.release_lease(*state);
        }
    }

    bool Residency::release_after(const std::vector<ggml_tensor*>& tensors, ggml_backend_t backend,
                                  const std::shared_ptr<ggml_backend_event>& event) {
        std::vector<TensorState*> states;
        if (!resolve(tensors, states))
            return false;
        for (const auto* state : states) {
            const auto epoch = state->applied_epoch();
            if (state->resource->applying_loras_ || (epoch != UINT64_MAX && epoch != state->resource->current_lora_epoch_))
                return false;
            if (const auto* copy = state->compute_copy()) {
                if (copy->compute_backend != backend)
                    return false;
                continue;
            }
            const auto* storage = state->storage_copy();
            if (!storage || !storage->buffer || storage->shared || state->params_backend() != backend ||
                state->compute_backend != backend || state->split_buffer_type || ggml_backend_buffer_is_host(storage->buffer))
                return false;
        }
        // Only the last read on this stream matters. Exact-size handoffs wait
        // on the upload stream, all other releases wait before freeing storage.
        for (const auto* state : states) {
            if (const auto* copy = state->compute_copy())
                copy->last_use = event;
            else
                state->storage_copy()->last_use = event;
        }
        finish_compute_backend_usage(states);
        return true;
    }

    void Residency::release(const std::vector<ggml_tensor*>& tensors) {
        if (tensors.empty()) {
            return;
        }
        std::vector<TensorState*> required_states;
        if (!resolve(tensors, required_states)) {
            return;
        }
        finish_compute_backend_usage(required_states);
    }

    void Residency::reuse_shared_weights(std::vector<TensorState*>& need_load) {
        if (std::none_of(need_load.begin(), need_load.end(), [](const auto* state) {
                return !state->resource->shared_weights_key_.empty();
            }))
            return;
        std::map<std::pair<std::string_view, std::string_view>, std::vector<std::pair<TensorState*, ParamsStorageBlock*>>> resident;
        auto group = [](const TensorState& state) -> std::string_view {
            return state.component == ModelComponent::LoRA ? std::string_view{} : state.resource->shared_weights_key_;
        };
        std::map<TensorState*, ggml_tensor*> original_params;
        for (const auto& block : store_.compute_blocks())
            for (const auto& [state, original] : block->staged_tensors)
                original_params.emplace(state, original);
        for (const auto& block : store_.storage_blocks()) {
            for (auto* state : block->states) {
                if (!state->resource->shared_weights_key_.empty() && !state->sources.empty())
                    resident[{group(*state), state->name}].emplace_back(state, block.get());
            }
        }
        size_t reused = 0;
        need_load.erase(std::remove_if(need_load.begin(), need_load.end(), [&](auto* state) {
                            if (state->resource->shared_weights_key_.empty() || state->sources.empty() ||
                                state->tensor->view_src || split_buffer_type_for(*state))
                                return false;
                            const auto found = resident.find({group(*state), state->name});
                            if (found == resident.end())
                                return false;
                            for (auto [candidate, block] : found->second) {
                                if (candidate->component != state->component || candidate->residency_mode != state->residency_mode ||
                                    candidate->tensor->type != state->tensor->type ||
                                    !std::equal(state->tensor->ne, state->tensor->ne + GGML_MAX_DIMS, candidate->tensor->ne) ||
                                    !std::equal(state->tensor->nb, state->tensor->nb + GGML_MAX_DIMS, candidate->tensor->nb))
                                    continue;
                                auto* tensor = candidate->tensor;
                                if (auto original = original_params.find(candidate); original != original_params.end())
                                    tensor = original->second;
                                if (!tensor->buffer || !tensor->data)
                                    continue;
                                // A copy anywhere on the sibling's residency chain serves it, as does a demoted
                                // copy that shares its compute backend.
                                const auto buft = ggml_backend_buffer_get_type(tensor->buffer);
                                bool usable     = below_home(*block) && candidate->compute_backend == state->compute_backend;
                                for (auto backend = home_backend(*state); !usable && backend; backend = next_residency_backend(*state, backend))
                                    usable = buft == params_buffer_type_for(*state, backend);
                                if (!usable)
                                    continue;
                                const auto& loader = state->resource->loader_for(state->source_file);
                                const auto& other  = candidate->resource->loader_for(candidate->source_file);
                                if (!same_weight(loader, state->sources, other, candidate->sources))
                                    continue;
                                store_.share(*state, *block, *tensor, candidate->params_backend());
                                ++reused;
                                return true;
                            }
                            return false;
                        }),
                        need_load.end());
        if (reused)
            LOG_VERBOSE("weight residency reused %zu resident weight tensors", reused);
    }

    void Residency::invalidate_sources(const std::unordered_set<TensorState*>& states) {
        auto affected = states;
        for (const auto& block : store_.storage_blocks()) {
            if (std::any_of(block->states.begin(), block->states.end(), [&](TensorState* state) { return states.count(state) != 0; })) {
                affected.insert(block->states.begin(), block->states.end());
            }
        }
        prefetcher_.invalidate([&](TensorState* state) { return affected.count(state) != 0; });
        std::vector<ComputeStagingBlock*> stale_compute;
        for (const auto& block : store_.compute_blocks()) {
            if (std::any_of(block->staged_tensors.begin(), block->staged_tensors.end(), [&](const auto& entry) { return affected.count(entry.first) != 0; }))
                stale_compute.push_back(block.get());
        }
        for (auto* block : stale_compute) {
            ggml_backend_synchronize(block->compute_backend);
            store_.release_compute(block);
        }
        std::vector<ParamsStorageBlock*> stale_storage;
        for (const auto& block : store_.storage_blocks()) {
            if (std::any_of(block->states.begin(), block->states.end(), [&](TensorState* state) { return affected.count(state) != 0; }))
                stale_storage.push_back(block.get());
        }
        for (auto* block : stale_storage)
            store_.release_storage(block, false);
        for (auto* state : affected) {
            state->metadata_validated = false;
            store_.reset_merges(*state);
            store_.drop_merged_cache(*state);
        }
    }
}

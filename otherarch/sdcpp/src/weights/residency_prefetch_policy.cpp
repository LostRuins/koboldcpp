#include "weights/residency.h"

#include <algorithm>
#include <map>
#include <tuple>
#include <unordered_set>
#include <utility>


#include "core/ggml_compat.h"
#include "core/ggml_extend_backend.h"

#include "core/util.h"
#include "ggml-alloc.h"
#include "model_io/bf16_conversion.h"

// The prefetch policy: which weights a segment loads ahead and from where,
// memory admission for the loads, and whether a load is still current when it is published.

namespace sd::weights {
    static bool file_prefetch_can_bind_compute(const TensorState& state) {
        return state.param_source() == ParamSource::ModelFile ||
               state.residency_mode == ResidencyMode::Disk;
    }

    static size_t file_prefetch_bytes(const TensorState& state) {
        const auto type = ggml_backend_cpu_buffer_type();
        return GGML_PAD(ggml_backend_buft_get_alloc_size(type, state.tensor), ggml_backend_buft_get_alignment(type));
    }

    // ZIP entries can expand beyond a tensor's raw size, so they use the normal reader.
    static size_t file_prefetch_scratch(const TensorState& state) {
        constexpr size_t max_conversion_bytes = 256 * 1024 * 1024;
        size_t largest = 0;
        for (const auto& source : state.sources) {
            if (source.index_in_zip >= 0)
                return SIZE_MAX;
            // KoboldCpp's INT8 weights report F16 but still need a separate read buffer.
            if (source.type == state.tensor->type && !source.is_f64 && !source.is_i64 && !source.kcpp_ext)
                continue; // kcpp
            if (source.type == state.tensor->type && !source.is_f64 && !source.is_i64)
                continue;
            if (model_io::can_convert_bf16_in_place(source, state.tensor->type)) {
                largest = std::max(largest, model_io::bf16_scratch_bytes);
                continue;
            }
            largest = std::max(largest, static_cast<size_t>(std::max(source.nbytes(), source.nbytes_to_read())));
            if (source.type != state.tensor->type) {
                // The loader may dequantize through F32 and retain its read buffer across tensors.
                if (source.nelements() > max_conversion_bytes / sizeof(float))
                    return SIZE_MAX;
                largest = std::max(largest, static_cast<size_t>(source.nelements()) * sizeof(float));
            }
        }
        return std::min(largest, SIZE_MAX / 4) * 4;
    }

    static ggml_backend_buffer_type_t prefetch_device_buffer_type(ggml_backend_t backend) {
        const auto device = backend ? ggml_backend_get_device(backend) : nullptr;
        const auto host = sd_backend_dev_host_buffer_type(device);
        if (!host || !ggml_backend_buft_is_host(host))
            return nullptr;
        const auto type = ggml_backend_get_default_buffer_type(backend);
        return type && !ggml_backend_buft_is_host(type) ? type : nullptr;
    }

    static bool supports_file_upload(ggml_backend_t backend, const ggml_backend_dev_props& props) {
        const bool single_device = props.type == GGML_BACKEND_DEVICE_TYPE_GPU || props.type == GGML_BACKEND_DEVICE_TYPE_IGPU ||
                                   props.type == GGML_BACKEND_DEVICE_TYPE_ACCEL;
        return single_device && props.caps.async && props.caps.events && props.caps.host_buffer &&
               prefetch_device_buffer_type(backend);
    }

    static bool is_ordered_discrete_gpu(ggml_backend_t backend) {
        return ggml_backend_supports_ordered_submissions(backend) &&
               ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_GPU;
    }

    bool Residency::use_streaming_prefetch(ggml_backend_t backend) {
        if (!is_ordered_discrete_gpu(backend))
            return false;
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(ggml_backend_get_device(backend), &props);
        return supports_file_upload(backend, props);
    }

    PrefetchPublication Residency::file_publication(const TensorState& state) const {
        if (file_prefetch_can_bind_compute(state))
            return PrefetchPublication::ComputeCopy;
        if (state.residency_mode != ResidencyMode::ParamBackend ||
            state.param_source() != ParamSource::Backend || can_mmap_storage(state) || needs_lora_staging(state))
            return PrefetchPublication::ReadAheadOnly;
        const auto backend = state.params_backend();
        const bool host    = sd_backend_is_cpu(backend);
        const auto type    = !host && backend == state.compute_backend ? prefetch_device_buffer_type(backend) : nullptr;
        if (!host && (!type || params_buffer_type_for(state) != type))
            return PrefetchPublication::ReadAheadOnly;
        const auto& resource = *state.resource;
        const auto peers     = shared_weight_resources_.find(resource.shared_weights_key_);
        if (peers != shared_weight_resources_.end() && peers->second > (resource.id != 0 ? 1u : 0u))
            return PrefetchPublication::ReadAheadOnly;
        return host ? PrefetchPublication::HostStorage : PrefetchPublication::DeviceStorage;
    }

    std::vector<PrefetchCandidate> Residency::prefetch_candidates(
        const std::vector<TensorState*>& states, bool files_only, bool model) const {
        ggml_backend_t compute_backend = nullptr;
        bool async                     = false;
        bool async_file_upload         = false;
        std::vector<PrefetchCandidate> candidates;
        const std::unordered_set<TensorState*> requested(states.begin(), states.end());
        for (auto* state : states) {
            if (!state || (files_only && state->loaded()) || !state->tensor || state->tensor->view_src || state->sources.empty() ||
                should_ignore(*state) || compute_params_resident(*state) || state->pin_count() ||
                state->usage_op == GGML_OP_CUSTOM || split_buffer_type_for(*state) || prefetcher_.contains(state) ||
                !state->compute_backend || (!model && sd_backend_is_cpu(state->compute_backend)))
                continue;
            if (!compute_backend) {
                compute_backend   = state->compute_backend;
                const auto device = ggml_backend_get_device(compute_backend);
                if (device) {
                    ggml_backend_dev_props props{};
                    ggml_backend_dev_get_props(device, &props);
                    async             = props.caps.async;
                    async_file_upload = supports_file_upload(compute_backend, props);
                }
            }
            if (state->compute_backend != compute_backend)
                continue;

            // Both members of a merged INT8 pair must upload with the same epoch.
            const bool pair     = has_lora_int8_pair(*state);
            auto* partner       = state->lora_int8_partner;
            const bool cached   = reusable_lora_weight(*state) &&
                                  (!pair || (requested.count(state->lora_int8_partner) && !partner->staged() &&
                                             !partner->pin_count() && !prefetcher_.contains(partner)));
            if (!files_only && async && (cached || (!pair && state->loaded() && state->compute_backend != state->params_backend()))) {
                PrefetchPlan::Entry entry{state, PrefetchSource::Resident};
                if (cached)
                    entry.merged = state->cached_lora();
                candidates.push_back({std::move(entry)});
            } else if (!cached && !pair && !state->loaded()) {
                auto storage = file_publication(*state);
                if (!async_file_upload && storage == PrefetchPublication::DeviceStorage)
                    storage = PrefetchPublication::ReadAheadOnly;
                const bool can_adopt = storage != PrefetchPublication::ReadAheadOnly;
                const size_t bytes   = file_prefetch_bytes(*state);
                const int threads = std::clamp(state->resource->n_threads_, 1, 4);
                PrefetchPlan::Entry entry{state, PrefetchSource::File, !model && async_file_upload && can_adopt, storage};
                entry.read.threads = threads;
                if (model) {
                    if (!state->metadata_validated && !validate_tensor(*state))
                        continue;
                    entry.read.target = read_target(*state, nullptr);
                    if (storage == PrefetchPublication::HostStorage)
                        entry.host_type = params_buffer_type_for(*state);
                }
                candidates.push_back({std::move(entry), bytes, file_prefetch_scratch(*state), std::max<size_t>(1, state->sources.size())});
            }
        }
        return candidates;
    }

    // A lower bound for speculative model reads and fragmented Vulkan uploads.
    static bool component_exceeds_budget(const WeightStore& store, const TensorState& first,
                                         size_t host_bytes, size_t device_bytes) {
        const bool offloaded = sd_backend_is_cpu(home_backend(first));
        if (!host_bytes || (!offloaded && !device_bytes))
            return false;
        size_t remaining = offloaded ? host_bytes : device_bytes + std::min(host_bytes, SIZE_MAX - device_bytes);
        for (const auto& state : store.tensor_states()) {
            if (state->resource != first.resource || state->component != first.component ||
                state->compute_backend != first.compute_backend || !state->tensor || state->tensor->view_src || state->sources.empty())
                continue;
            const auto bytes = ggml_nbytes(state->tensor);
            if (bytes > remaining)
                return true;
            remaining -= bytes;
        }
        return false;
    }

    PrefetchPlan Residency::plan_prefetch(
        const std::vector<ggml_tensor*>& tensors, bool files_only) const {
        // Distant segments only need file reads. Avoid displacing the current segment's
        // resolved states when all their weights already have a copy.
        if (files_only && std::all_of(tensors.begin(), tensors.end(), [&](const auto* tensor) {
                const auto it = store_.tensor_index().find(tensor);
                if (it == store_.tensor_index().end())
                    return false;
                const auto& state = *it->second;
                return (state.loaded() || state.staged()) && !has_lora_int8_pair(state);
            }))
            return {};
        std::vector<TensorState*> states;
        if (!resolve(tensors, states))
            return {};
        const auto candidates = prefetch_candidates(states, files_only, false);
        if (candidates.empty())
            return {};
        const auto compute_backend = candidates.front().entry.state->compute_backend;
        // Sampling host memory costs more than the rest of a plan whose weights are all resident.
        size_t file_budget = 0;
        if (std::any_of(candidates.begin(), candidates.end(), [](const auto& candidate) {
                return candidate.entry.source == PrefetchSource::File;
            }) &&
            fits_host_capacity(0, true, 0, file_budget))
            file_budget = std::min(file_budget, MAX_WEIGHT_BLOCK_BYTES);
        else
            file_budget = 0;
        // A partial read-ahead owns the segment's only file job. Leave it unscheduled
        // until a full batch fits, or until it becomes the next upload.
        const bool streaming = is_ordered_discrete_gpu(compute_backend) &&
                               std::any_of(candidates.begin(), candidates.end(), [](const auto& candidate) {
                                   return candidate.entry.early_upload;
                               });
        if (streaming)
            file_budget += std::min(prefetcher_.spare_host_bytes(), MAX_WEIGHT_BLOCK_BYTES - file_budget);
        if (files_only && streaming && file_budget < MAX_WEIGHT_BLOCK_BYTES)
            return {};
        const bool host_upload = streaming && std::any_of(candidates.begin(), candidates.end(), [](const auto& candidate) {
                                     return candidate.entry.early_upload && candidate.entry.publication == PrefetchPublication::HostStorage;
                                 });
        const bool reclaim_host = !files_only && host_upload && max_ram_bytes_ && file_budget < MAX_WEIGHT_BLOCK_BYTES;
        if (reclaim_host)
            file_budget = std::min(max_ram_bytes_, MAX_WEIGHT_BLOCK_BYTES);
        const auto limit = (!streaming || host_upload) && sd_backend_uses_host_registration(compute_backend) ? HOST_WEIGHT_BLOCK_BYTES : SIZE_MAX;
        auto info = plan_prefetch_batch(candidates, file_budget, limit);
        info.reclaim_host = reclaim_host && info.file_publication == PrefetchPublication::HostStorage;
        // Fragmented Vulkan allocations can serialize later uploads when no
        // exact-size staging block can be handed off. Other queues can overlap
        // those copies without delaying the first upload.
        if (info.file_publication == PrefetchPublication::DeviceStorage && sd_backend_is(compute_backend, "Vulkan")) {
            const auto partial = std::find_if(states.begin(), states.end(), [&](auto* state) {
                return state && state->compute_backend == compute_backend && !state->loaded() &&
                       !state->staged() && prefetcher_.contains(state);
            });
            if (partial != states.end() && !component_exceeds_budget(store_, **partial, max_ram_bytes_, max_vram_bytes(compute_backend))) {
                for (auto& entry : info.entries)
                    if (entry.publication == PrefetchPublication::DeviceStorage)
                        entry.early_upload = false;
            }
        }
        info.stream_file = streaming && info.file_publication != PrefetchPublication::ReadAheadOnly &&
                           std::all_of(info.entries.begin(), info.entries.end(), [](const auto& entry) {
                               return entry.source == PrefetchSource::Resident || (entry.early_upload && !entry.state->resource->has_loras_);
                           });
        // On CUDA, promote split host reads together so one upload can reuse a whole segment block.
        if (info.stream_file && info.file_publication == PrefetchPublication::HostStorage && sd_backend_is(compute_backend, "CUDA") &&
            std::any_of(states.begin(), states.end(), [&](auto* state) { return state && prefetcher_.contains(state); }))
            info.stream_file = false;
        for (auto& entry : info.entries) {
            if (entry.source != PrefetchSource::File)
                continue;
            const auto& state = *entry.state;
            if (!state.metadata_validated && !validate_tensor(state))
                continue;
            entry.read.target = read_target(state, nullptr);
            if (entry.publication == PrefetchPublication::HostStorage)
                entry.host_type = params_buffer_type_for(state);
        }
        if (const auto type = prefetch_device_buffer_type(compute_backend)) {
            const auto alignment = ggml_backend_buft_get_alignment(type);
            for (const auto& entry : info.entries) {
                if (entry.source != PrefetchSource::Resident)
                    continue;
                const auto bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(type, entry.state->tensor), alignment);
                info.reusable_bytes += std::min(bytes, SIZE_MAX - info.reusable_bytes);
            }
            if (info.reusable_bytes > 0 && info.reusable_bytes <= std::min(MAX_WEIGHT_BLOCK_BYTES, ggml_backend_buft_get_max_size(type)))
                info.reusable_type = type;
        }
        return info;
    }

    void Residency::set_model_prefetch(size_t current, uint64_t resource, size_t phase, bool decode) {
        prefetcher_.advance_model_phase(current, phase, resource);
        prefetch_target_ = {resource, phase, decode};
    }

    void Residency::prefetch_next_model() {
        auto& target = prefetch_target_;
        if (!target.resource || prefetcher_.planned(target.phase, target.resource))
            return;
        try {
            size_t available = 0;
            if (!fits_host_capacity(0, true, 0, available) || available == SIZE_MAX || !available)
                return;
            // Do not split upcoming segments between two loaders when the
            // current component still needs the read-ahead window.
            if (max_ram_bytes_ && !planned_next_use_.empty()) {
                for (const auto& state : store_.tensor_states()) {
                    if (!state->compute_backend || next_weight_use(*state) >= target.phase || state->component == ModelComponent::LoRA)
                        continue;
                    if (is_ordered_discrete_gpu(state->compute_backend) &&
                        (available <= 2 * MAX_WEIGHT_BLOCK_BYTES ||
                         component_exceeds_budget(store_, *state, max_ram_bytes_, max_vram_bytes(state->compute_backend)))) {
                        target = {};
                        return;
                    }
                    break;
                }
            }
            std::vector<TensorState*> candidates;
            for (const auto& item : store_.tensor_states()) {
                auto* state = item.get();
                if (state->resource->id != target.resource || state->component == ModelComponent::LoRA ||
                    state->sources.empty() || state->loaded() || state->staged() || can_mmap_storage(*state))
                    continue;
                // Decoding does not need the VAE encoder weights.
                if (target.decode_only && state->component == ModelComponent::VAE && state->name.find("encoder.") != std::string::npos)
                    continue;
                candidates.push_back(state);
            }
            std::sort(candidates.begin(), candidates.end(), [](const auto* a, const auto* b) {
                const auto& x = a->sources.front();
                const auto& y = b->sources.front();
                return std::tie(a->source_file, x.file_index, x.offset) < std::tie(b->source_file, y.file_index, y.offset);
            });
            prefetcher_.schedule_model(target.phase, target.resource, available / 2, prefetch_candidates(candidates, true, true));
        } catch (const std::exception& error) {
            LOG_DEBUG("model prefetch skipped: %s", error.what());
        } catch (...) {
            LOG_DEBUG("model prefetch skipped after an unknown exception");
        }
    }

    bool Residency::retain_file_storage(size_t bytes) const {
        if (!max_ram_bytes_)
            return true;
        // In-flight reads already occupy the read-ahead window. Count only the
        // originals that will survive it when deciding whether to keep another.
        const auto limit = max_ram_bytes_ - std::min(2 * MAX_WEIGHT_BLOCK_BYTES, max_ram_bytes_ / 2);
        return bytes <= limit && host_weight_bytes(false) <= limit - bytes;
    }

    bool Residency::admit_host(size_t bytes, size_t device_commit, const std::vector<TensorState*>* protected_states) {
        // Reclaim redundant host copies first. Leave room for another read when
        // possible, but only require capacity for the imminent upload.
        if (protected_states && bytes && bytes <= MAX_WEIGHT_BLOCK_BYTES && max_ram_bytes_ && !device_commit) {
            size_t available = 0;
            if (!fits_host_capacity(bytes, true, 0, available)) {
                make_room_for_host_weights(bytes + std::min(MAX_WEIGHT_BLOCK_BYTES, max_ram_bytes_ / 2), available);
                if (fits_host_capacity(bytes, true, 0, available))
                    return true;
            }
        }
        if (protected_states)
            return ensure_host_capacity(bytes, *protected_states, bytes != 0, device_commit, HostCapacityPolicy::Optional);
        size_t available = 0;
        while (!fits_host_capacity(bytes, true, device_commit, available)) {
            if (!prefetcher_.release_spare_host())
                return false;
        }
        return true;
    }

    bool Residency::admit_device(const DeviceAdmission& device) {
        // A speculative upload only reserves space. First-load placement waits until the segment
        // runs, so a rejected upload leaves the weights' home locations unchanged.
        auto request = device.request;
        auto* buffer = request.prefetch_buffer;
        // A partially resident layer can force a synchronous CUDA free and allocation.
        // Allow more padding for a full-sized block already in the staging set.
        std::vector<TensorState*> states;
        if (buffer && !device.file_upload && sd_backend_is(request.compute_backend, "CUDA") && resolve(device.protected_params, states)) {
            const size_t padded = compute_backend_alloc_size(states, false);
            const size_t extra  = padded - std::min(padded, buffer->bytes);
            const auto& blocks = store_.compute_blocks();
            if (extra && extra <= padded / 4 && extra <= SIZE_MAX - request.pending_allocation_bytes &&
                padded <= std::min(MAX_WEIGHT_BLOCK_BYTES, ggml_backend_buft_get_max_size(buffer->type)) &&
                (extra <= buffer->bytes / 64 || std::any_of(blocks.begin(), blocks.end(), [&](const auto& block) {
                    return block->buffer && ggml_backend_buffer_get_type(block->buffer) == buffer->type &&
                           ggml_backend_buffer_get_size(block->buffer) == padded;
                }))) {
                request.pending_allocation_bytes += extra;
                buffer->bytes = padded;
            }
        }
        return reserve_device_capacity(request, device.tensors, device.eviction_order, device.protected_params,
                                       nullptr) == AllocStatus::Success;
    }

    bool Residency::still_current(const TensorState& state, const PrefetchExpectation& expected) const {
        if (!state.tensor || state.staged() || state.pin_count())
            return false;
        if (expected.source == PrefetchSource::File)
            return !state.loaded() && file_publication(state) == expected.publication;
        if (expected.merged)
            return reusable_lora_weight(state) == expected.merged;
        return state.loaded() && state.storage_epoch() == expected.epoch;
    }

    bool Residency::fits_host_capacity_after_prefetch_reclaim(size_t pending, bool weight_allocation, size_t pending_device_commit, size_t& available) {
        while (!fits_host_capacity(pending, weight_allocation, pending_device_commit, available)) {
            if (!prefetcher_.reclaim_host_without_read_wait())
                return false;
        }
        return true;
    }
}

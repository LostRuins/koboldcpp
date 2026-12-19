#include "weights/residency.h"

#include <algorithm>
#include <map>
#include <tuple>
#include <unordered_set>
#include <utility>


#include "core/ggml_extend_backend.h"

#include "core/util.h"
#include "ggml-alloc.h"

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

    PrefetchPublication Residency::file_publication(const TensorState& state) const {
        if (file_prefetch_can_bind_compute(state))
            return PrefetchPublication::ComputeCopy;
        if (state.residency_mode != ResidencyMode::ParamBackend ||
            state.param_source() != ParamSource::Backend || can_mmap_storage(state) || needs_lora_staging(state))
            return PrefetchPublication::ReadAheadOnly;
        const auto backend = state.params_backend();
        const bool host    = sd_backend_is_cpu(backend);
        // Adopting an upload as the persistent device copy is currently verified on CUDA.
        const bool device  = backend == state.compute_backend && sd_backend_is(backend, "CUDA") &&
                             params_buffer_type_for(state) == ggml_backend_get_default_buffer_type(backend);
        if (!host && !device)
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
                    async_file_upload = async && props.caps.events && sd_backend_dev_host_buffer_type(device) &&
                                        !ggml_backend_buft_is_host(ggml_backend_get_default_buffer_type(compute_backend)) &&
                                        (sd_backend_is(compute_backend, "CUDA") || sd_backend_is(compute_backend, "ROCm") ||
                                         sd_backend_is(compute_backend, "Vulkan"));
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
                const auto storage = file_publication(*state);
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
        auto info = plan_prefetch_batch(candidates, file_budget,
                                        sd_backend_uses_host_registration(compute_backend) ? HOST_WEIGHT_BLOCK_BYTES : SIZE_MAX);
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
        if (sd_backend_is(compute_backend, "CUDA") || sd_backend_is(compute_backend, "ROCm") ||
            sd_backend_is(compute_backend, "Vulkan")) {
            const auto type      = ggml_backend_get_default_buffer_type(compute_backend);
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
        const auto& target = prefetch_target_;
        if (!target.resource || prefetcher_.planned(target.phase, target.resource))
            return;
        try {
            size_t available = 0;
            if (!fits_host_capacity(0, true, 0, available) || available == SIZE_MAX || !available)
                return;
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

    bool Residency::admit_host(size_t bytes, size_t device_commit, const std::vector<TensorState*>* protected_states) {
        if (protected_states)
            return ensure_host_capacity(bytes, *protected_states, bytes != 0, device_commit, HostCapacityPolicy::Optional);
        size_t available = 0;
        return fits_host_capacity(bytes, true, device_commit, available);
    }

    bool Residency::admit_device(const DeviceAdmission& device) {
        // A speculative upload only reserves space. First-load placement waits until the segment
        // runs, so a rejected upload leaves the weights' home locations unchanged.
        return reserve_device_capacity(device.request, device.tensors, device.eviction_order, device.protected_params,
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

#include "model/adapter/lora_merge.h"

#include "core/util.h"
#include "model/adapter/lora.hpp"

namespace sd::lora {
    bool merge_candidates(const std::vector<ModelManager::LoraSpec>& loras,
                          const std::vector<MergeCandidate>& candidates,
                          const MergeContext& context,
                          MergeProgress& progress,
                          std::vector<size_t>& merged,
                          bool& capacity_failure) {
        struct Group {
            MergeTarget target;
            std::vector<size_t> members;
        };
        std::map<MergeProgress::key_type, Group> groups;
        for (size_t index = 0; index < candidates.size(); ++index) {
            const auto& candidate        = candidates[index];
            auto& group                  = groups[{candidate.compute_backend, candidate.params_backend, candidate.residency}];
            group.target.compute_backend = candidate.compute_backend;
            group.target.params_backend  = candidate.params_backend;
            group.target.residency       = candidate.residency;
            group.members.push_back(index);
            if (candidate.scale_only)
                continue;
            if (candidate.int8_scale)
                group.target.int8_weights[candidate.tensor] = {candidate.int8_scale, candidate.convrot_group_size};
            group.target.tensors[candidate.name] = candidate.tensor;
        }
        for (auto& [key, group] : groups) {
            if (!merge(loras, group.target, context, progress[key], capacity_failure))
                return false;
            merged.insert(merged.end(), group.members.begin(), group.members.end());
        }
        return true;
    }

    static std::string adapter_id(const ModelManager::LoraSpec& lora) {
        return lora.is_high_noise ? "|high_noise|" + lora.path : lora.path;
    }

    bool merge(const std::vector<ModelManager::LoraSpec>& loras,
               const MergeTarget& target,
               const MergeContext& context,
               GroupProgress& progress,
               bool& capacity_failure) {
        if (target.tensors.empty())
            return true;
        auto update_bytes = [](const ggml_tensor* tensor) { return size_t(ggml_nelements(tensor)) * sizeof(float); };
        // Adapters apply in order to the same targets.
        for (; progress.completed < loras.size(); ++progress.completed, progress.written.clear()) {
            const auto& spec = loras[progress.completed];
            auto lora        = spec.prepared.lock();
            if (lora && (lora->backend() != target.compute_backend || lora->params_backend != target.params_backend))
                lora.reset();
            const bool temporary = !lora;
            if (temporary) {
                // The temporary runner is destroyed before the merge returns.
                lora = std::make_shared<LoraModel>(adapter_id(spec), target.compute_backend, target.params_backend,
                                                   context.adapter_weights(), spec.file_id, context.version, target.residency);
            }
            LoraModel::filter_t filter = nullptr;
            if (!spec.tensor_name_prefix_filter.empty()) {
                filter = [&](const std::string& tensor_name) {
                    return starts_with(tensor_name, spec.tensor_name_prefix_filter);
                };
            }
            if (temporary && !lora->init_params(context.n_threads, filter)) {
                LOG_WARN("load lora tensors from %s failed", spec.path.c_str());
                if (spec.required)
                    return false;
                continue;
            }
            if (lora->lora_tensors.empty()) {
                if (spec.required) {
                    LOG_ERROR("required lora has no tensors: %s", spec.path.c_str());
                    return false;
                }
                continue;
            }
            lora->multiplier = spec.multiplier;
            // A failed batch is split below, so its capacity failure is not an error yet.
            struct Recoverable {
                LoraModel& lora;
                ~Recoverable() { lora.set_capacity_failure_recoverable(false); }
            } recoverable{*lora};
            lora->set_capacity_failure_recoverable(true);
            ScopedVerboseToDebug batch_logs;
            // Batches take targets in order; a successful batch moves the scan past its targets.
            auto next = target.tensors.begin();
            while (progress.written.size() < target.tensors.size()) {
                std::map<std::string, ggml_tensor*> batch;
                std::map<ggml_tensor*, LoraInt8Weight> int8_weights;
                size_t bytes = 0;
                auto end     = next;
                for (; end != target.tensors.end(); ++end) {
                    const auto& [name, tensor] = *end;
                    if (progress.written.count(name) != 0)
                        continue;
                    const size_t size = update_bytes(tensor);
                    if (!batch.empty() && size > progress.batch_bytes - std::min(bytes, progress.batch_bytes))
                        break;
                    batch.emplace(name, tensor);
                    bytes += size;
                    const auto int8 = target.int8_weights.find(tensor);
                    if (int8 != target.int8_weights.end())
                        int8_weights.emplace(int8->first, int8->second);
                }
                if (batch.empty())
                    break;
                if (lora->apply_batch(batch, *context.model_tensor_names, context.n_threads, int8_weights,
                                      uint32_t(progress.completed))) {
                    for (const auto& entry : batch)
                        progress.written.insert(entry.first);
                    next = end;
                    continue;
                }
                capacity_failure = lora->device_capacity_failure();
                if (capacity_failure && batch.size() == 1) {
                    progress.capacity_error = lora->device_memory_error().empty() ? "graph allocation failed"
                                                                                  : lora->device_memory_error();
                    LOG_INFO("lora %s: one target does not fit in device memory", spec.path.c_str());
                }
                if (!capacity_failure || batch.size() == 1)
                    return false;
                // A merge graph has no cut points, so a capacity failure happens before it writes any
                // target. Merge fewer targets per graph.
                capacity_failure     = false;
                progress.batch_bytes = std::max<size_t>(bytes / 2, 1);
                LOG_INFO("merging lora %s in smaller batches (%.2f MB of updates per graph)", spec.path.c_str(),
                         progress.batch_bytes / (1024.0 * 1024.0));
            }
            if (temporary) {
                lora->stat(true);
                lora->release_loaded_tensors();
            } else {
                lora->runner_end();
            }
        }
        return true;
    }
}

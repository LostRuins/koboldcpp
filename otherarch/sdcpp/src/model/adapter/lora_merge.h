#ifndef __SD_LORA_MERGE_H__
#define __SD_LORA_MERGE_H__

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "model/adapter/lora_ops.h"
#include "model_manager.h"

namespace sd::lora {
    // Weights of one compute device to merge adapters into. The residency layer selects them and
    // supplies the copies to write; it records the merged version after a successful merge.
    struct MergeTarget {
        ggml_backend_t compute_backend = nullptr;
        // Where adapter weights live while merging.
        ggml_backend_t params_backend         = nullptr;
        ModelManager::ResidencyMode residency = ModelManager::ResidencyMode::ParamBackend;
        std::map<std::string, ggml_tensor*> tensors;
        // INT8 weights and the scales that dequantize them.
        std::map<ggml_tensor*, LoraInt8Weight> int8_weights;
    };

    struct MergeContext {
        SDVersion version = VERSION_COUNT;
        int n_threads     = 0;
        // Every weight name of the model, for adapter name matching.
        const std::set<std::string>* model_tensor_names = nullptr;
        // Registers a temporary adapter's weights with the residency layer.
        std::function<std::shared_ptr<ModelManager::ResourceHandle>()> adapter_weights;
        // Residency can retry with fewer weights leased, even for a single-target graph.
        bool can_reduce_residency = false;
    };

    // A weight the residency layer offers for merging: the copy to write and where it computes.
    struct MergeCandidate {
        std::string name;
        ggml_tensor* tensor                   = nullptr;
        ggml_backend_t compute_backend        = nullptr;
        ggml_backend_t params_backend         = nullptr;
        ModelManager::ResidencyMode residency = ModelManager::ResidencyMode::ParamBackend;
        // An INT8 weight with the scale that dequantizes it.
        ggml_tensor* int8_scale = nullptr;
        int convrot_group_size  = 0;
        // The scale of an INT8 weight; it is written with its weight and records the same version.
        bool scale_only = false;
    };

    // How far a target group got, kept across a retry so no adapter is merged twice.
    struct GroupProgress {
        // Adapters written into every target.
        size_t completed = 0;
        // Targets that already hold the next adapter.
        std::set<std::string> written;
        // Upper bound on the F32 update bytes one merge graph handles. A whole model merged at once
        // would otherwise need workspace for every update; it shrinks further when a merge runs
        // out of device memory.
        size_t batch_bytes = size_t(4) << 30;
        // Why a single target did not fit, when device memory stopped the merge.
        std::string capacity_error;
    };
    using MergeProgress = std::map<std::tuple<ggml_backend_t, ggml_backend_t, ModelManager::ResidencyMode>, GroupProgress>;

    // Groups the candidates by compute device and merges each group. merged receives the candidates
    // whose group holds every adapter, including groups finished before a failure.
    bool merge_candidates(const std::vector<ModelManager::LoraSpec>& loras,
                          const std::vector<MergeCandidate>& candidates,
                          const MergeContext& context,
                          MergeProgress& progress,
                          std::vector<size_t>& merged,
                          bool& capacity_failure);

    // Applies the adapters in order, resuming from progress. Each adapter is merged in batches of
    // targets; a batch that runs out of device memory is split until a single target remains.
    // capacity_failure reports that device memory, not the adapter, stopped the merge.
    bool merge(const std::vector<ModelManager::LoraSpec>& loras,
               const MergeTarget& target,
               const MergeContext& context,
               GroupProgress& progress,
               bool& capacity_failure);
}

#endif  // __SD_LORA_MERGE_H__

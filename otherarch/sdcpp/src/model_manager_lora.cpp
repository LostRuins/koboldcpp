#include "model_manager.h"

#include <map>
#include <set>

#include "core/util.h"
#include "model/adapter/lora_merge.h"

// The LoRA merge residency runs while it prepares weights: each resource merges its adapters into
// the copies residency selected, and residency records the merged version on the copies written.

class ModelManager::ResourceMerge final : public sd::weights::LoraMerge {
public:
    explicit ResourceMerge(ModelManager& manager)
        : manager_(manager) {}

    bool merge(const std::vector<MergeUnit>& units, const CommitMerged& commit, bool can_reduce_residency,
               bool& capacity_failure, std::string& capacity_error) override {
        std::map<Resource*, std::vector<MergeUnit>> by_resource;
        for (const auto& unit : units)
            by_resource[&resource_of(*unit.target)].push_back(unit);
        for (auto& [resource, group] : by_resource) {
            // Nested preparation inside the merge graph does not merge this resource again.
            struct Applying {
                Resource& resource;
                ~Applying() { resource.applying_loras_ = false; }
            } applying{*resource};
            resource->applying_loras_ = true;
            std::vector<sd::lora::MergeCandidate> candidates;
            std::vector<TensorState*> owners;
            if (!manager_.merge_candidates(*resource, group, commit, candidates, owners))
                return false;
            if (candidates.empty())
                continue;
            const auto names = manager_.tensor_names(*resource);
            std::vector<size_t> merged;
            auto& progress               = progress_[resource];
            auto context                 = manager_.merge_context(*resource, names);
            context.can_reduce_residency = can_reduce_residency;
            const bool ok = sd::lora::merge_candidates(resource->loras_, candidates, context, progress, merged, capacity_failure);
            for (const auto& entry : progress) {
                if (!entry.second.capacity_error.empty())
                    capacity_error = entry.second.capacity_error;
            }
            std::vector<TensorState*> committed;
            for (auto index : merged)
                committed.push_back(owners[index]);
            commit(committed);
            if (!ok)
                return false;
        }
        return true;
    }

    void restart() override { progress_.clear(); }

    size_t batch_bytes() const override { return sd::lora::GroupProgress{}.batch_bytes; }

private:
    ModelManager& manager_;
    std::map<Resource*, sd::lora::MergeProgress> progress_;
};

std::unique_ptr<sd::weights::LoraMerge> ModelManager::make_merge() {
    return std::make_unique<ResourceMerge>(*this);
}

bool ModelManager::merge_candidates(Resource& resource,
                                    const std::vector<MergeUnit>& units,
                                    const sd::weights::LoraMerge::CommitMerged& commit,
                                    std::vector<sd::lora::MergeCandidate>& candidates,
                                    std::vector<TensorState*>& owners) {
    for (const auto& unit : units) {
        for (auto* state : {unit.target, unit.scale}) {
            if (!state)
                continue;
            // Selection is done; only the copies the merge writes are checked here.
            if (Residency::needs_lora_staging(*state) && !state->staged())
                return false;
            if (state->compute_backend == nullptr) {
                LOG_ERROR("model manager compute backend is null for lora target tensor '%s'", state->name.c_str());
                return false;
            }
            if (state->tensor->buffer != nullptr &&
                ggml_backend_buffer_get_type(state->tensor->buffer) == Residency::split_buffer_type_for(*state)) {
                if (!resource.warned_split_lora_skip_) {
                    LOG_WARN(
                        "model manager skipping direct lora application to row-split tensors "
                        "(use --lora-apply-mode forward with row split)");
                    resource.warned_split_lora_skip_ = true;
                }
                commit({state});
                continue;
            }
            if (state->tensor->data == nullptr) {
                LOG_ERROR("model manager lora target tensor '%s' is not prepared", state->name.c_str());
                return false;
            }
            sd::lora::MergeCandidate candidate;
            candidate.name            = state->name;
            candidate.tensor          = state->tensor;
            candidate.compute_backend = state->compute_backend;
            candidate.params_backend  = state->preferred_backend;
            candidate.residency       = state->residency_mode;
            if (state->is_int8_weight) {
                if (!state->lora_int8_partner || !state->lora_int8_partner->staged()) {
                    LOG_ERROR("model manager INT8 LoRA target '%s' has no staged weight scale", state->name.c_str());
                    return false;
                }
                const auto& storage          = state->sources.front();
                candidate.int8_scale         = state->lora_int8_partner->tensor;
                candidate.convrot_group_size = storage.int8_convrot ? storage.int8_convrot_group_size : 0;
            } else if (Residency::has_lora_int8_pair(*state)) {
                candidate.scale_only = true;
            }
            candidates.push_back(std::move(candidate));
            owners.push_back(state);
        }
    }
    return true;
}

sd::lora::MergeContext ModelManager::merge_context(Resource& resource, const std::set<std::string>& model_tensor_names) {
    sd::lora::MergeContext context;
    context.version            = resource.lora_version_;
    context.n_threads          = resource.n_threads_;
    context.model_tensor_names = &model_tensor_names;
    const auto id              = resource.id;
    context.adapter_weights    = [this, id] {
        // Adapter weights stay in this manager's residency; the borrowed owner outlives the merge.
        auto borrowed_manager = std::shared_ptr<ModelManager>(this, [](ModelManager*) {});
        return std::make_shared<ResourceHandle>(std::move(borrowed_manager), id);
    };
    return context;
}

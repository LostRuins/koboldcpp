#include "model_manager.h"

#include <algorithm>
#include <deque>
#include <map>
#include <set>
#include <unordered_set>
#include <utility>

#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "model/adapter/lora_merge.h"

// Weight preparation: loads and stages a graph's weights, merges pending LoRA versions into the
// copies and commits them. Allocation, reading, leases, merges and rollback share one lifecycle,
// so the flow and its intermediate state stay inside ModelManager.

sd::AllocStatus ModelManager::prepare_params_status(const std::vector<ggml_tensor*>& tensors, uintptr_t prefetch_owner) {
    if (tensors.empty())
        return sd::AllocStatus::Success;
    std::vector<TensorState*> states;
    if (!resolve_required_tensor_states(tensors, states))
        return sd::AllocStatus::Failed;
    for (const auto* state : states) {
        if (state != nullptr && state->sources.empty()) {
            LOG_ERROR("required tensor '%s' is missing from model metadata", state->name.c_str());
            return sd::AllocStatus::Failed;
        }
    }
    if (states.empty())
        return sd::AllocStatus::Success;

    std::map<ggml_backend_t, std::vector<TensorState*>> by_compute;
    for (auto* state : states) {
        if (state->compute_backend && !sd_backend_is_cpu(state->compute_backend))
            by_compute[state->compute_backend].push_back(state);
    }
    for (const auto& [backend, group] : by_compute)
        place_first_loads({backend}, group);

    std::map<Resource*, sd::lora::MergeProgress> merge_progress;
    const MergeFn merge = [&](const std::vector<TensorState*>& request, bool& capacity_failure, std::string& capacity_error) {
        std::map<Resource*, std::vector<MergeUnit>> by_resource;
        for (const auto& unit : pending_merges(request))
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
            if (!merge_candidates(*resource, group, candidates, owners))
                return false;
            if (candidates.empty())
                continue;
            const auto names = tensor_names(*resource);
            std::vector<size_t> merged;
            auto& progress = merge_progress[resource];
            const bool ok  = sd::lora::merge_candidates(resource->loras_, candidates, merge_context(*resource, names),
                                                        progress, merged, capacity_failure);
            for (const auto& entry : progress) {
                if (!entry.second.capacity_error.empty())
                    capacity_error = entry.second.capacity_error;
            }
            std::vector<TensorState*> committed;
            for (auto index : merged)
                committed.push_back(owners[index]);
            commit_merged(committed, resource->current_lora_epoch_);
            if (!ok)
                return false;
        }
        return true;
    };

    // Readable copies of every weight. Merged copies are as large as their originals, so when
    // these do not fit, merging in batches would not fit at the end either.
    const auto copies = ensure_copies(states, prefetch_owner);
    if (prefetch_owner)
        clear_prefetched_params(prefetch_owner);
    if (copies != sd::AllocStatus::Success) {
        release_unprepared(states);
        return copies;
    }

    // Merge pending LoRA versions, then commit them on the copies written. The merge leases the
    // request's weights, so its own reclaim cannot release them. The leases pass to the caller only
    // on success; a failure or an exception releases them and drops copies the merge may have written.
    const uint64_t use_epoch = lease_states(states);
    struct Leases {
        ModelManager& manager;
        const std::vector<TensorState*>& states;
        bool held = true;
        ~Leases() {
            if (!held)
                return;
            manager.finish_compute_backend_usage(states);
            manager.abandon_merge(states);
        }
    } leases{*this, states};
#ifndef NDEBUG
    std::vector<bool> ready_before;
    for (const auto* state : states)
        ready_before.push_back(ready_for_compute(*state));
#endif
    bool capacity_failure = false;
    std::string capacity_error;
    bool merged = merge(states, capacity_failure, capacity_error);
#ifndef NDEBUG
    // Leased weights survive the merge's own reclaim.
    for (size_t i = 0; merged && i < states.size(); ++i)
        GGML_ASSERT(!ready_before[i] || ready_for_compute(*states[i]));
#endif
    if (!merged && capacity_failure) {
        std::vector<TensorState*> yielding;
        for (auto* state : states) {
            if (!state->staged() && !lora_merge_target(*state))
                yielding.push_back(state);
        }
        if (!yielding.empty()) {
            finish_compute_backend_usage(yielding);
            struct RestoreLeases {
                ModelManager& manager;
                const std::vector<TensorState*>& states;
                uint64_t epoch;
                ~RestoreLeases() { manager.lease_states(states, epoch); }
            } restore{*this, yielding, use_epoch};
            capacity_failure = false;
            capacity_error.clear();
            merged = merge(states, capacity_failure, capacity_error);
            if (merged) {
                const auto restored = ensure_copies(states);
                if (restored != sd::AllocStatus::Success) {
                    return restored;
                }
            }
        }
    }
    if (!merged && capacity_failure) {
        // The request's copies and one merge graph do not fit on the device together. Start again
        // from the originals and merge a batch of targets at a time with only that batch leased.
        leases.held = false;
        finish_compute_backend_usage(states);
        abandon_merge(states);
        const MergeFn merge_fresh = [&](const auto& batch, bool& failed, std::string& error) {
            merge_progress.clear();
            return merge(batch, failed, error);
        };
        const auto status = merge_in_batches(states, merge_fresh);
        if (status != sd::AllocStatus::Success)
            return status;
        lease_states(states, use_epoch);
        leases.held = true;
        if (const auto* missing = unmerged_weight(states)) {
            LOG_ERROR(
                "immediate LoRA lost the merged copy of '%s': not enough RAM to keep merged weights off the device "
                "(raise --max-ram or use --lora-apply-mode at_runtime)",
                missing->name.c_str());
            return sd::AllocStatus::Failed;
        }
    } else if (!merged) {
        return sd::AllocStatus::Failed;
    }
    leases.held = false;
    check_residency();
    return sd::AllocStatus::Success;
}

sd::AllocStatus ModelManager::merge_in_batches(const std::vector<TensorState*>& states, const MergeFn& merge) {
    // Only the batch being merged is leased, so the merge reclaims every other weight of the
    // request; merged copies leave the device through the merged RAM cache and stage again from it.
    const auto units            = pending_merges(states);
    const auto* previous_spills = lora_batch_spills_;
    std::unordered_set<TensorState*> spills;
    if (previous_spills)
        spills = *previous_spills;
    for (auto* state : states) {
        if (lora_merge_target(*state))
            spills.insert(state);
    }
    struct SpillScope {
        ModelManager& manager;
        const std::unordered_set<TensorState*>& weights;
        const std::unordered_set<TensorState*>* previous;
        ~SpillScope() {
            manager.lora_batch_spills_ = previous;
            for (auto* state : weights) {
                if (state->residency_mode == ResidencyMode::Disk && (!previous || !previous->count(state)))
                    manager.store_.drop_merged_cache(*state);
            }
        }
    } spill_scope{*this, spills, previous_spills};
    lora_batch_spills_ = &spills;
    // Batches start at the update size one merge graph takes by default and split in half while
    // their leased copies and the merge graph still do not fit.
    const size_t limit = sd::lora::GroupProgress{}.batch_bytes;
    std::deque<std::pair<size_t, size_t>> batches;
    size_t batch_bytes = 0;
    for (size_t index = 0; index < units.size(); ++index) {
        const size_t update = size_t(ggml_nelements(units[index].target->tensor)) * sizeof(float);
        if (batches.empty() || batch_bytes + update > limit) {
            batches.emplace_back(index, index);
            batch_bytes = 0;
        }
        batches.back().second = index + 1;
        batch_bytes += update;
    }
    // Stages, leases and merges one batch. Either step may run out of device memory; a failed
    // batch drops what it wrote.
    auto merge_batch = [&](const std::vector<TensorState*>& batch, std::string& capacity_error) {
        const auto copies = ensure_copies(batch);
        if (copies != sd::AllocStatus::Success) {
            release_unprepared(batch);
            if (copies == sd::AllocStatus::DeviceAllocFailed)
                capacity_error = "staging the batch's weights does not fit in device memory";
            return copies;
        }
        lease_states(batch);
        struct BatchLeases {
            ModelManager& manager;
            const std::vector<TensorState*>& batch;
            bool merged = false;
            ~BatchLeases() {
                manager.finish_compute_backend_usage(batch);
                if (!merged)
                    manager.abandon_merge(batch);
            }
        } leases{*this, batch};
        bool capacity_failure = false;
        leases.merged         = merge(batch, capacity_failure, capacity_error);
        if (leases.merged) {
            return sd::AllocStatus::Success;
        }
        return capacity_failure ? sd::AllocStatus::DeviceAllocFailed : sd::AllocStatus::Failed;
    };
    LOG_INFO("merging immediate LoRA in batches to fit device memory (%zu targets)", units.size());
    while (!batches.empty()) {
        const auto [first, end] = batches.front();
        batches.pop_front();
        std::vector<TensorState*> batch;
        batch.reserve(end - first);
        for (size_t index = first; index < end; ++index) {
            batch.push_back(units[index].target);
            if (units[index].scale)
                batch.push_back(units[index].scale);
        }
        std::string capacity_error;
        const auto status = merge_batch(batch, capacity_error);
        if (status == sd::AllocStatus::Success)
            continue;
        if (status != sd::AllocStatus::DeviceAllocFailed)
            return status;
        if (end - first == 1) {
            LOG_ERROR("immediate LoRA does not fit in device memory: %s", capacity_error.c_str());
            return status;
        }
        const size_t middle = first + (end - first) / 2;
        batches.emplace_front(middle, end);
        batches.emplace_front(first, middle);
        LOG_INFO("merging immediate LoRA %zu targets at a time", middle - first);
    }
    return ensure_copies(states);
}

const ModelManager::TensorState* ModelManager::unmerged_weight(const std::vector<TensorState*>& states) const {
    for (const auto* state : states) {
        if (state != nullptr && merge_pending(*state))
            return state;
    }
    return nullptr;
}

bool ModelManager::lora_merge_target(const TensorState& state) const {
    const auto& resource = resource_of(state);
    if (state.tensor == nullptr || state.component == ModelComponent::LoRA || resource.loras_.empty() ||
        should_ignore(state) || (state.sources.empty() && is_optional_missing_tensor(state.name)))
        return false;
    if (needs_lora_staging(state))
        return true;
    // Shared weights merge only into separate compute copies; the rest merge in place.
    if (!resource.shared_weights_key_.empty() || state.component == ModelComponent::LatentUpsampler ||
        resource.model_sources_.count(state.source_file) != 0)
        return false;
    return !state.is_int8_weight || resource.lora_targets_.count(state.name) != 0;
}

bool ModelManager::merge_pending(const TensorState& state) const {
    const auto& resource = resource_of(state);
    // A nested preparation inside the merge graph leaves the resource being merged alone.
    return !resource.applying_loras_ && state.applied_epoch() != resource.current_lora_epoch_ && lora_merge_target(state);
}

std::vector<ModelManager::MergeUnit> ModelManager::pending_merges(const std::vector<TensorState*>& states) const {
    const std::unordered_set<const TensorState*> requested(states.begin(), states.end());
    std::vector<MergeUnit> units;
    for (auto* state : states) {
        if (state == nullptr || !merge_pending(*state))
            continue;
        auto* partner = has_lora_int8_pair(*state) ? state->lora_int8_partner : nullptr;
        if (partner && !state->is_int8_weight && requested.count(partner) != 0 && merge_pending(*partner))
            continue;
        units.push_back({state, state->is_int8_weight && partner && merge_pending(*partner) ? partner : nullptr});
    }
    return units;
}

bool ModelManager::ready_for_compute(const TensorState& state) const {
    if (should_ignore(state) || (state.sources.empty() && is_optional_missing_tensor(state.name)) || state.staged())
        return true;
    if (state.tensor->view_src) {
        // A view reads the copy of the weight it views.
        const ggml_tensor* root = state.tensor;
        while (root->view_src)
            root = root->view_src;
        const auto viewed = store_.tensor_index().find(root);
        return state.tensor->data && (viewed == store_.tensor_index().end() || viewed->second == &state ||
                                      ready_for_compute(*viewed->second));
    }
    return state.tensor->data && !needs_lora_staging(state) &&
           (state.usage_op == GGML_OP_CUSTOM ||
            (state.param_source() == ParamSource::Backend && state.compute_backend == state.params_backend()));
}

sd::AllocStatus ModelManager::ensure_copies(const std::vector<TensorState*>& states, uintptr_t prefetch_owner) {
    // Reclaims made for these weights may release some of them (reload bytes in the plan), so
    // loading repeats until a pass leaves every weight in place.
    for (int pass = 0; pass < 3; ++pass) {
        bool load_capacity = false, staging_capacity = false;
        if (!load_tensors_to_params_backend(states, &load_capacity, prefetch_owner) ||
            !stage_tensors_to_compute_backend(states, staging_capacity, prefetch_owner) || !ensure_host_capacity(0, states)) {
            return load_capacity || staging_capacity ? sd::AllocStatus::DeviceAllocFailed : sd::AllocStatus::Failed;
        }
        if (std::all_of(states.begin(), states.end(), [&](const TensorState* state) { return ready_for_compute(*state); }))
            return sd::AllocStatus::Success;
    }
    for (const auto* state : states) {
        if (!ready_for_compute(*state)) {
            LOG_ERROR("model manager could not prepare weight '%s' for %s", state->name.c_str(),
                      state->compute_backend ? ggml_backend_name(state->compute_backend) : "compute");
            break;
        }
    }
    return sd::AllocStatus::Failed;
}

void ModelManager::release_unprepared(const std::vector<TensorState*>& states) {
    const std::unordered_set<TensorState*> failed(states.begin(), states.end());
    store_.release_compute_staging_blocks(false, &failed);
    store_.release_params_storage_blocks(false, &failed);
}

uint64_t ModelManager::lease_states(const std::vector<TensorState*>& states, uint64_t use_epoch) {
    if (use_epoch == 0)
        use_epoch = ++residency_epoch_;
    for (auto* state : states) {
        store_.lease(*state);
        state->last_use_epoch = use_epoch;
    }
    return use_epoch;
}

void ModelManager::abandon_merge(const std::vector<TensorState*>& states) {
    // A failed merge may have written compute copies and, for weights merged in place, their
    // storage copies. Both kinds are dropped so the next merge starts from the originals.
    std::unordered_set<TensorState*> staged, in_place;
    for (auto* state : states) {
        if (state->staged())
            staged.insert(state);
        else if (!needs_lora_staging(*state) && merge_pending(*state))
            in_place.insert(state);
    }
    if (!staged.empty() && !store_.discard_lora_staging(staged)) {
        invalidate_sources({states.begin(), states.end()});
        return;
    }
    if (!in_place.empty())
        invalidate_sources(in_place);
}

bool ModelManager::merge_candidates(Resource& resource,
                                    const std::vector<MergeUnit>& units,
                                    std::vector<sd::lora::MergeCandidate>& candidates,
                                    std::vector<TensorState*>& owners) {
    for (const auto& unit : units) {
        for (auto* state : {unit.target, unit.scale}) {
            if (!state)
                continue;
            // Selection is done; only the copies the merge writes are checked here.
            if (needs_lora_staging(*state) && !state->staged())
                return false;
            if (state->compute_backend == nullptr) {
                LOG_ERROR("model manager compute backend is null for lora target tensor '%s'", state->name.c_str());
                return false;
            }
            if (state->tensor->buffer != nullptr &&
                ggml_backend_buffer_get_type(state->tensor->buffer) == split_buffer_type_for(*state)) {
                if (!resource.warned_split_lora_skip_) {
                    LOG_WARN(
                        "model manager skipping direct lora application to row-split tensors "
                        "(use --lora-apply-mode at_runtime with row split)");
                    resource.warned_split_lora_skip_ = true;
                }
                store_.mark_merged(*state, resource.current_lora_epoch_);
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
            } else if (has_lora_int8_pair(*state)) {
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

void ModelManager::commit_merged(const std::vector<TensorState*>& states, uint64_t epoch) {
    for (auto* state : states)
        store_.mark_merged(*state, epoch);
}

#include "weights/residency.h"

#include <algorithm>
#include <deque>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <unordered_set>
#include <utility>

#include "core/ggml_extend_backend.h"
#include "core/util.h"

// Weight preparation: loads and stages a graph's weights, merges pending LoRA versions into the
// copies and commits them. Allocation, reading, leases, merges and rollback share one lifecycle,
// so the flow and its intermediate state stay inside Residency; the merge itself is supplied.

namespace sd::weights {
    bool Residency::weights_ready(const std::vector<ggml_tensor*>& tensors) const {
        std::vector<TensorState*> states;
        return resolve(tensors, states) && std::all_of(states.begin(), states.end(), [&](const TensorState* state) {
            return ready_for_compute(*state) && !merge_pending(*state);
        });
    }

    AllocStatus Residency::prepare(const std::vector<ggml_tensor*>& tensors, bool prefetch_upload) {
        struct UploadScope {
            bool& enabled;
            bool saved;
            ~UploadScope() { enabled = saved; }
        } scope{prefetch_upload_, prefetch_upload_};
        prefetch_upload_ = prefetch_upload;
        const auto merge = merges_();
        return prepare(tensors, *merge);
    }

    AllocStatus Residency::prepare(const std::vector<ggml_tensor*>& tensors, LoraMerge& merger) {
        if (tensors.empty())
            return AllocStatus::Success;
        std::vector<TensorState*> states;
        if (!resolve(tensors, states))
            return AllocStatus::Failed;
        for (const auto* state : states) {
            if (state != nullptr && state->sources.empty()) {
                LOG_ERROR("required tensor '%s' is missing from model metadata", state->name.c_str());
                return AllocStatus::Failed;
            }
        }
        if (states.empty())
            return AllocStatus::Success;

        prefetcher_.activate_model(states);
        std::map<ggml_backend_t, std::vector<TensorState*>> by_compute;
        for (auto* state : states) {
            if (state->compute_backend && !sd_backend_is_cpu(state->compute_backend))
                by_compute[state->compute_backend].push_back(state);
        }
        std::vector<ggml_backend_t> devices;
        for (const auto& [backend, group] : by_compute) {
            place_first_loads({backend}, group);
            devices.push_back(backend);
        }

        // When the request does not fit, preparation falls back in this order:
        //   copies: 1. drop the current host read-ahead, 2. revoke device read-ahead,
        //           3. reclaim queued host read-ahead;
        //   merge:  4. yield unmodified originals while merging, 5. merge in batches from the originals.
        // Merged copies are as large as their originals, so when the copies do not fit, merging in
        // batches would not fit at the end either.
        const auto copies = ensure_copies_releasing_read_ahead(states, devices);
        prefetcher_.release_loaded_model_batches();
        if (copies != AllocStatus::Success)
            return copies;
        return merge_loras(states, merger);
    }

    AllocStatus Residency::ensure_copies_releasing_read_ahead(const std::vector<TensorState*>& states,
                                                             const std::vector<ggml_backend_t>& devices) {
        auto copies = ensure_copies(states);
        auto retry  = [&] {
            release_unprepared(states);
            copies = ensure_copies(states);
        };
        // The current segment's host read-ahead only serves this first pass, so it is released either
        // way. If host memory ran out while it was held, retry once without it.
        const bool dropped_current = prefetcher_.drop_current_host();
        if (dropped_current && copies == AllocStatus::AllocFailed)
            retry();
        // Each remaining step answers one failure and repeats while it frees something.
        const std::pair<AllocStatus, std::function<bool()>> steps[] = {
            {AllocStatus::DeviceAllocFailed, [&] {
                 return std::any_of(devices.begin(), devices.end(), [&](auto backend) { return prefetcher_.revoke_device(backend); });
             }},
            {AllocStatus::AllocFailed, [&] { return prefetcher_.reclaim_queued_host(); }},
        };
        auto release_next = [&] {
            return std::any_of(std::begin(steps), std::end(steps), [&](const auto& step) {
                return copies == step.first && step.second();
            });
        };
        while (release_next())
            retry();
        if (copies != AllocStatus::Success)
            release_unprepared(states);
        return copies;
    }

    AllocStatus Residency::merge_loras(const std::vector<TensorState*>& states, LoraMerge& merger) {
        const auto commit   = [this](const std::vector<TensorState*>& written) { commit_merged(written); };
        const MergeFn merge = [&](const std::vector<TensorState*>& request, bool& capacity_failure, std::string& capacity_error) {
            return merger.merge(pending_merges(request), commit, capacity_failure, capacity_error);
        };

        // Merge pending LoRA versions, then commit them on the copies written. The merge leases the
        // request's weights, so its own reclaim cannot release them. The leases pass to the caller only
        // on success; a failure or an exception releases them and drops copies the merge may have written.
        const uint64_t use_epoch = lease_states(states);
        struct Leases {
            Residency& manager;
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
                    Residency& manager;
                    const std::vector<TensorState*>& states;
                    uint64_t epoch;
                    ~RestoreLeases() { manager.lease_states(states, epoch); }
                } restore{*this, yielding, use_epoch};
                capacity_failure = false;
                capacity_error.clear();
                merged = merge(states, capacity_failure, capacity_error);
                if (merged) {
                    const auto restored = ensure_copies(states);
                    if (restored != AllocStatus::Success) {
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
                merger.restart();
                return merge(batch, failed, error);
            };
            const auto status = merge_in_batches(states, merge_fresh, merger.batch_bytes());
            if (status != AllocStatus::Success)
                return status;
            lease_states(states, use_epoch);
            leases.held = true;
            if (const auto* missing = unmerged_weight(states)) {
                LOG_ERROR(
                    "not enough RAM to retain the LoRA-merged weight '%s' off the device "
                    "(raise --max-ram or use --lora-apply-mode forward)",
                    missing->name.c_str());
                return AllocStatus::Failed;
            }
        } else if (!merged) {
            return AllocStatus::Failed;
        }
        leases.held = false;
        store_.check_residency();
        return AllocStatus::Success;
    }

    AllocStatus Residency::merge_in_batches(const std::vector<TensorState*>& states, const MergeFn& merge, size_t batch_limit) {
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
            Residency& manager;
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
        const size_t limit = batch_limit;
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
            if (copies != AllocStatus::Success) {
                release_unprepared(batch);
                if (copies == AllocStatus::DeviceAllocFailed)
                    capacity_error = "staging the batch's weights does not fit in device memory";
                return copies;
            }
            lease_states(batch);
            struct BatchLeases {
                Residency& manager;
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
                return AllocStatus::Success;
            }
            return capacity_failure ? AllocStatus::DeviceAllocFailed : AllocStatus::Failed;
        };
        LOG_INFO("merging LoRA in batches to fit device memory (%zu targets)", units.size());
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
            if (status == AllocStatus::Success)
                continue;
            if (status != AllocStatus::DeviceAllocFailed)
                return status;
            if (end - first == 1) {
                LOG_ERROR("LoRA merge does not fit in device memory: %s", capacity_error.c_str());
                return status;
            }
            const size_t middle = first + (end - first) / 2;
            batches.emplace_front(middle, end);
            batches.emplace_front(first, middle);
            LOG_INFO("merging LoRA for %zu targets at a time", middle - first);
        }
        return ensure_copies(states);
    }

    const TensorState* Residency::unmerged_weight(const std::vector<TensorState*>& states) const {
        for (const auto* state : states) {
            if (state != nullptr && merge_pending(*state))
                return state;
        }
        return nullptr;
    }

    bool Residency::lora_merge_target(const TensorState& state) const {
        const auto& resource = *state.resource;
        if (state.tensor == nullptr || state.component == ModelComponent::LoRA || !resource.has_loras_ ||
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

    bool Residency::merge_pending(const TensorState& state) const {
        const auto& resource = *state.resource;
        // A nested preparation inside the merge graph leaves the resource being merged alone.
        return !resource.applying_loras_ && state.applied_epoch() != resource.current_lora_epoch_ && lora_merge_target(state);
    }

    std::vector<MergeUnit> Residency::pending_merges(const std::vector<TensorState*>& states) const {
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

    bool Residency::ready_for_compute(const TensorState& state) const {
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

    AllocStatus Residency::ensure_copies(const std::vector<TensorState*>& states) {
        // Reclaims made for these weights may release some of them (reload bytes in the plan), so
        // loading repeats until a pass leaves every weight in place.
        for (int pass = 0; pass < 3; ++pass) {
            auto status = load_tensors_to_params_backend(states, true);
            if (status == AllocStatus::Success)
                status = stage_tensors_to_compute_backend(states);
            if (status == AllocStatus::Success && !ensure_host_capacity(0, states))
                status = AllocStatus::AllocFailed;
            if (status != AllocStatus::Success)
                return status;
            if (std::all_of(states.begin(), states.end(), [&](const TensorState* state) { return ready_for_compute(*state); }))
                return AllocStatus::Success;
        }
        for (const auto* state : states) {
            if (!ready_for_compute(*state)) {
                LOG_ERROR("weight residency could not prepare weight '%s' for %s", state->name.c_str(),
                          state->compute_backend ? ggml_backend_name(state->compute_backend) : "compute");
                break;
            }
        }
        return AllocStatus::Failed;
    }

    void Residency::commit_merged(const std::vector<TensorState*>& states) {
        for (auto* state : states)
            store_.mark_merged(*state, state->resource->current_lora_epoch_);
    }

    void Residency::release_unprepared(const std::vector<TensorState*>& states) {
        const std::unordered_set<TensorState*> failed(states.begin(), states.end());
        store_.release_compute_staging_blocks(false, &failed);
        store_.release_params_storage_blocks(false, &failed);
    }

    uint64_t Residency::lease_states(const std::vector<TensorState*>& states, uint64_t use_epoch) {
        if (use_epoch == 0)
            use_epoch = store_.next_use_epoch();
        for (auto* state : states) {
            store_.lease(*state);
            state->last_use_epoch = use_epoch;
        }
        return use_epoch;
    }

    void Residency::abandon_merge(const std::vector<TensorState*>& states) {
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
}

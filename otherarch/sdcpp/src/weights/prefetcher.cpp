#include "weights/prefetcher.h"

#include <algorithm>

#include "core/util.h"
#include "weights/device_residency_manager.h"

namespace sd::weights {
    size_t WeightPrefetcher::distance(Segment key) const {
        const auto current = current_.find(key.first);
        return current == current_.end() ? key.second : key.second - std::min(key.second, current->second);
    }

    void WeightPrefetcher::enter(uintptr_t session, size_t segment) {
        current_[session] = segment;
        const Segment key{session, segment};
        const auto it = jobs_.find(key);
        active_.push_back(key);
        if (it == jobs_.end())
            return;
        try {
            auto& job = *it->second;
            job.submit(transfers_, UploadPhase::AfterCompute);
            job.commit(store_, policy_, store_.next_use_epoch());
            if (job.empty())
                jobs_.erase(it);
        } catch (...) {
            leave(session);
            throw;
        }
    }

    void WeightPrefetcher::leave(uintptr_t session) {
        GGML_ASSERT(!active_.empty() && active_.back().first == session);
        jobs_.erase(active_.back());
        active_.pop_back();
    }

    void WeightPrefetcher::finish(uintptr_t session) {
        auto end = jobs_.upper_bound({session, SIZE_MAX});
        while (end != jobs_.begin()) {
            const auto it = std::prev(end);
            if (it->first.first != session)
                break;
            end = jobs_.erase(it);
        }
        current_.erase(session);
    }

    void WeightPrefetcher::schedule(uintptr_t session, size_t current,
                                const std::vector<std::vector<ggml_tensor*>>& segments,
                                const DeviceMemoryRequest& memory,
                                const std::vector<size_t>& segment_workspace_bytes,
                                size_t workspace_bytes) {
        if (current + 1 >= segments.size())
            return;
        current_[session] = current;

        const auto nearest = std::find_if(segments.begin() + current + 1, segments.end(),
                                          [](const auto& params) { return !params.empty(); });
        if (nearest == segments.end())
            return;
        const auto nearest_index = static_cast<size_t>(nearest - segments.begin());
        const auto existing = jobs_.find({session, nearest_index});
        if (existing != jobs_.end() && existing->second->promote_host(store_, policy_) && existing->second->empty())
            jobs_.erase(existing);
        std::unordered_set<ggml_tensor*> seen(segments[current].begin(), segments[current].end());
        bool allow_uploads = true;
        size_t peak_workspace = workspace_bytes;
        for (size_t segment = current + 1; segment < segments.size(); ++segment) {
            if (!segment_workspace_bytes.empty())
                peak_workspace = std::max(peak_workspace, segment_workspace_bytes[segment]);
            std::vector<ggml_tensor*> tensors;
            for (auto* tensor : segments[segment]) {
                if (seen.insert(tensor).second)
                    tensors.push_back(tensor);
            }
            const Segment key{session, segment};
            if (!tensors.empty() && jobs_.count(key) == 0 &&
                schedule_segment(key, memory, tensors, nearest_index, segments, allow_uploads,
                                 peak_workspace - workspace_bytes) == Admission::DeviceFull)
                allow_uploads = false;
        }
    }

    WeightPrefetcher::Admission WeightPrefetcher::schedule_segment(
        Segment key, const DeviceMemoryRequest& memory, const std::vector<ggml_tensor*>& tensors,
        size_t nearest, const std::vector<std::vector<ggml_tensor*>>& segments,
        bool allow_uploads, size_t workspace_growth) {
        const auto end = jobs_.upper_bound({key.first, SIZE_MAX});
        const bool allow_files = std::none_of(jobs_.upper_bound(key), end, [](const auto& entry) {
            return entry.second->has_file();
        });
        auto plan = policy_.plan_prefetch(tensors);
        for (auto& entry : plan.entries)
            entry.early_upload &= allow_uploads;
        plan.entries.erase(std::remove_if(plan.entries.begin(), plan.entries.end(), [&](const auto& entry) {
            return entry.source == PrefetchSource::File ? !allow_files : !allow_uploads;
        }), plan.entries.end());

        PrefetchBuffer buffer{plan.reusable_type, plan.reusable_bytes};
        auto request = memory;
        request.quiet = true;
        const bool lookahead = key.second != nearest;
        // Keep room for workspace growth before the lookahead weights are used.
        if (lookahead)
            request.pending_allocation_bytes += std::min(workspace_growth, SIZE_MAX - request.pending_allocation_bytes);
        auto reserve = [&](const std::vector<ggml_tensor*>& uploads, PrefetchBuffer* reuse) {
            request.prefetch_buffer = reuse;
            if (!lookahead) {
                const auto order = eviction_order(segments);
                const DeviceAdmission device{request, uploads, segments[nearest], order};
                return policy_.admit_device(device, PrefetchReclaim::Weights);
            }
            auto required = segments[nearest];
            required.insert(required.end(), uploads.begin(), uploads.end());
            const std::vector<ggml_tensor*> protected_params;
            const std::vector<std::vector<ggml_tensor*>> order;
            const DeviceAdmission device{request, required, protected_params, order};
            return policy_.admit_device(device, PrefetchReclaim::IdleBuffers);
        };

        std::vector<ggml_tensor*> resident, uploads;
        for (const auto& entry : plan.entries) {
            if (entry.source == PrefetchSource::Resident)
                resident.push_back(entry.state->tensor);
            else if (entry.early_upload)
                uploads.push_back(entry.state->tensor);
        }
        if (!uploads.empty()) {
            uploads.insert(uploads.end(), resident.begin(), resident.end());
            if (!reserve(uploads, nullptr)) {
                for (auto& entry : plan.entries)
                    entry.early_upload = false;
                uploads.clear();
            }
        }
        const bool device_full = uploads.empty() && !resident.empty() && !reserve(resident, buffer.type ? &buffer : nullptr);
        if (device_full) {
            plan.entries.erase(std::remove_if(plan.entries.begin(), plan.entries.end(), [](const auto& entry) {
                return entry.source == PrefetchSource::Resident;
            }), plan.entries.end());
        }
        if (!plan.entries.empty()) {
            for (auto& entry : plan.entries) {
                if (entry.early_upload)
                    entry.early_upload = policy_.still_current(*entry.state, {PrefetchSource::File, entry.publication});
            }
            auto job = std::make_unique<PrefetchJob>();
            job->prepare(policy_, {reservations_, transfers_, file_transfers_, reader_}, plan, buffer);
            if (!job->empty()) {
                jobs_.emplace(key, std::move(job));
                LOG_DEBUG("scheduled weight prefetch for segment %zu", key.second + 1);
            }
        }
        return device_full ? Admission::DeviceFull : Admission::Continue;
    }

    void WeightPrefetcher::submit(uintptr_t session, UploadPhase phase) {
        for (auto it = jobs_.lower_bound({session, 0}); it != jobs_.end() && it->first.first == session; ++it) {
            if (!it->second->submit(transfers_, phase))
                break;
        }
    }

    const ggml_tensor* WeightPrefetcher::host_copy(const TensorState& state) const {
        if (active_.empty())
            return nullptr;
        const auto it = jobs_.find(active_.back());
        return it == jobs_.end() ? nullptr : it->second->host_copy(state);
    }

    bool WeightPrefetcher::drop_current_host() {
        if (active_.empty())
            return false;
        return drop_host(jobs_.find(active_.back()), false);
    }

    WeightPrefetcher::Jobs::iterator WeightPrefetcher::victim(const std::function<bool(const PrefetchJob&)>& eligible) {
        auto best = jobs_.end();
        for (auto it = jobs_.begin(); it != jobs_.end(); ++it) {
            const auto ahead = distance(it->first);
            if (revocable(it->first) && eligible(*it->second) &&
                (best == jobs_.end() || ahead > distance(best->first)))
                best = it;
        }
        return best;
    }

    bool WeightPrefetcher::revoke_device(ggml_backend_t backend) {
        const auto it = victim([&](const auto& job) { return job.has_device(backend); });
        if (it == jobs_.end())
            return false;
        it->second->revoke_device(backend);
        if (it->second->empty())
            jobs_.erase(it);
        return true;
    }

    WeightPrefetcher::RevocableDevice WeightPrefetcher::revocable_device(ggml_backend_t backend) const {
        RevocableDevice result;
        const auto device = backend ? ggml_backend_get_device(backend) : nullptr;
        if (!device)
            return result;
        std::map<const TensorState*, size_t> copies;
        for (const auto& [key, job] : jobs_) {
            if (revocable(key) && job->has_device(backend)) {
                const size_t bytes = job->device_staging(backend, copies);
                result.bytes += std::min(bytes, SIZE_MAX - result.bytes);
            }
        }
        for (const auto& [state, count] : copies) {
            if (count >= reservations_.device_copies(*state, device))
                result.released_copies.insert(state);
        }
        return result;
    }

    bool WeightPrefetcher::drop_host(Jobs::iterator entry, bool queued) {
        if (entry == jobs_.end())
            return false;
        auto& job = *entry->second;
        if (job.has_file()) {
            job.drop_host();
        } else if (!queued || !job.drop_host_staging()) {
            return false;
        }
        if (job.empty())
            jobs_.erase(entry);
        return true;
    }

    bool WeightPrefetcher::reclaim_completed_host() {
        return drop_host(victim([](const auto& job) { return job.has_completed_host_read(); }), false);
    }

    bool WeightPrefetcher::reclaim_queued_host() {
        return drop_host(victim([](const auto& job) { return job.has_file() || job.has_host_staging(); }), true);
    }

    bool WeightPrefetcher::contains(TensorState* state) const {
        return std::any_of(jobs_.begin(), jobs_.end(), [&](const auto& entry) { return entry.second->contains(state); });
    }

    void WeightPrefetcher::collect_protected(std::unordered_set<TensorState*>& states) const {
        for (const auto& entry : jobs_)
            entry.second->collect_protected(states);
    }

    void WeightPrefetcher::invalidate(const std::function<bool(TensorState*)>& matches) {
        for (auto it = jobs_.begin(); it != jobs_.end();) {
            if (it->second->references(matches))
                it = jobs_.erase(it);
            else
                ++it;
        }
    }

    void WeightPrefetcher::clear() {
        while (!jobs_.empty())
            jobs_.erase(std::prev(jobs_.end()));
    }
}

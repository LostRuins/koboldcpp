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
                                    const DeviceMemoryRequest& memory) {
        if (current + 1 >= segments.size())
            return;
        current_[session] = current;

        std::unordered_set<ggml_tensor*> seen(segments[current].begin(), segments[current].end());
        bool next = true;
        for (size_t segment = current + 1; segment < segments.size(); ++segment) {
            if (segments[segment].empty())
                continue;
            std::vector<ggml_tensor*> tensors;
            for (auto* tensor : segments[segment]) {
                if (seen.insert(tensor).second)
                    tensors.push_back(tensor);
            }
            if (!tensors.empty())
                schedule_segment({session, segment}, memory, tensors, segments, next);
            // Even a fully resident segment provides a compute window for the following upload.
            next = false;
        }
    }

    void WeightPrefetcher::schedule_segment(
        Segment key, const DeviceMemoryRequest& memory, const std::vector<ggml_tensor*>& tensors,
        const std::vector<std::vector<ggml_tensor*>>& segments, bool next) {
        auto existing = jobs_.find(key);
        if (existing != jobs_.end()) {
            if (!next || existing->second->has_uploads())
                return;
            if (existing->second->promote_host(store_, policy_) && existing->second->empty()) {
                jobs_.erase(existing);
                existing = jobs_.end();
            }
        }
        const auto end = jobs_.upper_bound({key.first, SIZE_MAX});
        const bool allow_files = existing == jobs_.end() &&
                                 std::none_of(jobs_.upper_bound(key), end, [](const auto& entry) {
                                     return entry.second->has_file();
                                 });
        if (!next && !allow_files)
            return;
        auto plan = policy_.plan_prefetch(tensors, !next);
        if (plan.entries.empty() && existing == jobs_.end())
            return;

        // Keep this batch out of the reclaim candidates while admitting its upload.
        auto job = existing == jobs_.end() ? std::make_unique<PrefetchJob>() : std::move(jobs_.extract(existing).mapped());
        PrefetchResources resources{reservations_, transfers_, file_transfers_, reader_};
        if (allow_files) {
            job->read_ahead(policy_, resources, plan);
            if (job->has_file())
                LOG_DEBUG("scheduled weight file read-ahead for segment %zu", key.second + 1);
        }
        if (next) {
            std::vector<ggml_tensor*> resident;
            for (const auto& entry : plan.entries) {
                if (entry.source == PrefetchSource::Resident)
                    resident.push_back(entry.state->tensor);
            }
            auto uploads = job->file_uploads(policy_);
            const bool has_file_upload = !uploads.empty();
            uploads.insert(uploads.end(), resident.begin(), resident.end());
            if (!uploads.empty()) {
                PrefetchBuffer buffer{plan.reusable_type, plan.reusable_bytes};
                auto request = memory;
                request.quiet = true;
                const auto order = eviction_order(segments);
                auto reserve = [&](const std::vector<ggml_tensor*>& params, bool reuse) {
                    request.prefetch_buffer = reuse && buffer.type ? &buffer : nullptr;
                    return policy_.admit_device({request, params, segments[key.second], order});
                };
                const bool admitted = reserve(uploads, !has_file_upload);
                if (admitted || (has_file_upload && !resident.empty() && reserve(resident, true)))
                    job->prepare_uploads(policy_, resources, plan, buffer, admitted && has_file_upload);
            }
        }
        if (job->has_uploads())
            LOG_DEBUG("scheduled weight upload for segment %zu", key.second + 1);
        if (!job->empty())
            jobs_.emplace(key, std::move(job));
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

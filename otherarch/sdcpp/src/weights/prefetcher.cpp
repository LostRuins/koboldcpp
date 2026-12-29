#include "weights/prefetcher.h"

#include <algorithm>

#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "weights/device_residency_manager.h"

namespace sd::weights {
    size_t WeightPrefetcher::distance(Segment key) const {
        const auto current = current_.find(key.first);
        return current == current_.end() ? key.second : key.second - std::min(key.second, current->second);
    }

    void WeightPrefetcher::enter(uintptr_t session, size_t segment, ggml_backend_t consumer) {
        current_model_.start();
        current_[session] = segment;
        const Segment key{session, segment};
        const auto it = jobs_.find(key);
        active_.push_back(key);
        if (it == jobs_.end())
            return;
        try {
            auto& job = *it->second;
            job.submit(transfers_, UploadPhase::AfterCompute);
            job.commit(store_, policy_, store_.next_use_epoch(), consumer);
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
        const bool prime_readers = current == 0 && !host_pool_.empty() && memory.compute_backend &&
                                   sd_backend_is_amd_vulkan(ggml_backend_get_device(memory.compute_backend));
        size_t streaming_reads = 0;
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
            // Start both readers from the warm pool. Allocating the rest of the
            // Vulkan host buffers here can stall submission after a short prelude.
            if (prime_readers && !next) {
                const auto job = jobs_.find({session, segment});
                if (job != jobs_.end() && job->second->streams_file() && ++streaming_reads == 2)
                    break;
            }
            // Even a fully resident segment provides a compute window for the following upload.
            next = false;
        }
    }

    void WeightPrefetcher::schedule_segment(
        Segment key, const DeviceMemoryRequest& memory, const std::vector<ggml_tensor*>& tensors,
        const std::vector<std::vector<ggml_tensor*>>& segments, bool next) {
        const bool shared_queue = sd_backend_is(memory.compute_backend, "ROCm");
        auto existing = jobs_.find(key);
        // The shared upload queue also preserves order across consecutive RAM batches.
        const bool resident_ahead = shared_queue && !next && distance(key) == 2 && existing == jobs_.end() &&
                                    std::all_of(tensors.begin(), tensors.end(), [&](auto* tensor) {
                                        const auto it = store_.tensor_index().find(tensor);
                                        return it != store_.tensor_index().end() && it->second->loaded();
                                    });
        bool ahead = resident_ahead;
        if (existing != jobs_.end()) {
            // A ready second upload can absorb a copy that runs longer than one segment.
            if (!next && distance(key) == 2 && existing->second->streams_file() && existing->second->has_completed_host_read()) {
                const auto first = jobs_.find({key.first, key.second - 1});
                ahead = first != jobs_.end() && first->second->has_uploads() && (shared_queue || first->second->streams_file());
            }
            if ((!next && !ahead) || existing->second->has_uploads())
                return;
            if (existing->second->promote_host(store_, policy_) && existing->second->empty()) {
                jobs_.erase(existing);
                existing = jobs_.end();
            }
        }
        const auto end = jobs_.upper_bound({key.first, SIZE_MAX});
        // An eviction can leave a hole before already completed streaming reads.
        // Only outstanding reads can delay a nearer batch in the file queue.
        const bool allow_files = existing == jobs_.end() &&
                                 std::none_of(jobs_.upper_bound(key), end, [](const auto& entry) {
                                     const auto& later = *entry.second;
                                     return later.has_file() && !(later.streams_file() && later.has_completed_host_read());
                                 });
        if (!next && !ahead && !allow_files)
            return;
        // A completed model read can feed the next segment's normal asynchronous upload.
        if (next) {
            for (auto* phase : {&current_model_, &next_model_}) {
                auto& jobs = phase->jobs;
                jobs.erase(std::remove_if(jobs.begin(), jobs.end(), [&](const auto& job) {
                    return job->has_completed_host_read() &&
                           std::any_of(tensors.begin(), tensors.end(), [&](auto* tensor) {
                               const auto found = store_.tensor_index().find(tensor);
                               return found != store_.tensor_index().end() && job->contains(found->second);
                           }) &&
                           job->promote_host(store_, policy_) && job->empty();
                }), jobs.end());
            }
        }
        auto plan = policy_.plan_prefetch(tensors, !next && !resident_ahead);
        if (plan.entries.empty() && existing == jobs_.end())
            return;

        // Keep this batch out of the reclaim candidates while admitting its upload.
        auto job = existing == jobs_.end() ? std::make_unique<PrefetchJob>() : std::move(jobs_.extract(existing).mapped());
        // Detached segment reads can run in parallel. Model reads share loaders and stay on one queue.
        const bool alternate = key.second % 2 && (job->has_file() ? job->streams_file() : plan.stream_file);
        // Multiple copy kernels on the same HIP device compete for PCIe bandwidth
        // and delay the segment that is needed first. Keep both file readers active.
        auto& file_queue = shared_queue ? transfers_ : (alternate ? streaming_transfers_ : file_transfers_);
        PrefetchResources resources{reservations_, transfers_, file_queue,
                                    alternate ? streaming_reader_ : reader_, nullptr, &host_pool_};
        if (allow_files) {
            job->read_ahead(policy_, resources, plan);
            if (job->has_file())
                LOG_DEBUG("scheduled weight file read-ahead for segment %zu", key.second + 1);
        }
        if (next || ahead) {
            std::vector<ggml_tensor*> resident;
            for (const auto& entry : plan.entries) {
                if (entry.source == PrefetchSource::Resident)
                    resident.push_back(entry.state->tensor);
            }
            PrefetchBuffer buffer{plan.reusable_type, plan.reusable_bytes};
            auto uploads = job->file_uploads(policy_, resident.empty() ? &buffer : nullptr);
            const bool has_file_upload = !uploads.empty();
            uploads.insert(uploads.end(), resident.begin(), resident.end());
            if (!uploads.empty() && (!ahead || buffer.type)) {
                auto request = memory;
                request.quiet = true;
                const auto order = eviction_order(segments);
                auto reserve = [&](const std::vector<ggml_tensor*>& params, bool file_upload) {
                    request.prefetch_buffer = (!file_upload || resident.empty()) && buffer.type ? &buffer : nullptr;
                    return policy_.admit_device({request, params, segments[key.second], order, file_upload});
                };
                const bool admitted = reserve(uploads, has_file_upload);
                if (admitted || (has_file_upload && !resident.empty() && reserve(resident, false)))
                    job->prepare_uploads(policy_, resources, plan, buffer, admitted && has_file_upload);
                job->defer_release(reservations_, request.compute_backend, buffer);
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

    bool WeightPrefetcher::planned(size_t phase, uint64_t resource) const {
        return next_model_.phase == phase && next_model_.resource == resource;
    }

    void WeightPrefetcher::schedule_model(size_t phase, uint64_t resource, size_t budget, std::vector<PrefetchCandidate> candidates) {
        if (candidates.empty() || !budget || planned(phase, resource))
            return;
        ModelReadPlan window{budget, {}};
        PrefetchResources resources{reservations_, transfers_, file_transfers_, reader_, &window};
        while (!candidates.empty() && window.remaining) {
            auto plan = plan_prefetch_batch(candidates, std::min(window.remaining, MAX_WEIGHT_BLOCK_BYTES), HOST_WEIGHT_BLOCK_BYTES);
            if (plan.entries.empty())
                break;
            auto job = std::make_unique<PrefetchJob>();
            job->read_ahead(policy_, resources, plan);
            if (!job->has_file())
                break;
            next_model_.jobs.emplace_back(std::move(job));
            next_model_.phase = phase;
            next_model_.resource = resource;
            next_model_.queued = window.queued;
            std::unordered_set<TensorState*> selected;
            for (const auto& entry : plan.entries)
                selected.insert(entry.state);
            candidates.erase(std::remove_if(candidates.begin(), candidates.end(), [&](const auto& item) {
                return selected.count(item.entry.state);
            }), candidates.end());
        }
        if (window.queued)
            LOG_VERBOSE("model prefetch: queued %.2f MiB in %zu %s for phase %zu (%.2f MiB budget)",
                        window.queued / (1024.0 * 1024.0), next_model_.jobs.size(),
                        next_model_.jobs.size() == 1 ? "batch" : "batches", phase + 1, budget / (1024.0 * 1024.0));
    }

    void WeightPrefetcher::advance_model_phase(size_t current, size_t next, uint64_t resource) {
        host_pool_.clear();
        if (current_model_.phase != current)
            current_model_.finish();
        if (next_model_.phase == current && current != SIZE_MAX)
            std::swap(current_model_, next_model_);
        if (next_model_.phase != next || next_model_.resource != resource)
            next_model_.finish();
    }

    void WeightPrefetcher::ModelPhase::start() {
        if (!queued)
            return;
        // Once foreground loading starts, leave unread weights to the segment pipeline.
        while (!jobs.empty() && jobs.back()->has_queued_host_read())
            jobs.pop_back();
        size_t completed = 0;
        for (const auto& job : jobs)
            completed += job->ready_model_bytes();
        constexpr double mib = 1024.0 * 1024.0;
        LOG_VERBOSE("model prefetch: phase %zu summary: queued %.2f MiB, completed %.2f MiB, incomplete %.2f MiB",
                    phase + 1, queued / mib, completed / mib, (queued - completed) / mib);
        queued = 0;
    }

    void WeightPrefetcher::ModelPhase::finish() {
        while (!jobs.empty())
            jobs.pop_back();
        *this = {};
    }

    void WeightPrefetcher::activate_model(const std::vector<TensorState*>& states) {
        for (auto* phase : {&current_model_, &next_model_}) {
            auto& jobs = phase->jobs;
            for (size_t i = jobs.size(); i-- > 0;) {
                auto& job = *jobs[i];
                if (std::none_of(states.begin(), states.end(), [&](auto* state) {
                        return !state->loaded() && !state->staged() && job.contains(state);
                    }))
                    continue;
                const bool queued = job.has_queued_host_read();
                if (!queued)
                    job.commit(store_, policy_, store_.next_use_epoch());
                if (queued || job.empty())
                    jobs.erase(jobs.begin() + i);
            }
        }
    }

    void WeightPrefetcher::release_loaded_model_batches() {
        for (auto* phase : {&current_model_, &next_model_}) {
            auto& jobs = phase->jobs;
            jobs.erase(std::remove_if(jobs.begin(), jobs.end(), [](const auto& job) { return job->consumed(); }), jobs.end());
        }
    }

    bool WeightPrefetcher::reclaim_model(bool wait) {
        for (auto* phase : {&next_model_, &current_model_}) {
            auto& jobs = phase->jobs;
            for (size_t i = jobs.size(); i-- > 0;) {
                if (!jobs[i]->release_model_read(wait))
                    continue;
                LOG_DEBUG("model prefetch: reclaiming batch for phase %zu", phase->phase + 1);
                jobs.erase(jobs.begin() + i);
                return true;
            }
        }
        return false;
    }

    const ggml_tensor* WeightPrefetcher::host_copy(const TensorState& state) const {
        if (!active_.empty()) {
            const auto it = jobs_.find(active_.back());
            if (it != jobs_.end())
                if (const auto* ready = it->second->host_copy(state))
                    return ready;
        }
        for (const auto* phase : {&current_model_, &next_model_})
            for (const auto& job : phase->jobs)
                if (const auto* ready = job->host_copy(state))
                    return ready;
        return nullptr;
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

    size_t WeightPrefetcher::spare_host_bytes() const {
        size_t bytes = 0;
        for (const auto& slot : host_pool_)
            bytes += slot.bytes();
        return bytes;
    }

    bool WeightPrefetcher::release_spare_host() {
        if (host_pool_.empty())
            return false;
        host_pool_.pop_front();
        return true;
    }

    bool WeightPrefetcher::reclaim_host_without_read_wait() {
        if (release_spare_host())
            return true;
        if (reclaim_model())
            return true;
        // Prefer losing a completed segment prefetch to stalling the foreground on unrelated model I/O.
        return drop_host(victim([](const auto& job) { return job.has_completed_host_read(); }), false);
    }

    bool WeightPrefetcher::reclaim_queued_host() {
        if (reclaim_host_without_read_wait() || reclaim_model(true))
            return true;
        return drop_host(victim([](const auto& job) { return job.has_file() || job.has_host_staging(); }), true);
    }

    bool WeightPrefetcher::contains(TensorState* state) const {
        for (const auto* phase : {&current_model_, &next_model_})
            for (const auto& job : phase->jobs)
                if (job->contains(state))
                    return true;
        return std::any_of(jobs_.begin(), jobs_.end(), [&](const auto& entry) { return entry.second->contains(state); });
    }

    void WeightPrefetcher::collect_protected(std::unordered_set<TensorState*>& states) const {
        for (const auto& entry : jobs_)
            entry.second->collect_protected(states);
    }

    void WeightPrefetcher::invalidate(const std::function<bool(TensorState*)>& matches) {
        for (auto* phase : {&current_model_, &next_model_}) {
            auto& jobs = phase->jobs;
            for (size_t i = jobs.size(); i-- > 0;)
                if (jobs[i]->references(matches))
                    jobs.erase(jobs.begin() + i);
        }
        for (auto it = jobs_.begin(); it != jobs_.end();) {
            if (it->second->references(matches))
                it = jobs_.erase(it);
            else
                ++it;
        }
    }

    void WeightPrefetcher::clear() {
        host_pool_.clear();
        current_model_.finish();
        next_model_.finish();
        while (!jobs_.empty())
            jobs_.erase(std::prev(jobs_.end()));
        transfers_.release();
        file_transfers_.release();
        streaming_transfers_.release();
    }
}

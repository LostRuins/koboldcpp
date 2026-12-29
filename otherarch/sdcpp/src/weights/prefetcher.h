#ifndef __SD_WEIGHTS_PREFETCHER_H__
#define __SD_WEIGHTS_PREFETCHER_H__

#include "weights/prefetch_job.h"

namespace sd::weights {
    // The prefetch lifecycle a segmented graph drives: which segment runs, what to load ahead of
    // it, when to submit uploads, and when the session ends.
    class SegmentPrefetch {
    public:
        virtual ~SegmentPrefetch() = default;
        virtual void enter(uintptr_t session, size_t segment, ggml_backend_t consumer = nullptr) = 0;
        virtual void leave(uintptr_t session)                  = 0;
        virtual void finish(uintptr_t session)                 = 0;
        virtual void schedule(uintptr_t session, size_t current,
                              const std::vector<std::vector<ggml_tensor*>>& segments,
                              const DeviceMemoryRequest& memory) = 0;
        virtual void submit(uintptr_t session, UploadPhase phase) = 0;

        // Reclaim order for a segmented graph: the segment used last goes first.
        static std::vector<std::vector<ggml_tensor*>> eviction_order(const std::vector<std::vector<ggml_tensor*>>& segments) {
            return {segments.rbegin(), segments.rend()};
        }
    };

    class WeightPrefetcher final : public SegmentPrefetch {
    public:
        // What revoking every eligible prefetch on a device would release.
        struct RevocableDevice {
            size_t bytes = 0;
            // Weights whose every reserved device copy would be released; requests lose their credit.
            std::unordered_set<const TensorState*> released_copies;
        };

        WeightPrefetcher(PrefetchPolicy& policy, WeightStore& store) : policy_(policy), store_(store) {}
        void enter(uintptr_t session, size_t segment, ggml_backend_t consumer = nullptr) override;
        void leave(uintptr_t session) override;
        void finish(uintptr_t session) override;
        void schedule(uintptr_t session, size_t current,
                      const std::vector<std::vector<ggml_tensor*>>& segments,
                      const DeviceMemoryRequest& memory) override;
        void submit(uintptr_t session, UploadPhase phase) override;
        void schedule_model(size_t phase, uint64_t resource, size_t budget, std::vector<PrefetchCandidate> candidates);
        void advance_model_phase(size_t current, size_t next, uint64_t resource);
        bool planned(size_t phase, uint64_t resource) const;
        void activate_model(const std::vector<TensorState*>& states);
        void release_loaded_model_batches();
        bool reclaim_model(bool wait = false);
        const ggml_tensor* host_copy(const TensorState& state) const;
        bool drop_current_host();
        bool revoke_device(ggml_backend_t backend);
        // Read-only: the jobs revoke_device() would revoke one at a time until none is left.
        RevocableDevice revocable_device(ggml_backend_t backend) const;
        bool reclaim_host_without_read_wait();
        bool reclaim_queued_host();
        bool contains(TensorState* state) const;
        void collect_protected(std::unordered_set<TensorState*>& states) const;
        void invalidate(const std::function<bool(TensorState*)>& matches);
        void clear();

        const PrefetchReservations& reservations() const { return reservations_; }
        size_t spare_host_bytes() const;
        bool release_spare_host();

    private:
        using Segment = std::pair<uintptr_t, size_t>;
        using Jobs = std::map<Segment, std::unique_ptr<PrefetchJob>>;

        void schedule_segment(Segment key, const DeviceMemoryRequest& memory,
                              const std::vector<ggml_tensor*>& tensors,
                              const std::vector<std::vector<ggml_tensor*>>& segments,
                              bool next);
        Jobs::iterator victim(const std::function<bool(const PrefetchJob&)>& eligible);
        // A job another session may lose: not the segment its session runs now.
        bool revocable(Segment key) const { return distance(key) != 0; }
        bool drop_host(Jobs::iterator entry, bool queued);
        size_t distance(Segment key) const;

        PrefetchPolicy& policy_;
        WeightStore& store_;
        PrefetchReservations reservations_;
        WeightTransfer transfers_;
        WeightTransfer file_transfers_;
        FileReadQueue reader_;
        WeightTransfer streaming_transfers_;
        FileReadQueue streaming_reader_;
        PrefetchHostPool host_pool_;
        Jobs jobs_;
        struct ModelPhase {
            size_t phase = SIZE_MAX;
            uint64_t resource = 0;
            size_t queued = 0;
            std::vector<std::unique_ptr<PrefetchJob>> jobs;

            void start();
            void finish();
        };
        ModelPhase current_model_;
        ModelPhase next_model_;
        std::map<uintptr_t, size_t> current_;
        // Nested graph preparation must only see file bytes for the innermost segment.
        std::vector<Segment> active_;
    };
}

#endif  // __SD_WEIGHTS_PREFETCHER_H__

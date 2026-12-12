#ifndef __SD_CORE_PROGRESS_H__
#define __SD_CORE_PROGRESS_H__

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

struct ggml_tensor;

void report_tile_progress(int completed, int total, float seconds);
void pretty_bytes_progress(int step, int steps, uint64_t bytes_processed, float elapsed_seconds);

namespace sd {
    struct SegmentProgress {
        const char* model;
        size_t total;
        size_t weights_ready = 0;
        size_t computed      = 0;
    };

    struct SegmentTransferStats {
        std::atomic<uint64_t> file_bytes{0};
        std::atomic<uint64_t> upload_bytes{0};
    };

    struct SegmentSummary {
        uint64_t file_bytes;
        uint64_t upload_bytes;
    };

    bool compact_segment_logs();
    const std::shared_ptr<SegmentTransferStats>& segment_transfer_stats();
    void record_weight_upload(const ggml_tensor* source, const ggml_tensor* destination);

    class SegmentTransferScope {
        std::shared_ptr<SegmentTransferStats> previous_;

    public:
        explicit SegmentTransferScope(std::shared_ptr<SegmentTransferStats> stats);
        ~SegmentTransferScope();
        SegmentTransferScope(const SegmentTransferScope&)            = delete;
        SegmentTransferScope& operator=(const SegmentTransferScope&) = delete;
    };

    class SegmentProgressScope {
        SegmentProgress progress_;
        bool active_ = false;
        std::shared_ptr<SegmentTransferStats> transfers_;

        void notify(const SegmentProgress* progress, const SegmentSummary* summary = nullptr) const noexcept;

    public:
        SegmentProgressScope(const char* model, size_t total, bool segmented);
        ~SegmentProgressScope();
        SegmentProgressScope(const SegmentProgressScope&)            = delete;
        SegmentProgressScope& operator=(const SegmentProgressScope&) = delete;

        bool active() const { return active_; }
        void weights_ready(size_t completed);
        void computed(size_t completed);
        void finish();
    };

    class ProgressScope {
    public:
        struct Callbacks {
            void (*tiles)(int completed, int total, float seconds, void* data);
            void (*loading)(int completed, int total, uint64_t bytes, float seconds, void* data);
            void (*segments)(const SegmentProgress* progress, const SegmentSummary* summary, void* data);
            void* data;
        };

    private:
        Callbacks previous_;

    public:
        explicit ProgressScope(Callbacks callbacks);
        ~ProgressScope();
        ProgressScope(const ProgressScope&)            = delete;
        ProgressScope& operator=(const ProgressScope&) = delete;
    };
}  // namespace sd

#endif  // __SD_CORE_PROGRESS_H__

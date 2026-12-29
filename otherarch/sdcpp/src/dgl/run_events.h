#ifndef __SD_DGL_RUN_EVENTS_H__
#define __SD_DGL_RUN_EVENTS_H__

#include <atomic>
#include <set>
#include <string>

#include "api/tensor.h"
#include "core/console_output.h"
#include "core/option_types.h"
#include "core/progress.h"

namespace sd::dgl {
    struct RunCallbacks {
        sd_generation_progress_cb_t progress = nullptr;
        void* progress_data                  = nullptr;
        preview_t mode                       = PREVIEW_NONE;
        int interval                         = 0;
        bool denoised                        = false;
        bool noisy                           = false;
        bool console_progress                = false;
    };

    class RunEvents {
        struct PreviewFrames {
            std::vector<api::TensorRef> tensors;
            std::vector<const sd_tensor_t*> views;

            sd_progress_frames_t view() const {
                return {static_cast<int>(views.size()), views.empty() ? nullptr : views.data()};
            }
        };

        std::atomic<bool> cancelled_{false};
        // A quiet run reports nothing and is cancelled with its parent.
        const RunEvents* parent_ = nullptr;
        RunCallbacks callbacks_;
        PreviewFrames denoised_;
        PreviewFrames noisy_;
        int sample_pass_          = 0;
        int64_t last_progress_us_ = 0;
        bool executing_reported_  = false;
        bool progress_line_open_  = false;
        ConsoleProgressLine sampling_line_;
        std::set<std::string> reported_segment_models_;

        bool uses_console_progress() const { return !parent_ && (!callbacks_.progress || callbacks_.console_progress); }
        void emit(const sd_generation_progress_t& progress) const;
        void render_step(int completed, int total, float seconds, ConsoleProgressLine* line = nullptr);
        static void report_tiles(int completed, int total, float seconds, void* data);
        static void report_loading(int completed, int total, uint64_t bytes, float seconds, void* data);
        static void report_segments(const SegmentProgress* progress, const SegmentSummary* summary, void* data);
        friend class RunEventsScope;

    public:
        explicit RunEvents(const RunCallbacks& callbacks)
            : callbacks_(callbacks) {}
        struct Quiet {};
        RunEvents(Quiet, const RunEvents& parent)
            : parent_(&parent) {}
        void cancel() noexcept { cancelled_.store(true, std::memory_order_relaxed); }
        void set_cancelled(bool cancelled) noexcept { cancelled_.store(cancelled, std::memory_order_relaxed); }
        bool cancelled() const noexcept {
            return cancelled_.load(std::memory_order_relaxed) || (parent_ && parent_->cancelled());
        }
        void check_cancelled() const;
        void report(const char* stage, const char* detail = "", int64_t completed = 0, int64_t total = 0, const char* unit = "") const;
        void report_frames(const char* stage, int completed, int total) const;
        void begin_execution();
        void begin_sample(int total_steps);
        void sample_step(int completed, int total_steps);
        void set_preview(const std::vector<sd::Image>& images, bool noisy);
        const RunCallbacks& callbacks() const { return callbacks_; }
        bool previews_enabled() const {
            return callbacks_.progress && callbacks_.mode != PREVIEW_NONE && (callbacks_.noisy || callbacks_.denoised);
        }
        int sample_pass() const { return sample_pass_; }

    private:
        void finish_progress_line();
    };

    class RunEventsScope {
        RunEvents* previous_;
        ProgressScope progress_;

    public:
        explicit RunEventsScope(RunEvents& events);
        ~RunEventsScope();
        RunEventsScope(const RunEventsScope&)            = delete;
        RunEventsScope& operator=(const RunEventsScope&) = delete;
    };

    void check_run_cancelled();
    void report_run_progress(const char* stage);
    void report_run_frames(const char* stage, int completed, int total);
}  // namespace sd::dgl

#endif  // __SD_DGL_RUN_EVENTS_H__

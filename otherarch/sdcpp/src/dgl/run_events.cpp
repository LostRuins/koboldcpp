#include "run_events.h"

#include <cstdio>
#include <utility>

#include "diagnostic.h"
#include "ggml.h"

namespace sd::dgl {
    static thread_local RunEvents* active_events = nullptr;

    void RunEvents::check_cancelled() const {
        if (cancelled())
            throw Error(SD_STATUS_CANCELLED, "DGL run cancelled");
    }

    void RunEvents::emit(const sd_generation_progress_t& progress) const {
        if (callbacks_.progress)
            callbacks_.progress(&progress, callbacks_.progress_data);
    }

    void RunEvents::report(const char* stage, const char* detail, int64_t completed, int64_t total, const char* unit) const {
        check_cancelled();
        emit({stage, detail, unit, completed, total, nullptr});
        check_cancelled();
    }

    void RunEvents::report_frames(const char* stage, int completed, int total) const {
        report(stage, "", completed, total, "frames");
    }

    void RunEvents::report_tiles(int completed, int total, float seconds, void* data) {
        auto& run = *static_cast<RunEvents*>(data);
        if (completed == 0)
            run.finish_progress_line();
        run.render_step(completed, total, seconds);
        run.report("tiling", "", completed, total, "tiles");
    }

    void RunEvents::report_loading(int completed, int total, uint64_t bytes, float seconds, void* data) {
        auto& run = *static_cast<RunEvents*>(data);
        // The loader monitors progress while its worker threads are still running.
        if (run.cancelled())
            return;
        const sd_loading_progress_t loading{bytes, seconds};
        if (run.uses_console_progress() && completed > 0) {
            pretty_console_bytes_progress(completed, total, loading.bytes_processed, loading.elapsed_seconds);
            run.progress_line_open_ = completed > 0 && completed < total;
        }
        run.emit({"loading", "", "tensors", completed, total, &loading});
    }

    void RunEvents::render_step(int completed, int total, float seconds) {
        if (uses_console_progress()) {
            pretty_console_progress(completed, total, seconds);
            progress_line_open_ = completed > 0 && completed < total;
        }
    }

    void RunEvents::begin_execution() {
        if (!executing_reported_) {
            executing_reported_ = true;
            report("executing");
        }
    }

    void RunEvents::begin_sample(int total_steps) {
        check_cancelled();
        finish_progress_line();
        ++sample_pass_;
        render_step(0, total_steps, 0.f);
        const sd_sampling_progress_t sampling{sample_pass_, 0.f, {}, {}};
        emit({"sampling", "", "steps", 0, total_steps, &sampling});
        check_cancelled();
        last_progress_us_ = ggml_time_us();
    }

    void RunEvents::sample_step(int completed, int total_steps) {
        check_cancelled();
        const auto denoised = std::exchange(denoised_, {});
        const auto noisy    = std::exchange(noisy_, {});
        const sd_sampling_progress_t sampling{
            sample_pass_, (ggml_time_us() - last_progress_us_) / 1000000.f, denoised.view(), noisy.view()};
        render_step(completed, total_steps, sampling.step_seconds);
        emit({"sampling", "", "steps", completed, total_steps, &sampling});
        check_cancelled();
        last_progress_us_ = ggml_time_us();
    }

    void RunEvents::finish_progress_line() {
        if (progress_line_open_) {
            std::fputc('\n', stdout);
            std::fflush(stdout);
            progress_line_open_ = false;
        }
    }

    void RunEvents::set_preview(const std::vector<sd::Image>& images, bool noisy) {
        auto& frames = noisy ? noisy_ : denoised_;
        frames.tensors.reserve(images.size());
        frames.views.reserve(images.size());
        for (const auto& image : images) {
            const int64_t shape[] = {image.channel, image.width, image.height};
            auto* tensor          = sd_tensor_create(SD_TENSOR_U8, 3, shape, image.data, size_t(image.channel) * image.width * image.height);
            if (!tensor)
                throw std::bad_alloc();
            frames.tensors.push_back(api::TensorRef::adopt(tensor));
            frames.views.push_back(tensor);
        }
    }

    RunEventsScope::RunEventsScope(RunEvents& events)
        : previous_(active_events),
          progress_({RunEvents::report_tiles, RunEvents::report_loading, &events}) {
        active_events = &events;
    }
    RunEventsScope::~RunEventsScope() {
        active_events->finish_progress_line();
        active_events = previous_;
    }

    void check_run_cancelled() {
        if (active_events)
            active_events->check_cancelled();
    }
    void report_run_progress(const char* stage) {
        if (active_events)
            active_events->report(stage);
    }
    void report_run_frames(const char* stage, int completed, int total) {
        if (active_events)
            active_events->report_frames(stage, completed, total);
    }
}  // namespace sd::dgl

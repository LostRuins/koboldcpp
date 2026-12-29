#include "core/console_output.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "core/progress.h"
#include "core/util.h"
#include "kcpp_sd_extensions.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

static constexpr int console_progress_width = 50;

static int console_columns() {
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info))
        return info.srWindow.Right - info.srWindow.Left + 1;
#else
    const char* term = std::getenv("TERM");
    winsize size{};
    if (term && std::strcmp(term, "dumb") != 0 && ioctl(fileno(stdout), TIOCGWINSZ, &size) == 0)
        return size.ws_col;
#endif
    return 0;
}

static int fit_progress_bar(const sd::ConsoleProgressLine& line, int columns) {
    // Keep the counter, speed and ETA on narrow terminals by shortening the bar.
    return columns > 0 ? std::clamp(columns - 5 - static_cast<int>(line.suffix.size()), 1, console_progress_width)
                       : console_progress_width;
}

static std::string build_progress_bar(int step, int steps, char progress_char, bool show_head, int width) {
    std::string progress = "  |";
    int current          = 0;
    if (steps > 0) {
        current = static_cast<int>(std::clamp(step, 0, steps) * 1.f * width / steps);
    }
    int head_length = current == width ? 0 : 1;
    progress += std::string(current, progress_char) + std::string(head_length, show_head ? '>' : progress_char) + std::string(width - current - head_length, ' ') + "|";
    return progress;
}

static std::string progress_suffix(int step, int steps, const std::string& speed, const std::string& eta = "") {
    const auto digits = static_cast<int>(std::to_string(steps).size());
    return sd_format(" %*i/%i - %10s%s%s", digits, step, steps, speed.c_str(), eta.empty() ? "" : " - ETA ", eta.c_str());
}

struct ConsoleLine {
    sd::ConsoleProgressLine line;
    char progress_char;
    bool show_head;
    std::thread::id sampler;
};

struct SegmentConsoleFrame {
    std::thread::id owner;
    size_t total;
    size_t weights_ready = 0;
    size_t computed      = 0;
    std::shared_ptr<const sd::ConsoleProgressLine> sampling;
};

static thread_local bool wait_for_log_delivery = true;

class ConsoleLogCallback {
    std::mutex mutex_;
    std::condition_variable completed_;
    const sd_log_cb_t callback_;
    void* const data_;
    size_t active_ = 0;
    bool enabled_  = true;

public:
    ConsoleLogCallback(sd_log_cb_t callback, void* data)
        : callback_(callback), data_(data) {}

    void deliver(sd_log_level_t level, const char* message) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!enabled_)
                return;
            ++active_;
        }

        const bool previous_wait = std::exchange(wait_for_log_delivery, false);
        try {
            callback_(level, message, data_);
        } catch (...) {
            // A diagnostic callback must not interrupt library execution.
        }
        wait_for_log_delivery = previous_wait;

        std::lock_guard<std::mutex> lock(mutex_);
        --active_;
        if (!enabled_)
            completed_.notify_all();
    }

    void clear(bool wait) {
        std::unique_lock<std::mutex> lock(mutex_);
        enabled_ = false;
        if (wait)
            completed_.wait(lock, [&] { return active_ == 0; });
    }
};

struct ConsoleLog {
    sd_log_level_t level;
    std::string message;
    std::shared_ptr<ConsoleLogCallback> callback;

    void deliver() const { if (callback) callback->deliver(level, message.c_str()); } // kcpp
};

struct ConsoleLogFlush {};
struct ConsoleNewline {};

using ConsoleClock = std::chrono::steady_clock;

struct ConsoleSampleBegin {
    std::thread::id owner;
    int steps;
    ConsoleClock::time_point started;
};

struct ConsoleSampleEnd {
    std::thread::id owner;
    bool newline;
};

using ConsoleEvent = std::variant<ConsoleLine, SegmentConsoleFrame, ConsoleLog, ConsoleLogFlush, ConsoleNewline, ConsoleSampleBegin, ConsoleSampleEnd>;

namespace kcpp_sd {
    static bool is_progress_event(const ConsoleEvent& event) {
        return std::holds_alternative<ConsoleLine>(event) ||
            std::holds_alternative<SegmentConsoleFrame>(event) ||
            std::holds_alternative<ConsoleNewline>(event) ||
            std::holds_alternative<ConsoleSampleBegin>(event) ||
            std::holds_alternative<ConsoleSampleEnd>(event);
    }
}

class SamplingCursor {
    std::thread::id owner_;
#ifdef _WIN32
    HANDLE console_ = INVALID_HANDLE_VALUE;
    CONSOLE_CURSOR_INFO original_{};
#endif

public:
    ~SamplingCursor() {
        restore(owner_);
    }

    void hide(std::thread::id owner, int columns) {
        if (owner_ != std::thread::id{} || columns <= 0)
            return;
#ifdef _WIN32
        const auto output = GetStdHandle(STD_OUTPUT_HANDLE);
        if (!GetConsoleCursorInfo(output, &original_))
            return;
        auto hidden     = original_;
        hidden.bVisible = FALSE;
        if (original_.bVisible && !SetConsoleCursorInfo(output, &hidden))
            return;
        console_ = output;
#else
        std::fputs("\033[?25l", stdout);
#endif
        owner_ = owner;
    }

    void restore(std::thread::id owner) {
        if (owner_ == std::thread::id{} || owner_ != owner)
            return;
#ifdef _WIN32
        if (original_.bVisible)
            SetConsoleCursorInfo(console_, &original_);
#else
        std::fputs("\033[?25h", stdout);
        std::fflush(stdout);
#endif
        owner_ = {};
    }
};

class SegmentConsole {
    std::string segment_rows_;
    std::string sampling_row_;
    int drawn_rows_ = 0;
#ifdef _WIN32
    HANDLE console_      = INVALID_HANDLE_VALUE;
    DWORD original_mode_ = 0;
#endif

    bool enable_cursor_movement() {
#ifdef _WIN32
        if (console_ == INVALID_HANDLE_VALUE) {
            const auto output = GetStdHandle(STD_OUTPUT_HANDLE);
            DWORD mode;
            if (!GetConsoleMode(output, &mode) || !SetConsoleMode(output, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING))
                return false;
            console_       = output;
            original_mode_ = mode;
        }
#endif
        return true;
    }

    static std::string format_bar(const char* label, size_t completed, size_t total) {
        constexpr size_t width = 20;
        const size_t filled    = width * completed / total;
        char bar[width + 1]    = {};
        std::fill_n(bar, filled, '#');
        std::fill(bar + filled, bar + width, ' ');
        return sd_format("\r%-16s [%s] %zu/%zu\033[K", label, bar, completed, total);
    }

public:
    ~SegmentConsole() {
        clear();
#ifdef _WIN32
        if (console_ != INVALID_HANDLE_VALUE)
            SetConsoleMode(console_, original_mode_);
#endif
    }

    void clear() {
        if (drawn_rows_ == 0)
            return;
        for (; drawn_rows_ > 1; --drawn_rows_)
            std::fputs("\r\033[2K\033[1A", stdout);
        std::fputs("\r\033[2K", stdout);
        std::fflush(stdout);
        drawn_rows_ = 0;
    }

    bool update(const SegmentConsoleFrame& progress, const sd::ConsoleProgressLine* sampling, SamplingCursor& cursor) {
        const int width = console_columns();
        if (width <= 0 || (progress.total && width < 52) || !enable_cursor_movement()) {
            clear();
            return false;
        }

        std::string rows;
        if (progress.total) {
            rows = format_bar("Weights ready", progress.weights_ready, progress.total);
            rows += '\n';
            rows += format_bar("Compute done", progress.computed, progress.total);
        }
        std::string sample_row;
        if (sampling) {
            sample_row = "\r";
            sample_row += build_progress_bar(sampling->completed, sampling->total, '=', true, fit_progress_bar(*sampling, width));
            sample_row += sampling->suffix;
            sample_row += "\033[K";
            cursor.hide(progress.owner, width);
        }
        const int row_count = (progress.total ? 2 : 0) + (sampling ? 1 : 0);
        if (drawn_rows_ != row_count) {
            clear();
            std::fputs(rows.c_str(), stdout);
            if (sampling) {
                if (progress.total)
                    std::fputc('\n', stdout);
                std::fputs(sample_row.c_str(), stdout);
            }
        } else if (rows != segment_rows_) {
            std::fprintf(stdout, "\033[%dA%s", row_count - 1, rows.c_str());
            if (sampling) {
                if (sample_row == sampling_row_) {
                    std::fputs("\033[1B", stdout);
                } else {
                    std::fputc('\n', stdout);
                    std::fputs(sample_row.c_str(), stdout);
                }
            }
        } else if (sample_row != sampling_row_) {
            std::fputs(sample_row.c_str(), stdout);
        } else {
            return true;
        }
        std::fflush(stdout);
        segment_rows_ = std::move(rows);
        sampling_row_ = std::move(sample_row);
        drawn_rows_   = row_count;
        return true;
    }
};

static std::atomic<bool> console_log_enabled{false};

class ConsoleWriter {
    struct FirstSample {
        ConsoleSampleBegin sample;
        sd::ConsoleProgressLine line;
        ConsoleClock::time_point next_refresh;
    };

    SamplingCursor sampling_cursor_;
    SegmentConsole segment_;
    std::optional<SegmentConsoleFrame> frame_;
    std::optional<FirstSample> first_sample_;
    std::vector<ConsoleLog> deferred_debug_;
    bool frame_dirty_ = false;

    void split_output() {
        segment_.clear();
        frame_dirty_        = frame_.has_value();
        const auto deferred = std::exchange(deferred_debug_, {});
        for (const auto& log : deferred)
            log.deliver();
    }

    bool end_first_sample(std::thread::id owner) {
        if (!first_sample_ || first_sample_->sample.owner != owner)
            return false;
        first_sample_.reset();
        return true;
    }

public:
    void write(ConsoleSampleBegin sample) {
        if (!first_sample_ && console_columns() > 0) {
            first_sample_ = FirstSample{
                sample, {0, sample.steps, progress_suffix(0, sample.steps, "first step 0s")}, sample.started + std::chrono::seconds(1)};
        }
    }

    void write(SegmentConsoleFrame frame) {
        if (frame_ && frame_->owner != frame.owner)
            return;
        if (frame.total != 0) {
            frame_       = std::move(frame);
            frame_dirty_ = true;
        } else if (frame_ && (!frame_->sampling || frame_->computed != frame_->total)) {
            split_output();
            frame_.reset();
        }
    }

    void write(ConsoleLog log) {
        if (frame_ && log.level == SD_LOG_DEBUG) {
            deferred_debug_.push_back(std::move(log));
        } else {
            split_output();
            log.deliver();
        }
    }

    void write(ConsoleLogFlush) { split_output(); }

    void write(ConsoleLine output) {
        const bool sampling = output.sampler != std::thread::id{};
        if (sampling)
            end_first_sample(output.sampler);
        if (sampling && frame_ && frame_->sampling && frame_->owner == output.sampler) {
            if (output.line.completed < output.line.total) {
                frame_->sampling = std::make_shared<sd::ConsoleProgressLine>(output.line);
                if (segment_.update(*frame_, frame_->sampling.get(), sampling_cursor_)) {
                    frame_dirty_ = false;
                    return;
                }
            }
            frame_.reset();
        }
        split_output();
        const auto& line    = output.line;
        const bool finished = line.completed == line.total;
        const int columns   = sampling ? console_columns() : 0;
        const auto progress = build_progress_bar(line.completed, line.total, output.progress_char, output.show_head,
                                                 fit_progress_bar(line, columns));
        if (sampling && !finished)
            sampling_cursor_.hide(output.sampler, columns);
        std::printf("\r%s%s\033[K%s", progress.c_str(), line.suffix.c_str(), finished ? "\n" : "");
        std::fflush(stdout);
        if (sampling && finished)
            sampling_cursor_.restore(output.sampler);
    }

    void write(ConsoleNewline) {
        split_output();
        std::fputc('\n', stdout);
        std::fflush(stdout);
    }

    void write(ConsoleSampleEnd end) {
        const bool ended_first_sample = end_first_sample(end.owner);
        if (frame_ && frame_->owner == end.owner && frame_->sampling) {
            split_output();
            frame_.reset();
        } else if (end.newline) {
            write(ConsoleNewline{});
        } else if (ended_first_sample && !frame_) {
            split_output();
        }
        sampling_cursor_.restore(end.owner);
    }

    std::optional<ConsoleClock::time_point> next_refresh() const {
        if (first_sample_)
            return first_sample_->next_refresh;
        return std::nullopt;
    }

    void paint() {
        bool refresh = false;
        if (first_sample_) {
            const auto now = ConsoleClock::now();
            if (now >= first_sample_->next_refresh) {
                const auto elapsed          = std::chrono::duration_cast<std::chrono::seconds>(now - first_sample_->sample.started);
                first_sample_->line.suffix  = progress_suffix(0, first_sample_->line.total,
                                                              sd_format("first step %llds", static_cast<long long>(elapsed.count())));
                first_sample_->next_refresh = first_sample_->sample.started + elapsed + std::chrono::seconds(1);
                refresh                     = true;
            }
        }

        const bool frame_dirty = std::exchange(frame_dirty_, false);
        if (frame_ && (frame_dirty || refresh)) {
            const auto* sampling = frame_->sampling.get();
            if (sampling && sampling->completed == 0 && first_sample_ && first_sample_->sample.owner == frame_->owner)
                sampling = &first_sample_->line;
            if (segment_.update(*frame_, sampling, sampling_cursor_))
                return;
        }
        if (refresh && (!frame_ || frame_->owner == first_sample_->sample.owner))
            segment_.update(SegmentConsoleFrame{first_sample_->sample.owner, 0}, &first_sample_->line, sampling_cursor_);
    }
};

class ConsoleOutput {
    std::mutex mutex_;
    std::condition_variable ready_;
    std::condition_variable completed_;
    std::deque<ConsoleEvent> events_;
    std::thread worker_;
    std::shared_ptr<ConsoleLogCallback> log_callback_;
    size_t submitted_       = 0;
    size_t written_         = 0;
    bool stopping_          = false;
    bool use_output_thread_ = false;

    static bool can_replace(const ConsoleEvent& previous, const ConsoleEvent& next) {
        if (const auto* frame = std::get_if<SegmentConsoleFrame>(&previous)) {
            const auto* newer = std::get_if<SegmentConsoleFrame>(&next);
            return newer && frame->total && newer->total && frame->owner == newer->owner;
        }
        if (const auto* line = std::get_if<ConsoleLine>(&previous)) {
            const auto* newer = std::get_if<ConsoleLine>(&next);
            return newer && line->progress_char == '#' && newer->progress_char == '#' &&
                   line->line.completed < line->line.total && newer->line.completed < newer->line.total;
        }
        return false;
    }

    void run() {
        ConsoleWriter writer;
        wait_for_log_delivery = false;
        std::deque<ConsoleEvent> batch;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            const auto ready = [&] { return stopping_ || !events_.empty(); };
            if (const auto refresh = writer.next_refresh())
                ready_.wait_until(lock, *refresh, ready);
            else
                ready_.wait(lock, ready);
            if (stopping_ && events_.empty())
                break;
            const auto end = submitted_;
            events_.swap(batch);
            lock.unlock();

            // Paint only the latest segment snapshot from this batch.
            for (auto& event : batch) {
                try {
                    std::visit([&](auto& item) { writer.write(std::move(item)); }, event);
                } catch (...) {
                    // Output is best effort even if formatting or buffering fails.
                }
            }
            try {
                writer.paint();
            } catch (...) {
            }
            batch.clear();

            lock.lock();
            if (written_ != end) {
                written_ = end;
                completed_.notify_all();
            }
        }
        lock.unlock();
    }

    size_t submit_locked(ConsoleEvent event) noexcept {
        try {
            if (stopping_)
                return 0;
            if (!worker_.joinable())
                worker_ = std::thread([this] { run(); });
            if (!events_.empty() && can_replace(events_.back(), event)) {
                events_.back() = std::move(event);
            } else {
                events_.push_back(std::move(event));
            }
            ready_.notify_one();
            return ++submitted_;
        } catch (...) {
            return 0;
        }
    }

public:
    ~ConsoleOutput() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_one();
        if (worker_.joinable())
            worker_.join();
    }

    size_t submit(ConsoleEvent event) noexcept {
        try {
            if (!kcpp_sd::progress_enabled() && kcpp_sd::is_progress_event(event))
                return 0;
            std::lock_guard<std::mutex> lock(mutex_);
            return submit_locked(std::move(event));
        } catch (...) {
            return 0;
        }
    }

    void write_log(ConsoleLog log) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_ || !log_callback_)
                return;
            log.callback = log_callback_;
            if (use_output_thread_) {
                submit_locked(std::move(log));
                return;
            }
        }
        log.deliver();
    }

    void set_log_callback(sd_log_cb_t callback, void* data, bool use_output_thread) {
        auto next = callback ? std::make_shared<ConsoleLogCallback>(callback, data) : nullptr;
        std::unique_lock<std::mutex> lock(mutex_);
        if (stopping_)
            return;
        const auto previous = std::exchange(log_callback_, std::move(next));
        const bool flush    = use_output_thread_ || use_output_thread;
        use_output_thread_  = callback && use_output_thread;
        console_log_enabled.store(callback != nullptr, std::memory_order_relaxed);
        // Reentrant registration can be part of the delivery another caller is draining.
        if (flush && wait_for_log_delivery) {
            const auto end = submit_locked(ConsoleLogFlush{});
            completed_.wait(lock, [&] { return written_ >= end; });
        }
        if (wait_for_log_delivery)
            lock.unlock();
        if (previous)
            previous->clear(wait_for_log_delivery);
    }
};

static ConsoleOutput& console_output() {
    static ConsoleOutput output;
    return output;
}

static void print_progress_line(sd::ConsoleProgressLine line, char progress_char = '=', bool show_head = true, bool sampling = false) {
    console_output().submit(ConsoleLine{
        std::move(line), progress_char, show_head, sampling ? std::this_thread::get_id() : std::thread::id{}});
}

bool sd::render_segment_progress(const SegmentProgress* progress, const ConsoleProgressLine* sampling) {
    static thread_local std::optional<bool> interactive;
    static thread_local std::shared_ptr<const ConsoleProgressLine> sampling_snapshot;
    const auto owner = std::this_thread::get_id();
    if (!progress) {
        if (interactive.value_or(false))
            console_output().submit(SegmentConsoleFrame{owner, 0});
        interactive.reset();
        sampling_snapshot.reset();
        return false;
    }
    if (!interactive) {
        interactive = console_columns() >= 52;
        if (*interactive && sampling)
            sampling_snapshot = std::make_shared<ConsoleProgressLine>(*sampling);
    }
    return *interactive && console_output().submit(SegmentConsoleFrame{
                               owner, progress->total, progress->weights_ready, progress->computed, sampling_snapshot}) != 0;
}

void sd::console_progress_newline() {
    console_output().submit(ConsoleNewline{});
}

void sd::finish_console_sampling(bool newline) {
    console_output().submit(ConsoleSampleEnd{std::this_thread::get_id(), newline});
}

void pretty_console_progress(int step, int steps, float time, sd::ConsoleProgressLine* line) {
    static thread_local int show_eta      = -1;  // -1 - estimate duration, 0 - hide, 1 - show
    static thread_local float passed_time = 0.f;
    if (step == 0) {
        show_eta    = -1;  // reinitialize for batch generations
        passed_time = 0.f;
        if (line) {
            *line = {step, steps, progress_suffix(step, steps, "first step")};
            if (steps > 0)
                console_output().submit(ConsoleSampleBegin{std::this_thread::get_id(), steps, ConsoleClock::now()});
        }
        return;
    }
    std::string remainder_text = "";
    if (show_eta && step < steps) {                                     // if timer is not disabled and bar is not filled,
        if (show_eta == -1 && step)                                     // estimate the total time once, then
            show_eta = (std::abs(time * steps / step) < 15.f) ? 0 : 1;  // hide the timer if total is less than 15 seconds
        if (show_eta) {
            unsigned remainder = (passed_time += time) / step * (steps - step);  // average speed; time*(steps-step) for current
            remainder_text     = remainder < 3600 ? sd_format("%02u:%02u", remainder / 60, remainder % 60)
                                                  : sd_format("%u:%02u:%02u", remainder / 3600, (remainder / 60) % 60, remainder % 60);
        }
    }
    const char* unit = "s/it";
    float speed      = time;
    if (speed < 1.0f && speed > 0.f) {
        speed = 1.0f / speed;
        unit  = "it/s";
    }
    sd::ConsoleProgressLine progress{step, steps, progress_suffix(step, steps, sd_format("%.2f%s", speed, unit), remainder_text)};
    if (line)
        *line = progress;
    print_progress_line(std::move(progress), '=', true, line != nullptr);
}

void pretty_console_bytes_progress(int step, int steps, uint64_t bytes_processed, float elapsed_seconds) {
    if (step == 0) {
        return;
    }

    double bytes_per_second = 0.0;
    if (elapsed_seconds > 0.0f) {
        bytes_per_second = bytes_processed / (double)elapsed_seconds;
    }

    double speed_mb = bytes_per_second / (1024.0 * 1024.0);
    if (speed_mb >= 1024.0) {
        print_progress_line({step, steps, progress_suffix(step, steps, sd_format("%.2fGB/s", speed_mb / 1024.0))}, '#', false);
    } else {
        print_progress_line({step, steps, progress_suffix(step, steps, sd_format("%.2fMB/s", speed_mb))}, '#', false);
    }
}

static std::string sd_basename(const std::string& path) {
    size_t pos = path.find_last_of('/');
    if (pos != std::string::npos) {
        return path.substr(pos + 1);
    }
    pos = path.find_last_of('\\');
    if (pos != std::string::npos) {
        return path.substr(pos + 1);
    }
    return path;
}

static void sd_log_dispatch(sd_log_level_t level, const std::string& origin, const std::string& text) {
    if (!console_log_enabled.load(std::memory_order_relaxed))
        return;
    std::string message = text;
    while (!message.empty() && (message.back() == '\n' || message.back() == '\r')) {
        message.pop_back();
    }
    if (origin == "ggml") {
        message = origin + ": " + message + '\n';
    } else {
        message += " --- " + origin + '\n';
    }
    console_output().write_log(ConsoleLog{level, std::move(message), {}});
}

static thread_local bool verbose_to_debug = false;
static thread_local bool all_to_debug     = false;

sd::ScopedVerboseToDebug::ScopedVerboseToDebug()
    : previous_(std::exchange(verbose_to_debug, true)) {}

sd::ScopedVerboseToDebug::~ScopedVerboseToDebug() {
    verbose_to_debug = previous_;
}

sd::ScopedLogsToDebug::ScopedLogsToDebug()
    : previous_(std::exchange(all_to_debug, true)) {}

sd::ScopedLogsToDebug::~ScopedLogsToDebug() {
    all_to_debug = previous_;
}

void log_printf(sd_log_level_t level, const char* file, int line, const char* format, ...) {
    if (all_to_debug || (level == SD_LOG_VERBOSE && verbose_to_debug))
        level = SD_LOG_DEBUG;
    va_list args;
    va_start(args, format);
    std::string message = sd_vformat(format, args);
    va_end(args);
    std::string origin = sd_format("%s:%d", sd_basename(file).c_str(), line);
    sd_log_dispatch(level, origin, message);
}

void sd_ggml_log_callback(ggml_log_level level, const char* text, void*) {
    sd_log_level_t sd_level = SD_LOG_VERBOSE;
    switch (level) {
        case GGML_LOG_LEVEL_DEBUG:
            sd_level = SD_LOG_VERBOSE;
            break;
        case GGML_LOG_LEVEL_INFO:
            sd_level = SD_LOG_INFO;
            break;
        case GGML_LOG_LEVEL_WARN:
            sd_level = SD_LOG_WARN;
            break;
        case GGML_LOG_LEVEL_ERROR:
            sd_level = SD_LOG_ERROR;
            break;
        default:
            sd_level = SD_LOG_VERBOSE;
            break;
    }
    sd_log_dispatch(sd_level, "ggml", text);
}

void sd_set_log_callback(sd_log_cb_t cb, void* data, bool use_output_thread) {
    try {
        console_output().set_log_callback(cb, data, use_output_thread);
    } catch (...) {
    }
}

namespace kcpp_sd {
    void sd_raw_log(const std::string& message) {
        console_output().write_log(ConsoleLog{SD_LOG_WARN, std::move(message), {}});
    }
}


#ifndef __SD_CORE_CONSOLE_OUTPUT_H__
#define __SD_CORE_CONSOLE_OUTPUT_H__

#include <cstdint>
#include <string>

#include "ggml.h"
#include "stable-diffusion.h"

void log_printf(sd_log_level_t level, const char* file, int line, const char* format, ...);
void sd_ggml_log_callback(ggml_log_level level, const char* text, void*);

#define LOG_DEBUG(format, ...) log_printf(SD_LOG_DEBUG, __FILE__, __LINE__, format, ##__VA_ARGS__)
#define LOG_VERBOSE(format, ...) log_printf(SD_LOG_VERBOSE, __FILE__, __LINE__, format, ##__VA_ARGS__)
#define LOG_INFO(format, ...) log_printf(SD_LOG_INFO, __FILE__, __LINE__, format, ##__VA_ARGS__)
#define LOG_WARN(format, ...) log_printf(SD_LOG_WARN, __FILE__, __LINE__, format, ##__VA_ARGS__)
#define LOG_ERROR(format, ...) log_printf(SD_LOG_ERROR, __FILE__, __LINE__, format, ##__VA_ARGS__)

namespace sd {
    class ScopedVerboseToDebug {
        bool previous_;

    public:
        ScopedVerboseToDebug();
        ~ScopedVerboseToDebug();
        ScopedVerboseToDebug(const ScopedVerboseToDebug&)            = delete;
        ScopedVerboseToDebug& operator=(const ScopedVerboseToDebug&) = delete;
    };

    class ScopedLogsToDebug {
        bool previous_;

    public:
        ScopedLogsToDebug();
        ~ScopedLogsToDebug();
        ScopedLogsToDebug(const ScopedLogsToDebug&)            = delete;
        ScopedLogsToDebug& operator=(const ScopedLogsToDebug&) = delete;
    };

    struct SegmentProgress;

    struct ConsoleProgressLine {
        int completed = 0;
        int total     = 0;
        std::string suffix;
    };

    bool render_segment_progress(const SegmentProgress* progress, const ConsoleProgressLine* sampling = nullptr);
    void console_progress_newline();
    void finish_console_sampling(bool newline);
}  // namespace sd

void pretty_console_progress(int step, int steps, float time, sd::ConsoleProgressLine* line = nullptr);
void pretty_console_bytes_progress(int step, int steps, uint64_t bytes_processed, float elapsed_seconds);

#endif  // __SD_CORE_CONSOLE_OUTPUT_H__

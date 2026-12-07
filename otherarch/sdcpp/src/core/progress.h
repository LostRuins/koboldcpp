#ifndef __SD_CORE_PROGRESS_H__
#define __SD_CORE_PROGRESS_H__

#include <cstdint>

void report_tile_progress(int completed, int total, float seconds);
void pretty_console_progress(int step, int steps, float time);
void pretty_bytes_progress(int step, int steps, uint64_t bytes_processed, float elapsed_seconds);
void pretty_console_bytes_progress(int step, int steps, uint64_t bytes_processed, float elapsed_seconds);

namespace sd {
    class ProgressScope {
    public:
        struct Callbacks {
            void (*tiles)(int completed, int total, float seconds, void* data);
            void (*loading)(int completed, int total, uint64_t bytes, float seconds, void* data);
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
}

#endif

#include "kcpp_sd_extensions.h"

#include <climits>
#include <cstdio>
#include <map>
#include <mutex>
#include <utility>

#include "core/console_output.h"
#include "ggml.h"

namespace {
    // -1 = hide all, 0 = normal, 1 = showall, INT_MAX = sdcpp
    int sdloglevel = INT_MAX;
    bool sdquiet   = false;

    struct kcpp_in_memory_file_registry {
        std::mutex mutex;
        std::map<std::string, std::string> payloads;
    };
    kcpp_in_memory_file_registry kcpp_in_memory_file;
}

void kcpp_sd::set_sd_quiet(bool quiet) {
    sdquiet = quiet;
}

void kcpp_sd::in_memory_file_set(const std::string& standin, std::string payload) {
    std::lock_guard<std::mutex> lock(kcpp_in_memory_file.mutex);
    kcpp_in_memory_file.payloads[standin] = std::move(payload);
}

std::optional<std::string_view> kcpp_sd::in_memory_file_get(const std::string& value) {
    std::lock_guard<std::mutex> lock(kcpp_in_memory_file.mutex);
    const auto found = kcpp_in_memory_file.payloads.find(value);
    if (found == kcpp_in_memory_file.payloads.end()) {
        return std::nullopt;
    }
    return std::string_view{found->second};
}

// Host log callback: prints the message as received (the library's own format
// would append a "file:line" origin suffix), filtered by the host's log level.
// Runs on the console output worker thread, so stdout stays serialized with
// the progress renderer.
static void host_log_callback(sd_log_level_t level, const char* text, void*) {
    if (kcpp_sd::log_enabled(level)) {
        kcpp_sd::dispatch_log(text);
    }
}

void kcpp_sd::set_sd_log_level(int log) {
    sdloglevel = log;
    sd_set_log_callback(sdloglevel != INT_MAX ? host_log_callback : nullptr, nullptr, true);
}

// Level filtering for the custom (KoboldCpp-controlled) logging mode. The
// default sdcpp mode does not use this: it keeps the upstream behavior.
bool kcpp_sd::log_enabled(int level) {
    if (sdquiet || sdloglevel == INT_MAX || sdloglevel < 0)
        return false;
    if (sdloglevel > 0 && sdloglevel != INT_MAX)
        return true;
    return level >= SD_LOG_WARN;
}

bool kcpp_sd::progress_enabled() {
    return sdloglevel >= 0 && !sdquiet;
}

// Called by the console output worker, never directly from generation code:
// stdout stays serialized with the progress renderer.
void kcpp_sd::dispatch_log(const std::string& text) {
    std::string message = text;
    if (message.empty() || message.back() != '\n') {
        message += '\n';
    }
    fputs(message.c_str(), stdout);
    fflush(stdout);
}

void kcpp_sd::prepare_ggml_logging() {
    // In the default mode sd.cpp installs its own ggml log callback. When the
    // host controls sd.cpp logging, leave ggml logging alone: the host links
    // other ggml users and owns the global ggml log callback.
    if (sdloglevel == INT_MAX) {
        ggml_log_set(sd_ggml_log_callback, nullptr);
    }
}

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

void kcpp_sd::set_sd_log_level(int log) {
    sdloglevel = log;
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

bool kcpp_sd::custom_logging() {
    return sdloglevel != INT_MAX;
}

bool kcpp_sd::verbose_logging() {
    return sdloglevel > 0 && sdloglevel != INT_MAX;
}

bool kcpp_sd::progress_enabled() {
    return sdloglevel >= 0 && !sdquiet;
}

// TODO: see sd_log_dispatch in core/console_output.cpp to see if it is worth
// redirecting logs here */
void kcpp_sd::dispatch_log(const std::string& text) {
    if (sdloglevel <= 0)
        return;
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
    if (!kcpp_sd::custom_logging()) {
        ggml_log_set(sd_ggml_log_callback, nullptr);
    }
}

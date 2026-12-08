#ifndef __KCPP_SD_EXTENSIONS_H__
#define __KCPP_SD_EXTENSIONS_H__

// kcpp extensions

#include <optional>
#include <string>
#include <string_view>

namespace kcpp_sd {

    void set_sd_quiet(bool quiet);

    // Also (un)registers the host log callback: the custom logging mode prints
    // library logs bare on the console output worker, the default sdcpp mode
    // keeps the upstream behavior (logs are dropped when no callback is set).
    void set_sd_log_level(int log);

    // Hooks used by sd.cpp's logging and progress code.
    bool log_enabled(int level);
    bool progress_enabled();
    void dispatch_log(const std::string& text);
    void sd_raw_log(const std::string& message);
    void prepare_ggml_logging();

    // registry of large in-memory payloads provided to sd.cpp as file paths
    // the host registers the payload under a stand-in value and puts that
    // stand-in as a file name
    void in_memory_file_set(const std::string& standin, std::string payload);

    // the payload registered for the value, or nullopt when it has none
    std::optional<std::string_view> in_memory_file_get(const std::string& standin);

}

#endif

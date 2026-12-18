#ifndef __KCPP_SD_EXTENSIONS_H__
#define __KCPP_SD_EXTENSIONS_H__

// kcpp extensions

#include <optional>
#include <string>
#include <string_view>

namespace kcpp_sd {

    void set_sd_quiet(bool quiet);

    void set_sd_log_level(int log, bool use_output_thread);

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

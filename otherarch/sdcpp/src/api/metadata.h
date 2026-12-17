#ifndef __SD_API_METADATA_H__
#define __SD_API_METADATA_H__

#include <cstdint>
#include <string>
#include <vector>

#include "json.hpp"

namespace sd::api {
    nlohmann::json generation_metadata(const std::string& source) noexcept;
}

namespace sd::metadata {
    struct ReportOptions {
        bool json       = false;
        bool raw        = false;
        bool brief      = false;
        bool structural = false;
    };

    std::string read_report(const std::string& path, const ReportOptions& options);
    std::string generation_xmp(const std::string& source, const std::string& parameters = {});
    bool embed_png_metadata(std::vector<uint8_t>& image, const std::string& source, const std::string& parameters = {});
    bool embed_jpeg_metadata(std::vector<uint8_t>& image, const std::string& source, const std::string& parameters = {});
    std::vector<uint8_t> avi_info(const std::string& source);
}

#endif  // __SD_API_METADATA_H__

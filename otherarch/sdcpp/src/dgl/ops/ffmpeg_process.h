#ifndef __SD_DGL_OPS_FFMPEG_PROCESS_H__
#define __SD_DGL_OPS_FFMPEG_PROCESS_H__

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace sd::dgl::ops {
    struct FFmpegOutput {
        bool available = false;
        std::vector<uint8_t> bytes;
    };

    bool ffmpeg_available(bool report_invalid_override = false);
    FFmpegOutput run_ffmpeg(const std::vector<std::filesystem::path>& args, const std::vector<uint8_t>& input, size_t output_limit);
}

#endif  // __SD_DGL_OPS_FFMPEG_PROCESS_H__

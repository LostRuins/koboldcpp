#ifndef __SD_DGL_OPS_MEDIA_ENCODING_H__
#define __SD_DGL_OPS_MEDIA_ENCODING_H__

#include "dgl/ops/video.h"

namespace sd::dgl::ops {
    std::vector<uint8_t> encode_webm(const sd_tensor_t& frames, const VideoSaveOptions& options);
    std::vector<uint8_t> encode_animated_webp(const sd_tensor_t& frames, const VideoSaveOptions& options);
    std::vector<uint8_t> encode_video(const sd_tensor_t& frames, const VideoSaveOptions& options, const std::string& format);
    std::string media_path_format(const std::filesystem::path& path);
    const char* media_mime_type(const std::string& format);
    void write_media_file(const std::filesystem::path& path, const std::vector<uint8_t>& data);
    void save_media(const std::string& path, const std::vector<uint8_t>& data, const std::string& mime_type);
}

#endif

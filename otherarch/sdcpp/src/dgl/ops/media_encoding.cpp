#include "dgl/ops/media_encoding.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "core/file_access.h"
#include "dgl/ops/ffmpeg.h"
#include "dgl/ops/ffmpeg_process.h"

namespace sd::dgl::ops {
    std::string media_path_format(const std::filesystem::path& path) {
        auto format = path.extension().u8string();
        if (!format.empty())
            format.erase(0, 1);
        std::transform(format.begin(), format.end(), format.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        return format == "jpg" || format == "jpe" ? "jpeg" : format;
    }

    const char* media_mime_type(const std::string& format) {
        if (format == "png")
            return "image/png";
        if (format == "jpeg")
            return "image/jpeg";
        if (format == "webp")
            return "image/webp";
        if (format == "avi")
            return "video/x-msvideo";
        if (format == "webm")
            return "video/webm";
        if (format == "mp4")
            return "video/mp4";
        if (format == "wav")
            return "audio/wav";
        if (format == "flac")
            return "audio/flac";
        if (format == "mp3")
            return "audio/mpeg";
        if (format == "m4a")
            return "audio/mp4";
        throw UnsupportedMedia("unsupported media format '" + format + "'");
    }

    std::vector<uint8_t> encode_video(const sd_tensor_t& frames, const VideoSaveOptions& options, const std::string& format) {
        if (format == "avi")
            return encode_avi(frames, options);
        if (format == "webp")
            return encode_animated_webp(frames, options);
        if (format == "webm" && !options.vp9) {
            try {
                return encode_webm(frames, options);
            } catch (const UnsupportedMedia&) {
                if (!ffmpeg_available(true))
                    throw;
                return encode_video_with_ffmpeg(frames, options, format);
            }
        }
        if (format == "mp4" || format == "webm")
            return encode_video_with_ffmpeg(frames, options, format);
        throw UnsupportedMedia("video output supports .avi, .webm, .webp and .mp4");
    }

    void write_media_file(const std::filesystem::path& path, const std::vector<uint8_t>& data) {
        if (data.empty() || data.size() > size_t(std::numeric_limits<std::streamsize>::max()))
            throw std::runtime_error("encoded media must contain nonempty bytes that fit a file stream");
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
        file.close();
        if (!file)
            throw std::runtime_error("cannot save media '" + path.u8string() + "'");
    }

    void save_media(const std::string& path, const std::vector<uint8_t>& data, const std::string& mime_type) {
        require_file_access(path, SD_DGL_FILE_WRITE);
        const auto output = std::filesystem::u8path(path);
        if (media_mime_type(media_path_format(output)) != mime_type)
            throw std::runtime_error("media::save path extension does not match MIME type '" + mime_type + "'");
        write_media_file(output, data);
    }
}

#include "dgl/ops/ffmpeg.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <random>

#include "core/file_access.h"
#include "dgl/ops/ffmpeg_process.h"
#include "dgl/run_events.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

// sddl.h needs the Windows types and macros declared above.
#include <sddl.h>
#else
#include <sys/stat.h>
#include <cerrno>
#endif

namespace sd::dgl::ops {
    class TemporaryMediaInput {
        std::filesystem::path directory_;
        std::filesystem::path path_;

    public:
        explicit TemporaryMediaInput(const char* name = "input.mov") {
            const auto parent = std::filesystem::absolute(std::filesystem::temp_directory_path());
            std::random_device random;
#ifdef _WIN32
            // Restrict access to the owner and inherit that rule on the media file.
            PSECURITY_DESCRIPTOR descriptor = nullptr;
            if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;OICI;FA;;;OW)", SDDL_REVISION_1, &descriptor, nullptr))
                throw std::runtime_error("cannot configure FFmpeg temporary input permissions");
            const std::unique_ptr<void, decltype(&LocalFree)> security(descriptor, LocalFree);
            SECURITY_ATTRIBUTES attributes{sizeof(SECURITY_ATTRIBUTES), descriptor, FALSE};
#endif
            for (int attempt = 0; attempt < 32; ++attempt) {
                directory_ = parent / (".dgl-ffmpeg-" + std::to_string(random()) + "-" + std::to_string(random()));
                path_      = directory_ / name;
#ifdef _WIN32
                if (CreateDirectoryW(directory_.c_str(), &attributes))
                    return;
                if (GetLastError() != ERROR_ALREADY_EXISTS)
                    break;
#else
                if (mkdir(directory_.c_str(), S_IRWXU) == 0)
                    return;
                if (errno != EEXIST)
                    break;
#endif
            }
            throw std::runtime_error("cannot create a private FFmpeg temporary input directory");
        }

        TemporaryMediaInput(const TemporaryMediaInput&)            = delete;
        TemporaryMediaInput& operator=(const TemporaryMediaInput&) = delete;
        ~TemporaryMediaInput() {
            std::error_code ignored;
            std::filesystem::remove(path_, ignored);
            std::filesystem::remove(directory_, ignored);
        }

        const std::filesystem::path& path() const { return path_; }

        void write(const std::string& text) const {
            std::ofstream file(path_, std::ios::binary);
            if (!file || !file.write(text.data(), std::streamsize(text.size())) || (file.close(), !file))
                throw std::runtime_error("cannot write FFmpeg temporary input");
        }

        void write(MediaInput& input) const {
            std::ofstream file(path_, std::ios::binary);
            if (!file)
                throw std::runtime_error("cannot open FFmpeg temporary input");
            std::array<char, 65536> buffer;
            for (uint64_t offset = 0; offset < input.size();) {
                check_run_cancelled();
                const auto count = size_t(std::min<uint64_t>(input.size() - offset, buffer.size()));
                input.read(offset, buffer.data(), count);
                if (!file.write(buffer.data(), std::streamsize(count)))
                    throw std::runtime_error("cannot write FFmpeg temporary input");
                offset += count;
            }
            file.close();
            if (!file)
                throw std::runtime_error("cannot finish FFmpeg temporary input");
        }
    };

    static uint64_t box_size(const uint8_t* data, size_t size) {
        uint64_t value = 0;
        for (size_t i = 0; i < size; ++i)
            value = (value << 8) | data[i];
        return value;
    }

    static bool is_mov(MediaInput& input) {
        for (uint64_t offset = 0, boxes = 0; boxes < 128 && input.size() - offset >= 8; ++boxes) {
            uint8_t header[8];
            input.read(offset, header, sizeof(header));
            const auto* type     = header + 4;
            auto size            = box_size(header, 4);
            uint64_t header_size = 8;
            if (size == 1) {
                if (input.size() - offset < 16)
                    return false;
                uint8_t extended[8];
                input.read(offset + 8, extended, sizeof(extended));
                size        = box_size(extended, sizeof(extended));
                header_size = 16;
            } else if (!size) {
                size = input.size() - offset;
            }
            if (size < header_size || size > input.size() - offset)
                return false;
            if (!std::memcmp(type, "ftyp", 4) || !std::memcmp(type, "moov", 4))
                return true;
            offset += size;
        }
        return false;
    }

    using FFmpegArgs = std::vector<std::filesystem::path>;

    static std::string ffmetadata(const std::string& key, const std::string& value) {
        std::string text = ";FFMETADATA1\n" + key + "=";
        for (char c : value) {
            if (c == '=' || c == ';' || c == '#' || c == '\\' || c == '\n' || c == '\r')
                text.push_back('\\');
            text.push_back(c);
        }
        return text + "\n";
    }

    static FFmpegArgs ffmpeg_args() {
        return {"-hide_banner", "-nostdin", "-loglevel", "error", "-xerror"};
    }

    static FFmpegOutput convert_input(MediaInput& input, const FFmpegArgs& output_args, size_t limit) {
        if (!ffmpeg_available(true))
            return {};
        auto args = ffmpeg_args();
        args.insert(args.end(), {"-format_whitelist", "aac,aiff,avi,flac,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,mp3,mpeg,mpegts,ogg,wav,webp,webp_pipe"});
        const auto run = [&](const std::vector<uint8_t>& data) {
            args.insert(args.end(), output_args.begin(), output_args.end());
            check_run_cancelled();
            return run_ffmpeg(args, data, limit);
        };
        if (!input.path().empty() && !active_file_access.callback) {
            args.insert(args.end(), {"-protocol_whitelist", "file", "-i", std::filesystem::absolute(input.path())});
            return run({});
        }
        if (is_mov(input)) {
            const TemporaryMediaInput temporary;
            temporary.write(input);
            args.insert(args.end(), {"-protocol_whitelist", "file", "-f", "mov", "-enable_drefs", "0", "-i", temporary.path()});
            return run({});
        }
        args.insert(args.end(), {"-protocol_whitelist", "pipe", "-i", "pipe:0"});
        if (const auto* bytes = input.bytes())
            return run(*bytes);
        if (input.size() > media_decode_limit)
            throw std::runtime_error("FFmpeg input exceeds 256 MiB");
        return run(input.read(0, size_t(input.size())));
    }

    AudioReadResult decode_audio(MediaInput& input) {
        try {
            return decode_wav(input);
        } catch (const UnsupportedMedia&) {
            const auto converted = convert_input(input, {"-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "wav", "pipe:1"}, media_decode_limit + wav_container_overhead);
            if (!converted.available)
                throw;
            MediaInput wav(converted.bytes);
            return decode_wav(wav, true);
        }
    }

    VideoReadResult decode_video_with_fallback(MediaInput& input, size_t max_frames, int64_t fps_num, int64_t fps_den, bool include_audio) {
        try {
            return decode_video(input, max_frames, fps_num, fps_den, include_audio);
        } catch (const UnsupportedMedia&) {
            FFmpegArgs output = {"-map", "0:V:0", "-c:v", "rawvideo", "-pix_fmt", "bgr24"};
            if (include_audio) {
                output.insert(output.end(), {"-map", "0:a:0?", "-c:a", "pcm_f32le", "-af", "aresample=async=1:first_pts=0"});
            } else {
                output.emplace_back("-an");
            }
            if (fps_num) {
                const auto filter = "fps=" + std::to_string(fps_num) + "/" + std::to_string(fps_den) + ":round=up:start_time=0";
                output.insert(output.end(), {"-vf", filter});
            }
            const auto sync_option = output.size();
            output.insert(output.end(), {"-fps_mode", "cfr"});
            if (max_frames)
                output.insert(output.end(), {"-frames:v", std::to_string(max_frames)});
            output.insert(output.end(), {"-f", "avi", "pipe:1"});
            FFmpegOutput converted;
            try {
                converted = convert_input(input, output, media_decode_limit * 2);
            } catch (const std::runtime_error& e) {
                // FFmpeg before 5.1 lacks -fps_mode. AVI defaults to variable frame rate.
                if (!std::strstr(e.what(), "Unrecognized option 'fps_mode'"))
                    throw;
                output[sync_option]     = "-vsync";
                output[sync_option + 1] = "1";
                converted               = convert_input(input, output, media_decode_limit * 2);
            }
            if (!converted.available)
                throw;
            MediaInput avi(converted.bytes);
            return decode_avi(avi, max_frames, fps_num, fps_den, include_audio, true);
        }
    }

    std::vector<uint8_t> encode_audio(const AudioReadResult& audio, const std::string& format, bool pcm16) {
        if (format == "wav")
            return encode_wav(*audio.samples, audio.sample_rate, pcm16);
        auto args       = ffmpeg_args();
        const auto view = audio_view(*audio.samples, audio.sample_rate);
        args.insert(args.end(), {"-f", "f32le", "-ar", std::to_string(view.sample_rate), "-ac", std::to_string(view.channels),
                                 "-i", "pipe:0", "-map", "0:a:0"});
        if (format == "flac") {
            args.insert(args.end(), {"-c:a", "flac", "-f", "flac"});
        } else if (format == "mp3") {
            args.insert(args.end(), {"-c:a", "libmp3lame", "-f", "mp3"});
        } else if (format == "m4a") {
            args.insert(args.end(), {"-c:a", "aac", "-movflags", "+empty_moov+default_base_moof", "-f", "mp4"});
        } else {
            throw UnsupportedMedia("unsupported audio output format '" + format + "'");
        }
        if (!ffmpeg_available(true))
            throw UnsupportedMedia("audio output supports .wav only without FFmpeg");
        args.emplace_back("pipe:1");
        auto converted = run_ffmpeg(args, encode_pcm_audio(view, false, 0, view.sample_count), media_decode_limit);
        if (!converted.available)
            throw UnsupportedMedia("audio output supports .wav only without FFmpeg");
        return std::move(converted.bytes);
    }

    std::vector<uint8_t> encode_video_with_ffmpeg(const sd_tensor_t& frames, const VideoSaveOptions& options, const std::string& format, const std::filesystem::path* path) {
        const bool audio = options.audio.samples && options.audio.samples->bytes;
        auto args        = ffmpeg_args();
        args.insert(args.end(), {"-f", "avi", "-i", "pipe:0"});
        // The AVI tag name would carry over; pass the source under its own key.
        std::optional<TemporaryMediaInput> metadata;
        if (!options.metadata.empty()) {
            metadata.emplace("metadata.txt");
            metadata->write(ffmetadata("dgl", options.metadata));
            args.insert(args.end(), {"-f", "ffmetadata", "-i", metadata->path(), "-map_metadata", "1"});
        }
        args.insert(args.end(), {"-map", "0:v:0"});
        if (audio)
            args.insert(args.end(), {"-map", "0:a:0?"});
        const auto crf = std::to_string(40 - options.quality * 22 / 100);
        // By default FFmpeg converts RGB with BT.601 and leaves the stream unlabeled, so players guess the colors.
        const std::string colors = "scale=out_color_matrix=bt709:out_range=tv,setparams=range=tv:color_primaries=bt709:color_trc=iec61966-2-1:colorspace=bt709";
        // FFmpeg before 4.4 does not pass the labels from the filter to the encoder.
        args.insert(args.end(), {"-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-color_range", "tv"});
        if (format == "mp4") {
            args.insert(args.end(), {"-c:v", "libx264", "-crf", crf, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2," + colors, "-pix_fmt", "yuv420p"});
            if (audio)
                args.insert(args.end(), {"-c:a", "aac"});
            args.insert(args.end(), {"-movflags", path ? "+faststart+use_metadata_tags" : "+frag_keyframe+empty_moov+default_base_moof+use_metadata_tags"});
        } else if (format == "webm") {
            args.insert(args.end(), {"-c:v", "libvpx-vp9", "-crf", crf, "-b:v", "0", "-vf", colors, "-pix_fmt", "yuv420p"});
            if (audio)
                args.insert(args.end(), {"-c:a", "libopus"});
        } else {
            throw UnsupportedMedia("unsupported video output format '" + format + "'");
        }
        if (!ffmpeg_available(true))
            throw UnsupportedMedia("video output format '" + format + "' requires FFmpeg");
        args.insert(args.end(), {"-f", format});
        if (path)
            args.insert(args.end(), {"-y", std::filesystem::absolute(*path)});
        else
            args.emplace_back("pipe:1");
        auto raw_options  = options;
        raw_options.jpeg  = false;
        raw_options.pcm16 = false;
        raw_options.metadata.clear();
        auto converted = run_ffmpeg(args, encode_avi(frames, raw_options), media_decode_limit);
        if (!converted.available)
            throw UnsupportedMedia("video output format '" + format + "' requires FFmpeg");
        return std::move(converted.bytes);
    }
}

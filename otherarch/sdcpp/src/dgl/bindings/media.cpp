#include "dgl/bindings/media.h"

#include "api/metadata.h"
#include "core/file_access.h"
#include "dgl/bindings/audio.h"
#include "dgl/bindings/conversion.h"
#include "dgl/bindings/video.h"
#include "dgl/ops/ffmpeg.h"
#include "dgl/ops/ffmpeg_process.h"
#include "dgl/ops/image.h"
#include "dgl/ops/media_encoding.h"

namespace sd::dgl {
    OutputSignature media_signature() {
        return {{Kind::Dict}, {{"data", {Kind::Bytes}}, {"mime_type", {Kind::String}}}};
    }

    static Value media_result(std::vector<uint8_t> bytes, const char* mime_type) {
        return Value::dict({{"data", Value::object(std::make_shared<Bytes>(std::move(bytes)))},
                            {"mime_type", Value::literal(mime_type)}});
    }

    std::string media_metadata(const Values& args, const RunState& state) {
        return args.count("metadata") ? get_string(args, "metadata") : state.metadata;
    }

    Value execute_encode_image(Values& args, RunState& state) {
        const auto format = get_string(args, "format");
        return media_result(ops::encode_image(*object<sd_tensor_t>(args, "image"), media_metadata(args, state), format, int(get_int(args, "quality"))),
                            ops::media_mime_type(format));
    }

    Value execute_encode_video(Values& args, RunState& state) {
        const auto video  = read_video_dict(args.at("video"));
        const auto format = get_string(args, "format");
        return media_result(ops::encode_video(*video.frames, video_save_options(args, state, video), format), ops::media_mime_type(format));
    }

    Value execute_encode_audio(Values& args, RunState&) {
        const auto format = get_string(args, "format");
        const auto audio  = read_audio_dict(args.at("audio"));
        return media_result(ops::encode_audio(audio, format, get_string(args, "pcm") == "pcm16"), ops::media_mime_type(format));
    }

    Value execute_media_supported_formats(Values&, RunState&) {
        std::vector<Value> images{Value::literal("png"), Value::literal("jpeg")};
        std::vector<Value> video;
        std::vector<Value> audio{Value::literal("wav")};
#ifdef SD_USE_WEBM
        video.push_back(Value::literal("webm"));
#endif
#ifdef SD_USE_WEBP
        images.push_back(Value::literal("webp"));
        video.push_back(Value::literal("webp"));
#endif
        video.push_back(Value::literal("avi"));
        if (ops::ffmpeg_available()) {
#ifndef SD_USE_WEBM
            video.push_back(Value::literal("webm"));
#endif
            video.push_back(Value::literal("mp4"));
            for (const char* format : {"flac", "mp3", "m4a"})
                audio.push_back(Value::literal(format));
        }
        return Value::dict({{"image", Value::list(std::move(images), Kind::String)},
                            {"video", Value::list(std::move(video), Kind::String)},
                            {"audio", Value::list(std::move(audio), Kind::String)}});
    }

    Value execute_read_metadata(Values& args, RunState&) {
        const auto path = get_string(args, "path");
        if (path.find('\0') != std::string::npos)
            throw std::runtime_error("metadata path contains a NUL byte");
        require_file_access(path, SD_DGL_FILE_READ);
        metadata::ReportOptions options;
        options.json       = get_string(args, "format") == "json";
        options.raw        = get_bool(args, "raw");
        options.brief      = get_bool(args, "brief");
        options.structural = get_bool(args, "structural");
        return Value::literal(metadata::read_report(path, options));
    }

    Value execute_save_media(Values& args, RunState&) {
        const auto& media = args.at("media");
        const auto data = media.fields.find("data"), mime = media.fields.find("mime_type");
        if (data == media.fields.end() || data->second.type().kind != Kind::Bytes ||
            mime == media.fields.end() || mime->second.type().kind != Kind::String)
            throw std::runtime_error("media::save requires a dict with data (bytes) and mime_type (string)");
        const auto path = get_string(args, "path");
        ops::save_media(path, data->second.as<Bytes>()->data, mime->second.scalar.get<std::string>());
        return Value::void_value();
    }
}

#include "dgl/bindings/audio.h"

#include "dgl/bindings/conversion.h"
#include "dgl/bytes.h"
#include "dgl/ops/ffmpeg.h"
#include "dgl/ops/media_encoding.h"
#include "dgl/output_path.h"

namespace sd::dgl {
    OutputSignature audio_signature() {
        return {{Kind::Dict}, {{"samples", {Kind::Tensor}}, {"sample_rate", {Kind::Integer}}}};
    }

    Value audio_result(ops::AudioReadResult audio) {
        if (!audio.samples)
            audio.samples = make_tensor(SD_TENSOR_F32, std::vector<int64_t>{1, 0});
        return Value::dict({{"samples", Value::object(std::move(audio.samples))},
                            {"sample_rate", Value::literal(audio.sample_rate)}});
    }

    ops::AudioReadResult read_audio_dict(const Value& value, bool allow_empty) {
        if (value.type().kind != Kind::Dict || !value.fields.count("samples") || !value.fields.count("sample_rate") ||
            value.fields.at("samples").type().kind != Kind::Tensor || value.fields.at("sample_rate").type().kind != Kind::Integer)
            throw std::runtime_error("audio requires a dict with samples (tensor) and sample_rate (integer)");
        ops::AudioReadResult result{value.fields.at("samples").as<sd_tensor_t>(), get_int(value.fields, "sample_rate")};
        if (allow_empty && result.sample_rate == 0 && result.samples->type == SD_TENSOR_F32 &&
            result.samples->shape() == std::vector<int64_t>{1, 0})
            return result;
        audio_view(*result.samples, result.sample_rate);
        return result;
    }

    Value execute_load_audio(Values& args, RunState&) {
        ops::MediaInput input(std::filesystem::u8path(get_string(args, "path")));
        return audio_result(ops::decode_audio(input));
    }
    Value execute_decode_audio(Values& args, RunState&) {
        ops::MediaInput input(object<Bytes>(args, "data")->data);
        return audio_result(ops::decode_audio(input));
    }
    Value execute_save_audio(Values& args, RunState&) {
        const auto path = resolve_output_path(get_string(args, "path"));
        require_file_access(path, SD_DGL_FILE_WRITE);
        const auto output = std::filesystem::u8path(path);
        const auto audio  = read_audio_dict(args.at("audio"));
        ops::write_media_file(output, ops::encode_audio(audio, ops::media_path_format(output), get_string(args, "format") == "pcm16"));
        return Value::literal(path);
    }
}

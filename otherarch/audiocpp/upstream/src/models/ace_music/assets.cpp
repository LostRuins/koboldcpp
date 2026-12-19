#include "engine/models/ace_music/assets.h"

#include "engine/framework/io/json.h"
#include "engine/framework/model_spec/package.h"

#include <stdexcept>

namespace engine::models::ace_music {
namespace {

modules::Qwen35DecoderConfig transformer_config(const io::json::Value & value) {
    modules::Qwen35DecoderConfig config;
    config.hidden_size = value.require("hidden_size").as_i64();
    config.intermediate_size = value.require("intermediate_size").as_i64();
    config.layers = value.require("num_hidden_layers").as_i64();
    config.heads = value.require("num_attention_heads").as_i64();
    config.kv_heads = value.require("num_key_value_heads").as_i64();
    config.head_dim = value.require("head_dim").as_i64();
    config.linear_num_key_heads = value.require("linear_num_key_heads").as_i64();
    config.linear_num_value_heads = value.require("linear_num_value_heads").as_i64();
    config.linear_key_head_dim = value.require("linear_key_head_dim").as_i64();
    config.linear_value_head_dim = value.require("linear_value_head_dim").as_i64();
    config.linear_conv_kernel_dim = value.require("linear_conv_kernel_dim").as_i64();
    config.rms_norm_eps = value.require("rms_norm_eps").as_f32();
    const auto & rope = value.require("rope_parameters");
    config.rope_theta = rope.require("rope_theta").as_f32();
    config.partial_rotary_factor = rope.require("partial_rotary_factor").as_f32();
    // Some towers omit tokenizer/output-head metadata: they consume embeddings.
    if (const auto * vocab = value.find("vocab_size"))
        config.vocab_size = vocab->as_i64();
    if (const auto * interval = value.find("full_attention_interval"))
        config.full_attention_interval = interval->as_i64();
    if (const auto * layout = value.find("layer_types")) {
        if (static_cast<int64_t>(layout->as_array().size()) != config.layers)
            throw std::runtime_error("ACE Music layer_types does not match num_hidden_layers");
        for (int64_t i = 0; i < config.layers; ++i) {
            const bool full = (i + 1) % config.full_attention_interval == 0;
            if (layout->as_array()[i].as_string() != (full ? "full_attention" : "linear_attention"))
                throw std::runtime_error("Unsupported ACE Music attention layout");
        }
    }
    return config;
}

} // namespace

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path) {
    auto result = std::make_shared<Assets>();
    result->resources = model_spec::load_resource_bundle_for_family(path, "ace_music");
    result->lm = result->resources.open_tensor_source("lm");
    result->loop = result->resources.open_tensor_source("loop");
    result->dit = result->resources.open_tensor_source("dit");
    result->decoder = result->resources.open_tensor_source("decoder");
    result->lyric_language = std::make_shared<LyricLanguage>(*result->resources.open_tensor_source("language"),
        result->resources.parse_json("language_config"));
    result->lm_tokenizer = tokenizers::load_llama_bpe_tokenizer({{}, {},
        result->resources.require_file("lm_tokenizer_config"), result->resources.require_file("lm_tokenizer"),
        tokenizers::LlamaBpePreTokenizer::Qwen35});
    result->dit_tokenizer = tokenizers::load_llama_bpe_tokenizer({{}, {},
        result->resources.require_file("dit_tokenizer_config"), result->resources.require_file("dit_tokenizer"),
        tokenizers::LlamaBpePreTokenizer::Qwen35});
    const auto lm = result->resources.parse_json("lm_config");
    result->language_model = transformer_config(lm.require("text_config"));
    const auto dit = result->resources.parse_json("dit_config");
    result->text_encoder = transformer_config(dit.require("text_tower"));
    result->diffusion = transformer_config(dit.require("tower"));
    const auto loop = result->resources.parse_json("loop_config");
    const auto & layout = loop.require("layout").as_array();
    if (layout.size() != 3 || loop.require("injection").as_string() != "orthoinj")
        throw std::runtime_error("ACE Music requires the released prelude/core/coda orthogonal loop");
    result->prelude_layers = layout[0].as_i64();
    result->core_layers = layout[1].as_i64();
    result->coda_layers = layout[2].as_i64();
    result->default_loop_depth = loop.require("depth").as_i64();
    result->orthogonal_epsilon = loop.require("ortho_eps").as_f32();
    if (result->prelude_layers + result->core_layers + result->coda_layers != result->language_model.layers)
        throw std::runtime_error("ACE Music loop layout does not match the physical layer count");
    const auto decoder = result->resources.parse_json("decoder_config");
    result->decoder_width = decoder.require("width").as_i64();
    result->latent_channels = decoder.require("latent_channels").as_i64();
    result->fft_size = decoder.require("fft_size").as_i64();
    result->hop_size = decoder.require("hop_size").as_i64();
    result->samples_per_latent = decoder.require("samples_per_latent").as_i64();
    result->decoder_chunk_frames = decoder.require("chunk_frames").as_i64();
    result->decoder_chunk_overlap = decoder.require("chunk_overlap").as_i64();
    if (result->latent_channels != 128 || result->fft_size != 4096 || result->hop_size != 480 ||
        result->samples_per_latent != 1920 || dit.require("patch_size").as_i64() != 1)
        throw std::runtime_error("Unsupported ACE Music latent or spectral decoder configuration");
    return result;
}

} // namespace engine::models::ace_music

#pragma once

#include "engine/framework/assets/resource_bundle.h"
#include "engine/framework/modules/transformers/qwen35_decoder_runtime.h"
#include "engine/framework/tokenizers/llama_bpe.h"
#include "engine/models/ace_music/lyric_language.h"

#include <memory>

namespace engine::models::ace_music {

struct Assets {
    assets::ResourceBundle resources;
    std::shared_ptr<const assets::TensorSource> lm, loop, dit, decoder;
    modules::Qwen35DecoderConfig language_model, text_encoder, diffusion;
    std::shared_ptr<tokenizers::LlamaBpeTokenizer> lm_tokenizer, dit_tokenizer;
    std::shared_ptr<const LyricLanguage> lyric_language;
    int64_t prelude_layers = 0, core_layers = 0, coda_layers = 0;
    int64_t default_loop_depth = 0;
    float orthogonal_epsilon = 0;
    int64_t decoder_width = 0, latent_channels = 0, fft_size = 0, hop_size = 0;
    int64_t samples_per_latent = 0, decoder_chunk_frames = 0, decoder_chunk_overlap = 0;
};

std::shared_ptr<const Assets> load_assets(const std::filesystem::path & path);

} // namespace engine::models::ace_music

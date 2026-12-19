#include "engine/models/ace_music/text_encoders.h"

#include "engine/models/ace_music/hybrid_stack.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/lookup_modules.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace engine::models::ace_music {

// The text towers only need a causal forward pass. Reuse the music LM's
// Qwen3.5 layers without its recurrent loop, decode cache or output head.
struct TextEncoders::Tower {
    core::ExecutionContext & execution;
    const modules::Qwen35DecoderConfig & config;
    HybridStack stack;
    core::BackendWeightStore store;
    core::TensorValue embedding;

    Tower(core::ExecutionContext & e, const Assets & assets, const std::string & name,
          assets::TensorStorageType storage)
        : execution(e), config(assets.text_encoder),
          stack(e, *assets.dit, config, name, name + ".norm", StackKind::Text, storage),
          store(e.backend(), e.backend_type(), name + ".embedding", 1024 * 1024) {
        embedding = store.load_tensor(*assets.dit, name + ".embed_tokens.weight", storage,
                                      {config.vocab_size, config.hidden_size});
        store.upload();
    }

    std::vector<float> encode(const std::vector<int32_t> & ids) {
        using core::TensorShape;
        const int64_t n = ids.size();
        core::PreparedGraph graph(execution, {"ace_music.text", 64 * 1024 * 1024, 65536});
        auto & ctx = graph.build_context();
        auto tokens = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({n}));
        auto positions = core::make_tensor(ctx, GGML_TYPE_I32, tokens.shape);
        auto mask = core::make_tensor(ctx, GGML_TYPE_F16, TensorShape::from_dims({1, 1, n, n}));
        for (const auto & input : {tokens, positions, mask}) ggml_set_input(input.tensor);
        auto x = modules::EmbeddingModule({config.vocab_size, config.hidden_size}).build(ctx, tokens, embedding);
        x = core::reshape_tensor(ctx, x, TensorShape::from_dims({1, n, config.hidden_size}));
        for (int64_t i = 0; i < config.layers; ++i)
            x = stack.layer(ctx, i, x, positions, mask).hidden;
        x = stack.normalize(ctx, x);
        ggml_set_output(x.tensor);
        ggml_build_forward_expand(graph.graph(), x.tensor);
        graph.allocate();
        std::vector<int32_t> indices(n);
        std::iota(indices.begin(), indices.end(), 0);
        std::vector<float> causal(n * n, -std::numeric_limits<float>::infinity());
        for (int64_t i = 0; i < n; ++i)
            std::fill_n(causal.begin() + i * n, i + 1, 0.0f);
        core::write_tensor_i32(tokens, ids);
        core::write_tensor_i32(positions, indices);
        core::write_tensor_float(mask, causal);
        graph.compute();
        return core::read_tensor_f32(x.tensor);
    }
};

TextEncoders::TextEncoders(core::ExecutionContext & execution, std::shared_ptr<const Assets> assets,
                           assets::TensorStorageType storage)
    : assets_(std::move(assets)),
      prompt_(std::make_unique<Tower>(execution, *assets_, "prompt_encoder", storage)),
      lyrics_(std::make_unique<Tower>(execution, *assets_, "lyrics_encoder", storage)) {}

TextEncoders::~TextEncoders() = default;

TextConditioning TextEncoders::encode(const std::string & prompt, const std::string & lyrics) {
    auto prompt_ids = assets_->dit_tokenizer->encode(prompt, true);
    auto lyric_ids = assets_->dit_tokenizer->encode(lyrics, true);
    // The official condition frontend truncates each tower independently.
    if (prompt_ids.size() > 512)
        prompt_ids.resize(512);
    if (lyric_ids.size() > 2048)
        lyric_ids.resize(2048);
    if (prompt_ids.empty() || lyric_ids.empty())
        throw std::invalid_argument("ACE Music requires formatted nonempty caption and lyric conditions");
    TextConditioning result;
    result.prompt_tokens = static_cast<int64_t>(prompt_ids.size());
    result.lyric_tokens = static_cast<int64_t>(lyric_ids.size());
    result.prompt = prompt_->encode(prompt_ids);
    result.lyrics = lyrics_->encode(lyric_ids);
    return result;
}

} // namespace engine::models::ace_music

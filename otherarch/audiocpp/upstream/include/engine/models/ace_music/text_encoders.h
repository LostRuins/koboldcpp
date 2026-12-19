#pragma once

#include "engine/models/ace_music/assets.h"

namespace engine::models::ace_music {

struct TextConditioning {
    std::vector<float> prompt, lyrics;
    int64_t prompt_tokens = 0, lyric_tokens = 0;
};

// The two independent causal Qwen3.5 towers consume upstream's formatted
// caption/metadata and language/lyric strings, without a chat template.
class TextEncoders {
public:
    TextEncoders(core::ExecutionContext & execution, std::shared_ptr<const Assets> assets,
                 assets::TensorStorageType storage);
    ~TextEncoders();
    TextConditioning encode(const std::string & prompt, const std::string & lyrics);

private:
    std::shared_ptr<const Assets> assets_;
    struct Tower;
    std::unique_ptr<Tower> prompt_, lyrics_;
};

} // namespace engine::models::ace_music

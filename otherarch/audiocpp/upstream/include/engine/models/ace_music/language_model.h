#pragma once

#include "engine/models/ace_music/assets.h"

namespace engine::models::ace_music {

class LanguageModel {
public:
    LanguageModel(core::ExecutionContext & execution, std::shared_ptr<const Assets> assets,
                  assets::TensorStorageType storage);
    ~LanguageModel();
    std::vector<float> prefill(const std::vector<int32_t> & tokens, int64_t loop_depth, int64_t capacity,
                               int64_t logits_offset = 0, int64_t logits_count = 0);
    std::vector<float> step(int32_t token);
    int64_t valid_steps() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::models::ace_music

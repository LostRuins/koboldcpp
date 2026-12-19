#pragma once

#include "engine/models/ace_music/text_encoders.h"

namespace engine::models::ace_music {

class Denoiser {
public:
    Denoiser(core::ExecutionContext & execution, std::shared_ptr<const Assets> assets,
             assets::TensorStorageType storage);
    ~Denoiser();
    void prepare(const TextConditioning & text, const std::vector<int32_t> & music_tokens,
                 const std::vector<float> & source, const std::vector<int32_t> & chunk_mask);
    std::vector<float> predict(const std::vector<float> & value, float timestep);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::models::ace_music

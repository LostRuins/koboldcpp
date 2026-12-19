#pragma once

#include "engine/models/ace_music/denoiser.h"

namespace engine::models::ace_music {

struct RenderRequest {
    std::vector<int32_t> music_tokens;
    std::vector<float> reference;
    uint64_t seed = 42;
    int64_t steps = 15;
    int64_t redo = 0;
    bool full_context = false;
    std::string solver = "ab3";
};

std::vector<float> render_latents(Denoiser & denoiser, const TextConditioning & text,
                                 const std::vector<float> & silence, const RenderRequest & request);

} // namespace engine::models::ace_music

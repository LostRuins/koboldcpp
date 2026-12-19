#pragma once

#include "engine/models/ace_music/assets.h"

#include <functional>

namespace engine::models::ace_music {

class Decoder {
public:
    Decoder(core::ExecutionContext & execution, std::shared_ptr<const Assets> assets,
            int64_t tile_frames = 0);
    ~Decoder();
    // Latents are frame-major [frames, 128]. Emit contiguous stereo PCM pieces;
    // previously emitted samples remain owned by their original decoder chunk.
    void decode(const std::vector<float> & latents, int64_t start_sample,
                const std::function<void(const std::vector<float> &)> & emit);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::models::ace_music

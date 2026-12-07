#ifndef __SD_MODEL_DIFFUSION_MINIMAX_H3_REFERENCE_HPP__
#define __SD_MODEL_DIFFUSION_MINIMAX_H3_REFERENCE_HPP__

#include <cstdint>

enum class MiniMaxH3ReferenceKind : int32_t {
    IMAGE,
    VIDEO,
    AUDIO,
    VIDEO_AUDIO,
};

struct MiniMaxH3ReferenceBlock {
    MiniMaxH3ReferenceKind kind = MiniMaxH3ReferenceKind::IMAGE;
    int32_t video_index         = -1;
    int32_t audio_index         = -1;
    int32_t frame_index         = -1;
};

#endif  // __SD_MODEL_DIFFUSION_MINIMAX_H3_REFERENCE_HPP__

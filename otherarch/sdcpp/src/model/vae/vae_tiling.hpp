#ifndef __SD_MODEL_VAE_VAE_TILING_HPP__
#define __SD_MODEL_VAE_VAE_TILING_HPP__

#include "config.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/tensor.hpp"
#include "core/util.h"

enum class VAETemporalDirection {
    ENCODE,
    DECODE,
};

struct VAETemporalTilingConfig {
    int tile_frames   = 1;
    int overlap       = 0;
    int decode_frames = 1;
};

struct VAETemporalTile {
    int index     = 0;
    int64_t start = 0;
    int64_t end   = 0;
    int overlap   = 0;
    bool first    = false;
    bool last     = false;
};

struct VAETemporalTilePlan {
    int tile_frames = 1;
    int overlap     = 0;
    int stride      = 1;
    std::vector<VAETemporalTile> tiles;
};

inline VAETemporalTilingConfig resolve_vae_temporal_tiling_config(const sd::TilingConfig& params,
                                                                  int default_tile_frames,
                                                                  int default_overlap) {
    VAETemporalTilingConfig config;
    config.tile_frames = std::max(1, default_tile_frames);
    config.overlap     = std::max(0, default_overlap);

    for (const auto& [key, value] : parse_key_value_args(params.extra_tiling_args, "VAE extra tiling arg")) {
        if (key != "temporal_tile_frames" && key != "temporal_tile_size" && key != "temporal_tile_overlap" &&
            key != "temporal_decode_frames") {
            continue;
        }

        int parsed = 0;
        if (!parse_strict_int(value, parsed)) {
            LOG_WARN("ignoring invalid VAE extra tiling arg '%s=%s'", key.c_str(), value.c_str());
        } else if (key == "temporal_tile_overlap") {
            config.overlap = std::max(0, parsed);
        } else if (key == "temporal_decode_frames") {
            config.decode_frames = std::max(1, parsed);
        } else {
            config.tile_frames = std::max(1, parsed);
        }
    }
    return config;
}

inline VAETemporalTilePlan make_vae_temporal_tile_plan(int64_t total_frames,
                                                       const VAETemporalTilingConfig& config) {
    VAETemporalTilePlan plan;
    plan.tile_frames = std::max(1, config.tile_frames);
    plan.overlap     = std::max(0, config.overlap);
    if (total_frames <= 1) {
        plan.overlap = 0;
    }

    if (plan.overlap >= plan.tile_frames) {
        LOG_WARN("temporal_tile_overlap (%d) is greater than or equal to temporal_tile_frames (%d), adjusting values to avoid empty decode windows",
                 plan.overlap,
                 plan.tile_frames);
        plan.overlap = plan.tile_frames - 1;
    }
    if (total_frames > 1 && plan.overlap >= total_frames) {
        LOG_WARN("temporal_tile_overlap (%d) is greater than or equal to total frames (%lld), adjusting values to process at least one tile",
                 plan.overlap,
                 (long long)total_frames);
        plan.overlap = static_cast<int>(total_frames - 1);
    }

    plan.stride = std::max(1, plan.tile_frames - plan.overlap);
    for (int64_t start = 0; start < total_frames - plan.overlap; start += plan.stride) {
        VAETemporalTile tile;
        tile.index   = static_cast<int>(plan.tiles.size());
        tile.start   = start;
        tile.end     = std::min<int64_t>(total_frames, start + plan.tile_frames);
        tile.overlap = tile.end < total_frames ? plan.overlap : 0;
        tile.first   = start == 0;
        tile.last    = tile.end == total_frames;
        plan.tiles.push_back(tile);
    }
    return plan;
}

template <typename Fn>
inline sd::Tensor<float> process_vae_temporal_tiles(const sd::Tensor<float>& input,
                                                    const VAETemporalTilePlan& plan,
                                                    Fn&& on_processing) {
    std::vector<sd::Tensor<float>> chunks;
    chunks.reserve(plan.tiles.size());
    int64_t frames = 0;
    for (const auto& tile : plan.tiles) {
        auto input_tile  = sd::ops::slice(input, 2, tile.start, tile.end);
        auto output_tile = on_processing(input_tile, tile);
        if (output_tile.empty()) {
            return {};
        }
        if (plan.tiles.size() == 1)
            return output_tile;
        if (output_tile.dim() < 3)
            return {};
        if (!chunks.empty()) {
            auto shape = output_tile.shape();
            shape[2]   = chunks.front().shape()[2];
            if (shape != chunks.front().shape())
                sd::tensor_throw_invalid_argument("Temporal tile outputs must match outside the frame dimension");
        }
        frames += output_tile.shape()[2];
        chunks.push_back(std::move(output_tile));
    }
    if (chunks.empty())
        return {};

    // Tiles may emit different frame counts. Join each channel once instead
    // of recopying the entire decoded prefix when each new tile arrives.
    auto shape          = chunks.front().shape();
    const int64_t outer = chunks.front().numel() / (shape[0] * shape[1] * shape[2]);
    shape[2]            = frames;
    std::vector<float> data;
    data.reserve(sd::tensor_numel(shape));
    for (int64_t i = 0; i < outer; ++i) {
        for (const auto& chunk : chunks) {
            const auto count = chunk.numel() / outer;
            const auto* src  = chunk.data() + i * count;
            data.insert(data.end(), src, src + count);
        }
    }
    return sd::Tensor<float>(std::move(shape), std::move(data));
}

inline float vae_temporal_weight(const VAETemporalTile& tile, int64_t frame, int64_t tile_frames, int64_t overlap_frames) {
    auto smootherstep = [](float value) {
        return value * value * value * (value * (value * 6.f - 15.f) + 10.f);
    };

    float weight = 1.f;
    if (!tile.first && frame < overlap_frames)
        weight *= smootherstep(static_cast<float>(frame + 1) / static_cast<float>(overlap_frames + 1));
    if (!tile.last && frame >= tile_frames - overlap_frames)
        weight *= smootherstep(static_cast<float>(tile_frames - frame) / static_cast<float>(overlap_frames + 1));
    return weight;
}

template <typename FrameCount, typename FrameOffset, typename Fn>
inline sd::Tensor<float> process_vae_temporal_tiles_blended(const sd::Tensor<float>& input,
                                                            const VAETemporalTilePlan& plan,
                                                            FrameCount frame_count,
                                                            FrameOffset frame_offset,
                                                            Fn&& on_processing) {
    const int64_t output_frames  = frame_count(input.shape()[2]);
    const int64_t overlap_frames = frame_count(plan.overlap);
    std::vector<float> weights(static_cast<size_t>(output_frames), 0.f);
    sd::Tensor<float> output;

    for (const auto& tile : plan.tiles) {
        auto input_tile  = sd::ops::slice(input, 2, tile.start, tile.end);
        auto output_tile = on_processing(input_tile, tile);
        if (output_tile.empty()) {
            return {};
        }

        const int64_t expected_tile_frames = frame_count(input_tile.shape()[2]);
        if (output_tile.dim() < 3 || output_tile.shape()[2] != expected_tile_frames) {
            LOG_ERROR("unexpected temporal tile output shape: expected %lld frames, got %lld",
                      (long long)expected_tile_frames,
                      output_tile.dim() < 3 ? -1LL : (long long)output_tile.shape()[2]);
            return {};
        }

        if (output.empty()) {
            auto output_shape = output_tile.shape();
            output_shape[2]   = output_frames;
            output            = sd::Tensor<float>::zeros(std::move(output_shape));
        } else {
            if (output.dim() != output_tile.dim()) {
                LOG_ERROR("temporal tile output rank mismatch: expected %lld, got %lld",
                          (long long)output.dim(),
                          (long long)output_tile.dim());
                return {};
            }
            for (size_t dim = 0; dim < static_cast<size_t>(output.dim()); ++dim) {
                if (dim != 2 && output.shape()[dim] != output_tile.shape()[dim]) {
                    LOG_ERROR("temporal tile output shape mismatch at dimension %zu", dim);
                    return {};
                }
            }
        }

        const int64_t output_start = frame_offset(tile.start);
        const int64_t inner        = output.shape()[0] * output.shape()[1];
        const int64_t outer        = output.numel() / (inner * output.shape()[2]);
        const int64_t tile_frames  = output_tile.shape()[2];
        for (int64_t frame = 0; frame < tile_frames; ++frame) {
            const float weight         = vae_temporal_weight(tile, frame, tile_frames, overlap_frames);
            const int64_t output_frame = output_start + frame;
            GGML_ASSERT(output_frame >= 0 && output_frame < output_frames);
            weights[static_cast<size_t>(output_frame)] += weight;
            for (int64_t outer_index = 0; outer_index < outer; ++outer_index) {
                const int64_t src_offset = (outer_index * tile_frames + frame) * inner;
                const int64_t dst_offset = (outer_index * output_frames + output_frame) * inner;
                for (int64_t inner_index = 0; inner_index < inner; ++inner_index) {
                    output[dst_offset + inner_index] += output_tile[src_offset + inner_index] * weight;
                }
            }
        }
    }

    if (output.empty()) {
        return {};
    }
    const int64_t inner = output.shape()[0] * output.shape()[1];
    const int64_t outer = output.numel() / (inner * output.shape()[2]);
    for (int64_t frame = 0; frame < output_frames; ++frame) {
        const float weight = weights[static_cast<size_t>(frame)];
        if (weight <= 0.f) {
            LOG_ERROR("temporal tiling left output frame %lld uncovered", (long long)frame);
            return {};
        }
        for (int64_t outer_index = 0; outer_index < outer; ++outer_index) {
            const int64_t offset = (outer_index * output_frames + frame) * inner;
            for (int64_t inner_index = 0; inner_index < inner; ++inner_index) {
                output[offset + inner_index] /= weight;
            }
        }
    }
    return output;
}

template <typename Fn>
inline sd::Tensor<float> process_vae_temporal_tiles_blended(const sd::Tensor<float>& input,
                                                            const VAETemporalTilePlan& plan,
                                                            int output_scale,
                                                            Fn&& on_processing) {
    GGML_ASSERT(output_scale >= 1);
    auto frame_count  = [&](int64_t frames) { return frames > 0 ? 1 + (frames - 1) * output_scale : 0; };
    auto frame_offset = [&](int64_t start) { return start * output_scale; };
    return process_vae_temporal_tiles_blended(input, plan, frame_count, frame_offset, std::forward<Fn>(on_processing));
}

#endif  // __SD_MODEL_VAE_VAE_TILING_HPP__

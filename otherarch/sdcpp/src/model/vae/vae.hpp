#ifndef __SD_MODEL_VAE_VAE_HPP__
#define __SD_MODEL_VAE_VAE_HPP__

#include "config.h"
#include "model/vae/geometry.hpp"

#include <cmath>
#include <limits>
#include <optional>

#include "core/backend_fit.h"
#include "core/dry_run.h"
#include "core/tensor_ggml.hpp"
#include "model/common/block.hpp"
#include "model/vae/vae_tiling.hpp"
#include "model_manager.h"
#include "runtime/tiling.h"

enum class VAEPosterior { ModelDefault,
                          Sample,
                          Mode };

struct VAE : public GGMLRunner {
protected:
    SDVersion version;
    std::string weight_prefix;
    bool scale_input                                      = true;
    virtual sd::Tensor<float> _compute(const int n_threads,
                                       const sd::Tensor<float>& z,
                                       bool decode_graph) = 0;

    enum class TileDecoder { None,
                             Image,
                             Video,
                             Streaming };
    enum class TileDecodeStatus { Fallback,
                                  Failed,
                                  Success };
    TileDecoder tile_decoder = TileDecoder::None;

    struct DecodeWindows {
        VAETemporalTilePlan plan;
        int64_t frames;
        int padding, stride, overlap;
    };

    virtual ggml_cgraph* build_graph(ggml_tensor*, bool) { return nullptr; }
    virtual ggml_cgraph* build_temporal_tile_graph(ggml_tensor*, const VAETemporalTile&, int) { return nullptr; }

    TileDecodeStatus decode_tiled_gpu(int n_threads, const sd::Tensor<float>& input, const sd::TilingConfig& tiling, bool circular_x, bool circular_y, bool silent, sd::Tensor<float>& result, sd::Tensor<uint8_t>* packed, const DecodeWindows* windows = nullptr);

    virtual bool supports_temporal_tiling(VAETemporalDirection direction) const {
        SD_UNUSED(direction);
        return false;
    }

    virtual int get_default_temporal_tile_frames(VAETemporalDirection direction) const {
        SD_UNUSED(direction);
        return 4;
    }

    virtual int get_default_temporal_tile_overlap(VAETemporalDirection direction) const {
        SD_UNUSED(direction);
        return 1;
    }

    virtual int get_temporal_tile_output_scale(VAETemporalDirection direction) const {
        SD_UNUSED(direction);
        return 1;
    }

    virtual VAETemporalTilePlan make_decode_plan(int64_t frames, const VAETemporalTilingConfig& config) {
        VAETemporalTilingConfig resolved_config = config;
        const int output_scale                  = get_temporal_tile_output_scale(VAETemporalDirection::DECODE);
        if (output_scale > 1 &&
            resolved_config.overlap == 0 &&
            frames > resolved_config.tile_frames) {
            LOG_WARN("%s temporal decode requires at least one overlapping latent frame; using overlap=1",
                     get_desc().c_str());
            resolved_config.overlap = 1;
        }

        return make_vae_temporal_tile_plan(frames, resolved_config);
    }

    virtual sd::Tensor<float> _compute_temporal_tiled(const int n_threads,
                                                      const sd::Tensor<float>& input,
                                                      VAETemporalDirection direction,
                                                      const VAETemporalTilingConfig& config) {
        if (direction != VAETemporalDirection::DECODE) {
            return _compute(n_threads, input, false);
        }

        const int output_scale = get_temporal_tile_output_scale(direction);
        auto plan              = make_decode_plan(input.shape()[2], config);
        LOG_VERBOSE("%s temporal tiling: tile_frames=%d, overlap=%d, total_frames=%lld, tiles=%d",
                    get_desc().c_str(),
                    plan.tile_frames,
                    plan.overlap,
                    (long long)input.shape()[2],
                    (int)plan.tiles.size());
        return process_vae_temporal_tiles_blended(
            input,
            plan,
            output_scale,
            [&](const sd::Tensor<float>& input_tile, const VAETemporalTile& tile) {
                LOG_VERBOSE("%s temporal tile %d/%d: input frames [%lld, %lld)",
                            get_desc().c_str(),
                            tile.index + 1,
                            (int)plan.tiles.size(),
                            (long long)tile.start,
                            (long long)tile.end);
                return _compute(n_threads, input_tile, true);
            });
    }

    sd::Tensor<float> compute_with_temporal_tiling(const int n_threads,
                                                   const sd::Tensor<float>& input,
                                                   VAETemporalDirection direction,
                                                   const sd::TilingConfig& tiling_params) {
        if (!tiling_params.temporal_tiling || input.dim() != 5 || input.shape()[2] <= 1) {
            return _compute(n_threads, input, direction == VAETemporalDirection::DECODE);
        }
        if (!supports_temporal_tiling(direction)) {
            LOG_WARN("%s does not support temporal tiling for %s; processing the full temporal dimension",
                     get_desc().c_str(),
                     direction == VAETemporalDirection::DECODE ? "decode" : "encode");
            return _compute(n_threads, input, direction == VAETemporalDirection::DECODE);
        }

        auto config = resolve_vae_temporal_tiling_config(
            tiling_params,
            get_default_temporal_tile_frames(direction),
            get_default_temporal_tile_overlap(direction));
        return _compute_temporal_tiled(n_threads, input, direction, config);
    }

    static inline void scale_tensor_to_minus1_1(sd::Tensor<float>* tensor) {
        GGML_ASSERT(tensor != nullptr);
        for (int64_t i = 0; i < tensor->numel(); ++i) {
            (*tensor)[i] = (*tensor)[i] * 2.0f - 1.0f;
        }
    }

    static inline void scale_tensor_to_0_1(sd::Tensor<float>* tensor) {
        GGML_ASSERT(tensor != nullptr);
        auto* data = tensor->data();
        sd::tensor_for_each(tensor->numel(), [&](int64_t i) {
            float value = (data[i] + 1.0f) * 0.5f;
            data[i]     = std::max(0.0f, std::min(1.0f, value));
        });
    }

    sd::Tensor<float> tiled_compute(const sd::Tensor<float>& input,
                                    int n_threads,
                                    int output_width,
                                    int output_height,
                                    int scale,
                                    int p_tile_size_w,
                                    int p_tile_size_h,
                                    float tile_overlap_factor,
                                    bool circular_x,
                                    bool circular_y,
                                    bool decode_graph,
                                    const sd::TilingConfig& tiling_params,
                                    const char* error_message,
                                    bool silent = false) {
        auto on_processing = [&](const sd::Tensor<float>& input_tile) {
            auto output_tile = compute_with_temporal_tiling(
                n_threads,
                input_tile,
                decode_graph ? VAETemporalDirection::DECODE : VAETemporalDirection::ENCODE,
                tiling_params);
            if (output_tile.empty()) {
                LOG_ERROR("%s", error_message);
                return sd::Tensor<float>();
            }
            return output_tile;
        };
        const bool original_circular_x = circular_x_enabled;
        const bool original_circular_y = circular_y_enabled;
        const int64_t latent_width     = decode_graph ? input.shape()[0] : output_width;
        const int64_t latent_height    = decode_graph ? input.shape()[1] : output_height;
        circular_x                     = circular_x || original_circular_x;
        circular_y                     = circular_y || original_circular_y;
        // Full-width axes wrap in convolutions; split axes wrap between tiles.
        set_circular_axes(circular_x && p_tile_size_w >= latent_width,
                          circular_y && p_tile_size_h >= latent_height);
        auto output = ::process_tiles_2d(input,
                                         output_width,
                                         output_height,
                                         scale,
                                         p_tile_size_w,
                                         p_tile_size_h,
                                         tile_overlap_factor,
                                         circular_x && p_tile_size_w < latent_width,
                                         circular_y && p_tile_size_h < latent_height,
                                         on_processing,
                                         silent);
        set_circular_axes(original_circular_x, original_circular_y);
        return output;
    }

public:
    VAE(SDVersion version,
        ggml_backend_t backend,
        const std::string& weight_prefix                    = "",
        std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : version(version), weight_prefix(weight_prefix), GGMLRunner(backend, weight_manager) {}

    int get_scale_factor() {
        return sd::vae::spatial_scale(version);
    }

    virtual int get_encoder_output_channels(int input_channels) = 0;

    bool can_temporal_tile_decode() const {
        return supports_temporal_tiling(VAETemporalDirection::DECODE);
    }

    virtual sd::TilingConfig resolve_tiling_params(sd::TilingConfig params) const {
        return params;
    }

    bool get_tile_sizes(int& tile_size_w,
                        int& tile_size_h,
                        float& tile_overlap,
                        const sd::TilingConfig& params,
                        int64_t latent_w,
                        int64_t latent_h) {
        const auto tiling = resolve_tiling_params(params);
        if (latent_w <= 0 || latent_h <= 0 ||
            latent_w > std::numeric_limits<int>::max() || latent_h > std::numeric_limits<int>::max() ||
            !std::isfinite(tiling.target_overlap)) {
            LOG_ERROR("invalid VAE tiling dimensions or overlap");
            return false;
        }
        const int scale_factor = get_scale_factor();
        tile_overlap           = std::max(std::min(tiling.target_overlap, 0.5f), 0.0f);
        auto get_tile_size     = [&](int requested_size, double factor, int64_t latent_size, int& tile_size) {
            if (requested_size < 0 || !std::isfinite(factor) || factor < 0.0) {
                LOG_ERROR("VAE tile sizes and relative sizes must be finite and non-negative");
                return false;
            }
            const int min_tile_dimension = std::min(4, static_cast<int>(latent_size));
            double size                  = (requested_size > 0 ? requested_size : 256) / scale_factor;
            if (factor > 0.0) {
                if (factor > 1.0) {
                    factor = 1.0 / (factor * (1.0 - tile_overlap) + tile_overlap);
                }
                size = std::floor(static_cast<double>(latent_size) * factor);
            }
            if (size < min_tile_dimension && (requested_size > 0 || factor > 0.0)) {
                LOG_ERROR("VAE tile size must be at least %d image pixels on this axis", min_tile_dimension * scale_factor);
                return false;
            }
            tile_size = static_cast<int>(std::min(static_cast<double>(latent_size), std::max<double>(min_tile_dimension, size)));
            return true;
        };

        return get_tile_size(tiling.tile_size_w, tiling.rel_size_w, latent_w, tile_size_w) &&
               get_tile_size(tiling.tile_size_h, tiling.rel_size_h, latent_h, tile_size_h);
    }

    virtual sd::Tensor<float> encode(int n_threads,
                                     const sd::Tensor<float>& x,
                                     sd::TilingConfig tiling_params,
                                     bool circular_x = false,
                                     bool circular_y = false) {
        return encode(n_threads, x, tiling_params, circular_x, circular_y, true);
    }

    sd::Tensor<float> encode(int n_threads,
                             const sd::Tensor<float>& x,
                             sd::TilingConfig tiling_params,
                             bool circular_x,
                             bool circular_y,
                             bool auto_end) {
        tiling_params           = resolve_tiling_params(tiling_params);
        sd::Tensor<float> input = x;
        sd::Tensor<float> output;
        if (scale_input) {
            scale_tensor_to_minus1_1(&input);
        }

        const int scale_factor = get_scale_factor();
        const int64_t W        = input.shape()[0] / scale_factor;
        const int64_t H        = input.shape()[1] / scale_factor;
        for (;;) {
            float tile_overlap;
            int tile_size_w = static_cast<int>(W);
            int tile_size_h = static_cast<int>(H);
            if (tiling_params.enabled && !get_tile_sizes(tile_size_w, tile_size_h, tile_overlap, tiling_params, W, H)) {
                output = {};
                break;
            }
            std::optional<sd::DryRun::Fallback> fallback;
            if (sd::DryRun::active() && sd::backend_fit::can_retry_vae_tiling(tiling_params, false, tile_size_w, tile_size_h, scale_factor))
                fallback.emplace();
            if (tiling_params.enabled) {
                LOG_VERBOSE("VAE encode tile size: %dx%d pixels (%dx%d latent)",
                            tile_size_w * scale_factor, tile_size_h * scale_factor, tile_size_w, tile_size_h);
                output = tiled_compute(input,
                                       n_threads,
                                       static_cast<int>(W),
                                       static_cast<int>(H),
                                       scale_factor,
                                       tile_size_w,
                                       tile_size_h,
                                       tile_overlap,
                                       circular_x,
                                       circular_y,
                                       false,
                                       tiling_params,
                                       "vae encode compute failed while processing a tile");
            } else {
                output = compute_with_temporal_tiling(n_threads,
                                                      input,
                                                      VAETemporalDirection::ENCODE,
                                                      tiling_params);
            }
            if (!output.empty()) {
                break;
            }
            // Retry with smaller tiles on allocation failure, as decode does. Call
            // get_tile_sizes only when the resolved config enables spatial tiling:
            // with tiling disabled it rejects the caller's tile settings and returns
            // false, which would end the retry before it started. Seed from the frame
            // in that case and let prepare_vae_tiling_retry enable tiling.
            // For a tiled encode last_compute_status() reflects the last tile, not the
            // whole graph, which is what the retry needs: that tile is the one that
            // could not be allocated.
            sd::TilingConfig retry_tiling = tiling_params;
            if (!sd::backend_fit::prepare_vae_tiling_retry(retry_tiling, false, last_compute_status(),
                                                           tile_size_w, tile_size_h, scale_factor)) {
                break;
            }
            int retry_tile_size_w = tile_size_w;
            int retry_tile_size_h = tile_size_h;
            if (retry_tiling.enabled &&
                !get_tile_sizes(retry_tile_size_w, retry_tile_size_h, tile_overlap, retry_tiling, W, H)) {
                break;
            }
            if (retry_tile_size_w == tile_size_w && retry_tile_size_h == tile_size_h) {
                break;
            }
            tiling_params = retry_tiling;
        }

        if (auto_end) {
            runner_end();
        }

        if (output.empty()) {
            LOG_ERROR("vae encode compute failed");
            return {};
        }
        return std::move(output);
    }

    // A decoder can deliver interleaved u8 pixels through packed and leave the float result empty.
    virtual sd::Tensor<float> decode(int n_threads,
                                     const sd::Tensor<float>& x,
                                     sd::TilingConfig tiling_params,
                                     bool decode_video           = false,
                                     bool circular_x             = false,
                                     bool circular_y             = false,
                                     bool silent                 = false,
                                     sd::Tensor<uint8_t>* packed = nullptr) {
        return decode(n_threads, x, tiling_params, decode_video, circular_x, circular_y, silent, true, packed);
    }

    sd::Tensor<float> decode(int n_threads,
                             const sd::Tensor<float>& x,
                             sd::TilingConfig tiling_params,
                             bool decode_video,
                             bool circular_x,
                             bool circular_y,
                             bool silent,
                             bool auto_end,
                             sd::Tensor<uint8_t>* packed = nullptr) {
        tiling_params     = resolve_tiling_params(tiling_params);
        const auto& input = x;
        sd::Tensor<float> output;

        const bool stream_output = tile_decoder == TileDecoder::Streaming && input.dim() == 5 &&
                                   (packed || tiling_params.temporal_tiling);
        if (auto_end && tile_decoder != TileDecoder::None && (tiling_params.enabled || stream_output) &&
            decode_tiled_gpu(n_threads, input, tiling_params, circular_x, circular_y, silent, output, packed) != TileDecodeStatus::Fallback)
            return output;
        if (tiling_params.enabled) {
            const int scale_factor = get_scale_factor();
            int64_t W              = input.shape()[0] * scale_factor;
            int64_t H              = input.shape()[1] * scale_factor;
            float tile_overlap;
            int tile_size_w, tile_size_h;
            if (!get_tile_sizes(tile_size_w, tile_size_h, tile_overlap, tiling_params, input.shape()[0], input.shape()[1])) {
                return {};
            }
            if (!silent) {
                LOG_VERBOSE("VAE decode tile size: %dx%d pixels (%dx%d latent)",
                            tile_size_w * scale_factor, tile_size_h * scale_factor, tile_size_w, tile_size_h);
            }
            output = tiled_compute(
                input,
                n_threads,
                static_cast<int>(W),
                static_cast<int>(H),
                scale_factor,
                tile_size_w,
                tile_size_h,
                tile_overlap,
                circular_x,
                circular_y,
                true,
                tiling_params,
                "vae decode compute failed while processing a tile",
                silent);
        } else {
            output = compute_with_temporal_tiling(n_threads,
                                                  input,
                                                  VAETemporalDirection::DECODE,
                                                  tiling_params);
        }

        if (auto_end) {
            runner_end();
        }

        if (output.empty()) {
            LOG_ERROR("vae decode compute failed");
            return {};
        }
        if (scale_input) {
            scale_tensor_to_0_1(&output);
        }
        return std::move(output);
    }

    virtual sd::Tensor<float> vae_output_to_latents(const sd::Tensor<float>& vae_output,
                                                    std::shared_ptr<RNG> rng,
                                                    VAEPosterior posterior = VAEPosterior::ModelDefault,
                                                    bool use_supplied_rng  = false)      = 0;
    virtual sd::Tensor<float> diffusion_to_vae_latents(const sd::Tensor<float>& latents) = 0;
    virtual sd::Tensor<float> vae_to_diffusion_latents(const sd::Tensor<float>& latents) = 0;
    virtual void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors)         = 0;
    virtual void set_conv2d_scale(float scale) { SD_UNUSED(scale); };
};

struct FakeVAE : public VAE {
    FakeVAE(SDVersion version,
            ggml_backend_t backend,
            std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : VAE(version, backend, "", weight_manager) {}

    int get_encoder_output_channels(int input_channels) override {
        return input_channels;
    }

    sd::Tensor<float> _compute(const int n_threads,
                               const sd::Tensor<float>& z,
                               bool decode_graph) override {
        SD_UNUSED(n_threads);
        SD_UNUSED(decode_graph);
        return z;
    }

    sd::Tensor<float> vae_output_to_latents(const sd::Tensor<float>& vae_output, std::shared_ptr<RNG> rng, VAEPosterior, bool) override {
        SD_UNUSED(rng);
        return vae_output;
    }

    sd::Tensor<float> diffusion_to_vae_latents(const sd::Tensor<float>& latents) override {
        return latents;
    }

    sd::Tensor<float> vae_to_diffusion_latents(const sd::Tensor<float>& latents) override {
        return latents;
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) override {}

    std::string get_desc() override {
        return "fake_vae";
    }
};

#endif  // __SD_MODEL_VAE_VAE_HPP__

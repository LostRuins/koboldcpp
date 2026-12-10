#include "backend_fit.h"
#include "config.h"

#include <algorithm>

#include "core/util.h"

namespace sd::backend_fit {

    bool prepare_vae_decode_retry_tiling(sd::TilingConfig& tiling_params,
                                         bool prefer_temporal_tiling,
                                         ggml_status status,
                                         int latent_tile_size_w,
                                         int latent_tile_size_h,
                                         int scale_factor) {
        // Execution failures can leave the device unusable; tiling only helps with allocation failures.
        if (status != GGML_STATUS_ALLOC_FAILED) {
            return false;
        }
        const char* retry_mode = nullptr;
        if (prefer_temporal_tiling && !tiling_params.temporal_tiling) {
            tiling_params.temporal_tiling = true;
            retry_mode                    = tiling_params.enabled ? "spatial+temporal" : "temporal";
        } else {
            if (latent_tile_size_w <= 0 || latent_tile_size_h <= 0 || scale_factor <= 0) {
                return false;
            }
            auto smaller_tile = [&](int size) {
                return std::min(size, std::max(4, size / 2));
            };
            const int tile_size_w = smaller_tile(latent_tile_size_w);
            const int tile_size_h = smaller_tile(latent_tile_size_h);
            if (tile_size_w == latent_tile_size_w && tile_size_h == latent_tile_size_h) {
                return false;
            }
            tiling_params.enabled     = true;
            tiling_params.rel_size_w  = 0.0f;
            tiling_params.rel_size_h  = 0.0f;
            tiling_params.tile_size_w = tile_size_w * scale_factor;
            tiling_params.tile_size_h = tile_size_h * scale_factor;
            retry_mode                = tiling_params.temporal_tiling ? "spatial+temporal" : "spatial";
            LOG_WARN("Reducing VAE decode tiles from %dx%d to %dx%d image pixels",
                     latent_tile_size_w * scale_factor, latent_tile_size_h * scale_factor,
                     tiling_params.tile_size_w, tiling_params.tile_size_h);
        }

        LOG_WARN("VAE decode ran out of memory; retrying with %s tiling",
                 retry_mode);
        return true;
    }

}  // namespace sd::backend_fit

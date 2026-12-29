#include "backend_fit.h"
#include "config.h"

#include <algorithm>

#include "core/util.h"

namespace sd::backend_fit {

    static int smaller_tile(int size) {
        return std::min(size, std::max(4, size / 2));
    }

    bool can_retry_vae_tiling(const sd::TilingConfig& tiling_params,
                              bool prefer_temporal_tiling,
                              int latent_tile_size_w,
                              int latent_tile_size_h,
                              int scale_factor) {
        if (prefer_temporal_tiling && !tiling_params.temporal_tiling)
            return true;
        return latent_tile_size_w > 0 && latent_tile_size_h > 0 && scale_factor > 0 &&
               (smaller_tile(latent_tile_size_w) < latent_tile_size_w || smaller_tile(latent_tile_size_h) < latent_tile_size_h);
    }

    bool prepare_vae_tiling_retry(sd::TilingConfig& tiling_params,
                                  bool prefer_temporal_tiling,
                                  ggml_status status,
                                  int latent_tile_size_w,
                                  int latent_tile_size_h,
                                  int scale_factor) {
        // Execution failures can leave the device unusable; tiling only helps with allocation failures.
        if (status != GGML_STATUS_ALLOC_FAILED ||
            !can_retry_vae_tiling(tiling_params, prefer_temporal_tiling, latent_tile_size_w, latent_tile_size_h, scale_factor)) {
            return false;
        }
        const char* retry_mode = nullptr;
        if (prefer_temporal_tiling && !tiling_params.temporal_tiling) {
            tiling_params.temporal_tiling = true;
            retry_mode                    = tiling_params.enabled ? "spatial+temporal" : "temporal";
        } else {
            const int tile_size_w     = smaller_tile(latent_tile_size_w);
            const int tile_size_h     = smaller_tile(latent_tile_size_h);
            tiling_params.enabled     = true;
            tiling_params.rel_size_w  = 0.0f;
            tiling_params.rel_size_h  = 0.0f;
            tiling_params.tile_size_w = tile_size_w * scale_factor;
            tiling_params.tile_size_h = tile_size_h * scale_factor;
            retry_mode                = tiling_params.temporal_tiling ? "spatial+temporal" : "spatial";
            LOG_WARN("Reducing VAE tiles from %dx%d to %dx%d image pixels",
                     latent_tile_size_w * scale_factor, latent_tile_size_h * scale_factor,
                     tiling_params.tile_size_w, tiling_params.tile_size_h);
        }

        LOG_WARN("VAE ran out of memory; retrying with %s tiling",
                 retry_mode);
        return true;
    }

}  // namespace sd::backend_fit

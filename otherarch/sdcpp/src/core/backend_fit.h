#ifndef __SD_BACKEND_FIT_H__
#define __SD_BACKEND_FIT_H__

#include "ggml.h"

namespace sd {
    struct TilingConfig;
}

namespace sd::backend_fit {

    bool can_retry_vae_tiling(const sd::TilingConfig& tiling_params,
                              bool prefer_temporal_tiling,
                              int latent_tile_size_w,
                              int latent_tile_size_h,
                              int scale_factor);

    bool prepare_vae_tiling_retry(sd::TilingConfig& tiling_params,
                                  bool prefer_temporal_tiling,
                                  ggml_status status,
                                  int latent_tile_size_w,
                                  int latent_tile_size_h,
                                  int scale_factor);

}  // namespace sd::backend_fit

#endif  // __SD_BACKEND_FIT_H__

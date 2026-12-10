#ifndef __SD_BACKEND_FIT_H__
#define __SD_BACKEND_FIT_H__

#include "ggml.h"

namespace sd {
    struct TilingConfig;
}

namespace sd::backend_fit {

    bool prepare_vae_decode_retry_tiling(sd::TilingConfig& tiling_params,
                                         bool prefer_temporal_tiling,
                                         ggml_status status,
                                         int latent_tile_size_w,
                                         int latent_tile_size_h,
                                         int scale_factor);

}  // namespace sd::backend_fit

#endif  // __SD_BACKEND_FIT_H__

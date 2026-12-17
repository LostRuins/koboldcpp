#ifndef __SD_BACKEND_FIT_H__
#define __SD_BACKEND_FIT_H__

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core/ggml_graph_cut.h"
#include "stable-diffusion.h"

namespace sd {
    struct TilingConfig;
}

namespace sd::backend_fit {

    struct HostMemory {
        int64_t physical_bytes = -1;
        int64_t commit_bytes   = -1;
        int64_t available_bytes() const;
    };

    HostMemory available_host_memory();

    using AvailableVRAM = std::function<size_t(ggml_backend_dev_t, size_t, size_t)>;

    std::string select_default_backend(const sd::ggml_graph_cut::MaxVramAssignment& budgets, const AvailableVRAM& available_vram = {});

    struct DeviceBudget {
        ggml_backend_dev_t device = nullptr;
        std::string name;
        size_t bytes = 0;
    };

    // Identifies the physical GPU; backends exposing the same card share it.
    std::string physical_device_key(ggml_backend_dev_t device);

    // Weight and compute budget of each physical GPU after --max-vram and reclaimable weights.
    // A card exposed by several backends is listed once, preferring CUDA when available.
    std::vector<DeviceBudget> gpu_device_budgets(const sd::ggml_graph_cut::MaxVramAssignment& budgets, const AvailableVRAM& available_vram = {});

    bool prepare_vae_decode_retry_tiling(sd::TilingConfig& tiling_params,
                                         bool prefer_temporal_tiling,
                                         ggml_status status,
                                         int latent_tile_size_w,
                                         int latent_tile_size_h,
                                         int scale_factor);

}  // namespace sd::backend_fit

#endif  // __SD_BACKEND_FIT_H__

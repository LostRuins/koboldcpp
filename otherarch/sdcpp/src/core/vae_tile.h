#ifndef __SD_CORE_VAE_TILE_H__
#define __SD_CORE_VAE_TILE_H__

#include <memory>
#include "ggml-backend.h"
#include "runtime/tile_axis.h"

namespace sd {
    struct VAETileShape {
        int width, height, frames;
        int tile_w, tile_h, tile_frames;
        int scale, decoded_frames;
        int padding, stride, overlap;
        int channels, colors;
        bool normalize;
        int merge_frames, frame_offset, weight_offset;
    };

    struct VAETileLayout : VAETileShape {
        ggml_tensor* tile;
        ggml_tensor* latent;
        ggml_tensor* canvas;
        ggml_tensor* tail;
        ggml_tensor* packed;
        ggml_tensor* weights;
    };

    struct VAETileCache {
        size_t bytes                  = 0;
        virtual ~VAETileCache()       = default;
        virtual void bind(void* base) = 0;
    };

    struct VAETileOps {
        bool (*split)(ggml_backend_t backend, const VAETileLayout& layout, int x, int y, int start);
        bool (*merge)(ggml_backend_t backend, const VAETileLayout& layout, TileSpan x, TileSpan y, const ggml_tensor* output);
        bool (*finish)(ggml_backend_t backend, const VAETileLayout& layout, int frames, bool first, bool last);
        std::unique_ptr<VAETileCache> (*cache)(ggml_backend_t, ggml_context*) = nullptr;
    };
}

namespace sd_cuda {
    extern const sd::VAETileOps vae_tile_ops;
}
namespace sd_hip {
    extern const sd::VAETileOps vae_tile_ops;
}
namespace sd_musa {
    extern const sd::VAETileOps vae_tile_ops;
}
namespace sd_vulkan_vae {
    extern const sd::VAETileOps vae_tile_ops;
}

#endif

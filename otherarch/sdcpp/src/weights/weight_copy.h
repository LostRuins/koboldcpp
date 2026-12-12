#ifndef __SD_WEIGHTS_WEIGHT_COPY_H__
#define __SD_WEIGHTS_WEIGHT_COPY_H__

#include <memory>
#include <utility>
#include <vector>

#include "ggml-backend.h"

namespace sd::weights {
    using BackendBuffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    // Source tensor and the tensor that receives its copy.
    using WeightCopies = std::vector<std::pair<ggml_tensor*, ggml_tensor*>>;

    // Bytes one buffer of buft needs to hold the copies.
    size_t weight_copy_bytes(ggml_backend_buffer_type_t buft, const WeightCopies& copies);
    // Allocates one buffer of buft and copies each source into its destination tensor there.
    BackendBuffer copy_weights(ggml_backend_buffer_type_t buft, ggml_backend_t backend, const WeightCopies& copies, size_t bytes);
}

#endif  // __SD_WEIGHTS_WEIGHT_COPY_H__

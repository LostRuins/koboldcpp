#include "weights/weight_copy.h"

#include <algorithm>

#include "ggml.h"

namespace sd::weights {
    size_t weight_copy_bytes(ggml_backend_buffer_type_t buft, const WeightCopies& copies) {
        const auto alignment = ggml_backend_buft_get_alignment(buft);
        size_t bytes         = 0;
        for (const auto& copy : copies) {
            const auto size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, copy.first), alignment);
            bytes += std::min(size, SIZE_MAX - bytes);
        }
        return bytes;
    }

    BackendBuffer copy_weights(ggml_backend_buffer_type_t buft, ggml_backend_t backend, const WeightCopies& copies, size_t bytes) {
        const auto alignment = ggml_backend_buft_get_alignment(buft);
        BackendBuffer target(ggml_backend_buft_alloc_buffer(buft, bytes), ggml_backend_buffer_free);
        if (!target) {
            return target;
        }
        ggml_backend_buffer_set_usage(target.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto* base    = static_cast<char*>(ggml_backend_buffer_get_base(target.get()));
        size_t offset = 0;
        for (const auto& [source, destination] : copies) {
            *destination        = *source;
            destination->buffer = nullptr;
            destination->data   = nullptr;
            destination->extra  = nullptr;
            if (ggml_backend_tensor_alloc(target.get(), destination, base + offset) != GGML_STATUS_SUCCESS) {
                target.reset();
                return target;
            }
            offset += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, destination), alignment);
        }
        ggml_backend_synchronize(backend);
        for (const auto& [source, destination] : copies) {
            ggml_backend_tensor_copy(source, destination);
        }
        return target;
    }
}

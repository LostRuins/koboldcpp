#ifndef SD_MODEL_IO_BF16_CONVERSION_H
#define SD_MODEL_IO_BF16_CONVERSION_H

#include <algorithm>

#include "tensor_storage.h"

namespace model_io {
    // Keep the FP32 intermediate on the reader's stack, bounded to 4 KiB per worker.
    constexpr size_t bf16_scratch_bytes = 4 * 1024;

    inline bool can_convert_bf16_in_place(const TensorStorage& source, ggml_type destination) {
        return source.type == GGML_TYPE_BF16 && destination == GGML_TYPE_F16 &&
               source.nbytes_to_read() == source.nbytes();
    }

    inline void convert_bf16_to_f16_in_place(void* data, size_t count) {
        static_assert(sizeof(ggml_bf16_t) == sizeof(ggml_fp16_t));
        constexpr size_t chunk = bf16_scratch_bytes / sizeof(float);
        float scratch[chunk];
        for (size_t offset = 0; offset < count; offset += chunk) {
            const size_t n = std::min(chunk, count - offset);
            ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t*>(data) + offset, scratch, n);
            ggml_fp32_to_fp16_row(scratch, static_cast<ggml_fp16_t*>(data) + offset, n);
        }
    }
}  // namespace model_io

#endif

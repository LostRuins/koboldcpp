#ifndef __SD_CORE_MAX_VRAM_H__
#define __SD_CORE_MAX_VRAM_H__

#include <cstddef>
#include <string>
#include <unordered_map>

#include "ggml-backend.h"

namespace sd {
    // Per-backend VRAM budgets from --max-vram: a default and backend-specific values in GiB.
    // Negative values reserve that much free VRAM and use the rest.
    struct MaxVramAssignment {
        float default_gib = 0.f;
        std::unordered_map<std::string, float> backend_gib;
        std::unordered_map<std::string, size_t> resolved_backend_bytes;

        void reset(float fallback_gib);
        bool parse(const std::string& raw_spec, std::string* error);
        bool canonicalize_backend_keys(std::string* error);
        size_t bytes_for_backend(ggml_backend_t backend);
    };

    size_t max_vram_gib_to_bytes(float max_vram);
    float resolve_max_vram_gib(float max_vram, ggml_backend_t backend);
}

#endif  // __SD_CORE_MAX_VRAM_H__

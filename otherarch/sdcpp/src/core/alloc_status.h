#ifndef __SD_CORE_ALLOC_STATUS_H__
#define __SD_CORE_ALLOC_STATUS_H__

#include "ggml-backend.h"

namespace sd {
    enum class AllocStatus {
        Success,
        Failed,
        AllocFailed,
        DeviceAllocFailed,
    };

    AllocStatus backend_alloc_failure(ggml_backend_t backend);
}

#endif  // __SD_CORE_ALLOC_STATUS_H__

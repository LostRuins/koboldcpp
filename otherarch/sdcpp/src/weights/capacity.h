#ifndef __SD_WEIGHTS_CAPACITY_H__
#define __SD_WEIGHTS_CAPACITY_H__

#include <cstdint>
#include <functional>

#include "ggml-backend.h"

namespace sd::weights {
    // Device memory the runtime holds besides weights and can give back: workspaces of idle
    // sessions. Residency counts it in capacity checks and releases it when weights need room.
    class RuntimeMemory {
    public:
        virtual ~RuntimeMemory() = default;
        // Bytes held on the backend by idle sessions other than owner_id.
        virtual size_t idle_workspace_bytes(uintptr_t owner_id, ggml_backend_t backend) const = 0;
        // Releases idle workspaces of other sessions one at a time; stops and returns true once fits() holds.
        virtual bool release_idle_workspaces(uintptr_t owner_id, const std::function<bool()>& fits) = 0;
    };
}

#endif  // __SD_WEIGHTS_CAPACITY_H__

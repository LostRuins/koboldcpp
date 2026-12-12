#ifndef __SD_WEIGHTS_CAPACITY_H__
#define __SD_WEIGHTS_CAPACITY_H__

#include <string>
#include <vector>

#include "device_residency_manager.h"

namespace sd::weights {
    // Device memory the residency layer needs before it allocates weight copies. The runtime
    // implements it: it sums weights, workspaces and buffer pools, and executes the residency
    // layer's reclaim plan to make room. The residency layer never calls the runtime otherwise.
    class CapacityProvider {
    public:
        virtual ~CapacityProvider() = default;
        // required: weights the allocation is for; protected_params stay through the reclaim.
        virtual AllocStatus reserve(const DeviceMemoryRequest& request,
                             const std::vector<ggml_tensor*>& required_params,
                             const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                             const std::vector<ggml_tensor*>& protected_params,
                             std::string* device_memory_error) = 0;
    };
}

#endif  // __SD_WEIGHTS_CAPACITY_H__

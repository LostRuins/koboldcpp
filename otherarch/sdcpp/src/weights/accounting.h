#ifndef __SD_WEIGHTS_ACCOUNTING_H__
#define __SD_WEIGHTS_ACCOUNTING_H__

#include <cstddef>
#include <vector>

#include "weights/device_residency_manager.h"

namespace sd::weights {
    // Memory of one device as a capacity query sees it.
    struct DeviceSnapshot {
        ggml_backend_t backend    = nullptr;
        ggml_backend_dev_t device = nullptr;
        size_t weights_resident   = 0;
        size_t other_runtime      = 0;
        // Net bytes the reclaim plan frees on this device.
        size_t reclaimable = 0;
        // Budget limit; 0 means none.
        size_t limit = 0;
        // The backend reports the bytes its idle buffer pool retains.
        bool pool_accounted = false;
        size_t free_bytes   = 0;
        size_t total_bytes  = 0;
        size_t pool_bytes   = 0;
        // Device memory after returning the pool, for queries that count it as reclaimable.
        size_t free_without_pool  = 0;
        size_t total_without_pool = 0;
        // Vulkan subtracts its heap budget and can report more free memory than exists.
        bool vulkan     = false;
        bool integrated = false;
    };

    struct CapacityDemand {
        // Bytes of the request's weights that are not on the device yet.
        size_t missing_weights   = 0;
        size_t pending_runtime   = 0;
        size_t resident_runtime  = 0;
        size_t reused_allocation = 0;
        // Backend scratch buffers and pipelines are not included in graph measurements.
        size_t safety_margin = 0;
        // Counts the reclaim plan and the idle pool as free.
        bool reclaim = false;
    };

    // The capacity of the devices for the demand. Pure: the same snapshot gives the same answer.
    DeviceMemoryCapacity evaluate_capacity(const CapacityDemand& demand, const std::vector<DeviceSnapshot>& devices);
}

#endif  // __SD_WEIGHTS_ACCOUNTING_H__

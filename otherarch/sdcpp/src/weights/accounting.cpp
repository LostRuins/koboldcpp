#include "weights/accounting.h"

#include <algorithm>

namespace sd::weights {
    DeviceMemoryCapacity evaluate_capacity(const CapacityDemand& demand, const std::vector<DeviceSnapshot>& devices) {
        auto add = [](size_t a, size_t b) { return b > SIZE_MAX - a ? SIZE_MAX : a + b; };
        DeviceMemoryCapacity result;
        result.devices.reserve(devices.size());
        result.pools.reserve(devices.size());
        const size_t pending    = add(demand.pending_runtime, demand.missing_weights);
        const size_t allocation = pending - std::min(pending, demand.reused_allocation);
        // WDDM can report zero free memory even after all buffers for the graph have been allocated.
        result.required_device_bytes = allocation == 0 ? 0 : add(allocation, demand.safety_margin);
        result.required_budget_bytes = add(add(demand.resident_runtime, demand.pending_runtime), demand.missing_weights);
        for (const auto& device : devices) {
            auto& headroom   = result.devices.emplace_back();
            headroom.backend = device.backend;
            const size_t reclaimable = demand.reclaim ? std::min(device.reclaimable, device.weights_resident) : 0;
            const size_t resident    = add(device.weights_resident - reclaimable, device.other_runtime);
            result.pools.push_back({device.device, device.backend, device.pool_accounted, device.free_bytes, device.total_bytes,
                                    device.pool_bytes, device.limit, resident});
            size_t free_bytes  = device.free_bytes;
            size_t total_bytes = device.total_bytes;
            size_t pool_bytes  = device.pool_bytes;
            if (demand.reclaim && pool_bytes > 0) {
                free_bytes  = device.free_without_pool;
                total_bytes = device.total_without_pool;
                pool_bytes  = 0;
            }
            const size_t committed = add(resident, pool_bytes);
            if (device.limit > 0) {
                result.requires_reclamation |= committed > device.limit;
                headroom.overcommitted        = committed > device.limit ? committed - device.limit : 0;
                headroom.available_budget     = device.limit - std::min(device.limit, committed);
                result.overcommitted_bytes    = std::max(result.overcommitted_bytes, headroom.overcommitted);
                result.available_budget_bytes = std::min(result.available_budget_bytes, headroom.available_budget);
            }
            if (free_bytes == 0 && total_bytes == 0)
                continue;
            if (total_bytes > 0 && free_bytes > total_bytes && device.vulkan) {
                if (!device.integrated) {
                    result.available_device_bytes = 0;
                    headroom.available_device     = 0;
                    continue;
                }
                // Integrated GPUs fall back to tracked residency, after a reclaim confirms it.
                free_bytes                   = total_bytes;
                result.wrapped_device_report = true;
            }
            free_bytes = add(free_bytes, reclaimable);
            if (total_bytes > 0) {
                const size_t used = add(committed, add(demand.resident_runtime, demand.reused_allocation));
                free_bytes        = std::min(free_bytes, used < total_bytes ? total_bytes - used : 0);
            }
            result.available_device_bytes = std::min(result.available_device_bytes, free_bytes);
            headroom.available_device     = free_bytes;
        }
        return result;
    }
}

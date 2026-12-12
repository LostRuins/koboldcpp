#ifndef __DEVICE_RESIDENCY_MANAGER_H__
#define __DEVICE_RESIDENCY_MANAGER_H__

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/alloc_status.h"
#include "ggml-backend.h"

struct ggml_tensor;

namespace sd {
    class ExecutionEngine;
}
namespace sd::weights {
    class CapacityProvider;
}

enum class WeightPrefetchResult {
    Scheduled,
    ScheduledAfterCompute,
    Unsupported,
};

struct WeightResidencyInfo {
    std::vector<ggml_tensor*> upload_params;
    std::vector<ggml_tensor*> file_params;
    std::vector<ggml_tensor*> file_upload_params;
    size_t upload_bytes                                    = 0;
    bool async_file_upload                                 = false;
    ggml_backend_buffer_type_t single_prefetch_buffer_type = nullptr;
};

struct PrefetchBuffer {
    ggml_backend_buffer_type_t type = nullptr;
    size_t bytes                    = 0;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
};

struct DeviceMemoryRequest {
    ggml_backend_t compute_backend  = nullptr;
    uintptr_t owner_id              = 0;
    size_t pending_allocation_bytes = 0;
    size_t runtime_resident_bytes   = 0;
    size_t max_backend_bytes        = 0;
    // Exact-size buffer already checked out of the pool for this request.
    size_t reused_buffer_bytes      = 0;
    PrefetchBuffer* prefetch_buffer = nullptr;
    // The caller has another fallback; a failure is not reported.
    bool quiet = false;
    // The caller retries a failure with less work: it is still reported, but not logged as a warning.
    bool recoverable = false;
    // Making room for a demotion releases victims instead of copying them further.
    bool release_only = false;
    // Protected weights a reclaim may release because the caller loads them again; not counted as missing.
    const std::vector<ggml_tensor*>* reloadable_params = nullptr;

    // Runtime buffers only; the manager accounts for weights separately.
    size_t runtime_peak_bytes() const {
        return pending_allocation_bytes > SIZE_MAX - runtime_resident_bytes
                   ? SIZE_MAX
                   : runtime_resident_bytes + pending_allocation_bytes;
    }
};

// Idle buffer pool of one device as a capacity check saw it.
struct BufferPoolState {
    ggml_backend_dev_t device = nullptr;
    ggml_backend_t backend    = nullptr;
    // The backend reports the bytes its pool retains.
    bool accounted      = false;
    size_t free_bytes   = 0;
    size_t total_bytes  = 0;
    size_t cached_bytes = 0;
    // Budget limit; 0 means none.
    size_t limit = 0;
    // Weights and other runtime allocations counted against the limit.
    size_t resident = 0;
};

// Headroom of one device; a request fits when every participating device fits.
struct DeviceHeadroom {
    ggml_backend_t backend  = nullptr;
    size_t available_device = SIZE_MAX;
    size_t available_budget = SIZE_MAX;
    size_t overcommitted    = 0;
};

struct DeviceMemoryCapacity {
    size_t required_device_bytes  = 0;
    size_t required_budget_bytes  = 0;
    size_t available_device_bytes = SIZE_MAX;
    size_t available_budget_bytes = SIZE_MAX;
    bool requires_reclamation     = false;
    // Bytes committed above the budget limit; requires_reclamation while nonzero.
    size_t overcommitted_bytes = 0;
    bool valid                 = true;
    bool wrapped_device_report = false;
    std::vector<BufferPoolState> pools;
    std::vector<DeviceHeadroom> devices;

    // Counts runtime memory the caller can release on one device, e.g. idle workspaces of other
    // sessions, then recomputes the totals from every device.
    void add_reclaimable(ggml_backend_t backend, size_t bytes) {
        auto add = [](size_t a, size_t b) { return b > SIZE_MAX - a ? SIZE_MAX : a + b; };
        for (auto& device : devices) {
            if (device.backend != backend)
                continue;
            const size_t covered = bytes < device.overcommitted ? bytes : device.overcommitted;
            if (device.available_device != SIZE_MAX)
                device.available_device = add(device.available_device, bytes);
            if (device.available_budget != SIZE_MAX)
                device.available_budget = add(device.available_budget, bytes - covered);
            device.overcommitted -= covered;
        }
        available_device_bytes = available_budget_bytes = SIZE_MAX;
        overcommitted_bytes                             = 0;
        for (const auto& device : devices) {
            available_device_bytes = available_device_bytes < device.available_device ? available_device_bytes : device.available_device;
            available_budget_bytes = available_budget_bytes < device.available_budget ? available_budget_bytes : device.available_budget;
            overcommitted_bytes    = overcommitted_bytes > device.overcommitted ? overcommitted_bytes : device.overcommitted;
        }
        requires_reclamation = overcommitted_bytes != 0;
    }

    bool fits_budget() const {
        return valid && !requires_reclamation && required_budget_bytes <= available_budget_bytes;
    }

    bool fits(bool after_reclamation = false) const {
        return fits_budget() &&
               (after_reclamation || !wrapped_device_report) &&
               required_device_bytes <= available_device_bytes;
    }
};

enum class DeviceMemoryCheck {
    Inspect,
    Reclaimable,
};

enum class ReclaimAction {
    // Free a copy that has another copy or the model file below it.
    Drop,
    // Copy to the next residency location, then free; releases when no location has room.
    Move,
    // Free the only copy above the model file.
    Release,
};

// One reclaim action. Capacity checks and execution use the same actions.
struct WeightResidencyBlock {
    ggml_backend_buffer_t buffer = nullptr;
    ggml_backend_t backend       = nullptr;
    std::vector<ggml_tensor*> tensors;
    size_t bytes         = 0;
    ReclaimAction action = ReclaimAction::Drop;
    // Weights of the current request that must load again after this action.
    size_t restage_bytes = 0;

    size_t net_bytes() const { return bytes - (restage_bytes < bytes ? restage_bytes : bytes); }
};

struct DeviceResidencyManager {
private:
    std::shared_ptr<sd::ExecutionEngine> execution_engine_;

public:
    virtual ~DeviceResidencyManager() = default;

    virtual std::shared_ptr<sd::ExecutionEngine> execution_engine();
    // Where weight allocations reserve device memory: the runtime that owns this manager.
    sd::weights::CapacityProvider& capacity_provider();

    virtual bool segmented_compute_enabled() const = 0;
    virtual bool prefetch_enabled() const          = 0;
    virtual size_t context_vram_limit(ggml_backend_t) const { return 0; }
    // The scheduler may abort on host OOM. Buffer allocations can report failure.
    virtual bool ensure_host_memory(size_t, const std::vector<ggml_tensor*>&, size_t = 0, bool = false) { return true; }
    virtual void register_runtime_owner(uintptr_t owner_id) = 0;
    virtual void remove_runtime_owner(uintptr_t owner_id)   = 0;
    // Capacity requests select their backend's weights; protection spans all backends.
    virtual bool fits_compute_backend_capacity(const DeviceMemoryRequest& request,
                                               const std::vector<ggml_tensor*>& required_params,
                                               DeviceMemoryCheck check) const = 0;
    virtual bool assign_compute_backend(const std::vector<ggml_tensor*>& tensors,
                                        ggml_backend_t compute_backend)       = 0;
    virtual ggml_tensor* resolve_param_tensor(ggml_tensor* tensor) const { return nullptr; }
    bool prepare_params(const std::vector<ggml_tensor*>& tensors, uintptr_t prefetch_owner = 0) {
        return prepare_params_status(tensors, prefetch_owner) == sd::AllocStatus::Success;
    }
    virtual sd::AllocStatus prepare_params_status(const std::vector<ggml_tensor*>& tensors, uintptr_t prefetch_owner = 0) = 0;
    virtual void release_compute_backend_params(const std::vector<ggml_tensor*>& tensors)                                 = 0;
    // Drops compute copies of weights whose params location is not the compute device.
    virtual void evict_compute_backend_params(const std::vector<ggml_tensor*>& tensors) = 0;
    virtual WeightResidencyInfo inspect_compute_backend_params(
        const std::vector<ggml_tensor*>& tensors) const          = 0;
    virtual void update_runtime_residency(uintptr_t owner_id,
                                          ggml_backend_t compute_backend,
                                          size_t resident_bytes) = 0;
    bool ensure_compute_backend_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& required_params,
        const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
        const std::vector<ggml_tensor*>& protected_params,
        std::string* device_memory_error = nullptr) {
        return reserve_compute_backend_capacity(request, required_params, preferred_eviction_order, protected_params,
                                                device_memory_error) == sd::AllocStatus::Success;
    }
    virtual sd::AllocStatus reserve_compute_backend_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& required_params,
        const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
        const std::vector<ggml_tensor*>& protected_params,
        std::string* device_memory_error = nullptr) = 0;
    virtual DeviceMemoryCapacity inspect_compute_backend_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& params,
        DeviceMemoryCheck check = DeviceMemoryCheck::Inspect,
        bool log_details        = false) const {
        DeviceMemoryCapacity result;
        result.valid = false;
        return result;
    }
    // Reclaim actions for the request in execution order.
    virtual std::vector<WeightResidencyBlock> plan_reclaim(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& required_params,
        const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
        const std::vector<ggml_tensor*>& protected_params) const { return {}; }
    // protected_params: weights of the request the action makes room for; nested reclaim keeps them.
    virtual bool evict_compute_backend_block(const WeightResidencyBlock& block, PrefetchBuffer* prefetch_buffer = nullptr, const std::vector<ggml_tensor*>* protected_params = nullptr) { return false; }
    virtual WeightPrefetchResult prepare_prefetch_params(
        uintptr_t owner_id,
        const WeightResidencyInfo& info,
        PrefetchBuffer* prefetch_buffer) = 0;
    virtual void submit_prefetched_params(uintptr_t owner_id) {}
    virtual void activate_prefetched_params(uintptr_t owner_id) = 0;
    virtual void clear_prefetched_params(uintptr_t owner_id)    = 0;
};

// Transitional alias for model constructors that have not yet adopted the
// residency-oriented name. It does not introduce a second implementation.
using RunnerWeightManager = DeviceResidencyManager;

#endif  // __DEVICE_RESIDENCY_MANAGER_H__

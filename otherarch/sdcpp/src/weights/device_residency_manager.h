#ifndef __SD_WEIGHTS_DEVICE_RESIDENCY_MANAGER_H__
#define __SD_WEIGHTS_DEVICE_RESIDENCY_MANAGER_H__

#include <cstdint>
#include <memory>
#include <vector>

#include "core/alloc_status.h"
#include "core/option_types.h"
#include "ggml-backend.h"

struct ggml_tensor;

namespace sd {
    class ExecutionEngine;
}
namespace sd::weights {
    class Residency;
}

struct PrefetchBuffer {
    ggml_backend_buffer_type_t type = nullptr;
    size_t bytes                    = 0;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
    std::shared_ptr<ggml_backend_event> last_use;

    ~PrefetchBuffer() {
        if (buffer && last_use)
            ggml_backend_event_synchronize(last_use.get());
    }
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
    // Report a failure without logging a warning.
    bool recoverable = false;
    // A smaller retry is available before execution writes any results.
    bool can_retry_with_less_work = false;
    // Making room for a demotion releases victims instead of copying them further.
    bool release_only = false;
    // Protected weights a reclaim may release because the caller loads them again; not counted as missing.
    const std::vector<ggml_tensor*>* reloadable_params = nullptr;
    // A dry-run layer split supplies only the weights planned for this backend.
    bool planned_placement = false;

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

// What a runner holds: its own execution policy, plus the residency and execution engine it
// shares with every other runner of the same model manager.
struct DeviceResidencyManager {
private:
    std::shared_ptr<sd::ExecutionEngine> execution_engine_;

public:
    virtual ~DeviceResidencyManager() = default;

    // Created on first use; residency counts and releases its idle workspaces.
    virtual std::shared_ptr<sd::ExecutionEngine> execution_engine();
    virtual sd::weights::Residency& residency() = 0;

    virtual enum sd_segmented_compute_t segmented_compute_mode() const { return SD_SEGMENTED_COMPUTE_AUTO; }
    virtual bool prefetch_enabled() const          = 0;
    virtual size_t context_vram_limit(ggml_backend_t) const { return 0; }
};

// Transitional alias for model constructors that have not yet adopted the
// residency-oriented name. It does not introduce a second implementation.
using RunnerWeightManager = DeviceResidencyManager;

#endif  // __SD_WEIGHTS_DEVICE_RESIDENCY_MANAGER_H__

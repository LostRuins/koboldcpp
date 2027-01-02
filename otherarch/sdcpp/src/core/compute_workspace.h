#ifndef __SD_CORE_COMPUTE_WORKSPACE_H__
#define __SD_CORE_COMPUTE_WORKSPACE_H__

#include <array>
#include <functional>
#include <memory>
#include <vector>

#include "core/alloc_status.h"
#include "core/ggml_compat.h"

namespace sd {
    using CheckHostMemory = std::function<bool(size_t bytes, bool require_available)>;

    struct BackendBufferSize {
        ggml_backend_t backend = nullptr;
        size_t bytes           = 0;
        size_t scratch_bytes   = 0;
    };

    struct MeasurementGraph;

    class ComputeWorkspace {
        ggml_backend_t backend_;
        std::vector<ggml_backend_t> extra_backends_;
        ggml_backend_t cpu_backend_     = nullptr;
        ggml_backend_sched_t scheduler_ = nullptr;
        size_t scheduler_capacity_      = 0;
        bool active_                    = false;
        std::vector<size_t> peak_scheduler_bytes_;
        struct CachedMeasurement {
            std::vector<uint8_t> key;
            std::vector<BackendBufferSize> buffers;
        };
        std::array<CachedMeasurement, 2> measurement_cache_;
        struct MeasurementScheduler;
        std::unique_ptr<MeasurementScheduler> measurement_;
        std::unique_ptr<MeasurementGraph> reservation_;

        ggml_backend_sched_t make_scheduler(size_t graph_size, const CheckHostMemory& ensure_host_memory);
        bool release_scheduler();

    public:
        struct Measurement {
            std::vector<BackendBufferSize> buffers;
        };
        using AssignNodes = std::function<void(ggml_backend_sched_t, ggml_cgraph*)>;

        explicit ComputeWorkspace(ggml_backend_t backend);
        ~ComputeWorkspace();
        ComputeWorkspace(const ComputeWorkspace&)            = delete;
        ComputeWorkspace& operator=(const ComputeWorkspace&) = delete;

        void set_extra_backends(const std::vector<ggml_backend_t>& backends);
        bool prepare(const Measurement& measurement);
        bool release_excess(const Measurement& measurement);
        AllocStatus allocate(ggml_cgraph* graph, const Measurement& measurement, const AssignNodes& assign_nodes, const CheckHostMemory& ensure_host_memory = {});
        Measurement measure(
            ggml_cgraph* graph,
            const std::function<ggml_backend_t(const ggml_tensor*)>& external_backend,
            const AssignNodes& assign_nodes,
            bool cache_measurement,
            bool reuse_scheduler,
            const CheckHostMemory& ensure_host_memory,
            bool plan_workspace = false);
        size_t planned_bytes() const;
        void synchronize() const;
#ifndef SD_USE_UPSTREAM_GGML
        ggml_backend_submission_t defer_segment();
#endif
        bool segment_end() noexcept;
        bool release();
        bool active() const { return active_; }
        ggml_backend_sched_t scheduler() const { return scheduler_; }
        ggml_backend_t cpu_backend() const { return cpu_backend_; }
        size_t bytes(ggml_backend_t backend) const;
    };
}

#endif  // __SD_CORE_COMPUTE_WORKSPACE_H__

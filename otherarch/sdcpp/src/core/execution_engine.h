#ifndef __SD_CORE_EXECUTION_ENGINE_H__
#define __SD_CORE_EXECUTION_ENGINE_H__

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/compute_workspace.h"
#include "core/ggml_graph_cut.h"
#include "core/runner_cache.h"
#include "core/tensor.hpp"
#include "weights/capacity.h"
#include "weights/device_residency_manager.h"

namespace sd {
    class DryRun;

    struct ComputeTask {
        std::string description;
        ggml_cgraph* graph  = nullptr;
        ggml_tensor* output = nullptr;
        std::vector<ggml_tensor*> weights;
        std::map<ggml_tensor*, const void*> inputs;
        std::vector<std::pair<ggml_tensor*, std::string>> debug_tensors;
        int n_threads  = 1;
        bool no_return = false;
        // The caller retries capacity failures with less work, so they are not logged as errors.
        bool capacity_failure_recoverable = false;
        std::function<bool()> read_outputs;
    };

    struct ComputeResult {
        ggml_status status = GGML_STATUS_FAILED;
        Tensor<float> output;
        std::string device_memory_error;
        AllocStatus failure = AllocStatus::Failed;
    };

    class ExecutionSession {
        friend class ExecutionEngine;
        friend class GraphExecution;

        ggml_backend_t backend_;
        std::weak_ptr<DeviceResidencyManager> residency_manager_;
        RunnerCache cache_;
        GraphCutTensorCache cut_cache_;
        ComputeWorkspace workspace_;
        std::unordered_set<ggml_tensor*> params_;
        std::vector<ggml_backend_t> extra_backends_;
        size_t max_backend_bytes_ = 0;
        bool layer_split_enabled_ = false;
        std::vector<size_t> backend_limits_;
        ggml_graph_cut::PlanCache plan_cache_;
        std::unordered_map<const ggml_tensor*, ggml_backend_t> weight_assignments_;
        std::unordered_map<const ggml_tensor*, ggml_backend_t> node_assignments_;
        bool primary_notice_logged_ = false;
        std::map<ggml_backend_t, size_t> logged_compute_bytes_;
        size_t logged_segment_count_                   = 0;
        bool started_                                  = false;
        bool executing_                                = false;
        enum sd_segmented_compute_t segmented_compute_ = SD_SEGMENTED_COMPUTE_AUTO;
        bool prefetch_enabled_                         = false;
        uint64_t dry_run_id_                           = 0;
        struct DryRunSegment {
            std::vector<BackendBufferSize> buffers;
            std::vector<ggml_tensor*> params;
            // Cut outputs alive during the segment plus runner cache outputs it stages.
            size_t cache_bytes = 0;
        };
        struct DryRunSegments {
            std::vector<uint64_t> layout;
            std::vector<std::pair<int, std::string>> cut_markers;
            std::vector<ggml_tensor*> leaves;
            std::vector<DryRunSegment> segments;
        } dry_run_segments_;

        size_t resident_bytes(ggml_backend_t backend) const;
        uintptr_t owner_id() const { return reinterpret_cast<uintptr_t>(this); }

    public:
        ExecutionSession(ggml_backend_t backend, const std::shared_ptr<DeviceResidencyManager>& manager);
        ExecutionSession(const ExecutionSession&)            = delete;
        ExecutionSession& operator=(const ExecutionSession&) = delete;

        RunnerCache& cache() { return cache_; }
        bool started() const;
        void end_dry_run();
        bool can_segment_graph() const { return segmented_compute_ != SD_SEGMENTED_COMPUTE_OFF && extra_backends_.empty(); }
        bool segmented_compute_forced() const { return segmented_compute_ == SD_SEGMENTED_COMPUTE_ON; }
        size_t compute_bytes() const { return workspace_.bytes(backend_); }
        size_t max_backend_bytes() const { return max_backend_bytes_; }
        void clear_plan_cache() { plan_cache_.graph_cut_plans.clear(); }
        void set_max_backend_bytes(size_t bytes) { max_backend_bytes_ = bytes; }
        void set_layer_split_enabled(bool enabled);
        void set_backend_limits(const std::vector<size_t>& limits);
        void set_runtime_backends(const std::vector<ggml_backend_t>& backends);
    };

    class ExecutionEngine final : public weights::RuntimeMemory {
        friend class GraphExecution;

        std::map<uintptr_t, std::unique_ptr<ExecutionSession>> sessions_;

        void sync_residency(ExecutionSession& session);

    public:
        ExecutionEngine() = default;
        ~ExecutionEngine();
        ExecutionSession& create_session(ggml_backend_t backend, const std::shared_ptr<DeviceResidencyManager>& manager);
        void release_session(ExecutionSession& session);
        bool start(ExecutionSession& session);
        void end(ExecutionSession& session);
        void clear_cache(ExecutionSession& session);
        void discard_graph(ExecutionSession& session);
        // Graphs, input data and output callbacks remain borrowed until execute returns.
        ComputeResult execute(ExecutionSession& session, const ComputeTask& task);
        // Builds the plan and measures the graph without loading weights or allocating buffers.
        // Capacity failures are reported for callers that retry with less work.
        ComputeResult dry_run(ExecutionSession& session, const ComputeTask& task, DryRun& recorder);

        size_t idle_workspace_bytes(uintptr_t owner_id, ggml_backend_t backend) const override;
        bool release_idle_workspaces(uintptr_t owner_id, const std::function<bool()>& fits) override;
    };
}

#endif  // __SD_CORE_EXECUTION_ENGINE_H__

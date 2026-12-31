#ifndef __SD_CORE_SEGMENT_WEIGHT_PIPELINE_H__
#define __SD_CORE_SEGMENT_WEIGHT_PIPELINE_H__

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "weights/device_residency_manager.h"
#include "weights/prefetcher.h"

struct ggml_cgraph;
struct ggml_tensor;

namespace sd::ggml_graph_cut {
    struct Plan;
}

namespace sd {
    // Adapts a graph-cut plan to weight residency: extracts each segment's weights from the graph,
    // and drives preparation, release and prefetch of them around segment execution.
    class SegmentWeightPipeline {
    private:
        std::weak_ptr<DeviceResidencyManager> residency_manager_;
        ggml_backend_t compute_backend_ = nullptr;
        uintptr_t owner_id_             = 0;
        std::vector<std::vector<ggml_tensor*>> segment_params_;
        std::vector<ggml_tensor*> pinned_params_;
        bool enabled_ = true;

    public:
        SegmentWeightPipeline(
            const std::shared_ptr<DeviceResidencyManager>& residency_manager,
            ggml_backend_t compute_backend,
            uintptr_t owner_id,
            ggml_cgraph* graph,
            const ggml_graph_cut::Plan& plan,
            const std::unordered_set<const ggml_tensor*>& params,
            bool enabled = true);
        SegmentWeightPipeline(const SegmentWeightPipeline&)            = delete;
        SegmentWeightPipeline& operator=(const SegmentWeightPipeline&) = delete;
        ~SegmentWeightPipeline();

        const std::vector<ggml_tensor*>& params(size_t index) const { return segment_params_[index]; }
        size_t ready_prefix(size_t prepared) const;
        AllocStatus ensure_segment_capacity(size_t segment_index,
                                            const std::vector<DeviceMemoryRequest>& requests,
                                            std::string* device_memory_error);
        AllocStatus segment_start(size_t segment_index, const std::function<AllocStatus()>& ensure_capacity, bool prefetch_upload = false);
        void segment_end();
        std::vector<ggml_tensor*> take_leases() {
            std::vector<ggml_tensor*> leases;
            leases.swap(pinned_params_);
            return leases;
        }
        // Prefetch is best effort; segment_start falls back to synchronous loading.
        void enqueue_ahead(size_t segment_index, const DeviceMemoryRequest& request);
        void submit_queued(weights::UploadPhase phase);
    };
}

#endif  // __SD_CORE_SEGMENT_WEIGHT_PIPELINE_H__

#include "core/segment_weight_pipeline.h"

#include <algorithm>
#include <iterator>

#include "core/ggml_graph_cut.h"
#include "core/util.h"
#include "weights/residency.h"

namespace sd {
    static ggml_tensor* canonical_param(
        ggml_tensor* tensor,
        const std::unordered_set<const ggml_tensor*>& params) {
        for (ggml_tensor* current = tensor; current != nullptr; current = current->view_src) {
            if (params.find(current) != params.end()) {
                return current;
            }
        }
        return nullptr;
    }

    SegmentWeightPipeline::SegmentWeightPipeline(
        const std::shared_ptr<DeviceResidencyManager>& residency_manager,
        ggml_backend_t compute_backend,
        uintptr_t owner_id,
        ggml_cgraph* graph,
        const ggml_graph_cut::Plan& plan,
        const std::unordered_set<const ggml_tensor*>& params,
        bool enabled)
        : residency_manager_(residency_manager),
          compute_backend_(compute_backend),
          owner_id_(owner_id),
          enabled_(enabled && residency_manager != nullptr) {
        segment_params_.resize(plan.segments.size());
        for (size_t segment_index = 0; segment_index < plan.segments.size(); ++segment_index) {
            std::unordered_set<ggml_tensor*> seen;
            for (ggml_tensor* tensor :
                 ggml_graph_cut::param_tensors(graph, plan.segments[segment_index])) {
                ggml_tensor* param = canonical_param(tensor, params);
                if (param != nullptr && seen.insert(param).second) {
                    segment_params_[segment_index].push_back(param);
                }
            }
        }
    }

    SegmentWeightPipeline::~SegmentWeightPipeline() {
        segment_end();
        if (auto manager = residency_manager_.lock())
            manager->residency().prefetch().finish(owner_id_);
    }

    size_t SegmentWeightPipeline::ready_prefix(size_t prepared) const {
        auto manager = residency_manager_.lock();
        while (prepared < segment_params_.size()) {
            const auto& params = segment_params_[prepared];
            if (!params.empty() && (!manager || !manager->residency().weights_ready(params)))
                break;
            ++prepared;
        }
        return prepared;
    }

    AllocStatus SegmentWeightPipeline::ensure_segment_capacity(
        size_t segment_index,
        const std::vector<DeviceMemoryRequest>& requests,
        std::string* device_memory_error) {
        if (segment_index >= segment_params_.size()) {
            return AllocStatus::Failed;
        }
        auto manager = residency_manager_.lock();
        if (manager == nullptr) {
            return segment_params_[segment_index].empty() ? AllocStatus::Success : AllocStatus::Failed;
        }
        const auto& params        = segment_params_[segment_index];
        const auto eviction_order = weights::SegmentPrefetch::eviction_order(segment_params_);
        for (const auto& request : requests) {
            const auto status = manager->residency().reserve_compute_backend_capacity(request, params, eviction_order, params, device_memory_error);
            if (status != AllocStatus::Success) {
                return status;
            }
        }
        return AllocStatus::Success;
    }

    AllocStatus SegmentWeightPipeline::segment_start(size_t segment_index, const std::function<AllocStatus()>& ensure_capacity, bool prefetch_upload) {
        GGML_ASSERT(pinned_params_.empty());
        auto manager = residency_manager_.lock();
        auto* loader = manager ? &manager->residency().prefetch() : nullptr;
        if (loader)
            loader->enter(owner_id_, segment_index, prefetch_upload ? compute_backend_ : nullptr);
        struct ActiveSegment {
            weights::SegmentPrefetch* loader;
            uintptr_t owner;
            ~ActiveSegment() {
                if (loader)
                    loader->leave(owner);
            }
        } active{loader, owner_id_};
        const auto capacity = ensure_capacity();
        if (capacity != AllocStatus::Success) {
            return capacity;
        }
        if (manager == nullptr) {
            return segment_params_[segment_index].empty() ? AllocStatus::Success : AllocStatus::Failed;
        }
        const auto status = manager->residency().prepare(segment_params_[segment_index], prefetch_upload);
        if (status == AllocStatus::Success) {
            pinned_params_ = segment_params_[segment_index];
        }
        return status;
    }

    void SegmentWeightPipeline::segment_end() {
        if (auto manager = residency_manager_.lock()) {
            manager->residency().release(pinned_params_);
        }
        pinned_params_.clear();
    }

    void SegmentWeightPipeline::enqueue_ahead(size_t segment_index, const DeviceMemoryRequest& request) {
        auto manager = residency_manager_.lock();
        if (!enabled_ || !manager)
            return;
        auto memory            = request;
        memory.compute_backend = compute_backend_;
        memory.owner_id        = owner_id_;
        manager->residency().prefetch().schedule(owner_id_, segment_index, segment_params_, memory);
    }

    void SegmentWeightPipeline::submit_queued(weights::UploadPhase phase) {
        if (auto manager = residency_manager_.lock())
            manager->residency().prefetch().submit(owner_id_, phase);
    }
}

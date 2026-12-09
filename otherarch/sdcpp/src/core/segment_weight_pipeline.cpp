#include "core/segment_weight_pipeline.h"

#include <utility>

#include "core/ggml_graph_cut.h"
#include "device_residency_manager.h"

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
        clear();
    }

    size_t SegmentWeightPipeline::next_parameter_segment(size_t segment_index) const {
        for (size_t next = segment_index + 1; next < segment_params_.size(); ++next) {
            if (!segment_params_[next].empty()) {
                return next;
            }
        }
        return SIZE_MAX;
    }

    std::vector<std::vector<ggml_tensor*>> SegmentWeightPipeline::preferred_eviction_order() const {
        return {segment_params_.rbegin(), segment_params_.rend()};
    }

    void SegmentWeightPipeline::activate(size_t segment_index) {
        if (queued_segment_ != segment_index) {
            return;
        }
        if (auto manager = residency_manager_.lock()) {
            manager->activate_prefetched_params(owner_id_);
        }
        queued_params_.clear();
        queued_segment_ = SIZE_MAX;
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
        std::vector<ggml_tensor*> protected_params = segment_params_[segment_index];
        protected_params.insert(protected_params.end(), queued_params_.begin(), queued_params_.end());
        for (const auto& request : requests) {
            const auto status = manager->reserve_compute_backend_capacity(request, segment_params_[segment_index],
                                                                          preferred_eviction_order(), protected_params, device_memory_error);
            if (status != AllocStatus::Success) {
                return status;
            }
        }
        return AllocStatus::Success;
    }

    AllocStatus SegmentWeightPipeline::segment_start(size_t segment_index, const std::function<AllocStatus()>& ensure_capacity) {
        GGML_ASSERT(pinned_params_.empty());
        const bool prefetched = queued_segment_ == segment_index;
        activate(segment_index);
        const auto capacity = ensure_capacity();
        if (capacity != AllocStatus::Success) {
            return capacity;
        }
        auto manager = residency_manager_.lock();
        if (manager == nullptr) {
            return segment_params_[segment_index].empty() ? AllocStatus::Success : AllocStatus::Failed;
        }
        const auto status = manager->prepare_params_status(segment_params_[segment_index], prefetched ? owner_id_ : 0);
        if (status == AllocStatus::Success) {
            pinned_params_ = segment_params_[segment_index];
        }
        return status;
    }

    void SegmentWeightPipeline::segment_end() {
        if (auto manager = residency_manager_.lock()) {
            manager->release_compute_backend_params(pinned_params_);
        }
        pinned_params_.clear();
    }

    void SegmentWeightPipeline::enqueue_next(
        size_t segment_index,
        const DeviceMemoryRequest& request) {
        if (!enabled_ || queued_segment_ != SIZE_MAX) {
            return;
        }

        const size_t next_segment = next_parameter_segment(segment_index);
        if (next_segment == SIZE_MAX) {
            return;
        }

        std::unordered_set<ggml_tensor*> active_params(
            segment_params_[segment_index].begin(),
            segment_params_[segment_index].end());
        std::vector<ggml_tensor*> params;
        params.reserve(segment_params_[next_segment].size());
        for (ggml_tensor* param : segment_params_[next_segment]) {
            if (active_params.find(param) == active_params.end()) {
                params.push_back(param);
            }
        }
        if (params.empty()) {
            return;
        }

        auto manager = residency_manager_.lock();
        if (manager == nullptr) {
            return;
        }
        auto residency = manager->inspect_compute_backend_params(params);
        if (residency.upload_params.empty() && residency.file_params.empty()) {
            return;
        }

        PrefetchBuffer prefetch_buffer{residency.single_prefetch_buffer_type, residency.upload_bytes};
        DeviceMemoryRequest backend_request        = request;
        backend_request.compute_backend            = compute_backend_;
        backend_request.owner_id                   = owner_id_;
        backend_request.quiet                      = true;
        std::vector<ggml_tensor*> protected_params = segment_params_[segment_index];
        protected_params.insert(protected_params.end(), params.begin(), params.end());
        auto reserve = [&](const std::vector<ggml_tensor*>& upload, PrefetchBuffer* reuse) {
            backend_request.prefetch_buffer = reuse;
            return manager->ensure_compute_backend_capacity(backend_request, upload,
                                                            preferred_eviction_order(), protected_params);
        };

        if (residency.async_file_upload) {
            auto upload = residency.upload_params;
            upload.insert(upload.end(), residency.file_upload_params.begin(), residency.file_upload_params.end());
            residency.async_file_upload = reserve(upload, nullptr);
        }
        if (!residency.async_file_upload && !residency.upload_params.empty() &&
            !reserve(residency.upload_params, prefetch_buffer.type ? &prefetch_buffer : nullptr)) {
            residency.upload_params.clear();
        }

        const auto result = manager->prepare_prefetch_params(owner_id_, residency, &prefetch_buffer);
        if (result == WeightPrefetchResult::Scheduled || result == WeightPrefetchResult::ScheduledAfterCompute) {
            queued_params_        = std::move(params);
            queued_segment_       = next_segment;
            queued_after_compute_ = result == WeightPrefetchResult::ScheduledAfterCompute;
        }
    }

    void SegmentWeightPipeline::submit_next() {
        if (queued_segment_ != SIZE_MAX) {
            if (auto manager = residency_manager_.lock()) {
                manager->submit_prefetched_params(owner_id_);
            }
        }
    }

    void SegmentWeightPipeline::clear() {
        if (auto manager = residency_manager_.lock()) {
            manager->clear_prefetched_params(owner_id_);
        }
        queued_params_.clear();
        queued_segment_ = SIZE_MAX;
    }
}

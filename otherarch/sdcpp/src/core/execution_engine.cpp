#include "core/execution_engine.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <thread>
#include <unordered_set>

#include "core/ggml_extend_backend.h"
#include "core/ggml_tensor_utils.h"
#include "core/layer_split_partition.h"
#include "core/progress.h"
#include "core/segment_graph_bindings.h"
#include "core/segment_weight_pipeline.h"
#include "core/tensor_ggml.hpp"
#include "core/util.h"

sd::weights::CapacityProvider& DeviceResidencyManager::capacity_provider() {
    return *execution_engine();
}

std::shared_ptr<sd::ExecutionEngine> DeviceResidencyManager::execution_engine() {
    if (execution_engine_ == nullptr) {
        execution_engine_ = std::make_shared<sd::ExecutionEngine>(this);
    }
    return execution_engine_;
}

namespace sd {
    class GraphExecution {
        ExecutionEngine& engine_;
        ExecutionSession& session_;
        const ComputeTask& task_;
        std::shared_ptr<DeviceResidencyManager> manager_;
        std::unordered_set<const ggml_tensor*> params_tensor_set_;
        ggml_status last_compute_status_ = GGML_STATUS_FAILED;
        Tensor<float> output_;
        std::string device_memory_error_;
        AllocStatus failure_ = AllocStatus::Failed;

        using GraphCutPlan = ggml_graph_cut::Plan;
        ggml_tensor* canonical_param_tensor(ggml_tensor* tensor);
        std::vector<ggml_tensor*> collect_used_param_tensors(ggml_cgraph* graph);
        ggml_backend_t backend_for_weight(const ggml_tensor* tensor) const;
        // Weightless ops follow the most recent weight device. Views must stay
        // unpinned so the scheduler preserves cross-device copies for consumers.
        void pin_multi_device_nodes(ggml_backend_sched_t sched, ggml_cgraph* graph, ggml_cgraph* original_graph = nullptr);
        Tensor<float> read_graph_tensor(ggml_tensor* tensor, const char* label);
        void copy_data_to_backend_tensor(ggml_cgraph* graph);
        const GraphCutPlan& resolve_graph_cut_plan(ggml_cgraph* graph);
        bool assign_graph_cut_layer_split_backends(ggml_cgraph* graph);
        ComputeWorkspace::Measurement measure(ggml_cgraph* graph, const std::unordered_set<const ggml_tensor*>* external_outputs = nullptr);
        std::vector<DeviceMemoryRequest> memory_requests(const std::vector<BackendBufferSize>& sizes, size_t pending_cache_bytes) const;
        bool fits(const std::vector<DeviceMemoryRequest>& requests, const std::vector<ggml_tensor*>& params, DeviceMemoryCheck check) const;
        bool execute_segment(ggml_cgraph* graph, int n_threads, SegmentWeightPipeline& weights);
        bool execute_graph(ggml_cgraph* graph, int n_threads, bool no_return, const std::function<bool()>& read_outputs);
        bool is_multi_device() const { return !session_.extra_backends_.empty(); }
        void record_failure(AllocStatus status) {
            GGML_ASSERT(status != AllocStatus::Success);
            failure_             = status;
            last_compute_status_ = status == AllocStatus::Failed ? GGML_STATUS_FAILED : GGML_STATUS_ALLOC_FAILED;
        }
        size_t retained_runtime_buffer_bytes(ggml_backend_t backend) const { return session_.resident_bytes(backend); }
        void sync_runtime_residency() { engine_.sync_residency(session_); }

    public:
        GraphExecution(ExecutionEngine& engine, ExecutionSession& session, const ComputeTask& task)
            : engine_(engine), session_(session), task_(task), manager_(session.residency_manager_.lock()) {
            params_tensor_set_.insert(task.weights.begin(), task.weights.end());
            if (manager_ != nullptr) {
                for (int i = 0; i < ggml_graph_cut::leaf_count(task.graph); ++i) {
                    auto* parameter = manager_->resolve_param_tensor(ggml_graph_cut::leaf_tensor(task.graph, i));
                    if (parameter != nullptr) {
                        params_tensor_set_.insert(parameter);
                    }
                }
                for (auto* tensor : params_tensor_set_) {
                    auto* parameter = manager_->resolve_param_tensor(const_cast<ggml_tensor*>(tensor));
                    if (parameter != nullptr) {
                        session_.params_.insert(parameter);
                    }
                }
            }
        }

        ComputeResult run() {
            if (!execute_graph(task_.graph, task_.n_threads, task_.no_return, task_.read_outputs)) {
                return {last_compute_status_, {}, std::move(device_memory_error_), failure_};
            }
            return {GGML_STATUS_SUCCESS, std::move(output_), {}, AllocStatus::Success};
        }
    };

    static bool backend_can_allocate_op(ggml_backend_t backend, const ggml_tensor* node) {
        // Vulkan reports a preferred allocation chunk size, not a hard tensor limit.
        if (sd_backend_is(backend, "Vulkan")) {
            return true;
        }
        auto buft       = ggml_backend_get_default_buffer_type(backend);
        size_t max_size = ggml_backend_buft_get_max_size(buft);
        if (max_size == SIZE_MAX) {
            return true;
        }
        size_t alignment = ggml_backend_buft_get_alignment(buft);
        max_size -= max_size % alignment;
        if (ggml_backend_buft_get_alloc_size(buft, node) > max_size) {
            return false;
        }
        // Cross-backend copies must also fit the destination's allocation limit.
        for (auto src : node->src) {
            if (src != nullptr && ggml_backend_buft_get_alloc_size(buft, src) > max_size) {
                return false;
            }
        }
        return true;
    }

    static size_t add_bytes(size_t a, size_t b) {
        return b > SIZE_MAX - a ? SIZE_MAX : a + b;
    }

    ggml_tensor* GraphExecution::canonical_param_tensor(ggml_tensor* tensor) {
        for (auto* current = tensor; current != nullptr; current = current->view_src) {
            if (params_tensor_set_.count(current) != 0)
                return current;
        }
        return nullptr;
    }

    std::vector<ggml_tensor*> GraphExecution::collect_used_param_tensors(ggml_cgraph* gf) {
        std::vector<ggml_tensor*> used_params;
        if (gf == nullptr || params_tensor_set_.empty()) {
            return used_params;
        }

        std::unordered_set<const ggml_tensor*> seen_params;
        const int n_leafs = sd::ggml_graph_cut::leaf_count(gf);
        seen_params.reserve(static_cast<size_t>(n_leafs));
        for (int i = 0; i < n_leafs; ++i) {
            ggml_tensor* leaf       = sd::ggml_graph_cut::leaf_tensor(gf, i);
            ggml_tensor* param_leaf = canonical_param_tensor(leaf);
            if (param_leaf != nullptr &&
                seen_params.insert(param_leaf).second) {
                used_params.push_back(param_leaf);
            }
        }
        return used_params;
    }

    ggml_backend_t GraphExecution::backend_for_weight(const ggml_tensor* tensor) const {
        if (tensor == nullptr || tensor->buffer == nullptr) {
            return nullptr;
        }
        if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            ggml_backend_buffer_is_host(tensor->buffer)) {
            return nullptr;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
        if (dev == nullptr) {
            return nullptr;
        }
        if (ggml_backend_get_device(session_.backend_) == dev) {
            return session_.backend_;
        }
        for (ggml_backend_t backend : session_.extra_backends_) {
            if (ggml_backend_get_device(backend) == dev) {
                return backend;
            }
        }
        return nullptr;
    }

    void GraphExecution::pin_multi_device_nodes(ggml_backend_sched_t sched, ggml_cgraph* gf, ggml_cgraph* original_graph) {
        if (sched == nullptr || gf == nullptr) {
            return;
        }
        ggml_backend_t current  = session_.backend_;
        const int n_nodes       = ggml_graph_n_nodes(gf);
        const bool multi_device = is_multi_device();
        for (int i = 0; i < n_nodes; i++) {
            ggml_tensor* node = ggml_graph_node(gf, i);
            if (multi_device) {
                auto node_assignment = session_.node_assignments_.find(original_graph == nullptr ? node : ggml_graph_node(original_graph, i));
                if (node_assignment != session_.node_assignments_.end()) {
                    current = node_assignment->second;
                } else {
                    for (auto* source : node->src) {
                        auto weight_backend = backend_for_weight(source);
                        if (weight_backend != nullptr) {
                            current = weight_backend;
                        }
                    }
                }
            }
            if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
                continue;
            }
            if (!backend_can_allocate_op(current, node)) {
                auto cpu = session_.workspace_.cpu_backend();
                if (cpu != nullptr && ggml_backend_supports_op(cpu, node)) {
                    ggml_backend_sched_set_tensor_backend(sched, node, cpu);
                }
            } else if (ggml_backend_supports_op(current, node)) {
                ggml_backend_sched_set_tensor_backend(sched, node, current);
            }
        }
    }

    Tensor<float> GraphExecution::read_graph_tensor(ggml_tensor* tensor, const char* label) {
        if (tensor == nullptr) {
            LOG_ERROR("%s %s tensor is null", task_.description.c_str(), label);
            return {};
        }
        if (tensor->type != GGML_TYPE_F32) {
            LOG_ERROR("%s %s tensor type mismatch: got %s",
                      task_.description.c_str(),
                      label,
                      ggml_type_name(tensor->type));
            return {};
        }
        ggml_backend_buffer_t buf = sd::ggml_graph_cut::tensor_buffer(tensor);
        if (buf == nullptr) {
            LOG_ERROR("%s %s tensor buffer missing: name=%s op=%s buffer=%p view_src=%p view_src_buffer=%p data=%p",
                      task_.description.c_str(),
                      label,
                      tensor->name[0] != '\0' ? tensor->name : "<unnamed>",
                      ggml_op_name(tensor->op),
                      tensor->buffer,
                      tensor->view_src,
                      tensor->view_src ? tensor->view_src->buffer : nullptr,
                      tensor->data);
            return {};
        }

        return sd::make_sd_tensor_from_ggml<float>(tensor);
    }

    void GraphExecution::copy_data_to_backend_tensor(ggml_cgraph* gf) {
        GGML_ASSERT(gf != nullptr);
        std::unordered_set<const ggml_tensor*> graph_tensor_set;
        const int n_leafs = sd::ggml_graph_cut::leaf_count(gf);
        const int n_nodes = ggml_graph_n_nodes(gf);
        graph_tensor_set.reserve(static_cast<size_t>(n_leafs + n_nodes));
        for (int i = 0; i < n_leafs; ++i) {
            graph_tensor_set.insert(sd::ggml_graph_cut::leaf_tensor(gf, i));
        }
        for (int i = 0; i < n_nodes; ++i) {
            graph_tensor_set.insert(ggml_graph_node(gf, i));
        }

        for (auto& kv : task_.inputs) {
            auto tensor = kv.first;
            auto data   = kv.second;
            if (tensor == nullptr || data == nullptr) {
                continue;
            }
            const char* name = ggml_get_name(tensor);
            if (graph_tensor_set.find(tensor) == graph_tensor_set.end()) {
                continue;
            }
            if (tensor->buffer == nullptr) {
                LOG_WARN("%s skip backend tensor copy: tensor buffer not set, name='%s', ne=[%lld,%lld,%lld,%lld], type=%s",
                         task_.description.c_str(),
                         name != nullptr ? name : "",
                         (long long)tensor->ne[0],
                         (long long)tensor->ne[1],
                         (long long)tensor->ne[2],
                         (long long)tensor->ne[3],
                         ggml_type_name(tensor->type));
                continue;
            }

            ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
            if (buf == nullptr) {
                LOG_WARN("%s graph exec skip tensor copy: name=%s op=%s reason=buffer_not_set data=%p view_src=%p view_src_buffer=%p",
                         task_.description.c_str(),
                         tensor && tensor->name[0] != '\0' ? tensor->name : "<unnamed>",
                         tensor ? ggml_op_name(tensor->op) : "<null>",
                         data,
                         tensor ? tensor->view_src : nullptr,
                         (tensor && tensor->view_src) ? tensor->view_src->buffer : nullptr);
                continue;
            }

            ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor));
        }
    }

    const GraphExecution::GraphCutPlan& GraphExecution::resolve_graph_cut_plan(ggml_cgraph* gf) {
        GGML_ASSERT(gf != nullptr);
        return sd::ggml_graph_cut::resolve_plan(session_.backend_,
                                                gf,
                                                &session_.plan_cache_,
                                                params_tensor_set_,
                                                task_.description.c_str());
    }

    bool GraphExecution::assign_graph_cut_layer_split_backends(ggml_cgraph* gf) {
        session_.node_assignments_.clear();
        if (!session_.layer_split_enabled_) {
            return true;
        }
        if (!is_multi_device()) {
            LOG_ERROR("%s graph-cut layer split requires multiple runtime backends", task_.description.c_str());
            return false;
        }

        const auto& plan = resolve_graph_cut_plan(gf);
        if (!plan.valid || !plan.has_cuts || plan.segments.size() <= 1) {
            auto manager = manager_;
            if (manager == nullptr) {
                LOG_ERROR("%s weight manager is not set for graph-cut layer split", task_.description.c_str());
                return false;
            }
            std::vector<ggml_tensor*> graph_params = collect_used_param_tensors(gf);
            if (!graph_params.empty() &&
                !manager->assign_compute_backend(graph_params, session_.backend_)) {
                LOG_ERROR("%s graph-cut layer split failed to assign unmarked graph params to %s",
                          task_.description.c_str(),
                          sd::layer_split_backend_device_display_name(session_.backend_).c_str());
                return false;
            }
            for (ggml_tensor* param : graph_params) {
                if (param != nullptr) {
                    session_.weight_assignments_[param] = session_.backend_;
                }
            }
            const int n_nodes = ggml_graph_n_nodes(gf);
            for (int i = 0; i < n_nodes; i++) {
                ggml_tensor* node = ggml_graph_node(gf, i);
                if (node != nullptr) {
                    session_.node_assignments_[node] = session_.backend_;
                }
            }
            if (!session_.primary_notice_logged_) {
                LOG_WARN("%s graph-cut layer split: graph has no mark_graph_cut segments; using primary backend %s for %zu graph params",
                         task_.description.c_str(),
                         sd::layer_split_backend_device_display_name(session_.backend_).c_str(),
                         graph_params.size());
                session_.primary_notice_logged_ = true;
            } else {
                LOG_VERBOSE("%s graph-cut layer split: graph has no mark_graph_cut segments; using primary backend %s for %zu graph params",
                            task_.description.c_str(),
                            sd::layer_split_backend_device_display_name(session_.backend_).c_str(),
                            graph_params.size());
            }
            return true;
        }

        std::vector<ggml_backend_t> split_backends;
        split_backends.reserve(session_.extra_backends_.size() + 1);
        split_backends.push_back(session_.backend_);
        for (ggml_backend_t backend : session_.extra_backends_) {
            if (backend != nullptr) {
                split_backends.push_back(backend);
            }
        }

        auto manager = manager_;
        if (manager == nullptr) {
            LOG_ERROR("%s weight manager is not set for graph-cut layer split", task_.description.c_str());
            return false;
        }

        sd::GraphCutLayerSplitAssignment assignment;
        auto backend_limits = session_.backend_limits_;
        backend_limits.resize(split_backends.size(), session_.max_backend_bytes_);
        for (size_t i = 0; i < split_backends.size(); ++i) {
            const auto context_limit = manager->context_vram_limit(split_backends[i]);
            if (context_limit > 0)
                backend_limits[i] = backend_limits[i] > 0 ? std::min(backend_limits[i], context_limit) : context_limit;
        }
        auto canonicalize_param = [this](ggml_tensor* tensor) {
            return canonical_param_tensor(tensor);
        };
        if (!sd::partition_graph_cut_layer_split(task_.description.c_str(),
                                                 gf,
                                                 plan,
                                                 split_backends,
                                                 backend_limits,
                                                 session_.max_backend_bytes_,
                                                 session_.weight_assignments_,
                                                 canonicalize_param,
                                                 &assignment)) {
            return false;
        }

        for (size_t i = 0; i < split_backends.size(); i++) {
            if (assignment.tensors_by_backend[i].empty()) {
                continue;
            }
            if (!manager->assign_compute_backend(assignment.tensors_by_backend[i], split_backends[i])) {
                LOG_ERROR("%s graph-cut layer split failed to assign params to %s",
                          task_.description.c_str(),
                          sd::layer_split_backend_device_display_name(split_backends[i]).c_str());
                return false;
            }
        }

        session_.node_assignments_ = std::move(assignment.node_assignments);
        sd::log_graph_cut_layer_split_assignment(task_.description.c_str(), split_backends, assignment);

        return true;
    }

    ComputeWorkspace::Measurement GraphExecution::measure(ggml_cgraph* graph, const std::unordered_set<const ggml_tensor*>* external_outputs) {
        auto external_backend = [&](const ggml_tensor* tensor) -> ggml_backend_t {
            if (external_outputs != nullptr && external_outputs->count(tensor)) {
                return session_.backend_;
            }
            if (!params_tensor_set_.count(tensor)) {
                return nullptr;
            }
            auto placement = session_.weight_assignments_.find(tensor);
            return placement == session_.weight_assignments_.end() ? session_.backend_ : placement->second;
        };
        auto assign_nodes = [&](ggml_backend_sched_t scheduler, ggml_cgraph* copy) {
            pin_multi_device_nodes(scheduler, copy, graph);
        };
        auto ensure_host_memory = [&](size_t bytes, bool require_available) {
            return manager_ == nullptr || manager_->ensure_host_memory(bytes, task_.weights, 0, require_available);
        };
        // Whole-graph probes can be much larger than any segment that will actually run.
        return session_.workspace_.measure(graph, external_backend, assign_nodes, !is_multi_device(),
                                           external_outputs != nullptr, ensure_host_memory);
    }

    std::vector<DeviceMemoryRequest> GraphExecution::memory_requests(
        const std::vector<BackendBufferSize>& sizes,
        size_t pending_cache_bytes) const {
        std::vector<DeviceMemoryRequest> requests;
        for (const auto& size : sizes) {
            const size_t retained    = retained_runtime_buffer_bytes(size.backend);
            const size_t reusable    = session_.workspace_.bytes(size.backend);
            const size_t cache_bytes = size.backend == session_.backend_ ? pending_cache_bytes : 0;
            const size_t pending     = add_bytes(size.bytes > reusable ? size.bytes - reusable : 0, cache_bytes);
            size_t limit             = session_.max_backend_bytes_;
            if (is_multi_device()) {
                size_t index = 0;
                if (size.backend != session_.backend_) {
                    auto position = std::find(session_.extra_backends_.begin(), session_.extra_backends_.end(), size.backend);
                    index         = static_cast<size_t>(position - session_.extra_backends_.begin()) + 1;
                }
                if (index < session_.backend_limits_.size()) {
                    limit = session_.backend_limits_[index];
                }
            }
            requests.push_back({size.backend, session_.owner_id(), pending,
                                retained, limit});
            requests.back().recoverable = task_.capacity_failure_recoverable;
        }
        return requests;
    }

    bool GraphExecution::fits(const std::vector<DeviceMemoryRequest>& requests,
                              const std::vector<ggml_tensor*>& params,
                              DeviceMemoryCheck check) const {
        auto manager = manager_;
        if (manager == nullptr) {
            return params.empty();
        }
        for (const auto& request : requests) {
            const bool fits = check == DeviceMemoryCheck::Reclaimable ? engine_.fits_after_reclaim(*manager, request, params)
                                                                      : manager->fits_compute_backend_capacity(request, params, check);
            if (!fits) {
                return false;
            }
        }
        return true;
    }

    bool GraphExecution::execute_segment(ggml_cgraph* graph, int n_threads, SegmentWeightPipeline& weights) {
        if (sd_backend_is_cpu(session_.backend_)) {
            sd_backend_cpu_set_n_threads(session_.backend_, n_threads);
        }
        if (session_.workspace_.cpu_backend() != nullptr) {
            sd_backend_cpu_set_n_threads(session_.workspace_.cpu_backend(), n_threads);
        }
        auto scheduler = session_.workspace_.scheduler();
        GGML_ASSERT(scheduler != nullptr);
        ggml_backend_sched_set_eval_callback(scheduler, sd_get_backend_eval_callback(), sd_get_backend_eval_callback_data());
        // Vulkan's pageable uploads fill host staging buffers on this thread.
        const bool defer_prefetch = weights.submit_after_compute();
#ifndef SD_USE_UPSTREAM_GGML
        struct BeforeComputeCallback {
            ggml_backend_t backend;
            SegmentWeightPipeline& weights;
            bool invoked = false;
        } before_compute{session_.backend_, weights};
        if (!defer_prefetch) {
            ggml_backend_sched_set_compute_callback(
                scheduler, [](ggml_backend_t backend, void* data) {
                    auto& hook = *static_cast<BeforeComputeCallback*>(data);
                    if (backend == hook.backend && !hook.invoked) {
                        hook.invoked = true;
                        hook.weights.submit_next();
                    }
                },
                &before_compute);
        }
#else
        if (!defer_prefetch)
            weights.submit_next();
#endif
        const auto status = ggml_backend_sched_graph_compute_async(scheduler, graph);
#ifndef SD_USE_UPSTREAM_GGML
        if (!defer_prefetch)
            ggml_backend_sched_set_compute_callback(scheduler, nullptr, nullptr);
#endif
        if (defer_prefetch && status == GGML_STATUS_SUCCESS)
            weights.submit_next();
        session_.workspace_.synchronize();
        if (status != GGML_STATUS_SUCCESS) {
            last_compute_status_ = status;
            LOG_ERROR("%s compute failed: %s", task_.description.c_str(), ggml_status_to_string(status));
            return false;
        }
        const std::string description = task_.description;
        if (!task_.debug_tensors.empty()) {
            std::unordered_set<const ggml_tensor*> graph_tensors;
            const int leaf_count = ggml_graph_cut::leaf_count(graph);
            const int node_count = ggml_graph_n_nodes(graph);
            graph_tensors.reserve(static_cast<size_t>(leaf_count + node_count));
            for (int index = 0; index < leaf_count; ++index) {
                graph_tensors.insert(ggml_graph_cut::leaf_tensor(graph, index));
            }
            for (int index = 0; index < node_count; ++index) {
                graph_tensors.insert(ggml_graph_node(graph, index));
            }

            for (const auto& entry : task_.debug_tensors) {
                ggml_tensor* tensor = entry.first;
                if (tensor == nullptr || graph_tensors.find(tensor) == graph_tensors.end()) {
                    continue;
                }
                ggml_backend_buffer_t buffer =
                    tensor->view_src != nullptr ? tensor->view_src->buffer : tensor->buffer;
                if (buffer == nullptr) {
                    LOG_WARN("%s skip debug tensor '%s': tensor buffer not set",
                             description.c_str(),
                             entry.second.c_str());
                    continue;
                }
                if (tensor->type != GGML_TYPE_F32) {
                    LOG_WARN("%s skip debug tensor '%s': only GGML_TYPE_F32 is supported, got %s",
                             description.c_str(),
                             entry.second.c_str(),
                             ggml_type_name(tensor->type));
                    continue;
                }
                auto debug_tensor = make_sd_tensor_from_ggml<float>(tensor);
                print_sd_tensor(debug_tensor, false, entry.second.c_str());
            }
        }

        return true;
    }

    bool GraphExecution::execute_graph(ggml_cgraph* graph, int n_threads, bool no_return, const std::function<bool()>& read_outputs) {
        if (!assign_graph_cut_layer_split_backends(graph)) {
            return false;
        }
        const auto params       = collect_used_param_tensors(graph);
        const auto& cached_plan = resolve_graph_cut_plan(graph);
        auto manager            = manager_;
        const bool can_segment  = session_.can_segment_graph() && !sd_backend_is_cpu(session_.backend_) &&
                                  cached_plan.valid && cached_plan.has_cuts && cached_plan.segments.size() > 1;
        // An empty workspace request is a lower bound on the full graph's memory demand.
        bool segmented = can_segment && !fits(memory_requests({{session_.backend_, 0}}, 0), params, DeviceMemoryCheck::Reclaimable);
        ComputeWorkspace::Measurement full_measurement;
        if (!segmented) {
            full_measurement = measure(graph);
            if (full_measurement.buffers.empty()) {
                if (!can_segment) {
                    last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
                    return false;
                }
                segmented = true;
            } else if (can_segment) {
                // Planning headroom absorbs allocation estimate drift; execution keeps the normal limits.
                constexpr size_t planning_headroom = 128ULL * 1024ULL * 1024ULL;
                auto requests                      = memory_requests(full_measurement.buffers, session_.cache_.pending_bytes(graph));
                for (auto& request : requests) {
                    if (request.pending_allocation_bytes != 0) {
                        request.pending_allocation_bytes = add_bytes(request.pending_allocation_bytes, planning_headroom);
                    }
                }
                segmented = !fits(requests, params, DeviceMemoryCheck::Reclaimable);
            }
        }
        ggml_graph_cut::Plan monolithic_plan;
        if (!segmented) {
            monolithic_plan.segments.emplace_back();
            auto& segment               = monolithic_plan.segments.back();
            segment.group_name          = "graph";
            segment.compute_buffer_size = cached_plan.compute_buffer_size;
            segment.internal_node_indices.reserve(ggml_graph_n_nodes(graph));
            segment.input_refs.reserve(ggml_graph_cut::leaf_count(graph));
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                segment.internal_node_indices.push_back(i);
            }
            for (int i = 0; i < ggml_graph_cut::leaf_count(graph); ++i) {
                auto tensor = ggml_graph_cut::leaf_tensor(graph, i);
                ggml_graph_cut::Segment::InputRef input;
                input.leaf_index = i;
                input.type       = canonical_param_tensor(tensor) != nullptr
                                       ? ggml_graph_cut::Segment::INPUT_PARAM
                                       : ggml_graph_cut::Segment::INPUT_EXTERNAL;
                segment.input_refs.push_back(input);
            }
        }
        const auto& plan = segmented ? cached_plan : monolithic_plan;
        SegmentProgressScope segment_progress(task_.description.c_str(), plan.segments.size(), segmented);
        const bool segments_changed = plan.segments.size() != session_.logged_segment_count_;
        if (!segment_progress.active() && segments_changed && (segmented || session_.logged_segment_count_ > 1)) {
            LOG_VERBOSE("%s using %zu segment%s", task_.description.c_str(),
                        plan.segments.size(), plan.segments.size() == 1 ? "" : "s");
        }
        SegmentGraphBindings bindings(session_.cut_cache_, plan, graph);
        SegmentWeightPipeline weights(manager, session_.backend_, session_.owner_id(),
                                      graph, plan, params_tensor_set_,
                                      segmented && session_.prefetch_enabled_);

        std::map<ggml_backend_t, size_t> peak_compute_bytes;
        auto track_compute_buffer = [&](ggml_backend_t backend) {
            if (backend != nullptr) {
                auto& peak = peak_compute_bytes[backend];
                peak       = std::max(peak, session_.workspace_.bytes(backend));
            }
        };
        for (size_t index = 0; index < plan.segments.size(); ++index) {
            const auto& segment = plan.segments[index];
            const bool last     = index + 1 == plan.segments.size();
            auto fail_segment   = [&](const char* phase) {
                auto message = sd_format("%s segment %zu/%zu (%s) failed during %s", task_.description.c_str(),
                                         index + 1, plan.segments.size(), segment.group_name.c_str(), phase);
                if (task_.capacity_failure_recoverable && failure_ == AllocStatus::DeviceAllocFailed)
                    LOG_INFO("%s", message.c_str());
                else
                    LOG_ERROR("%s", message.c_str());
                if (!device_memory_error_.empty()) {
                    device_memory_error_ = message + ": " + device_memory_error_;
                }
                return false;
            };
            auto unused_cut_outputs = session_.cut_cache_.prune(segment.live_cut_names);
            bindings.reset(segment);
            if (!bindings.bind_cached_inputs(segment, task_.description.c_str())) {
                return fail_segment("input binding");
            }
            ggml_context* segment_context = nullptr;
            auto segment_graph            = segmented
                                                ? ggml_graph_cut::build_segment_graph(graph, segment, &segment_context)
                                                : graph;
            struct SegmentCleanup {
                GraphExecution& runner;
                SegmentWeightPipeline& weights;
                SegmentGraphBindings& bindings;
                ggml_context* context;
                ~SegmentCleanup() {
                    if (!runner.session_.workspace_.segment_end()) {
                        runner.last_compute_status_ = GGML_STATUS_FAILED;
                        runner.failure_             = AllocStatus::Failed;
                    }
                    bindings.restore();
                    weights.segment_end();
                    ggml_free(context);
                    runner.sync_runtime_residency();
                }
            } segment_cleanup{*this, weights, bindings, segment_context};

            std::unordered_set<const ggml_tensor*> cache_outputs;
            if (segmented) {
                for (int output_index : segment.output_node_indices) {
                    auto tensor = ggml_graph_node(graph, output_index);
                    if (ggml_graph_cut::is_graph_cut_tensor(tensor) && segment.future_cut_names.count(tensor->name) &&
                        GraphCutTensorCache::can_bind_output(session_.backend_, tensor)) {
                        cache_outputs.insert(tensor);
                    }
                }
            }
            // Transfer storage from consumed cuts before releasing it to the bounded pool.
            session_.cut_cache_.bind_outputs(cache_outputs, &unused_cut_outputs);
            unused_cut_outputs.clear();
            auto measurement = segmented ? measure(segment_graph, &cache_outputs) : full_measurement;
            if (!session_.workspace_.prepare(measurement)) {
                last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
                return fail_segment("workspace preparation");
            }
            const size_t cut_bytes = last ? 0 : session_.cut_cache_.estimate_output_bytes(graph, segment);
            size_t new_cache_bytes = add_bytes(cut_bytes, session_.cache_.pending_bytes(segment_graph));
            auto ensure_capacity   = [&]() {
                sync_runtime_residency();
                auto requests = memory_requests(measurement.buffers, new_cache_bytes);
                if (manager != nullptr) {
                    for (const auto& request : requests) {
                        engine_.trim_buffer_pool(*manager, request, weights.params(index));
                    }
                }
                if (fits(requests, weights.params(index), DeviceMemoryCheck::Inspect)) {
                    return AllocStatus::Success;
                }
                // Shrinking the retained workspace is the last resort; later segments regrow it.
                auto quiet_requests = requests;
                for (auto& request : quiet_requests) {
                    request.quiet = true;
                }
                if (weights.ensure_segment_capacity(index, quiet_requests, nullptr) == AllocStatus::Success) {
                    return AllocStatus::Success;
                }
                if (session_.workspace_.release_excess(measurement)) {
                    sync_runtime_residency();
                    requests = memory_requests(measurement.buffers, new_cache_bytes);
                }
                return weights.ensure_segment_capacity(index, requests, &device_memory_error_);
            };
            const auto prepared = weights.segment_start(index, ensure_capacity);
            if (prepared != AllocStatus::Success) {
                record_failure(prepared);
                return fail_segment("weight preparation");
            }
            segment_progress.weights_ready(index + 1);
            // Preparing weights can execute LoRA graphs and reclaim an idle workspace.
            if (!session_.workspace_.prepare(measurement)) {
                last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
                return fail_segment("workspace preparation");
            }
            const auto capacity = ensure_capacity();
            if (capacity != AllocStatus::Success) {
                record_failure(capacity);
                return fail_segment("workspace capacity check");
            }
            const auto bound = session_.cut_cache_.bind_outputs(cache_outputs);
            if (bound != AllocStatus::Success) {
                record_failure(bound);
                return fail_segment("output cache allocation");
            }
            new_cache_bytes         = add_bytes(last ? 0 : session_.cut_cache_.estimate_output_bytes(graph, segment), session_.cache_.pending_bytes(segment_graph));
            auto ensure_host_memory = [&](size_t bytes, bool require_available) {
                size_t device_commit = 0;
#ifdef _WIN32
                if (!require_available) {
                    for (const auto& size : measurement.buffers) {
                        if (sd_backend_is(size.backend, "CUDA")) {
                            const auto pending = size.bytes - std::min(size.bytes, session_.workspace_.bytes(size.backend));
                            device_commit      = add_bytes(device_commit, pending);
                        }
                    }
                }
#endif
                return manager == nullptr || manager->ensure_host_memory(bytes, weights.params(index), device_commit, require_available);
            };
            const auto allocated = session_.workspace_.allocate(
                segment_graph, measurement, [&](ggml_backend_sched_t scheduler, ggml_cgraph* current) { pin_multi_device_nodes(scheduler, current); },
                ensure_host_memory);
            if (allocated != AllocStatus::Success) {
                record_failure(allocated);
                return fail_segment("workspace allocation");
            }
            for (const auto& size : measurement.buffers) {
                track_compute_buffer(size.backend);
            }
            if (session_.workspace_.scheduler() != nullptr) {
                track_compute_buffer(session_.workspace_.cpu_backend());
            }
            const auto allocated_capacity = ensure_capacity();
            if (allocated_capacity != AllocStatus::Success) {
                record_failure(allocated_capacity);
                return fail_segment("allocated capacity check");
            }
            copy_data_to_backend_tensor(segment_graph);
            auto prefetch_requests = memory_requests(measurement.buffers, new_cache_bytes);
            if (!prefetch_requests.empty()) {
                weights.enqueue_next(index, prefetch_requests.front());
            }
            LOG_DEBUG("%s executing segment %zu/%zu: %s", task_.description.c_str(),
                      index + 1, plan.segments.size(), segment.group_name.c_str());
            if (!execute_segment(segment_graph, n_threads, weights)) {
                return fail_segment("execution");
            }
            auto cache_status = session_.cache_.capture(segment_graph);
            if (cache_status == AllocStatus::Success) {
                cache_status = session_.cut_cache_.capture(graph, segment, task_.description.c_str());
            }
            if (cache_status != AllocStatus::Success) {
                record_failure(cache_status);
                return fail_segment("output caching");
            }
            sync_runtime_residency();
            if (last) {
                if (read_outputs && !read_outputs()) {
                    return fail_segment("output finalization");
                }
                if (!no_return) {
                    output_ = read_graph_tensor(task_.output, "output");
                    if (output_.empty()) {
                        return fail_segment("output readback");
                    }
                }
            }
            if (!session_.workspace_.segment_end()) {
                last_compute_status_ = GGML_STATUS_FAILED;
                return fail_segment("workspace synchronization");
            }
            segment_progress.computed(index + 1);
            // Final outputs and callbacks can still refer to cuts until this point.
            if (last) {
                session_.cut_cache_.prune(segment.future_cut_names);
            }
        }
        if (segments_changed || peak_compute_bytes != session_.logged_compute_bytes_) {
            for (const auto& entry : peak_compute_bytes) {
                LOG_VERBOSE("%s compute buffer size: %.2f MB(%s) on %s (peak across %zu segment%s)",
                            task_.description.c_str(), entry.second / (1024.0 * 1024.0),
                            sd_backend_is_cpu(entry.first) ? "RAM" : "VRAM", ggml_backend_name(entry.first),
                            plan.segments.size(), plan.segments.size() == 1 ? "" : "s");
            }
            session_.logged_compute_bytes_ = std::move(peak_compute_bytes);
            session_.logged_segment_count_ = plan.segments.size();
        }
        segment_progress.finish();
        return true;
    }

    ExecutionSession::ExecutionSession(ggml_backend_t backend, const std::shared_ptr<DeviceResidencyManager>& manager)
        : backend_(backend),
          residency_manager_(manager),
          cache_(backend),
          cut_cache_(backend),
          workspace_(backend),
          segmented_compute_(manager && manager->segmented_compute_enabled()),
          prefetch_enabled_(manager && manager->prefetch_enabled()) {
        GGML_ASSERT(backend_ != nullptr);
    }

    size_t ExecutionSession::resident_bytes(ggml_backend_t backend) const {
        size_t bytes = workspace_.bytes(backend);
        if (backend == backend_) {
            const auto add = [](size_t a, size_t b) { return b > SIZE_MAX - a ? SIZE_MAX : a + b; };
            bytes          = add(bytes, cache_.resident_bytes(ggml_backend_get_device(backend)));
            bytes          = add(bytes, cut_cache_.resident_bytes(ggml_backend_get_device(backend)));
        }
        return bytes;
    }

    void ExecutionSession::set_layer_split_enabled(bool enabled) {
        layer_split_enabled_ = enabled;
        if (!enabled) {
            weight_assignments_.clear();
            node_assignments_.clear();
            primary_notice_logged_ = false;
        }
    }

    void ExecutionSession::set_backend_limits(const std::vector<size_t>& limits) {
        backend_limits_ = limits;
        weight_assignments_.clear();
        node_assignments_.clear();
        primary_notice_logged_ = false;
    }

    void ExecutionSession::set_runtime_backends(const std::vector<ggml_backend_t>& backends) {
        extra_backends_.clear();
        for (auto backend : backends) {
            if (backend != nullptr && backend != backend_ &&
                std::find(extra_backends_.begin(), extra_backends_.end(), backend) == extra_backends_.end()) {
                extra_backends_.push_back(backend);
            }
        }
        workspace_.set_extra_backends(extra_backends_);
        weight_assignments_.clear();
        node_assignments_.clear();
        primary_notice_logged_ = false;
    }

    ExecutionEngine::~ExecutionEngine() {
        for (auto& entry : sessions_) {
            end(*entry.second);
        }
    }

    ExecutionSession& ExecutionEngine::create_session(ggml_backend_t backend, const std::shared_ptr<DeviceResidencyManager>& manager) {
        GGML_ASSERT(manager ? manager->execution_engine().get() == this : manager_ == nullptr);
        auto session = std::make_unique<ExecutionSession>(backend, manager);
        auto& result = *session;
        sessions_.emplace(session->owner_id(), std::move(session));
        return result;
    }

    void ExecutionEngine::release_session(ExecutionSession& session) {
        end(session);
        sessions_.erase(session.owner_id());
    }

    bool ExecutionEngine::start(ExecutionSession& session) {
        if (session.started_) {
            return true;
        }
        sd_backend_set_buffer_cache_enabled(session.backend_, true);
        for (auto backend : session.extra_backends_) {
            sd_backend_set_buffer_cache_enabled(backend, true);
        }
        session.workspace_.set_extra_backends(session.extra_backends_);
        if (auto manager = session.residency_manager_.lock()) {
            manager->register_runtime_owner(session.owner_id());
        }
        session.started_ = true;
        return true;
    }

    void ExecutionEngine::end(ExecutionSession& session) {
        GGML_ASSERT(!session.executing_);
        if (!session.started_) {
            return;
        }
        session.workspace_.release();
        session.cache_.clear();
        session.cut_cache_.clear();
        session.logged_compute_bytes_.clear();
        session.logged_segment_count_ = 0;
        if (auto manager = session.residency_manager_.lock()) {
            manager->clear_prefetched_params(session.owner_id());
            std::vector<ggml_tensor*> params(session.params_.begin(), session.params_.end());
            manager->evict_compute_backend_params(params);
            manager->remove_runtime_owner(session.owner_id());
        }
        session.params_.clear();
        sd_backend_clear_buffer_cache(session.backend_);
        for (auto backend : session.extra_backends_) {
            sd_backend_clear_buffer_cache(backend);
        }
        session.started_ = false;
    }

    void ExecutionEngine::sync_residency(ExecutionSession& session) {
        if (auto manager = session.residency_manager_.lock()) {
            manager->update_runtime_residency(session.owner_id(), session.backend_, session.resident_bytes(session.backend_));
            for (auto backend : session.extra_backends_) {
                manager->update_runtime_residency(session.owner_id(), backend, session.resident_bytes(backend));
            }
        }
    }

    AllocStatus ExecutionEngine::ensure_capacity(
        DeviceResidencyManager& manager,
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& required_params,
        const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
        const std::vector<ggml_tensor*>& protected_params,
        std::string* device_memory_error) {
        GGML_ASSERT(&manager == manager_);
        auto* prefetch_buffer = request.prefetch_buffer;
        if (prefetch_buffer != nullptr && !prefetch_buffer->buffer) {
            prefetch_buffer->buffer.reset(sd_backend_try_alloc_buffer_from_cache(prefetch_buffer->type, prefetch_buffer->bytes));
        }
        auto capacity = [&]() {
            trim_buffer_pool(manager, request, required_params);
            return manager.inspect_compute_backend_capacity(request, required_params, DeviceMemoryCheck::Inspect);
        };
        const auto initial = capacity();
        if (!initial.valid) {
            return AllocStatus::Failed;
        }
        if (initial.fits()) {
            return AllocStatus::Success;
        }
        // Weight copies go first: a copy demoted once is cheap to drop later, while compute
        // buffers are reused by every graph.
        const auto candidates  = manager.plan_reclaim(request, required_params, preferred_eviction_order, protected_params);
        auto protected_weights = protected_params;
        protected_weights.insert(protected_weights.end(), required_params.begin(), required_params.end());
        for (const auto& block : candidates) {
            if (manager.evict_compute_backend_block(block, prefetch_buffer, &protected_weights) && capacity().fits(true)) {
                return AllocStatus::Success;
            }
        }
        for (auto& entry : sessions_) {
            auto& session = *entry.second;
            if (session.owner_id() != request.owner_id && !session.executing_ && session.workspace_.release()) {
                sync_residency(session);
                if (capacity().fits(true)) {
                    return AllocStatus::Success;
                }
            }
        }
        auto available = capacity();
        if (available.fits(true)) {
            return AllocStatus::Success;
        }
        if (sd_backend_is(request.compute_backend, "Vulkan") && available.fits_budget()) {
            ggml_backend_synchronize(request.compute_backend);
            sd_backend_clear_buffer_cache(request.compute_backend);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
            do {
                available = capacity();
                if (available.fits(true)) {
                    return AllocStatus::Success;
                }
                if (!available.fits_budget()) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            } while (std::chrono::steady_clock::now() < deadline);
        }
        if (request.quiet) {
            return available.valid ? backend_alloc_failure(request.compute_backend) : AllocStatus::Failed;
        }
        available = manager.inspect_compute_backend_capacity(request, required_params, DeviceMemoryCheck::Inspect,
                                                             !request.recoverable);
        if (!available.valid) {
            return AllocStatus::Failed;
        }
        if (available.fits(true))
            return AllocStatus::Success;
        const bool budget_allows = available.fits_budget();
        const auto device_bytes  = available.available_device_bytes == SIZE_MAX
                                       ? std::string("unknown")
                                       : sd_format("%.2f MB", available.available_device_bytes / (1024.0 * 1024.0));
        const auto budget_bytes  = available.available_budget_bytes == SIZE_MAX
                                       ? std::string("unlimited")
                                       : sd_format("%.2f MB", available.available_budget_bytes / (1024.0 * 1024.0));
        auto message             = sd_format("device memory precheck on %s: need %.2f MB device / %.2f MB budget, available %s device / %s budget",
                                             ggml_backend_name(request.compute_backend),
                                             available.required_device_bytes / (1024.0 * 1024.0),
                                             available.required_budget_bytes / (1024.0 * 1024.0), device_bytes.c_str(), budget_bytes.c_str());
        if (budget_allows) {
            LOG_WARN("%s. Continuing with the backend allocation", message.c_str());
            return AllocStatus::Success;
        }
        if (request.recoverable)
            LOG_INFO("%s", message.c_str());
        else
            LOG_WARN("%s", message.c_str());
        if (device_memory_error != nullptr) {
            *device_memory_error = std::move(message);
        }
        return backend_alloc_failure(request.compute_backend);
    }

    void ExecutionEngine::trim_buffer_pool(const DeviceResidencyManager& manager,
                                           const DeviceMemoryRequest& request,
                                           const std::vector<ggml_tensor*>& params) const {
        if (request.compute_backend == nullptr || sd_backend_is_cpu(request.compute_backend))
            return;
        const auto capacity = manager.inspect_compute_backend_capacity(request, params, DeviceMemoryCheck::Inspect);
        auto add            = [](size_t a, size_t b) { return b > SIZE_MAX - a ? SIZE_MAX : a + b; };
        for (const auto& pool : capacity.pools) {
            if (!pool.accounted) {
                // An older backend may expose reuse without exposing the retained bytes.
                if (pool.limit > 0)
                    sd_backend_set_buffer_cache_enabled(pool.backend, false);
                continue;
            }
            const size_t in_use = add(pool.resident, request.runtime_resident_bytes);
            const size_t peak   = add(pool.resident, capacity.required_budget_bytes);
            // If trimming alone cannot admit a prefetch, an evicted weight buffer may satisfy it without growing the pool.
            const bool wait_for_eviction = request.prefetch_buffer && !request.prefetch_buffer->buffer && pool.limit > 0 &&
                                           peak > pool.limit && add(in_use, pool.cached_bytes) <= pool.limit;
            size_t cache_limit           = pool.limit == 0 ? SIZE_MAX : pool.limit - std::min(pool.limit, wait_for_eviction ? in_use : peak);
            if (!wait_for_eviction && pool.total_bytes > 0 && pool.free_bytes < capacity.required_device_bytes) {
                const size_t shortfall = capacity.required_device_bytes - pool.free_bytes;
                cache_limit            = std::min(cache_limit, pool.cached_bytes - std::min(pool.cached_bytes, shortfall));
            }
            sd_backend_set_buffer_cache_limit(pool.device, cache_limit);
            if (pool.cached_bytes <= cache_limit)
                continue;
            size_t free_bytes = 0, total_bytes = 0, cached_bytes = 0;
            sd_backend_get_buffer_cache_memory(pool.device, free_bytes, total_bytes, cached_bytes);
            // Virtual CUDA devices may regain only a fraction of the bytes released.
            if (cached_bytes > 0 && free_bytes < capacity.required_device_bytes) {
                sd_backend_set_buffer_cache_limit(pool.device, 0);
                sd_backend_get_buffer_cache_memory(pool.device, free_bytes, total_bytes, cached_bytes);
            }
            LOG_DEBUG("execution engine trimmed the idle buffer pool on %s from %.2f MiB to %.2f MiB",
                      ggml_backend_name(pool.backend), pool.cached_bytes / (1024.0 * 1024.0), cached_bytes / (1024.0 * 1024.0));
        }
    }

    size_t ExecutionEngine::idle_workspace_bytes(uintptr_t owner_id, ggml_backend_t backend) const {
        size_t bytes = 0;
        for (const auto& entry : sessions_) {
            const auto& session = *entry.second;
            if (session.owner_id() == owner_id || session.executing_ || session.workspace_.active())
                continue;
            const size_t size = session.workspace_.bytes(backend);
            bytes             = size > SIZE_MAX - bytes ? SIZE_MAX : bytes + size;
        }
        return bytes;
    }

    bool ExecutionEngine::fits_after_reclaim(const DeviceResidencyManager& manager,
                                             const DeviceMemoryRequest& request,
                                             const std::vector<ggml_tensor*>& params) const {
        if (manager.fits_compute_backend_capacity(request, params, DeviceMemoryCheck::Inspect))
            return true;
        auto capacity = manager.inspect_compute_backend_capacity(request, params, DeviceMemoryCheck::Reclaimable);
        // Each device gains only the idle workspaces it holds itself.
        std::vector<ggml_backend_t> backends;
        for (const auto& device : capacity.devices)
            backends.push_back(device.backend);
        for (auto backend : backends)
            capacity.add_reclaimable(backend, idle_workspace_bytes(request.owner_id, backend));
        return capacity.fits();
    }

    void ExecutionEngine::clear_cache(ExecutionSession& session) {
        session.cache_.clear();
        sync_residency(session);
    }

    void ExecutionEngine::discard_graph(ExecutionSession& session) {
        GGML_ASSERT(!session.executing_);
        session.cache_.graph_end(false);
        session.cut_cache_.clear();
        session.workspace_.release();
        sync_residency(session);
    }

    ComputeResult ExecutionEngine::execute(ExecutionSession& session, const ComputeTask& task) {
        if (session.executing_ || task.graph == nullptr || !start(session)) {
            return {};
        }
        session.executing_ = true;
        ComputeResult result;
        try {
            GraphExecution execution(*this, session, task);
            result = execution.run();
        } catch (const std::bad_alloc&) {
            result.status = GGML_STATUS_ALLOC_FAILED;
            LOG_ERROR("%s graph allocation failed", task.description.c_str());
        } catch (const std::exception& error) {
            LOG_ERROR("%s graph execution failed on %s: %s", task.description.c_str(),
                      ggml_backend_name(session.backend_), error.what());
        } catch (...) {
            LOG_ERROR("%s graph execution failed on %s: unknown exception", task.description.c_str(),
                      ggml_backend_name(session.backend_));
        }
        if (!session.workspace_.segment_end()) {
            result.status  = GGML_STATUS_FAILED;
            result.failure = AllocStatus::Failed;
        }
        const bool success = result.status == GGML_STATUS_SUCCESS;
        session.cache_.graph_end(success);
        session.cut_cache_.clear();
        if (!success) {
            result.output = {};
            session.workspace_.release();
        }
        session.executing_ = false;
        sync_residency(session);
        return result;
    }
}

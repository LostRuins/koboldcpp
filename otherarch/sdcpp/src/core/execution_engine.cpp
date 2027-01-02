#include "core/execution_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <exception>
#include <thread>
#include <unordered_set>

#include "core/dry_run.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_tensor_utils.h"
#include "core/layer_split_partition.h"
#include "core/progress.h"
#include "core/segment_graph_bindings.h"
#include "core/segment_weight_pipeline.h"
#include "core/tensor_ggml.hpp"
#include "core/util.h"
#include "weights/residency.h"

std::shared_ptr<sd::ExecutionEngine> DeviceResidencyManager::execution_engine() {
    if (execution_engine_ == nullptr) {
        execution_engine_ = std::make_shared<sd::ExecutionEngine>();
        residency().set_runtime_memory(execution_engine_);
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
        std::unordered_set<const ggml_tensor*> dry_run_inputs_;
        std::unordered_map<const ggml_tensor*, std::string> shared_inputs_;
        ggml_status last_compute_status_ = GGML_STATUS_FAILED;
        Tensor<float> output_;
        std::string device_memory_error_;
        AllocStatus failure_ = AllocStatus::Failed;

        using GraphCutPlan = ggml_graph_cut::Plan;
        void collect_shared_inputs(ggml_cgraph* graph, const GraphCutPlan& plan);
        ggml_tensor* canonical_param_tensor(ggml_tensor* tensor);
        std::vector<ggml_tensor*> collect_used_param_tensors(ggml_cgraph* graph);
        ggml_backend_t backend_for_weight(const ggml_tensor* tensor) const;
        // Weightless ops follow the most recent weight device. Views must stay
        // unpinned so the scheduler preserves cross-device copies for consumers.
        void pin_multi_device_nodes(ggml_backend_sched_t sched, ggml_cgraph* graph, ggml_cgraph* original_graph = nullptr);
        Tensor<float> read_graph_tensor(ggml_tensor* tensor, const char* label);
        void copy_data_to_backend_tensor(ggml_cgraph* graph);
        const GraphCutPlan& resolve_graph_cut_plan(ggml_cgraph* graph);
        bool assign_graph_cut_layer_split_backends(ggml_cgraph* graph, bool dry_run = false);
        ggml_backend_t assigned_backend(const ggml_tensor* param) const {
            const auto placement = session_.weight_assignments_.find(param);
            return placement == session_.weight_assignments_.end() ? session_.backend_ : placement->second;
        }
        ComputeWorkspace::Measurement measure(ggml_cgraph* graph, const std::unordered_set<const ggml_tensor*>* external_outputs = nullptr, bool dry_run = false);
        std::vector<ExecutionSession::DryRunSegment> measure_segments(ggml_cgraph* graph, const GraphCutPlan& plan);
        std::vector<DeviceMemoryRequest> memory_requests(const std::vector<BackendBufferSize>& sizes, size_t pending_cache_bytes) const;
        bool fits(const std::vector<DeviceMemoryRequest>& requests, const std::vector<ggml_tensor*>& params, DeviceMemoryCheck check) const;
        bool execute_segment(ggml_cgraph* graph, int n_threads, SegmentWeightPipeline& weights, bool defer_sync);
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
                    auto* parameter = manager_->residency().resolve_param_tensor(ggml_graph_cut::leaf_tensor(task.graph, i));
                    if (parameter != nullptr) {
                        params_tensor_set_.insert(parameter);
                    }
                }
                for (auto* tensor : params_tensor_set_) {
                    auto* parameter = manager_->residency().resolve_param_tensor(const_cast<ggml_tensor*>(tensor));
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

        ComputeResult dry_run(DryRun& recorder);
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

    void GraphExecution::collect_shared_inputs(ggml_cgraph* graph, const GraphCutPlan& plan) {
        // A cached plan can be used with different host and device bindings.
        for (const auto& [index, key] : plan.shared_inputs) {
            auto* leaf = ggml_graph_cut::leaf_tensor(graph, index);
            auto host  = task_.inputs.find(leaf);
            if (!leaf->buffer && !leaf->data && host != task_.inputs.end() && host->second) {
                shared_inputs_.emplace(leaf, key);
            }
        }
    }

    static size_t cache_bytes_for(ggml_backend_buffer_type_t type, ggml_tensor* tensor) {
        return type ? GGML_PAD(ggml_backend_buft_get_alloc_size(type, tensor), ggml_backend_buft_get_alignment(type)) : SIZE_MAX;
    }

    void GraphExecution::copy_data_to_backend_tensor(ggml_cgraph* gf) {
        GGML_ASSERT(gf != nullptr);
        if (task_.inputs.size() == shared_inputs_.size()) {
            return;
        }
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
            if (tensor == nullptr || data == nullptr || shared_inputs_.count(tensor)) {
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
        return sd::ggml_graph_cut::resolve_plan(gf,
                                                &session_.plan_cache_,
                                                params_tensor_set_,
                                                task_.description.c_str());
    }

    bool GraphExecution::assign_graph_cut_layer_split_backends(ggml_cgraph* gf, bool dry_run) {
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
            if (!dry_run && !graph_params.empty() &&
                !manager->residency().assign_compute_backend(graph_params, session_.backend_)) {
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
            if (!dry_run && !session_.primary_notice_logged_) {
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

        session_.node_assignments_ = std::move(assignment.node_assignments);
        if (dry_run)
            return true;
        for (size_t i = 0; i < split_backends.size(); i++) {
            if (assignment.tensors_by_backend[i].empty()) {
                continue;
            }
            if (!manager->residency().assign_compute_backend(assignment.tensors_by_backend[i], split_backends[i])) {
                LOG_ERROR("%s graph-cut layer split failed to assign params to %s",
                          task_.description.c_str(),
                          sd::layer_split_backend_device_display_name(split_backends[i]).c_str());
                return false;
            }
        }

        sd::log_graph_cut_layer_split_assignment(task_.description.c_str(), split_backends, assignment);

        return true;
    }

    ComputeWorkspace::Measurement GraphExecution::measure(ggml_cgraph* graph, const std::unordered_set<const ggml_tensor*>* external_outputs, bool dry_run) {
        auto external_backend = [&](const ggml_tensor* tensor) -> ggml_backend_t {
            if ((external_outputs != nullptr && external_outputs->count(tensor)) || shared_inputs_.count(tensor) ||
                (dry_run && dry_run_inputs_.count(tensor))) {
                return session_.backend_;
            }
            if (!params_tensor_set_.count(tensor)) {
                return nullptr;
            }
            return assigned_backend(tensor);
        };
        auto assign_nodes = [&](ggml_backend_sched_t scheduler, ggml_cgraph* copy) {
            pin_multi_device_nodes(scheduler, copy, graph);
        };
        // A dry run checks host memory for the measurement scheduler but must not reclaim it.
        CheckHostMemory ensure_host_memory = [&](size_t bytes, bool require_available) {
            if (manager_ == nullptr) {
                return true;
            }
            if (dry_run) {
                return !require_available || manager_->residency().host_memory_available(bytes);
            }
            return manager_->residency().ensure_host_memory(bytes, task_.weights, 0, require_available);
        };
        // Whole-graph probes can be much larger than any segment that will actually run.
        const auto* recorder      = dry_run ? DryRun::active() : nullptr;
        const bool plan_workspace = recorder && recorder->plan_workspace;
        return session_.workspace_.measure(graph, external_backend, assign_nodes, !is_multi_device() && !plan_workspace,
                                           external_outputs != nullptr, ensure_host_memory, plan_workspace);
    }

    std::vector<ExecutionSession::DryRunSegment> GraphExecution::measure_segments(ggml_cgraph* graph, const GraphCutPlan& plan) {
        std::vector<ExecutionSession::DryRunSegment> result;
        auto buffer_type = ggml_backend_get_default_buffer_type(session_.backend_);
        // Cut outputs of earlier segments that later segments still read stay allocated meanwhile.
        std::map<std::string, size_t> live_cuts;
        std::unordered_set<std::string> staged;
        size_t staged_bytes = 0;
        for (const auto& segment : plan.segments) {
            for (auto it = live_cuts.begin(); it != live_cuts.end();) {
                it = segment.live_cut_names.count(it->first) ? std::next(it) : live_cuts.erase(it);
            }
            size_t cache_bytes = 0;
            for (const auto& cut : live_cuts) {
                cache_bytes = add_bytes(cache_bytes, cut.second);
            }
            std::map<std::string, size_t> produced;
            for (size_t i = 0; i < segment.output_node_indices.size(); ++i) {
                auto* output = ggml_graph_cut::output_tensor(graph, segment, i);
                if (output != nullptr && ggml_graph_cut::is_graph_cut_tensor(output) && segment.future_cut_names.count(output->name)) {
                    const size_t bytes     = cache_bytes_for(buffer_type, ggml_graph_cut::cache_source_tensor(output));
                    produced[output->name] = bytes;
                    cache_bytes            = add_bytes(cache_bytes, bytes);
                }
            }
            std::unordered_set<const ggml_tensor*> cache_outputs;
            for (int output_index : segment.output_node_indices) {
                auto tensor = ggml_graph_node(graph, output_index);
                if (ggml_graph_cut::is_graph_cut_tensor(tensor) && segment.future_cut_names.count(tensor->name) &&
                    GraphCutTensorCache::can_bind_output(session_.backend_, tensor)) {
                    cache_outputs.insert(tensor);
                }
            }
            // A real run binds inputs from earlier segments to the cut cache, which detaches them
            // from the nodes that computed them. Detach them for the measurement only.
            struct Detached {
                ggml_tensor* tensor;
                ggml_op op;
                std::array<ggml_tensor*, GGML_MAX_SRC> src;
            };
            std::vector<Detached> detached;
            auto detach = [&](ggml_tensor* tensor) {
                Detached saved{tensor, tensor->op, {}};
                std::copy(std::begin(tensor->src), std::end(tensor->src), saved.src.begin());
                detached.push_back(saved);
                tensor->op = GGML_OP_NONE;
                std::fill(std::begin(tensor->src), std::end(tensor->src), nullptr);
                cache_outputs.insert(tensor);
            };
            for (const auto& input : segment.input_refs) {
                auto* tensor = ggml_graph_cut::input_tensor(graph, input);
                if (input.type == ggml_graph_cut::Segment::INPUT_EXTERNAL) {
                    auto it = shared_inputs_.find(tensor);
                    if (it != shared_inputs_.end() && !live_cuts.count(it->second)) {
                        const size_t bytes   = cache_bytes_for(buffer_type, tensor);
                        produced[it->second] = bytes;
                        cache_bytes          = add_bytes(cache_bytes, bytes);
                    }
                }
                if (input.type != ggml_graph_cut::Segment::INPUT_PREVIOUS_CUT || tensor == nullptr) {
                    continue;
                }
                detach(tensor);
                if (tensor->view_src != nullptr) {
                    auto* root = tensor->view_src;
                    while (root->view_src != nullptr) {
                        root = root->view_src;
                    }
                    if (!cache_outputs.count(root)) {
                        detach(root);
                    }
                }
            }
            struct Restore {
                std::vector<Detached>& tensors;
                ~Restore() {
                    for (auto it = tensors.rbegin(); it != tensors.rend(); ++it) {
                        it->tensor->op = it->op;
                        std::copy(it->src.begin(), it->src.end(), std::begin(it->tensor->src));
                    }
                }
            } restore{detached};
            ggml_context* context = nullptr;
            auto segment_graph    = ggml_graph_cut::build_segment_graph(graph, segment, &context);
            std::unique_ptr<ggml_context, decltype(&ggml_free)> owner(context, ggml_free);
            auto measurement = measure(segment_graph, &cache_outputs, true);
            if (measurement.buffers.empty()) {
                return {};
            }
            // Runner outputs remain pending until the entire graph succeeds.
            staged_bytes = add_bytes(staged_bytes, session_.cache_.pending_bytes(segment_graph, &staged));
            cache_bytes  = add_bytes(cache_bytes, staged_bytes);
            result.push_back({std::move(measurement.buffers), ggml_graph_cut::param_tensors(graph, segment), cache_bytes});
            live_cuts.insert(produced.begin(), produced.end());
        }
        return result;
    }

    ComputeResult GraphExecution::dry_run(DryRun& recorder) {
        auto* graph = task_.graph;
        if (recorder.plan_workspace) {
            if (is_multi_device() || session_.segmented_compute_forced())
                return {GGML_STATUS_ALLOC_FAILED, {}, {}, AllocStatus::DeviceAllocFailed};
            // The first graph only needs to stage the history shapes.
            if (session_.cache_.dry_run_inputs(dry_run_inputs_)) {
                dry_run_inputs_.insert(recorder.external_input.tensor);
                measure(graph, nullptr, true);
            }
            return {GGML_STATUS_SUCCESS, {}, {}, AllocStatus::Success};
        }
        if (!assign_graph_cut_layer_split_backends(graph, true))
            return {};
        const auto params = collect_used_param_tensors(graph);
        DryRunGraph record;
        record.description = task_.description;
        record.backend     = session_.backend_;
        if (manager_ != nullptr) {
            for (auto* param : params) {
                const auto key = manager_->residency().weights_key(param);
                if (key.empty()) {
                    continue;
                }
                auto& bytes = record.weights[key];
                bytes       = add_bytes(bytes, ggml_nbytes(param));
                recorder.add_weight(key, ggml_get_name(param), ggml_nbytes(param));
            }
        }
        auto retained = session_.cache_.dry_run_inputs(dry_run_inputs_);
        if (recorder.external_input.tensor) {
            dry_run_inputs_.insert(recorder.external_input.tensor);
            retained = add_bytes(retained, recorder.external_input.workspace_bytes);
        }
        const auto& plan       = resolve_graph_cut_plan(graph);
        const bool can_segment = session_.can_segment_graph() && !sd_backend_is_cpu(session_.backend_) &&
                                 plan.valid && plan.has_cuts && plan.segments.size() > 1;
        const bool probe_full  = !can_segment || (!session_.segmented_compute_forced() &&
                                                  fits(memory_requests({{session_.backend_, 0}}, retained), params, DeviceMemoryCheck::Reclaimable));
        bool fits_device       = false;
        if (probe_full) {
            record.buffers = measure(graph, nullptr, true).buffers;
            if (!record.buffers.empty()) {
                const auto cache_bytes       = add_bytes(retained, session_.cache_.pending_bytes(graph));
                fits_device                  = manager_ == nullptr || fits(memory_requests(record.buffers, cache_bytes), params, DeviceMemoryCheck::Reclaimable);
                record.buffers.front().bytes = add_bytes(record.buffers.front().bytes, cache_bytes);
            }
        }
        record.segment_buffers = record.buffers;
        if (can_segment) {
            collect_shared_inputs(graph, plan);
            auto& cached = session_.dry_run_segments_;
            // Staged outputs may change independently of the graph layout. Cached segments
            // also borrow parameter pointers, so their leaf bindings must still match.
            if (!session_.cache_.outputs().empty()) {
                cached = {{}, {}, {}, measure_segments(graph, plan)};
            } else {
                auto layout = ggml_graph_cut::graph_layout(graph, true);
                std::vector<ggml_tensor*> leaves;
                for (int i = 0; i < ggml_graph_cut::leaf_count(graph); ++i) {
                    auto* leaf = ggml_graph_cut::leaf_tensor(graph, i);
                    leaves.push_back(leaf);
                    layout.push_back(dry_run_inputs_.count(leaf));
                    layout.push_back(shared_inputs_.count(leaf));
                }
                if (cached.segments.empty() || cached.layout != layout || cached.cut_markers != plan.cut_markers || cached.leaves != leaves) {
                    cached = {std::move(layout), plan.cut_markers, std::move(leaves), measure_segments(graph, plan)};
                }
            }
            auto segments_fit = [&](const auto& segments) {
                return !segments.empty() && std::all_of(segments.begin(), segments.end(), [&](const auto& segment) {
                    return !manager_ || fits(memory_requests(segment.buffers, add_bytes(retained, segment.cache_bytes)),
                                             segment.params, DeviceMemoryCheck::Reclaimable);
                });
            };
            bool fit = segments_fit(cached.segments);
            if (!fit && !shared_inputs_.empty()) {
                shared_inputs_.clear();
                cached = {{}, {}, {}, measure_segments(graph, plan)};
                fit    = segments_fit(cached.segments);
            }
            std::vector<BackendBufferSize> peak;
            for (const auto& segment : cached.segments) {
                const auto cache_bytes = add_bytes(retained, segment.cache_bytes);
                auto buffers           = segment.buffers;
                buffers.front().bytes  = add_bytes(buffers.front().bytes, cache_bytes);
                if (peak.empty()) {
                    peak = std::move(buffers);
                    continue;
                }
                for (size_t i = 0; i < peak.size() && i < buffers.size(); ++i) {
                    peak[i].bytes = std::max(peak[i].bytes, buffers[i].bytes);
                }
            }
            if (!peak.empty()) {
                record.segment_buffers = std::move(peak);
                if (record.buffers.empty()) {
                    record.buffers = record.segment_buffers;
                }
            }
            fits_device = fits_device || fit;
        }
        // A real run fails to allocate when no layout fits, and callers with a fallback, such as
        // tiling, retry with less work. Other callers may not handle a failure, and a real run
        // may still succeed once auto-fit has placed the models, so the dry run goes on.
        if (!fits_device && (task_.capacity_failure_recoverable || DryRun::fallback_available())) {
            record_failure(AllocStatus::DeviceAllocFailed);
            return {last_compute_status_, {}, {}, failure_};
        }
        if (record.buffers.empty()) {
            return {GGML_STATUS_ALLOC_FAILED, {}, {}, AllocStatus::AllocFailed};
        }
        recorder.record(std::move(record));
        return {GGML_STATUS_SUCCESS, {}, {}, AllocStatus::Success};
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
            requests.back().recoverable              = task_.capacity_failure_recoverable;
            requests.back().can_retry_with_less_work = task_.capacity_failure_recoverable;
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
        if (session_.layer_split_enabled_ && DryRun::active()) {
            // Residency still reflects the last real run, or the primary device on first use.
            std::map<ggml_backend_t, std::vector<ggml_tensor*>> assigned;
            for (auto* param : params) {
                assigned[assigned_backend(param)].push_back(param);
            }
            for (auto request : requests) {
                request.planned_placement = true;
                if (!manager->residency().fits_compute_backend_capacity(request, assigned[request.compute_backend], check))
                    return false;
            }
            return true;
        }
        for (const auto& request : requests) {
            if (!manager->residency().fits_compute_backend_capacity(request, params, check)) {
                return false;
            }
        }
        return true;
    }

    bool GraphExecution::execute_segment(ggml_cgraph* graph, int n_threads, SegmentWeightPipeline& weights, bool defer_sync) {
        if (sd_backend_is_cpu(session_.backend_)) {
            sd_backend_cpu_set_n_threads(session_.backend_, n_threads);
        }
        if (session_.workspace_.cpu_backend() != nullptr) {
            sd_backend_cpu_set_n_threads(session_.workspace_.cpu_backend(), n_threads);
        }
        auto scheduler = session_.workspace_.scheduler();
        GGML_ASSERT(scheduler != nullptr);
        ggml_backend_sched_set_eval_callback(scheduler, sd_get_backend_eval_callback(), sd_get_backend_eval_callback_data());
#ifndef SD_USE_UPSTREAM_GGML
        struct BeforeComputeCallback {
            ggml_backend_t backend;
            SegmentWeightPipeline& weights;
            bool invoked = false;
        } before_compute{session_.backend_, weights};
        ggml_backend_sched_set_compute_callback(
            scheduler, [](ggml_backend_t backend, void* data) {
                auto& hook = *static_cast<BeforeComputeCallback*>(data);
                if (backend == hook.backend && !hook.invoked) {
                    hook.invoked = true;
                    hook.weights.submit_queued(sd::weights::UploadPhase::BeforeCompute);
                }
            },
            &before_compute);
#else
        weights.submit_queued(sd::weights::UploadPhase::BeforeCompute);
#endif
        const bool model_prefetch = session_.prefetch_enabled_ && manager_ && !is_multi_device();
        if (model_prefetch && sd_backend_is_cpu(session_.backend_))
            manager_->residency().prefetch_next_model();
        const auto status = ggml_backend_sched_graph_compute_async(scheduler, graph);
#ifndef SD_USE_UPSTREAM_GGML
        ggml_backend_sched_set_compute_callback(scheduler, nullptr, nullptr);
#endif
        if (status == GGML_STATUS_SUCCESS) {
            // Pageable uploads fill host staging buffers on this thread.
            weights.submit_queued(sd::weights::UploadPhase::AfterCompute);
            if (model_prefetch && !sd_backend_is_cpu(session_.backend_))
                manager_->residency().prefetch_next_model();
            if (defer_sync)
                return true;
        }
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
        const auto params          = collect_used_param_tensors(graph);
        const auto& cached_plan    = resolve_graph_cut_plan(graph);
        auto manager               = manager_;
        const bool can_segment     = session_.can_segment_graph() && !sd_backend_is_cpu(session_.backend_) &&
                                     cached_plan.valid && cached_plan.has_cuts && cached_plan.segments.size() > 1;
        const bool force_segmented = can_segment && session_.segmented_compute_forced();
        // Skip the whole-graph probe when the same layout still exceeds the budget.
        // A fit always needs a fresh measurement with the current tensor bindings.
        const bool use_hint = can_segment && !is_multi_device();
        const size_t hint   = use_hint ? cached_plan.full_graph_bytes_hint : 0;
        bool segmented      = force_segmented || (can_segment && !fits(memory_requests({{session_.backend_, hint}}, 0), params, DeviceMemoryCheck::Reclaimable));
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
                    // Host-only inputs can measure as zero on the device before execution pins their consumers.
                    if (request.pending_allocation_bytes != 0 || (full_measurement.buffers.front().bytes == 0 && !cached_plan.shared_inputs.empty())) {
                        request.pending_allocation_bytes = add_bytes(request.pending_allocation_bytes, planning_headroom);
                    }
                }
                segmented = !fits(requests, params, DeviceMemoryCheck::Reclaimable);
                if (use_hint)
                    cached_plan.full_graph_bytes_hint = segmented ? full_measurement.buffers.front().bytes : 0;
            }
        }
        const size_t planned = session_.workspace_.planned_bytes();
        const bool growing   = !segmented && planned > full_measurement.buffers.front().bytes;
        // With multiple allocations, a larger total does not guarantee every chunk fits.
        const bool multi_buffer = growing && planned > ggml_backend_get_max_size(session_.backend_);
        ggml_graph_cut::Plan monolithic_plan;
        if (!segmented) {
            monolithic_plan.segments.emplace_back();
            auto& segment      = monolithic_plan.segments.back();
            segment.group_name = "graph";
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
        if (segmented) {
            collect_shared_inputs(graph, plan);
        }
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
        size_t ready = segment_progress.active() ? weights.ready_prefix(0) : 0;
        segment_progress.weights_ready(ready);

        std::map<ggml_backend_t, size_t> peak_compute_bytes;
        auto track_compute_buffer = [&](ggml_backend_t backend) {
            if (backend != nullptr) {
                auto& peak = peak_compute_bytes[backend];
                peak       = std::max(peak, session_.workspace_.bytes(backend));
            }
        };
        const bool ordered = segmented && ggml_backend_supports_ordered_submissions(session_.backend_);
        auto release_cuts  = [&](CachedTensors unused) {
            if (!unused.empty() && manager && ordered) {
                // The old pool limit counts these buffers as live. Refresh it before
                // returning them, including the last segment's inputs at a step boundary.
                manager->residency().trim_buffer_pool(memory_requests({{session_.backend_, 0}}, 0).front(), {});
            }
        };
        const bool overlap = ordered && task_.debug_tensors.empty() && session_.cache_.outputs().empty();
        CachedTensors unused_cut_outputs;
        using GraphContext = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
        struct SegmentCleanup {
            GraphExecution& runner;
            SegmentWeightPipeline& weights;
            SegmentProgressScope& progress;
            GraphContext context{nullptr, ggml_free};
#ifndef SD_USE_UPSTREAM_GGML
            struct Pending {
                std::shared_ptr<ggml_backend_submission> submission;
                std::vector<ggml_tensor*> leases;
                GraphContext context{nullptr, ggml_free};
                size_t completed = 0;
            };
            std::deque<Pending> pending;

            bool defer(size_t completed) {
                pending.emplace_back();
                auto& item      = pending.back();
                auto& workspace = runner.session_.workspace_;
                auto* ticket    = workspace.defer_segment();
                if (!ticket) {
                    pending.pop_back();
                    return false;
                }
                item.submission.reset(ticket, ggml_backend_submission_free);
                const std::shared_ptr<ggml_backend_event> event(item.submission, ggml_backend_submission_event(ticket));
                item.leases = weights.take_leases();
                if (runner.manager_ && runner.manager_->residency().release_after(item.leases, runner.session_.backend_, event))
                    item.leases.clear();
                item.context   = std::move(context);
                item.completed = completed;
                // The next LoRA merge may need to reclaim this segment's
                // entire allocation before it can even build its own graph.
                if (!item.leases.empty())
                    collect(true);
                return true;
            }

            void retire() {
                auto& item = pending.front();
                // A queued upload can still own an alias to the submission event.
                if (item.submission.use_count() > 1 && !ggml_backend_submission_ready(item.submission.get()))
                    ggml_backend_event_synchronize(ggml_backend_submission_event(item.submission.get()));
                item.submission.reset();
                if (runner.manager_)
                    runner.manager_->residency().release(item.leases);
                const auto completed = item.completed;
                pending.pop_front();
                progress.computed(completed);
            }

            void collect(bool drain = false) {
                while (!pending.empty() && (drain || ggml_backend_submission_ready(pending.front().submission.get())))
                    retire();
            }
#else
            bool defer(size_t) { return false; }
            void collect(bool = false) {}
#endif

            bool finish() {
                const bool ok = runner.session_.workspace_.segment_end();
                collect(true);
                weights.segment_end();
                context.reset();
                runner.sync_runtime_residency();
                return ok;
            }

            ~SegmentCleanup() {
                collect(true);
                if (runner.session_.workspace_.active() && !finish()) {
                    runner.last_compute_status_ = GGML_STATUS_FAILED;
                    runner.failure_             = AllocStatus::Failed;
                }
            }
        } active{*this, weights, segment_progress};

        for (size_t next = 0; next < plan.segments.size();) {
            const size_t index  = next++;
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
            unused_cut_outputs = session_.cut_cache_.prune(segment.live_cut_names);
            bindings.reset(segment);
            if (!bindings.bind_cached_inputs(segment, task_.description.c_str())) {
                return fail_segment("input binding");
            }
            ggml_context* segment_context = nullptr;
            auto segment_graph            = segmented
                                                ? ggml_graph_cut::build_segment_graph(graph, segment, &segment_context)
                                                : graph;
            GraphContext context(segment_context, ggml_free);

            std::vector<ggml_tensor*> shared;
            size_t input_bytes = 0;
            if (!shared_inputs_.empty()) {
                auto type = ggml_backend_get_default_buffer_type(session_.backend_);
                for (int i = 0; i < ggml_graph_cut::leaf_count(segment_graph); ++i) {
                    auto* leaf = ggml_graph_cut::leaf_tensor(segment_graph, i);
                    if (auto it = shared_inputs_.find(leaf); it != shared_inputs_.end()) {
                        shared.push_back(leaf);
                        if (!session_.cut_cache_.get(it->second)) {
                            input_bytes = add_bytes(input_bytes, cache_bytes_for(type, leaf));
                        }
                    }
                }
            }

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
            if (!session_.workspace_.active())
                release_cuts(std::move(unused_cut_outputs));
            auto measurement = segmented ? measure(segment_graph, &cache_outputs) : full_measurement;
            if (session_.workspace_.active()) {
                // A host write to the arena, or returning a cut to the general
                // buffer pool, cannot be ordered by the compute stream alone.
                bool host_input = input_bytes != 0;
                for (int i = 0; !host_input && i < ggml_graph_cut::leaf_count(segment_graph); ++i) {
                    auto* leaf = ggml_graph_cut::leaf_tensor(segment_graph, i);
                    host_input = task_.inputs.count(leaf) && !shared_inputs_.count(leaf);
                }
                for (int i = 0; !host_input && i < ggml_graph_n_nodes(segment_graph); ++i)
                    host_input = task_.inputs.count(ggml_graph_node(segment_graph, i)) != 0;
                if (!host_input && unused_cut_outputs.empty() && active.defer(index)) {
                    active.collect();
                } else {
                    if (!active.finish()) {
                        last_compute_status_ = GGML_STATUS_FAILED;
                        return fail_segment("previous segment synchronization");
                    }
                    segment_progress.computed(index);
                    release_cuts(std::move(unused_cut_outputs));
                }
            }
            active.context = std::move(context);
            if (!session_.workspace_.prepare(measurement)) {
                last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
                return fail_segment("workspace preparation");
            }
            // The extension plan takes its scratch from the pool only at dispatch.
            // Check it out before capacity checks count it as both idle and pending.
            std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> scratch(nullptr, ggml_backend_buffer_free);
            const auto& primary   = measurement.buffers.front();
            auto checkout_scratch = [&]() {
                scratch.reset(sd_backend_try_alloc_buffer_from_cache(ggml_backend_get_default_buffer_type(primary.backend), primary.scratch_bytes));
            };
            auto return_scratch = [&]() {
                auto device = ggml_backend_get_device(primary.backend);
                size_t free_bytes, total_bytes, cached_bytes;
                sd_backend_get_buffer_cache_memory(device, free_bytes, total_bytes, cached_bytes);
                sd_backend_set_buffer_cache_limit(device, add_bytes(cached_bytes, primary.scratch_bytes));
                scratch.reset();
            };
            if (primary.scratch_bytes && primary.bytes - primary.scratch_bytes == session_.workspace_.bytes(primary.backend) &&
                sd_backend_is(primary.backend, "CUDA") && manager && manager->residency().weights_ready(weights.params(index))) {
                checkout_scratch();
            }
            const size_t cut_bytes = last ? 0 : session_.cut_cache_.estimate_output_bytes(graph, segment);
            size_t new_cache_bytes = add_bytes(input_bytes, add_bytes(cut_bytes, session_.cache_.pending_bytes(segment_graph)));
            auto ensure_capacity   = [&]() {
                sync_runtime_residency();
                auto requests = memory_requests(measurement.buffers, new_cache_bytes);
                if (scratch && !session_.workspace_.active()) {
                    requests.front().reused_buffer_bytes = primary.scratch_bytes;
                }
                if (manager != nullptr) {
                    for (const auto& request : requests) {
                        manager->residency().trim_buffer_pool(request, weights.params(index));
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
#ifndef SD_USE_UPSTREAM_GGML
                while (!active.pending.empty()) {
                    active.retire();
                    if (weights.ensure_segment_capacity(index, quiet_requests, nullptr) == AllocStatus::Success)
                        return AllocStatus::Success;
                }
#endif
                if (session_.workspace_.release_excess(measurement)) {
                    sync_runtime_residency();
                    requests = memory_requests(measurement.buffers, new_cache_bytes);
                }
                if (!shared_inputs_.empty() && !fits(requests, weights.params(index), DeviceMemoryCheck::Reclaimable)) {
                    return AllocStatus::DeviceAllocFailed;
                }
                return weights.ensure_segment_capacity(index, requests, &device_memory_error_);
            };
            // Keeping an input across a gap can crowd out the next segment. Retry only
            // the unsubmitted segment, preserving all computed cuts.
            auto retry_or_record_failure = [&](AllocStatus status) {
                if (status != AllocStatus::DeviceAllocFailed || shared_inputs_.empty()) {
                    record_failure(status);
                    return false;
                }
                if (!active.finish()) {
                    record_failure(AllocStatus::Failed);
                    return false;
                }
                bindings.restore();
                for (auto* output : cache_outputs) {
                    session_.cut_cache_.erase(output->name);
                }
                for (const auto& input : shared_inputs_) {
                    session_.cut_cache_.erase(input.second);
                }
                shared_inputs_.clear();
                device_memory_error_.clear();
                next = index;
                LOG_DEBUG("%s retrying segment %zu without shared inputs", task_.description.c_str(), index + 1);
                return true;
            };
            const auto prepared = weights.segment_start(index, ensure_capacity, session_.prefetch_enabled_ && !is_multi_device());
            if (prepared != AllocStatus::Success) {
                if (retry_or_record_failure(prepared)) {
                    continue;
                }
                return fail_segment("weight preparation");
            }
            if (segment_progress.active() && index >= ready) {
                ready = weights.ready_prefix(index + 1);
                segment_progress.weights_ready(ready);
            }
            // Preparing weights can execute LoRA graphs and reclaim an idle workspace.
            if (!session_.workspace_.prepare(measurement)) {
                last_compute_status_ = GGML_STATUS_ALLOC_FAILED;
                return fail_segment("workspace preparation");
            }
            const auto capacity = ensure_capacity();
            if (capacity != AllocStatus::Success) {
                if (retry_or_record_failure(capacity)) {
                    continue;
                }
                return fail_segment("workspace capacity check");
            }
            // The retained scheduler size includes the previous plan's scratch. Even
            // an exact match can require arena growth, so let allocations trim the pool.
            const bool had_cached_scratch = scratch != nullptr;
            if (had_cached_scratch) {
                return_scratch();
            }
            auto input_status = AllocStatus::Success;
            for (auto* leaf : shared) {
                input_status = session_.cut_cache_.bind_input(shared_inputs_.at(leaf), leaf, task_.inputs.at(leaf));
                if (input_status != AllocStatus::Success) {
                    break;
                }
            }
            if (input_status != AllocStatus::Success) {
                if (retry_or_record_failure(input_status)) {
                    continue;
                }
                return fail_segment("shared input allocation");
            }
            const auto bound = session_.cut_cache_.bind_outputs(cache_outputs);
            if (bound != AllocStatus::Success) {
                if (retry_or_record_failure(bound)) {
                    continue;
                }
                return fail_segment("output cache allocation");
            }
            new_cache_bytes       = add_bytes(last ? 0 : session_.cut_cache_.estimate_output_bytes(graph, segment), session_.cache_.pending_bytes(segment_graph));
            const size_t required = measurement.buffers.front().bytes;
            if (growing && !multi_buffer &&
                fits(memory_requests({{session_.backend_, planned}}, new_cache_bytes), weights.params(index), DeviceMemoryCheck::Inspect)) {
                LOG_DEBUG("reserving %.2f MiB for subsequent graphs", planned / (1024.0 * 1024.0));
                measurement.buffers.front().bytes = planned;
            }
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
                return manager == nullptr || manager->residency().ensure_host_memory(bytes, weights.params(index), device_commit, require_available);
            };
            const auto allocated = session_.workspace_.allocate(
                segment_graph, measurement, [&](ggml_backend_sched_t scheduler, ggml_cgraph* current) { pin_multi_device_nodes(scheduler, current); },
                ensure_host_memory);
            measurement.buffers.front().bytes = required;
            if (allocated != AllocStatus::Success) {
                if (retry_or_record_failure(allocated)) {
                    continue;
                }
                return fail_segment("workspace allocation");
            }
            if (had_cached_scratch) {
                checkout_scratch();
            }
            for (const auto& size : measurement.buffers) {
                track_compute_buffer(size.backend);
            }
            if (session_.workspace_.scheduler() != nullptr) {
                track_compute_buffer(session_.workspace_.cpu_backend());
            }
            const auto allocated_capacity = ensure_capacity();
            if (allocated_capacity != AllocStatus::Success) {
                if (retry_or_record_failure(allocated_capacity)) {
                    continue;
                }
                return fail_segment("allocated capacity check");
            }
            copy_data_to_backend_tensor(segment_graph);
            auto scheduler        = session_.workspace_.scheduler();
            const bool defer_sync = overlap && !last && !sd_get_backend_eval_callback() && new_cache_bytes == 0 &&
                                    !cache_outputs.empty() && cache_outputs.size() == segment.output_node_indices.size() &&
                                    ggml_backend_sched_get_n_splits(scheduler) == 1 &&
                                    ggml_backend_sched_get_tensor_backend(scheduler, ggml_graph_node(graph, segment.output_node_indices.front())) == session_.backend_;
            // A resident successor leaves only file read-ahead to plan. Keep the
            // early upload slot for successors that still need device transfers.
            const bool prefetch       = segmented && session_.prefetch_enabled_ && !last;
            const bool defer_prefetch = prefetch && defer_sync && !weights.params(index + 1).empty() &&
                                        manager && manager->residency().weights_ready(weights.params(index + 1));
            auto enqueue              = [&]() {
                weights.enqueue_ahead(index, memory_requests(measurement.buffers, new_cache_bytes).front());
            };
            if (prefetch && !defer_prefetch)
                enqueue();
            if (scratch) {
                // The scheduler now accounts for the scratch. Return it through the
                // exact-size pool immediately before the extension requests it.
                return_scratch();
                LOG_DEBUG("%s returning %.2f MiB of cached scratch for segment %zu", task_.description.c_str(),
                          primary.scratch_bytes / (1024.0 * 1024.0), index + 1);
            }
            LOG_DEBUG("%s executing segment %zu/%zu: %s", task_.description.c_str(),
                      index + 1, plan.segments.size(), segment.group_name.c_str());
            if (!execute_segment(segment_graph, n_threads, weights, defer_sync)) {
                return fail_segment("execution");
            }
            if (defer_prefetch)
                enqueue();
            if (defer_sync)
                continue;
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
            bindings.restore();
            if (!active.finish()) {
                last_compute_status_ = GGML_STATUS_FAILED;
                return fail_segment("workspace synchronization");
            }
            segment_progress.computed(index + 1);
            // Final outputs and callbacks can still refer to cuts until this point.
            if (last) {
                release_cuts(session_.cut_cache_.prune(segment.future_cut_names));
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
        if (multi_buffer && sd_backend_is(session_.backend_, "Vulkan")) {
            // Vulkan can report the old buffers as resident well after destruction.
            // Allow the same bounded reclamation interval as the residency manager.
            auto device = ggml_backend_get_device(session_.backend_);
            size_t available, total;
            ggml_backend_dev_memory(device, &available, &total);
            const auto target = std::min(total, add_bytes(available, session_.workspace_.bytes(session_.backend_)));
            if (!session_.workspace_.release()) {
                record_failure(AllocStatus::Failed);
                return false;
            }
            sync_runtime_residency();
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
            while (std::chrono::steady_clock::now() < deadline) {
                ggml_backend_dev_memory(device, &available, &total);
                if (available >= target)
                    break;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        return true;
    }

    ExecutionSession::ExecutionSession(ggml_backend_t backend, const std::shared_ptr<DeviceResidencyManager>& manager)
        : backend_(backend),
          residency_manager_(manager),
          cache_(backend),
          cut_cache_(backend),
          workspace_(backend),
          segmented_compute_(manager ? manager->segmented_compute_mode() : SD_SEGMENTED_COMPUTE_AUTO),
          prefetch_enabled_(manager && manager->prefetch_enabled()) {
        GGML_ASSERT(backend_ != nullptr);
    }

    bool ExecutionSession::started() const {
        const auto* dry_run = DryRun::active();
        return dry_run ? dry_run_id_ == dry_run->id() : started_;
    }

    void ExecutionSession::end_dry_run() {
        GGML_ASSERT(DryRun::active());
        cache_.clear();
        dry_run_segments_ = {};
        dry_run_id_       = 0;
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
        GGML_ASSERT(manager == nullptr || manager->execution_engine().get() == this);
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
            manager->residency().register_runtime_owner(session.owner_id());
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
            std::vector<ggml_tensor*> params(session.params_.begin(), session.params_.end());
            manager->residency().evict_session_copies(params);
            manager->residency().remove_runtime_owner(session.owner_id());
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
            auto& residency = manager->residency();
            residency.update_runtime_residency(session.owner_id(), session.backend_, session.resident_bytes(session.backend_));
            for (auto backend : session.extra_backends_) {
                residency.update_runtime_residency(session.owner_id(), backend, session.resident_bytes(backend));
            }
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

    bool ExecutionEngine::release_idle_workspaces(uintptr_t owner_id, const std::function<bool()>& fits) {
        for (auto& entry : sessions_) {
            auto& session = *entry.second;
            if (session.owner_id() != owner_id && !session.executing_ && session.workspace_.release()) {
                sync_residency(session);
                if (fits()) {
                    return true;
                }
            }
        }
        return false;
    }

    void ExecutionEngine::clear_cache(ExecutionSession& session) {
        session.cache_.clear();
        if (DryRun::active() == nullptr) {
            sync_residency(session);
        }
    }

    ComputeResult ExecutionEngine::dry_run(ExecutionSession& session, const ComputeTask& task, DryRun& recorder) {
        if (session.executing_ || task.graph == nullptr) {
            return {};
        }
        if (session.dry_run_id_ != recorder.id()) {
            session.dry_run_segments_ = {};
            session.dry_run_id_       = recorder.id();
        }
        struct Restore {
            ExecutionSession& session;
            decltype(session.params_) params;
            decltype(session.weight_assignments_) weights;
            decltype(session.node_assignments_) nodes;
            ~Restore() {
                session.params_             = std::move(params);
                session.weight_assignments_ = std::move(weights);
                session.node_assignments_   = std::move(nodes);
            }
        } restore{session, session.params_, session.weight_assignments_, std::move(session.node_assignments_)};
        GraphExecution execution(*this, session, task);
        return execution.dry_run(recorder);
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
        // Backend cleanup can throw before the runner's guard discards the graph.
        struct ExecutionGuard {
            bool& executing;
            ~ExecutionGuard() { executing = false; }
        } guard{session.executing_};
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
        sync_residency(session);
        return result;
    }
}

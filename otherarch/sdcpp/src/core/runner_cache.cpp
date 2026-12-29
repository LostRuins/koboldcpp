#include "core/runner_cache.h"

#include <algorithm>
#include <iterator>
#include <unordered_set>

#include "core/dry_run.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_graph_cut.h"
#include "core/util.h"
#include "ggml-alloc.h"

namespace sd {
    static std::unordered_set<const ggml_tensor*> cache_graph_tensors(ggml_cgraph* graph) {
        std::unordered_set<const ggml_tensor*> tensors;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            tensors.insert(ggml_graph_node(graph, i));
        }
        for (int i = 0; i < ggml_graph_cut::leaf_count(graph); ++i) {
            tensors.insert(ggml_graph_cut::leaf_tensor(graph, i));
        }
        return tensors;
    }

    CachedTensor::~CachedTensor() {
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
    }

    std::unique_ptr<CachedTensor> CachedTensor::allocate(ggml_backend_t backend, const std::string& name, ggml_tensor* source, AllocStatus& status, bool reuse_only) {
        status         = AllocStatus::AllocFailed;
        auto entry     = std::make_unique<CachedTensor>();
        entry->context = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
        if (entry->context == nullptr) {
            return nullptr;
        }
        entry->tensor = ggml_dup_tensor(entry->context, source);
        // Cut views are rebound with their original strides and offsets.
        std::copy(std::begin(source->nb), std::end(source->nb), std::begin(entry->tensor->nb));
        ggml_set_name(entry->tensor, name.c_str());
        auto buft = ggml_backend_get_default_buffer_type(backend);
        if (buft == nullptr) {
            status = AllocStatus::Failed;
            return nullptr;
        }
        if (reuse_only) {
            const auto bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, entry->tensor), ggml_backend_buft_get_alignment(buft));
            entry->buffer    = sd_backend_try_alloc_buffer_from_cache(buft, bytes);
            if (entry->buffer == nullptr) {
                return nullptr;
            }
            auto allocator = ggml_tallocr_new(entry->buffer);
            if (ggml_tallocr_alloc(&allocator, entry->tensor) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
        } else {
#ifdef SD_USE_UPSTREAM_GGML
            entry->buffer = ggml_backend_alloc_ctx_tensors_from_buft(entry->context, buft);
#else
            entry->buffer = ggml_backend_buft_alloc_buffer_n(buft, &entry->tensor, 1);
#endif
            if (entry->buffer == nullptr) {
                status = backend_alloc_failure(backend);
                return nullptr;
            }
        }
        status = AllocStatus::Success;
        return entry;
    }

    std::unique_ptr<CachedTensor> CachedTensor::copy(ggml_backend_t backend,
                                                     const std::string& name,
                                                     ggml_tensor* source,
                                                     AllocStatus& status) {
        status = AllocStatus::Failed;
        if (ggml_graph_cut::tensor_buffer(source) == nullptr) {
            return nullptr;
        }
        auto entry = allocate(backend, name, source, status);
        if (entry == nullptr) {
            return nullptr;
        }
        if (source->view_src != nullptr || !ggml_is_contiguous(source) || source->buffer == nullptr) {
            std::vector<uint8_t> data(ggml_nbytes(source));
            ggml_backend_tensor_get(source, data.data(), 0, data.size());
            ggml_backend_tensor_set(entry->tensor, data.data(), 0, data.size());
        } else {
            ggml_backend_tensor_copy(source, entry->tensor);
        }
        return entry;
    }

    static ggml_tensor* cached_tensor(const CachedTensors& tensors, const std::string& name) {
        auto entry = tensors.find(name);
        return entry == tensors.end() ? nullptr : entry->second->tensor;
    }

    static size_t resident_bytes(const CachedTensors& tensors, ggml_backend_dev_t device) {
        size_t bytes = 0;
        for (const auto& entry : tensors) {
            auto buffer = entry.second->buffer;
            if (!ggml_backend_buffer_is_host(buffer) &&
                ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer)) == device) {
                const size_t size = ggml_backend_buffer_get_size(buffer);
                bytes             = size > SIZE_MAX - bytes ? SIZE_MAX : bytes + size;
            }
        }
        return bytes;
    }

    const CachedTensors* RunnerCache::active_dry_run() const {
        const auto* dry_run = DryRun::active();
        return dry_run != nullptr && dry_run->id() == dry_run_id_ ? &dry_run_ : nullptr;
    }

    ggml_tensor* RunnerCache::get(const std::string& name) const {
        if (const auto* shapes = active_dry_run()) {
            if (auto tensor = cached_tensor(*shapes, name)) {
                return tensor;
            }
        }
        return cached_tensor(committed_, name);
    }

    bool RunnerCache::empty() const {
        const auto* shapes = active_dry_run();
        return committed_.empty() && (shapes == nullptr || shapes->empty());
    }

    void RunnerCache::stage(const std::string& name, ggml_tensor* tensor) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
            outputs_[name] = tensor;
        }
    }

    size_t RunnerCache::dry_run_inputs(std::unordered_set<const ggml_tensor*>& inputs) const {
        const auto* shapes = active_dry_run();
        if (!shapes || shapes->empty())
            return 0;
        auto buft    = ggml_backend_get_default_buffer_type(backend_);
        size_t bytes = 0;
        for (const auto& entry : *shapes) {
            auto* tensor = entry.second->tensor;
            inputs.insert(tensor);
            const size_t size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, tensor), ggml_backend_buft_get_alignment(buft));
            bytes             = size > SIZE_MAX - bytes ? SIZE_MAX : bytes + size;
        }
        return bytes;
    }

    size_t RunnerCache::pending_bytes(ggml_cgraph* graph, std::unordered_set<std::string>* staged) const {
        if (outputs_.empty()) {
            return 0;
        }
        auto tensors = cache_graph_tensors(graph);
        auto buft    = ggml_backend_get_default_buffer_type(backend_);
        size_t bytes = 0;
        for (const auto& output : outputs_) {
            if (pending_.count(output.first) || !tensors.count(output.second) || (staged && !staged->insert(output.first).second)) {
                continue;
            }
            const size_t size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, output.second),
                                         ggml_backend_buft_get_alignment(buft));
            bytes             = size > SIZE_MAX - bytes ? SIZE_MAX : bytes + size;
        }
        return bytes;
    }

    size_t RunnerCache::resident_bytes(ggml_backend_dev_t device) const {
        const size_t committed = sd::resident_bytes(committed_, device);
        const size_t pending   = sd::resident_bytes(pending_, device);
        return pending > SIZE_MAX - committed ? SIZE_MAX : committed + pending;
    }

    AllocStatus RunnerCache::capture(ggml_cgraph* graph) {
        if (outputs_.empty()) {
            return AllocStatus::Success;
        }
        const auto tensors = cache_graph_tensors(graph);
        for (const auto& output : outputs_) {
            if (pending_.count(output.first) || !tensors.count(output.second)) {
                continue;
            }
            GGML_ASSERT(ggml_is_contiguous(output.second));
            AllocStatus status;
            auto entry = CachedTensor::copy(backend_, output.first, output.second, status);
            if (entry == nullptr) {
                return status;
            }
            pending_[output.first] = std::move(entry);
        }
        ggml_backend_synchronize(backend_);
        return AllocStatus::Success;
    }

    void RunnerCache::graph_end(bool success) {
        // Graph inputs can still reference the previous generation until graph end.
        if (success) {
            for (auto& entry : pending_) {
                committed_[entry.first] = std::move(entry.second);
            }
        }
        pending_.clear();
        outputs_.clear();
    }

    void RunnerCache::dry_run_end(ggml_cgraph* graph) {
        const auto* dry_run = DryRun::active();
        GGML_ASSERT(dry_run != nullptr);
        if (dry_run_id_ != dry_run->id()) {
            dry_run_.clear();
            dry_run_id_ = dry_run->id();
        }
        const auto tensors = outputs_.empty() ? std::unordered_set<const ggml_tensor*>{} : cache_graph_tensors(graph);
        for (const auto& output : outputs_) {
            if (!tensors.count(output.second)) {
                continue;
            }
            auto entry     = std::make_unique<CachedTensor>();
            entry->context = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
            GGML_ASSERT(entry->context != nullptr);
            entry->tensor = ggml_dup_tensor(entry->context, output.second);
            ggml_set_name(entry->tensor, output.first.c_str());
            dry_run_[output.first] = std::move(entry);
        }
    }

    void RunnerCache::clear() {
        graph_end(false);
        dry_run_.clear();
        if (DryRun::active() == nullptr) {
            committed_.clear();
        }
    }

    ggml_tensor* GraphCutTensorCache::get(const std::string& name) const {
        return cached_tensor(tensors_, name);
    }

    AllocStatus GraphCutTensorCache::bind_input(const std::string& key, ggml_tensor* input, const void* data) {
        auto* cached = get(key);
        if (cached == nullptr) {
            AllocStatus status;
            auto entry = CachedTensor::allocate(backend_, key, input, status);
            if (!entry) {
                return status;
            }
            cached = entry->tensor;
            ggml_backend_tensor_set(cached, data, 0, ggml_nbytes(input));
            tensors_.emplace(key, std::move(entry));
        }
        input->buffer = cached->buffer;
        input->data   = cached->data;
        input->extra  = cached->extra;
        return AllocStatus::Success;
    }

    size_t GraphCutTensorCache::resident_bytes(ggml_backend_dev_t device) const {
        return sd::resident_bytes(tensors_, device);
    }

    bool GraphCutTensorCache::can_bind_output(ggml_backend_t backend, const ggml_tensor* tensor) {
        return tensor != nullptr && tensor->view_src == nullptr && tensor->op != GGML_OP_NONE &&
               ggml_is_contiguous(tensor) && ggml_backend_supports_op(backend, tensor);
    }

    AllocStatus GraphCutTensorCache::bind_outputs(const std::unordered_set<const ggml_tensor*>& outputs, CachedTensors* unused_outputs) {
        for (const ggml_tensor* output : outputs) {
            auto tensor       = const_cast<ggml_tensor*>(output);
            const auto cached = get(tensor->name);
            if (cached != nullptr && tensor->buffer == cached->buffer && tensor->data == cached->data) {
                continue;
            }
            std::unique_ptr<CachedTensor> entry;
            if (unused_outputs != nullptr) {
                auto match = std::find_if(unused_outputs->begin(), unused_outputs->end(), [&](const auto& item) {
                    const auto* previous = item.second->tensor;
                    return tensor->type == previous->type && ggml_are_same_shape(tensor, previous) &&
                           std::equal(std::begin(tensor->nb), std::end(tensor->nb), std::begin(previous->nb));
                });
                if (match != unused_outputs->end()) {
                    entry = std::move(match->second);
                    unused_outputs->erase(match);
                    ggml_set_name(entry->tensor, tensor->name);
                }
            }
            if (entry == nullptr) {
                AllocStatus status;
                entry = CachedTensor::allocate(backend_, tensor->name, tensor, status, unused_outputs != nullptr);
                if (entry == nullptr) {
                    if (unused_outputs != nullptr) {
                        continue;
                    }
                    return status;
                }
            }
            tensor->buffer         = entry->tensor->buffer;
            tensor->data           = entry->tensor->data;
            tensor->extra          = entry->tensor->extra;
            tensors_[tensor->name] = std::move(entry);
        }
        return AllocStatus::Success;
    }

    size_t GraphCutTensorCache::estimate_output_bytes(
        ggml_cgraph* graph,
        const ggml_graph_cut::Segment& segment) const {
        ggml_backend_buffer_type_t buffer_type =
            ggml_backend_get_default_buffer_type(backend_);
        if (buffer_type == nullptr) {
            return SIZE_MAX;
        }
        const size_t alignment = ggml_backend_buft_get_alignment(buffer_type);
        size_t total_size      = 0;
        for (size_t output_idx = 0; output_idx < segment.output_node_indices.size(); ++output_idx) {
            ggml_tensor* output = ggml_graph_cut::output_tensor(graph, segment, output_idx);
            if (output == nullptr || !ggml_graph_cut::is_graph_cut_tensor(output) ||
                !segment.future_cut_names.count(output->name)) {
                continue;
            }
            const ggml_tensor* cached = get(output->name);
            if (cached != nullptr && output->buffer == cached->buffer && output->data == cached->data) {
                continue;
            }
            ggml_tensor* source      = ggml_graph_cut::cache_source_tensor(output);
            const size_t tensor_size = GGML_PAD(
                ggml_backend_buft_get_alloc_size(buffer_type, source), alignment);
            total_size = tensor_size > SIZE_MAX - total_size ? SIZE_MAX : total_size + tensor_size;
        }
        return total_size;
    }

    CachedTensors GraphCutTensorCache::prune(const std::unordered_set<std::string>& keep_names) {
        CachedTensors unused_outputs;
        for (auto it = tensors_.begin(); it != tensors_.end();) {
            auto current = it++;
            if (!keep_names.count(current->first)) {
                unused_outputs.insert(tensors_.extract(current));
            }
        }
        return unused_outputs;
    }

    AllocStatus GraphCutTensorCache::capture(ggml_cgraph* graph,
                                             const ggml_graph_cut::Segment& segment,
                                             const char* log_desc) {
        size_t copied_bytes = 0;
        size_t copied_count = 0;
        for (int index : segment.output_node_indices) {
            auto output = ggml_graph_node(graph, index);
            if (!ggml_graph_cut::is_graph_cut_tensor(output) ||
                !segment.future_cut_names.count(output->name)) {
                continue;
            }
            const ggml_tensor* cached = get(output->name);
            if (cached != nullptr && output->buffer == cached->buffer && output->data == cached->data) {
                continue;
            }
            AllocStatus status;
            auto entry = CachedTensor::copy(backend_, output->name, ggml_graph_cut::cache_source_tensor(output), status);
            if (entry == nullptr) {
                LOG_ERROR("%s failed to capture graph cut tensor: %s", log_desc, output->name);
                return status;
            }
            const size_t size = ggml_backend_buffer_get_size(entry->buffer);
            copied_bytes      = size > SIZE_MAX - copied_bytes ? SIZE_MAX : copied_bytes + size;
            ++copied_count;
            tensors_[output->name] = std::move(entry);
        }
        ggml_backend_synchronize(backend_);
        if (copied_count > 0) {
            LOG_DEBUG("%s graph cut cache added %6.2f MB (%zu tensors)",
                      log_desc, copied_bytes / (1024.f * 1024.f), copied_count);
        }
        return AllocStatus::Success;
    }
}

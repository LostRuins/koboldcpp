#ifndef __SD_CORE_RUNNER_CACHE_H__
#define __SD_CORE_RUNNER_CACHE_H__

#include <map>
#include <memory>
#include <string>
#include <unordered_set>

#include "core/alloc_status.h"
#include "ggml-backend.h"

namespace sd::ggml_graph_cut {
    struct Segment;
}

namespace sd {
    struct CachedTensor {
        ggml_context* context        = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_tensor* tensor          = nullptr;
        ~CachedTensor();
        static std::unique_ptr<CachedTensor> allocate(ggml_backend_t backend, const std::string& name, ggml_tensor* source, AllocStatus& status, bool reuse_only = false);
        static std::unique_ptr<CachedTensor> copy(ggml_backend_t backend,
                                                  const std::string& name,
                                                  ggml_tensor* source,
                                                  AllocStatus& status);
    };
    using CachedTensors = std::map<std::string, std::unique_ptr<CachedTensor>>;

    class RunnerCache {
        ggml_backend_t backend_;
        CachedTensors committed_;
        CachedTensors pending_;
        // Shapes of the outputs a dry run would have cached; only dry runs see them.
        CachedTensors dry_run_;
        uint64_t dry_run_id_ = 0;
        const CachedTensors* active_dry_run() const;
        std::map<std::string, ggml_tensor*> outputs_;

    public:
        explicit RunnerCache(ggml_backend_t backend)
            : backend_(backend) {}
        RunnerCache(const RunnerCache&)            = delete;
        RunnerCache& operator=(const RunnerCache&) = delete;

        ggml_tensor* get(const std::string& name) const;
        void stage(const std::string& name, ggml_tensor* tensor);
        const std::map<std::string, ggml_tensor*>& outputs() const { return outputs_; }
        size_t pending_bytes(ggml_cgraph* graph, std::unordered_set<std::string>* staged = nullptr) const;
        size_t dry_run_inputs(std::unordered_set<const ggml_tensor*>& inputs) const;
        size_t resident_bytes(ggml_backend_dev_t device) const;
        bool empty() const;
        AllocStatus capture(ggml_cgraph* graph);
        void graph_end(bool success);
        // Commits the staged outputs of a measured graph as shapes without storage.
        void dry_run_end(ggml_cgraph* graph);
        // In a dry run, clears only the dry-run shapes so real caches survive.
        void clear();
    };

    class GraphCutTensorCache {
        ggml_backend_t backend_;
        CachedTensors tensors_;

    public:
        explicit GraphCutTensorCache(ggml_backend_t backend)
            : backend_(backend) {}
        ggml_tensor* get(const std::string& name) const;
        AllocStatus bind_input(const std::string& key, ggml_tensor* input, const void* data);
        void erase(const std::string& key) { tensors_.erase(key); }
        size_t resident_bytes(ggml_backend_dev_t device) const;
        size_t estimate_output_bytes(ggml_cgraph* graph,
                                     const ggml_graph_cut::Segment& segment) const;
        static bool can_bind_output(ggml_backend_t backend, const ggml_tensor* tensor);
        AllocStatus bind_outputs(const std::unordered_set<const ggml_tensor*>& outputs, CachedTensors* unused_outputs = nullptr);
        AllocStatus capture(ggml_cgraph* graph, const ggml_graph_cut::Segment& segment, const char* log_desc);
        CachedTensors prune(const std::unordered_set<std::string>& keep_names);
        void clear() { tensors_.clear(); }
    };
}

#endif  // __SD_CORE_RUNNER_CACHE_H__

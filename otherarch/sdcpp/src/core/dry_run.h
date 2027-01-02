#ifndef __SD_CORE_DRY_RUN_H__
#define __SD_CORE_DRY_RUN_H__

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/compute_workspace.h"

namespace sd {
    // A graph that a dry run built and measured instead of executing.
    struct DryRunGraph {
        std::string description;
        ggml_backend_t backend = nullptr;
        // Compute buffers of the whole graph.
        std::vector<BackendBufferSize> buffers;
        // Compute buffers of the largest segment; equal to buffers when the graph cannot segment.
        std::vector<BackendBufferSize> segment_buffers;
        // Bytes of the weights the graph reads, keyed by Residency::weights_key.
        std::map<std::string, size_t> weights;
    };

    // While a dry run is active on a thread, graph runners on that thread build and measure their
    // graphs without loading weights or allocating compute buffers. Outputs read as zeros and
    // runner caches keep shapes only, so callers follow the same paths as in a real run.
    class DryRun {
        DryRun* previous_;
        uint64_t id_;
        std::vector<DryRunGraph> graphs_;
        // Distinct weights read by any graph by name, keyed by weights key. A LoRA variant has
        // its own tensors for its base model's weights, so names identify them.
        std::map<std::string, std::map<std::string, size_t>> weights_;

    public:
        DryRun();
        ~DryRun();
        DryRun(const DryRun&)            = delete;
        DryRun& operator=(const DryRun&) = delete;

        void record(DryRunGraph graph) { graphs_.push_back(std::move(graph)); }
        void add_weight(const std::string& key, const std::string& name, size_t bytes) { weights_[key][name] = bytes; }
        const std::vector<DryRunGraph>& graphs() const { return graphs_; }
        // Bytes of the distinct weights the recorded graphs read under a weights key.
        size_t weight_bytes(const std::string& key) const;
        // Unique per dry run, so state kept for one dry run is not seen by the next.
        uint64_t id() const { return id_; }

        static DryRun* active();

        // Keep the measured graph for a one-time workspace reservation at execution.
        bool plan_workspace = false;

        // An input backed by a caller-owned workspace that stays live during graph execution.
        struct ExternalInput {
            const ggml_tensor* tensor = nullptr;
            size_t workspace_bytes    = 0;
        } external_input;

        // Marks calls whose caller retries with less work, such as tiling, when a graph does not
        // fit. Only there does a dry run report a capacity failure; elsewhere it records the
        // graph and continues, since callers without a fallback may not handle a failure.
        class Fallback {
        public:
            Fallback();
            ~Fallback();
            Fallback(const Fallback&)            = delete;
            Fallback& operator=(const Fallback&) = delete;
        };
        static bool fallback_available();
    };
}

#endif  // __SD_CORE_DRY_RUN_H__

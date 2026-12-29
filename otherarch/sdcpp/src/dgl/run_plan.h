#ifndef __SD_DGL_RUN_PLAN_H__
#define __SD_DGL_RUN_PLAN_H__

#include <utility>

#include "graph.h"
#include "model_manager.h"
#include "weights/memory_budget.h"

namespace sd::dgl {
    struct RunState;

    class RunPlan {
        struct ModelEntry {
            std::string key, name;
            Kind kind;
            ModelManager::ResourceMemory memory;
            ModelManager::ResourceId id;
            size_t reserve = 0;
            // Only components with unset params and compute backends can move.
            bool automatic         = false;
            bool compute_automatic = false;
            std::string backend;
            // From the dry run: peak compute buffers of the whole graph and of its largest segment,
            // and the weights the graphs read. Unmeasured models keep their full size and reserve.
            bool measured          = false;
            size_t compute         = 0;
            size_t segment_compute = 0;
            size_t used_bytes      = 0;
            std::map<ggml_backend_t, size_t> split_compute;
        };
        const Graph& graph_;
        RunState& state_;
        bool enabled_;
        bool vae_preview_;
        size_t current_ = 0;
        std::map<const Expr*, Value> prepared_;
        std::map<const Expr*, size_t> origins_;
        std::vector<ModelEntry> models_;
        // An explicitly placed model and an automatically placed one can share a resource key.
        std::map<std::pair<std::string, bool>, size_t> identities_;
        // Keyed by physical GPU.
        std::map<std::string, sd::weights::DeviceBudget> budgets_;
        size_t ram_budget_ = 0;
        std::string default_backend_;

        size_t add_model(const Graph::ResourceCall& call, const Value& value);
        bool active(const Graph::ResourceUse& use) const;
        void update_budgets();
        void measure(const Values& inputs);
        size_t weight_bytes(const ModelEntry& entry) const;
        void place_models(const Values* inputs);
        bool move_model(size_t index, const std::string& backend);
        void update_priorities();

    public:
        // With inputs, a dry run of the graph measures what each model needs before placement.
        RunPlan(const Graph& graph, RunState& state, const Values* inputs = nullptr);
        ~RunPlan();
        Value load_resource(const Expr* expression, const Registry::Entry& operation, Values& args);
        void enter(const Expr* statement, const std::vector<const Expr*>& call_path = {}, bool after = false);
        void resource_loaded(const Expr* expression, const Value& value, bool dry_run);
    };
}

#endif

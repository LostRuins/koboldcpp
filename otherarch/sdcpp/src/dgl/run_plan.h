#ifndef __SD_DGL_RUN_PLAN_H__
#define __SD_DGL_RUN_PLAN_H__

#include <utility>

#include "graph.h"
#include "model_manager.h"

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
        std::map<std::string, size_t> budgets_;
        std::map<std::string, std::string> device_names_;
        size_t ram_budget_ = 0;
        std::string default_backend_;

        size_t add_model(const Graph::ResourceCall& call, const Value& value);
        bool active(const Graph::ResourceUse& use) const;
        void update_budgets();
        void place_models();
        bool move_model(size_t index, const std::string& backend);
        void update_priorities();

    public:
        RunPlan(const Graph& graph, RunState& state);
        ~RunPlan();
        Value load_resource(const Expr* expression, const Registry::Entry& operation, Values& args);
        void enter(const Expr* statement, const std::vector<const Expr*>& call_path = {}, bool after = false);
        void resource_loaded(const Expr* expression, const Value& value);
    };
}

#endif

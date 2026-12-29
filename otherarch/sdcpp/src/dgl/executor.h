#ifndef __SD_DGL_EXECUTOR_H__
#define __SD_DGL_EXECUTOR_H__

#include "registry.h"

namespace sd::dgl {

    struct Graph;
    struct Context;
    class RunEvents;
    class RunPlan;
    struct RunState {
        Context& context;
        RunEvents& events;
        RunPlan* plan = nullptr;
        std::string metadata;
        // Models measure their graphs instead of executing them; see sd::DryRun.
        bool dry_run = false;
    };

    Value run(const Graph& graph, RunState& state, Values inputs);
    // Runs the graph once with dry-run model execution, to measure what each model call needs.
    void dry_run(const Graph& graph, RunState& state, RunPlan& plan, Values inputs);

}  // namespace sd::dgl

#endif  // __SD_DGL_EXECUTOR_H__

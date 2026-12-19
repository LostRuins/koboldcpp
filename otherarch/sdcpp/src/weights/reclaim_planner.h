#ifndef __SD_WEIGHTS_RECLAIM_PLANNER_H__
#define __SD_WEIGHTS_RECLAIM_PLANNER_H__

#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "weights/state.h"

namespace sd::weights {
    enum class ActionKind {
        // Free a copy that has another copy or the model file below it.
        Drop,
        // Copy to the next residency location, then free.
        Move,
        // Free the only copy above the model file.
        Release,
    };

    struct Action {
        uintptr_t allocation = 0;
        ActionKind kind      = ActionKind::Drop;
        size_t bytes         = 0;
        // Bytes of the request's own weights that load again after the action.
        size_t reload_bytes = 0;
        // Only device originals whose merged copies are separate.
        bool merge_source     = false;
        size_t next_use       = 0;
        uint64_t last_use     = 0;
        size_t position       = SIZE_MAX;
        bool shared           = false;
        bool has_backing      = false;
        bool matches_prefetch = false;
        std::vector<WeightId> weights;

        size_t net_bytes() const { return bytes - (reload_bytes < bytes ? reload_bytes : bytes); }
    };

    // Victims for a demotion must have a lower priority than the weights moving in.
    struct PriorityLimit {
        size_t next_use   = 0;
        uint64_t last_use = 0;

        bool allows(size_t next, uint64_t last) const { return next > next_use || (next == next_use && last < last_use); }
    };

    struct Request {
        Tier tier = Tier::Device;
        // Weights the request uses. Device copies may leave when the caller loads them again.
        std::unordered_set<WeightId> required;
        // Weights that stay, except superseded copies.
        std::unordered_set<WeightId> protected_weights;
        // Victims are released instead of copied further, e.g. while making room for a move.
        bool allow_moves = true;
        // A first load keeps resident originals of these resources and those needed sooner,
        // against both moves and releases.
        const std::unordered_set<ResourceId>* keep_resources = nullptr;
        size_t keep_next_use                                 = 0;
        const PriorityLimit* priority_limit                  = nullptr;
        // Position of a weight in the caller's preferred eviction order.
        std::unordered_map<WeightId, size_t> positions;
        // Only a compute buffer of the same type and size can pass directly to an upload.
        const void* prefetch_type = nullptr;
        size_t prefetch_bytes     = 0;
        // Restricts the actions, e.g. to copies that end with a session.
        std::function<bool(const Allocation&)> filter;
    };

    // Actions in execution order.
    std::vector<Action> plan_reclaim(const Snapshot& snapshot, const Request& request);
    // The net bytes of the same actions; eligibility does not depend on their order.
    size_t reclaimable_bytes(const Snapshot& snapshot, const Request& request);
}

#endif  // __SD_WEIGHTS_RECLAIM_PLANNER_H__

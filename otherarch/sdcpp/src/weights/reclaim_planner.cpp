#include "weights/reclaim_planner.h"

#include <algorithm>

namespace sd::weights {
    namespace {
        bool contains(const std::unordered_set<WeightId>& set, WeightId weight) {
            return set.find(weight) != set.end();
        }

        // Returns false when the allocation must stay for this request.
        bool describe(const Allocation& allocation, const Request& request, Action& action) {
            if (allocation.fixed || allocation.copies.empty() || allocation.tier != request.tier)
                return false;
            action.allocation   = allocation.id;
            action.bytes        = allocation.bytes;
            action.next_use     = SIZE_MAX;
            action.position     = 0;
            action.merge_source = allocation.kind == AllocationKind::Storage && allocation.tier == Tier::Device;
            if (allocation.kind == AllocationKind::Compute) {
                action.has_backing      = allocation.has_backing;
                action.matches_prefetch = request.prefetch_type && request.prefetch_type == allocation.buffer_type &&
                                          request.prefetch_bytes == allocation.bytes;
            }
            bool lower          = false;
            bool kept           = false;
            for (const auto& copy : allocation.copies) {
                const bool required = contains(request.required, copy.weight);
                const bool guarded  = copy.leased || required || contains(request.protected_weights, copy.weight);
                if (copy.prefetched)
                    return false;
                if (allocation.kind == AllocationKind::Storage) {
                    if (!copy.movable)
                        return false;
                    if (!copy.superseded) {
                        action.merge_source = false;
                        if (guarded) {
                            // A required weight that is not in use yet can load again after the action.
                            if (copy.leased || !required || allocation.tier != Tier::Device)
                                return false;
                            action.reload_bytes += copy.reload_bytes;
                        }
                    }
                } else if (guarded && !copy.superseded) {
                    return false;
                }
                lower |= copy.has_lower_location;
                kept |= request.keep_resources && request.keep_resources->count(copy.resource) != 0;
                action.shared |= copy.shared;
                action.next_use     = std::min(action.next_use, copy.next_use);
                action.last_use     = std::max(action.last_use, copy.last_use);
                const auto position = request.positions.find(copy.weight);
                action.position     = position == request.positions.end() || action.position == SIZE_MAX
                                          ? SIZE_MAX
                                          : std::max(action.position, position->second);
                action.weights.push_back(copy.weight);
            }
            if (allocation.kind == AllocationKind::Storage)
                action.kind = lower && request.allow_moves ? ActionKind::Move : ActionKind::Release;
            else
                action.kind = ActionKind::Drop;
            if (action.net_bytes() == 0)
                return false;
            // A first load keeps resident originals its scope names, whether they would move down
            // or return to the model file.
            if (action.kind != ActionKind::Drop && !action.merge_source && request.keep_resources &&
                (kept || action.next_use < request.keep_next_use))
                return false;
            if (request.priority_limit && !request.priority_limit->allows(action.next_use, action.last_use))
                return false;
            return !request.filter || request.filter(allocation);
        }

        bool device_before(const Action& lhs, const Action& rhs) {
            // Device originals of merged weights hold nothing the current LoRA version reads.
            if (lhs.merge_source != rhs.merge_source)
                return lhs.merge_source;
            if (lhs.next_use != rhs.next_use)
                return lhs.next_use > rhs.next_use;
            if ((lhs.reload_bytes == 0) != (rhs.reload_bytes == 0))
                return lhs.reload_bytes == 0;
            const bool lhs_move = lhs.kind == ActionKind::Move, rhs_move = rhs.kind == ActionKind::Move;
            if (lhs_move != rhs_move)
                return !lhs_move;
            // Reusing a buffer must not cost a file read when a backed copy can yield.
            if (lhs.has_backing != rhs.has_backing)
                return lhs.has_backing;
            if (lhs.matches_prefetch != rhs.matches_prefetch)
                return lhs.matches_prefetch;
            if ((lhs.position == SIZE_MAX) != (rhs.position == SIZE_MAX))
                return lhs.position == SIZE_MAX;
            // Segment order also decides moves: under LRU, the first segments of a repeated graph would
            // move out and then reload with no prefetch lead at the start of every run.
            if (lhs.position != rhs.position)
                return lhs.position < rhs.position;
            if (!lhs_move && lhs.position != SIZE_MAX)
                return false;
            return lhs.last_use < rhs.last_use;
        }

        bool host_before(const Action& lhs, const Action& rhs, bool lhs_cache, bool rhs_cache, bool lhs_compute, bool rhs_compute) {
            // Merged caches can be rebuilt from their originals, so they go before weights.
            if (lhs_cache != rhs_cache)
                return lhs_cache;
            if (lhs_cache)
                return lhs.last_use < rhs.last_use;
            if (lhs.next_use != rhs.next_use)
                return lhs.next_use > rhs.next_use;
            const bool lhs_shared = lhs_compute && lhs.shared, rhs_shared = rhs_compute && rhs.shared;
            if (lhs_shared != rhs_shared)
                return lhs_shared;
            return lhs.last_use < rhs.last_use;
        }
    }

    std::vector<Action> plan_reclaim(const Snapshot& snapshot, const Request& request) {
        std::vector<Action> actions;
        std::unordered_map<uintptr_t, AllocationKind> kinds;
        for (const auto& allocation : snapshot.allocations) {
            Action action;
            if (describe(allocation, request, action)) {
                kinds[allocation.id] = allocation.kind;
                actions.push_back(std::move(action));
            }
        }
        if (request.tier == Tier::Device) {
            std::stable_sort(actions.begin(), actions.end(), device_before);
        } else {
            std::stable_sort(actions.begin(), actions.end(), [&](const Action& lhs, const Action& rhs) {
                const auto lhs_kind = kinds.at(lhs.allocation), rhs_kind = kinds.at(rhs.allocation);
                return host_before(lhs, rhs, lhs_kind == AllocationKind::MergedCache, rhs_kind == AllocationKind::MergedCache,
                                   lhs_kind == AllocationKind::Compute, rhs_kind == AllocationKind::Compute);
            });
        }
        return actions;
    }

    size_t reclaimable_bytes(const Snapshot& snapshot, const Request& request) {
        size_t bytes = 0;
        for (const auto& allocation : snapshot.allocations) {
            Action action;
            if (!describe(allocation, request, action))
                continue;
            const size_t net = action.net_bytes();
            bytes            = net > SIZE_MAX - bytes ? SIZE_MAX : bytes + net;
        }
        return bytes;
    }
}

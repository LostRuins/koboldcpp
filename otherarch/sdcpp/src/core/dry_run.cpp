#include "core/dry_run.h"

#include <atomic>

namespace sd {
    static thread_local DryRun* active_dry_run = nullptr;
    static std::atomic<uint64_t> next_dry_run_id{1};
    static thread_local int fallback_depth = 0;

    DryRun::DryRun()
        : previous_(active_dry_run), id_(next_dry_run_id.fetch_add(1, std::memory_order_relaxed)) {
        active_dry_run = this;
    }

    DryRun::~DryRun() {
        active_dry_run = previous_;
    }

    size_t DryRun::weight_bytes(const std::string& key) const {
        const auto found = weights_.find(key);
        if (found == weights_.end()) {
            return 0;
        }
        size_t bytes = 0;
        for (const auto& weight : found->second) {
            bytes = weight.second > SIZE_MAX - bytes ? SIZE_MAX : bytes + weight.second;
        }
        return bytes;
    }

    DryRun* DryRun::active() {
        return active_dry_run;
    }

    DryRun::Fallback::Fallback() {
        ++fallback_depth;
    }

    DryRun::Fallback::~Fallback() {
        --fallback_depth;
    }

    bool DryRun::fallback_available() {
        return fallback_depth > 0;
    }
}

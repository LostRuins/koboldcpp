#ifndef __SD_WEIGHTS_STATE_H__
#define __SD_WEIGHTS_STATE_H__

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sd::weights {
    // Read-only view of weight allocations. A weight can have several copies: an original in
    // its params location or lower, and compute or merged copies. The model file is the implicit
    // lowest location of every file-backed weight.
    enum class Tier {
        Device,
        Host,
    };

    enum class AllocationKind {
        // Compute copy staged from a lower location or the model file.
        Compute,
        // Params storage: the original, or a merge applied to it in place.
        Storage,
        // RAM copy of merged LoRA weights.
        MergedCache,
    };

    using WeightId   = uintptr_t;
    using ResourceId = uintptr_t;

    struct Copy {
        WeightId weight     = 0;
        ResourceId resource = 0;
        size_t next_use     = 0;
        uint64_t last_use   = 0;
        // In use by a graph, or a merge reads it.
        bool leased = false;
        // Reserved by an asynchronous upload.
        bool prefetched = false;
        // The model file can reproduce it; split, view and custom-operator weights cannot move.
        bool movable = true;
        // Another copy serves the weight now, e.g. an original whose merged copy is separate.
        // Leases and protection of the weight do not keep this copy.
        bool superseded = false;
        // A lower residency location exists for it, so leaving needs a copy.
        bool has_lower_location = false;
        // Device bytes to allocate if a required weight has to load again after it leaves.
        size_t reload_bytes = 0;
        // Shared weights of several components.
        bool shared = false;
    };

    struct Allocation {
        uintptr_t id = 0;
        Tier tier    = Tier::Device;
        AllocationKind kind;
        size_t bytes = 0;
        // Loader-retained mappings cannot be reclaimed by freeing them.
        bool fixed = false;
        std::vector<Copy> copies;
        // Every staged weight can be restored without reading the model file.
        bool has_backing        = false;
        const void* buffer_type = nullptr;
    };

    struct Snapshot {
        std::vector<Allocation> allocations;
    };
}

#endif  // __SD_WEIGHTS_STATE_H__

#ifndef __SD_WEIGHTS_RESIDENCY_H__
#define __SD_WEIGHTS_RESIDENCY_H__

#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/max_vram.h"
#include "weights/capacity.h"
#include "weights/device_residency_manager.h"
#include "weights/prefetcher.h"
#include "weights/reclaim_planner.h"
#include "weights/store.h"
#include "weights/weight_reader.h"

namespace sd::weights {
    // A merge target and its optional INT8 scale. A scale requested on its own is the target.
    struct MergeUnit {
        TensorState* target;
        TensorState* scale = nullptr;
    };

    // Merges pending LoRA versions into the copies residency prepared. The owner of the LoRA
    // configuration supplies one for each preparation; residency decides which copies need a merge
    // and records the merged version on them.
    class LoraMerge {
    public:
        // Residency records the resource's current LoRA version on these copies.
        using CommitMerged = std::function<void(const std::vector<TensorState*>&)>;

        virtual ~LoraMerge() = default;
        // Commits the copies of each finished group before merging the next, so a reclaim the next
        // merge makes keeps them; reports whether device memory stopped it, and why.
        virtual bool merge(const std::vector<MergeUnit>& units, const CommitMerged& commit, bool can_reduce_residency,
                           bool& capacity_failure, std::string& capacity_error) = 0;
        // Later merges start again from the originals.
        virtual void restart() = 0;
        // F32 update bytes one merge graph takes by default; batched merges start from it.
        virtual size_t batch_bytes() const = 0;
    };

    // Limits which resident weights a reclaim may copy away. Declared outside Residency: clang
    // rejects `= {}` default arguments of a nested type with default member initializers.
    struct ReclaimScope {
        // A first load keeps resident weights of these resources and those needed sooner.
        const std::unordered_set<ResourceId>* keep_resources = nullptr;
        size_t keep_next_use                                 = 0;
    };

    // Every copy of every registered weight: where it lives, loading and staging it for compute,
    // the device and RAM budgets, and reclaim. Model resources register weights and configure
    // their files and LoRAs; residency reads that configuration through each weight's Resource.
    class Residency : private PrefetchPolicy {
    public:
        struct RAMBudget {
            size_t weights = 0;
            size_t total   = 0;
        };

        // Supplies a LoRA merge for each preparation; the owner of the LoRA configuration provides it.
        using MergeFactory = std::function<std::unique_ptr<LoraMerge>()>;

        explicit Residency(MergeFactory merges);
        ~Residency() override;

        // Weight state is read here and changed only through Residency.
        const WeightStore& store() const { return store_; }
        SegmentPrefetch& prefetch() { return prefetcher_; }
        void set_model_prefetch(size_t current, uint64_t resource = 0, size_t phase = SIZE_MAX, bool decode = false);
        void prefetch_next_model();

        // Resources whose loaders may retain device mappings.
        void add_resource(const Resource& resource) { resources_.push_back(&resource); }
        void remove_resource(const Resource& resource);
        void set_ignored_prefixes(std::set<std::string> prefixes) { ignored_prefixes_ = std::move(prefixes); }
        void set_shared_weights(Resource& resource, std::string key);
        void set_split_devices(ggml_backend_buffer_type_t type, const std::vector<std::pair<ggml_backend_t, size_t>>& devices) {
            split_buffer_devices_[type] = devices;
        }
        void set_weight_use_priorities(std::map<std::string, size_t> priorities) {
            planned_next_use_ = std::move(priorities);
            ++pin_epoch_;
        }
        void set_runtime_memory(std::weak_ptr<RuntimeMemory> memory) { runtime_memory_ = std::move(memory); }
        // A graph runs; sources and LoRA configuration cannot change.
        bool executing() const { return !runtime_owners_.empty(); }

        // Registers new weights, located at their home backend.
        void add_weights(std::vector<std::unique_ptr<TensorState>> states);
        // Moves the weights' params location; their copies are dropped and load again on use.
        bool relocate(const std::unordered_set<TensorState*>& states, ggml_backend_t backend, ResidencyMode mode);

        // Weights the request uses, with the INT8 scales merged together with them.
        bool resolve(const std::vector<ggml_tensor*>& tensors, std::vector<TensorState*>& states,
                     ggml_backend_t compute_backend = nullptr) const;
        bool should_ignore(const TensorState& state) const;
        bool validate_tensor(const TensorState& state) const;
        // Binds unloaded weights to resident copies of the same data in sibling resources.
        void reuse_shared_weights(std::vector<TensorState*>& need_load);
        // Drops every copy read from the weights' sources, e.g. after a model file changed.
        void invalidate_sources(const std::unordered_set<TensorState*>& states);
        // The resource's LoRA configuration changed; drops copies that hold an older version.
        void reset_merges(const Resource& resource);
        // The resource's LoRA files changed; drops its RAM copies of merged weights.
        void drop_merged_caches(const Resource& resource);
        // keep_registration keeps the weights registered without any copy.
        bool unregister(const std::unordered_set<TensorState*>& states, size_t* size, bool keep_registration = false);
        bool load_eagerly(const Resource& resource);
        void release_all();
        void check_residency() const { store_.check_residency(); }

        // Snapshot only. The caller still needs prepare() to acquire leases.
        bool weights_ready(const std::vector<ggml_tensor*>& tensors) const;
        // Loads, stages and merges the weights; on success the caller holds their leases.
        AllocStatus prepare(const std::vector<ggml_tensor*>& tensors, bool prefetch_upload = false);
        void release(const std::vector<ggml_tensor*>& tensors);
        bool release_after(const std::vector<ggml_tensor*>& tensors, ggml_backend_t backend,
                           const std::shared_ptr<ggml_backend_event>& event);
        void evict_session_copies(const std::vector<ggml_tensor*>& tensors);
        bool assign_compute_backend(const std::vector<ggml_tensor*>& tensors, ggml_backend_t compute_backend);
        ggml_tensor* resolve_param_tensor(ggml_tensor* tensor) const;
        // Identifies whose weights a tensor is: the shared weights key, which a model and its LoRA
        // variants share, else its resource. Empty for a tensor residency does not know.
        std::string weights_key(ggml_tensor* tensor) const;
        // Whether host memory can take an allocation now, without reclaiming anything.
        bool host_memory_available(size_t pending) const;

        void register_runtime_owner(uintptr_t owner_id) { runtime_owners_.insert(owner_id); }
        void remove_runtime_owner(uintptr_t owner_id);
        void update_runtime_residency(uintptr_t owner_id, ggml_backend_t compute_backend, size_t resident_bytes);

        void set_max_vram(MaxVramAssignment limit) { max_vram_ = std::move(limit); }
        const MaxVramAssignment& max_vram() const { return max_vram_; }
        size_t max_vram_bytes(ggml_backend_t backend) const { return max_vram_.bytes_for_backend(backend); }
        bool set_max_ram(size_t bytes);
        size_t max_ram() const { return max_ram_bytes_; }
        void set_idle_resource_eviction(std::function<bool()> evict) { evict_idle_resource_ = std::move(evict); }
        const std::string& host_memory_error() const { return host_memory_error_; }
        void clear_host_memory_error() { host_memory_error_.clear(); }
        size_t available_vram_for_fit(ggml_backend_t backend, size_t free_bytes, size_t total_bytes) const;
        RAMBudget available_ram_for_fit() const;
        bool ensure_host_memory(size_t pending, const std::vector<ggml_tensor*>& protected_params,
                                size_t pending_device_commit, bool require_available);

        // Reclaimable: whether reserve_compute_backend_capacity() can make room, counting reclaimable
        // weights and idle runtime workspaces.
        bool fits_compute_backend_capacity(const DeviceMemoryRequest& request,
                                           const std::vector<ggml_tensor*>& required_params,
                                           DeviceMemoryCheck check) const;
        AllocStatus reserve_compute_backend_capacity(const DeviceMemoryRequest& request,
                                                     const std::vector<ggml_tensor*>& required_params,
                                                     const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                                                     const std::vector<ggml_tensor*>& protected_params,
                                                     std::string* device_memory_error);
        // Returns idle buffer pool memory the request needs on each of its devices.
        void trim_buffer_pool(const DeviceMemoryRequest& request, const std::vector<ggml_tensor*>& params) const;

        static bool tensor_shape_supports_split_buffer(const ggml_tensor* tensor);
        static ggml_backend_buffer_type_t split_buffer_type_for(const TensorState& state);
        static bool has_lora_int8_pair(const TensorState& state);
        // The weight's merged LoRA version lives in a separate compute copy.
        static bool needs_lora_staging(const TensorState& state);

    private:
        struct RuntimeResidency {
            ggml_backend_t compute_backend = nullptr;
            size_t resident_bytes          = 0;
        };

        struct ResolvedTensorStates {
            std::vector<ggml_tensor*> tensors;
            std::vector<TensorState*> states;
        };

        enum class HostCapacityPolicy { Advisory,
                                        Required,
                                        Optional };

        void clear_resolved() { resolved_tensor_states_.clear(); }
        DeviceMemoryCapacity inspect_compute_backend_capacity(const DeviceMemoryRequest& request,
                                                              const std::vector<ggml_tensor*>& params,
                                                              DeviceMemoryCheck check = DeviceMemoryCheck::Inspect,
                                                              bool log_details        = false) const;
        // Reclaim actions for the request in execution order.
        std::vector<WeightResidencyBlock> plan_reclaim(const DeviceMemoryRequest& request,
                                                       const std::vector<ggml_tensor*>& required_params,
                                                       const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                                                       const std::vector<ggml_tensor*>& protected_params) const;
        std::vector<WeightResidencyBlock> evictable_compute_backend_blocks(ggml_backend_t backend,
                                                                           const std::vector<ggml_tensor*>& protected_params) const;
        // protected_params: weights of the request the action makes room for; nested reclaim keeps them.
        bool evict_compute_backend_block(const WeightResidencyBlock& block, PrefetchBuffer* prefetch_buffer = nullptr,
                                         const std::vector<ggml_tensor*>* protected_params = nullptr);
        void commit_merged(const std::vector<TensorState*>& states);

        // Merges the pending LoRA versions of a request's weights; reports whether device memory stopped it, and why.
        using MergeFn = std::function<bool(const std::vector<TensorState*>&, bool& capacity_failure, std::string& capacity_error)>;

        PrefetchPlan plan_prefetch(const std::vector<ggml_tensor*>& tensors, bool files_only) const override;
        std::vector<PrefetchCandidate> prefetch_candidates(const std::vector<TensorState*>& states, bool files_only, bool model) const;
        PrefetchPublication file_publication(const TensorState& state) const;
        static bool use_streaming_prefetch(ggml_backend_t backend);
        bool admit_host(size_t bytes, size_t device_commit, const std::vector<TensorState*>* protected_states) override;
        bool admit_device(const DeviceAdmission& device) override;
        bool retain_file_storage(size_t bytes) const override;
        void pin_host(const TensorState& state, ggml_backend_buffer_t buffer, HostPin& pin) override;
        size_t reclaim_pins(const TensorState& state, size_t bytes);
        bool still_current(const TensorState& state, const PrefetchExpectation& expected) const override;
        void protect_prefetched_states(std::unordered_set<TensorState*>& states) const;

        void finish_compute_backend_usage(const std::vector<TensorState*>& states);
        bool is_optional_missing_tensor(const std::string& name) const;
        size_t next_weight_use(const TensorState& state) const;

        // AllocFailed: host memory ran out; DeviceAllocFailed: device memory ran out; Failed: anything
        // else, e.g. a read or metadata error. recoverable: the caller retries device shortages quietly.
        AllocStatus load_tensors_to_params_backend(const std::vector<TensorState*>& states, bool recoverable = false);
        static bool compute_params_resident(const TensorState& state);
        static const CachedLoraWeight* reusable_lora_weight(const TensorState& state);
        bool cache_merged_lora_weights(const ComputeStagingBlock& block);
        bool preserves_batch_merge(TensorState& state) const;
        size_t cached_lora_bytes() const;
        void place_first_loads(const DeviceMemoryRequest& request, const std::vector<TensorState*>& states);
        // Reclaim actions on one device. Required weights may be reclaimed when they must load again
        // afterwards; other protected weights stay, except LoRA originals that only feed merges.
        static Request make_reclaim_request(ggml_backend_t backend,
                                            bool allow_moves,
                                            const std::vector<TensorState*>& required         = {},
                                            const std::vector<TensorState*>& protected_states = {},
                                            const ReclaimScope& scope                         = {});
        std::vector<WeightResidencyBlock> reclaim_candidates(ggml_backend_t backend, const Request& plan) const;
        // Net bytes the same actions free, for capacity checks that do not execute them.
        size_t reclaimable_bytes(const DeviceMemoryRequest& request,
                                 ggml_backend_t backend,
                                 const std::vector<TensorState*>& required,
                                 const std::vector<TensorState*>& protected_states,
                                 const ReclaimScope& scope = {}) const;
        static WeightResidencyBlock reclaim_block(const Action& action, ggml_backend_t backend);
        ggml_backend_t host_backend_for(const TensorState& state) const;
        ggml_backend_t next_residency_backend(const TensorState& state, ggml_backend_t from) const;
        bool prefers_compute_residency(const TensorState& state) const;
        bool demote_params_storage_block(ParamsStorageBlock* block, const std::vector<TensorState*>& protected_states);
        bool copy_params_storage_block(ParamsStorageBlock& block, ggml_backend_t target, const std::vector<TensorState*>& protected_states);
        AllocStatus reserve_device_capacity(const DeviceMemoryRequest& request,
                                            const std::vector<ggml_tensor*>& required_params,
                                            const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                                            const std::vector<ggml_tensor*>& protected_params,
                                            std::string* device_memory_error = nullptr);
        // Steps of prepare().
        AllocStatus prepare(const std::vector<ggml_tensor*>& tensors, LoraMerge& merge);
        AllocStatus ensure_copies_releasing_read_ahead(const std::vector<TensorState*>& states,
                                                       const std::vector<ggml_backend_t>& devices);
        // Merges and commits pending LoRA versions; on success the caller holds the weights' leases.
        AllocStatus merge_loras(const std::vector<TensorState*>& states, LoraMerge& merge);
        bool ready_for_compute(const TensorState& state) const;
        // Loads and stages the weights so the compute device can read them.
        AllocStatus ensure_copies(const std::vector<TensorState*>& states);
        void release_unprepared(const std::vector<TensorState*>& states);
        // Returns the use epoch; 0 starts a new one.
        uint64_t lease_states(const std::vector<TensorState*>& states, uint64_t use_epoch = 0);
        // Whether a resource's LoRA version merges into this weight; the one place that selects targets.
        bool lora_merge_target(const TensorState& state) const;
        bool merge_pending(const TensorState& state) const;
        std::vector<MergeUnit> pending_merges(const std::vector<TensorState*>& states) const;
        // Drops copies a failed merge may have partly written.
        void abandon_merge(const std::vector<TensorState*>& states);
        // Merges the request's pending LoRA versions a batch of targets at a time, then loads every copy.
        AllocStatus merge_in_batches(const std::vector<TensorState*>& states, const MergeFn& merge, size_t batch_limit);
        // A weight that should hold the current LoRA version but does not.
        const TensorState* unmerged_weight(const std::vector<TensorState*>& states) const;
        bool mmap_params(const std::vector<TensorState*>& states,
                         std::vector<ParamsStorageBlock*>& created_storage_blocks);
        // Where a weight's data comes from in its model file, delivered into destination.
        static ReadTarget read_target(const TensorState& state, ggml_tensor* destination);
        bool can_mmap_storage(const TensorState& state) const;
        size_t host_weight_bytes(bool include_prefetch = true) const;
        // Executes the first RAM reclaim action the planner allows.
        bool evict_host_weight_block(const Request& request);
        bool make_room_for_host_weights(size_t bytes, size_t& available);
        using HostPins = std::unordered_map<uintptr_t, HostPin*>;
        // With pins, the planner ranks only these registrations and leaves the RAM copies in place.
        Snapshot residency_snapshot(const Request& plan, ggml_backend_t backend, const HostPins* pins = nullptr) const;
        bool fits_host_capacity(size_t pending, bool weight_allocation, size_t pending_device_commit, size_t& available) const;
        bool fits_host_capacity_after_prefetch_reclaim(size_t pending, bool weight_allocation, size_t pending_device_commit, size_t& available);
        bool ensure_host_capacity(size_t pending, const std::vector<TensorState*>& required_states, bool weight_allocation = true, size_t pending_device_commit = 0, HostCapacityPolicy policy = HostCapacityPolicy::Advisory, const PriorityLimit* limit = nullptr);
        AllocStatus alloc_params_buffers(const std::vector<TensorState*>& states,
                                         const std::vector<TensorState*>& required_states,
                                         std::vector<ParamsStorageBlock*>& created_storage_blocks,
                                         bool recoverable);
        bool load_tensors(const std::vector<TensorState*>& states, const std::vector<TensorState*>& need_alloc);
        AllocStatus stage_tensors_to_compute_backend(const std::vector<TensorState*>& states);

        size_t compute_backend_alloc_size(const std::vector<TensorState*>& states,
                                          bool missing_only,
                                          ggml_backend_t planned_backend = nullptr) const;
        size_t compute_backend_resident_bytes(ggml_backend_t compute_backend) const;
        // Net device bytes revoking prefetch frees for a request: what the prefetcher releases, less the
        // request's weights that lose their credit and must be allocated again.
        size_t revocable_prefetch_bytes(ggml_backend_t backend, const std::vector<TensorState*>& states) const;
        std::map<ggml_backend_t, size_t> split_devices_for(const std::vector<TensorState*>& states) const;
        DeviceMemoryCapacity check_capacity(const DeviceMemoryRequest& request,
                                            const std::vector<TensorState*>& states,
                                            DeviceMemoryCheck check,
                                            bool log_details          = false,
                                            const ReclaimScope& scope = {}) const;
        ggml_backend_buffer_type_t params_buffer_type_for(const TensorState& state) const;
        ggml_backend_buffer_type_t params_buffer_type_for(const TensorState& state, ggml_backend_t params_backend) const;
        size_t other_runtime_resident_bytes(uintptr_t owner_id,
                                            ggml_backend_t compute_backend) const;

        MergeFactory merges_;
        std::weak_ptr<RuntimeMemory> runtime_memory_;
        std::vector<const Resource*> resources_;
        std::set<std::string> ignored_prefixes_;
        // Resources other than the default one that share weights under each key.
        std::map<std::string, size_t> shared_weight_resources_;
        std::map<std::string, size_t> planned_next_use_;
        uint64_t pin_epoch_ = 1;
        mutable MaxVramAssignment max_vram_;
        size_t max_ram_bytes_ = 0;
        std::string host_memory_error_;
        std::function<bool()> evict_idle_resource_;

        WeightStore store_{&Residency::needs_lora_staging};
        mutable std::list<ResolvedTensorStates> resolved_tensor_states_;
        std::map<ggml_backend_buffer_type_t, std::vector<std::pair<ggml_backend_t, size_t>>> split_buffer_devices_;
        // A batched merge needs its completed copies until the full request is ready again.
        const std::unordered_set<TensorState*>* lora_batch_spills_ = nullptr;
        WeightPrefetcher prefetcher_{*this, store_};
        struct ModelPrefetchTarget {
            uint64_t resource = 0;
            size_t phase = SIZE_MAX;
            bool decode_only = false;
        } prefetch_target_;
        bool prefetch_upload_ = false;
        std::map<std::pair<uintptr_t, ggml_backend_t>, RuntimeResidency> runtime_residencies_;
        std::unordered_set<uintptr_t> runtime_owners_;
        mutable std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> host_backend_{nullptr, ggml_backend_free};
    };
}

#endif  // __SD_WEIGHTS_RESIDENCY_H__

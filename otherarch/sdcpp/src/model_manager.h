#ifndef __MODEL_MANAGER_H__
#define __MODEL_MANAGER_H__

#include <cstdint>
#include <functional>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "core/ggml_graph_cut.h"
#include "device_residency_manager.h"
#include "model_component.h"
#include "model_loader.h"
#include "weights/reclaim_planner.h"
#include "weights/store.h"
#include "weights/weight_reader.h"
#include "weights/weight_transfer.h"

struct LoraModel;
namespace sd::lora {
    struct MergeCandidate;
    struct MergeContext;
}

// Limits which resident weights a reclaim may copy away. Declared outside ModelManager: clang
// rejects `= {}` default arguments of a nested type with default member initializers.
struct ReclaimScope {
    // A first load keeps resident weights of these resources and those needed sooner.
    const std::unordered_set<sd::weights::ResourceId>* keep_resources = nullptr;
    size_t keep_next_use                                              = 0;
};

class ModelManager : public DeviceResidencyManager {
public:
    using ResidencyMode = sd::weights::ResidencyMode;

    using ResourceId = uint64_t;

    struct ResourceMemory {
        size_t params_bytes   = 0;
        size_t largest_tensor = 0;
        std::vector<ggml_backend_t> compute_backends;
        ggml_backend_t params_backend = nullptr;
        ResidencyMode mode            = ResidencyMode::ParamBackend;
        bool split                    = false;
    };

    struct RAMBudget {
        size_t weights = 0;
        size_t total   = 0;
    };

    struct LoraSpec {
        std::string path;
        float multiplier   = 1.0f;
        bool is_high_noise = false;
        std::string tensor_name_prefix_filter;
        bool required               = false;
        ModelLoader::FileId file_id = 0;
        uint64_t file_revision      = 0;
        std::weak_ptr<LoraModel> prepared;
    };

private:
    static constexpr size_t MAX_RESIDENCY_BLOCK_BYTES = 1024ULL * 1024ULL * 1024ULL;

    struct Resource {
        ResourceId id = 0;
        ModelLoader model_loader_;
        std::map<ModelLoader::FileId, ModelLoader> model_sources_;
        std::map<ggml_backend_t, ggml_backend_buffer_type_t> split_buffer_types_;
        std::map<ggml_backend_buffer_type_t, std::vector<std::pair<ggml_backend_t, size_t>>> split_buffer_limits_;
        bool warned_split_lora_skip_ = false;
        std::vector<LoraSpec> loras_;
        std::set<std::string> lora_targets_;
        std::string shared_weights_key_;
        std::set<ModelLoader::FileId> lora_sources_;
        bool applying_loras_             = false;
        SDVersion lora_version_          = VERSION_COUNT;
        uint64_t current_lora_epoch_     = 0;
        int n_threads_                   = 0;
        bool enable_mmap_                = false;
        bool writable_mmap_              = false;
        bool segmented_compute_disabled_ = false;
        bool prefetch_disabled_          = false;
        bool layer_split_                = false;
        // Devices a layer split spans; tensors move to them only when the first graph is built.
        std::vector<ggml_backend_t> layer_split_backends_;
    };

    Resource default_resource_;
    std::set<std::string> common_ignore_tensors_;
    std::map<ResourceId, Resource> resources_;
    ResourceId next_resource_id_ = 1;
    std::map<std::string, size_t> planned_next_use_;
    mutable sd::ggml_graph_cut::MaxVramAssignment max_vram_;
    size_t max_ram_bytes_ = 0;
    std::string host_memory_error_;
    std::function<bool()> evict_idle_resource_;

    using ParamSource         = sd::weights::ParamSource;
    using CachedLoraWeight    = sd::weights::CachedLoraWeight;
    using TensorState         = sd::weights::TensorState;
    using ParamsStorageBlock  = sd::weights::ParamsStorageBlock;
    using ComputeStagingBlock = sd::weights::ComputeStagingBlock;
    using WeightStore         = sd::weights::WeightStore;

    // Weight states keep their resource as an opaque identifier.
    static Resource& resource_of(const TensorState& state) { return *static_cast<Resource*>(state.resource); }
    static Resource* resource_ptr(const TensorState& state) { return static_cast<Resource*>(state.resource); }

    struct FilePrefetch {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> context{nullptr, ggml_free};
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> host{nullptr, ggml_backend_buffer_free};
        std::map<TensorState*, ggml_tensor*> tensors;
        std::unique_ptr<ComputeStagingBlock> device;
        sd::weights::PendingTransfer transfer;
        size_t scratch_bytes = 0;
        bool ready           = false;
        std::future<bool> read;
        ~FilePrefetch();
    };

    struct PrefetchBlock {
        std::vector<TensorState*> states;
        ggml_backend_t compute_backend = nullptr;
        sd::weights::PendingTransfer transfer;
        std::vector<std::unique_ptr<ComputeStagingBlock>> staging_blocks;
        // Merged weights upload from their RAM cache; holding it keeps the source alive.
        std::map<const TensorState*, std::shared_ptr<const CachedLoraWeight>> merged;
        // The storage epoch of each original when its upload was queued. A merge in place
        // afterwards leaves the uploaded bytes stale.
        std::map<const TensorState*, uint64_t> source_epochs;
        std::unique_ptr<FilePrefetch> file;
    };

    struct RuntimeResidency {
        ggml_backend_t compute_backend = nullptr;
        size_t resident_bytes          = 0;
    };

    struct ResolvedTensorStates {
        std::vector<ggml_tensor*> tensors;
        std::vector<TensorState*> states;
    };

    // Auxiliary models retain their own catalogs and conversion settings.
    WeightStore store_{&ModelManager::needs_lora_staging};
    mutable std::list<ResolvedTensorStates> resolved_tensor_states_;
    std::map<ggml_backend_buffer_type_t, std::vector<std::pair<ggml_backend_t, size_t>>> split_buffer_devices_;
    std::map<uintptr_t, std::unique_ptr<PrefetchBlock>> prefetch_blocks_;
    // A batched merge needs its completed copies until the full request is ready again.
    const std::unordered_set<TensorState*>* lora_batch_spills_ = nullptr;
    sd::weights::WeightTransfer transfer_;
    sd::weights::WeightTransfer file_transfer_;
    std::mutex file_transfer_mutex_;
    std::map<std::pair<uintptr_t, ggml_backend_t>, RuntimeResidency> runtime_residencies_;
    std::unordered_set<uintptr_t> runtime_owners_;
    uint64_t residency_epoch_ = 0;
    mutable std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> host_backend_{nullptr, ggml_backend_free};

    void finish_compute_backend_usage(const std::vector<TensorState*>& states);
    void release_all();
    void invalidate_sources(const std::unordered_set<TensorState*>& states);

    static const ggml_tensor* prefetch_source(const PrefetchBlock& block, const TensorState& state);
    bool populate_prefetch_block(PrefetchBlock& block, PrefetchBuffer* prefetch_buffer);
    static std::unique_ptr<ComputeStagingBlock> allocate_prefetch_chunk(
        ggml_backend_t backend,
        const std::vector<TensorState*>& states,
        PrefetchBuffer* prefetch_buffer = nullptr);
    static void free_prefetch_staging(ComputeStagingBlock& block);
    std::unique_ptr<FilePrefetch> prepare_file_prefetch(const WeightResidencyInfo& info);
    static bool wait_file_prefetch(FilePrefetch& file);
    const ggml_tensor* prefetched_file_tensor(uintptr_t owner, TensorState& state) const;
    void free_prefetch_block(PrefetchBlock& block);
    void protect_prefetched_states(std::unordered_set<TensorState*>& states) const;
    void clear_all_prefetched_params();
    void release_prefetch();

    bool resolve_required_tensor_states(const std::vector<ggml_tensor*>& tensors,
                                        std::vector<TensorState*>& required_states,
                                        ggml_backend_t compute_backend = nullptr) const;
    bool should_ignore(const TensorState& state) const;
    static const ModelLoader& source_loader(const Resource& resource, ModelLoader::FileId file);
    bool is_optional_missing_tensor(const std::string& name) const;
    bool validate_tensor(const TensorState& state) const;

    // capacity_failure reports that device memory ran out; the caller then retries with less.
    bool load_tensors_to_params_backend(const std::vector<TensorState*>& states, bool* capacity_failure = nullptr, uintptr_t prefetch_owner = 0);
    void reuse_shared_weights(std::vector<TensorState*>& need_load);
    static bool has_lora_int8_pair(const TensorState& state);
    static bool needs_lora_staging(const TensorState& state);
    static bool compute_params_resident(const TensorState& state);
    static const CachedLoraWeight* reusable_lora_weight(const TensorState& state);
    bool cache_merged_lora_weights(const ComputeStagingBlock& block);
    bool preserves_batch_merge(TensorState& state) const;
    size_t cached_lora_bytes() const;
    // Disk residency keeps no copy above the model file, so its weights load on the compute device.
    static ggml_backend_t home_backend(const TensorState& state) { return sd::weights::home_backend(state); }
    void place_first_loads(const DeviceMemoryRequest& request, const std::vector<TensorState*>& states);
    // Reclaim actions on one device. Required weights may be reclaimed when they must load again
    // afterwards; other protected weights stay, except LoRA originals that only feed merges.
    static sd::weights::Request make_reclaim_request(ggml_backend_t backend,
                                                     bool allow_moves,
                                                     const std::vector<TensorState*>& required         = {},
                                                     const std::vector<TensorState*>& protected_states = {},
                                                     const ReclaimScope& scope                         = {});
    std::vector<WeightResidencyBlock> reclaim_candidates(ggml_backend_t backend, const sd::weights::Request& plan) const;
    // Net bytes the same actions free, for capacity checks that do not execute them.
    size_t reclaimable_bytes(const DeviceMemoryRequest& request,
                             ggml_backend_t backend,
                             const std::vector<TensorState*>& required,
                             const std::vector<TensorState*>& protected_states,
                             const ReclaimScope& scope = {}) const;
    static WeightResidencyBlock reclaim_block(const sd::weights::Action& action, ggml_backend_t backend);
    ggml_backend_t host_backend_for(const TensorState& state) const;
    // The storage copy of a loaded weight; views and untracked data share view_storage_.
    // The block holds copies below their params location, e.g. after leaving the device.
    static bool below_home(const ParamsStorageBlock& block) { return sd::weights::below_home(block); }
    ggml_backend_t next_residency_backend(const TensorState& state, ggml_backend_t from) const;
    bool prefers_compute_residency(const TensorState& state) const;
    bool demote_params_storage_block(ParamsStorageBlock* block, const std::vector<TensorState*>& protected_states);
    bool copy_params_storage_block(ParamsStorageBlock& block, ggml_backend_t target, const std::vector<TensorState*>& protected_states);
    sd::AllocStatus reserve_device_capacity(const DeviceMemoryRequest& request,
                                            const std::vector<ggml_tensor*>& required_params,
                                            const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                                            const std::vector<ggml_tensor*>& protected_params,
                                            std::string* device_memory_error = nullptr);
    // Steps of prepare_params().
    bool ready_for_compute(const TensorState& state) const;
    // Loads and stages the weights so the compute device can read them.
    sd::AllocStatus ensure_copies(const std::vector<TensorState*>& states, uintptr_t prefetch_owner = 0);
    void release_unprepared(const std::vector<TensorState*>& states);
    // Returns the use epoch; 0 starts a new one.
    uint64_t lease_states(const std::vector<TensorState*>& states, uint64_t use_epoch = 0);
    // A merge target and its optional INT8 scale. A scale requested on its own is the target.
    struct MergeUnit {
        TensorState* target;
        TensorState* scale = nullptr;
    };
    // Whether a resource's LoRA version merges into this weight; the one place that selects targets.
    bool lora_merge_target(const TensorState& state) const;
    bool merge_pending(const TensorState& state) const;
    std::vector<MergeUnit> pending_merges(const std::vector<TensorState*>& states) const;
    // The units as copies for the LoRA layer to write; fails when a copy is not ready.
    bool merge_candidates(Resource& resource,
                          const std::vector<MergeUnit>& units,
                          std::vector<sd::lora::MergeCandidate>& candidates,
                          std::vector<TensorState*>& owners);
    sd::lora::MergeContext merge_context(Resource& resource, const std::set<std::string>& model_tensor_names);
    void commit_merged(const std::vector<TensorState*>& states, uint64_t epoch);
    // Drops copies a failed merge may have partly written.
    void abandon_merge(const std::vector<TensorState*>& states);
    // Merges the pending LoRA versions of a request's weights; reports whether device memory stopped it, and why.
    using MergeFn = std::function<bool(const std::vector<TensorState*>&, bool& capacity_failure, std::string& capacity_error)>;
    // Merges the request's pending LoRA versions a batch of targets at a time, then loads every copy.
    sd::AllocStatus merge_in_batches(const std::vector<TensorState*>& states, const MergeFn& merge);
    // A weight that should hold the current LoRA version but does not.
    const TensorState* unmerged_weight(const std::vector<TensorState*>& states) const;
    bool mmap_params(const std::vector<TensorState*>& states,
                     std::vector<ParamsStorageBlock*>& created_storage_blocks);
    static std::vector<TensorStorage> find_tensor_sources(const TensorState& state, const String2TensorStorage& sources);
    // Where a weight's data comes from in its model file, delivered into destination.
    static sd::weights::ReadTarget read_target(const TensorState& state, ggml_tensor* destination);
    bool can_mmap_storage(const TensorState& state) const;
    size_t host_weight_bytes() const;
    // Executes the first RAM reclaim action the planner allows.
    bool evict_host_weight_block(const std::unordered_set<TensorState*>& protected_states, const sd::weights::PriorityLimit* limit);
    // reload: weights whose device reload size the plan needs, i.e. the request's weights.
    sd::weights::Snapshot residency_snapshot(const sd::weights::Request& plan, ggml_backend_t backend) const;
    bool fits_host_capacity(size_t pending, bool weight_allocation, size_t pending_device_commit, size_t& available) const;
    bool fits_host_capacity_after_prefetch_reclaim(size_t pending, bool weight_allocation, size_t pending_device_commit, size_t& available);
    enum class HostCapacityPolicy { Advisory,
                                    Required,
                                    Optional };
    bool ensure_host_capacity(size_t pending, const std::vector<TensorState*>& required_states, bool weight_allocation = true, size_t pending_device_commit = 0, HostCapacityPolicy policy = HostCapacityPolicy::Advisory, const sd::weights::PriorityLimit* limit = nullptr);
    bool alloc_params_buffers(const std::vector<TensorState*>& states,
                              const std::vector<TensorState*>& required_states,
                              std::vector<ParamsStorageBlock*>& created_storage_blocks,
                              bool* capacity_failure = nullptr);
    bool load_tensors(const std::vector<TensorState*>& states, const std::vector<TensorState*>& need_alloc, uintptr_t prefetch_owner);
    bool stage_tensors_to_compute_backend(const std::vector<TensorState*>& states, bool& capacity_failure, uintptr_t prefetch_owner);
    size_t compute_backend_alloc_size(const std::vector<TensorState*>& states,
                                      bool missing_only) const;
    size_t compute_backend_resident_bytes(ggml_backend_t compute_backend) const;
    std::map<ggml_backend_t, size_t> split_devices_for(const std::vector<TensorState*>& states) const;
    using CapacityCheck = DeviceMemoryCapacity;
    CapacityCheck check_capacity(const DeviceMemoryRequest& request,
                                 const std::vector<TensorState*>& states,
                                 DeviceMemoryCheck check,
                                 bool log_details          = false,
                                 const ReclaimScope& scope = {}) const;

    ggml_backend_buffer_type_t params_buffer_type_for(const TensorState& state) const;
    ggml_backend_buffer_type_t params_buffer_type_for(const TensorState& state, ggml_backend_t params_backend) const;
    ggml_backend_buffer_type_t split_buffer_type_for(const TensorState& state) const;
    void reset_lora_applied_params(Resource& resource);
    bool unregister_tensor_states(const std::unordered_set<TensorState*>& states, size_t* size, bool keep_registration = false);
    size_t other_runtime_resident_bytes(uintptr_t owner_id,
                                        ggml_backend_t compute_backend) const;

    Resource& resource_at(ResourceId id) { return id == 0 ? default_resource_ : resources_.at(id); }
    bool set_loader(Resource& resource, ModelLoader loader);
    bool place_resource_params(Resource& resource, ggml_backend_t backend, ResidencyMode mode);
    ResourceMemory resource_memory(const Resource& resource) const;
    size_t next_weight_use(const TensorState& state) const;
    bool del_file(Resource& resource, ModelLoader::FileId file);
    ModelLoader::FileId register_model_source(Resource& resource, ModelLoader loader);
    bool unregister_model_source(Resource& resource, ModelLoader::FileId file);
    size_t registered_params_size(const Resource& resource, const std::set<ModelComponent>& components) const;
    void set_split_buffer_type(Resource& resource, ggml_backend_t backend, ggml_backend_buffer_type_t type, const std::vector<std::pair<ggml_backend_t, size_t>>& device_limits);
    bool prepare_lora_sources(Resource& resource, std::vector<LoraSpec>& loras);
    bool set_loras(Resource& resource, std::vector<LoraSpec> loras, SDVersion version, std::set<std::string> targets);
    std::set<std::string> tensor_names(const Resource& resource) const;
    bool register_param_tensors(Resource& resource, ModelComponent component, std::map<std::string, ggml_tensor*> tensors, ResidencyMode residency_mode, ggml_backend_t compute_backend, ggml_backend_t params_backend, size_t* size, bool allow_split_buffer, bool follow_compute, const std::map<ggml_tensor*, enum ggml_op>* tensor_ops, ModelLoader::FileId source_file, SDVersion source_version);
    bool unregister_param_tensors(Resource& resource, ModelComponent component, size_t* size);
    bool unregister_param_tensors(const std::vector<ggml_tensor*>& tensors, const Resource* resource);
    bool validate_param_tensors(const std::vector<ggml_tensor*>& tensors, const Resource* resource);
    bool validate_registered_tensors(const Resource& resource);
    bool load_all_params_eagerly(const Resource& resource);

public:
    ~ModelManager() override;

    void check_residency() const { store_.check_residency(); }

    class ResourceHandle;

    ResourceId create_resource();
    bool remove_resource(ResourceId id);
    void set_max_vram(sd::ggml_graph_cut::MaxVramAssignment limit) { max_vram_ = std::move(limit); }
    bool set_max_ram(size_t bytes);
    const sd::ggml_graph_cut::MaxVramAssignment& max_vram() const { return max_vram_; }
    size_t max_vram_bytes(ggml_backend_t backend) const { return max_vram_.bytes_for_backend(backend); }
    size_t max_ram() const { return max_ram_bytes_; }
    void set_idle_resource_eviction(std::function<bool()> evict) { evict_idle_resource_ = std::move(evict); }
    const std::string& host_memory_error() const { return host_memory_error_; }
    void clear_host_memory_error() { host_memory_error_.clear(); }
    size_t available_vram_for_fit(ggml_backend_t backend, size_t free_bytes, size_t total_bytes) const;
    RAMBudget available_ram_for_fit() const;
    void set_weight_use_priorities(std::map<std::string, size_t> priorities) { planned_next_use_ = std::move(priorities); }

    const ModelLoader& loader() const { return default_resource_.model_loader_; }

    bool set_loader(ModelLoader loader);
    bool add_file(const std::string& path, const std::string& prefix = "", ModelLoader::FileId* id = nullptr, bool force = false);
    bool del_file(ModelLoader::FileId id);
    bool refresh_files();
    ModelLoader::FileId register_model_source(ModelLoader loader);
    bool unregister_model_source(ModelLoader::FileId file);
    ModelLoader::FileVersions source_versions(const std::set<ModelComponent>& components, const ModelLoader& loader) const;
    size_t registered_params_size(const std::set<ModelComponent>& components) const;

    void prepare_file_io() { default_resource_.model_loader_.process_model_files(default_resource_.enable_mmap_, default_resource_.writable_mmap_); }
    bool load_float_tensor(const std::string& name, std::vector<float>& data) {
        return default_resource_.model_loader_.load_float_tensor(name, data, default_resource_.n_threads_, default_resource_.enable_mmap_);
    }

    void set_n_threads(int n_threads) {
        default_resource_.n_threads_ = n_threads;
        default_resource_.model_loader_.set_n_threads(n_threads);
    }
    void set_segmented_compute_disabled(bool disabled) {
        default_resource_.segmented_compute_disabled_ = disabled;
    }
    void set_prefetch_disabled(bool disabled) { default_resource_.prefetch_disabled_ = disabled; }
    void set_enable_mmap(bool enable_mmap) { default_resource_.enable_mmap_ = enable_mmap; }
    void set_writable_mmap(bool writable_mmap) { default_resource_.writable_mmap_ = writable_mmap; }
    void set_common_ignore_tensors(std::set<std::string> ignore_tensors);
    bool prepare_lora_sources(std::vector<LoraSpec>& loras);
    bool set_loras(std::vector<LoraSpec> loras, SDVersion version, std::set<std::string> targets = {});
    void set_split_buffer_type(ggml_backend_t compute_backend, ggml_backend_buffer_type_t split_buft, const std::vector<std::pair<ggml_backend_t, size_t>>& device_limits);

    static bool tensor_shape_supports_split_buffer(const ggml_tensor* tensor);

    std::set<std::string> tensor_names() const;

    bool register_param_tensors(ModelComponent component,
                                std::map<std::string, ggml_tensor*> tensors,
                                ResidencyMode residency_mode,
                                ggml_backend_t compute_backend,
                                ggml_backend_t params_backend,
                                size_t* registered_tensor_size                         = nullptr,
                                bool allow_split_buffer                                = false,
                                bool params_follow_compute_backend                     = false,
                                const std::map<ggml_tensor*, enum ggml_op>* tensor_ops = nullptr,
                                ModelLoader::FileId source_file                        = 0,
                                SDVersion source_version                               = VERSION_COUNT);

    ggml_tensor* resolve_param_tensor(ggml_tensor* tensor) const override;
    bool unregister_param_tensors(const std::vector<ggml_tensor*>& tensors);

    bool unregister_param_tensors(ModelComponent component,
                                  size_t* registered_tensor_size = nullptr);

    template <typename Runner>
    bool register_runner_params(ModelComponent component,
                                Runner& runner,
                                ResidencyMode residency_mode,
                                ggml_backend_t compute_backend,
                                ggml_backend_t params_backend,
                                size_t* registered_tensor_size = nullptr) {
        std::map<std::string, ggml_tensor*> tensors;
        runner.get_param_tensors(tensors);
        return register_param_tensors(component,
                                      std::move(tensors),
                                      residency_mode,
                                      compute_backend,
                                      params_backend,
                                      registered_tensor_size);
    }

    template <typename Runner>
    bool register_runner_params(ModelComponent component,
                                Runner& runner,
                                const std::string& prefix,
                                ResidencyMode residency_mode,
                                ggml_backend_t compute_backend,
                                ggml_backend_t params_backend,
                                size_t* registered_tensor_size = nullptr) {
        std::map<std::string, ggml_tensor*> tensors;
        runner.get_param_tensors(tensors, prefix);
        return register_param_tensors(component,
                                      std::move(tensors),
                                      residency_mode,
                                      compute_backend,
                                      params_backend,
                                      registered_tensor_size);
    }

    bool validate_registered_tensors();
    bool validate_param_tensors(const std::vector<ggml_tensor*>& tensors);
    bool load_all_params_eagerly();

    bool assign_compute_backend(const std::vector<ggml_tensor*>& tensors,
                                ggml_backend_t compute_backend) override;
    sd::AllocStatus prepare_params_status(const std::vector<ggml_tensor*>& tensors, uintptr_t prefetch_owner = 0) override;
    bool ensure_host_memory(size_t pending, const std::vector<ggml_tensor*>& protected_params, size_t pending_device_commit = 0, bool require_available = false) override;
    void register_runtime_owner(uintptr_t owner_id) override;
    void remove_runtime_owner(uintptr_t owner_id) override;
    bool fits_compute_backend_capacity(const DeviceMemoryRequest& request,
                                       const std::vector<ggml_tensor*>& required_params,
                                       DeviceMemoryCheck check) const override;
    bool segmented_compute_enabled() const override { return !default_resource_.segmented_compute_disabled_; }
    bool prefetch_enabled() const override { return !default_resource_.prefetch_disabled_; }
    void release_compute_backend_params(const std::vector<ggml_tensor*>& tensors) override;
    void evict_compute_backend_params(const std::vector<ggml_tensor*>& tensors) override;
    WeightResidencyInfo inspect_compute_backend_params(
        const std::vector<ggml_tensor*>& tensors) const override;
    void update_runtime_residency(uintptr_t owner_id,
                                  ggml_backend_t compute_backend,
                                  size_t resident_bytes) override;
    sd::AllocStatus reserve_compute_backend_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& required_params,
        const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
        const std::vector<ggml_tensor*>& protected_params,
        std::string* device_memory_error) override;
    DeviceMemoryCapacity inspect_compute_backend_capacity(
        const DeviceMemoryRequest& request,
        const std::vector<ggml_tensor*>& params,
        DeviceMemoryCheck check = DeviceMemoryCheck::Inspect,
        bool log_details        = false) const override;
    std::vector<WeightResidencyBlock> evictable_compute_backend_blocks(
        ggml_backend_t backend,
        const std::vector<ggml_tensor*>& protected_params) const;
    bool evict_compute_backend_block(const WeightResidencyBlock& block, PrefetchBuffer* prefetch_buffer = nullptr, const std::vector<ggml_tensor*>* protected_params = nullptr) override;
    std::vector<WeightResidencyBlock> plan_reclaim(const DeviceMemoryRequest& request,
                                                   const std::vector<ggml_tensor*>& required_params,
                                                   const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                                                   const std::vector<ggml_tensor*>& protected_params) const override;
    WeightPrefetchResult prepare_prefetch_params(
        uintptr_t owner_id,
        const WeightResidencyInfo& info,
        PrefetchBuffer* prefetch_buffer = nullptr) override;
    void submit_prefetched_params(uintptr_t owner_id) override;
    void activate_prefetched_params(uintptr_t owner_id) override;
    void clear_prefetched_params(uintptr_t owner_id) override;
};

// Runner policy is resource-local. All handles share the manager's engine,
// weight residency and memory budgets.
class ModelManager::ResourceHandle final : public DeviceResidencyManager {
    const std::shared_ptr<ModelManager> manager_;
    const ResourceId id_;

    Resource& resource() const { return manager_->resource_at(id_); }

public:
    explicit ResourceHandle(std::shared_ptr<ModelManager> manager)
        : manager_(std::move(manager)), id_(manager_->create_resource()) {}
    ResourceHandle(std::shared_ptr<ModelManager> manager, ResourceId id)
        : manager_(std::move(manager)), id_(id) {}

    bool remove() { return manager_->remove_resource(id_); }
    ResourceMemory memory() const { return manager_->resource_memory(resource()); }
    void set_layer_split(bool enabled, std::vector<ggml_backend_t> backends = {}) {
        resource().layer_split_          = enabled;
        resource().layer_split_backends_ = enabled ? std::move(backends) : std::vector<ggml_backend_t>{};
    }
    bool place_params(ggml_backend_t backend, ResidencyMode mode) { return manager_->place_resource_params(resource(), backend, mode); }
    const ModelLoader& loader() const { return resource().model_loader_; }
    ModelLoader base_loader() const;
    ModelLoader::Dependencies dependencies() const;
    bool set_loader(ModelLoader loader) { return manager_->set_loader(resource(), std::move(loader)); }
    bool del_file(ModelLoader::FileId file) { return manager_->del_file(resource(), file); }
    ModelLoader::FileId register_model_source(ModelLoader loader) {
        return manager_->register_model_source(resource(), std::move(loader));
    }
    const ModelLoader& model_source(ModelLoader::FileId file) const { return resource().model_sources_.at(file); }
    bool unregister_model_source(ModelLoader::FileId file) { return manager_->unregister_model_source(resource(), file); }
    void prepare_file_io() {
        auto& r = resource();
        r.model_loader_.process_model_files(r.enable_mmap_, r.writable_mmap_);
    }
    bool load_float_tensor(const std::string& name, std::vector<float>& data) {
        auto& r = resource();
        return r.model_loader_.load_float_tensor(name, data, r.n_threads_, r.enable_mmap_);
    }
    size_t registered_params_size(const std::set<ModelComponent>& components) const {
        return manager_->registered_params_size(resource(), components);
    }
    void set_n_threads(int n_threads) {
        auto& r      = resource();
        r.n_threads_ = n_threads;
        r.model_loader_.set_n_threads(n_threads);
    }
    void set_enable_mmap(bool enabled) { resource().enable_mmap_ = enabled; }
    void set_segmented_compute_disabled(bool disabled) { resource().segmented_compute_disabled_ = disabled; }
    void set_prefetch_disabled(bool disabled) { resource().prefetch_disabled_ = disabled; }
    void set_shared_weights(std::string key) { resource().shared_weights_key_ = std::move(key); }
    void set_split_buffer_type(ggml_backend_t backend, ggml_backend_buffer_type_t type, const std::vector<std::pair<ggml_backend_t, size_t>>& limits) {
        manager_->set_split_buffer_type(resource(), backend, type, limits);
    }
    bool prepare_lora_sources(std::vector<LoraSpec>& loras) { return manager_->prepare_lora_sources(resource(), loras); }
    bool set_loras(std::vector<LoraSpec> loras, SDVersion version, std::set<std::string> targets) {
        return manager_->set_loras(resource(), std::move(loras), version, std::move(targets));
    }
    std::set<std::string> tensor_names() const { return manager_->tensor_names(resource()); }
    bool register_param_tensors(ModelComponent component, std::map<std::string, ggml_tensor*> tensors, ResidencyMode mode, ggml_backend_t compute_backend, ggml_backend_t params_backend, size_t* size = nullptr, bool allow_split_buffer = false, bool follow_compute = false, const std::map<ggml_tensor*, enum ggml_op>* tensor_ops = nullptr, ModelLoader::FileId source_file = 0, SDVersion source_version = VERSION_COUNT) {
        return manager_->register_param_tensors(resource(), component, std::move(tensors), mode, compute_backend, params_backend,
                                                size, allow_split_buffer, follow_compute, tensor_ops, source_file, source_version);
    }
    bool unregister_param_tensors(ModelComponent component) {
        return manager_->unregister_param_tensors(resource(), component, nullptr);
    }
    bool unregister_param_tensors(const std::vector<ggml_tensor*>& tensors) {
        return manager_->unregister_param_tensors(tensors, &resource());
    }
    bool validate_registered_tensors() { return manager_->validate_registered_tensors(resource()); }
    bool validate_param_tensors(const std::vector<ggml_tensor*>& tensors) {
        return manager_->validate_param_tensors(tensors, &resource());
    }
    bool load_all_params_eagerly() { return manager_->load_all_params_eagerly(resource()); }

    std::shared_ptr<sd::ExecutionEngine> execution_engine() override { return manager_->execution_engine(); }
    bool segmented_compute_enabled() const override { return !resource().segmented_compute_disabled_; }
    bool prefetch_enabled() const override { return !resource().prefetch_disabled_; }
    size_t context_vram_limit(ggml_backend_t backend) const override { return manager_->max_vram_bytes(backend); }
    void register_runtime_owner(uintptr_t owner) override { manager_->register_runtime_owner(owner); }
    void remove_runtime_owner(uintptr_t owner) override { manager_->remove_runtime_owner(owner); }
    bool fits_compute_backend_capacity(const DeviceMemoryRequest& request, const std::vector<ggml_tensor*>& params, DeviceMemoryCheck check) const override {
        return manager_->fits_compute_backend_capacity(request, params, check);
    }
    bool assign_compute_backend(const std::vector<ggml_tensor*>& tensors, ggml_backend_t backend) override {
        return manager_->assign_compute_backend(tensors, backend);
    }
    ggml_tensor* resolve_param_tensor(ggml_tensor* tensor) const override { return manager_->resolve_param_tensor(tensor); }
    sd::AllocStatus prepare_params_status(const std::vector<ggml_tensor*>& tensors, uintptr_t prefetch_owner = 0) override {
        return manager_->prepare_params_status(tensors, prefetch_owner);
    }
    void release_compute_backend_params(const std::vector<ggml_tensor*>& tensors) override {
        manager_->release_compute_backend_params(tensors);
    }
    void evict_compute_backend_params(const std::vector<ggml_tensor*>& tensors) override {
        manager_->evict_compute_backend_params(tensors);
    }
    WeightResidencyInfo inspect_compute_backend_params(const std::vector<ggml_tensor*>& tensors) const override {
        return manager_->inspect_compute_backend_params(tensors);
    }
    void update_runtime_residency(uintptr_t owner, ggml_backend_t backend, size_t bytes) override {
        manager_->update_runtime_residency(owner, backend, bytes);
    }
    bool ensure_host_memory(size_t pending, const std::vector<ggml_tensor*>& protected_params, size_t pending_device_commit = 0, bool require_available = false) override {
        return manager_->ensure_host_memory(pending, protected_params, pending_device_commit, require_available);
    }
    sd::AllocStatus reserve_compute_backend_capacity(const DeviceMemoryRequest& request,
                                                     const std::vector<ggml_tensor*>& required,
                                                     const std::vector<std::vector<ggml_tensor*>>& preferred,
                                                     const std::vector<ggml_tensor*>& protected_params,
                                                     std::string* device_memory_error) override {
        return manager_->reserve_compute_backend_capacity(request, required, preferred, protected_params, device_memory_error);
    }
    DeviceMemoryCapacity inspect_compute_backend_capacity(const DeviceMemoryRequest& request,
                                                          const std::vector<ggml_tensor*>& params,
                                                          DeviceMemoryCheck check,
                                                          bool log_details) const override {
        return manager_->inspect_compute_backend_capacity(request, params, check, log_details);
    }
    bool evict_compute_backend_block(const WeightResidencyBlock& block, PrefetchBuffer* prefetch_buffer, const std::vector<ggml_tensor*>* protected_params) override {
        return manager_->evict_compute_backend_block(block, prefetch_buffer, protected_params);
    }
    std::vector<WeightResidencyBlock> plan_reclaim(const DeviceMemoryRequest& request,
                                                   const std::vector<ggml_tensor*>& required_params,
                                                   const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                                                   const std::vector<ggml_tensor*>& protected_params) const override {
        return manager_->plan_reclaim(request, required_params, preferred_eviction_order, protected_params);
    }

    WeightPrefetchResult prepare_prefetch_params(
        uintptr_t owner,
        const WeightResidencyInfo& info,
        PrefetchBuffer* prefetch_buffer = nullptr) override {
        return manager_->prepare_prefetch_params(owner, info, prefetch_buffer);
    }
    void submit_prefetched_params(uintptr_t owner) override {
        manager_->submit_prefetched_params(owner);
    }
    void activate_prefetched_params(uintptr_t owner) override {
        manager_->activate_prefetched_params(owner);
    }
    void clear_prefetched_params(uintptr_t owner) override { manager_->clear_prefetched_params(owner); }
};

#endif  // __MODEL_MANAGER_H__

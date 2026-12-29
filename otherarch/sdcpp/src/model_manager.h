#ifndef __MODEL_MANAGER_H__
#define __MODEL_MANAGER_H__

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "core/max_vram.h"
#include "model_component.h"
#include "model_loader.h"
#include "weights/device_residency_manager.h"
#include "weights/residency.h"

struct LoraModel;
namespace sd::lora {
    struct MergeCandidate;
    struct MergeContext;
}

// Model resources: their files, registered weights and LoRA configuration. Every copy of the
// weights belongs to the residency it owns, which also serves the runtime's residency interface.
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

    using RAMBudget = sd::weights::Residency::RAMBudget;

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
    struct Resource : sd::weights::Resource {
        std::map<ggml_backend_t, ggml_backend_buffer_type_t> split_buffer_types_;
        bool warned_split_lora_skip_ = false;
        std::vector<LoraSpec> loras_;
        std::set<ModelLoader::FileId> lora_sources_;
        SDVersion lora_version_                        = VERSION_COUNT;
        enum sd_segmented_compute_t segmented_compute_ = SD_SEGMENTED_COMPUTE_AUTO;
        bool prefetch_disabled_                        = false;
        bool layer_split_                              = false;
        // Devices a layer split spans; tensors move to them only when the first graph is built.
        std::vector<ggml_backend_t> layer_split_backends_;
    };
    class ResourceMerge;

    using TensorState = sd::weights::TensorState;
    using WeightStore = sd::weights::WeightStore;
    using Residency   = sd::weights::Residency;
    using MergeUnit   = sd::weights::MergeUnit;

    static Resource& resource_of(const TensorState& state) { return *static_cast<Resource*>(state.resource); }

    Resource default_resource_;
    std::map<ResourceId, Resource> resources_;
    ResourceId next_resource_id_ = 1;
    // Declared after the resources: pending reads use their model files until it is destroyed.
    Residency residency_{[this] { return make_merge(); }};

    const WeightStore& store() const { return residency_.store(); }

    static std::vector<TensorStorage> find_tensor_sources(const TensorState& state, const String2TensorStorage& sources);
    static const ModelLoader& source_loader(const Resource& resource, ModelLoader::FileId file);
    // The units as copies for the LoRA layer to write; fails when a copy is not ready. Row-split
    // targets are skipped and committed as merged.
    bool merge_candidates(Resource& resource,
                          const std::vector<MergeUnit>& units,
                          const sd::weights::LoraMerge::CommitMerged& commit,
                          std::vector<sd::lora::MergeCandidate>& candidates,
                          std::vector<TensorState*>& owners);
    sd::lora::MergeContext merge_context(Resource& resource, const std::set<std::string>& model_tensor_names);
    std::unique_ptr<sd::weights::LoraMerge> make_merge();

    Resource& resource_at(ResourceId id) { return id == 0 ? default_resource_ : resources_.at(id); }
    void set_shared_weights(Resource& resource, std::string key) { residency_.set_shared_weights(resource, std::move(key)); }
    bool set_loader(Resource& resource, ModelLoader loader);
    bool place_resource_params(Resource& resource, ggml_backend_t backend, ResidencyMode mode);
    ResourceMemory resource_memory(const Resource& resource) const;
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
    bool load_all_params_eagerly(const Resource& resource) { return residency_.load_eagerly(resource); }

public:
    ModelManager();
    ~ModelManager() override;

    void check_residency() const { residency_.check_residency(); }

    class ResourceHandle;

    ResourceId create_resource();
    bool remove_resource(ResourceId id);
    void set_max_vram(sd::MaxVramAssignment limit) { residency_.set_max_vram(std::move(limit)); }
    bool set_max_ram(size_t bytes) { return residency_.set_max_ram(bytes); }
    const sd::MaxVramAssignment& max_vram() const { return residency_.max_vram(); }
    size_t max_vram_bytes(ggml_backend_t backend) const { return residency_.max_vram_bytes(backend); }
    size_t max_ram() const { return residency_.max_ram(); }
    void set_idle_resource_eviction(std::function<bool()> evict) { residency_.set_idle_resource_eviction(std::move(evict)); }
    const std::string& host_memory_error() const { return residency_.host_memory_error(); }
    void clear_host_memory_error() { residency_.clear_host_memory_error(); }
    size_t available_vram_for_fit(ggml_backend_t backend, size_t free_bytes, size_t total_bytes) const {
        return residency_.available_vram_for_fit(backend, free_bytes, total_bytes);
    }
    RAMBudget available_ram_for_fit() const { return residency_.available_ram_for_fit(); }
    void set_weight_use_priorities(std::map<std::string, size_t> priorities) { residency_.set_weight_use_priorities(std::move(priorities)); }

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
    void set_segmented_compute_mode(enum sd_segmented_compute_t mode) {
        default_resource_.segmented_compute_ = mode;
    }
    void set_prefetch_disabled(bool disabled) { default_resource_.prefetch_disabled_ = disabled; }
    void set_enable_mmap(bool enable_mmap) { default_resource_.enable_mmap_ = enable_mmap; }
    void set_writable_mmap(bool writable_mmap) { default_resource_.writable_mmap_ = writable_mmap; }
    void set_common_ignore_tensors(std::set<std::string> ignore_tensors);
    bool prepare_lora_sources(std::vector<LoraSpec>& loras);
    bool set_loras(std::vector<LoraSpec> loras, SDVersion version, std::set<std::string> targets = {});
    void set_split_buffer_type(ggml_backend_t compute_backend, ggml_backend_buffer_type_t split_buft, const std::vector<std::pair<ggml_backend_t, size_t>>& device_limits);

    static bool tensor_shape_supports_split_buffer(const ggml_tensor* tensor) { return Residency::tensor_shape_supports_split_buffer(tensor); }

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

    Residency& residency() override { return residency_; }
    enum sd_segmented_compute_t segmented_compute_mode() const override { return default_resource_.segmented_compute_; }
    bool prefetch_enabled() const override { return !default_resource_.prefetch_disabled_; }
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
    ResourceId id() const { return id_; }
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
    void set_segmented_compute_mode(enum sd_segmented_compute_t mode) { resource().segmented_compute_ = mode; }
    void set_prefetch_disabled(bool disabled) { resource().prefetch_disabled_ = disabled; }
    void set_shared_weights(std::string key) { manager_->set_shared_weights(resource(), std::move(key)); }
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
    Residency& residency() override { return manager_->residency(); }
    enum sd_segmented_compute_t segmented_compute_mode() const override { return resource().segmented_compute_; }
    bool prefetch_enabled() const override { return !resource().prefetch_disabled_; }
    size_t context_vram_limit(ggml_backend_t backend) const override { return manager_->max_vram_bytes(backend); }
};

#endif  // __MODEL_MANAGER_H__

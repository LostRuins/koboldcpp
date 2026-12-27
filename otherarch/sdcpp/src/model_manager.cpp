#include "model_manager.h"

#include <algorithm>
#include <cstdint>
#include <set>
#include <unordered_set>

#include "core/util.h"

static bool lora_specs_equal(const std::vector<ModelManager::LoraSpec>& lhs,
                             const std::vector<ModelManager::LoraSpec>& rhs) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (lhs[i].path != rhs[i].path ||
            lhs[i].multiplier != rhs[i].multiplier ||
            lhs[i].is_high_noise != rhs[i].is_high_noise ||
            lhs[i].tensor_name_prefix_filter != rhs[i].tensor_name_prefix_filter ||
            lhs[i].required != rhs[i].required ||
            lhs[i].file_id != rhs[i].file_id || lhs[i].file_revision != rhs[i].file_revision) {
            return false;
        }
    }
    return true;
}

ModelManager::ModelManager() {
    residency_.add_resource(default_resource_);
}

ModelManager::~ModelManager() {
    residency_.release_all();
}

ModelManager::ResourceId ModelManager::create_resource() {
    const auto id  = next_resource_id_++;
    auto& resource = resources_.try_emplace(id).first->second;
    resource.id    = id;
    residency_.add_resource(resource);
    return id;
}

bool ModelManager::remove_resource(ResourceId id) {
    auto found = resources_.find(id);
    if (found == resources_.end() || found->second.applying_loras_)
        return false;
    std::unordered_set<TensorState*> states;
    for (const auto& state : store().tensor_states()) {
        if (state->resource == &found->second)
            states.insert(state.get());
    }
    if (!residency_.unregister(states, nullptr))
        return false;
    residency_.set_shared_weights(found->second, {});
    residency_.remove_resource(found->second);
    resources_.erase(found);
    return true;
}

void ModelManager::set_common_ignore_tensors(std::set<std::string> ignore_tensors) {
    residency_.set_ignored_prefixes(std::move(ignore_tensors));
}

bool ModelManager::prepare_lora_sources(std::vector<LoraSpec>& loras) {
    return prepare_lora_sources(default_resource_, loras);
}

bool ModelManager::set_loras(std::vector<LoraSpec> loras, SDVersion version, std::set<std::string> targets) {
    return set_loras(default_resource_, std::move(loras), version, std::move(targets));
}

std::set<std::string> ModelManager::tensor_names() const {
    return tensor_names(default_resource_);
}

void ModelManager::set_split_buffer_type(ggml_backend_t backend, ggml_backend_buffer_type_t type, const std::vector<std::pair<ggml_backend_t, size_t>>& device_limits) {
    set_split_buffer_type(default_resource_, backend, type, device_limits);
}

bool ModelManager::register_param_tensors(ModelComponent component, std::map<std::string, ggml_tensor*> tensors, ResidencyMode mode, ggml_backend_t compute_backend, ggml_backend_t params_backend, size_t* size, bool allow_split_buffer, bool follow_compute, const std::map<ggml_tensor*, enum ggml_op>* tensor_ops, ModelLoader::FileId source_file, SDVersion source_version) {
    return register_param_tensors(default_resource_, component, std::move(tensors), mode, compute_backend, params_backend,
                                  size, allow_split_buffer, follow_compute, tensor_ops, source_file, source_version);
}

bool ModelManager::unregister_param_tensors(ModelComponent component, size_t* size) {
    return unregister_param_tensors(default_resource_, component, size);
}

bool ModelManager::load_all_params_eagerly() {
    return residency_.load_eagerly(default_resource_);
}

bool ModelManager::validate_registered_tensors() {
    return validate_registered_tensors(default_resource_);
}

bool ModelManager::prepare_lora_sources(Resource& resource, std::vector<LoraSpec>& loras) {
    ModelLoader candidate = resource.model_loader_;
    std::vector<LoraSpec> resolved;
    std::set<ModelLoader::FileId> sources;
    for (auto spec : loras) {
        const std::string prefix = spec.is_high_noise ? "lora.model.high_noise_" : "lora.";
        if (!candidate.add_file(spec.path, prefix, &spec.file_id, false, ModelLoader::FileScope::Isolated)) {
            if (spec.required)
                return false;
            LOG_WARN("cannot register LoRA source '%s'", spec.path.c_str());
            continue;
        }
        spec.file_revision = candidate.file_revision(spec.file_id);
        sources.insert(spec.file_id);
        resolved.push_back(std::move(spec));
    }
    for (auto id : resource.lora_sources_) {
        if (sources.count(id) == 0)
            candidate.del_file(id);
    }
    if (!set_loader(resource, std::move(candidate)))
        return false;
    resource.lora_sources_ = std::move(sources);
    loras                  = std::move(resolved);
    return true;
}

bool ModelManager::set_loras(Resource& resource, std::vector<LoraSpec> loras, SDVersion version, std::set<std::string> targets) {
    if (std::any_of(loras.begin(), loras.end(), [](const LoraSpec& spec) { return spec.file_id == 0; }) &&
        !prepare_lora_sources(resource, loras))
        return false;
    for (auto& spec : loras) {
        spec.file_revision = resource.model_loader_.file_revision(spec.file_id);
        if (spec.file_revision == 0)
            return false;
    }
    if (resource.lora_version_ == version && lora_specs_equal(resource.loras_, loras) &&
        resource.lora_targets_ == targets) {
        resource.loras_ = std::move(loras);
        return true;
    }
    if (residency_.executing() || std::any_of(store().tensor_states().begin(), store().tensor_states().end(), [&](const auto& state) {
            return state->resource == &resource && state->pin_count() != 0;
        })) {
        LOG_ERROR("cannot change LoRA configuration during execution");
        return false;
    }
    resource.loras_        = std::move(loras);
    resource.has_loras_    = !resource.loras_.empty();
    resource.lora_targets_ = std::move(targets);
    resource.lora_version_ = version;
    resource.current_lora_epoch_++;
    residency_.reset_merges(resource);
    return true;
}

std::set<std::string> ModelManager::tensor_names(const Resource& resource) const {
    std::set<std::string> names;
    for (const auto& state : store().tensor_states()) {
        if (state->resource == &resource && state->component != ModelComponent::LoRA &&
            (!resource.shared_weights_key_.empty() || resource.model_sources_.count(state->source_file) == 0)) {
            names.insert(state->name);
        }
    }
    return names;
}

size_t estimate_tensors_size(const std::map<std::string, ggml_tensor*>& tensors) {
    size_t size = 0;
    std::unordered_set<ggml_tensor*> seen;
    for (const auto& pair : tensors) {
        ggml_tensor* tensor = pair.second;
        if (tensor == nullptr || seen.find(tensor) != seen.end()) {
            continue;
        }
        seen.insert(tensor);
        size += ggml_nbytes(tensor);
    }
    return size;
}

void ModelManager::set_split_buffer_type(Resource& resource, ggml_backend_t compute_backend, ggml_backend_buffer_type_t split_buft, const std::vector<std::pair<ggml_backend_t, size_t>>& device_limits) {
    if (compute_backend == nullptr) {
        return;
    }
    if (split_buft == nullptr) {
        resource.split_buffer_types_.erase(compute_backend);
        return;
    }
    resource.split_buffer_types_[compute_backend] = split_buft;
    resource.split_buffer_limits_[split_buft]     = device_limits;
    residency_.set_split_devices(split_buft, device_limits);
}

bool ModelManager::register_param_tensors(Resource& resource, ModelComponent component, std::map<std::string, ggml_tensor*> tensors, ResidencyMode residency_mode, ggml_backend_t compute_backend, ggml_backend_t params_backend, size_t* registered_tensor_size, bool allow_split_buffer, bool params_follow_compute_backend, const std::map<ggml_tensor*, enum ggml_op>* tensor_ops, ModelLoader::FileId source_file, SDVersion source_version) {
    if (component == ModelComponent::Count) {
        LOG_ERROR("model manager tensor component is invalid");
        return false;
    }
    if (registered_tensor_size != nullptr) {
        *registered_tensor_size += estimate_tensors_size(tensors);
    }

    const auto scoped_sources = source_file != 0 ? source_loader(resource, source_file).file_tensors(source_file, source_version) : String2TensorStorage{};
    const auto& sources       = source_file != 0 ? scoped_sources : resource.model_loader_.get_tensor_storage_map();
    std::unordered_set<ggml_tensor*> new_tensors;
    std::vector<std::unique_ptr<TensorState>> new_states;
    new_states.reserve(tensors.size());

    for (const auto& pair : tensors) {
        const std::string& name = pair.first;
        ggml_tensor* tensor     = pair.second;
        if (tensor == nullptr) {
            continue;
        }
        if (store().tensor_index().count(tensor) != 0 || !new_tensors.insert(tensor).second) {
            LOG_ERROR("model manager tensor name '%s' is already registered", name.c_str());
            return false;
        }
        ggml_set_name(tensor, name.c_str());

        auto state               = std::make_unique<TensorState>();
        state->resource          = &resource;
        state->name              = name;
        state->tensor            = tensor;
        state->component         = component;
        state->source_file       = source_file;
        state->source_version    = source_version;
        state->sources           = find_tensor_sources(*state, sources);
        state->is_int8_weight    = !state->sources.empty() && state->sources.front().is_int8_tensorwise;
        state->residency_mode    = residency_mode;
        state->compute_backend   = compute_backend;
        state->preferred_backend = params_backend;
        auto split_buffer        = resource.split_buffer_types_.find(compute_backend);
        if (allow_split_buffer && split_buffer != resource.split_buffer_types_.end()) {
            state->split_buffer_type = split_buffer->second;
        }
        state->params_follow_compute_backend = params_follow_compute_backend;
        if (tensor_ops != nullptr) {
            auto op_it = tensor_ops->find(tensor);
            if (op_it != tensor_ops->end()) {
                state->usage_op = op_it->second;
            }
        }
        new_states.push_back(std::move(state));
    }

    std::map<std::string_view, TensorState*> weight_scales;
    for (const auto& state : new_states) {
        if (ends_with(state->name, ".weight_scale"))
            weight_scales.emplace(state->name, state.get());
    }
    for (const auto& state : new_states) {
        if (!state->is_int8_weight)
            continue;
        const auto scale = weight_scales.find(state->name + "_scale");
        if (scale != weight_scales.end()) {
            state->lora_int8_partner         = scale->second;
            scale->second->lora_int8_partner = state.get();
        }
    }

    residency_.add_weights(std::move(new_states));
    return true;
}

bool ModelManager::unregister_param_tensors(Resource& resource, ModelComponent component, size_t* registered_tensor_size) {
    std::unordered_set<TensorState*> states;
    for (auto& state : store().tensor_states()) {
        if (state->resource == &resource && state->component == component)
            states.insert(state.get());
    }
    return residency_.unregister(states, registered_tensor_size);
}

bool ModelManager::unregister_param_tensors(const std::vector<ggml_tensor*>& tensors) {
    return unregister_param_tensors(tensors, nullptr);
}

bool ModelManager::unregister_param_tensors(const std::vector<ggml_tensor*>& tensors, const Resource* resource) {
    std::unordered_set<TensorState*> states;
    for (auto tensor : tensors) {
        auto found = store().tensor_index().find(tensor);
        if (found != store().tensor_index().end()) {
            if (resource && found->second->resource != resource) {
                LOG_ERROR("cannot unregister a tensor from a different model resource");
                return false;
            }
            states.insert(found->second);
        }
    }
    return residency_.unregister(states, nullptr);
}

ModelManager::ResourceMemory ModelManager::resource_memory(const Resource& resource) const {
    ResourceMemory result;
    result.split = resource.layer_split_;
    for (const auto& state : store().tensor_states()) {
        if (state->resource != &resource || !state->tensor)
            continue;
        const auto bytes = ggml_nbytes(state->tensor);
        result.params_bytes += bytes;
        result.largest_tensor = std::max(result.largest_tensor, bytes);
        if (state->compute_backend && std::find(result.compute_backends.begin(), result.compute_backends.end(), state->compute_backend) == result.compute_backends.end())
            result.compute_backends.push_back(state->compute_backend);
        result.params_backend = state->preferred_backend;
        result.mode           = state->residency_mode;
        result.split          = result.split || state->split_buffer_type || state->tensor->view_src;
    }
    // Split participants are configured before every tensor is assigned to them.
    auto add_backend = [&](ggml_backend_t backend) {
        if (backend && std::find(result.compute_backends.begin(), result.compute_backends.end(), backend) == result.compute_backends.end())
            result.compute_backends.push_back(backend);
    };
    for (auto backend : resource.layer_split_backends_)
        add_backend(backend);
    for (const auto& [_, devices] : resource.split_buffer_limits_) {
        for (const auto& [backend, limit] : devices)
            add_backend(backend);
    }
    return result;
}

bool ModelManager::place_resource_params(Resource& resource, ggml_backend_t backend, ResidencyMode mode) {
    if (resource.layer_split_)
        return false;
    std::unordered_set<TensorState*> changed;
    for (const auto& state : store().tensor_states())
        if (state->resource == &resource && (state->preferred_backend != backend || state->residency_mode != mode)) {
            if (state->split_buffer_type || state->tensor->view_src)
                return false;
            changed.insert(state.get());
        }
    return residency_.relocate(changed, backend, mode);
}

bool ModelManager::validate_registered_tensors(const Resource& resource) {
    bool ok = true;
    std::vector<TensorState*> share;
    for (const auto& state : store().tensor_states()) {
        if (state->resource != &resource)
            continue;
        bool state_ok = residency_.validate_tensor(*state);
        if (state_ok) {
            state->metadata_validated = true;
            if (!resource.shared_weights_key_.empty() && !state->loaded() &&
                !state->staged())
                share.push_back(state.get());
        }
        ok = state_ok && ok;
    }
    if (ok)
        residency_.reuse_shared_weights(share);
    return ok;
}

bool ModelManager::validate_param_tensors(const std::vector<ggml_tensor*>& tensors) {
    return validate_param_tensors(tensors, nullptr);
}

bool ModelManager::validate_param_tensors(const std::vector<ggml_tensor*>& tensors, const Resource* resource) {
    std::vector<TensorState*> states;
    if (!residency_.resolve(tensors, states)) {
        return false;
    }
    for (auto* state : states) {
        if (resource && state->resource != resource) {
            LOG_ERROR("cannot validate a tensor from a different model resource");
            return false;
        }
        if (!residency_.validate_tensor(*state)) {
            return false;
        }
        state->metadata_validated = true;
    }
    return true;
}

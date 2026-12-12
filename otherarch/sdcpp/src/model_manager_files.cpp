#include "model_manager.h"

#include <algorithm>
#include <string_view>

#include "core/util.h"
#include "weights/sources.h"

ModelLoader ModelManager::ResourceHandle::base_loader() const {
    const auto& source = resource();
    auto loader        = source.model_loader_;
    for (auto file : source.lora_sources_)
        loader.del_file(file);
    return loader;
}

ModelLoader::Dependencies ModelManager::ResourceHandle::dependencies() const {
    const auto& source = resource();
    auto result        = source.model_loader_.dependencies();
    for (const auto& [_, loader] : source.model_sources_) {
        auto dependencies = loader.dependencies();
        result.insert(result.end(), dependencies.begin(), dependencies.end());
    }
    return result;
}

std::vector<TensorStorage> ModelManager::find_tensor_sources(const TensorState& state, const String2TensorStorage& sources) {
    return sd::weights::find_sources(state.name, state.tensor->ne, state.component == ModelComponent::LoRA, sources);
}

bool ModelManager::set_loader(ModelLoader loader) {
    return set_loader(default_resource_, std::move(loader));
}

bool ModelManager::del_file(ModelLoader::FileId file) {
    return del_file(default_resource_, file);
}

ModelLoader::FileId ModelManager::register_model_source(ModelLoader loader) {
    return register_model_source(default_resource_, std::move(loader));
}

bool ModelManager::unregister_model_source(ModelLoader::FileId file) {
    return unregister_model_source(default_resource_, file);
}

size_t ModelManager::registered_params_size(const std::set<ModelComponent>& components) const {
    return registered_params_size(default_resource_, components);
}

bool ModelManager::set_loader(Resource& resource, ModelLoader loader) {
    if (residency_.executing() || std::any_of(store().tensor_states().begin(), store().tensor_states().end(), [&](const auto& state) {
            return state->resource == &resource && state->pin_count() != 0;
        })) {
        LOG_ERROR("cannot update model sources during execution");
        return false;
    }
    std::map<std::pair<ModelLoader::FileId, SDVersion>, String2TensorStorage> scoped;
    auto sources_for = [&](const TensorState& state) -> const String2TensorStorage& {
        if (state.source_file == 0)
            return loader.get_tensor_storage_map();
        auto key   = std::make_pair(state.source_file, state.source_version);
        auto found = scoped.find(key);
        if (found == scoped.end())
            found = scoped.emplace(key, resource.model_sources_.count(key.first) != 0
                                            ? source_loader(resource, key.first).file_tensors(key.first, key.second)
                                            : loader.file_tensors(key.first, key.second))
                        .first;
        return found->second;
    };
    bool lora_changed = false;
    for (const auto& spec : resource.loras_) {
        lora_changed |= loader.file_revision(spec.file_id) != spec.file_revision;
    }
    std::unordered_set<TensorState*> changed;
    for (const auto& state : store().tensor_states()) {
        if (state->resource != &resource)
            continue;
        const auto sources = find_tensor_sources(*state, sources_for(*state));
        if (!sd::weights::same_sources(sources, state->sources) ||
            (lora_changed && state->component != ModelComponent::LoRA && state->applied_epoch() != UINT64_MAX)) {
            changed.insert(state.get());
        }
    }
    residency_.invalidate_sources(changed);
    for (auto* state : changed) {
        state->sources = find_tensor_sources(*state, sources_for(*state));
    }
    if (lora_changed) {
        ++resource.current_lora_epoch_;
        residency_.drop_merged_caches(resource);
        for (auto& spec : resource.loras_)
            spec.file_revision = loader.file_revision(spec.file_id);
    }
    resource.model_loader_ = std::move(loader);
    resource.model_loader_.set_n_threads(resource.n_threads_);
    return true;
}

bool ModelManager::add_file(const std::string& path, const std::string& prefix, ModelLoader::FileId* id, bool force) {
    const auto& resource  = default_resource_;
    ModelLoader candidate = resource.model_loader_;
    ModelLoader::FileId added_id;
    if (!candidate.add_file(path, prefix, &added_id, force) || !set_loader(default_resource_, std::move(candidate))) {
        return false;
    }
    if (id != nullptr) {
        *id = added_id;
    }
    return true;
}

bool ModelManager::del_file(Resource& resource, ModelLoader::FileId id) {
    ModelLoader candidate = resource.model_loader_;
    return candidate.del_file(id) && set_loader(resource, std::move(candidate));
}

bool ModelManager::refresh_files() {
    const auto& resource  = default_resource_;
    ModelLoader candidate = resource.model_loader_;
    return candidate.refresh_files() && set_loader(default_resource_, std::move(candidate));
}

ModelLoader::FileVersions ModelManager::source_versions(const std::set<ModelComponent>& components, const ModelLoader& loader) const {
    const auto& resource = default_resource_;
    ModelLoader::FileVersions versions;
    const auto& sources = loader.get_tensor_storage_map();
    for (const auto& state : store().tensor_states()) {
        if (state->resource != &resource || components.count(state->component) == 0) {
            continue;
        }
        if (state->source_file != 0) {
            versions[state->source_file] = resource.model_sources_.count(state->source_file) != 0
                                               ? source_loader(resource, state->source_file).file_revision(state->source_file)
                                               : loader.file_revision(state->source_file);
            continue;
        }
        for (const auto& source : find_tensor_sources(*state, sources)) {
            versions[source.file_id] = source.file_revision;
        }
    }
    return versions;
}

size_t ModelManager::registered_params_size(const Resource& resource, const std::set<ModelComponent>& components) const {
    size_t bytes = 0;
    std::unordered_set<const ggml_tensor*> seen;
    for (const auto& state : store().tensor_states()) {
        if (state->resource == &resource && components.count(state->component) != 0 && state->tensor != nullptr && seen.insert(state->tensor).second) {
            bytes += ggml_nbytes(state->tensor);
        }
    }
    return bytes;
}

const ModelLoader& ModelManager::source_loader(const Resource& resource, ModelLoader::FileId file) {
    auto found = resource.model_sources_.find(file);
    return found == resource.model_sources_.end() ? resource.model_loader_ : found->second;
}

ModelLoader::FileId ModelManager::register_model_source(Resource& resource, ModelLoader loader) {
    const auto versions = loader.file_versions();
    if (versions.size() != 1) {
        LOG_ERROR("a model source must contain exactly one root model file");
        return 0;
    }
    const auto file = versions.begin()->first;
    if (resource.model_loader_.file_revision(file) != 0 || resource.model_sources_.count(file) != 0) {
        LOG_ERROR("model source is already registered");
        return 0;
    }
    loader.set_n_threads(resource.n_threads_);
    resource.model_sources_.emplace(file, std::move(loader));
    return file;
}

bool ModelManager::unregister_model_source(Resource& resource, ModelLoader::FileId file) {
    if (std::any_of(store().tensor_states().begin(), store().tensor_states().end(), [&](const auto& state) {
            return state->resource == &resource && state->source_file == file;
        })) {
        LOG_ERROR("cannot unregister a model source while its weights are registered");
        return false;
    }
    return resource.model_sources_.erase(file) != 0;
}

#include "model_manager.h"

#include "core/backend_fit.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "model/adapter/lora.hpp"
#include "model/adapter/lora_merge.h"
#include "weights/accounting.h"
#include "weights/capacity.h"
#include "weights/weight_copy.h"
#include "weights/weight_reader.h"

static size_t aligned_offset(const void* buffer, size_t offset, size_t alignment) {
    GGML_ASSERT(alignment != 0 && (alignment & (alignment - 1)) == 0);
    size_t align = (alignment - ((reinterpret_cast<uintptr_t>(buffer) + offset) % alignment)) % alignment;
    return offset + align;
}

using sd::weights::BackendBuffer;
using HostWeightCopies = sd::weights::WeightCopies;
using sd::weights::copy_weights;
using sd::weights::weight_copy_bytes;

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

static bool backend_supports_host_buffer(ggml_backend_t backend) {
    if (backend == nullptr) {
        return false;
    }
    if (sd_backend_is_cpu(backend)) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    return props.caps.buffer_from_host_ptr;
}

static bool device_supports_param_op(ggml_backend_dev_t device,
                                     ggml_tensor* weight,
                                     enum ggml_op op,
                                     ggml_backend_buffer_type_t buft) {
    if (op == GGML_OP_NONE) {
        return true;
    }
    if (device == nullptr || weight == nullptr || buft == nullptr) {
        return false;
    }

    // Probe a detached copy so resident weights can be checked without touching their buffer.
    ggml_tensor probe = *weight;
    probe.buffer      = nullptr;
    probe.view_src    = nullptr;
    probe.view_offs   = 0;
    probe.data        = nullptr;
    probe.extra       = nullptr;

    ggml_init_params params;
    params.mem_size   = ggml_tensor_overhead() * 2;
    params.mem_buffer = nullptr;
    params.no_alloc   = true;
    ggml_context* ctx = ggml_init(params);
    if (ctx == nullptr) {
        return false;
    }

    ggml_tensor* op_tensor = nullptr;
    if (op == GGML_OP_GET_ROWS) {
        ggml_tensor* indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        op_tensor            = ggml_get_rows(ctx, &probe, indices);
    } else if (op == GGML_OP_CUSTOM) {
        op_tensor         = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        op_tensor->op     = op;
        op_tensor->src[0] = &probe;
    }
    if (op_tensor == nullptr) {
        ggml_free(ctx);
        return false;
    }

    probe.buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    if (probe.buffer == nullptr) {
        ggml_free(ctx);
        return false;
    }
    bool supported = ggml_backend_dev_supports_op(device, op_tensor);
    ggml_backend_buffer_free(probe.buffer);
    ggml_free(ctx);
    return supported;
}

ModelManager::~ModelManager() {
    release_all();
    release_prefetch();
}

ModelManager::ResourceId ModelManager::create_resource() {
    const auto id                               = next_resource_id_++;
    resources_.try_emplace(id).first->second.id = id;
    return id;
}

bool ModelManager::remove_resource(ResourceId id) {
    auto found = resources_.find(id);
    if (found == resources_.end() || found->second.applying_loras_)
        return false;
    std::unordered_set<TensorState*> states;
    for (const auto& state : store_.tensor_states()) {
        if (state->resource == &found->second)
            states.insert(state.get());
    }
    if (!unregister_tensor_states(states, nullptr))
        return false;
    resources_.erase(found);
    return true;
}

void ModelManager::set_common_ignore_tensors(std::set<std::string> ignore_tensors) {
    common_ignore_tensors_ = std::move(ignore_tensors);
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
    return load_all_params_eagerly(default_resource_);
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
    if (!runtime_owners_.empty() || std::any_of(store_.tensor_states().begin(), store_.tensor_states().end(), [&](const auto& state) {
            return state->resource == &resource && state->pin_count() != 0;
        })) {
        LOG_ERROR("cannot change LoRA configuration during execution");
        return false;
    }
    resource.loras_        = std::move(loras);
    resource.lora_targets_ = std::move(targets);
    resource.lora_version_ = version;
    resource.current_lora_epoch_++;
    resolved_tensor_states_.clear();
    reset_lora_applied_params(resource);
    return true;
}

std::set<std::string> ModelManager::tensor_names(const Resource& resource) const {
    std::set<std::string> names;
    for (const auto& state : store_.tensor_states()) {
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
    split_buffer_devices_[split_buft]             = device_limits;
}

bool ModelManager::tensor_shape_supports_split_buffer(const ggml_tensor* tensor) {
    return tensor != nullptr &&
           tensor->view_src == nullptr &&
           ggml_is_contiguous(tensor) &&
           ggml_n_dims(tensor) == 2 &&
           tensor->ne[0] >= 256 &&
           tensor->ne[1] >= 256;
}

ggml_backend_buffer_type_t ModelManager::split_buffer_type_for(const TensorState& state) const {
    if (!tensor_shape_supports_split_buffer(state.tensor)) {
        return nullptr;
    }
    return state.split_buffer_type;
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
        if (store_.tensor_index().count(tensor) != 0 || !new_tensors.insert(tensor).second) {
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
        store_.reset_location(*state);
        auto split_buffer = resource.split_buffer_types_.find(compute_backend);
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

    resolved_tensor_states_.clear();
    for (auto& state : new_states)
        store_.add_state(std::move(state));
    return true;
}

bool ModelManager::unregister_param_tensors(Resource& resource, ModelComponent component, size_t* registered_tensor_size) {
    std::unordered_set<TensorState*> states;
    for (auto& state : store_.tensor_states()) {
        if (state->resource == &resource && state->component == component)
            states.insert(state.get());
    }
    return unregister_tensor_states(states, registered_tensor_size);
}

bool ModelManager::unregister_param_tensors(const std::vector<ggml_tensor*>& tensors) {
    return unregister_param_tensors(tensors, nullptr);
}

bool ModelManager::unregister_param_tensors(const std::vector<ggml_tensor*>& tensors, const Resource* resource) {
    std::unordered_set<TensorState*> states;
    for (auto tensor : tensors) {
        auto found = store_.tensor_index().find(tensor);
        if (found != store_.tensor_index().end()) {
            if (resource && found->second->resource != resource) {
                LOG_ERROR("cannot unregister a tensor from a different model resource");
                return false;
            }
            states.insert(found->second);
        }
    }
    return unregister_tensor_states(states, nullptr);
}

bool ModelManager::unregister_tensor_states(const std::unordered_set<TensorState*>& target_states,
                                            size_t* registered_tensor_size,
                                            bool keep_registration) {
    size_t released_size = 0;
    for (auto& state : store_.tensor_states()) {
        if (state == nullptr || target_states.count(state.get()) == 0) {
            continue;
        }
        if (state->pin_count() > 0) {
            LOG_ERROR("model manager cannot unregister active %s tensor '%s'",
                      model_component_name(state->component),
                      state->name.c_str());
            return false;
        }
        if (state->tensor != nullptr) {
            released_size += ggml_nbytes(state->tensor);
        }
    }

    if (target_states.empty()) {
        return true;
    }

    std::vector<ParamsStorageBlock*> storage_blocks_to_release;
    std::unordered_set<TensorState*> affected_storage_states;
    for (const auto& block : store_.storage_blocks()) {
        if (block == nullptr) {
            continue;
        }
        bool has_target_state = false;
        for (TensorState* state : block->states) {
            if (state != nullptr && target_states.count(state) > 0) {
                has_target_state = true;
                break;
            }
        }
        if (!has_target_state) {
            continue;
        }
        if (!block->shared ||
            std::all_of(block->states.begin(), block->states.end(), [&](auto* state) { return target_states.count(state); }))
            storage_blocks_to_release.push_back(block.get());
        for (TensorState* state : block->states) {
            if (state != nullptr && (!block->shared || target_states.count(state))) {
                affected_storage_states.insert(state);
            }
        }
    }

    for (auto it = prefetch_blocks_.begin(); it != prefetch_blocks_.end();) {
        if (std::any_of(it->second->states.begin(), it->second->states.end(), [&](TensorState* state) {
                return target_states.count(state) || affected_storage_states.count(state);
            })) {
            free_prefetch_block(*it->second);
            it = prefetch_blocks_.erase(it);
        } else {
            ++it;
        }
    }
    // An idle staging block must be released as a whole before unregistering any member.
    auto staging_states = target_states;
    for (const auto& block : store_.compute_blocks()) {
        const bool intersects = std::any_of(block->staged_tensors.begin(), block->staged_tensors.end(), [&](const auto& entry) {
            return entry.first && target_states.count(entry.first);
        });
        const bool idle       = std::all_of(block->staged_tensors.begin(), block->staged_tensors.end(), [](const auto& entry) {
            return !entry.first || entry.first->pin_count() == 0;
        });
        if (intersects && idle)
            for (const auto& entry : block->staged_tensors)
                if (entry.first)
                    staging_states.insert(entry.first);
    }
    store_.release_compute_staging_blocks(false, &staging_states);

    // A target whose staging block another weight still pins keeps its staged copy.
    auto active_states = affected_storage_states;
    active_states.insert(target_states.begin(), target_states.end());
    for (TensorState* state : active_states) {
        if (state == nullptr) {
            continue;
        }
        if (state->pin_count() > 0 || state->staged()) {
            LOG_ERROR("model manager cannot unregister %s while tensor '%s' is active",
                      model_component_name(state->component),
                      state->name.c_str());
            return false;
        }
    }

    for (ParamsStorageBlock* block : storage_blocks_to_release) {
        if (block != nullptr) {
            store_.free_params_storage_block(*block);
            store_.erase_params_storage_block(block);
        }
    }
    store_.leave_shared_blocks(target_states);

    resolved_tensor_states_.clear();
    if (keep_registration) {
        for (auto* state : target_states) {
            state->tensor->buffer = nullptr;
            state->tensor->data   = nullptr;
            state->tensor->extra  = nullptr;
            store_.forget(*state);
        }
        return true;
    }
    for (auto* state : target_states) {
        if (state->lora_int8_partner) {
            state->lora_int8_partner->lora_int8_partner = nullptr;
            state->lora_int8_partner                    = nullptr;
        }
    }
    store_.remove_states(target_states);

    if (registered_tensor_size != nullptr) {
        if (released_size > *registered_tensor_size) {
            *registered_tensor_size = 0;
        } else {
            *registered_tensor_size -= released_size;
        }
    }
    return true;
}

ModelManager::ResourceMemory ModelManager::resource_memory(const Resource& resource) const {
    ResourceMemory result;
    result.split = resource.layer_split_;
    for (const auto& state : store_.tensor_states()) {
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
    for (const auto& state : store_.tensor_states())
        if (state->resource == &resource && (state->preferred_backend != backend || state->residency_mode != mode)) {
            if (state->split_buffer_type || state->tensor->view_src)
                return false;
            changed.insert(state.get());
        }
    if (!changed.empty() && !unregister_tensor_states(changed, nullptr, true))
        return false;
    for (auto* state : changed) {
        state->preferred_backend             = backend;
        state->residency_mode                = mode;
        state->params_follow_compute_backend = mode == ResidencyMode::Disk;
        store_.reset_location(*state);
    }
    return true;
}

size_t ModelManager::next_weight_use(const TensorState& state) const {
    if (planned_next_use_.empty())
        return 0;
    const auto found = planned_next_use_.find(resource_of(state).shared_weights_key_);
    return found == planned_next_use_.end() ? SIZE_MAX : found->second;
}

bool ModelManager::load_all_params_eagerly(const Resource& resource) {
    // Eager loading only moves file reads ahead. Weights take the highest location on their
    // residency chain with free capacity and never reclaim resident weights; the rest load on use.
    constexpr size_t compute_reserve = 2048ULL * 1024 * 1024;
    std::map<ggml_backend_t, size_t> device_bytes;
    size_t host_bytes = 0;
    size_t candidates = 0;
    std::vector<TensorState*> placed;
    for (const auto& state : store_.tensor_states()) {
        if (state->resource != &resource || should_ignore(*state) || state->sources.empty() ||
            state->loaded() || state->staged())
            continue;
        ++candidates;
        if (state->split_buffer_type) {
            // The row split is not known yet, so every participant must have room for the whole weight.
            const auto buft = params_buffer_type_for(*state);
            if (!buft)
                return false;
            const size_t bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, state->tensor), ggml_backend_buft_get_alignment(buft));
            const auto devices = split_devices_for({state.get()});
            const bool fits    = !devices.empty() && std::all_of(devices.begin(), devices.end(), [&](const auto& device) {
                return check_capacity({device.first, 0, device_bytes[device.first] + bytes + compute_reserve, 0, device.second}, {},
                                      DeviceMemoryCheck::Inspect)
                    .fits();
            });
            if (fits) {
                for (const auto& device : devices)
                    device_bytes[device.first] += bytes;
                placed.push_back(state.get());
            }
            continue;
        }
        if (state->tensor->view_src || !state->compute_backend) {
            placed.push_back(state.get());
            continue;
        }
        for (auto backend = home_backend(*state); backend; backend = next_residency_backend(*state, backend)) {
            const auto buft = params_buffer_type_for(*state, backend);
            if (!buft)
                return false;
            const size_t bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, state->tensor), ggml_backend_buft_get_alignment(buft));
            bool fits          = false;
            if (ggml_backend_buft_is_host(buft)) {
                size_t available = 0;
                fits             = fits_host_capacity(host_bytes + bytes, true, 0, available);
                if (fits)
                    host_bytes += bytes;
            } else {
                auto& pending = device_bytes[backend];
                fits          = check_capacity({backend, 0, pending + bytes + compute_reserve}, {}, DeviceMemoryCheck::Inspect).fits();
                if (fits)
                    pending += bytes;
            }
            if (fits) {
                store_.move_to(*state, backend);
                placed.push_back(state.get());
                break;
            }
        }
    }
    if (placed.size() != candidates)
        LOG_VERBOSE("model manager eagerly loaded %zu weight tensors; the rest load on first use", placed.size());
    return load_tensors_to_params_backend(placed);
}

bool ModelManager::validate_registered_tensors(const Resource& resource) {
    bool ok = true;
    std::vector<TensorState*> share;
    for (const auto& state : store_.tensor_states()) {
        if (state->resource != &resource)
            continue;
        bool state_ok = validate_tensor(*state);
        if (state_ok) {
            state->metadata_validated = true;
            if (!resource.shared_weights_key_.empty() && !state->loaded() &&
                !state->staged())
                share.push_back(state.get());
        }
        ok = state_ok && ok;
    }
    if (ok)
        reuse_shared_weights(share);
    return ok;
}

bool ModelManager::validate_param_tensors(const std::vector<ggml_tensor*>& tensors) {
    return validate_param_tensors(tensors, nullptr);
}

bool ModelManager::validate_param_tensors(const std::vector<ggml_tensor*>& tensors, const Resource* resource) {
    std::vector<TensorState*> states;
    if (!resolve_required_tensor_states(tensors, states)) {
        return false;
    }
    for (auto* state : states) {
        if (resource && state->resource != resource) {
            LOG_ERROR("cannot validate a tensor from a different model resource");
            return false;
        }
        if (!validate_tensor(*state)) {
            return false;
        }
        state->metadata_validated = true;
    }
    return true;
}

bool ModelManager::load_tensors_to_params_backend(const std::vector<TensorState*>& states, bool* capacity_failure, uintptr_t prefetch_owner) {
    std::vector<TensorState*> need_load;
    need_load.reserve(states.size());
    for (TensorState* state : states) {
        if (state == nullptr || should_ignore(*state) || (state->sources.empty() && is_optional_missing_tensor(state->name))) {
            continue;
        }
        if (!state->metadata_validated) {
            if (!validate_tensor(*state)) {
                return false;
            }
            state->metadata_validated = true;
        }
        if (!state->loaded() && !state->staged()) {
            need_load.push_back(state);
        }
    }
    reuse_shared_weights(need_load);
    const auto stages_from_file = [](const TensorState* state) { return state->param_source() == ParamSource::ModelFile; };
    need_load.erase(std::remove_if(need_load.begin(), need_load.end(), stages_from_file), need_load.end());
    if (need_load.empty()) {
        return true;
    }

    std::vector<ParamsStorageBlock*> created_storage_blocks;
    if (!mmap_params(need_load, created_storage_blocks)) {
        for (ParamsStorageBlock* block : created_storage_blocks) {
            if (block != nullptr) {
                store_.free_params_storage_block(*block);
                store_.erase_params_storage_block(block);
            }
        }
        return false;
    }

    std::vector<TensorState*> need_alloc;
    need_alloc.reserve(need_load.size());
    for (TensorState* state : need_load) {
        if (state->tensor != nullptr && state->tensor->data == nullptr && state->tensor->view_src == nullptr) {
            need_alloc.push_back(state);
        }
    }

    const bool allocated = alloc_params_buffers(need_alloc, states, created_storage_blocks, capacity_failure);
    need_load.erase(std::remove_if(need_load.begin(), need_load.end(), stages_from_file), need_load.end());
    if (!allocated || !load_tensors(need_load, need_alloc, prefetch_owner)) {
        for (ParamsStorageBlock* block : created_storage_blocks) {
            if (block != nullptr) {
                store_.free_params_storage_block(*block);
                store_.erase_params_storage_block(block);
            }
        }
        return false;
    }
    struct PrepareStats {
        size_t bytes   = 0;
        size_t tensors = 0;
        size_t blocks  = 0;
    };
    std::map<ggml_backend_buffer_type_t, PrepareStats> prepared;
    for (ParamsStorageBlock* block : created_storage_blocks) {
        if (block != nullptr && block->buffer != nullptr) {
            auto& stats = prepared[ggml_backend_buffer_get_type(block->buffer)];
            stats.bytes += ggml_backend_buffer_get_size(block->buffer);
            stats.tensors += block->states.size();
            ++stats.blocks;
        }
    }
    for (const auto& entry : prepared) {
        log_printf(sd::compact_segment_logs() ? SD_LOG_DEBUG : SD_LOG_VERBOSE, __FILE__, __LINE__,
                   "model manager prepared params backend buffers (%6.2f MB, %zu tensors, %zu blocks, %s) on %s",
                   entry.second.bytes / (1024.f * 1024.f),
                   entry.second.tensors, entry.second.blocks,
                   ggml_backend_buft_is_host(entry.first) ? "RAM" : "VRAM",
                   ggml_backend_buft_name(entry.first));
    }

    std::set<std::string_view> shared_groups;
    bool shared_loras = false;
    for (auto* state : need_load) {
        if (!resource_of(*state).shared_weights_key_.empty()) {
            shared_groups.insert(resource_of(*state).shared_weights_key_);
            shared_loras |= state->component == ModelComponent::LoRA;
        }
    }
    if (!shared_groups.empty()) {
        std::vector<TensorState*> share;
        for (const auto& state : store_.tensor_states()) {
            if (!state->loaded() && !state->staged() && state->metadata_validated &&
                (shared_groups.count(resource_of(*state).shared_weights_key_) != 0 ||
                 (shared_loras && state->component == ModelComponent::LoRA)))
                share.push_back(state.get());
        }
        // A sibling can outlive the runner that first read the shared weights.
        reuse_shared_weights(share);
    }

    return true;
}

bool ModelManager::has_lora_int8_pair(const TensorState& state) {
    return state.lora_int8_partner &&
           resource_of(state).lora_targets_.count(state.is_int8_weight ? state.name : state.lora_int8_partner->name) != 0;
}

bool ModelManager::needs_lora_staging(const TensorState& state) {
    return state.component != ModelComponent::LoRA &&
           (has_lora_int8_pair(state) || (!resource_of(state).shared_weights_key_.empty() &&
                                          resource_of(state).lora_targets_.count(state.name) != 0));
}

bool ModelManager::compute_params_resident(const TensorState& state) {
    return state.staged() ||
           (state.param_source() == ParamSource::Backend && state.compute_backend == state.params_backend() &&
            !needs_lora_staging(state) && state.loaded());
}

const ModelManager::CachedLoraWeight* ModelManager::reusable_lora_weight(const TensorState& state) {
    auto current = [](const TensorState& tensor) {
        const auto* cached = tensor.cached_lora().get();
        return cached && cached->lora_epoch == resource_of(tensor).current_lora_epoch_ &&
                       cached->compute_backend == tensor.compute_backend
                   ? cached
                   : nullptr;
    };
    const auto* cached = current(state);
    if (cached && has_lora_int8_pair(state) && !current(*state.lora_int8_partner)) {
        return nullptr;
    }
    return cached;
}

bool ModelManager::preserves_batch_merge(TensorState& state) const {
    return lora_batch_spills_ && lora_batch_spills_->count(&state) &&
           state.applied_epoch() == resource_of(state).current_lora_epoch_;
}

bool ModelManager::cache_merged_lora_weights(const ComputeStagingBlock& block) {
    if (!block.buffer || ggml_backend_buffer_is_host(block.buffer)) {
        return true;
    }
    auto merged_in_block = [&](const TensorState& state) {
        return state.tensor && !state.tensor->view_src && state.tensor->buffer == block.buffer &&
               state.storage_epoch() != state.applied_epoch() &&
               state.applied_epoch() == resource_of(state).current_lora_epoch_;
    };
    std::vector<TensorState*> states;
    for (const auto& [state, _] : block.staged_tensors) {
        if (!state || !merged_in_block(*state) || reusable_lora_weight(*state))
            continue;
        const bool spill = lora_batch_spills_ && lora_batch_spills_->count(state);
        if (!spill && (lora_batch_spills_ || state->residency_mode == ResidencyMode::Disk))
            continue;
        if (has_lora_int8_pair(*state) && !merged_in_block(*state->lora_int8_partner)) {
            if (spill)
                return false;
            continue;
        }
        states.push_back(state);
    }
    if (states.empty()) {
        return true;
    }

    struct HostBlock {
        BackendBuffer buffer{nullptr, ggml_backend_buffer_free};
        std::vector<CachedLoraWeight> weights;
    };
    auto host = std::make_shared<HostBlock>();
    host->weights.resize(states.size());
    HostWeightCopies copies;
    for (size_t i = 0; i < states.size(); ++i) {
        auto& weight           = host->weights[i];
        weight.compute_backend = states[i]->compute_backend;
        weight.lora_epoch      = states[i]->applied_epoch();
        copies.emplace_back(states[i]->tensor, &weight.tensor);
    }
    // Pinned like offloaded weights, so segment prefetch uploads the cache asynchronously.
    auto host_buft = ggml_backend_cpu_buffer_type();
    if (auto device = ggml_backend_get_device(block.compute_backend); device && !sd_backend_is_amd_vulkan(device)) {
        if (auto pinned = sd_backend_dev_host_buffer_type(device))
            host_buft = pinned;
    }
    const size_t bytes = weight_copy_bytes(host_buft, copies);
    size_t available   = 0;
    const bool spill   = lora_batch_spills_ != nullptr;
    // A completed batch needs its merged copy back. Outside the merge, caching is optional.
    if (bytes == SIZE_MAX || !(spill ? ensure_host_capacity(bytes, {}, true, 0, HostCapacityPolicy::Optional)
                                     : fits_host_capacity(bytes, true, 0, available)))
        return !spill;
    host->buffer = copy_weights(host_buft, block.compute_backend, copies, bytes);
    if (!host->buffer) {
        return !spill;
    }
    for (size_t i = 0; i < states.size(); ++i) {
        store_.cache_merged(*states[i], std::shared_ptr<const CachedLoraWeight>(host, &host->weights[i]));
    }
    LOG_DEBUG("model manager cached %.2f MiB of merged LoRA weights in RAM", bytes / (1024.0 * 1024.0));
    return true;
}

void ModelManager::place_first_loads(const DeviceMemoryRequest& request, const std::vector<TensorState*>& states) {
    std::vector<TensorState*> candidates;
    size_t next_use = SIZE_MAX;
    std::unordered_set<sd::weights::ResourceId> resources;
    for (auto* state : states) {
        if (!state || should_ignore(*state) || state->sources.empty() || state->loaded() ||
            state->staged() || state->param_source() != ParamSource::Backend ||
            state->residency_mode == ResidencyMode::Disk || state->split_buffer_type || state->tensor->view_src ||
            state->usage_op == GGML_OP_CUSTOM || has_lora_int8_pair(*state) || needs_lora_staging(*state) ||
            state->params_backend() != home_backend(*state) || sd_backend_is_cpu(state->params_backend()))
            continue;
        candidates.push_back(state);
        next_use = std::min(next_use, next_weight_use(*state));
    }
    if (candidates.empty())
        return;
    for (auto* state : states) {
        if (state)
            resources.insert(reinterpret_cast<sd::weights::ResourceId>(state->resource));
    }
    std::map<ggml_backend_t, std::vector<TensorState*>> by_home;
    for (auto* state : candidates)
        by_home[state->params_backend()].push_back(state);
    const ReclaimScope scope{&resources, next_use};
    size_t host_left = 0;
    if (!fits_host_capacity(0, true, 0, host_left))
        host_left = 0;
    for (auto& [home, group] : by_home) {
        const bool compute = ggml_backend_get_device(home) == ggml_backend_get_device(request.compute_backend);
        // The compute device must also hold the request's runtime buffers and remaining weights.
        const auto capacity = compute ? check_capacity(request, states, DeviceMemoryCheck::Reclaimable, false, scope)
                                      : check_capacity({home, request.owner_id}, group, DeviceMemoryCheck::Reclaimable, false, scope);
        if (capacity.fits(true))
            continue;
        // Placing new weights in their params backend would displace resident weights.
        // In order, each weight goes to RAM while it has room, otherwise its compute copy reads the model file.
        for (auto* state : group) {
            const auto host   = next_residency_backend(*state, home);
            const auto buft   = host ? params_buffer_type_for(*state, host) : nullptr;
            const bool ram    = buft && ggml_backend_buft_is_host(buft);
            const size_t size = ram ? GGML_PAD(ggml_backend_buft_get_alloc_size(buft, state->tensor), ggml_backend_buft_get_alignment(buft)) : 0;
            // A compute device without support for the weight's op reads it from RAM, as
            // params_buffer_type_for() would place it, so it cannot read the model file directly.
            const bool supported = device_supports_param_op(ggml_backend_get_device(state->compute_backend), state->tensor,
                                                            state->usage_op, ggml_backend_get_default_buffer_type(state->compute_backend));
            if (ram && (size <= host_left || !supported)) {
                host_left -= std::min(size, host_left);
                store_.move_to(*state, host);
            } else if (!supported) {
                continue;
            } else {
                store_.move_to(*state, state->compute_backend);
                store_.read_from_file(*state, true);
            }
        }
        LOG_DEBUG("model manager placed %zu new weight tensors below %s to keep resident weights",
                  group.size(), ggml_backend_name(home));
    }
}

ggml_backend_t ModelManager::host_backend_for(const TensorState& state) const {
    if (state.preferred_backend && sd_backend_is_cpu(state.preferred_backend)) {
        return state.preferred_backend;
    }
    if (!host_backend_) {
        host_backend_.reset(sd_backend_cpu_init());
    }
    return host_backend_.get();
}

bool ModelManager::prefers_compute_residency(const TensorState& state) const {
    const auto home = home_backend(state);
    return state.residency_mode != ResidencyMode::Disk &&
           (!home || !state.compute_backend || ggml_backend_get_device(home) == ggml_backend_get_device(state.compute_backend));
}

ggml_backend_t ModelManager::next_residency_backend(const TensorState& state, ggml_backend_t from) const {
    const auto home = home_backend(state);
    if (!from || !home) {
        return nullptr;
    }
    // params backend -> RAM -> model file
    std::vector<ggml_backend_t> chain{home};
    const bool disk = state.residency_mode == ResidencyMode::Disk;
    // A mapped model file already serves reloads from the page cache.
    const bool mapped = resource_of(state).enable_mmap_ && state.sources.size() == 1 && state.source_file == 0;
    if (!disk && !mapped && !sd_backend_is_cpu(home)) {
        chain.push_back(host_backend_for(state));
    }
    const auto device = ggml_backend_get_device(from);
    for (size_t i = 0; i + 1 < chain.size(); ++i) {
        const bool same = sd_backend_is_cpu(from) ? sd_backend_is_cpu(chain[i]) : ggml_backend_get_device(chain[i]) == device;
        if (same) {
            return chain[i + 1];
        }
    }
    return nullptr;
}

sd::AllocStatus ModelManager::reserve_device_capacity(const DeviceMemoryRequest& request,
                                                      const std::vector<ggml_tensor*>& required_params,
                                                      const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
                                                      const std::vector<ggml_tensor*>& protected_params,
                                                      std::string* device_memory_error) {
    return capacity_provider().reserve(request, required_params, preferred_eviction_order, protected_params, device_memory_error);
}

bool ModelManager::stage_tensors_to_compute_backend(const std::vector<TensorState*>& states,
                                                    bool& capacity_failure,
                                                    uintptr_t prefetch_owner) {
    std::map<std::tuple<ggml_backend_t, ggml_backend_buffer_type_t, Resource*, ModelLoader::FileId>, std::vector<TensorState*>> states_by_staging_target;
    for (TensorState* state : states) {
        if (state == nullptr || should_ignore(*state) || (state->sources.empty() && is_optional_missing_tensor(state->name))) {
            continue;
        }
        if (state->compute_backend == nullptr) {
            LOG_ERROR("model manager compute backend is null for tensor '%s'", state->name.c_str());
            return false;
        }
        if (state->params_backend() == nullptr) {
            LOG_ERROR("model manager params backend is null for tensor '%s'", state->name.c_str());
            return false;
        }
        // Custom CPU operators must retain host weights even when the runner uses a GPU.
        if (state->staged() ||
            (!needs_lora_staging(*state) &&
             (state->usage_op == GGML_OP_CUSTOM ||
              (state->param_source() == ParamSource::Backend && state->compute_backend == state->params_backend())))) {
            if (!state->staged() && !state->tensor->data) {
                LOG_ERROR("model manager tensor '%s' is not loaded to params backend", state->name.c_str());
                return false;
            }
            continue;
        }
        if (state->tensor == nullptr ||
            (state->param_source() != ParamSource::ModelFile &&
             (!state->loaded() || state->tensor->data == nullptr))) {
            LOG_ERROR("model manager tensor '%s' is not loaded to params backend", state->name.c_str());
            return false;
        }
        ggml_backend_buffer_type_t staging_buft = split_buffer_type_for(*state);
        if (staging_buft == nullptr) {
            staging_buft = ggml_backend_get_default_buffer_type(state->compute_backend);
        }
        states_by_staging_target[{state->compute_backend, staging_buft, resource_ptr(*state), state->source_file}].push_back(state);
    }

    for (const auto& pair : states_by_staging_target) {
        ggml_backend_t compute_backend                 = std::get<0>(pair.first);
        ggml_backend_buffer_type_t staging_buft        = std::get<1>(pair.first);
        const std::vector<TensorState*>& target_states = pair.second;
        if (target_states.empty()) {
            continue;
        }

        const size_t alignment = ggml_backend_buft_get_alignment(staging_buft);
        size_t backend_limit   = ggml_backend_buft_get_max_size(staging_buft);
        if (!ggml_backend_buft_is_host(staging_buft) &&
            (backend_limit == 0 || backend_limit > MAX_RESIDENCY_BLOCK_BYTES)) {
            backend_limit = MAX_RESIDENCY_BLOCK_BYTES;
        }

        const int64_t t0     = ggml_time_ms();
        size_t staged_bytes  = 0;
        size_t staged_blocks = 0;
        auto stage_chunk     = [&](const std::vector<TensorState*>& chunk, size_t bytes) -> bool {
            if (chunk.empty()) {
                return true;
            }
            if (ggml_backend_buft_is_host(staging_buft) && !ensure_host_capacity(bytes, states)) {
                return false;
            }
#ifdef _WIN32
            // WDDM device allocations also consume the system commit budget.
            if (!ggml_backend_buft_is_host(staging_buft) &&
                sd_backend_is(compute_backend, "CUDA") && !ensure_host_capacity(0, states, false, bytes)) {
                return false;
            }
#endif
            if (!ggml_backend_buft_is_host(staging_buft) &&
                (max_vram_.bytes_for_backend(compute_backend) > 0 || std::any_of(chunk.begin(), chunk.end(), [](const auto* state) {
                     return state->param_source() == ParamSource::ModelFile || needs_lora_staging(*state);
                 }))) {
                std::vector<ggml_tensor*> protected_params;
                for (auto* state : states)
                    protected_params.push_back(state->tensor);
                // prepare_params() loads released weights of this request again after staging.
                DeviceMemoryRequest request{compute_backend, 0, bytes};
                request.reloadable_params = &protected_params;
                const auto status         = reserve_device_capacity(request, {}, {}, protected_params);
                if (status != sd::AllocStatus::Success) {
                    capacity_failure = status == sd::AllocStatus::DeviceAllocFailed;
                    return false;
                }
            }
            ggml_init_params init_params;
            init_params.mem_size   = std::max<size_t>(1, chunk.size()) * ggml_tensor_overhead();
            init_params.mem_buffer = nullptr;
            init_params.no_alloc   = true;

            ggml_context* staging_ctx = ggml_init(init_params);
            GGML_ASSERT(staging_ctx != nullptr);
            std::vector<std::pair<TensorState*, ggml_tensor*>> staged_tensors;
            staged_tensors.reserve(chunk.size());
            for (TensorState* state : chunk) {
                ggml_tensor* staging_tensor = ggml_dup_tensor(staging_ctx, state->tensor);
                ggml_set_name(staging_tensor, state->tensor->name);
                staged_tensors.push_back({state, staging_tensor});
            }

            ggml_backend_buffer_t compute_buffer =
                ggml_backend_alloc_ctx_tensors_from_buft(staging_ctx, staging_buft);
            if (compute_buffer == nullptr) {
                capacity_failure   = !ggml_backend_buft_is_host(staging_buft);
                const auto message = sd_format("model manager failed to allocate a %zu-byte weight staging buffer on %s",
                                               bytes, ggml_backend_name(compute_backend));
                if (!capacity_failure)
                    host_memory_error_ = message;
                LOG_ERROR("%s", message.c_str());
                ggml_free(staging_ctx);
                return false;
            }
            ggml_backend_buffer_set_usage(compute_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            // Compute copies without a params copy read the model file directly.
            std::vector<sd::weights::ReadTarget> file_reads;
            for (auto& [state, staging_tensor] : staged_tensors) {
                if (state->param_source() != ParamSource::ModelFile || reusable_lora_weight(*state))
                    continue;
                if (const auto* source = prefetched_file_tensor(prefetch_owner, *state)) {
                    ggml_backend_tensor_copy(source, staging_tensor);
                    sd::record_weight_upload(source, staging_tensor);
                } else {
                    file_reads.push_back(read_target(*state, staging_tensor));
                }
            }
            if (!file_reads.empty() && !sd::weights::read_weights(file_reads)) {
                ggml_backend_buffer_free(compute_buffer);
                ggml_free(staging_ctx);
                return false;
            }
            auto block = std::make_unique<ComputeStagingBlock>();
            std::vector<uint64_t> epochs;
            for (auto& staged_tensor : staged_tensors) {
                TensorState* state          = staged_tensor.first;
                ggml_tensor* managed_tensor = state->tensor;
                ggml_tensor* staging_tensor = staged_tensor.second;
                // The compute copy carries the merge of its source.
                uint64_t epoch = UINT64_MAX;
                if (const auto* cached = reusable_lora_weight(*state)) {
                    ggml_backend_tensor_copy(&cached->tensor, staging_tensor);
                    sd::record_weight_upload(&cached->tensor, staging_tensor);
                    epoch = cached->lora_epoch;
                } else if (state->param_source() != ParamSource::ModelFile) {
                    ggml_backend_tensor_copy(managed_tensor, staging_tensor);
                    sd::record_weight_upload(managed_tensor, staging_tensor);
                    epoch = state->storage_epoch();
                }
                std::swap(managed_tensor->buffer, staging_tensor->buffer);
                std::swap(managed_tensor->data, staging_tensor->data);
                std::swap(managed_tensor->extra, staging_tensor->extra);
                epochs.push_back(epoch);
            }
            ggml_backend_synchronize(compute_backend);

            block->compute_backend = compute_backend;
            block->buffer          = compute_buffer;
            block->staging_ctx     = staging_ctx;
            block->staged_tensors  = std::move(staged_tensors);
            staged_bytes += ggml_backend_buffer_get_size(compute_buffer);
            ++staged_blocks;
            store_.add_compute(std::move(block), epochs);
            return true;
        };

        std::vector<TensorState*> chunk;
        size_t chunk_size = 0;
        for (TensorState* state : target_states) {
            auto* partner = has_lora_int8_pair(*state) ? state->lora_int8_partner : nullptr;
            if (partner && !state->is_int8_weight)
                continue;
            size_t tensor_size = GGML_PAD(
                ggml_backend_buft_get_alloc_size(staging_buft, state->tensor), alignment);
            if (partner) {
                // Evict and reload the merged weight and its scale together.
                const size_t scale_size = GGML_PAD(ggml_backend_buft_get_alloc_size(staging_buft, partner->tensor), alignment);
                tensor_size += std::min(scale_size, SIZE_MAX - tensor_size);
            }
            if (!chunk.empty() && backend_limit > 0 &&
                tensor_size > backend_limit - std::min(chunk_size, backend_limit)) {
                if (!stage_chunk(chunk, chunk_size)) {
                    return false;
                }
                chunk.clear();
                chunk_size = 0;
            }
            chunk.push_back(state);
            if (partner)
                chunk.push_back(partner);
            chunk_size = tensor_size > SIZE_MAX - chunk_size ? SIZE_MAX : chunk_size + tensor_size;
        }
        if (!stage_chunk(chunk, chunk_size)) {
            return false;
        }
        log_printf(sd::compact_segment_logs() ? SD_LOG_DEBUG : SD_LOG_VERBOSE, __FILE__, __LINE__,
                   "model manager staged compute params (%6.2f MB, %zu tensors, %zu blocks) to %s, taking %.2fs",
                   staged_bytes / (1024.f * 1024.f),
                   target_states.size(), staged_blocks, ggml_backend_name(compute_backend),
                   (ggml_time_ms() - t0) / 1000.f);
    }

    return true;
}

void ModelManager::reset_lora_applied_params(Resource& resource) {
    std::unordered_set<TensorState*> affected;
    for (auto& state : store_.tensor_states()) {
        if (state->resource != &resource || state->component == ModelComponent::LoRA) {
            continue;
        }
        store_.drop_merged_cache(*state);
        if (state->applied_epoch() != UINT64_MAX) {
            affected.insert(state.get());
        }
    }
    if (!resource.shared_weights_key_.empty()) {
        std::vector<ComputeStagingBlock*> stale;
        for (const auto& block : store_.compute_blocks()) {
            if (std::any_of(block->staged_tensors.begin(), block->staged_tensors.end(),
                            [&](const auto& item) { return affected.count(item.first) != 0; }))
                stale.push_back(block.get());
        }
        for (auto* block : stale)
            store_.release_compute(block);
    } else {
        invalidate_sources(affected);
    }
}

bool ModelManager::should_ignore(const TensorState& state) const {
    if (state.resource != &default_resource_ || resource_of(state).model_sources_.count(state.source_file) != 0) {
        return false;
    }
    for (const auto& ignore_prefix : common_ignore_tensors_) {
        if (starts_with(state.name, ignore_prefix)) {
            return true;
        }
    }
    return false;
}

bool ModelManager::is_optional_missing_tensor(const std::string& name) const {
    return name.find("cond_stage_model.transformer.text_model.encoder.layers.23.") != std::string::npos ||
           name.find("alphas_cumprod") != std::string::npos;
}

bool ModelManager::validate_tensor(const TensorState& state) const {
    if (state.tensor == nullptr || should_ignore(state) || (state.sources.empty() && is_optional_missing_tensor(state.name))) {
        return true;
    }

    if (state.sources.empty()) {
        LOG_ERROR("%s tensor '%s' not in model metadata", model_component_name(state.component), state.name.c_str());
        return false;
    }

    TensorStorage tensor_storage = state.sources.front();
    if (state.sources.size() > 1) {
        const int dim = tensor_storage.n_dims - 1;
        if (dim < 0 || dim >= GGML_MAX_DIMS) {
            return false;
        }
        tensor_storage.ne[dim] = 0;
        for (const auto& part : state.sources) {
            if (part.n_dims != tensor_storage.n_dims || part.ne[dim] < 0 ||
                part.ne[dim] > state.tensor->ne[dim] - tensor_storage.ne[dim]) {
                LOG_ERROR("invalid tensor part '%s' for '%s'", part.name.c_str(), state.name.c_str());
                return false;
            }
            for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                if (i != dim && part.ne[i] != tensor_storage.ne[i]) {
                    LOG_ERROR("incompatible tensor part '%s' for '%s'", part.name.c_str(), state.name.c_str());
                    return false;
                }
            }
            tensor_storage.ne[dim] += part.ne[dim];
        }
    }
    if (state.tensor->ne[0] != tensor_storage.ne[0] ||
        state.tensor->ne[1] != tensor_storage.ne[1] ||
        state.tensor->ne[2] != tensor_storage.ne[2] ||
        state.tensor->ne[3] != tensor_storage.ne[3]) {
        LOG_ERROR(
            "%s tensor '%s' has wrong shape in model metadata: got [%d, %d, %d, %d], expected [%d, %d, %d, %d]",
            model_component_name(state.component),
            state.name.c_str(),
            (int)tensor_storage.ne[0], (int)tensor_storage.ne[1], (int)tensor_storage.ne[2], (int)tensor_storage.ne[3],
            (int)state.tensor->ne[0], (int)state.tensor->ne[1], (int)state.tensor->ne[2], (int)state.tensor->ne[3]);
        return false;
    }
    return true;
}

bool ModelManager::mmap_params(const std::vector<TensorState*>& states,
                               std::vector<ParamsStorageBlock*>& created_storage_blocks) {
    // A GPU that computes on mmapped params in place cannot address a CPU buffer, and nothing
    // stages them for it, so they are mapped through a buffer of that GPU's device.
    struct MmapGroup {
        std::map<std::string, ggml_tensor*> candidates;
        std::map<std::string, TensorState*> states;
    };
    std::map<std::pair<Resource*, ggml_backend_dev_t>, MmapGroup> groups;
    for (TensorState* state : states) {
        if (state == nullptr || !can_mmap_storage(*state) || state->tensor == nullptr ||
            state->tensor->data != nullptr || state->tensor->view_src != nullptr) {
            continue;
        }
        ggml_backend_dev_t device = nullptr;
        if (!sd_backend_is_cpu(state->compute_backend) && !sd_backend_is_cpu(state->params_backend())) {
            device = ggml_backend_get_device(state->compute_backend);
        }
        MmapGroup& group              = groups[{resource_ptr(*state), device}];
        group.candidates[state->name] = state->tensor;
        group.states[state->name]     = state;
    }

    for (auto& [target, group] : groups) {
        auto [resource, device] = target;
        // Device buffers wrap read-only mappings only; params that LoRAs are merged into in place
        // are loaded instead.
        if (device != nullptr && resource->writable_mmap_) {
            continue;
        }
        auto mmap_store = sd::weights::map_weights(resource->model_loader_, group.candidates, resource->writable_mmap_, device);
        if (mmap_store.empty()) {
            continue;
        }

        auto block                = std::make_unique<ParamsStorageBlock>();
        block->mmap_tensor_stores = std::move(mmap_store);
        ParamsStorageBlock* raw   = block.get();
        for (const auto& pair : group.states) {
            TensorState* state = pair.second;
            if (state != nullptr && state->tensor != nullptr && state->tensor->data != nullptr) {
                block->states.push_back(state);
            }
        }

        if (!block->states.empty()) {
            store_.add_storage(std::move(block));
            created_storage_blocks.push_back(raw);
        }
    }
    return true;
}

bool ModelManager::can_mmap_storage(const TensorState& state) const {
    if (state.sources.size() > 1 || state.source_file != 0 || !resource_of(state).enable_mmap_ || state.residency_mode != ResidencyMode::ParamBackend) {
        return false;
    }
    if (state.compute_backend == nullptr || state.params_backend() == nullptr) {
        return false;
    }
    if (max_ram_bytes_ != 0 && resource_of(state).writable_mmap_) {
        return false;
    }
    return sd_backend_is_cpu(state.compute_backend) ||
           sd_backend_is_cpu(state.params_backend()) ||
           backend_supports_host_buffer(state.compute_backend);
}

size_t ModelManager::cached_lora_bytes() const {
    std::unordered_set<ggml_backend_buffer_t> buffers;
    size_t bytes = 0;
    for (const auto& state : store_.tensor_states()) {
        if (state->cached_lora() && buffers.insert(state->cached_lora()->tensor.buffer).second) {
            const auto size = ggml_backend_buffer_get_size(state->cached_lora()->tensor.buffer);
            bytes += std::min(size, SIZE_MAX - bytes);
        }
    }
    return bytes;
}

size_t ModelManager::host_weight_bytes() const {
    size_t bytes    = cached_lora_bytes();
    auto add        = [&](size_t size) { bytes += std::min(size, SIZE_MAX - bytes); };
    auto add_buffer = [&](ggml_backend_buffer_t buffer) {
        if (buffer && ggml_backend_buffer_is_host(buffer))
            add(ggml_backend_buffer_get_size(buffer));
    };
    for (const auto& block : store_.storage_blocks()) {
        add_buffer(block->buffer);
        // Private writable mappings can hold anonymous pages after merging a LoRA.
        if (!block->mmap_tensor_stores.empty() && resource_of(*block->states.front()).writable_mmap_) {
            for (auto* state : block->states)
                add(ggml_nbytes(state->tensor));
        }
    }
    for (const auto& block : store_.compute_blocks())
        add_buffer(block->buffer);
    for (const auto& entry : prefetch_blocks_) {
        for (const auto& block : entry.second->staging_blocks)
            add_buffer(block->buffer);
        if (const auto& file = entry.second->file) {
            add_buffer(file->host.get());
            add(file->scratch_bytes);
        }
    }
    return bytes;
}

bool ModelManager::fits_host_capacity(size_t pending, bool weight_allocation, size_t pending_device_commit, size_t& available) const {
    constexpr size_t headroom = 1024ULL * 1024 * 1024;
    const size_t resident     = max_ram_bytes_ ? host_weight_bytes() : 0;
    available                 = weight_allocation && max_ram_bytes_ ? max_ram_bytes_ - std::min(max_ram_bytes_, resident) : SIZE_MAX;
    const auto memory         = sd::backend_fit::available_host_memory();
    const int64_t free_ram    = memory.available_bytes();
    if (free_ram >= 0) {
        const auto free_bytes = static_cast<uint64_t>(free_ram);
        available             = static_cast<size_t>(std::min<uint64_t>(
            available, free_bytes > headroom ? free_bytes - headroom : 0));
        if (free_bytes < headroom)
            return false;
    }
    if (pending_device_commit > 0) {
        const int64_t free_commit = memory.commit_bytes;
        if (free_commit >= 0) {
            const auto free_bytes = static_cast<uint64_t>(free_commit);
            const auto reserve    = pending_device_commit + std::min(headroom, SIZE_MAX - pending_device_commit);
            if (free_bytes < reserve) {
                available = 0;
                return false;
            }
            available = std::min(available, static_cast<size_t>(free_bytes - reserve));
        }
    }
    return pending <= available && (!max_ram_bytes_ || resident <= max_ram_bytes_);
}

bool ModelManager::ensure_host_capacity(size_t pending, const std::vector<TensorState*>& required_states, bool weight_allocation, size_t pending_device_commit, HostCapacityPolicy policy, const sd::weights::PriorityLimit* limit) {
    size_t available    = 0;
    auto fits           = [&] { return fits_host_capacity(pending, weight_allocation, pending_device_commit, available); };
    const bool optional = policy == HostCapacityPolicy::Optional;
    host_memory_error_.clear();
    if (fits_host_capacity_after_prefetch_reclaim(pending, weight_allocation, pending_device_commit, available))
        return true;

    if (!weight_allocation || !max_ram_bytes_ || pending <= max_ram_bytes_) {
        std::unordered_set<TensorState*> protected_states(required_states.begin(), required_states.end());
        protect_prefetched_states(protected_states);
        while (evict_host_weight_block(protected_states, limit) ||
               (!optional && evict_idle_resource_ && evict_idle_resource_())) {
            if (fits())
                return true;
        }
    }
    if (optional) {
        return false;
    }
    const size_t resident            = host_weight_bytes();
    const size_t pending_weights     = weight_allocation ? pending : 0;
    const bool fits_configured_limit = max_ram_bytes_ == 0 ||
                                       (resident <= max_ram_bytes_ && pending_weights <= max_ram_bytes_ - resident);
    if (fits_configured_limit) {
        const auto memory   = sd::backend_fit::available_host_memory();
        const auto raw_free = memory.available_bytes();
        // GGML's scheduler cannot report failure for all of its host allocations.
        if (policy == HostCapacityPolicy::Advisory || raw_free < 0 || static_cast<uint64_t>(raw_free) >= pending) {
            if (pending == 0 && pending_device_commit == 0)
                return true;
            LOG_WARN(
                "host memory precheck estimated %zu bytes available for %zu host bytes and %zu pending device commit bytes "
                "(latest available physical RAM %lld bytes, process commit %lld bytes). Trying allocation",
                available, pending, pending_device_commit, static_cast<long long>(memory.physical_bytes),
                static_cast<long long>(memory.commit_bytes));
            return true;
        }
        available = static_cast<size_t>(raw_free);
    }
    const char* reason = policy == HostCapacityPolicy::Required && fits_configured_limit
                             ? "Insufficient reported host memory for scheduler metadata"
                             : "Configured host weight limit exceeded";
    host_memory_error_ = std::string(reason) + ". Requested " + std::to_string(pending) +
                         " bytes, " + std::to_string(available) + " bytes available, " +
                         std::to_string(resident) + " bytes resident";
    if (max_ram_bytes_)
        host_memory_error_ += ", max_ram is " + std::to_string(max_ram_bytes_) + " bytes";
    if (pending_device_commit)
        host_memory_error_ += ", pending device commit is " + std::to_string(pending_device_commit) + " bytes";
    if (fits_configured_limit)
        LOG_WARN("%s", host_memory_error_.c_str());
    else
        LOG_ERROR("%s", host_memory_error_.c_str());
    return false;
}

bool ModelManager::set_max_ram(size_t bytes) {
    const auto previous = max_ram_bytes_;
    max_ram_bytes_      = bytes;
    if (ensure_host_capacity(0, {}))
        return true;
    max_ram_bytes_ = previous;
    return false;
}

bool ModelManager::ensure_host_memory(size_t pending, const std::vector<ggml_tensor*>& protected_params, size_t pending_device_commit, bool require_available) {
    std::vector<TensorState*> states;
    const auto policy = require_available ? HostCapacityPolicy::Required : HostCapacityPolicy::Advisory;
    return resolve_required_tensor_states(protected_params, states) && ensure_host_capacity(pending, states, false, pending_device_commit, policy);
}

bool ModelManager::alloc_params_buffers(const std::vector<TensorState*>& states,
                                        const std::vector<TensorState*>& required_states,
                                        std::vector<ParamsStorageBlock*>& created_storage_blocks,
                                        bool* capacity_failure) {
    // Originals of merged weights get blocks of their own: once merged, compute reads only their
    // merged copies, so reclaim can release the whole block without touching weights still read in place.
    std::map<std::tuple<ggml_backend_buffer_type_t, int, Resource*, ModelLoader::FileId, bool>, std::vector<TensorState*>> states_by_buffer_type;
    std::vector<ggml_tensor*> protected_params;
    std::vector<std::pair<TensorState*, size_t>> host_weights;
    size_t host_bytes = 0;
    for (TensorState* state : states) {
        if (state == nullptr || state->tensor == nullptr) {
            continue;
        }
        ggml_backend_buffer_type_t params_buft = params_buffer_type_for(*state);
        if (params_buft == nullptr) {
            return false;
        }
        if (ggml_backend_buft_is_host(params_buft)) {
            const size_t bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(params_buft, state->tensor),
                                          ggml_backend_buft_get_alignment(params_buft));
            host_bytes += std::min(bytes, SIZE_MAX - host_bytes);
            host_weights.emplace_back(state, bytes);
        }
        states_by_buffer_type[{params_buft, static_cast<int>(state->residency_mode), resource_ptr(*state), state->source_file,
                               needs_lora_staging(*state)}]
            .push_back(state);
    }
    size_t host_left = 0;
    if (host_bytes > 0 && !fits_host_capacity_after_prefetch_reclaim(host_bytes, true, 0, host_left)) {
        // Reserve RAM for tensors the compute device cannot read directly from a device buffer.
        std::unordered_set<const ggml_tensor*> view_bases;
        for (auto* state : required_states) {
            for (auto* source = state && state->tensor ? state->tensor->view_src : nullptr; source; source = source->view_src)
                view_bases.insert(source);
        }
        std::vector<std::pair<TensorState*, size_t>> file_candidates;
        host_bytes = 0;
        for (const auto& [state, bytes] : host_weights) {
            auto compute = state->compute_backend;
            if (sd_backend_is_cpu(state->params_backend()) && compute && !sd_backend_is_cpu(compute) &&
                !state->sources.empty() && !state->split_buffer_type && state->usage_op != GGML_OP_CUSTOM &&
                !view_bases.count(state->tensor)) {
                const auto buft = ggml_backend_get_default_buffer_type(compute);
                if (buft && !ggml_backend_buft_is_host(buft) &&
                    device_supports_param_op(ggml_backend_get_device(compute), state->tensor, state->usage_op, buft)) {
                    file_candidates.emplace_back(state, bytes);
                    continue;
                }
            }
            host_bytes += std::min(bytes, SIZE_MAX - host_bytes);
        }
        host_left -= std::min(host_left, host_bytes);
        for (const auto& [state, bytes] : file_candidates) {
            if (bytes <= host_left) {
                host_bytes += bytes;
                host_left -= bytes;
            } else {
                store_.move_to(*state, state->compute_backend);
                store_.read_from_file(*state, true);
            }
        }
        for (auto& [key, group] : states_by_buffer_type) {
            if (ggml_backend_buft_is_host(std::get<0>(key))) {
                group.erase(std::remove_if(group.begin(), group.end(), [](const auto* state) {
                                return state->param_source() == ParamSource::ModelFile;
                            }),
                            group.end());
            }
        }
    }
    if (host_bytes > 0 && !ensure_host_capacity(host_bytes, required_states))
        return false;
    for (auto* state : required_states) {
        if (state)
            protected_params.push_back(state->tensor);
    }

    for (const auto& pair : states_by_buffer_type) {
        ggml_backend_buffer_type_t params_buft  = std::get<0>(pair.first);
        const std::vector<TensorState*>& states = pair.second;
        size_t alignment                        = ggml_backend_buft_get_alignment(params_buft);
        size_t max_size                         = ggml_backend_buft_get_max_size(params_buft);
        if (!ggml_backend_buft_is_host(params_buft) &&
            (max_size == 0 || max_size > MAX_RESIDENCY_BLOCK_BYTES)) {
            max_size = MAX_RESIDENCY_BLOCK_BYTES;
        }

        auto alloc_chunk = [&](const std::vector<TensorState*>& chunk, size_t chunk_size) -> bool {
            if (chunk.empty() || chunk_size == 0) {
                return true;
            }

            std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> cached_buffer(nullptr, ggml_backend_buffer_free);
            if (!ggml_backend_buft_is_host(params_buft)) {
                const auto* state      = chunk.front();
                auto backend           = state->params_backend();
                const auto& placements = resource_of(*state).split_buffer_limits_;
                auto placement         = placements.find(params_buft);
                const auto devices     = placement == placements.end()
                                             ? std::vector<std::pair<ggml_backend_t, size_t>>{{backend, 0}}
                                             : placement->second;
                if (placement == placements.end() && backend != nullptr &&
                    ggml_backend_get_default_buffer_type(backend) == params_buft) {
                    cached_buffer.reset(sd_backend_try_alloc_buffer_from_cache(params_buft, chunk_size));
                }
                const size_t reused_bytes = cached_buffer ? chunk_size : 0;
                for (const auto& [device, limit] : devices) {
                    DeviceMemoryRequest request{device, 0, chunk_size, 0, limit, reused_bytes};
                    request.recoverable = capacity_failure != nullptr;
                    const auto status   = device ? reserve_device_capacity(request, {}, {}, protected_params) : sd::AllocStatus::Success;
                    if (status != sd::AllocStatus::Success) {
                        if (capacity_failure && status == sd::AllocStatus::DeviceAllocFailed) {
                            *capacity_failure = true;
                            LOG_INFO("model manager cannot fit params buffer on %s", ggml_backend_name(device));
                        } else {
                            LOG_ERROR("model manager cannot fit params buffer on %s", ggml_backend_name(device));
                        }
                        return false;
                    }
                }
#ifdef _WIN32
                if (sd_backend_is(backend, "CUDA") && !ensure_host_capacity(0, required_states, false, chunk_size - reused_bytes))
                    return false;
#endif
            }
            ggml_backend_buffer_t buffer = cached_buffer ? cached_buffer.release() : ggml_backend_buft_alloc_buffer(params_buft, chunk_size);
            if (buffer == nullptr) {
                const auto message = sd_format("model manager failed to allocate a %zu-byte weight buffer from %s",
                                               chunk_size, ggml_backend_buft_name(params_buft));
                if (ggml_backend_buft_is_host(params_buft))
                    host_memory_error_ = message;
                else if (capacity_failure)
                    *capacity_failure = true;
                LOG_ERROR("%s", message.c_str());
                return false;
            }
            ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

            std::vector<ggml_tensor*> initialized_tensors;
            void* base    = ggml_backend_buffer_get_base(buffer);
            size_t offset = aligned_offset(base, 0, ggml_backend_buffer_get_alignment(buffer));
            for (TensorState* state : chunk) {
                ggml_tensor* tensor     = state->tensor;
                size_t tensor_size      = GGML_PAD(ggml_backend_buffer_get_alloc_size(buffer, tensor),
                                                   ggml_backend_buffer_get_alignment(buffer));
                enum ggml_status status = ggml_backend_tensor_alloc(buffer, tensor, static_cast<char*>(base) + offset);
                if (status != GGML_STATUS_SUCCESS) {
                    LOG_ERROR("model manager failed to initialize params tensor '%s'", ggml_get_name(tensor));
                    for (ggml_tensor* initialized : initialized_tensors) {
                        initialized->buffer = nullptr;
                        initialized->data   = nullptr;
                        initialized->extra  = nullptr;
                    }
                    LOG_VERBOSE("model manager releasing params backend buffer (%6.2f MB, %zu tensors, %s)",
                                ggml_backend_buffer_get_size(buffer) / (1024.f * 1024.f),
                                initialized_tensors.size(),
                                ggml_backend_buffer_is_host(buffer) ? "RAM" : "VRAM");
                    ggml_backend_buffer_free(buffer);
                    return false;
                }
                initialized_tensors.push_back(tensor);
                offset += tensor_size;
            }

            auto block    = std::make_unique<ParamsStorageBlock>();
            block->buffer = buffer;
            block->states = chunk;
            created_storage_blocks.push_back(store_.add_storage(std::move(block)));

            return true;
        };

        std::vector<TensorState*> chunk;
        size_t chunk_size = 0;
        for (TensorState* state : states) {
            ggml_tensor* tensor = state->tensor;
            size_t tensor_size  = GGML_PAD(ggml_backend_buft_get_alloc_size(params_buft, tensor), alignment);
            // Some backends, e.g. Vulkan, report a preferred chunk size here rather than a
            // hard per-tensor allocation limit. Oversized tensors are allocated alone.
            if (!chunk.empty() && max_size > 0 && chunk_size + tensor_size > max_size) {
                if (!alloc_chunk(chunk, chunk_size)) {
                    return false;
                }
                chunk.clear();
                chunk_size = 0;
            }
            chunk.push_back(state);
            chunk_size += tensor_size;
        }

        if (!alloc_chunk(chunk, chunk_size)) {
            return false;
        }
    }

    return true;
}

sd::weights::ReadTarget ModelManager::read_target(const TensorState& state, ggml_tensor* destination) {
    auto& resource = resource_of(state);
    auto source    = resource.model_sources_.find(state.source_file);
    sd::weights::ReadTarget target;
    target.loader      = source == resource.model_sources_.end() ? &resource.model_loader_ : &source->second;
    target.file        = state.source_file;
    target.version     = state.source_version;
    target.use_mmap    = resource.enable_mmap_;
    target.name        = state.name;
    target.sources     = &state.sources;
    target.destination = destination;
    return target;
}

bool ModelManager::load_tensors(const std::vector<TensorState*>& states,
                                const std::vector<TensorState*>& need_alloc,
                                uintptr_t prefetch_owner) {
    // Collected after mmap and shared reuse, need_alloc contains the destinations safe to overwrite.
    std::unordered_set<TensorState*> writable;
    if (prefetch_owner)
        writable.insert(need_alloc.begin(), need_alloc.end());
    std::vector<sd::weights::ReadTarget> targets;
    targets.reserve(states.size());
    for (auto* state : states) {
        if (!state)
            continue;
        if (const auto* source = writable.count(state) ? prefetched_file_tensor(prefetch_owner, *state) : nullptr) {
            ggml_backend_tensor_copy(source, state->tensor);
            sd::record_weight_upload(source, state->tensor);
        } else {
            targets.push_back(read_target(*state, state->tensor));
        }
    }
    if (!sd::weights::read_weights(targets))
        return false;
    store_.bind_loaded(states);
    return true;
}

ggml_backend_buffer_type_t ModelManager::params_buffer_type_for(const TensorState& state) const {
    return params_buffer_type_for(state, state.params_backend());
}

ggml_backend_buffer_type_t ModelManager::params_buffer_type_for(const TensorState& state, ggml_backend_t params_backend) const {
    if (params_backend == nullptr) {
        LOG_ERROR("model manager params backend is null for tensor '%s'", state.name.c_str());
        return nullptr;
    }
    ggml_backend_buffer_type_t params_buft = nullptr;
    if (state.compute_backend != nullptr && params_backend != state.compute_backend &&
        sd_backend_is_cpu(params_backend)) {
        // Keeping offloaded weights in Vulkan host buffers can exhaust AMD's GTT.
        ggml_backend_dev_t compute_dev = ggml_backend_get_device(state.compute_backend);
        if (compute_dev != nullptr && !sd_backend_is_amd_vulkan(compute_dev)) {
            params_buft = sd_backend_dev_host_buffer_type(compute_dev);
        }
    } else if (params_backend == state.compute_backend) {
        params_buft = split_buffer_type_for(state);
    }
    if (params_buft == nullptr) {
        params_buft = ggml_backend_get_default_buffer_type(params_backend);
    }
    if (state.usage_op != GGML_OP_NONE &&
        state.compute_backend != nullptr) {
        ggml_backend_dev_t compute_dev = ggml_backend_get_device(state.compute_backend);
        if (device_supports_param_op(compute_dev, state.tensor, state.usage_op, params_buft)) {
            return params_buft;
        }

        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        params_buft                = cpu_dev != nullptr ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
        if (!device_supports_param_op(cpu_dev, state.tensor, state.usage_op, params_buft)) {
            LOG_ERROR("model manager has no compatible buffer for tensor '%s' used by %s",
                      state.name.c_str(),
                      ggml_op_name(state.usage_op));
            return nullptr;
        }
    }
    return params_buft;
}

void ModelManager::protect_prefetched_states(std::unordered_set<TensorState*>& states) const {
    for (const auto& entry : prefetch_blocks_)
        states.insert(entry.second->states.begin(), entry.second->states.end());
}

void ModelManager::release_all() {
    clear_all_prefetched_params();
    runtime_residencies_.clear();
    runtime_owners_.clear();
    store_.release_all();
}

ggml_tensor* ModelManager::resolve_param_tensor(ggml_tensor* tensor) const {
    for (auto* current = tensor; current != nullptr; current = current->view_src) {
        if (store_.tensor_index().count(current) != 0)
            return current;
    }
    return nullptr;
}

bool ModelManager::resolve_required_tensor_states(const std::vector<ggml_tensor*>& tensors,
                                                  std::vector<TensorState*>& required_states,
                                                  ggml_backend_t compute_backend) const {
    required_states.clear();
    required_states.reserve(tensors.size());
    auto append_states = [&](const std::vector<TensorState*>& states) {
        for (TensorState* state : states) {
            if (compute_backend == nullptr || state->compute_backend == nullptr ||
                state->compute_backend == compute_backend) {
                required_states.push_back(state);
            }
        }
    };
    for (auto it = resolved_tensor_states_.begin(); it != resolved_tensor_states_.end(); ++it) {
        if (it->tensors == tensors) {
            append_states(it->states);
            resolved_tensor_states_.splice(resolved_tensor_states_.begin(), resolved_tensor_states_, it);
            return true;
        }
    }
    std::vector<TensorState*> states;
    states.reserve(tensors.size());
    std::unordered_set<TensorState*> seen;
    seen.reserve(tensors.size());
    bool cacheable = true;
    for (ggml_tensor* tensor : tensors) {
        if (tensor == nullptr) {
            continue;
        }
        auto found = store_.tensor_index().find(tensor);
        // Unregistered views can be rebound without changing the parameter list.
        cacheable &= found != store_.tensor_index().end();
        for (auto view = tensor->view_src; found == store_.tensor_index().end() && view != nullptr; view = view->view_src) {
            found = store_.tensor_index().find(view);
        }
        if (found == store_.tensor_index().end()) {
            LOG_ERROR("model manager tensor '%s' is not registered", ggml_get_name(tensor));
            return false;
        }
        TensorState* state = found->second;
        if (seen.insert(state).second) {
            states.push_back(state);
        }
        if (has_lora_int8_pair(*state) && seen.insert(state->lora_int8_partner).second) {
            states.push_back(state->lora_int8_partner);
        }
    }
    append_states(states);
    if (cacheable && !tensors.empty()) {
        static constexpr size_t MAX_RESOLVED_LISTS = 4;
        resolved_tensor_states_.push_front({tensors, std::move(states)});
        if (resolved_tensor_states_.size() > MAX_RESOLVED_LISTS) {
            resolved_tensor_states_.pop_back();
        }
    }
    return true;
}

bool ModelManager::assign_compute_backend(const std::vector<ggml_tensor*>& tensors,
                                          ggml_backend_t compute_backend) {
    if (tensors.empty()) {
        return true;
    }
    if (compute_backend == nullptr) {
        LOG_ERROR("model manager cannot assign tensors to a null compute backend");
        return false;
    }

    std::vector<TensorState*> required_states;
    if (!resolve_required_tensor_states(tensors, required_states)) {
        return false;
    }

    clear_all_prefetched_params();
    for (TensorState* state : required_states) {
        if (state == nullptr || state->tensor == nullptr) {
            continue;
        }

        if (state->compute_backend == compute_backend) {
            if (state->params_follow_compute_backend || state->residency_mode == ResidencyMode::Disk)
                state->preferred_backend = compute_backend;
            continue;
        }
        const auto old_device  = state->compute_backend ? ggml_backend_get_device(state->compute_backend) : nullptr;
        const bool same_device = old_device == ggml_backend_get_device(compute_backend);
        auto on_old_device     = [&] {
            return !same_device && state->params_backend() && !sd_backend_is_cpu(state->params_backend()) &&
                   ggml_backend_get_device(state->params_backend()) == old_device;
        };
        auto evict_copy = [&](ggml_backend_buffer_t buffer) {
            const auto candidates = evictable_compute_backend_blocks(state->compute_backend, {});
            const auto found      = std::find_if(candidates.begin(), candidates.end(),
                                                 [buffer](const auto& block) { return block.buffer == buffer; });
            if (found != candidates.end())
                evict_compute_backend_block(*found);
        };
        if (state->pin_count() == 0 && state->staged())
            evict_copy(state->compute_copy()->buffer);
        if (state->pin_count() > 0 || state->staged()) {
            LOG_ERROR("model manager cannot move active tensor '%s' to another compute backend",
                      state->name.c_str());
            return false;
        }
        // Params stored on the previous compute device do not follow it to another device.
        if (state->loaded() && on_old_device()) {
            if (!resource_of(*state).shared_weights_key_.empty())
                store_.detach_shared_weight(*state);
            if (state->loaded())
                evict_copy(state->storage_copy()->buffer);
        }
        // Eviction can move loaded weights to RAM; only weights left on the old device block the move.
        if (state->loaded() && on_old_device()) {
            LOG_ERROR("model manager cannot move loaded tensor '%s' to another params backend",
                      state->name.c_str());
            return false;
        }

        const bool follows = state->params_follow_compute_backend || state->residency_mode == ResidencyMode::Disk;
        const bool home    = state->params_backend() == state->compute_backend;
        store_.drop_merged_cache(*state);
        state->compute_backend = compute_backend;
        if (follows)
            state->preferred_backend = compute_backend;
        if (!state->loaded() || (same_device && home))
            store_.reset_location(*state);
    }

    return true;
}

size_t ModelManager::compute_backend_alloc_size(const std::vector<TensorState*>& states,
                                                bool missing_only) const {
    size_t total_size = 0;
    std::unordered_set<TensorState*> seen;
    for (TensorState* state : states) {
        if (state == nullptr || state->tensor == nullptr) {
            continue;
        }
        if (state->usage_op == GGML_OP_CUSTOM && !sd_backend_is_cpu(state->compute_backend) && !needs_lora_staging(*state)) {
            continue;
        }
        if (missing_only && compute_params_resident(*state)) {
            continue;
        }
        if (!seen.insert(state).second || should_ignore(*state) || (state->sources.empty() && is_optional_missing_tensor(state->name))) {
            continue;
        }

        ggml_backend_buffer_type_t buffer_type = nullptr;
        if (state->compute_backend == state->params_backend() && !needs_lora_staging(*state) &&
            state->param_source() == ParamSource::Backend && !state->staged()) {
            buffer_type = params_buffer_type_for(*state);
        } else {
            buffer_type = split_buffer_type_for(*state);
            if (buffer_type == nullptr && state->compute_backend != nullptr) {
                buffer_type = ggml_backend_get_default_buffer_type(state->compute_backend);
            }
        }
        if (buffer_type == nullptr) {
            continue;
        }
        const size_t alignment   = ggml_backend_buft_get_alignment(buffer_type);
        const size_t tensor_size = ggml_backend_buft_get_alloc_size(buffer_type, state->tensor);
        const size_t alloc_size  = GGML_PAD(tensor_size, alignment);
        if (alloc_size > SIZE_MAX - total_size) {
            return SIZE_MAX;
        }
        total_size += alloc_size;
    }
    return total_size;
}

size_t ModelManager::compute_backend_resident_bytes(ggml_backend_t compute_backend) const {
    if (compute_backend == nullptr) {
        return 0;
    }
    ggml_backend_dev_t compute_device = ggml_backend_get_device(compute_backend);
    if (compute_device == nullptr) {
        return 0;
    }

    size_t total_size = 0;
    std::unordered_set<ggml_backend_buffer_t> seen;
    auto add_buffer = [&](ggml_backend_buffer_t buffer) {
        if (buffer == nullptr || ggml_backend_buffer_is_host(buffer) || !seen.insert(buffer).second) {
            return;
        }
        ggml_backend_buffer_type_t buffer_type = ggml_backend_buffer_get_type(buffer);
        auto split_devices                     = split_buffer_devices_.find(buffer_type);
        const bool on_device                   = split_devices == split_buffer_devices_.end()
                                                     ? buffer_type != nullptr && ggml_backend_buft_get_device(buffer_type) == compute_device
                                                     : std::any_of(split_devices->second.begin(), split_devices->second.end(), [&](const auto& entry) {
                                         return ggml_backend_get_device(entry.first) == compute_device;
                                                       });
        if (!on_device) {
            return;
        }
        const size_t buffer_size = ggml_backend_buffer_get_size(buffer);
        total_size               = buffer_size > SIZE_MAX - total_size ? SIZE_MAX : total_size + buffer_size;
    };

    // The loader may retain device mappings after their parameter blocks are released.
    for (auto buffer : default_resource_.model_loader_.get_device_mmap_buffers())
        add_buffer(buffer);
    for (const auto& entry : resources_) {
        for (auto buffer : entry.second.model_loader_.get_device_mmap_buffers())
            add_buffer(buffer);
    }
    for (const auto& block : store_.storage_blocks()) {
        if (block != nullptr) {
            add_buffer(block->buffer);
            for (const auto& store : block->mmap_tensor_stores) {
                add_buffer(store.mmbuffer.get());
            }
        }
    }
    for (const auto& block : store_.compute_blocks()) {
        if (block != nullptr) {
            add_buffer(block->buffer);
        }
    }
    for (const auto& entry : prefetch_blocks_) {
        if (entry.second != nullptr) {
            for (const auto& block : entry.second->staging_blocks) {
                if (block != nullptr) {
                    add_buffer(block->buffer);
                }
            }
            if (const auto& file = entry.second->file; file && file->device)
                add_buffer(file->device->buffer);
        }
    }
    return total_size;
}

ModelManager::RAMBudget ModelManager::available_ram_for_fit() const {
    // RAM the planner could reclaim for weights, by the same rules as a real reclaim.
    sd::weights::Request request;
    request.tier             = sd::weights::Tier::Host;
    const size_t reclaimable = sd::weights::reclaimable_bytes(residency_snapshot(request, nullptr), request);
    const auto resident      = host_weight_bytes();
    const auto fixed         = resident - std::min(resident, reclaimable);
    const int64_t free       = sd::backend_fit::available_host_memory().available_bytes();
    constexpr size_t reserve = 1024ULL * 1024 * 1024;
    size_t available         = free < 0 ? 0 : size_t(std::max<int64_t>(free - reserve, 0));
    available += std::min(reclaimable, SIZE_MAX - available);
    const auto weights = max_ram_bytes_ ? std::min(available, max_ram_bytes_ > fixed ? max_ram_bytes_ - fixed : 0) : available;
    return {weights, available};
}

size_t ModelManager::available_vram_for_fit(ggml_backend_t backend, size_t free_bytes, size_t total_bytes) const {
    if (backend == nullptr || total_bytes == 0 || free_bytes > total_bytes)
        return free_bytes;
    const size_t reclaimable = std::min(reclaimable_bytes({backend}, backend, {}, {}), total_bytes);
    const auto resident      = compute_backend_resident_bytes(backend);
    const auto limit         = max_vram_.bytes_for_backend(backend);
    const auto remaining     = resident - std::min(resident, reclaimable) + other_runtime_resident_bytes(0, backend);
    size_t available         = free_bytes + std::min(reclaimable, total_bytes - free_bytes);
    if (limit > 0)
        available = std::min(available, limit > remaining ? limit - remaining : 0);
    return available;
}

void ModelManager::update_runtime_residency(uintptr_t owner_id,
                                            ggml_backend_t compute_backend,
                                            size_t resident_bytes) {
    if (owner_id == 0) {
        return;
    }
    if (compute_backend == nullptr || resident_bytes == 0) {
        runtime_residencies_.erase({owner_id, compute_backend});
        return;
    }
    runtime_residencies_[{owner_id, compute_backend}] = {compute_backend, resident_bytes};
}

size_t ModelManager::other_runtime_resident_bytes(uintptr_t owner_id,
                                                  ggml_backend_t compute_backend) const {
    if (compute_backend == nullptr) {
        return 0;
    }
    ggml_backend_dev_t compute_device = ggml_backend_get_device(compute_backend);
    if (compute_device == nullptr) {
        return 0;
    }
    size_t total_size = 0;
    for (const auto& entry : runtime_residencies_) {
        if (entry.first.first == owner_id || entry.second.compute_backend == nullptr ||
            ggml_backend_get_device(entry.second.compute_backend) != compute_device) {
            continue;
        }
        total_size = entry.second.resident_bytes > SIZE_MAX - total_size
                         ? SIZE_MAX
                         : total_size + entry.second.resident_bytes;
    }
    return total_size;
}

void ModelManager::finish_compute_backend_usage(const std::vector<TensorState*>& states) {
    if (states.empty()) {
        return;
    }

    std::unordered_set<TensorState*> target_states;
    for (TensorState* state : states) {
        if (state == nullptr || !target_states.insert(state).second) {
            continue;
        }
        store_.release_lease(*state);
    }
}

void ModelManager::release_compute_backend_params(const std::vector<ggml_tensor*>& tensors) {
    if (tensors.empty()) {
        return;
    }
    std::vector<TensorState*> required_states;
    if (!resolve_required_tensor_states(tensors, required_states)) {
        return;
    }
    finish_compute_backend_usage(required_states);
}

void ModelManager::register_runtime_owner(uintptr_t owner_id) {
    runtime_owners_.insert(owner_id);
}

void ModelManager::remove_runtime_owner(uintptr_t owner_id) {
    runtime_owners_.erase(owner_id);
    for (auto it = runtime_residencies_.begin(); it != runtime_residencies_.end();) {
        if (it->first.first == owner_id) {
            it = runtime_residencies_.erase(it);
        } else {
            ++it;
        }
    }
}

std::map<ggml_backend_t, size_t> ModelManager::split_devices_for(const std::vector<TensorState*>& states) const {
    std::map<ggml_backend_t, size_t> devices;
    for (const auto* state : states) {
        const auto& placements = resource_of(*state).split_buffer_limits_;
        auto placement         = placements.find(split_buffer_type_for(*state));
        if (placement == placements.end())
            continue;
        for (const auto& [backend, limit] : placement->second) {
            auto [it, inserted] = devices.emplace(backend, limit);
            if (!inserted && limit > 0)
                it->second = it->second == 0 ? limit : std::min(it->second, limit);
        }
    }
    return devices;
}

ModelManager::CapacityCheck ModelManager::check_capacity(
    const DeviceMemoryRequest& request,
    const std::vector<TensorState*>& states,
    DeviceMemoryCheck check,
    bool log_details,
    const ReclaimScope& scope) const {
    if (request.compute_backend == nullptr || sd_backend_is_cpu(request.compute_backend))
        return {};
    auto add = [](size_t a, size_t b) { return b > SIZE_MAX - a ? SIZE_MAX : a + b; };
    sd::weights::CapacityDemand demand;
    demand.missing_weights   = compute_backend_alloc_size(states, true);
    demand.pending_runtime   = request.pending_allocation_bytes;
    demand.resident_runtime  = request.runtime_resident_bytes;
    demand.reused_allocation = add(request.reused_buffer_bytes,
                                   request.prefetch_buffer && request.prefetch_buffer->buffer ? request.prefetch_buffer->bytes : 0);
    demand.safety_margin     = 512ULL * 1024ULL * 1024ULL;
#ifdef _WIN32
    // Avoid WDDM allocation churn when transient buffers compete with reusable staging buffers.
    if (sd_backend_is(request.compute_backend, "CUDA"))
        demand.safety_margin = 1024ULL * 1024ULL * 1024ULL;
#endif
    demand.reclaim = check == DeviceMemoryCheck::Reclaimable;

    // Snapshot every device the request touches; the evaluation itself reads no live state.
    std::vector<sd::weights::DeviceSnapshot> snapshots;
    auto snapshot = [&](ggml_backend_t backend, size_t limit) {
        auto device = ggml_backend_get_device(backend);
        if (device == nullptr)
            return;
        sd::weights::DeviceSnapshot item;
        item.backend          = backend;
        item.device           = device;
        item.weights_resident = compute_backend_resident_bytes(backend);
        item.other_runtime    = other_runtime_resident_bytes(request.owner_id, backend);
        if (demand.reclaim) {
            // The same actions plan_reclaim() executes; weights that load again count against them.
            item.reclaimable = reclaimable_bytes(request, backend, states, states, scope);
        }
        const auto shared_limit = max_vram_.bytes_for_backend(backend);
        item.limit              = shared_limit > 0 ? (limit == 0 ? shared_limit : std::min(limit, shared_limit)) : limit;
        item.pool_accounted     = sd_backend_get_buffer_cache_memory(device, item.free_bytes, item.total_bytes, item.pool_bytes);
        if (demand.reclaim && item.pool_bytes > 0)
            ggml_backend_dev_memory(device, &item.free_without_pool, &item.total_without_pool);
        item.vulkan     = sd_backend_is(backend, "Vulkan");
        item.integrated = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_IGPU;
        snapshots.push_back(item);
    };
    // GGML exposes only the split buffer's total size, so charge it on each participant.
    auto devices         = split_devices_for(states);
    auto primary         = devices.find(request.compute_backend);
    size_t primary_limit = request.max_backend_bytes;
    if (primary != devices.end()) {
        if (primary->second > 0)
            primary_limit = primary_limit == 0 ? primary->second : std::min(primary_limit, primary->second);
        devices.erase(primary);
    }
    snapshot(request.compute_backend, primary_limit);
    for (const auto& [backend, limit] : devices)
        snapshot(backend, limit);

    auto result = sd::weights::evaluate_capacity(demand, snapshots);
    for (const auto& item : snapshots) {
        if (log_details) {
            LOG_WARN("model manager memory on %s: reported free %.2f MiB / total %.2f MiB, tracked weights %.2f MiB / other runtime %.2f MiB / current runtime %.2f MiB / idle buffer pool %.2f MiB",
                     ggml_backend_name(item.backend), item.free_bytes / (1024.0 * 1024.0), item.total_bytes / (1024.0 * 1024.0),
                     item.weights_resident / (1024.0 * 1024.0), item.other_runtime / (1024.0 * 1024.0),
                     request.runtime_resident_bytes / (1024.0 * 1024.0), item.pool_bytes / (1024.0 * 1024.0));
        }
        if (item.vulkan && item.integrated && item.total_bytes > 0 && item.free_bytes > item.total_bytes)
            LOG_VERBOSE("ignoring impossible free memory report on %s (%.2f MB free / %.2f MB total), using tracked residency",
                        ggml_backend_name(item.backend), item.free_bytes / (1024.0 * 1024.0), item.total_bytes / (1024.0 * 1024.0));
    }
    return result;
}

DeviceMemoryCapacity ModelManager::inspect_compute_backend_capacity(
    const DeviceMemoryRequest& request,
    const std::vector<ggml_tensor*>& params,
    DeviceMemoryCheck check,
    bool log_details) const {
    std::vector<TensorState*> states;
    if (request.compute_backend == nullptr || !resolve_required_tensor_states(params, states, request.compute_backend)) {
        DeviceMemoryCapacity result;
        result.valid = false;
        return result;
    }
    return check_capacity(request, states, check, log_details);
}

bool ModelManager::fits_compute_backend_capacity(
    const DeviceMemoryRequest& request,
    const std::vector<ggml_tensor*>& required_params,
    DeviceMemoryCheck check) const {
    std::vector<TensorState*> states;
    if (!resolve_required_tensor_states(required_params, states, request.compute_backend)) {
        return false;
    }
    return check == DeviceMemoryCheck::Reclaimable
               ? check_capacity(request, states, DeviceMemoryCheck::Inspect).fits() || check_capacity(request, states, check).fits()
               : check_capacity(request, states, check).fits();
}

sd::AllocStatus ModelManager::reserve_compute_backend_capacity(
    const DeviceMemoryRequest& request,
    const std::vector<ggml_tensor*>& required_params,
    const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
    const std::vector<ggml_tensor*>& protected_params,
    std::string* device_memory_error) {
    {
        std::vector<TensorState*> states;
        if (!resolve_required_tensor_states(required_params, states, request.compute_backend))
            return sd::AllocStatus::Failed;
        if (request.compute_backend && !sd_backend_is_cpu(request.compute_backend))
            place_first_loads(request, states);
        const auto devices = split_devices_for(states);
        if (devices.size() > 1) {
            auto protected_weights = protected_params;
            protected_weights.insert(protected_weights.end(), required_params.begin(), required_params.end());
            const auto missing = compute_backend_alloc_size(states, true);
            for (const auto& [backend, limit] : devices) {
                if (backend == request.compute_backend)
                    continue;
                const auto pending = request.pending_allocation_bytes;
                DeviceMemoryRequest peer{backend, request.owner_id,
                                         pending > SIZE_MAX - missing ? SIZE_MAX : pending + missing,
                                         request.runtime_resident_bytes, limit};
                peer.quiet        = request.quiet;
                peer.recoverable  = request.recoverable;
                const auto status = reserve_device_capacity(peer, {}, preferred_eviction_order, protected_weights, device_memory_error);
                if (status != sd::AllocStatus::Success) {
                    return status;
                }
            }
        }
    }
    return reserve_device_capacity(request, required_params, preferred_eviction_order, protected_params, device_memory_error);
}

#include "model_manager.h"

#include <algorithm>
#include <map>
#include <unordered_set>
#include <utility>

#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "ggml-alloc.h"

void ModelManager::free_prefetch_block(PrefetchBlock& block) {
    sd::weights::WeightTransfer::wait(block.transfer);
    for (auto& staging_block : block.staging_blocks) {
        if (staging_block == nullptr) {
            continue;
        }
        staging_block->staged_tensors.clear();
        if (staging_block->buffer != nullptr) {
            ggml_backend_buffer_free(staging_block->buffer);
            staging_block->buffer = nullptr;
        }
        if (staging_block->staging_ctx != nullptr) {
            ggml_free(staging_block->staging_ctx);
            staging_block->staging_ctx = nullptr;
        }
    }
    block.staging_blocks.clear();
}

const ggml_tensor* ModelManager::prefetch_source(const PrefetchBlock& block, const TensorState& state) {
    const auto merged = block.merged.find(&state);
    return merged != block.merged.end() ? &merged->second->tensor : state.tensor;
}

bool ModelManager::populate_prefetch_block(PrefetchBlock& block, PrefetchBuffer* prefetch_buffer) {
    if (block.states.empty() || block.compute_backend == nullptr) {
        return false;
    }

    block.transfer.queue = transfer_.queue_for(block.compute_backend);
    if (block.transfer.queue == nullptr) {
        return false;
    }

    for (TensorState* state : block.states) {
        if (state == nullptr || state->tensor == nullptr || state->staged() || state->pin_count() > 0)
            return false;
        const auto* source = prefetch_source(block, *state);
        if (source->buffer == nullptr || source->data == nullptr ||
            (source == state->tensor && state->params_backend() == nullptr)) {
            return false;
        }
    }

    ggml_backend_buffer_type_t buffer_type =
        ggml_backend_get_default_buffer_type(block.compute_backend);
    if (buffer_type == nullptr) {
        return false;
    }
    const size_t alignment = ggml_backend_buft_get_alignment(buffer_type);
    const bool host_buffer = ggml_backend_buft_is_host(buffer_type);
    bool host_capacity     = host_buffer;
#ifdef _WIN32
    host_capacity |= sd_backend_is(block.compute_backend, "CUDA");
#endif
    size_t backend_limit = ggml_backend_buft_get_max_size(buffer_type);
    if (!host_buffer &&
        (backend_limit == 0 || backend_limit > MAX_RESIDENCY_BLOCK_BYTES)) {
        backend_limit = MAX_RESIDENCY_BLOCK_BYTES;
    }
    const bool reuse_buffer = prefetch_buffer != nullptr && prefetch_buffer->buffer;
    if (reuse_buffer || host_capacity) {
        size_t bytes = 0;
        for (const auto* state : block.states) {
            const auto padded = GGML_PAD(ggml_backend_buft_get_alloc_size(buffer_type, state->tensor), alignment);
            bytes += std::min(padded, SIZE_MAX - bytes);
        }
        if (reuse_buffer && (prefetch_buffer->type != buffer_type || prefetch_buffer->bytes != bytes || bytes > backend_limit)) {
            return false;
        }
        if (host_capacity &&
            !ensure_host_capacity(host_buffer ? bytes : 0, block.states, host_buffer, host_buffer || reuse_buffer ? 0 : bytes)) {
            return false;
        }
    }

    auto allocate_chunk = [&](const std::vector<TensorState*>& chunk) -> bool {
        if (chunk.empty()) {
            return true;
        }
        ggml_init_params init_params;
        init_params.mem_size      = chunk.size() * ggml_tensor_overhead();
        init_params.mem_buffer    = nullptr;
        init_params.no_alloc      = true;
        ggml_context* staging_ctx = ggml_init(init_params);
        if (staging_ctx == nullptr) {
            return false;
        }

        auto staging_block             = std::make_unique<ComputeStagingBlock>();
        staging_block->compute_backend = block.compute_backend;
        staging_block->staging_ctx     = staging_ctx;
        staging_block->staged_tensors.reserve(chunk.size());
        for (TensorState* state : chunk) {
            ggml_tensor* staging_tensor = ggml_dup_tensor(staging_ctx, state->tensor);
            ggml_set_name(staging_tensor, state->tensor->name);
            const auto* source = prefetch_source(block, *state);
            if (ggml_backend_buffer_is_host(source->buffer) &&
                (!ggml_is_contiguous(source) || !ggml_is_contiguous(staging_tensor) ||
                 ggml_nbytes(source) != ggml_nbytes(staging_tensor))) {
                ggml_free(staging_ctx);
                staging_block->staging_ctx = nullptr;
                return false;
            }
            staging_block->staged_tensors.push_back({state, staging_tensor});
        }
        if (reuse_buffer) {
            auto allocator = ggml_tallocr_new(prefetch_buffer->buffer.get());
            for (const auto& pair : staging_block->staged_tensors) {
                if (ggml_tallocr_alloc(&allocator, pair.second) != GGML_STATUS_SUCCESS) {
                    ggml_free(staging_ctx);
                    return false;
                }
            }
            staging_block->buffer = prefetch_buffer->buffer.release();
            LOG_DEBUG("model manager reused %.2f MiB of staging storage for prefetch on %s",
                      prefetch_buffer->bytes / (1024.0 * 1024.0), ggml_backend_name(block.compute_backend));
        } else {
            staging_block->buffer = ggml_backend_alloc_ctx_tensors_from_buft(staging_ctx, buffer_type);
        }
        if (staging_block->buffer == nullptr) {
            ggml_free(staging_ctx);
            staging_block->staging_ctx = nullptr;
            return false;
        }
        ggml_backend_buffer_set_usage(staging_block->buffer,
                                      GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        block.staging_blocks.push_back(std::move(staging_block));
        return true;
    };

    std::vector<TensorState*> chunk;
    size_t chunk_size = 0;
    for (TensorState* state : block.states) {
        const size_t tensor_size = GGML_PAD(
            ggml_backend_buft_get_alloc_size(buffer_type, state->tensor), alignment);
        if (!chunk.empty() && backend_limit > 0 &&
            tensor_size > backend_limit - std::min(chunk_size, backend_limit)) {
            if (!allocate_chunk(chunk)) {
                return false;
            }
            chunk.clear();
            chunk_size = 0;
        }
        chunk.push_back(state);
        chunk_size = tensor_size > SIZE_MAX - chunk_size ? SIZE_MAX : chunk_size + tensor_size;
    }
    if (!allocate_chunk(chunk)) {
        return false;
    }

    return true;
}

void ModelManager::submit_prefetched_params(uintptr_t owner_id) {
    auto existing = prefetch_blocks_.find(owner_id);
    if (existing == prefetch_blocks_.end() || existing->second->transfer.submitted) {
        return;
    }
    auto& block = *existing->second;
    std::vector<sd::weights::WeightTransfer::Copy> copies;
    for (const auto& staging_block : block.staging_blocks) {
        for (const auto& [state, staging_tensor] : staging_block->staged_tensors) {
            copies.push_back({prefetch_source(block, *state), state->params_backend(), staging_tensor});
            if (block.merged.count(state) == 0)
                block.source_epochs[state] = state->loaded() ? state->storage_epoch() : UINT64_MAX;
        }
    }
    transfer_.submit(block.transfer, copies);

    size_t total_size = 0;
    for (const auto& staging_block : block.staging_blocks) {
        if (staging_block != nullptr && staging_block->buffer != nullptr) {
            const size_t buffer_size = ggml_backend_buffer_get_size(staging_block->buffer);
            total_size               = buffer_size > SIZE_MAX - total_size ? SIZE_MAX : total_size + buffer_size;
        }
    }
    LOG_DEBUG("model manager queued segment prefetch (%6.2f MB, %zu tensors) to %s",
              total_size / (1024.f * 1024.f),
              block.states.size(),
              ggml_backend_name(block.compute_backend));
}

WeightPrefetchResult ModelManager::prefetch_params(
    uintptr_t owner_id,
    const std::vector<ggml_tensor*>& tensors) {
    auto result = prepare_prefetch_params(owner_id, tensors);
    if (result == WeightPrefetchResult::Scheduled || result == WeightPrefetchResult::ScheduledAfterCompute) {
        submit_prefetched_params(owner_id);
    }
    return result;
}

WeightPrefetchResult ModelManager::prepare_prefetch_params(
    uintptr_t owner_id,
    const std::vector<ggml_tensor*>& tensors,
    PrefetchBuffer* prefetch_buffer) {
    if (tensors.empty()) {
        return WeightPrefetchResult::AlreadyResident;
    }

    std::vector<TensorState*> required_states;
    if (!resolve_required_tensor_states(tensors, required_states)) {
        return WeightPrefetchResult::Failed;
    }

    std::vector<TensorState*> states;
    states.reserve(required_states.size());
    const std::unordered_set<TensorState*> requested(required_states.begin(), required_states.end());
    std::map<const TensorState*, std::shared_ptr<const CachedLoraWeight>> merged;
    ggml_backend_t compute_backend = nullptr;
    bool needs_synchronous_load    = false;
    for (TensorState* state : required_states) {
        if (state == nullptr || should_ignore(*state) ||
            is_optional_missing_tensor(state->name)) {
            continue;
        }
        // An INT8 weight and its scale upload together, so both carry the same merge.
        const bool cached = reusable_lora_weight(*state) &&
                            (!has_lora_int8_pair(*state) || requested.count(state->lora_int8_partner) != 0);
        if (cached) {
            if (!state->staged() && state->pin_count() == 0)
                merged.emplace(state, state->cached_lora());
        } else if (has_lora_int8_pair(*state) || state->param_source() == ParamSource::ModelFile) {
            // These weights are restored by synchronous staging, including the LoRA state.
            needs_synchronous_load = needs_synchronous_load || !state->staged();
            continue;
        } else if (state->usage_op == GGML_OP_CUSTOM || state->compute_backend == state->params_backend()) {
            needs_synchronous_load = needs_synchronous_load ||
                                     !state->loaded();
            continue;
        }
        if (state->staged() || state->pin_count() > 0) {
            continue;
        }
        // Split buffers cannot use the primary device's asynchronous upload path.
        if (split_buffer_type_for(*state) != nullptr) {
            return WeightPrefetchResult::Unsupported;
        }
        if (compute_backend == nullptr) {
            compute_backend = state->compute_backend;
        } else if (compute_backend != state->compute_backend) {
            return WeightPrefetchResult::Failed;
        }
        states.push_back(state);
    }
    if (states.empty()) {
        return needs_synchronous_load ? WeightPrefetchResult::Unsupported
                                      : WeightPrefetchResult::AlreadyResident;
    }
    if (compute_backend == nullptr || sd_backend_is_cpu(compute_backend)) {
        return WeightPrefetchResult::Unsupported;
    }
    ggml_backend_dev_t compute_device = ggml_backend_get_device(compute_backend);
    ggml_backend_dev_props compute_props{};
    if (compute_device == nullptr) {
        return WeightPrefetchResult::Unsupported;
    }
    ggml_backend_dev_get_props(compute_device, &compute_props);
    if (!compute_props.caps.async) {
        return WeightPrefetchResult::Unsupported;
    }
    clear_prefetched_params(owner_id);
    std::vector<TensorState*> originals;
    for (auto* state : states) {
        if (merged.count(state) == 0)
            originals.push_back(state);
    }
    if (!load_tensors_to_params_backend(originals)) {
        return WeightPrefetchResult::Failed;
    }

    auto block             = std::make_unique<PrefetchBlock>();
    block->states          = std::move(states);
    block->compute_backend = compute_backend;
    block->merged          = std::move(merged);
    if (!populate_prefetch_block(*block, prefetch_buffer)) {
        free_prefetch_block(*block);
        return WeightPrefetchResult::Failed;
    }
    bool submit_after_compute = false;
    if (sd_backend_is(compute_backend, "Vulkan")) {
        const auto host_type = sd_backend_dev_host_buffer_type(compute_device);
        submit_after_compute = std::any_of(block->states.begin(), block->states.end(), [&](const auto* state) {
            return sd::weights::WeightTransfer::needs_vulkan_staging(*prefetch_source(*block, *state), host_type);
        });
    }
    prefetch_blocks_[owner_id] = std::move(block);
    return submit_after_compute ? WeightPrefetchResult::ScheduledAfterCompute : WeightPrefetchResult::Scheduled;
}

bool ModelManager::activate_prefetched_params(
    uintptr_t owner_id,
    const std::vector<ggml_tensor*>& tensors) {
    std::vector<TensorState*> required_states;
    if (!resolve_required_tensor_states(tensors, required_states)) {
        return false;
    }

    const bool already_staged = std::all_of(
        required_states.begin(),
        required_states.end(),
        [&](TensorState* state) {
            if (state == nullptr || should_ignore(*state) || is_optional_missing_tensor(state->name) || state->staged())
                return true;
            if (reusable_lora_weight(*state))
                return false;
            return has_lora_int8_pair(*state) ||
                   state->param_source() == ParamSource::ModelFile ||
                   state->usage_op == GGML_OP_CUSTOM ||
                   state->compute_backend == state->params_backend();
        });
    if (already_staged) {
        clear_prefetched_params(owner_id);
        return true;
    }

    auto existing = prefetch_blocks_.find(owner_id);
    if (existing == prefetch_blocks_.end()) {
        return false;
    }
    submit_prefetched_params(owner_id);
    std::unique_ptr<PrefetchBlock> block = std::move(existing->second);
    prefetch_blocks_.erase(existing);
    sd::weights::WeightTransfer::wait(block->transfer);

    for (const auto& staging_block : block->staging_blocks) {
        if (staging_block == nullptr) {
            continue;
        }
        for (const auto& pair : staging_block->staged_tensors) {
            TensorState* state          = pair.first;
            ggml_tensor* staging_tensor = pair.second;
            const auto source           = block->source_epochs.find(state);
            const bool stale            = source != block->source_epochs.end() &&
                                          source->second != (state->loaded() ? state->storage_epoch() : UINT64_MAX);
            if (state == nullptr || state->tensor == nullptr || staging_tensor == nullptr ||
                state->staged() || state->pin_count() > 0 || stale) {
                free_prefetch_block(*block);
                return false;
            }
        }
    }
    const uint64_t use_epoch = ++residency_epoch_;
    for (auto& staging_block : block->staging_blocks) {
        if (staging_block == nullptr) {
            continue;
        }
        // An uploaded copy carries the merge of its source.
        std::vector<uint64_t> epochs;
        for (auto& pair : staging_block->staged_tensors) {
            TensorState* state          = pair.first;
            ggml_tensor* staging_tensor = pair.second;
            std::swap(state->tensor->buffer, staging_tensor->buffer);
            std::swap(state->tensor->data, staging_tensor->data);
            std::swap(state->tensor->extra, staging_tensor->extra);
            const auto merged = block->merged.find(state);
            const auto source = block->source_epochs.find(state);
            epochs.push_back(merged != block->merged.end()          ? merged->second->lora_epoch
                             : source != block->source_epochs.end() ? source->second
                             : state->loaded()                      ? state->storage_epoch()
                                                                    : UINT64_MAX);
            state->last_use_epoch = use_epoch;
        }
        store_.add_compute(std::move(staging_block), epochs);
    }
    block->staging_blocks.clear();
    return true;
}

void ModelManager::clear_prefetched_params(uintptr_t owner_id) {
    auto existing = prefetch_blocks_.find(owner_id);
    if (existing == prefetch_blocks_.end()) {
        return;
    }
    std::unique_ptr<PrefetchBlock> block = std::move(existing->second);
    prefetch_blocks_.erase(existing);
    free_prefetch_block(*block);
}

void ModelManager::clear_all_prefetched_params() {
    for (auto& entry : prefetch_blocks_) {
        free_prefetch_block(*entry.second);
    }
    prefetch_blocks_.clear();
}

void ModelManager::release_prefetch() {
    clear_all_prefetched_params();
    transfer_.release();
}

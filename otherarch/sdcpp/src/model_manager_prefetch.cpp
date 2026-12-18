#include "model_manager.h"

#include <algorithm>
#include <map>
#include <unordered_set>
#include <utility>

#include "core/file_access.h"
#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "ggml-alloc.h"

void ModelManager::free_prefetch_staging(ComputeStagingBlock& block) {
    if (block.buffer)
        ggml_backend_buffer_free(block.buffer);
    if (block.staging_ctx)
        ggml_free(block.staging_ctx);
}

ModelManager::FilePrefetch::~FilePrefetch() {
    if (read.valid())
        read.wait();
    sd::weights::WeightTransfer::wait(transfer);
    if (device)
        free_prefetch_staging(*device);
}

void ModelManager::free_prefetch_block(PrefetchBlock& block) {
    block.file.reset();
    sd::weights::WeightTransfer::wait(block.transfer);
    for (const auto& staging : block.staging_blocks)
        free_prefetch_staging(*staging);
    block.staging_blocks.clear();
}

std::unique_ptr<ModelManager::ComputeStagingBlock> ModelManager::allocate_prefetch_chunk(
    ggml_backend_t backend,
    const std::vector<TensorState*>& states,
    PrefetchBuffer* prefetch_buffer) {
    auto context = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
        ggml_init({states.size() * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!context)
        return nullptr;
    auto block             = std::make_unique<ComputeStagingBlock>();
    block->compute_backend = backend;
    block->staged_tensors.reserve(states.size());
    for (auto* state : states) {
        auto* tensor = ggml_dup_tensor(context.get(), state->tensor);
        ggml_set_name(tensor, state->tensor->name);
        block->staged_tensors.emplace_back(state, tensor);
    }
    if (prefetch_buffer && prefetch_buffer->buffer) {
        auto allocator = ggml_tallocr_new(prefetch_buffer->buffer.get());
        for (const auto& [_, tensor] : block->staged_tensors) {
            if (ggml_tallocr_alloc(&allocator, tensor) != GGML_STATUS_SUCCESS)
                return nullptr;
        }
        block->buffer = prefetch_buffer->buffer.release();
        LOG_DEBUG("model manager reused %.2f MiB of staging storage for prefetch on %s",
                  prefetch_buffer->bytes / (1024.0 * 1024.0), ggml_backend_name(backend));
    } else {
        block->buffer = ggml_backend_alloc_ctx_tensors_from_buft(context.get(), ggml_backend_get_default_buffer_type(backend));
    }
    if (!block->buffer)
        return nullptr;
    block->staging_ctx = context.release();
    ggml_backend_buffer_set_usage(block->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return block;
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
        if (!source->buffer || !source->data ||
            (source == state->tensor && !state->params_backend()) ||
            (ggml_backend_buffer_is_host(source->buffer) &&
             (!ggml_is_contiguous(source) || ggml_nbytes(source) != ggml_nbytes(state->tensor)))) {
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
            !ensure_host_capacity(host_buffer ? bytes : 0, block.states, host_buffer, host_buffer || reuse_buffer ? 0 : bytes,
                                  HostCapacityPolicy::Optional)) {
            return false;
        }
    }

    auto allocate_chunk = [&](const std::vector<TensorState*>& chunk) {
        auto staging = allocate_prefetch_chunk(block.compute_backend, chunk, prefetch_buffer);
        if (!staging)
            return false;
        block.staging_blocks.push_back(std::move(staging));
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
    if (existing == prefetch_blocks_.end() || existing->second->staging_blocks.empty() ||
        existing->second->transfer.submitted) {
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
              copies.size(),
              ggml_backend_name(block.compute_backend));
}

static constexpr size_t MAX_FILE_PREFETCH_BYTES = 256 * 1024 * 1024;

static bool file_prefetch_can_bind_compute(const sd::weights::TensorState& state) {
    return state.param_source() == sd::weights::ParamSource::ModelFile ||
           state.residency_mode == sd::weights::ResidencyMode::Disk;
}

// ZIP entries can expand beyond a tensor's raw size, so they use the normal reader.
static size_t file_prefetch_scratch(const sd::weights::TensorState& state) {
    size_t largest = 0;
    for (const auto& source : state.sources) {
        if (source.index_in_zip >= 0)
            return SIZE_MAX;
        // KoboldCpp's INT8 weights report F16 but still need a separate read buffer.
        if (source.type == state.tensor->type && !source.is_f64 && !source.is_i64 && !source.kcpp_ext)
            continue;
        largest = std::max(largest, static_cast<size_t>(std::max(source.nbytes(), source.nbytes_to_read())));
        if (source.type != state.tensor->type) {
            // The loader may dequantize through F32 and retain its read buffer across tensors.
            if (source.nelements() > MAX_FILE_PREFETCH_BYTES / sizeof(float))
                return SIZE_MAX;
            largest = std::max(largest, static_cast<size_t>(source.nelements()) * sizeof(float));
        }
    }
    return std::min(largest, SIZE_MAX / 4) * 4;
}

WeightResidencyInfo ModelManager::inspect_compute_backend_params(
    const std::vector<ggml_tensor*>& tensors) const {
    WeightResidencyInfo info;
    std::vector<TensorState*> states;
    if (!resolve_required_tensor_states(tensors, states))
        return info;

    size_t host_available          = 0;
    const size_t file_budget       = fits_host_capacity(0, true, 0, host_available)
                                         ? std::min(MAX_FILE_PREFETCH_BYTES, host_available)
                                         : 0;
    const auto cpu_type            = ggml_backend_cpu_buffer_type();
    size_t host_bytes              = 0;
    size_t scratch_bytes           = 0;
    ggml_backend_t compute_backend = nullptr;
    bool async                     = false;
    const std::unordered_set<TensorState*> requested(states.begin(), states.end());
    for (auto* state : states) {
        if (!state || !state->tensor || state->tensor->view_src || state->sources.empty() ||
            should_ignore(*state) || compute_params_resident(*state) || state->pin_count() ||
            state->usage_op == GGML_OP_CUSTOM || split_buffer_type_for(*state) ||
            !state->compute_backend || sd_backend_is_cpu(state->compute_backend))
            continue;
        if (!compute_backend) {
            compute_backend   = state->compute_backend;
            const auto device = ggml_backend_get_device(compute_backend);
            if (device) {
                ggml_backend_dev_props props{};
                ggml_backend_dev_get_props(device, &props);
                async                  = props.caps.async;
                info.async_file_upload = async && props.caps.events && sd_backend_dev_host_buffer_type(device) &&
                                         !ggml_backend_buft_is_host(ggml_backend_get_default_buffer_type(compute_backend)) &&
                                         (sd_backend_is(compute_backend, "CUDA") || sd_backend_is(compute_backend, "ROCm") ||
                                          sd_backend_is(compute_backend, "Vulkan"));
            }
        }
        if (state->compute_backend != compute_backend)
            continue;

        // Both members of a merged INT8 pair must upload with the same epoch.
        const bool pair     = has_lora_int8_pair(*state);
        const auto* partner = state->lora_int8_partner;
        const bool cached   = reusable_lora_weight(*state) &&
                              (!pair || (requested.count(state->lora_int8_partner) && !partner->staged() && !partner->pin_count()));
        if (async && (cached || (!pair && state->loaded() && state->compute_backend != state->params_backend()))) {
            info.upload_params.push_back(state->tensor);
        } else if (!cached && !pair && !state->loaded()) {
            const size_t bytes   = GGML_PAD(ggml_backend_buft_get_alloc_size(cpu_type, state->tensor),
                                            ggml_backend_buft_get_alignment(cpu_type));
            const size_t scratch = std::max(scratch_bytes, file_prefetch_scratch(*state));
            if (scratch <= file_budget - host_bytes && bytes <= file_budget - host_bytes - scratch) {
                info.file_params.push_back(state->tensor);
                if (info.async_file_upload && file_prefetch_can_bind_compute(*state))
                    info.file_upload_params.push_back(state->tensor);
                host_bytes += bytes;
                scratch_bytes = scratch;
            }
        }
    }
    info.async_file_upload = !info.file_upload_params.empty();
    if (!info.upload_params.empty()) {
        const auto type      = ggml_backend_get_default_buffer_type(compute_backend);
        const auto alignment = ggml_backend_buft_get_alignment(type);
        for (const auto* tensor : info.upload_params) {
            const auto bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(type, tensor), alignment);
            info.upload_bytes += std::min(bytes, SIZE_MAX - info.upload_bytes);
        }
        if (info.upload_bytes <= std::min(MAX_RESIDENCY_BLOCK_BYTES, ggml_backend_buft_get_max_size(type)) &&
            (sd_backend_is(compute_backend, "CUDA") || sd_backend_is(compute_backend, "ROCm")))
            info.single_prefetch_buffer_type = type;
    }
    return info;
}

std::unique_ptr<ModelManager::FilePrefetch> ModelManager::prepare_file_prefetch(const WeightResidencyInfo& info) {
    if (info.file_params.empty())
        return nullptr;

    auto file = std::make_unique<FilePrefetch>();
    file->context.reset(ggml_init({info.file_params.size() * ggml_tensor_overhead(), nullptr, true}));
    if (!file->context)
        return nullptr;
    std::vector<TensorState*> states;
    std::vector<std::vector<TensorStorage>> sources;
    std::vector<sd::weights::ReadTarget> targets;
    std::map<std::tuple<ModelLoader*, ModelLoader::FileId, SDVersion>, ModelLoader> readers;
    std::set<std::string> authorized_paths;
    size_t scratch = 0;
    states.reserve(info.file_params.size());
    sources.reserve(info.file_params.size());
    targets.reserve(info.file_params.size());
    for (auto* tensor : info.file_params) {
        auto* state = store_.tensor_index().at(tensor);
        if (!state->metadata_validated && !validate_tensor(*state))
            continue;
        auto* destination = ggml_dup_tensor(file->context.get(), tensor);
        ggml_set_name(destination, tensor->name);
        auto target    = read_target(*state, destination);
        const auto key = std::make_tuple(target.loader, target.file, target.version);
        auto reader    = readers.find(key);
        if (reader == readers.end()) {
            auto snapshot = target.file ? target.loader->file_reader(target.file, target.version) : *target.loader;
            snapshot.set_n_threads(1);
            if (sd::active_file_access.callback) {
                for (const auto& dependency : snapshot.dependencies(false)) {
                    if (authorized_paths.insert(dependency.path).second)
                        sd::require_file_access(dependency.path, SD_DGL_FILE_READ_MODEL);
                }
            }
            reader = readers.emplace(key, std::move(snapshot)).first;
        }
        target.loader = &reader->second;
        target.file   = 0;
        // A whole-file mmap hint can read beyond the selected batch.
        target.use_mmap = false;
        sources.push_back(state->sources);
        target.sources = &sources.back();
        // The background reader owns its file handles and conversion scratch.
        targets.push_back(std::move(target));
        states.push_back(state);
        file->tensors.emplace(state, destination);
        scratch = std::max(scratch, file_prefetch_scratch(*state));
    }
    if (targets.empty())
        return nullptr;

    const auto backend    = states.front()->compute_backend;
    const auto device     = ggml_backend_get_device(backend);
    const auto pinned     = device ? sd_backend_dev_host_buffer_type(device) : nullptr;
    const auto cpu_type   = ggml_backend_cpu_buffer_type();
    const auto host_bytes = [&](ggml_backend_buffer_type_t type) {
        size_t bytes = 0;
        for (const auto& target : targets) {
            const size_t size = GGML_PAD(ggml_backend_buft_get_alloc_size(type, target.destination),
                                         ggml_backend_buft_get_alignment(type));
            bytes += std::min(size, SIZE_MAX - bytes);
        }
        return bytes;
    };
    size_t available         = 0;
    const auto allocate_host = [&](ggml_backend_buffer_type_t type) {
        const size_t bytes = host_bytes(type);
        if (scratch > MAX_FILE_PREFETCH_BYTES || bytes > MAX_FILE_PREFETCH_BYTES - scratch ||
            !fits_host_capacity(bytes + scratch, true, 0, available))
            return false;
        file->host.reset(ggml_backend_alloc_ctx_tensors_from_buft(file->context.get(), type));
        if (file->host)
            return true;
        // A failed multi-buffer allocation can leave bindings to freed partial allocations.
        for (const auto& target : targets) {
            target.destination->buffer = nullptr;
            target.destination->data   = nullptr;
            target.destination->extra  = nullptr;
        }
        return false;
    };
    if ((!info.async_file_upload || !pinned || !allocate_host(pinned)) && !allocate_host(cpu_type))
        return nullptr;
    file->scratch_bytes = scratch;

    std::vector<sd::weights::WeightTransfer::Copy> copies;
    if (info.async_file_upload && ggml_backend_buffer_get_type(file->host.get()) == pinned) {
        std::vector<TensorState*> upload;
        for (auto* state : states) {
            if (file_prefetch_can_bind_compute(*state))
                upload.push_back(state);
        }
        if (!upload.empty()) {
            size_t commit = 0;
#ifdef _WIN32
            if (sd_backend_is(backend, "CUDA"))
                commit = compute_backend_alloc_size(upload, true);
#endif
            if (fits_host_capacity(scratch, true, commit, available)) {
                file->transfer.queue = file_transfer_.queue_for(backend);
                if (file->transfer.queue)
                    file->device = allocate_prefetch_chunk(backend, upload);
            }
        }
        if (file->device) {
            copies.reserve(file->device->staged_tensors.size());
            for (const auto& [state, destination] : file->device->staged_tensors)
                copies.push_back({file->tensors.at(state), nullptr, destination});
        }
    }

    const bool restrict_access = sd::active_file_access.callback != nullptr;
    auto read                  = [this, job = file.get(), readers = std::move(readers), sources = std::move(sources),
                                  targets = std::move(targets), paths = std::move(authorized_paths), restrict_access,
                                  copies = std::move(copies), stats = sd::segment_transfer_stats()]() mutable {
        const sd::SegmentTransferScope transfer_scope(std::move(stats));
        // Only the execution thread calls the application policy. The worker checks those paths.
        const sd::FileAccessPolicy authorized{
            [](const char* path, sd_dgl_file_access_t access, void* data) {
                return access == SD_DGL_FILE_READ_MODEL && static_cast<const std::set<std::string>*>(data)->count(path) != 0;
            },
            &paths,
        };
        const sd::FileAccessScope access(restrict_access ? authorized : sd::FileAccessPolicy{});
        const auto start = ggml_time_us();
        if (!sd::weights::read_weights(targets, false))
            return false;
        LOG_DEBUG("model manager prefetched %.2f MiB from model files in %.2f ms (%zu tensors, %zu early uploads)",
                  ggml_backend_buffer_get_size(job->host.get()) / (1024.0 * 1024.0),
                  (ggml_time_us() - start) / 1000.0, targets.size(), copies.size());
        if (!copies.empty()) {
            std::lock_guard<std::mutex> lock(file_transfer_mutex_);
            sd::weights::WeightTransfer::submit_direct(job->transfer, copies);
        }
        return true;
    };
    file->read = std::async(std::launch::async, std::move(read));
    return file;
}

WeightPrefetchResult ModelManager::prepare_prefetch_params(
    uintptr_t owner_id,
    const WeightResidencyInfo& info,
    PrefetchBuffer* prefetch_buffer) {
    clear_prefetched_params(owner_id);
    auto block = std::make_unique<PrefetchBlock>();
    for (auto* tensor : info.upload_params) {
        auto* state            = store_.tensor_index().at(tensor);
        block->compute_backend = state->compute_backend;
        block->states.push_back(state);
        if (reusable_lora_weight(*state))
            block->merged.emplace(state, state->cached_lora());
    }
    bool submit_after_compute = false;
    if (!block->states.empty()) {
        if (!populate_prefetch_block(*block, prefetch_buffer)) {
            free_prefetch_block(*block);
            block->states.clear();
            block->merged.clear();
        } else if (sd_backend_is(block->compute_backend, "Vulkan")) {
            const auto type      = sd_backend_dev_host_buffer_type(ggml_backend_get_device(block->compute_backend));
            submit_after_compute = std::any_of(block->states.begin(), block->states.end(), [&](const auto* state) {
                return sd::weights::WeightTransfer::needs_vulkan_staging(*prefetch_source(*block, *state), type);
            });
        }
    }
    try {
        block->file = prepare_file_prefetch(info);
    } catch (const std::exception& error) {
        LOG_DEBUG("model manager skipped file prefetch: %s", error.what());
    }
    if (block->file) {
        for (const auto& [state, _] : block->file->tensors)
            block->states.push_back(state);
    }
    if (block->states.empty())
        return WeightPrefetchResult::Unsupported;
    prefetch_blocks_[owner_id] = std::move(block);
    return submit_after_compute ? WeightPrefetchResult::ScheduledAfterCompute : WeightPrefetchResult::Scheduled;
}

bool ModelManager::wait_file_prefetch(FilePrefetch& file) {
    const auto start = ggml_time_us();
    try {
        file.ready = file.read.get();
    } catch (const std::exception& error) {
        LOG_DEBUG("model manager file prefetch failed: %s", error.what());
    }
    sd::weights::WeightTransfer::wait(file.transfer);
    file.scratch_bytes = 0;
    LOG_DEBUG("model manager waited %.2f ms for file prefetch", (ggml_time_us() - start) / 1000.0);
    return file.ready;
}

void ModelManager::activate_prefetched_params(uintptr_t owner_id) {
    auto existing = prefetch_blocks_.find(owner_id);
    if (existing == prefetch_blocks_.end())
        return;
    submit_prefetched_params(owner_id);
    auto& block = *existing->second;
    sd::weights::WeightTransfer::wait(block.transfer);

    const uint64_t use_epoch = ++residency_epoch_;
    const auto can_bind      = [&](const ComputeStagingBlock& staging, bool from_file) {
        return std::all_of(staging.staged_tensors.begin(), staging.staged_tensors.end(), [&](const auto& pair) {
            const auto* state = pair.first;
            if (state->staged() || state->pin_count() || !state->tensor)
                return false;
            if (from_file)
                return !state->loaded() && file_prefetch_can_bind_compute(*state);
            if (const auto merged = block.merged.find(state); merged != block.merged.end())
                return reusable_lora_weight(*state) == merged->second.get();
            const auto source = block.source_epochs.find(state);
            return source != block.source_epochs.end() && state->loaded() && source->second == state->storage_epoch();
        });
    };
    const auto bind = [&](std::unique_ptr<ComputeStagingBlock>& staging, bool from_file) {
        std::vector<uint64_t> epochs;
        epochs.reserve(staging->staged_tensors.size());
        for (auto& [state, tensor] : staging->staged_tensors) {
            auto epoch = UINT64_MAX;
            if (!from_file) {
                const auto merged = block.merged.find(state);
                epoch             = merged != block.merged.end() ? merged->second->lora_epoch : state->storage_epoch();
            }
            epochs.push_back(epoch);
            std::swap(state->tensor->buffer, tensor->buffer);
            std::swap(state->tensor->data, tensor->data);
            std::swap(state->tensor->extra, tensor->extra);
            state->last_use_epoch = use_epoch;
        }
        store_.add_compute(std::move(staging), epochs);
    };
    // Validate the RAM batch together so an INT8 weight and its scale activate together.
    const bool all_ram_current = std::all_of(block.staging_blocks.begin(), block.staging_blocks.end(), [&](const auto& staging) {
        return can_bind(*staging, false);
    });
    for (auto& staging : block.staging_blocks) {
        if (all_ram_current)
            bind(staging, false);
        else
            free_prefetch_staging(*staging);
    }
    block.staging_blocks.clear();
    block.merged.clear();
    block.source_epochs.clear();
    block.states.clear();

    if (block.file) {
        if (!wait_file_prefetch(*block.file)) {
            block.file.reset();
        } else {
            if (block.file->device) {
                if (can_bind(*block.file->device, true)) {
                    for (const auto& [state, _] : block.file->device->staged_tensors)
                        block.file->tensors.erase(state);
                    bind(block.file->device, true);
                } else {
                    free_prefetch_staging(*block.file->device);
                    block.file->device.reset();
                }
            }
            if (block.file->tensors.empty())
                block.file.reset();
            else
                for (const auto& [state, _] : block.file->tensors)
                    block.states.push_back(state);
        }
    }
    if (!block.file)
        prefetch_blocks_.erase(existing);
}

const ggml_tensor* ModelManager::prefetched_file_tensor(uintptr_t owner, TensorState& state) const {
    if (!owner)
        return nullptr;
    const auto block = prefetch_blocks_.find(owner);
    if (block == prefetch_blocks_.end() || !block->second->file || !block->second->file->ready)
        return nullptr;
    const auto& tensors = block->second->file->tensors;
    const auto source   = tensors.find(&state);
    return source == tensors.end() ? nullptr : source->second;
}

bool ModelManager::fits_host_capacity_after_prefetch_reclaim(size_t pending, bool weight_allocation, size_t pending_device_commit, size_t& available) {
    if (fits_host_capacity(pending, weight_allocation, pending_device_commit, available))
        return true;

    // Activation has joined these readers and transferred any ready device copies to the store.
    // Remaining host data is speculative and may yield to normal weight preparation.
    for (auto it = prefetch_blocks_.begin(); it != prefetch_blocks_.end();) {
        const auto& file = it->second->file;
        if (!file || !file->ready) {
            ++it;
            continue;
        }
        free_prefetch_block(*it->second);
        it = prefetch_blocks_.erase(it);
        if (fits_host_capacity(pending, weight_allocation, pending_device_commit, available))
            return true;
    }
    return false;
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
    file_transfer_.release();
}

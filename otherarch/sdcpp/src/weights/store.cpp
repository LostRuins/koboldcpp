#include "weights/store.h"

#include <algorithm>

#include <unordered_map>

#include "core/ggml_extend_backend.h"
#include "core/util.h"

namespace sd::weights {

    // Every change to a copy binding, block membership, lease, merged version or file source is made
    // here, so bindings and block membership stay consistent.

    TensorState* WeightStore::add_state(std::unique_ptr<TensorState> state) {
        auto* added                             = state.get();
        tensor_states_by_tensor_[added->tensor] = added;
        tensor_states_.push_back(std::move(state));
        return added;
    }

    void WeightStore::remove_states(const std::unordered_set<TensorState*>& states) {
        for (auto it = tensor_states_by_tensor_.begin(); it != tensor_states_by_tensor_.end();) {
            if (states.count(it->second) != 0)
                it = tensor_states_by_tensor_.erase(it);
            else
                ++it;
        }
        tensor_states_.erase(std::remove_if(tensor_states_.begin(), tensor_states_.end(),
                                            [&](const auto& state) { return states.count(state.get()) != 0; }),
                             tensor_states_.end());
    }

    ParamsStorageBlock* WeightStore::add_storage(std::unique_ptr<ParamsStorageBlock> block) {
        auto* added = block.get();
        params_storage_blocks_.push_back(std::move(block));
        return added;
    }

    void WeightStore::adopt_storage(ggml_backend_buffer_t buffer, const LoadedTensors& tensors, HostPin* pin) {
        auto storage = std::make_unique<ParamsStorageBlock>();
        storage->states.reserve(tensors.size());
        for (const auto& [state, _] : tensors)
            storage->states.push_back(state);
        auto* block = add_storage(std::move(storage));
        block->buffer = buffer;
        if (pin)
            block->pin = std::move(*pin);
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (const auto& [state, source] : tensors) {
            state->tensor->buffer = source->buffer;
            state->tensor->data = source->data;
            state->tensor->extra = source->extra;
        }
        bind_loaded(*block);
    }

    void WeightStore::bind_loaded(const std::vector<TensorState*>& states) {
        std::unordered_map<const TensorState*, ParamsStorageBlock*> blocks;
        for (const auto& block : params_storage_blocks_) {
            for (auto* state : block->states)
                blocks.emplace(state, block.get());
        }
        for (auto* state : states) {
            if (state == nullptr)
                continue;
            const auto found = blocks.find(state);
            state->bind_storage(found != blocks.end() && !state->tensor->view_src ? found->second : &view_storage_);
        }
        check_residency();
    }

    void WeightStore::bind_loaded(ParamsStorageBlock& block) {
        for (auto* state : block.states)
            state->bind_storage(&block);
        check_residency();
    }

    void WeightStore::share(TensorState& state, ParamsStorageBlock& block, const ggml_tensor& data, ggml_backend_t location) {
        block.states.push_back(&state);
        block.shared         = true;
        state.tensor->buffer = data.buffer;
        state.tensor->data   = data.data;
        state.tensor->extra  = data.extra;
        state.bind_storage(&block);
        state.read_from_file(false);
        state.move_to(location);
    }

    void HostPin::wait_upload() {
        if (upload) {
            ggml_backend_event_synchronize(upload.get());
            upload.reset();
            upload_queue = nullptr;
        }
    }

    void ParamsStorageBlock::wait_for_readers() {
        pin.wait_upload();
        if (auto event = last_use.lock())
            ggml_backend_event_synchronize(event.get());
        last_use.reset();
    }

    void WeightStore::replace_storage_buffer(ParamsStorageBlock& block, ggml_backend_buffer_t buffer, ggml_backend_t location) {
        block.wait_for_readers();
        for (auto* state : block.states)
            state->move_to(location);
        block.pin = {};
        ggml_backend_buffer_free(block.buffer);
        block.buffer = buffer;
    }

    void WeightStore::release_storage(ParamsStorageBlock* block, bool use_model_file) {
        free_params_storage_block(*block, use_model_file);
        erase_params_storage_block(block);
    }

    void WeightStore::commit_compute(std::unique_ptr<ComputeStagingBlock>&& block,
                                     const std::vector<uint64_t>& epochs,
                                     uint64_t use_epoch) {
        auto* added = block.get();
        compute_staging_blocks_.push_back(std::move(block));
        for (size_t i = 0; i < added->staged_tensors.size(); ++i) {
            auto& [state, tensor] = added->staged_tensors[i];
            std::swap(state->tensor->buffer, tensor->buffer);
            std::swap(state->tensor->data, tensor->data);
            std::swap(state->tensor->extra, tensor->extra);
            if (use_epoch != 0)
                state->last_use_epoch = use_epoch;
            state->bind_compute(added, epochs[i]);
        }
    }

    ggml_backend_buffer_t WeightStore::release_compute(ComputeStagingBlock* block, bool keep_buffer) {
        ggml_backend_buffer_t kept = nullptr;
        if (keep_buffer) {
            kept          = block->buffer;
            block->buffer = nullptr;
        }
        free_compute_staging_block(*block);
        compute_staging_blocks_.erase(std::find_if(compute_staging_blocks_.begin(), compute_staging_blocks_.end(),
                                                   [&](const auto& item) { return item.get() == block; }));
        return kept;
    }

    void WeightStore::release_all() {
        for (auto& state : tensor_states_) {
            state->clear_leases();
            state->reset_merges();
        }
        release_compute_staging_blocks(true);
        release_params_storage_blocks(true);
    }

    void WeightStore::free_compute_staging_block(ComputeStagingBlock& block) {
        if (auto event = block.last_use.lock())
            ggml_backend_event_synchronize(event.get());
        else if (block.upload)
            ggml_backend_event_synchronize(block.upload.get());
        for (auto& staged_tensor : block.staged_tensors) {
            TensorState* state          = staged_tensor.first;
            ggml_tensor* staging_tensor = staged_tensor.second;
            if (state == nullptr || state->tensor == nullptr || staging_tensor == nullptr) {
                continue;
            }
            ggml_tensor* managed_tensor = state->tensor;
            managed_tensor->buffer      = staging_tensor->buffer;
            managed_tensor->data        = staging_tensor->data;
            managed_tensor->extra       = staging_tensor->extra;
            staging_tensor->buffer      = nullptr;
            staging_tensor->data        = nullptr;
            staging_tensor->extra       = nullptr;

            state->unbind_compute();
            if (!state->loaded()) {
                if (!separate_merge_(*state)) {
                    state->read_from_file(false);
                }
                reset_location(*state);
            }
        }

        if (block.buffer != nullptr) {
            ggml_backend_buffer_free(block.buffer);
            block.buffer = nullptr;
        }
        if (block.staging_ctx != nullptr) {
            ggml_free(block.staging_ctx);
            block.staging_ctx = nullptr;
        }
        block.staged_tensors.clear();
    }

    void WeightStore::release_compute_staging_blocks(bool force,
                                                     const std::unordered_set<TensorState*>* target_states) {
        struct ReleaseStats {
            size_t bytes   = 0;
            size_t tensors = 0;
            size_t blocks  = 0;
        };
        std::map<ggml_backend_t, ReleaseStats> released;
        for (auto it = compute_staging_blocks_.begin(); it != compute_staging_blocks_.end();) {
            ComputeStagingBlock* block = it->get();
            bool can_release           = force;
            if (!can_release) {
                can_release = std::all_of(block->staged_tensors.begin(),
                                          block->staged_tensors.end(),
                                          [target_states](const std::pair<TensorState*, ggml_tensor*>& pair) {
                                              TensorState* state = pair.first;
                                              if (state == nullptr) {
                                                  return true;
                                              }
                                              if (target_states != nullptr &&
                                                  target_states->find(state) == target_states->end()) {
                                                  return false;
                                              }
                                              return state->pin_count() == 0;
                                          });
            }

            if (can_release) {
                if (block->buffer != nullptr) {
                    auto& stats = released[block->compute_backend];
                    stats.bytes += ggml_backend_buffer_get_size(block->buffer);
                    stats.tensors += block->staged_tensors.size();
                    ++stats.blocks;
                }
                free_compute_staging_block(*block);
                it = compute_staging_blocks_.erase(it);
            } else {
                ++it;
            }
        }
        for (const auto& entry : released) {
            LOG_DEBUG("weight store released compute params (%6.2f MB, %zu tensors, %zu blocks) from %s",
                      entry.second.bytes / (1024.f * 1024.f),
                      entry.second.tensors, entry.second.blocks,
                      entry.first != nullptr ? ggml_backend_name(entry.first) : "unknown");
        }
    }

    void WeightStore::free_params_storage_block(ParamsStorageBlock& block, bool use_model_file) {
        block.wait_for_readers();
        use_model_file = use_model_file || below_home(block);
        if (use_model_file) {
            // The active compute copy can outlive its host source. Clear the saved binding
            // so eviction of that copy leaves the tensor unloaded.
            for (const auto& staging : compute_staging_blocks_) {
                for (const auto& [_, original] : staging->staged_tensors) {
                    if (original && original->buffer == block.buffer) {
                        original->buffer = nullptr;
                        original->data   = nullptr;
                        original->extra  = nullptr;
                    }
                }
            }
        }
        if (block.buffer != nullptr) {
            LOG_DEBUG("free params buffer: %.2f MB(%s), %zu tensors on %s",
                      ggml_backend_buffer_get_size(block.buffer) / (1024.0 * 1024.0),
                      ggml_backend_buffer_is_host(block.buffer) ? "RAM" : "VRAM",
                      block.states.size(), ggml_backend_buffer_name(block.buffer));
            block.pin = {};
            ggml_backend_buffer_free(block.buffer);
            block.buffer = nullptr;
        }
        block.mmap_tensor_stores.clear();

        for (TensorState* state : block.states) {
            if (state == nullptr || state->tensor == nullptr) {
                continue;
            }
            state->unbind_storage();
            // Shared LoRA sources stay out of device memory; their compute copies read the model file.
            const bool file_source = use_model_file && (state->staged() || separate_merge_(*state));
            state->read_from_file(file_source);
            if (use_model_file && state->staged()) {
                continue;
            }
            state->tensor->buffer = nullptr;
            state->tensor->data   = nullptr;
            state->tensor->extra  = nullptr;

            state->reset_merges();
            reset_location(*state);
        }
        block.states.clear();
    }

    void WeightStore::release_params_storage_blocks(bool force,
                                                    const std::unordered_set<TensorState*>* target_states) {
        for (auto it = params_storage_blocks_.begin(); it != params_storage_blocks_.end();) {
            ParamsStorageBlock* block = it->get();
            bool can_release          = force;
            if (!can_release) {
                can_release = std::all_of(block->states.begin(),
                                          block->states.end(),
                                          [target_states](TensorState* state) {
                                              if (state == nullptr) {
                                                  return true;
                                              }
                                              if (target_states != nullptr &&
                                                  target_states->find(state) == target_states->end()) {
                                                  return false;
                                              }
                                              return state->pin_count() == 0 &&
                                                     !state->staged();
                                          });
            }

            if (can_release) {
                free_params_storage_block(*block);
                it = params_storage_blocks_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void WeightStore::erase_params_storage_block(ParamsStorageBlock* block) {
        auto it = std::find_if(params_storage_blocks_.begin(),
                               params_storage_blocks_.end(),
                               [block](const std::unique_ptr<ParamsStorageBlock>& item) {
                                   return item.get() == block;
                               });
        if (it != params_storage_blocks_.end()) {
            params_storage_blocks_.erase(it);
        }
    }

    ParamsStorageBlock* WeightStore::storage_block_for(const TensorState& state) {
        // A view's data lives in its base weight's allocation.
        if (state.tensor && state.tensor->view_src)
            return &view_storage_;
        for (const auto& block : params_storage_blocks_) {
            if (std::find(block->states.begin(), block->states.end(), &state) != block->states.end())
                return block.get();
        }
        return &view_storage_;
    }

    void WeightStore::check_residency() const {
#ifndef NDEBUG
        for (const auto& block : params_storage_blocks_) {
            for (auto* state : block->states)
                GGML_ASSERT(!state->loaded() || state->storage_copy() == block.get() || state->storage_copy() == &view_storage_);
        }
        for (const auto& block : compute_staging_blocks_) {
            for (const auto& entry : block->staged_tensors)
                GGML_ASSERT(!entry.first || entry.first->compute_copy() == block.get());
        }
        for (const auto& state : tensor_states_) {
            if (state->loaded() && state->storage_copy() != &view_storage_) {
                const auto* copy = state->storage_copy();
                GGML_ASSERT(std::any_of(params_storage_blocks_.begin(), params_storage_blocks_.end(), [&](const auto& block) {
                    return block.get() == copy && std::find(block->states.begin(), block->states.end(), state.get()) != block->states.end();
                }));
            }
            if (state->staged()) {
                const auto* copy = state->compute_copy();
                GGML_ASSERT(std::any_of(compute_staging_blocks_.begin(), compute_staging_blocks_.end(),
                                        [&](const auto& block) { return block.get() == copy; }));
            }
        }
#endif
    }

    bool WeightStore::discard_lora_staging(const std::unordered_set<TensorState*>& states) {
        auto release = states;
        for (const auto& block : compute_staging_blocks_) {
            if (std::none_of(block->staged_tensors.begin(), block->staged_tensors.end(),
                             [&](const auto& entry) { return states.count(entry.first) != 0; })) {
                continue;
            }
            for (const auto& [state, _] : block->staged_tensors) {
                if (state->pin_count() != 0) {
                    return false;
                }
                release.insert(state);
            }
        }
        release_compute_staging_blocks(false, &release);
        return true;
    }

    void WeightStore::detach_shared_weight(TensorState& state) {
        // Only an idle copy shared with siblings detaches; the caller decides the weight shares at all.
        if (!state.loaded() || state.staged() || state.pin_count() != 0)
            return;
        for (auto& block : params_storage_blocks_) {
            if (!block->shared || block->states.size() < 2)
                continue;
            auto found = std::find(block->states.begin(), block->states.end(), &state);
            if (found == block->states.end())
                continue;
            block->states.erase(found);
            state.tensor->buffer = nullptr;
            state.tensor->data   = nullptr;
            state.tensor->extra  = nullptr;
            state.unbind_storage();
            state.read_from_file(false);
            state.reset_merges();
            reset_location(state);
            return;
        }
    }

    void WeightStore::leave_shared_blocks(const std::unordered_set<TensorState*>& states) {
        for (auto& block : params_storage_blocks_) {
            if (!block->shared)
                continue;
            auto& members = block->states;
            members.erase(std::remove_if(members.begin(), members.end(),
                                         [&](TensorState* state) {
                                             if (states.count(state) == 0)
                                                 return false;
                                             if (state->storage_copy() == block.get())
                                                 state->unbind_storage();
                                             return true;
                                         }),
                          members.end());
        }
    }

    ggml_backend_t home_backend(const TensorState& state) {
        return state.residency_mode == ResidencyMode::Disk || !state.preferred_backend ? state.compute_backend : state.preferred_backend;
    }

    bool below_home(const ParamsStorageBlock& block) {
        if (!block.buffer || block.states.empty())
            return false;
        const auto home = home_backend(*block.states.front());
        if (!home)
            return false;
        if (ggml_backend_buffer_is_host(block.buffer))
            return !sd_backend_is_cpu(home);
        return ggml_backend_buft_get_device(ggml_backend_buffer_get_type(block.buffer)) != ggml_backend_get_device(home);
    }
}  // namespace sd::weights

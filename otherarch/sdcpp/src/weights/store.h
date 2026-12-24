#ifndef __SD_WEIGHTS_STORE_H__
#define __SD_WEIGHTS_STORE_H__

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/ggml_extend_backend.h"
#include "ggml-backend.h"
#include "model_component.h"
#include "model_loader.h"
#include "weights/resource.h"

namespace sd::weights {
    enum class ResidencyMode {
        Disk,
        ParamBackend,
    };

    enum class ParamSource {
        Backend,
        // The compute copy is read from the model file instead of a params copy.
        ModelFile,
    };

    struct HostPin {
        std::unique_ptr<SDHostRegistration> registration;
        uint64_t attempt = 0;
        ggml_backend_t upload_queue = nullptr;
        std::shared_ptr<ggml_backend_event> upload;
        void wait_upload();

        bool registered_for(ggml_backend_t backend) const {
            return registration && registration->registered_for(backend);
        }
    };

    struct CachedLoraWeight {
        ggml_tensor tensor;
        ggml_backend_t compute_backend;
        uint64_t lora_epoch;
        HostPin* pin = nullptr;
    };

    struct ParamsStorageBlock;
    struct ComputeStagingBlock;
    class WeightStore;
    struct TensorState;

    // Disk residency keeps no copy above the model file, so its weights load on the compute device.
    ggml_backend_t home_backend(const TensorState& state);
    // The block holds copies below their params location, e.g. after leaving the device.
    bool below_home(const ParamsStorageBlock& block);

    struct TensorState {
        // The model resource that registered the weight.
        Resource* resource = nullptr;
        std::string name;
        ggml_tensor* tensor      = nullptr;
        ModelComponent component = ModelComponent::Count;
        std::vector<TensorStorage> sources;
        ModelLoader::FileId source_file = 0;
        SDVersion source_version        = VERSION_COUNT;

        // Configured residency preference. Automatic residency only reads it.
        ResidencyMode residency_mode     = ResidencyMode::ParamBackend;
        ggml_backend_t preferred_backend = nullptr;

        ggml_backend_t compute_backend               = nullptr;
        ggml_backend_buffer_type_t split_buffer_type = nullptr;
        bool params_follow_compute_backend           = false;
        bool metadata_validated                      = false;
        enum ggml_op usage_op                        = GGML_OP_NONE;
        TensorState* lora_int8_partner               = nullptr;
        bool is_int8_weight                          = false;
        uint64_t last_use_epoch                      = 0;

    private:
        // Residency is this weight's copies. Only the transitions below change it.
        ParamsStorageBlock* storage_copy_  = nullptr;
        ComputeStagingBlock* compute_copy_ = nullptr;
        uint64_t storage_epoch_            = UINT64_MAX;
        uint64_t compute_epoch_            = UINT64_MAX;
        ParamSource param_source_          = ParamSource::Backend;
        ggml_backend_t params_backend_     = nullptr;
        int pin_count_                     = 0;
        std::shared_ptr<const CachedLoraWeight> cached_lora_;

    public:
        bool loaded() const { return storage_copy_ != nullptr; }
        bool staged() const { return compute_copy_ != nullptr; }
        const ParamsStorageBlock* storage_copy() const { return storage_copy_; }
        HostPin* host_pin(const CachedLoraWeight* merged = nullptr) const;
        const ComputeStagingBlock* compute_copy() const { return compute_copy_; }
        // LoRA epoch of the copy the graph reads; UINT64_MAX means no merge.
        uint64_t applied_epoch() const { return compute_copy_ ? compute_epoch_ : storage_epoch_; }
        uint64_t storage_epoch() const { return storage_epoch_; }
        ParamSource param_source() const { return param_source_; }
        // Location of the params copy, or where the next load goes while there is none.
        ggml_backend_t params_backend() const { return params_backend_; }
        int pin_count() const { return pin_count_; }
        const std::shared_ptr<const CachedLoraWeight>& cached_lora() const { return cached_lora_; }

    private:
        // Only the store changes residency, so bindings and block membership stay consistent.
        friend class WeightStore;
        // The storage copy holds the original, or a merge applied to it in place.
        void bind_storage(ParamsStorageBlock* block) { storage_copy_ = block; }
        void unbind_storage() {
            storage_copy_  = nullptr;
            storage_epoch_ = UINT64_MAX;
        }
        // A compute copy starts as a copy of its source, with that source's merge.
        void bind_compute(ComputeStagingBlock* block, uint64_t epoch) {
            compute_copy_  = block;
            compute_epoch_ = epoch;
        }
        void unbind_compute() {
            compute_copy_  = nullptr;
            compute_epoch_ = UINT64_MAX;
        }
        // Records a merge into the copy the graph reads.
        void mark_merged(uint64_t epoch) { (compute_copy_ ? compute_epoch_ : storage_epoch_) = epoch; }
        void reset_merges() { storage_epoch_ = compute_epoch_ = UINT64_MAX; }
        void read_from_file(bool file) { param_source_ = file ? ParamSource::ModelFile : ParamSource::Backend; }
        void move_to(ggml_backend_t backend) { params_backend_ = backend; }
        void lease() { ++pin_count_; }
        void release_lease() {
            if (pin_count_ > 0)
                --pin_count_;
        }
        void clear_leases() { pin_count_ = 0; }
        void cache_merged(std::shared_ptr<const CachedLoraWeight> cached) { cached_lora_ = std::move(cached); }
        void drop_merged_cache() { cached_lora_.reset(); }
    };

    struct ParamsStorageBlock {
        ggml_backend_buffer_t buffer = nullptr;
        std::vector<MmapTensorStore> mmap_tensor_stores;
        std::vector<TensorState*> states;
        bool shared = false;
        HostPin pin;
        mutable std::weak_ptr<ggml_backend_event> last_use;
        void wait_for_readers();
    };

    inline HostPin* TensorState::host_pin(const CachedLoraWeight* merged) const {
        return merged ? merged->pin : storage_copy_ && storage_copy_->buffer ? &storage_copy_->pin : nullptr;
    }

    struct ComputeStagingBlock {
        ggml_backend_t compute_backend = nullptr;
        ggml_backend_buffer_t buffer   = nullptr;
        ggml_context* staging_ctx      = nullptr;
        std::vector<std::pair<TensorState*, ggml_tensor*>> staged_tensors;
        std::shared_ptr<ggml_backend_event> upload;
        mutable std::weak_ptr<ggml_backend_event> last_use;
    };

    using LoadedTensors = std::vector<std::pair<TensorState*, ggml_tensor*>>;

    // Owns the weights' index and copies. Every change to a copy binding, block membership, lease,
    // merged version or file source goes through it.
    class WeightStore {
    public:
        // Whether a weight's merged LoRA version lives in a separate compute copy. It depends on the
        // resource's LoRA configuration, which only the owner knows.
        using SeparateMerge = bool (*)(const TensorState& state);
        explicit WeightStore(SeparateMerge separate_merge)
            : separate_merge_(separate_merge) {}

        const std::vector<std::unique_ptr<TensorState>>& tensor_states() const { return tensor_states_; }
        const std::map<const ggml_tensor*, TensorState*>& tensor_index() const { return tensor_states_by_tensor_; }
        const std::vector<std::unique_ptr<ParamsStorageBlock>>& storage_blocks() const { return params_storage_blocks_; }
        const std::vector<std::unique_ptr<ComputeStagingBlock>>& compute_blocks() const { return compute_staging_blocks_; }
        // Marker storage of weights whose data lives in another allocation, such as views.
        const ParamsStorageBlock* view_storage() const { return &view_storage_; }

        TensorState* add_state(std::unique_ptr<TensorState> state);
        void remove_states(const std::unordered_set<TensorState*>& states);

        // A block joins residency when added; its weights bind once their data is loaded.
        ParamsStorageBlock* add_storage(std::unique_ptr<ParamsStorageBlock> block);
        void adopt_storage(ggml_backend_buffer_t buffer, const LoadedTensors& tensors, HostPin* pin = nullptr);
        void bind_loaded(const std::vector<TensorState*>& states);
        void bind_loaded(ParamsStorageBlock& block);
        // Binds a sibling to an existing copy of the same weight.
        void share(TensorState& state, ParamsStorageBlock& block, const ggml_tensor& data, ggml_backend_t location);
        void detach_shared_weight(TensorState& state);
        // Unregistration: the weights leave shared blocks, whose storage stays for the other members.
        void leave_shared_blocks(const std::unordered_set<TensorState*>& states);
        // A demoted copy: the block now holds the weights at location.
        void replace_storage_buffer(ParamsStorageBlock& block, ggml_backend_buffer_t buffer, ggml_backend_t location);
        void free_params_storage_block(ParamsStorageBlock& block, bool use_model_file = false);
        void erase_params_storage_block(ParamsStorageBlock* block);
        void release_storage(ParamsStorageBlock* block, bool use_model_file);
        void release_params_storage_blocks(bool force                                            = false,
                                           const std::unordered_set<TensorState*>* target_states = nullptr);

        // Publishes each staged weight with the merged version its copy holds.
        void commit_compute(std::unique_ptr<ComputeStagingBlock>&& block, const std::vector<uint64_t>& epochs, uint64_t use_epoch = 0);
        uint64_t next_use_epoch() { return ++use_epoch_; }
        void free_compute_staging_block(ComputeStagingBlock& block);
        // Frees and removes the block; keep_buffer hands its allocation to the caller instead.
        ggml_backend_buffer_t release_compute(ComputeStagingBlock* block, bool keep_buffer = false);
        void release_compute_staging_blocks(bool force                                            = false,
                                            const std::unordered_set<TensorState*>* target_states = nullptr);
        bool discard_lora_staging(const std::unordered_set<TensorState*>& states);
        void release_all();

        ParamsStorageBlock* storage_block_for(const TensorState& state);
        void check_residency() const;

        static void reset_location(TensorState& state) { state.move_to(home_backend(state)); }
        static void move_to(TensorState& state, ggml_backend_t backend) { state.move_to(backend); }
        static void read_from_file(TensorState& state, bool file) { state.read_from_file(file); }
        static void mark_merged(TensorState& state, uint64_t epoch) { state.mark_merged(epoch); }
        static void reset_merges(TensorState& state) { state.reset_merges(); }
        static void cache_merged(TensorState& state, std::shared_ptr<const CachedLoraWeight> cached) { state.cache_merged(std::move(cached)); }
        static void drop_merged_cache(TensorState& state) { state.drop_merged_cache(); }
        static void lease(TensorState& state) { state.lease(); }
        static void release_lease(TensorState& state) { state.release_lease(); }
        // Unregistration keeps the tensor; its data and every copy are gone.
        static void forget(TensorState& state) {
            state.unbind_storage();
            state.read_from_file(false);
            state.reset_merges();
            state.drop_merged_cache();
            reset_location(state);
        }

    private:
        uint64_t use_epoch_ = 0;
        SeparateMerge separate_merge_;
        std::vector<std::unique_ptr<TensorState>> tensor_states_;
        std::map<const ggml_tensor*, TensorState*> tensor_states_by_tensor_;
        std::vector<std::unique_ptr<ParamsStorageBlock>> params_storage_blocks_;
        ParamsStorageBlock view_storage_;
        std::vector<std::unique_ptr<ComputeStagingBlock>> compute_staging_blocks_;
    };

}

#endif  // __SD_WEIGHTS_STORE_H__

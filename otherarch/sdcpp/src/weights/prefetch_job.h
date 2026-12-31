#ifndef __SD_WEIGHTS_PREFETCH_JOB_H__
#define __SD_WEIGHTS_PREFETCH_JOB_H__

#include <functional>
#include <list>

#include "weights/file_read_queue.h"
#include "weights/prefetch_reservations.h"
#include "weights/store.h"
#include "weights/weight_reader.h"
#include "weights/weight_transfer.h"

struct DeviceMemoryRequest;
struct PrefetchBuffer;

namespace sd::weights {
    struct StagedBuffer;

    constexpr size_t MAX_WEIGHT_BLOCK_BYTES = 1024ULL * 1024ULL * 1024ULL;
    constexpr size_t HOST_WEIGHT_BLOCK_BYTES = 512ULL * 1024 * 1024;

    enum class UploadPhase { BeforeCompute, AfterCompute };
    // How a prefetched copy becomes a residency copy once its segment runs.
    enum class PrefetchPublication { ReadAheadOnly, ComputeCopy, HostStorage, DeviceStorage };
    enum class PrefetchSource { Resident, File };

    struct PrefetchPlan {
        struct Entry {
            TensorState* state;
            PrefetchSource source;
            bool early_upload = false;
            PrefetchPublication publication = PrefetchPublication::ReadAheadOnly;
            ThreadedRead read;
            ggml_backend_buffer_type_t host_type = nullptr;
            std::weak_ptr<const CachedLoraWeight> merged;
        };
        std::vector<Entry> entries;
        PrefetchPublication file_publication = PrefetchPublication::ReadAheadOnly;
        size_t file_scratch = 0;
        bool reclaim_host = false;
        bool stream_file = false;
        ggml_backend_buffer_type_t reusable_type = nullptr;
        size_t reusable_bytes = 0;
    };

    struct PrefetchCandidate {
        PrefetchPlan::Entry entry;
        size_t host_bytes = 0;
        // Conversion scratch of one reader thread.
        size_t scratch = 0;
        // File tensors read for the weight; each can occupy its own reader thread.
        size_t reads = 1;
    };

    PrefetchPlan plan_prefetch_batch(const std::vector<PrefetchCandidate>& candidates, size_t file_budget,
                                     size_t payload_limit = SIZE_MAX);

    struct PrefetchExpectation {
        PrefetchSource source;
        PrefetchPublication publication = PrefetchPublication::ComputeCopy;
        uint64_t epoch = UINT64_MAX;
        const CachedLoraWeight* merged = nullptr;
    };

    struct DeviceAdmission {
        const DeviceMemoryRequest& request;
        const std::vector<ggml_tensor*>& tensors;
        const std::vector<ggml_tensor*>& protected_params;
        const std::vector<std::vector<ggml_tensor*>>& eviction_order;
        bool file_upload = false;
    };

    class PrefetchPolicy {
    public:
        virtual ~PrefetchPolicy() = default;
        virtual PrefetchPlan plan_prefetch(const std::vector<ggml_tensor*>& tensors, bool files_only) const = 0;
        virtual bool admit_host(size_t bytes, size_t device_commit, const std::vector<TensorState*>* protected_states = nullptr) = 0;
        virtual bool admit_device(const DeviceAdmission& device) = 0;
        virtual bool retain_file_storage(size_t bytes) const = 0;
        virtual void pin_host(const TensorState& state, ggml_backend_buffer_t buffer, HostPin& pin) = 0;
        virtual bool still_current(const TensorState& state, const PrefetchExpectation& expected) const = 0;
    };

    struct ModelReadPlan {
        size_t remaining;
        // Share detached loaders so planning each batch doesn't copy the entire tensor catalog again.
        DetachedReaders readers;
        size_t queued = 0;
    };

    struct PrefetchHostBuffer {
        PrefetchReservations::Reservation memory;
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
        HostPin pin;

        size_t bytes() const { return buffer ? ggml_backend_buffer_get_size(buffer.get()) : 0; }
    };

    using PrefetchHostPool = std::list<PrefetchHostBuffer>;

    struct PrefetchResources {
        PrefetchReservations& reservations;
        WeightTransfer& transfers;
        WeightTransfer& file_transfers;
        FileReadQueue& reader;
        ModelReadPlan* model = nullptr;
        PrefetchHostPool* pool = nullptr;
    };

    // After enqueue, the reader releases reading_memory and submits File groups under upload_mutex_, reading only File entries.
    // Change the structure of entries_ or uploads_ under upload_mutex_ or after the read ticket has completed or been reset.
    // The execution thread updates Resident entries' expected epochs while the reader looks up disjoint File entries.
    class PrefetchJob {
    public:
        PrefetchJob();
        ~PrefetchJob();
        void read_ahead(PrefetchPolicy& policy, PrefetchResources resources, const PrefetchPlan& plan);
        std::vector<ggml_tensor*> file_uploads(const PrefetchPolicy& policy, PrefetchBuffer* reuse) const;
        void prepare_uploads(PrefetchPolicy& policy, PrefetchResources resources, const PrefetchPlan& plan, PrefetchBuffer& buffer, bool upload_file);
        void defer_release(PrefetchReservations& reservations, ggml_backend_t backend, PrefetchBuffer& buffer);
        bool has_uploads() const { return !uploads_.empty(); }
        bool submit(WeightTransfer& uploader, UploadPhase phase);
        void commit(WeightStore& store, const PrefetchPolicy& policy, uint64_t epoch, ggml_backend_t consumer = nullptr);
        bool promote_host(WeightStore& store, const PrefetchPolicy& policy);
        bool revoke_device(ggml_backend_t backend);
        void drop_host();
        bool drop_host_staging();

        bool empty() const { return entries_.empty() && !deferred_release_; }
        bool streams_file() const;
        bool has_file() const { return host_ != nullptr; }
        bool has_completed_host_read() const;
        bool has_queued_host_read() const;
        bool release_model_read(bool wait);
        size_t ready_model_bytes() const;
        bool consumed() const;
        bool has_host_staging() const;
        bool has_device(ggml_backend_t backend) const;
        // Device buffers revoke_device() releases, and how many device copies of each weight they hold.
        size_t device_staging(ggml_backend_t backend, std::map<const TensorState*, size_t>& copies) const;
        const ggml_tensor* host_copy(const TensorState& state) const;
        bool contains(TensorState* state) const { return entries_.count(state) != 0; }
        bool references(const std::function<bool(TensorState*)>& matches) const;
        void collect_protected(std::unordered_set<TensorState*>& states) const;

    private:
        struct HostBatch;
        struct UploadGroup;
        struct Entry {
            PrefetchExpectation expected;
            ggml_tensor* host = nullptr;
            std::shared_ptr<const CachedLoraWeight> merged;
        };

        bool prepare_resident(PrefetchPolicy& policy, PrefetchResources resources, const PrefetchPlan& plan, PrefetchBuffer& buffer);
        void prepare_file(PrefetchPolicy& policy, PrefetchResources resources, const PrefetchPlan& plan);
        size_t submit_file_upload(WeightTransfer& uploader);
        std::vector<WeightTransfer::Copy> upload_copies(const UploadGroup& group);
        bool wait_host();
        bool adopt_storage(WeightStore& store, const PrefetchPolicy& policy, ggml_backend_buffer_t buffer, const LoadedTensors& tensors);
        LoadedTensors file_tensors() const;
        // The store owns an adopted buffer as soon as adoption succeeds.
        void release_adopted_buffer();
        // Drops adopted entries after publication; read-ahead-only copies stay for staging.
        void retire_adopted_host();
        bool drop_uploads(const std::function<bool(const UploadGroup&)>& matches);
        void erase_entries(PrefetchSource source);

        std::map<TensorState*, Entry> entries_;
        mutable std::mutex upload_mutex_;
        std::vector<std::unique_ptr<UploadGroup>> uploads_;
        std::unique_ptr<StagedBuffer> deferred_release_;
        std::unique_ptr<HostBatch> host_;
    };
}

#endif  // __SD_WEIGHTS_PREFETCH_JOB_H__

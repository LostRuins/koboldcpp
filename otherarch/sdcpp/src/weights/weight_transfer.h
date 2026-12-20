#ifndef __SD_WEIGHTS_WEIGHT_TRANSFER_H__
#define __SD_WEIGHTS_WEIGHT_TRANSFER_H__

#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <vector>

#include "ggml-backend.h"

namespace sd::weights {
    using TransferEvent = std::shared_ptr<ggml_backend_event>;

    // Uploads that run on a compute device's transfer queue while it computes.
    struct PendingTransfer {
        ggml_backend_t queue = nullptr;
        TransferEvent event;
        bool submitted = false;
    };

    // Asynchronous weight uploads. The residency layer chooses the copies and owns their buffers;
    // this class only queues the copies and reports when they are complete.
    class WeightTransfer {
    public:
        struct Copy {
            const ggml_tensor* source = nullptr;
            // Backend that owns a device source; RAM sources are uploaded directly.
            ggml_backend_t source_backend = nullptr;
            ggml_tensor* destination      = nullptr;
            bool registered_host          = false;
        };

        WeightTransfer()                                 = default;
        WeightTransfer(const WeightTransfer&)            = delete;
        WeightTransfer& operator=(const WeightTransfer&) = delete;
        ~WeightTransfer() { release(); }

        // The transfer queue of a compute device; null when the device has none.
        ggml_backend_t queue_for(ggml_backend_t compute_backend);
        static bool submit_registered(ggml_backend_t queue, const ggml_tensor& source, ggml_tensor& destination, bool prefetch);
        static bool needs_host_staging(const ggml_tensor& source, ggml_backend_buffer_type_t host_type, bool registered_host);
        // Queues the copies on pending.queue and records their completion.
        void submit(PendingTransfer& pending, const std::vector<Copy>& copies);
        // Waits for submitted copies; pending can be reused afterwards.
        static void wait(PendingTransfer& pending);
        void release();

    private:
        struct HostStaging {
            ggml_backend_buffer_t buffer = nullptr;
            std::array<TransferEvent, 2> events;
            size_t slot_size = 0;
            size_t next_slot = 0;
        };

        std::map<ggml_backend_t, ggml_backend_t> queues_;
        std::set<ggml_backend_t> failed_;
        std::mutex staging_mutex_;
        std::map<ggml_backend_dev_t, HostStaging> host_staging_;

        bool submit_host_staged(PendingTransfer& pending, const std::vector<Copy>& copies);
    };
}

#endif  // __SD_WEIGHTS_WEIGHT_TRANSFER_H__

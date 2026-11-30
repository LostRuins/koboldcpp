#ifndef __SD_WEIGHTS_WEIGHT_TRANSFER_H__
#define __SD_WEIGHTS_WEIGHT_TRANSFER_H__

#include <map>
#include <set>
#include <vector>

#include "ggml-backend.h"

namespace sd::weights {
    // Uploads that run on a compute device's transfer queue while it computes.
    struct PendingTransfer {
        ggml_backend_t queue       = nullptr;
        ggml_backend_event_t event = nullptr;
        bool submitted             = false;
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
        };

        WeightTransfer()                                 = default;
        WeightTransfer(const WeightTransfer&)            = delete;
        WeightTransfer& operator=(const WeightTransfer&) = delete;
        ~WeightTransfer() { release(); }

        // The transfer queue of a compute device; null when the device has none.
        ggml_backend_t queue_for(ggml_backend_t compute_backend);
        // Queues the copies on pending.queue and records their completion.
        void submit(PendingTransfer& pending, const std::vector<Copy>& copies);
        // Waits for submitted copies; pending can be reused afterwards.
        static void wait(PendingTransfer& pending);
        void release();

    private:
        std::map<ggml_backend_t, ggml_backend_t> queues_;
        std::set<ggml_backend_t> failed_;
    };
}

#endif  // __SD_WEIGHTS_WEIGHT_TRANSFER_H__

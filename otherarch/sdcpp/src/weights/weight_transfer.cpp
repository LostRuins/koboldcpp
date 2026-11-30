#include "weights/weight_transfer.h"

#include "core/util.h"

namespace sd::weights {
    ggml_backend_t WeightTransfer::queue_for(ggml_backend_t compute_backend) {
        auto existing = queues_.find(compute_backend);
        if (existing != queues_.end())
            return existing->second;
        if (compute_backend == nullptr)
            return nullptr;
        ggml_backend_dev_t device = ggml_backend_get_device(compute_backend);
        if (device == nullptr || ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU)
            return nullptr;
        ggml_backend_t queue = ggml_backend_dev_init(device, nullptr);
        if (queue == nullptr) {
            // Not cached, so a later prefetch retries; warn once per device.
            if (failed_.insert(compute_backend).second)
                LOG_WARN("model manager failed to create a prefetch backend for %s", ggml_backend_name(compute_backend));
            return nullptr;
        }
        queues_[compute_backend] = queue;
        return queue;
    }

    void WeightTransfer::submit(PendingTransfer& pending, const std::vector<Copy>& copies) {
        if (pending.submitted || pending.queue == nullptr)
            return;
        pending.submitted = true;
        for (const auto& copy : copies) {
            if (ggml_backend_buffer_is_host(copy.source->buffer)) {
                ggml_backend_tensor_set_async(pending.queue, copy.destination, copy.source->data, 0, ggml_nbytes(copy.source));
            } else {
                ggml_backend_tensor_copy_async(copy.source_backend, pending.queue, const_cast<ggml_tensor*>(copy.source),
                                               copy.destination);
            }
        }
        pending.event = ggml_backend_event_new(ggml_backend_get_device(pending.queue));
        if (pending.event != nullptr)
            ggml_backend_event_record(pending.event, pending.queue);
    }

    void WeightTransfer::wait(PendingTransfer& pending) {
        if (pending.event != nullptr) {
            ggml_backend_event_synchronize(pending.event);
            ggml_backend_event_free(pending.event);
            pending.event = nullptr;
        } else if (pending.submitted && pending.queue != nullptr) {
            ggml_backend_synchronize(pending.queue);
        }
        pending.queue     = nullptr;
        pending.submitted = false;
    }

    void WeightTransfer::release() {
        for (auto& entry : queues_) {
            if (entry.second != nullptr)
                ggml_backend_free(entry.second);
        }
        queues_.clear();
        failed_.clear();
    }
}

#include "weights/weight_transfer.h"

#include <algorithm>
#include <cstring>

#include "core/ggml_extend_backend.h"
#include "core/util.h"
#ifdef SD_HIP_HOST_UPLOAD
#include "core/cuda/host_upload.h"
#endif

namespace sd::weights {
    static TransferEvent new_event(ggml_backend_t queue) {
        auto event = ggml_backend_event_new(ggml_backend_get_device(queue));
        if (event == nullptr)
            return {};
        return TransferEvent(event, ggml_backend_event_free);
    }

    static void wait_event(TransferEvent& event) {
        if (event) {
            ggml_backend_event_synchronize(event.get());
            event.reset();
        }
    }

    bool WeightTransfer::submit_registered(ggml_backend_t queue, const ggml_tensor& source, ggml_tensor& destination, bool prefetch) {
#ifdef SD_HIP_HOST_UPLOAD
        if (sd_backend_is(queue, "ROCm") &&
            ggml_backend_buffer_get_type(destination.buffer) == ggml_backend_get_default_buffer_type(queue)) {
            GGML_ASSERT(ggml_nbytes(&source) == ggml_nbytes(&destination));
            if (!sd_hip::upload_registered(queue, source, destination, prefetch)) {
                // Never fall back to DMA from the same registered pages.
                const auto bytes = ggml_nbytes(&source);
                std::vector<char> scratch(std::min<size_t>(bytes, 4 * 1024 * 1024));
                for (size_t offset = 0; offset < bytes; offset += scratch.size()) {
                    const auto n = std::min(bytes - offset, scratch.size());
                    std::memcpy(scratch.data(), static_cast<const char*>(source.data) + offset, n);
                    ggml_backend_tensor_set_async(queue, &destination, scratch.data(), offset, n);
                    ggml_backend_synchronize(queue);
                }
            }
            record_weight_upload(&source, &destination);
            return true;
        }
#else
        (void)queue;
        (void)source;
        (void)destination;
        (void)prefetch;
#endif
        return false;
    }

    static void submit_copy(ggml_backend_t queue, const WeightTransfer::Copy& copy) {
        if (copy.registered_host && WeightTransfer::submit_registered(queue, *copy.source, *copy.destination, true))
            return;
        if (ggml_backend_buffer_is_host(copy.source->buffer)) {
            ggml_backend_tensor_set_async(queue, copy.destination, copy.source->data, 0, ggml_nbytes(copy.source));
        } else {
            ggml_backend_tensor_copy_async(copy.source_backend, queue, const_cast<ggml_tensor*>(copy.source), copy.destination);
        }
        record_weight_upload(copy.source, copy.destination);
    }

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
                LOG_WARN("weight transfer failed to create a prefetch backend for %s", ggml_backend_name(compute_backend));
            return nullptr;
        }
        // ROCm creates its stream lazily. Resolve it on the empty queue before
        // the reader and compute threads can submit copies and record events.
        if (sd_backend_is(queue, "ROCm"))
            ggml_backend_synchronize(queue);
        queues_[compute_backend] = queue;
        return queue;
    }

    bool WeightTransfer::needs_host_staging(const ggml_tensor& source, ggml_backend_buffer_type_t host_type, bool registered_host) {
        return !registered_host && ggml_backend_buffer_is_host(source.buffer) &&
               ggml_backend_buffer_get_type(source.buffer) != host_type &&
               ggml_nbytes(&source) > 0;
    }

    bool WeightTransfer::submit_host_staged(PendingTransfer& pending, const std::vector<Copy>& copies) {
        constexpr size_t max_slot_size  = 64 * 1024 * 1024;
        constexpr size_t copy_alignment = 4;
        const auto device               = ggml_backend_get_device(pending.queue);
        const auto host_type            = sd_backend_dev_host_buffer_type(device);
        if (!host_type || !ggml_backend_buft_is_host(host_type))
            return false;

        const auto needs_staging = [host_type](const Copy& copy) {
            return needs_host_staging(*copy.source, host_type, copy.registered_host);
        };
        if (std::none_of(copies.begin(), copies.end(), needs_staging))
            return false;

        // A file upload can be submitted by the reader or by the execution thread.
        std::lock_guard<std::mutex> lock(staging_mutex_);
        auto [entry, inserted] = host_staging_.try_emplace(device);
        auto& staging          = entry->second;
        if (inserted) {
            ggml_backend_dev_props props{};
            ggml_backend_dev_get_props(device, &props);
            if (!props.caps.host_buffer)
                return false;
            const size_t capacity = std::min(max_slot_size, ggml_backend_buft_get_max_size(host_type) / staging.events.size());
            staging.slot_size     = capacity - capacity % copy_alignment;
            while (staging.slot_size > 0) {
                staging.buffer = ggml_backend_buft_alloc_buffer(host_type, staging.slot_size * staging.events.size());
                // Backend host allocators may silently fall back to pageable RAM.
                if (staging.buffer && ggml_backend_buffer_get_type(staging.buffer) == host_type)
                    break;
                ggml_backend_buffer_free(staging.buffer);
                staging.buffer = nullptr;
                if (!sd_backend_uses_host_registration(pending.queue) || staging.slot_size <= 1024 * 1024)
                    break;
                staging.slot_size /= 8;
                staging.slot_size -= staging.slot_size % copy_alignment;
            }
            if (staging.buffer)
                LOG_DEBUG("weight transfer on %s using two %.2f MiB host staging slots",
                          ggml_backend_name(pending.queue), staging.slot_size / (1024.0 * 1024.0));
        }
        if (staging.buffer == nullptr)
            return false;

        auto* base              = static_cast<char*>(ggml_backend_buffer_get_base(staging.buffer));
        size_t used             = 0;
        const auto finish_batch = [&]() {
            auto& event = staging.events[staging.next_slot];
            event       = std::move(pending.event);
            if (event)
                ggml_backend_event_record(event.get(), pending.queue);
            else
                ggml_backend_synchronize(pending.queue);
            staging.next_slot = (staging.next_slot + 1) % staging.events.size();
            used              = 0;
            return event;
        };
        for (const auto& copy : copies) {
            if (!needs_staging(copy)) {
                submit_copy(pending.queue, copy);
                continue;
            }
            const auto* source = static_cast<const char*>(copy.source->data);
            const size_t bytes = ggml_nbytes(copy.source);
            for (size_t offset = 0; offset < bytes;) {
                const size_t chunk = std::min(bytes - offset, staging.slot_size);
                if (chunk > staging.slot_size - used) {
                    finish_batch();
                    pending.event = new_event(pending.queue);
                }
                wait_event(staging.events[staging.next_slot]);
                auto* target = base + staging.next_slot * staging.slot_size + used;
                std::memcpy(target, source + offset, chunk);
                ggml_backend_tensor_set_async(pending.queue, copy.destination, target, offset, chunk);
                used += GGML_PAD(chunk, copy_alignment);
                offset += chunk;
            }
            record_weight_upload(copy.source, copy.destination);
        }
        // The last batch event protects both the slot and the destination tensors.
        pending.event = finish_batch();
        return true;
    }

    void WeightTransfer::submit(PendingTransfer& pending, const std::vector<Copy>& copies) {
        if (pending.submitted || pending.queue == nullptr)
            return;
        pending.submitted = true;
        // CUDA selects the queue's device when it creates the event, including on a reader thread.
        pending.event = new_event(pending.queue);
        if (submit_host_staged(pending, copies))
            return;
        for (const auto& copy : copies)
            submit_copy(pending.queue, copy);
        if (pending.event)
            ggml_backend_event_record(pending.event.get(), pending.queue);
    }

    void WeightTransfer::wait(PendingTransfer& pending) {
        if (pending.event) {
            wait_event(pending.event);
        } else if (pending.submitted && pending.queue != nullptr) {
            ggml_backend_synchronize(pending.queue);
        }
        pending.queue     = nullptr;
        pending.submitted = false;
    }

    void WeightTransfer::release() {
        for (auto& [_, staging] : host_staging_) {
            for (auto& event : staging.events)
                wait_event(event);
            if (staging.buffer != nullptr)
                ggml_backend_buffer_free(staging.buffer);
        }
        host_staging_.clear();
        for (auto& entry : queues_) {
#ifdef SD_HIP_HOST_UPLOAD
            sd_hip::release_upload_queue(entry.second);
#endif
            if (entry.second != nullptr)
                ggml_backend_free(entry.second);
        }
        queues_.clear();
        failed_.clear();
    }
}

#include "weights/prefetch_reservations.h"

#include <utility>

#include "weights/store.h"

namespace sd::weights {
    PrefetchReservations::Reservation::Reservation(Reservation&& other) noexcept
        : reservations_(std::exchange(other.reservations_, nullptr)), device_(other.device_),
          bytes_(other.bytes_), pending_(other.pending_), tensors_(std::move(other.tensors_)) {}

    PrefetchReservations::Reservation& PrefetchReservations::Reservation::operator=(Reservation&& other) noexcept {
        if (this != &other) {
            reset();
            reservations_ = std::exchange(other.reservations_, nullptr);
            device_ = other.device_;
            bytes_ = other.bytes_;
            pending_ = other.pending_;
            tensors_ = std::move(other.tensors_);
        }
        return *this;
    }

    void PrefetchReservations::Reservation::reset() {
        auto* owner = std::exchange(reservations_, nullptr);
        if (!owner)
            return;
        std::lock_guard<std::mutex> lock(owner->mutex_);
        if (device_) {
            auto bytes = owner->device_bytes_.find(device_);
            bytes->second -= bytes_;
            if (bytes->second == 0)
                owner->device_bytes_.erase(bytes);
            for (const auto* tensor : tensors_) {
                const auto copy = owner->device_copies_.find({tensor, device_});
                if (--copy->second == 0)
                    owner->device_copies_.erase(copy);
            }
        } else {
            owner->host_bytes_ -= bytes_;
            owner->pending_read_bytes_ -= pending_;
        }
    }

    PrefetchReservations::Reservation PrefetchReservations::reserve_host(size_t bytes) {
        Reservation claim;
        std::lock_guard<std::mutex> lock(mutex_);
        claim.bytes_ = bytes;
        host_bytes_ += bytes;
        claim.reservations_ = this;
        return claim;
    }

    PrefetchReservations::Reservation PrefetchReservations::reserve_read(size_t scratch, size_t pageable) {
        Reservation claim;
        std::lock_guard<std::mutex> lock(mutex_);
        claim.bytes_ = scratch;
        claim.pending_ = scratch + pageable;
        host_bytes_ += claim.bytes_;
        pending_read_bytes_ += claim.pending_;
        claim.reservations_ = this;
        return claim;
    }

    PrefetchReservations::Reservation PrefetchReservations::reserve_staging(const ComputeStagingBlock& staging) {
        const auto buffer = staging.buffer;
        const auto bytes = ggml_backend_buffer_get_size(buffer);
        if (ggml_backend_buffer_is_host(buffer))
            return reserve_host(bytes);

        Reservation claim;
        claim.device_ = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
        if (!claim.device_)
            claim.device_ = ggml_backend_get_device(staging.compute_backend);
        GGML_ASSERT(claim.device_);
        claim.bytes_ = bytes;
        claim.tensors_.reserve(staging.staged_tensors.size());
        std::lock_guard<std::mutex> lock(mutex_);
        auto device = device_bytes_.try_emplace(claim.device_, 0).first;
        for (const auto& [state, _] : staging.staged_tensors)
            device_copies_.try_emplace({state, claim.device_}, 0);
        for (const auto& [state, _] : staging.staged_tensors) {
            ++device_copies_.find({state, claim.device_})->second;
            claim.tensors_.push_back(state);
        }
        device->second += bytes;
        claim.reservations_ = this;
        return claim;
    }

    size_t PrefetchReservations::host_bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return host_bytes_;
    }

    size_t PrefetchReservations::pending_read_bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return pending_read_bytes_;
    }

    size_t PrefetchReservations::device_bytes(ggml_backend_dev_t device) const {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto entry = device_bytes_.find(device);
        return entry == device_bytes_.end() ? 0 : entry->second;
    }

    bool PrefetchReservations::has_device_copy(const TensorState& state, ggml_backend_dev_t device) const {
        return device_copies(state, device) > 0;
    }

    size_t PrefetchReservations::device_copies(const TensorState& state, ggml_backend_dev_t device) const {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto entry = device_copies_.find({&state, device});
        return entry == device_copies_.end() ? 0 : entry->second;
    }
}

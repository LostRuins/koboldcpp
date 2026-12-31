#include "weights/prefetch_reservations.h"

#include <utility>

#include "weights/store.h"
#include "weights/memory_budget.h"

#include <algorithm>

namespace sd::weights {
    PrefetchReservations::Reservation::Reservation(Reservation&& other) noexcept
        : reservations_(std::exchange(other.reservations_, nullptr)), device_(other.device_),
          bytes_(other.bytes_), pending_(other.pending_), planned_(other.planned_), tensors_(std::move(other.tensors_)) {}

    PrefetchReservations::Reservation& PrefetchReservations::Reservation::operator=(Reservation&& other) noexcept {
        if (this != &other) {
            reset();
            reservations_ = std::exchange(other.reservations_, nullptr);
            device_ = other.device_;
            bytes_ = other.bytes_;
            pending_ = other.pending_;
            planned_ = other.planned_;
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
            owner->planned_bytes_ -= planned_;
        }
    }

    bool PrefetchReservations::fits_system_locked(size_t pending, size_t pending_device_commit, size_t& available) const {
        constexpr size_t headroom = 1024ULL * 1024 * 1024;
        // Sample outstanding reads before free RAM so pages touched during the sample stay covered.
        const auto pending_read   = pending_read_bytes_;
        const auto memory         = available_host_memory();
        const int64_t free_ram    = memory.available_bytes();
        if (free_ram >= 0) {
            const auto free_bytes = static_cast<uint64_t>(free_ram);
            const size_t reserved = headroom + std::min(pending_read, SIZE_MAX - headroom);
            available             = static_cast<size_t>(std::min<uint64_t>(
                available, free_bytes > reserved ? free_bytes - reserved : 0));
            if (free_bytes < reserved)
                return false;
        }
        if (pending_device_commit > 0) {
            const int64_t free_commit = memory.commit_bytes;
            if (free_commit >= 0) {
                const auto free_bytes = static_cast<uint64_t>(free_commit);
                const auto reserve    = pending_device_commit + std::min(headroom, SIZE_MAX - pending_device_commit);
                if (free_bytes < reserve) {
                    available = 0;
                    return false;
                }
                available = std::min(available, static_cast<size_t>(free_bytes - reserve));
            }
        }
        return pending <= available;
    }

    bool PrefetchReservations::fits_system(size_t pending, size_t commit, size_t& available) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return fits_system_locked(pending, commit, available);
    }

    size_t PrefetchReservations::committed_host_bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return host_bytes_ + planned_bytes_;
    }

    PrefetchReservations::Reservation PrefetchReservations::plan_model(size_t bytes) {
        Reservation claim;
        std::lock_guard<std::mutex> lock(mutex_);
        claim.reservations_ = this;
        claim.planned_ = bytes;
        planned_bytes_ += bytes;
        return claim;
    }

    std::optional<PrefetchReservations::ModelReservation> PrefetchReservations::start_model(Reservation planned, ModelBytes bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t total = bytes.main + bytes.separate + bytes.scratch;
        size_t available = SIZE_MAX;
        if (total > planned.planned_ || !fits_system_locked(total, 0, available))
            return std::nullopt;
        // Publish pending pages before allocating. Foreground capacity samples
        // use the same lock and cannot miss the transition from plan to read.
        planned_bytes_ -= planned.planned_;
        planned.planned_ = 0;
        ModelReservation result;
        result.main.reservations_ = result.separate.reservations_ = result.reading.reservations_ = this;
        result.main.bytes_ = bytes.main;
        result.separate.bytes_ = bytes.separate;
        result.reading.bytes_ = bytes.scratch;
        result.reading.pending_ = total;
        host_bytes_ += total;
        pending_read_bytes_ += total;
        return result;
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

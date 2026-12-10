#ifndef __SD_WEIGHTS_PREFETCH_RESERVATIONS_H__
#define __SD_WEIGHTS_PREFETCH_RESERVATIONS_H__

#include <map>
#include <mutex>
#include <vector>

#include "ggml-backend.h"

namespace sd::weights {
    struct ComputeStagingBlock;
    struct TensorState;

    // In-flight memory reservations of prefetch jobs. The store accounts for committed copies.
    class PrefetchReservations {
    public:
        class Reservation {
        public:
            Reservation() = default;
            Reservation(Reservation&& other) noexcept;
            Reservation& operator=(Reservation&& other) noexcept;
            ~Reservation() { reset(); }
            void reset();

        private:
            friend class PrefetchReservations;
            PrefetchReservations* reservations_ = nullptr;
            ggml_backend_dev_t device_ = nullptr;
            size_t bytes_ = 0;
            size_t pending_ = 0;
            std::vector<const TensorState*> tensors_;
        };

        Reservation reserve_host(size_t bytes);
        Reservation reserve_read(size_t scratch, size_t pageable);
        Reservation reserve_staging(const ComputeStagingBlock& staging);
        size_t host_bytes() const;
        size_t pending_read_bytes() const;
        size_t device_bytes(ggml_backend_dev_t device) const;
        bool has_device_copy(const TensorState& state, ggml_backend_dev_t device) const;
        // Reservations that hold a device copy of the weight.
        size_t device_copies(const TensorState& state, ggml_backend_dev_t device) const;

    private:
        mutable std::mutex mutex_;
        size_t host_bytes_ = 0;
        size_t pending_read_bytes_ = 0;
        std::map<ggml_backend_dev_t, size_t> device_bytes_;
        std::map<std::pair<const TensorState*, ggml_backend_dev_t>, size_t> device_copies_;
    };
}

#endif  // __SD_WEIGHTS_PREFETCH_RESERVATIONS_H__

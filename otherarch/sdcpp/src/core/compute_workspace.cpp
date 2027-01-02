#include "core/compute_workspace.h"

#include <algorithm>
#include <exception>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "core/ggml_compat.h"
#include "core/ggml_extend_backend.h"
#include "core/util.h"

namespace sd {
    struct MeasurementGraph {
        ggml_context* context = nullptr;
        ggml_cgraph* graph    = nullptr;
        size_t capacity       = 0;
        size_t bytes          = 0;
        size_t host_bytes     = 0;
        std::map<std::pair<ggml_backend_t, const void*>, ggml_backend_buffer_t> external_buffers;

        ~MeasurementGraph() {
            for (const auto& entry : external_buffers) {
                ggml_backend_buffer_free(entry.second);
            }
            ggml_free(context);
        }
    };

    struct ComputeWorkspace::MeasurementScheduler {
        ggml_backend_sched_t scheduler;
        size_t capacity;
        std::unique_ptr<MeasurementGraph> graph;

        MeasurementScheduler(ggml_backend_sched_t scheduler, size_t capacity)
            : scheduler(scheduler), capacity(capacity) {}

        ~MeasurementScheduler() { ggml_backend_sched_free(scheduler); }
    };

    ComputeWorkspace::ComputeWorkspace(ggml_backend_t backend)
        : backend_(backend) {}

    ComputeWorkspace::~ComputeWorkspace() {
        segment_end();
        release();
        ggml_backend_free(cpu_backend_);
    }

    void ComputeWorkspace::set_extra_backends(const std::vector<ggml_backend_t>& backends) {
        if (extra_backends_ != backends) {
            GGML_ASSERT(!active_);
            if (!release())
                throw std::runtime_error("cannot change backends while scheduler cleanup is pending");
            extra_backends_ = backends;
        }
    }

    ggml_backend_sched_t ComputeWorkspace::make_scheduler(size_t graph_size, const CheckHostMemory& ensure_host_memory) {
        // Round up ggml's 30 split inputs and two tensor copies per graph node.
        const auto per_node    = 64 * ggml_tensor_overhead();
        const auto graph_bytes = ggml_graph_overhead_custom(graph_size, false);
        if (graph_size > (std::numeric_limits<size_t>::max() - graph_bytes) / per_node ||
            (ensure_host_memory && !ensure_host_memory(graph_size * per_node + graph_bytes, true)))
            return nullptr;
        std::vector<ggml_backend_t> backends{backend_};
        backends.insert(backends.end(), extra_backends_.begin(), extra_backends_.end());
        if (!sd_backend_is_cpu(backend_)) {
            if (cpu_backend_ == nullptr) {
                cpu_backend_ = sd_backend_cpu_init();
            }
            if (cpu_backend_ == nullptr) {
                return nullptr;
            }
            backends.push_back(cpu_backend_);
        }
        std::vector<ggml_backend_buffer_type_t> bufts;
        for (auto backend : backends) {
            auto buft = backend == cpu_backend_
                            ? ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend_))
                            : nullptr;
            bufts.push_back(buft != nullptr ? buft : ggml_backend_get_default_buffer_type(backend));
        }
        return ggml_backend_sched_new(backends.data(), bufts.data(), static_cast<int>(backends.size()),
                                      graph_size, false, false);
    }

    bool ComputeWorkspace::prepare(const Measurement& measurement) {
        GGML_ASSERT(!active_);
        if (measurement.buffers.empty()) {
            return false;
        }
        if (reservation_ && measurement.buffers.front().bytes >= reservation_->bytes)
            reservation_.reset();
        GGML_ASSERT(peak_scheduler_bytes_.empty() || peak_scheduler_bytes_.size() == measurement.buffers.size());
        // The reported size includes per-graph scratch, which can shrink while the scheduler is retained.
        for (size_t i = 0; i < peak_scheduler_bytes_.size(); ++i) {
            if (measurement.buffers[i].bytes > peak_scheduler_bytes_[i]) {
                LOG_DEBUG("releasing workspace to grow %s from %.2f to %.2f MiB",
                          ggml_backend_name(measurement.buffers[i].backend),
                          peak_scheduler_bytes_[i] / (1024.0 * 1024.0),
                          measurement.buffers[i].bytes / (1024.0 * 1024.0));
                return release_scheduler();
            }
        }
        return true;
    }

    bool ComputeWorkspace::release_excess(const Measurement& measurement) {
        if (active_) {
            return false;
        }
        for (const auto& size : measurement.buffers) {
            const size_t retained = bytes(size.backend);
            if (retained > size.bytes) {
                LOG_DEBUG("releasing workspace to fit the memory budget on %s (retained %.2f MiB, required %.2f MiB)",
                          ggml_backend_name(size.backend), retained / (1024.0 * 1024.0), size.bytes / (1024.0 * 1024.0));
                return release_scheduler();
            }
        }
        return false;
    }

    AllocStatus ComputeWorkspace::allocate(ggml_cgraph* graph, const Measurement& measurement, const AssignNodes& assign_nodes, const CheckHostMemory& ensure_host_memory) {
        GGML_ASSERT(!active_);
        const size_t capacity = static_cast<size_t>(ggml_graph_n_nodes(graph) + ggml_graph_n_leafs(graph)) + 8;
        auto reservation      = std::move(reservation_);
        // Keep the shadow graph alive until allocation replaces the scheduler's reserve plan.
        if (reservation && !scheduler_ && measurement.buffers.front().bytes == reservation->bytes &&
            (!ensure_host_memory || ensure_host_memory(reservation->host_bytes, false))) {
            const auto required = std::max(capacity, reservation->capacity);
            scheduler_          = make_scheduler(required, ensure_host_memory);
            if (scheduler_ && ggml_backend_sched_reserve(scheduler_, reservation->graph)) {
                scheduler_capacity_ = required;
            } else if (!release_scheduler()) {
                return AllocStatus::Failed;
            }
        }
        if (scheduler_ == nullptr || capacity > scheduler_capacity_) {
            if (scheduler_ != nullptr) {
                LOG_DEBUG("releasing workspace to grow scheduler capacity from %zu to %zu tensors", scheduler_capacity_, capacity);
            }
            if (!release_scheduler())
                return AllocStatus::Failed;
            // Retain enough host metadata for the largest segment seen before a workspace trim.
            size_t reserved_capacity = std::max(capacity, scheduler_capacity_);
            scheduler_               = make_scheduler(reserved_capacity, ensure_host_memory);
            if (scheduler_ == nullptr && reserved_capacity > capacity) {
                reserved_capacity = capacity;
                scheduler_        = make_scheduler(reserved_capacity, ensure_host_memory);
            }
            if (scheduler_ != nullptr) {
                scheduler_capacity_ = reserved_capacity;
            }
        }
        if (scheduler_ == nullptr) {
            return AllocStatus::AllocFailed;
        }
        size_t host_bytes = 0;
        for (const auto& size : measurement.buffers) {
            if (sd_backend_is_cpu(size.backend)) {
                const auto pending = size.bytes - std::min(size.bytes, bytes(size.backend));
                host_bytes += std::min(pending, SIZE_MAX - host_bytes);
            }
        }
        if (ensure_host_memory && !ensure_host_memory(host_bytes, false))
            return AllocStatus::AllocFailed;
        ggml_backend_sched_reset(scheduler_);
        assign_nodes(scheduler_, graph);
        // Scheduler allocation rewrites sources. Split the execution graph only once.
        if (!ggml_backend_sched_alloc_graph(scheduler_, graph)) {
            release();
            return backend_alloc_failure(backend_);
        }
        peak_scheduler_bytes_.resize(measurement.buffers.size());
        for (size_t i = 0; i < measurement.buffers.size(); ++i) {
            peak_scheduler_bytes_[i] = std::max(peak_scheduler_bytes_[i], bytes(measurement.buffers[i].backend));
        }
        active_ = true;
        return AllocStatus::Success;
    }

    size_t ComputeWorkspace::planned_bytes() const {
        return reservation_ ? reservation_->bytes : 0;
    }

    ComputeWorkspace::Measurement ComputeWorkspace::measure(
        ggml_cgraph* graph,
        const std::function<ggml_backend_t(const ggml_tensor*)>& external_backend,
        const AssignNodes& assign_nodes,
        bool cache_measurement,
        bool reuse_scheduler,
        const CheckHostMemory& ensure_host_memory,
        bool plan_workspace) {
        std::vector<const ggml_tensor*> tensors;
        std::unordered_set<const ggml_tensor*> seen;
        auto visit = [&](const ggml_tensor* tensor) {
            if (tensor != nullptr && seen.insert(tensor).second) {
                tensors.push_back(tensor);
            }
        };
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            visit(ggml_graph_node(graph, i));
        }
        for (int i = 0; i < ggml_graph_n_leafs(graph); ++i) {
            visit(ggml_graph_leaf(graph, i));
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            visit(tensors[i]->view_src);
            for (auto source : tensors[i]->src) {
                visit(source);
            }
        }
        std::vector<uint8_t> key;
        if (cache_measurement) {
            key.reserve(tensors.size() * sizeof(ggml_tensor));
            auto append = [&](const auto& value) {
                const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
                key.insert(key.end(), bytes, bytes + sizeof(value));
            };
            append(ggml_graph_n_nodes(graph));
            append(ggml_graph_n_leafs(graph));
            for (auto tensor : tensors) {
                append(tensor);
                append(tensor->type);
                append(tensor->ne);
                append(tensor->nb);
                append(tensor->op);
                append(tensor->op_params);
                append(tensor->flags);
                append(tensor->src);
                append(tensor->view_src);
                append(tensor->view_offs);
                append(tensor->name);
                const auto external = external_backend(tensor);
                append(external);
                if (external == nullptr || tensor->view_src != nullptr) {
                    append(tensor->buffer);
                    append(tensor->data);
                    append(tensor->extra);
                    if (tensor->buffer != nullptr) {
                        const auto usage = ggml_backend_buffer_get_usage(tensor->buffer);
                        const auto type  = ggml_backend_buffer_get_type(tensor->buffer);
                        append(usage);
                        append(type);
                    }
                } else {
                    append(tensor->buffer);
                    append(tensor->data);
                }
                const int32_t uses = ggml_graph_use_count(graph, tensor);
                append(uses);
            }
            // Match the full allocation metadata, including topology and external placement.
            for (auto& cached : measurement_cache_) {
                if (key == cached.key) {
                    if (&cached != &measurement_cache_.front()) {
                        std::swap(cached, measurement_cache_.front());
                    }
                    return {measurement_cache_.front().buffers};
                }
            }
        }
        const size_t graph_size = tensors.size() + 8;
        auto shadow             = std::make_unique<MeasurementGraph>();
        auto context            = ggml_init({tensors.size() * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true});
        shadow->context         = context;
        if (context == nullptr) {
            return {};
        }
        std::unordered_map<const ggml_tensor*, ggml_tensor*> copies;
        for (auto tensor : tensors) {
            auto copy      = ggml_dup_tensor(context, tensor);
            *copy          = *tensor;
            copies[tensor] = copy;
        }
        auto map_sources = [&](const ggml_tensor* source, ggml_tensor* copy) {
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                copy->src[i] = source->src[i] == nullptr ? nullptr : copies.at(source->src[i]);
            }
        };
        uintptr_t next_address = 1;
        for (const auto& entry : copies) {
            auto source    = entry.first;
            auto copy      = entry.second;
            copy->view_src = source->view_src == nullptr ? nullptr : copies.at(source->view_src);
            map_sources(source, copy);
            auto external = external_backend(source);
            if (external != nullptr && source->view_src == nullptr) {
                // Preserve distinct external allocations so overlap checks do not invent aliases.
                const void* storage = source->buffer ? static_cast<const void*>(source->buffer) : source;
                auto& buffer        = shadow->external_buffers[{external, storage}];
                if (buffer == nullptr) {
                    buffer = ggml_backend_alloc_buffer(external, 0);
                    GGML_ASSERT(buffer != nullptr);
                    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                }
                copy->buffer = buffer;
                // Some kernels compare address ranges even for distinct buffers when sizing scratch.
                if (source->data == nullptr) {
                    const auto alignment = ggml_backend_get_alignment(external);
                    const auto address   = GGML_PAD(next_address, alignment);
                    const auto size      = ggml_nbytes(source);
                    if (address == 0 || size > UINTPTR_MAX - address) {
                        return {};
                    }
                    copy->data   = reinterpret_cast<void*>(address);
                    next_address = address + size;
                }
                copy->extra = nullptr;
            }
        }
        // Views of weights not loaded yet, as in a dry run, have no storage of their own.
        std::function<void*(const ggml_tensor*)> view_data = [&](const ggml_tensor* source) -> void* {
            if (source->view_src == nullptr || source->buffer != nullptr) {
                return copies.at(source)->data;
            }
            return static_cast<char*>(view_data(source->view_src)) + source->view_offs;
        };
        for (const auto& entry : copies) {
            const auto* source = entry.first;
            if (source->view_src) {
                const auto* owner = source->view_src;
                while (owner->view_src) {
                    owner = owner->view_src;
                }
                if (external_backend(owner) != nullptr && (source->buffer || owner->buffer == nullptr)) {
                    entry.second->buffer = copies.at(owner)->buffer;
                    if (source->buffer == nullptr) {
                        entry.second->data = view_data(source);
                    }
                }
            }
        }
        auto copy_graph = ggml_new_graph_custom(context, graph_size, false);
        auto map_tensor = [](const ggml_tensor* tensor, void* user_data) -> ggml_tensor* {
            const auto& mapped = *static_cast<const std::unordered_map<const ggml_tensor*, ggml_tensor*>*>(user_data);
            const auto found   = mapped.find(tensor);
            return found == mapped.end() ? nullptr : found->second;
        };
        GGML_ASSERT(ggml_graph_cpy_mapped(graph, copy_graph, map_tensor, &copies));
        std::unique_ptr<MeasurementScheduler> temporary;
        auto& measurement = reuse_scheduler ? measurement_ : temporary;
        if (!measurement || graph_size > measurement->capacity) {
            measurement.reset();
            measurement            = std::make_unique<MeasurementScheduler>(nullptr, graph_size);
            measurement->scheduler = make_scheduler(graph_size, ensure_host_memory);
            if (measurement->scheduler == nullptr) {
                measurement.reset();
                return {};
            }
        }
        auto scheduler = measurement->scheduler;
        ggml_backend_sched_reset(scheduler);
        assign_nodes(scheduler, copy_graph);
        std::vector<size_t> sizes(extra_backends_.size() + 2);
        try {
            ggml_backend_sched_reserve_size(scheduler, copy_graph, sizes.data());
        } catch (...) {
            measurement.reset();
            throw;
        }
        // Reserve releases the previous plans, which can refer to the previous graph.
        measurement->graph = std::move(shadow);
        if (plan_workspace && !scheduler_ && !reuse_scheduler && extra_backends_.empty() && !sd_backend_is_cpu(backend_) &&
            ggml_backend_sched_get_n_splits(scheduler) == 1 && ggml_backend_sched_get_buffer_size(scheduler, backend_) == 0) {
            // Splitting can replace host inputs with copies owned by the measurement scheduler.
            for (const auto& entry : copies)
                map_sources(entry.first, entry.second);
            reservation_             = std::move(measurement->graph);
            reservation_->graph      = copy_graph;
            reservation_->capacity   = graph_size;
            reservation_->bytes      = sizes[0];
            reservation_->host_bytes = sizes[1];
        }
        Measurement result;
        result.buffers.push_back({backend_, sizes[0]});
#ifndef SD_USE_UPSTREAM_GGML
        // The measurement scheduler never allocates graph storage. Only the extension
        // workspace contributes to its buffer size, with one allocation per split.
        if (reuse_scheduler && extra_backends_.empty() && ggml_backend_sched_get_n_splits(scheduler) == 1) {
            result.buffers.front().scratch_bytes = ggml_backend_sched_get_buffer_size(scheduler, backend_);
        }
#endif
        for (size_t i = 0; i < extra_backends_.size(); ++i) {
            result.buffers.push_back({extra_backends_[i], sizes[i + 1]});
        }
        if (cache_measurement && !result.buffers.empty()) {
            measurement_cache_.back()  = std::move(measurement_cache_.front());
            measurement_cache_.front() = {std::move(key), result.buffers};
        }
        return result;
    }

    void ComputeWorkspace::synchronize() const {
        if (scheduler_ != nullptr) {
            ggml_backend_sched_synchronize(scheduler_);
        } else {
            ggml_backend_synchronize(backend_);
        }
    }

#ifndef SD_USE_UPSTREAM_GGML
    ggml_backend_submission_t ComputeWorkspace::defer_segment() {
        GGML_ASSERT(active_ && scheduler_);
        auto submission = ggml_backend_sched_defer(scheduler_);
        if (submission)
            active_ = false;
        return submission;
    }
#endif

    bool ComputeWorkspace::segment_end() noexcept {
        if (!active_) {
            return true;
        }
        // Outer cleanup guards must not retry a failed backend submission.
        active_ = false;
        try {
            synchronize();
            return true;
        } catch (const std::exception& error) {
            LOG_ERROR("%s workspace synchronization failed during segment cleanup: %s",
                      ggml_backend_name(backend_), error.what());
        } catch (...) {
            LOG_ERROR("%s workspace synchronization failed during segment cleanup: unknown exception",
                      ggml_backend_name(backend_));
        }
        return false;
    }

    bool ComputeWorkspace::release() {
        if (!release_scheduler()) {
            return false;
        }
        scheduler_capacity_ = 0;
        reservation_.reset();
        measurement_.reset();
        measurement_cache_ = {};
        return true;
    }

    bool ComputeWorkspace::release_scheduler() {
        if (active_) {
            return false;
        }
        if (scheduler_ != nullptr) {
            const int n_backends = ggml_backend_sched_get_n_backends(scheduler_);
            for (int i = 0; i < n_backends; ++i) {
                auto backend      = ggml_backend_sched_get_backend(scheduler_, i);
                const size_t size = bytes(backend);
                if (size == 0) {
                    continue;
                }
                auto buft = ggml_backend_sched_get_buffer_type(scheduler_, backend);
                LOG_VERBOSE("free compute buffer: %.2f MB(%s) on %s",
                            size / (1024.0 * 1024.0),
                            ggml_backend_buft_is_host(buft) ? "RAM" : "VRAM",
                            ggml_backend_name(backend));
            }
            // A failed synchronization leaves the remaining allocations owned
            // by the scheduler. Keep them accounted for and retry before reuse.
            try {
                ggml_backend_sched_free(scheduler_);
            } catch (const std::exception& error) {
                scheduler_capacity_ = 0;
                LOG_ERROR("%s scheduler cleanup failed: %s", ggml_backend_name(backend_), error.what());
                return false;
            } catch (...) {
                scheduler_capacity_ = 0;
                LOG_ERROR("%s scheduler cleanup failed: unknown exception", ggml_backend_name(backend_));
                return false;
            }
            scheduler_ = nullptr;
        }
        peak_scheduler_bytes_.clear();
        return true;
    }

    size_t ComputeWorkspace::bytes(ggml_backend_t backend) const {
        if (scheduler_ == nullptr)
            return 0;
        // The scheduler asserts on a backend it does not hold, such as another session's device.
        for (int i = 0; i < ggml_backend_sched_get_n_backends(scheduler_); ++i) {
            if (ggml_backend_sched_get_backend(scheduler_, i) == backend)
                return ggml_backend_sched_get_buffer_size(scheduler_, backend);
        }
        return 0;
    }
}

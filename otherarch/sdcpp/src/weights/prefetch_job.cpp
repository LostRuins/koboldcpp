#include "weights/prefetch_job.h"

#include <algorithm>
#include <iterator>

#include "core/ggml_compat.h"
#include "core/ggml_extend_backend.h"
#include "core/progress.h"
#include "core/util.h"
#include "weights/device_residency_manager.h"
#include "ggml-alloc.h"

namespace sd::weights {
    // Read-ahead-only weights stay host copies for staging, so they can share any batch. A
    // HostStorage batch reads them into a separate buffer that its adoption leaves behind.
    static bool shares_batch(PrefetchPublication batch, PrefetchPublication weight) {
        return batch == weight || batch == PrefetchPublication::ReadAheadOnly || weight == PrefetchPublication::ReadAheadOnly;
    }

    PrefetchPlan plan_prefetch_batch(const std::vector<PrefetchCandidate>& candidates, size_t file_budget, size_t payload_limit) {
        PrefetchPlan plan;
        const TensorState* file_group = nullptr;
        size_t file_bytes = 0, file_count = 0, file_reads = 0, thread_scratch = 0;
        int threads = 1;
        for (const auto& candidate : candidates) {
            const auto& entry = candidate.entry;
            if (entry.source == PrefetchSource::Resident) {
                plan.entries.push_back(entry);
                continue;
            }
            const auto& state = *entry.state;
            if (file_count && candidate.host_bytes > payload_limit - std::min(file_bytes, payload_limit))
                continue;
            if (file_count && !shares_batch(plan.file_publication, entry.publication))
                continue;
            if (file_group && (file_group->resource != state.resource || file_group->source_file != state.source_file ||
                               file_group->params_backend() != state.params_backend()))
                continue;
            // The loader starts at most one reader thread per file tensor.
            const auto reads = file_reads + std::min(candidate.reads, SIZE_MAX - file_reads);
            const auto per_thread = std::max(thread_scratch, candidate.scratch);
            const auto readers = std::max<size_t>(1, std::min<size_t>(std::max(threads, entry.read.threads), reads));
            const auto scratch = per_thread > SIZE_MAX / readers ? SIZE_MAX : per_thread * readers;
            if (scratch > file_budget - file_bytes || candidate.host_bytes > file_budget - file_bytes - scratch)
                continue;
            plan.entries.push_back(entry);
            if (entry.publication != PrefetchPublication::ReadAheadOnly)
                plan.file_publication = entry.publication;
            plan.file_scratch = scratch;
            thread_scratch = per_thread;
            threads = std::max(threads, entry.read.threads);
            file_bytes += candidate.host_bytes;
            file_reads = reads;
            ++file_count;
            if (entry.publication != PrefetchPublication::ReadAheadOnly && !file_group)
                file_group = &state;
        }
        return plan;
    }

    static bool same_device(ggml_backend_t lhs, ggml_backend_t rhs) {
        return lhs && rhs && ggml_backend_get_device(lhs) == ggml_backend_get_device(rhs);
    }

    struct StagedBuffer {
        PrefetchReservations::Reservation memory;
        std::unique_ptr<ComputeStagingBlock> block;
        TransferEvent previous_read;

        StagedBuffer() = default;
        StagedBuffer(StagedBuffer&&) = default;
        ~StagedBuffer() {
            if (!block)
                return;
            // A canceled upload can return its destination before the copy
            // stream has consumed the dependency on the previous reader.
            if (previous_read)
                ggml_backend_event_synchronize(previous_read.get());
            if (block->buffer)
                ggml_backend_buffer_free(block->buffer);
            if (block->staging_ctx)
                ggml_free(block->staging_ctx);
        }
    };

    struct PrefetchJob::UploadGroup {
        PrefetchSource source;
        ggml_backend_t backend;
        UploadPhase phase = UploadPhase::BeforeCompute;
        PendingTransfer transfer;
        bool wait_on_device = false;
        bool ready_file = false;
        std::mutex reader_wait;
        std::vector<StagedBuffer> buffers;

        UploadGroup(PrefetchSource source, ggml_backend_t backend, ggml_backend_t queue)
            : source(source), backend(backend) { transfer.queue = queue; }
        ~UploadGroup() { WeightTransfer::wait(transfer); }
    };

    struct PrefetchJob::HostBatch : PrefetchHostBuffer {
        PrefetchHostPool* pool = nullptr;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> context{nullptr, ggml_free};
        std::unique_ptr<ggml_context, decltype(&ggml_free)> read_ahead_context{nullptr, ggml_free};
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> read_ahead_buffer{nullptr, ggml_backend_buffer_free};
        PrefetchReservations::Reservation read_ahead_memory;
        PrefetchReservations::Reservation reading_memory;
        PrefetchReservations::Reservation planned;
        size_t payload = 0;
        PrefetchPublication publication;
        ModelLoader::Dependencies sources;
        FileReadQueue::Ticket read;
        std::vector<TensorState*> upload;
        bool ready = false;
        bool read_succeeded = false;

        bool reuse(ggml_backend_buffer_type_t type, ggml_backend_t backend, size_t bytes);
        bool allocate(ggml_backend_buffer_type_t type);
        void reset_buffers();
        bool read_model(PrefetchReservations& reservations, ggml_backend_buffer_type_t preferred,
                        PrefetchReservations::ModelBytes bytes, const std::function<bool()>& load);
    };

    static StagedBuffer allocate_staging(PrefetchReservations& reservations, ggml_backend_t backend,
                                         const std::vector<TensorState*>& states, PrefetchBuffer* reuse = nullptr) {
        auto context = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
            ggml_init({states.size() * ggml_tensor_overhead(), nullptr, true}), ggml_free);
        if (!context)
            return {};
        StagedBuffer allocation;
        auto& block = allocation.block = std::make_unique<ComputeStagingBlock>();
        block->compute_backend = backend;
        block->staged_tensors.reserve(states.size());
        for (auto* state : states) {
            auto* tensor = ggml_dup_tensor(context.get(), state->tensor);
            ggml_set_name(tensor, state->tensor->name);
            block->staged_tensors.emplace_back(state, tensor);
        }
        if (reuse && reuse->buffer) {
            auto allocator = ggml_tallocr_new(reuse->buffer.get());
            for (const auto& [_, tensor] : block->staged_tensors) {
                if (ggml_tallocr_alloc(&allocator, tensor) != GGML_STATUS_SUCCESS)
                    return {};
            }
            block->buffer = reuse->buffer.release();
            allocation.previous_read = std::move(reuse->last_use);
            LOG_DEBUG("weight prefetch reused %.2f MiB of staging storage for prefetch on %s",
                      reuse->bytes / (1024.0 * 1024.0), ggml_backend_name(backend));
        } else {
            block->buffer = ggml_backend_alloc_ctx_tensors_from_buft(context.get(), ggml_backend_get_default_buffer_type(backend));
        }
        if (!block->buffer)
            return {};
        block->staging_ctx = context.release();
        ggml_backend_buffer_set_usage(block->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        allocation.memory = reservations.reserve_staging(*block);
        return allocation;
    }

    static size_t tensor_bytes(ggml_backend_buffer_type_t type, const ggml_tensor* tensor) {
        return GGML_PAD(ggml_backend_buft_get_alloc_size(type, tensor), ggml_backend_buft_get_alignment(type));
    }

    template <typename Iterator, typename Tensor>
    static size_t allocation_bytes(ggml_backend_buffer_type_t type, Iterator first, Iterator last, Tensor tensor) {
        size_t bytes = 0;
        for (; first != last; ++first)
            bytes += std::min(tensor_bytes(type, tensor(*first)), SIZE_MAX - bytes);
        return bytes;
    }

    static size_t context_bytes(ggml_backend_buffer_type_t type, ggml_context* context) {
        size_t bytes = 0;
        for (auto* tensor = context ? ggml_get_first_tensor(context) : nullptr; tensor; tensor = ggml_get_next_tensor(context, tensor))
            bytes += std::min(tensor_bytes(type, tensor), SIZE_MAX - bytes);
        return bytes;
    }

    static void unbind_tensors(ggml_context* context) {
        for (auto* tensor = context ? ggml_get_first_tensor(context) : nullptr; tensor; tensor = ggml_get_next_tensor(context, tensor)) {
            tensor->buffer = nullptr;
            tensor->data = nullptr;
            tensor->extra = nullptr;
        }
    }

    bool PrefetchJob::streams_file() const {
        return host_ && host_->pool;
    }

    bool PrefetchJob::HostBatch::reuse(ggml_backend_buffer_type_t type, ggml_backend_t backend, size_t bytes) {
        for (auto it = pool->begin(); it != pool->end(); ++it) {
            const auto capacity = it->bytes();
            if (capacity < bytes || capacity - bytes > ggml_backend_buft_get_alignment(type) ||
                ggml_backend_buffer_get_type(it->buffer.get()) != type ||
                (sd_backend_uses_host_registration(backend) && !it->pin.registered_for(backend)))
                continue;
            auto allocator = ggml_tallocr_new(it->buffer.get());
            for (auto* tensor = ggml_get_first_tensor(context.get()); tensor; tensor = ggml_get_next_tensor(context.get(), tensor)) {
                if (ggml_tallocr_alloc(&allocator, tensor) != GGML_STATUS_SUCCESS) {
                    unbind_tensors(context.get());
                    return false;
                }
            }
            buffer = std::move(it->buffer);
            pin = std::move(it->pin);
            pool->erase(it);
            LOG_DEBUG("weight prefetch reused %.2f MiB of host storage", bytes / (1024.0 * 1024.0));
            return true;
        }
        return false;
    }

    bool PrefetchJob::HostBatch::allocate(ggml_backend_buffer_type_t type) {
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(context.get(), type));
        if (buffer && read_ahead_context)
            read_ahead_buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(read_ahead_context.get(), ggml_backend_cpu_buffer_type()));
        if (buffer && (!read_ahead_context || read_ahead_buffer))
            return true;
        reset_buffers();
        return false;
    }

    void PrefetchJob::HostBatch::reset_buffers() {
        pin = {};
        buffer.reset();
        read_ahead_buffer.reset();
        // Failed multi-buffer allocation can leave tensor bindings to freed buffers.
        unbind_tensors(context.get());
        unbind_tensors(read_ahead_context.get());
    }

    bool PrefetchJob::HostBatch::read_model(PrefetchReservations& reservations, ggml_backend_buffer_type_t preferred,
                                            PrefetchReservations::ModelBytes bytes, const std::function<bool()>& load) {
        auto claim = reservations.start_model(std::move(planned), bytes);
        if (!claim) {
            LOG_DEBUG("model prefetch skipped batch under memory pressure");
            return false;
        }
        struct Rollback {
            HostBatch& batch;
            ~Rollback() {
                if (!batch.ready)
                    batch.reset_buffers();
            }
        } rollback{*this};
        const auto cpu = ggml_backend_cpu_buffer_type();
        if (!allocate(preferred) && (preferred == cpu || !allocate(cpu))) {
            LOG_DEBUG("model prefetch could not allocate host buffers");
            return false;
        }
        if (!load())
            return false;
        memory = std::move(claim->main);
        read_ahead_memory = std::move(claim->separate);
        ready = true;
        return true;
    }

    static size_t device_commit(ggml_backend_t backend, size_t bytes) {
#ifdef _WIN32
        if (sd_backend_is(backend, "CUDA"))
            return bytes;
#endif
        return 0;
    }

    PrefetchJob::PrefetchJob() = default;
    PrefetchJob::~PrefetchJob() {
        // Join the reader before destroying the upload groups it can submit.
        drop_host();
        uploads_.clear();
    }

    template <typename Prepare>
    static void try_file_prefetch(PrefetchJob& job, Prepare prepare) {
        try {
            prepare();
        } catch (const std::exception& error) {
            job.drop_host();
            LOG_DEBUG("weight prefetch skipped file prefetch: %s", error.what());
        } catch (...) {
            job.drop_host();
            LOG_DEBUG("weight prefetch skipped file prefetch after an unknown exception");
        }
    }

    void PrefetchJob::read_ahead(PrefetchPolicy& policy, PrefetchResources resources, const PrefetchPlan& plan) {
        try_file_prefetch(*this, [&] { prepare_file(policy, resources, plan); });
    }

    bool PrefetchJob::prepare_resident(PrefetchPolicy& policy, PrefetchResources resources, const PrefetchPlan& plan, PrefetchBuffer& buffer) {
        std::vector<TensorState*> states;
        for (const auto& item : plan.entries) {
            if (item.source != PrefetchSource::Resident)
                continue;
            auto* state = item.state;
            if (!state->tensor || state->staged() || state->pin_count())
                return false;
            auto merged = item.merged.lock();
            const auto* source = merged ? &merged->tensor : state->tensor;
            if (!source->buffer || !source->data || (!merged && !state->params_backend()) ||
                (ggml_backend_buffer_is_host(source->buffer) &&
                 (!ggml_is_contiguous(source) || ggml_nbytes(source) != ggml_nbytes(state->tensor))))
                return false;
            states.push_back(state);
            entries_.emplace(state, Entry{{PrefetchSource::Resident, PrefetchPublication::ComputeCopy, UINT64_MAX, merged.get()},
                                          nullptr, std::move(merged)});
        }
        if (states.empty())
            return true;
        const auto backend = states.front()->compute_backend;
        const auto queue = resources.transfers.queue_for(backend);
        const auto type = ggml_backend_get_default_buffer_type(backend);
        if (!queue || !type)
            return false;

        const bool host = ggml_backend_buft_is_host(type);
        const auto max_size = ggml_backend_buft_get_max_size(type);
        const size_t limit = host ? max_size : std::min(max_size ? max_size : SIZE_MAX, MAX_WEIGHT_BLOCK_BYTES);
        const auto bytes = allocation_bytes(type, states.begin(), states.end(), [](auto* state) { return state->tensor; });
        const bool padded = buffer.bytes > plan.reusable_bytes;
        if ((buffer.buffer || padded) && (buffer.type != type || plan.reusable_bytes != bytes || buffer.bytes > limit))
            return false;
        const auto commit = host || buffer.buffer ? 0 : device_commit(backend, padded ? buffer.bytes : bytes);
        if ((host || commit) && !policy.admit_host(host ? bytes : 0, commit, &states))
            return false;
        if (padded && !buffer.buffer) {
            buffer.buffer.reset(ggml_backend_buft_alloc_buffer(type, buffer.bytes));
            if (!buffer.buffer)
                return false;
        }

        auto group = std::make_unique<UploadGroup>(PrefetchSource::Resident, backend, queue);
        // A Vulkan compute wait can otherwise include the next segment's upload
        // when the destination has no outstanding reader of its own.
        if (sd_backend_is(queue, "Vulkan"))
            group->phase = UploadPhase::AfterCompute;
        if (buffer.last_use) {
            // CUDA initializes quantization padding on the host thread's default
            // stream during tensor allocation, before the upload is submitted.
            const bool writes_padding = sd_backend_is_cuda_family(backend) && std::any_of(states.begin(), states.end(), [&](const auto* state) {
                return ggml_is_quantized(state->tensor->type) &&
                       ggml_backend_buft_get_alloc_size(type, state->tensor) > ggml_nbytes(state->tensor);
            });
            if (writes_padding) {
                ggml_backend_event_synchronize(buffer.last_use.get());
                buffer.last_use.reset();
            } else {
                // A Vulkan device wait opens a compute command buffer on the upload
                // backend, so even transfer completion events then wait for compute.
                group->wait_on_device = ggml_backend_supports_device_event_wait(queue) && !sd_backend_is(queue, "Vulkan");
#ifdef _WIN32
                // Reciprocal CUDA stream waits can serialize copies under WDDM.
                if (sd_backend_is(queue, "CUDA"))
                    group->wait_on_device = false;
#endif
                if (!group->wait_on_device)
                    group->phase = UploadPhase::AfterCompute;
            }
        }
        for (auto first = states.begin(); first != states.end();) {
            auto last = std::next(first);
            size_t chunk_bytes = tensor_bytes(type, (*first)->tensor);
            for (; last != states.end(); ++last) {
                const auto size = tensor_bytes(type, (*last)->tensor);
                if (limit && size > limit - std::min(chunk_bytes, limit))
                    break;
                chunk_bytes += std::min(size, SIZE_MAX - chunk_bytes);
            }
            auto staging = allocate_staging(resources.reservations, backend, {first, last}, &buffer);
            if (!staging.block)
                return false;
            group->buffers.push_back(std::move(staging));
            first = last;
        }
        if (const auto pinned = sd_backend_dev_host_buffer_type(ggml_backend_get_device(backend))) {
            for (auto* state : states) {
                const auto& entry = entries_.at(state);
                const auto& source = entry.merged ? entry.merged->tensor : *state->tensor;
                auto* pin = state->host_pin(entry.merged.get());
                if (pin)
                    policy.pin_host(*state, source.buffer, *pin);
                const bool registered = pin && pin->registered_for(backend);
                if (WeightTransfer::needs_host_staging(source, pinned, registered))
                    group->phase = UploadPhase::AfterCompute;
#ifdef SD_HIP_HOST_UPLOAD
                // Submit compute before its stream can be delayed by the next layer's copy kernels.
                if (registered && sd_backend_is(backend, "ROCm"))
                    group->phase = UploadPhase::AfterCompute;
#endif
            }
        }
        uploads_.push_back(std::move(group));
        return true;
    }

    void PrefetchJob::prepare_file(PrefetchPolicy& policy, PrefetchResources resources, const PrefetchPlan& plan) {
        const auto valid = [](const auto& entry) { return entry.source == PrefetchSource::File && entry.read.target.loader; };
        const auto first = std::find_if(plan.entries.begin(), plan.entries.end(), valid);
        if (first == plan.entries.end())
            return;
        const auto count = std::count_if(first, plan.entries.end(), valid);
        auto host = std::make_unique<HostBatch>();
        host->publication = plan.file_publication;
        const bool storage = host->publication == PrefetchPublication::HostStorage;
        const auto read_ahead = [&](const auto& entry) { return storage && entry.publication == PrefetchPublication::ReadAheadOnly; };
        const auto separate = std::count_if(first, plan.entries.end(), [&](const auto& entry) { return valid(entry) && read_ahead(entry); });
        host->context.reset(ggml_init({(count - separate) * ggml_tensor_overhead(), nullptr, true}));
        if (separate)
            host->read_ahead_context.reset(ggml_init({separate * ggml_tensor_overhead(), nullptr, true}));
        if (!host->context || (separate && !host->read_ahead_context))
            return;

        std::vector<ThreadedRead> targets;
        auto& upload = host->upload;
        ggml_backend_buffer_type_t storage_type = nullptr;
        targets.reserve(count);
        for (auto it = first; it != plan.entries.end(); ++it) {
            if (!valid(*it))
                continue;
            auto* state = it->state;
            if (it->publication == PrefetchPublication::HostStorage && !storage_type)
                storage_type = it->host_type;
            auto* tensor = ggml_dup_tensor((read_ahead(*it) ? host->read_ahead_context : host->context).get(), state->tensor);
            ggml_set_name(tensor, state->tensor->name);
            auto read = it->read;
            read.target.destination = tensor;
            targets.push_back(std::move(read));
            entries_.emplace(state, Entry{{PrefetchSource::File, it->publication}, tensor});
            if (resources.model)
                host->payload += ggml_nbytes(tensor);
            if (it->early_upload)
                upload.push_back(state);
        }
        auto read = detach_reads(std::move(targets), &host->sources, resources.model ? &resources.model->readers : nullptr);
        const auto backend = first->state->compute_backend;
        const auto pinned = sd_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        const auto cpu = ggml_backend_cpu_buffer_type();
        const auto scratch = plan.file_scratch;
        const bool dynamic_pin = sd_backend_uses_host_registration(backend);
        const bool use_pinned = !dynamic_pin && pinned && (storage ? storage_type == pinned : !upload.empty());
        const auto separate_bytes = context_bytes(cpu, host->read_ahead_context.get());

        if (resources.model) {
            // Read directly into Vulkan host storage to avoid restaging each layer on every step.
            const bool backend_host = sd_backend_is(backend, "CUDA") ||
                                      (sd_backend_is(backend, "Vulkan") && !sd_backend_is_amd_vulkan(ggml_backend_get_device(backend)));
            const auto preferred = use_pinned && backend_host ? pinned : cpu;
            const auto main = std::max(context_bytes(preferred, host->context.get()), context_bytes(cpu, host->context.get()));
            const auto limit = std::min(resources.model->remaining, MAX_WEIGHT_BLOCK_BYTES);
            if (main > limit || separate_bytes > limit - main || scratch > limit - main - separate_bytes) {
                erase_entries(PrefetchSource::File);
                return;
            }
            const auto charge = main + separate_bytes + scratch;
            host->planned = resources.reservations.plan_model(charge);
            host_ = std::move(host);
            // The reader only owns this batch and detached sources. It never
            // consults live tensor states, the store or phase scheduling data.
            auto task = [batch = host_.get(), &reservations = resources.reservations, read = std::move(read),
                         preferred, bytes = PrefetchReservations::ModelBytes{main, separate_bytes, scratch}] {
                return batch->read_model(reservations, preferred, bytes, read);
            };
            host_->read = resources.reader.enqueue(std::move(task), FileReadQueue::Priority::Model);
            resources.model->remaining -= charge;
            resources.model->queued += host_->payload;
            return;
        }

        std::vector<TensorState*> protected_states;
        if (plan.stream_file)
            host->pool = resources.pool;
        if (plan.reclaim_host) {
            for (const auto& entry : plan.entries)
                protected_states.push_back(entry.state);
        }
        auto allocate_host = [&](ggml_backend_buffer_type_t type) {
            const auto main = context_bytes(type, host->context.get());
            if (host->pool && (!scratch || policy.admit_host(scratch, 0)) && host->reuse(type, backend, main))
                return true;
            const auto bytes = main + std::min(separate_bytes, SIZE_MAX - main);
            return scratch <= MAX_WEIGHT_BLOCK_BYTES && bytes <= MAX_WEIGHT_BLOCK_BYTES - scratch &&
                   policy.admit_host(bytes + scratch, 0, plan.reclaim_host ? &protected_states : nullptr) && host->allocate(type);
        };
        if ((!use_pinned || !allocate_host(pinned)) && !allocate_host(cpu)) {
            erase_entries(PrefetchSource::File);
            return;
        }

        if (dynamic_pin && !upload.empty() && !sd_backend_is(backend, "ROCm"))
            policy.pin_host(*upload.front(), host->buffer.get(), host->pin);
        size_t bytes = 0, pageable = 0;
        for (auto* buffer : {host->buffer.get(), host->read_ahead_buffer.get()}) {
            if (!buffer)
                continue;
            const auto size = ggml_backend_buffer_get_size(buffer);
            bytes += size;
            if (ggml_backend_buffer_get_type(buffer) == cpu && (buffer != host->buffer.get() || !host->pin.registration))
                pageable += size;
        }
        // Separate reservations let an adopted buffer leave the count while read-ahead copies stay.
        host->memory = resources.reservations.reserve_host(ggml_backend_buffer_get_size(host->buffer.get()));
        if (host->read_ahead_buffer)
            host->read_ahead_memory = resources.reservations.reserve_host(ggml_backend_buffer_get_size(host->read_ahead_buffer.get()));
        host->reading_memory = resources.reservations.reserve_read(scratch, pageable);
        // AMD Vulkan keeps CPU parameters pageable to conserve GTT. Streaming
        // uploads can use the transfer queue's bounded pair of staging slots.
        const bool staged = host->pool && sd_backend_is_amd_vulkan(ggml_backend_get_device(backend));
        if (!dynamic_pin && !staged && ggml_backend_buffer_get_type(host->buffer.get()) != pinned)
            upload.clear();

        host_ = std::move(host);
        host_->read = resources.reader.enqueue([this, &uploader = resources.file_transfers, read = std::move(read), bytes, count, stats = segment_transfer_stats()] {
            const SegmentTransferScope scope(stats);
            const auto start = ggml_time_us();
            auto memory = std::move(host_->reading_memory);
            const auto ok = read();
            memory.reset();
            if (!ok)
                return false;
            const auto read_us = ggml_time_us() - start;
            const auto submitted = submit_file_upload(uploader);
            LOG_DEBUG("weight prefetch prefetched %.2f MiB from model files in %.2f ms (%zu tensors, %zu early uploads)",
                      bytes / (1024.0 * 1024.0), read_us / 1000.0, size_t(count), submitted);
            return true;
        });
    }

    size_t PrefetchJob::submit_file_upload(WeightTransfer& uploader) {
        std::unique_lock<std::mutex> lock(upload_mutex_);
        host_->ready = true;
        const auto file = std::find_if(uploads_.begin(), uploads_.end(), [](const auto& group) {
            return group->source == PrefetchSource::File;
        });
        if (file == uploads_.end())
            return 0;

        // prepare_uploads creates one destination for the entire file batch.
        auto* group = file->get();
        auto& staging = group->buffers.front();
        if (staging.previous_read) {
            // A revocation can detach this group during the wait. Only its
            // destruction must wait for the reader to stop using the buffer.
            std::lock_guard<std::mutex> wait(group->reader_wait);
            lock.unlock();
            ggml_backend_event_synchronize(staging.previous_read.get());
            staging.previous_read.reset();
            lock.lock();
            if (std::none_of(uploads_.begin(), uploads_.end(), [group](const auto& item) { return item.get() == group; }))
                return 0;
        }
        uploader.submit(group->transfer, upload_copies(*group));
        return staging.block->staged_tensors.size();
    }

    std::vector<ggml_tensor*> PrefetchJob::file_uploads(const PrefetchPolicy& policy, PrefetchBuffer* reuse) const {
        std::vector<ggml_tensor*> tensors;
        if (host_ && host_->read) {
            for (auto* state : host_->upload) {
                if (!policy.still_current(*state, entries_.at(state).expected))
                    return {};
                tensors.push_back(state->tensor);
            }
            // Quantized allocations may initialize padding before the previous reader finishes.
            if (reuse && host_->pool && !tensors.empty() &&
                std::none_of(tensors.begin(), tensors.end(), [](auto* t) { return ggml_is_quantized(t->type); })) {
                const auto type = ggml_backend_get_default_buffer_type(host_->upload.front()->compute_backend);
                const auto bytes = allocation_bytes(type, tensors.begin(), tensors.end(), [](auto* tensor) { return tensor; });
                if (bytes && bytes <= std::min(MAX_WEIGHT_BLOCK_BYTES, ggml_backend_buft_get_max_size(type))) {
                    reuse->type = type;
                    reuse->bytes = bytes;
                }
            }
        }
        return tensors;
    }

    void PrefetchJob::prepare_uploads(PrefetchPolicy& policy, PrefetchResources resources, const PrefetchPlan& plan,
                                      PrefetchBuffer& buffer, bool upload_file) {
        {
            std::lock_guard<std::mutex> lock(upload_mutex_);
            if (!prepare_resident(policy, resources, plan, buffer))
                erase_entries(PrefetchSource::Resident);
        }
        if (!upload_file)
            return;
        try_file_prefetch(*this, [&] {
            const auto& upload = host_->upload;
            const auto backend = upload.front()->compute_backend;
            const auto type = ggml_backend_get_default_buffer_type(backend);
            const auto bytes = allocation_bytes(type, upload.begin(), upload.end(), [](auto* state) { return state->tensor; });
            const auto commit = buffer.buffer ? 0 : device_commit(backend, bytes);
            if (!policy.admit_host(0, commit))
                return;
            auto queue = resources.file_transfers.queue_for(backend);
            if (!queue)
                return;
            auto group = std::make_unique<UploadGroup>(PrefetchSource::File, backend, queue);
            auto staging = allocate_staging(resources.reservations, backend, upload, &buffer);
            if (!staging.block)
                return;
            group->buffers.push_back(std::move(staging));

            // Keep distant HIP read-ahead batches pageable until they have a destination.
            if (sd_backend_is(backend, "ROCm"))
                policy.pin_host(*upload.front(), host_->buffer.get(), host_->pin);

            // A ready Vulkan batch can wait for the compute submission hook. Starting it
            // here would run the transfer during setup of the next read-ahead buffers.
            // Keep the lock inside the callback so drop_host() can join the reader on failure.
            std::lock_guard<std::mutex> lock(upload_mutex_);
            if (host_->ready) {
                group->ready_file = streams_file() || sd_backend_is(backend, "Vulkan");
                if (group->buffers.front().previous_read ||
                    (streams_file() && sd_backend_is_amd_vulkan(ggml_backend_get_device(backend))))
                    group->phase = UploadPhase::AfterCompute;
                if (!group->ready_file)
                    resources.file_transfers.submit(group->transfer, upload_copies(*group));
            }
            uploads_.push_back(std::move(group));
        });
    }

    std::vector<WeightTransfer::Copy> PrefetchJob::upload_copies(const UploadGroup& group) {
        std::vector<WeightTransfer::Copy> copies;
        for (const auto& staging : group.buffers) {
            for (const auto& [state, destination] : staging.block->staged_tensors) {
                auto& entry = entries_.at(state);
                if (group.source == PrefetchSource::File) {
                    copies.push_back({entry.host, nullptr, destination, host_->pin.registered_for(group.backend)});
                } else {
                    const auto* source = entry.merged ? &entry.merged->tensor : state->tensor;
                    entry.expected.epoch = entry.merged ? entry.merged->lora_epoch
                                                        : (state->loaded() ? state->storage_epoch() : UINT64_MAX);
                    const auto* pin = state->host_pin(entry.merged.get());
                    copies.push_back({source, state->params_backend(), destination, pin && pin->registered_for(group.backend)});
                }
            }
        }
        return copies;
    }

    void PrefetchJob::defer_release(PrefetchReservations& reservations, ggml_backend_t backend, PrefetchBuffer& buffer) {
        if (!buffer.buffer || !buffer.last_use || !sd_backend_is(backend, "Vulkan"))
            return;
        // A rejected handoff still occupies device memory but provides no weight copies.
        auto pending = std::make_unique<StagedBuffer>();
        pending->block = std::make_unique<ComputeStagingBlock>();
        pending->block->compute_backend = backend;
        pending->block->buffer = buffer.buffer.release();
        pending->previous_read = std::move(buffer.last_use);
        pending->memory = reservations.reserve_staging(*pending->block);
        deferred_release_ = std::move(pending);
    }

    bool PrefetchJob::submit(WeightTransfer& uploader, UploadPhase phase) {
        if (phase == UploadPhase::AfterCompute)
            deferred_release_.reset();
        for (const auto& group : uploads_) {
            // Other file groups belong to the reader, which may still be submitting them.
            if ((group->source != PrefetchSource::Resident && !group->ready_file) || group->transfer.submitted)
                continue;
            if (phase == UploadPhase::BeforeCompute && group->phase == UploadPhase::AfterCompute)
                return false;
            const auto copies = upload_copies(*group);
            for (const auto& staging : group->buffers) {
                if (!staging.previous_read)
                    continue;
                if (group->wait_on_device)
                    ggml_backend_event_wait(group->transfer.queue, staging.previous_read.get());
                else
                    ggml_backend_event_synchronize(staging.previous_read.get());
            }
            uploader.submit(group->transfer, copies);
            size_t bytes = 0;
            for (auto& staging : group->buffers) {
                staging.previous_read.reset();
                bytes += ggml_backend_buffer_get_size(staging.block->buffer);
            }
            LOG_DEBUG("weight prefetch queued segment prefetch (%6.2f MB, %zu tensors) to %s",
                      bytes / (1024.f * 1024.f), copies.size(), ggml_backend_name(group->backend));
        }
        return true;
    }

    bool PrefetchJob::wait_host() {
        if (!host_)
            return false;
        if (host_->read) {
            const auto start = ggml_time_us();
            try {
                host_->read_succeeded = host_->read.wait();
            } catch (const std::exception& error) {
                LOG_DEBUG("weight prefetch file prefetch failed: %s", error.what());
            } catch (...) {
                LOG_DEBUG("weight prefetch file prefetch failed with an unknown exception");
            }
            host_->read.reset();
            for (const auto& group : uploads_) {
                if (group->source == PrefetchSource::File)
                    WeightTransfer::wait(group->transfer);
            }
            LOG_DEBUG("weight prefetch waited %.2f ms for file prefetch", (ggml_time_us() - start) / 1000.0);
        }
        // A read can finish several segments before its use, and a batch outlives a failed
        // promotion, so every use checks the sources. If one changed, the ordinary load path
        // reads it again and reports the change.
        if (host_->read_succeeded &&
            !std::all_of(host_->sources.begin(), host_->sources.end(), ModelLoader::file_unchanged)) {
            LOG_DEBUG("weight prefetch discarded a file prefetch whose model source changed");
            host_->read_succeeded = false;
        }
        return host_->read_succeeded;
    }

    bool PrefetchJob::adopt_storage(WeightStore& store, const PrefetchPolicy& policy,
                                ggml_backend_buffer_t buffer, const LoadedTensors& tensors) {
        if (!std::all_of(tensors.begin(), tensors.end(), [&](const auto& pair) {
                return policy.still_current(*pair.first, entries_.at(pair.first).expected) &&
                       !pair.first->tensor->data && pair.second->buffer == buffer;
            }))
            return false;
        store.adopt_storage(buffer, tensors, host_ && host_->buffer.get() == buffer ? &host_->pin : nullptr);
        return true;
    }

    LoadedTensors PrefetchJob::file_tensors() const {
        LoadedTensors tensors;
        for (const auto& [state, entry] : entries_) {
            if (entry.expected.source == PrefetchSource::File && entry.expected.publication == PrefetchPublication::HostStorage)
                tensors.emplace_back(state, entry.host);
        }
        return tensors;
    }

    void PrefetchJob::release_adopted_buffer() {
        host_->buffer.release();
        host_->memory.reset();
    }

    void PrefetchJob::retire_adopted_host() {
        for (auto it = entries_.begin(); it != entries_.end();)
            it = it->second.expected.publication == PrefetchPublication::HostStorage ? entries_.erase(it) : std::next(it);
        host_->publication = PrefetchPublication::ReadAheadOnly;
        if (!host_->read_ahead_buffer)
            drop_host();
    }

    bool PrefetchJob::promote_host(WeightStore& store, const PrefetchPolicy& policy) {
        if (!host_ || host_->pool || host_->publication != PrefetchPublication::HostStorage || !uploads_.empty() ||
            !has_completed_host_read() || !wait_host() ||
            !adopt_storage(store, policy, host_->buffer.get(), file_tensors()))
            return false;
        release_adopted_buffer();
        retire_adopted_host();
        return true;
    }

    void PrefetchJob::commit(WeightStore& store, const PrefetchPolicy& policy, uint64_t epoch, ggml_backend_t consumer) {
        // A Vulkan device wait also opens a transfer command buffer. In a mixed batch
        // it can order this segment behind the next file upload. We already have to
        // wait on the host for the file buffer before publishing it.
        const bool mixed_vulkan = host_ && consumer && sd_backend_is(consumer, "Vulkan") &&
                                  std::any_of(uploads_.begin(), uploads_.end(), [](const auto& group) {
                                      return group->source == PrefetchSource::File;
                                  });
        for (const auto& group : uploads_) {
            if (group->source != PrefetchSource::Resident)
                continue;
            // The host allocation must retain the upload event until it can be freed.
            const bool ordered = !mixed_vulkan && consumer == group->backend && group->transfer.event && ggml_backend_supports_device_event_wait(consumer) &&
                                 std::all_of(group->buffers.begin(), group->buffers.end(), [&](const auto& staging) {
                                     const auto& tensors = staging.block->staged_tensors;
                                     return std::all_of(tensors.begin(), tensors.end(), [&](const auto& item) {
                                         auto* state = item.first;
                                         if (const auto& merged = entries_.at(state).merged)
                                             return merged->pin && ggml_backend_buffer_is_host(merged->tensor.buffer);
                                         const auto* storage = state->storage_copy();
                                         return storage && !storage->shared && storage->buffer &&
                                                storage->buffer == state->tensor->buffer && ggml_backend_buffer_is_host(storage->buffer);
                                     });
                                 });
            if (!ordered) {
                WeightTransfer::wait(group->transfer);
                continue;
            }
            ggml_backend_event_wait(group->backend, group->transfer.event.get());
            for (const auto& staging : group->buffers) {
                for (const auto& pair : staging.block->staged_tensors) {
                    auto* pin = pair.first->host_pin(entries_.at(pair.first).merged.get());
                    if (pin->upload_queue != group->transfer.queue)
                        pin->wait_upload();
                    pin->upload_queue = group->transfer.queue;
                    pin->upload       = group->transfer.event;
                }
            }
        }
        if (host_ && !wait_host())
            drop_host();

        // Validate every copy in a group together, including INT8 weights and their scales.
        const auto current = [&](const UploadGroup& group) {
            return std::all_of(group.buffers.begin(), group.buffers.end(), [&](const auto& staging) {
                const auto& tensors = staging.block->staged_tensors;
                return std::all_of(tensors.begin(), tensors.end(), [&](const auto& item) {
                    return policy.still_current(*item.first, entries_.at(item.first).expected);
                });
            });
        };
        const auto file = std::find_if(uploads_.begin(), uploads_.end(), [](const auto& group) {
            return group->source == PrefetchSource::File;
        });
        const bool file_current = file != uploads_.end() && current(**file);
        const auto publication = host_ ? host_->publication : PrefetchPublication::ReadAheadOnly;
        // A streamed upload may still become permanent storage. Only the
        // host buffer left over after publication can return to the pool.
        const bool reload = publication == PrefetchPublication::DeviceStorage &&
                            std::any_of(host_->upload.begin(), host_->upload.end(), [](const auto* state) {
                                return state->last_use_epoch != 0;
                            });
        const bool transient = file_current && streams_file() && (reload || !policy.retain_file_storage(host_->bytes()));
        // Keep host originals bound before publishing compute copies, which swap tensor bindings.
        const bool host_bound = !transient && publication == PrefetchPublication::HostStorage &&
                                adopt_storage(store, policy, host_->buffer.get(), file_tensors());
        if (host_bound)
            release_adopted_buffer();
        const bool publish_file = file_current && (transient || publication != PrefetchPublication::HostStorage || host_bound);

        for (auto& group : uploads_) {
            const bool from_file = group->source == PrefetchSource::File;
            const bool publishable = from_file ? publish_file : current(*group);
            if (!publishable)
                continue;
            for (auto& staging : group->buffers) {
                auto& block = staging.block;
                const auto& tensors = block->staged_tensors;
                if (from_file && !transient && publication == PrefetchPublication::DeviceStorage) {
                    if (!adopt_storage(store, policy, block->buffer, tensors))
                        continue;
                    LOG_DEBUG("weight prefetch activated %.2f MiB of prefetched params on %s",
                              ggml_backend_buffer_get_size(block->buffer) / (1024.f * 1024.f), ggml_backend_name(group->backend));
                    block->buffer = nullptr;
                    for (const auto& [state, _] : tensors)
                        entries_.erase(state);
                    continue;
                }
                std::vector<uint64_t> epochs;
                epochs.reserve(tensors.size());
                for (const auto& [state, _] : tensors) {
                    epochs.push_back(entries_.at(state).expected.epoch);
                    if (from_file)
                        entries_.erase(state);
                }
                block->upload = group->transfer.event;
                store.commit_compute(std::move(block), epochs, epoch);
            }
            // An abandoned group still waits in its destructor. The store owns
            // both sides of a successfully published device transfer.
            if (!from_file)
                group->transfer = {};
        }
        uploads_.clear();
        erase_entries(PrefetchSource::Resident);
        if (file_current && streams_file() && !host_bound && entries_.empty()) {
            // Limit idle registrations even when a large RAM budget let us read the whole graph ahead.
            size_t bytes = host_->bytes();
            for (const auto& slot : *host_->pool)
                bytes += slot.bytes();
            while (bytes > 2 * MAX_WEIGHT_BLOCK_BYTES && !host_->pool->empty()) {
                bytes -= host_->pool->front().bytes();
                host_->pool->pop_front();
            }
            host_->pool->push_back(std::move(*host_));
        }
        if (host_bound)
            retire_adopted_host();
        else if (entries_.empty())
            drop_host();
    }

    bool PrefetchJob::has_device(ggml_backend_t backend) const {
        return std::any_of(uploads_.begin(), uploads_.end(), [&](const auto& group) { return same_device(group->backend, backend); });
    }

    size_t PrefetchJob::device_staging(ggml_backend_t backend, std::map<const TensorState*, size_t>& copies) const {
        std::lock_guard<std::mutex> lock(upload_mutex_);
        size_t bytes = 0;
        for (const auto& group : uploads_) {
            if (!same_device(group->backend, backend))
                continue;
            for (const auto& staged : group->buffers) {
                if (!staged.block || ggml_backend_buffer_is_host(staged.block->buffer))
                    continue;
                bytes += std::min(ggml_backend_buffer_get_size(staged.block->buffer), SIZE_MAX - bytes);
                for (const auto& [state, _] : staged.block->staged_tensors)
                    ++copies[state];
            }
        }
        return bytes;
    }

    bool PrefetchJob::revoke_device(ggml_backend_t backend) {
        return drop_uploads([&](const auto& group) { return same_device(group.backend, backend); });
    }

    void PrefetchJob::drop_host() {
        if (host_)
            host_->read.reset();
        drop_uploads([](const auto& group) { return group.source == PrefetchSource::File; });
        host_.reset();
        erase_entries(PrefetchSource::File);
    }

    bool PrefetchJob::has_host_staging() const {
        return std::any_of(uploads_.begin(), uploads_.end(), [](const auto& group) {
            return group->source == PrefetchSource::Resident && ggml_backend_buffer_is_host(group->buffers.front().block->buffer);
        });
    }

    bool PrefetchJob::drop_host_staging() {
        return drop_uploads([](const auto& group) {
            return group.source == PrefetchSource::Resident && ggml_backend_buffer_is_host(group.buffers.front().block->buffer);
        });
    }

    bool PrefetchJob::drop_uploads(const std::function<bool(const UploadGroup&)>& matches) {
        std::unique_ptr<UploadGroup> file, resident;
        {
            std::lock_guard<std::mutex> lock(upload_mutex_);
            for (auto it = uploads_.begin(); it != uploads_.end();) {
                if (!matches(**it)) {
                    ++it;
                    continue;
                }
                auto& removed = (*it)->source == PrefetchSource::File ? file : resident;
                removed = std::move(*it);
                it = uploads_.erase(it);
            }
        }
        if (resident) {
            // The transfer may still be reading merged weights held by entries_.
            WeightTransfer::wait(resident->transfer);
            std::lock_guard<std::mutex> lock(upload_mutex_);
            erase_entries(PrefetchSource::Resident);
        }
        if (file) {
            // Join only the reader of the detached destination, outside upload_mutex_.
            std::lock_guard<std::mutex> wait(file->reader_wait);
        }
        return file || resident;
    }

    bool PrefetchJob::has_completed_host_read() const { return host_ && !host_->read.pending(); }

    bool PrefetchJob::has_queued_host_read() const { return host_ && host_->read.queued(); }

    bool PrefetchJob::release_model_read(bool wait) {
        return !host_ || host_->read.reset(wait);
    }

    size_t PrefetchJob::ready_model_bytes() const {
        // The ticket publishes the reader's writes to the batch, including ready.
        return has_completed_host_read() && host_->ready ? host_->payload : 0;
    }

    const ggml_tensor* PrefetchJob::host_copy(const TensorState& state) const {
        if (!host_ || !host_->read_succeeded)
            return nullptr;
        const auto it = entries_.find(const_cast<TensorState*>(&state));
        return it == entries_.end() ? nullptr : it->second.host;
    }

    bool PrefetchJob::consumed() const {
        return !references([](auto* state) { return !state->loaded() && !state->staged(); });
    }

    bool PrefetchJob::references(const std::function<bool(TensorState*)>& matches) const {
        return std::any_of(entries_.begin(), entries_.end(), [&](const auto& entry) { return matches(entry.first); });
    }

    void PrefetchJob::collect_protected(std::unordered_set<TensorState*>& states) const {
        for (const auto& entry : entries_)
            states.insert(entry.first);
    }

    void PrefetchJob::erase_entries(PrefetchSource source) {
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->second.expected.source == source)
                it = entries_.erase(it);
            else
                ++it;
        }
    }

}

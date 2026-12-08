#include "weights/weight_reader.h"

#include <algorithm>
#include <iterator>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>

#include "core/progress.h"

namespace sd::weights {
    namespace {
        using ReadGroup = std::tuple<ModelLoader*, ModelLoader::FileId, SDVersion, bool>;
        using ReadBatch = std::map<std::string, std::vector<ggml_tensor*>>;

        bool read_batch(const ReadGroup& group, ReadBatch& batch, bool log_progress) {
            std::set<std::string> names, loaded;
            std::mutex mutex;
            for (const auto& entry : batch)
                names.insert(entry.first);
            auto callback = [&](const TensorStorage& source, ggml_tensor** dst) {
                *dst       = nullptr;
                auto found = batch.find(source.name);
                if (found == batch.end())
                    return true;
                *dst = found->second.front();
                std::lock_guard<std::mutex> lock(mutex);
                loaded.insert(source.name);
                return true;
            };
            const auto [loader, file, version, use_mmap] = group;
            const bool success                           = file == 0 ? loader->load_tensors(callback, use_mmap, &names, log_progress)
                                                                     : loader->load_file_tensors(file, version, callback, names, use_mmap);
            if (!success || loaded != names)
                return false;
            for (auto& entry : batch) {
                auto* first = entry.second.front();
                for (auto* tensor : entry.second) {
                    // File mappings already contain the weight and may be read-only.
                    if (tensor != first && !loader->is_mmap_buffer(tensor->buffer)) {
                        ggml_backend_tensor_copy(first, tensor);
                        record_weight_upload(first, tensor);
                    }
                }
            }
            return true;
        }

        // Assembles a device tensor from its parts in RAM and uploads it once, including for
        // row-split buffers.
        bool read_device_parts(const ReadTarget& target) {
            const auto& sources = *target.sources;
            auto ctx            = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
                ggml_init({sources.size() * ggml_tensor_overhead(), nullptr, true}), ggml_free);
            if (!ctx)
                return false;
            const size_t size = ggml_nbytes(target.destination);
            std::vector<uint8_t> buffer(size);
            ReadBatch batch;
            size_t offset = 0;
            for (const auto& source : sources) {
                auto* part             = ggml_new_tensor(ctx.get(), target.destination->type, source.n_dims, source.ne);
                const size_t part_size = ggml_nbytes(part);
                if (part_size > size - offset)
                    return false;
                part->data = buffer.data() + offset;
                batch[source.name].push_back(part);
                offset += part_size;
            }
            if (offset != size)
                return false;
            if (!read_batch({target.loader, target.file, target.version, target.use_mmap}, batch, false))
                return false;
            ggml_backend_tensor_set(target.destination, buffer.data(), 0, size);
            if (const auto& stats = segment_transfer_stats())
                stats->upload_bytes.fetch_add(size, std::memory_order_relaxed);
            return true;
        }
    }

    bool read_weights(const std::vector<ReadTarget>& targets, bool log_progress) {
        std::map<ReadGroup, std::vector<ReadBatch>> groups;
        size_t part_count = 0;
        for (const auto& target : targets) {
            if (!target.loader || !target.destination)
                return false;
            if (target.sources && target.sources->size() > 1 && ggml_backend_buffer_is_host(target.destination->buffer))
                part_count += target.sources->size();
        }
        auto parts_ctx = std::unique_ptr<ggml_context, decltype(&ggml_free)>(
            part_count > 0 ? ggml_init({part_count * ggml_tensor_overhead(), nullptr, true}) : nullptr, ggml_free);
        if (part_count > 0 && !parts_ctx)
            return false;
        auto add_destination = [&](const ReadTarget& target, const std::string& name, ggml_tensor* tensor) {
            auto& batches = groups[{target.loader, target.file, target.version, target.use_mmap}];
            // The loader supplies one destination per name; incompatible destinations need another batch.
            auto batch = std::find_if(batches.begin(), batches.end(), [&](const ReadBatch& candidate) {
                auto found = candidate.find(name);
                return found == candidate.end() ||
                       (found->second.front()->type == tensor->type && ggml_are_same_shape(found->second.front(), tensor));
            });
            if (batch == batches.end()) {
                batches.emplace_back();
                batch = std::prev(batches.end());
            }
            (*batch)[name].push_back(tensor);
        };
        for (const auto& target : targets) {
            if (!target.sources || target.sources->size() <= 1) {
                add_destination(target, target.name, target.destination);
                continue;
            }
            if (!ggml_backend_buffer_is_host(target.destination->buffer)) {
                if (!read_device_parts(target))
                    return false;
                continue;
            }
            // Host parts are read straight into their slices of the destination.
            const size_t size = ggml_nbytes(target.destination);
            size_t offset     = 0;
            for (const auto& source : *target.sources) {
                auto* part             = ggml_new_tensor(parts_ctx.get(), target.destination->type, source.n_dims, source.ne);
                const size_t part_size = ggml_nbytes(part);
                if (part_size > size - offset)
                    return false;
                part->data   = static_cast<uint8_t*>(target.destination->data) + offset;
                part->buffer = target.destination->buffer;
                add_destination(target, source.name, part);
                offset += part_size;
            }
            if (offset != size)
                return false;
        }
        for (auto& [group, batches] : groups) {
            for (auto& batch : batches) {
                if (!read_batch(group, batch, log_progress))
                    return false;
            }
        }
        return true;
    }

    std::vector<MmapTensorStore> map_weights(ModelLoader& loader,
                                             std::map<std::string, ggml_tensor*>& tensors,
                                             bool writable,
                                             ggml_backend_dev_t device) {
        return loader.mmap_tensors(tensors, {}, writable, device);
    }
}

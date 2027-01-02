#include "gguf_io.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/util.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "gguf_reader_ext.h"

struct GGUFMetadataKV {
    std::string key;
    std::string value;
};

struct GGUFWriteTensorMeta {
    std::string name;
    ggml_type type            = GGML_TYPE_F32;
    int n_dims                = 0;
    int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    uint64_t nbytes           = 0;
    uint64_t relative_offset  = 0;
};

static void set_error(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

// Like ggml_n_dims(), but preserves zero-sized dimensions (ne[i] == 0) instead
// of dropping them alongside trailing singleton dimensions.
static int effective_gguf_n_dims(const int64_t* ne) {
    for (int i = GGML_MAX_DIMS - 1; i >= 1; --i) {
        if (ne[i] != 1) {
            return i + 1;
        }
    }
    return 1;
}

static void append_u32_le(std::vector<uint8_t>& buf, uint32_t value) {
    for (int i = 0; i < 4; ++i) {
        buf.push_back(static_cast<uint8_t>((value >> (8 * i)) & 0xFFu));
    }
}

static void append_i32_le(std::vector<uint8_t>& buf, int32_t value) {
    append_u32_le(buf, static_cast<uint32_t>(value));
}

static void append_u64_le(std::vector<uint8_t>& buf, uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<uint8_t>((value >> (8 * i)) & 0xFFu));
    }
}

static void append_i64_le(std::vector<uint8_t>& buf, int64_t value) {
    append_u64_le(buf, static_cast<uint64_t>(value));
}

static void append_gguf_string(std::vector<uint8_t>& buf, const std::string& value) {
    append_u64_le(buf, static_cast<uint64_t>(value.size()));
    buf.insert(buf.end(), value.begin(), value.end());
}

static bool validate_and_layout_gguf_tensors(std::vector<GGUFWriteTensorMeta>& entries,
                                             uint64_t& total_data_size,
                                             std::string* error) {
    constexpr uint64_t alignment = GGUF_DEFAULT_ALIGNMENT;
    std::unordered_set<std::string> seen_names;
    seen_names.reserve(entries.size());

    uint64_t running_offset = 0;
    for (GGUFWriteTensorMeta& entry : entries) {
        if (entry.name.find('\0') != std::string::npos) {
            set_error(error, "GGUF tensor name contains a NUL byte");
            return false;
        }
        if (!seen_names.insert(entry.name).second) {
            set_error(error, "duplicate GGUF tensor name '" + entry.name + "'");
            return false;
        }
        if (entry.n_dims < 1 || entry.n_dims > GGML_MAX_DIMS) {
            set_error(error, "unsupported tensor dims for GGUF tensor '" + entry.name + "'");
            return false;
        }
        if (static_cast<unsigned>(entry.type) >= GGML_TYPE_COUNT) {
            set_error(error, "unsupported GGUF tensor type for tensor '" + entry.name + "'");
            return false;
        }
        const int64_t blck_size = ggml_blck_size(entry.type);
        const size_t type_size  = ggml_type_size(entry.type);
        if (blck_size <= 0 || type_size == 0) {
            set_error(error, "unsupported GGUF tensor type for tensor '" + entry.name + "'");
            return false;
        }

        bool has_zero = false;
        for (int j = 0; j < entry.n_dims; ++j) {
            if (entry.ne[j] < 0) {
                set_error(error, "negative tensor dimension for GGUF tensor '" + entry.name + "'");
                return false;
            }
            if (entry.ne[j] == 0) {
                has_zero = true;
            }
        }
        if (entry.ne[0] % blck_size != 0) {
            set_error(error, "GGUF tensor '" + entry.name + "' row size is not divisible by block size");
            return false;
        }

        uint64_t elements = has_zero ? 0 : 1;
        if (!has_zero) {
            for (int j = 0; j < entry.n_dims; ++j) {
                const uint64_t dim = static_cast<uint64_t>(entry.ne[j]);
                if (dim > static_cast<uint64_t>(INT64_MAX) / elements) {
                    set_error(error, "tensor element count overflow for GGUF tensor '" + entry.name + "'");
                    return false;
                }
                elements *= dim;
            }
        } else if (entry.ne[0] != 0) {
            uint64_t product = static_cast<uint64_t>(entry.ne[0]);
            for (int j = 1; j < entry.n_dims; ++j) {
                if (entry.ne[j] <= 1) {
                    continue;
                }
                const uint64_t dim = static_cast<uint64_t>(entry.ne[j]);
                if (dim > static_cast<uint64_t>(INT64_MAX) / product) {
                    set_error(error, "empty tensor dimensions overflow for GGUF tensor '" + entry.name + "'");
                    return false;
                }
                product *= dim;
            }
        }

        const uint64_t n_blocks = elements / static_cast<uint64_t>(blck_size);
        if (n_blocks > static_cast<uint64_t>(SIZE_MAX) / static_cast<uint64_t>(type_size)) {
            set_error(error, "tensor byte size overflow for GGUF tensor '" + entry.name + "'");
            return false;
        }
        const uint64_t nbytes = n_blocks * static_cast<uint64_t>(type_size);
        if (nbytes > UINT64_MAX - (alignment - 1)) {
            set_error(error, "tensor padded size overflow for GGUF tensor '" + entry.name + "'");
            return false;
        }
        const uint64_t padded_size = GGML_PAD(nbytes, alignment);
        if (running_offset > UINT64_MAX - padded_size) {
            set_error(error, "GGUF data offset overflow at tensor '" + entry.name + "'");
            return false;
        }

        entry.nbytes          = nbytes;
        entry.relative_offset = running_offset;
        running_offset += padded_size;
    }

    total_data_size = running_offset;
    return true;
}

// Serialize GGUF v3 metadata directly so each tensor retains its actual n_dims.
// Upstream ggml's gguf_write_to_file_ptr() always writes GGML_MAX_DIMS (4)
// dimensions padded with trailing 1s because ggml_tensor does not store n_dims,
// which breaks external GGUF consumers (such as ComfyUI-GGUF) that infer tensor
// ranks directly from the stored GGUF shape.
static bool build_gguf_metadata(const std::vector<GGUFMetadataKV>& kvs,
                                std::vector<GGUFWriteTensorMeta>& entries,
                                std::vector<uint8_t>& header,
                                std::vector<uint64_t>& tensor_offsets,
                                uint64_t& total_file_size,
                                std::string* error) {
    for (const GGUFMetadataKV& kv : kvs) {
        if (kv.key.find('\0') != std::string::npos) {
            set_error(error, "GGUF metadata key contains a NUL byte");
            return false;
        }
    }

    uint64_t total_data_size = 0;
    if (!validate_and_layout_gguf_tensors(entries, total_data_size, error)) {
        return false;
    }

    constexpr uint64_t alignment = GGUF_DEFAULT_ALIGNMENT;
    header.clear();
    header.insert(header.end(), GGUF_MAGIC, GGUF_MAGIC + 4);
    append_u32_le(header, GGUF_VERSION);
    append_i64_le(header, static_cast<int64_t>(entries.size()));
    append_i64_le(header, static_cast<int64_t>(kvs.size()));

    for (const GGUFMetadataKV& kv : kvs) {
        append_gguf_string(header, kv.key);
        append_i32_le(header, static_cast<int32_t>(GGUF_TYPE_STRING));
        append_gguf_string(header, kv.value);
    }

    for (const GGUFWriteTensorMeta& entry : entries) {
        append_gguf_string(header, entry.name);
        append_u32_le(header, static_cast<uint32_t>(entry.n_dims));
        for (int j = 0; j < entry.n_dims; ++j) {
            append_i64_le(header, entry.ne[j]);
        }
        append_i32_le(header, static_cast<int32_t>(entry.type));
        append_u64_le(header, entry.relative_offset);
    }

    const size_t pad_bytes = (static_cast<size_t>(alignment) - (header.size() % static_cast<size_t>(alignment))) %
                             static_cast<size_t>(alignment);
    header.insert(header.end(), pad_bytes, 0);

    const uint64_t data_start = static_cast<uint64_t>(header.size());
    if (data_start > UINT64_MAX - total_data_size) {
        set_error(error, "GGUF total file size overflow");
        return false;
    }

    tensor_offsets.resize(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        tensor_offsets[i] = data_start + entries[i].relative_offset;
    }
    total_file_size = data_start + total_data_size;
    return true;
}

bool is_gguf_file(const std::string& file_path) {
    std::ifstream file(std::filesystem::u8path(file_path), std::ios::binary);
    if (!file.is_open()) {
        return false;
    }

    char magic[4];

    file.read(magic, sizeof(magic));
    if (!file) {
        return false;
    }
    for (uint32_t i = 0; i < sizeof(magic); i++) {
        if (magic[i] != GGUF_MAGIC[i]) {
            return false;
        }
    }

    return true;
}

bool read_gguf_file(const std::string& file_path,
                    std::vector<TensorStorage>& tensor_storages,
                    std::string* error) {
    tensor_storages.clear();

    gguf_context* ctx_gguf_ = nullptr;
    ggml_context* ctx_meta_ = nullptr;

    GGUFReader gguf_reader;
    bool probe_ok = gguf_reader.load(file_path);

    if (!probe_ok || !gguf_reader.has_tensors_beyond_ggml_limits()) {
        ctx_gguf_ = gguf_init_from_file(file_path.c_str(), {true, &ctx_meta_});
    }
    if (!ctx_gguf_) {
        if (!probe_ok && !gguf_reader.load(file_path)) {
            set_error(error, "failed to open '" + file_path + "' with GGUFReader");
            return false;
        }

        size_t data_offset = gguf_reader.data_offset();
        for (const auto& gguf_tensor_info : gguf_reader.tensors()) {
#ifdef SD_USE_UPSTREAM_GGML
            if (static_cast<int>(gguf_tensor_info.type) == SD_TYPE_F8_E4M3 ||
                static_cast<int>(gguf_tensor_info.type) == SD_TYPE_F8_E5M2) {
                set_error(error, "FP8 is not supported by this ggml build (tensor '" + gguf_tensor_info.name + "')");
                return false;
            }
#endif
            if (static_cast<unsigned>(gguf_tensor_info.type) >= GGML_TYPE_COUNT ||
                ggml_get_type_traits(gguf_tensor_info.type)->type_size == 0) {
                set_error(error, "unsupported GGUF tensor type (tensor '" + gguf_tensor_info.name + "')");
                return false;
            }
            TensorStorage tensor_storage(
                gguf_tensor_info.name,
                gguf_tensor_info.type,
                gguf_tensor_info.shape.data(),
                static_cast<int>(gguf_tensor_info.shape.size()),
                0,
                data_offset + gguf_tensor_info.offset);

            tensor_storages.push_back(tensor_storage);
        }

        return true;
    }

    int n_tensors = static_cast<int>(gguf_get_n_tensors(ctx_gguf_));

    size_t data_offset = gguf_get_data_offset(ctx_gguf_);
    for (int i = 0; i < n_tensors; i++) {
        std::string name   = gguf_get_tensor_name(ctx_gguf_, i);
        ggml_tensor* dummy = ggml_get_tensor(ctx_meta_, name.c_str());
        size_t offset      = data_offset + gguf_get_tensor_offset(ctx_gguf_, i);

        TensorStorage tensor_storage(name, dummy->type, dummy->ne, effective_gguf_n_dims(dummy->ne), 0, offset);

        if (ggml_nbytes(dummy) != tensor_storage.nbytes()) {
            gguf_free(ctx_gguf_);
            ggml_free(ctx_meta_);
            set_error(error, "size mismatch for tensor '" + name + "'");
            return false;
        }

        tensor_storages.push_back(tensor_storage);
    }

    gguf_free(ctx_gguf_);
    ggml_free(ctx_meta_);

    return true;
}

bool write_gguf_file(const std::string& file_path,
                     const std::vector<TensorWriteInfo>& tensors,
                     std::string* error) {
    std::vector<GGUFWriteTensorMeta> entries;
    entries.reserve(tensors.size());
    for (const TensorWriteInfo& write_tensor : tensors) {
        ggml_tensor* tensor = write_tensor.tensor;
        if (tensor == nullptr) {
            set_error(error, "null tensor cannot be written to GGUF");
            return false;
        }
        const std::string name = ggml_get_name(tensor);
        if (!ggml_is_contiguous(tensor)) {
            set_error(error, "non-contiguous tensor '" + name + "' cannot be written to GGUF");
            return false;
        }
        if (write_tensor.n_dims < 0 || write_tensor.n_dims > GGML_MAX_DIMS) {
            set_error(error, "unsupported tensor dims for GGUF tensor '" + name + "'");
            return false;
        }

        GGUFWriteTensorMeta entry;
        entry.name = name;
        entry.type = tensor->type;
        if (write_tensor.n_dims > 0) {
            for (int j = 0; j < write_tensor.n_dims; ++j) {
                if (write_tensor.ne[j] != tensor->ne[j]) {
                    set_error(error, "tensor shape mismatch for GGUF tensor '" + name + "'");
                    return false;
                }
                entry.ne[j] = write_tensor.ne[j];
            }
            for (int j = write_tensor.n_dims; j < GGML_MAX_DIMS; ++j) {
                if (tensor->ne[j] != 1) {
                    set_error(error, "tensor shape mismatch for GGUF tensor '" + name + "'");
                    return false;
                }
            }
            entry.n_dims = write_tensor.n_dims;
        } else {
            entry.n_dims = effective_gguf_n_dims(tensor->ne);
            for (int j = 0; j < entry.n_dims; ++j) {
                entry.ne[j] = tensor->ne[j];
            }
        }
        entries.push_back(std::move(entry));
    }

    std::vector<uint8_t> header;
    std::vector<uint64_t> tensor_offsets;
    uint64_t total_file_size = 0;
    if (!build_gguf_metadata({}, entries, header, tensor_offsets, total_file_size, error)) {
        return false;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        const ggml_tensor* tensor = tensors[i].tensor;
        if (entries[i].nbytes != static_cast<uint64_t>(ggml_nbytes(tensor))) {
            set_error(error, "size mismatch for GGUF tensor '" + entries[i].name + "'");
            return false;
        }
        if (entries[i].nbytes > 0 &&
            (tensor->buffer == nullptr || ggml_backend_buffer_is_host(tensor->buffer)) &&
            tensor->data == nullptr) {
            set_error(error, "unallocated tensor '" + entries[i].name + "' cannot be written to GGUF");
            return false;
        }
    }

    LOG_INFO("trying to save tensors to %s", file_path.c_str());
    std::ofstream file(std::filesystem::u8path(file_path), std::ios::binary | std::ios::trunc);
    if (!file.is_open()) {
        set_error(error, "failed to open output file '" + file_path + "'");
        return false;
    }

    file.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    if (!file) {
        set_error(error, "failed to write GGUF metadata to '" + file_path + "'");
        return false;
    }

    static constexpr uint8_t zero_pad[GGUF_DEFAULT_ALIGNMENT] = {};
    for (size_t i = 0; i < tensors.size(); ++i) {
        const ggml_tensor* tensor = tensors[i].tensor;
        const size_t nbytes       = static_cast<size_t>(entries[i].nbytes);
        if (nbytes > 0) {
            if (tensor->buffer != nullptr && !ggml_backend_buffer_is_host(tensor->buffer)) {
                std::vector<uint8_t> tmp(nbytes);
                ggml_backend_tensor_get(tensor, tmp.data(), 0, nbytes);
                file.write(reinterpret_cast<const char*>(tmp.data()), static_cast<std::streamsize>(nbytes));
            } else {
                file.write(reinterpret_cast<const char*>(tensor->data), static_cast<std::streamsize>(nbytes));
            }
            const size_t pad_bytes = (GGUF_DEFAULT_ALIGNMENT - (nbytes % GGUF_DEFAULT_ALIGNMENT)) %
                                     GGUF_DEFAULT_ALIGNMENT;
            if (pad_bytes > 0) {
                file.write(reinterpret_cast<const char*>(zero_pad), static_cast<std::streamsize>(pad_bytes));
            }
            if (!file) {
                set_error(error, "failed to write GGUF tensor '" + entries[i].name + "' to '" + file_path + "'");
                return false;
            }
        }
    }

    file.flush();
    if (!file) {
        set_error(error, "failed to flush GGUF file '" + file_path + "'");
        return false;
    }
    return true;
}

GGUFStreamingWriter::~GGUFStreamingWriter() {
    close();
}

bool GGUFStreamingWriter::write_metadata(const std::string& file_path,
                                         const std::vector<TensorWritePlan>& tensors,
                                         std::string* error) {
    close();

    std::vector<GGUFWriteTensorMeta> entries;
    entries.reserve(tensors.size());
    for (const TensorWritePlan& plan : tensors) {
        if (plan.n_dims < 1 || plan.n_dims > GGML_MAX_DIMS) {
            set_error(error, "unsupported tensor dims for GGUF tensor '" + plan.name + "'");
            return false;
        }
        for (int j = plan.n_dims; j < SD_MAX_DIMS; ++j) {
            if (plan.ne[j] != 1) {
                set_error(error, "non-unit trailing dimension beyond n_dims for GGUF tensor '" + plan.name + "'");
                return false;
            }
        }
        GGUFWriteTensorMeta entry;
        entry.name   = plan.name;
        entry.type   = plan.type;
        entry.n_dims = plan.n_dims;
        for (int j = 0; j < plan.n_dims; ++j) {
            entry.ne[j] = plan.ne[j];
        }
        entries.push_back(std::move(entry));
    }

    const std::vector<GGUFMetadataKV> kvs = {
        {"converter.name", "stable-diffusion.cpp"},
        {"converter.url", "https://github.com/leejet/stable-diffusion.cpp"},
    };

    std::vector<uint8_t> header;
    std::vector<uint64_t> tensor_offsets;
    uint64_t total_file_size = 0;
    if (!build_gguf_metadata(kvs, entries, header, tensor_offsets, total_file_size, error)) {
        return false;
    }

    LOG_INFO("trying to save tensors to %s", file_path.c_str());
    std::ofstream file(std::filesystem::u8path(file_path), std::ios::binary | std::ios::trunc);
    if (!file.is_open()) {
        set_error(error, "failed to open output file '" + file_path + "'");
        return false;
    }

    file.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    file.flush();
    if (!file) {
        set_error(error, "failed to write GGUF metadata to '" + file_path + "'");
        return false;
    }

    tensors_        = tensors;
    tensor_offsets_ = std::move(tensor_offsets);
    file_size_      = total_file_size;
    return true;
}

bool GGUFStreamingWriter::write_tensor(std::ostream& output,
                                       size_t tensor_index,
                                       const uint8_t* data,
                                       size_t size,
                                       std::string* error) const {
    if (tensor_index >= tensors_.size() || tensor_index >= tensor_offsets_.size()) {
        set_error(error, "invalid GGUF tensor index");
        return false;
    }
    const TensorWritePlan& plan = tensors_[tensor_index];
    if (size != plan.nbytes()) {
        set_error(error, "size mismatch while writing tensor '" + plan.name + "'");
        return false;
    }
    return write_range(output, tensor_index, 0, data, size, error);
}

bool GGUFStreamingWriter::write_range(std::ostream& output, size_t tensor_index, uint64_t offset, const uint8_t* data, size_t size, std::string* error) const {
    if (tensor_index >= tensors_.size() || tensor_index >= tensor_offsets_.size() ||
        offset > tensors_[tensor_index].nbytes() || size > tensors_[tensor_index].nbytes() - offset) {
        set_error(error, "invalid GGUF tensor range");
        return false;
    }
    const auto& plan = tensors_[tensor_index];
    output.seekp(static_cast<std::streamoff>(tensor_offsets_[tensor_index] + offset), std::ios::beg);
    if (!output) {
        set_error(error, "failed to seek output for tensor '" + plan.name + "'");
        return false;
    }
    if (size > 0) {
        output.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    }
    if (!output) {
        set_error(error, "failed to write tensor '" + plan.name + "'");
        return false;
    }
    return true;
}

uint64_t GGUFStreamingWriter::file_size() const {
    return file_size_;
}

void GGUFStreamingWriter::close() {
    tensor_offsets_.clear();
    tensors_.clear();
    file_size_ = 0;
}

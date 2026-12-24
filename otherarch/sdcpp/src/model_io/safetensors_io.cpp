#include "safetensors_io.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "binary_io.h"
#include "core/util.h"
#include "json.hpp"
#include "model_io/kcpp_sdcpp_quantized_safetensors.hpp"

namespace fs = std::filesystem;

static constexpr size_t ST_HEADER_SIZE_LEN = 8;

static void set_error(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

static std::string resolve_index_shard_path(const std::string& index_path, const std::string& shard_path) {
    fs::path shard_fs_path = fs::u8path(shard_path);
    if (shard_fs_path.is_absolute()) {
        return shard_fs_path.lexically_normal().u8string();
    }
    return (fs::u8path(index_path).parent_path() / shard_fs_path).lexically_normal().u8string();
}

static ggml_type safetensors_dtype_to_ggml_type(const std::string& dtype) {
    ggml_type ttype = GGML_TYPE_COUNT;
    if (dtype == "F16") {
        ttype = GGML_TYPE_F16;
    } else if (dtype == "BF16") {
        ttype = GGML_TYPE_BF16;
    } else if (dtype == "F32") {
        ttype = GGML_TYPE_F32;
    } else if (dtype == "F64") {
        ttype = GGML_TYPE_F32;
#ifdef SD_USE_UPSTREAM_GGML
    } else if (dtype == "F8_E4M3") {
        ttype = GGML_TYPE_F16;
    } else if (dtype == "F8_E5M2") {
        ttype = GGML_TYPE_F16;
#else
    } else if (dtype == "F8_E4M3") {
        ttype = GGML_TYPE_F8_E4M3;
    } else if (dtype == "F8_E5M2") {
        ttype = GGML_TYPE_F8_E5M2;
#endif
    } else if (dtype == "I32") {
        ttype = GGML_TYPE_I32;
    } else if (dtype == "I64") {
        ttype = GGML_TYPE_I32;
#if KCPP_MAINLINE_INT8_CONVROT
    } else if (dtype == "I8") {
        ttype = GGML_TYPE_I8;
#else
    } else if (dtype == "I8") {
        ttype = GGML_TYPE_F16;
#endif
    }
    return ttype;
}

struct ComfyQuantConfig {
    std::string format;
    bool convrot          = false;
    int group_size        = 0;
    int weight_group_size = 0;
};

static bool read_comfy_quant_config(std::ifstream& file,
                                    const std::string& file_path,
                                    const std::string& tensor_name,
                                    size_t offset,
                                    size_t size,
                                    ComfyQuantConfig& config,
                                    std::string* error) {
    static constexpr size_t MAX_COMFY_QUANT_CONFIG_SIZE = 64 * 1024;
    if (size == 0 || size > MAX_COMFY_QUANT_CONFIG_SIZE) {
        set_error(error, "invalid ComfyUI quantization metadata tensor '" + tensor_name + "' in '" + file_path + "'");
        return false;
    }

    std::vector<char> data(size + 1, '\0');
    file.clear();
    file.seekg((std::streamoff)offset, std::ios::beg);
    file.read(data.data(), (std::streamsize)size);
    if (!file) {
        set_error(error, "read ComfyUI quantization metadata tensor failed: '" + tensor_name + "'");
        return false;
    }

    try {
        const nlohmann::json json = nlohmann::json::parse(data.data(), data.data() + size);
        config.format             = json.value("format", "");
        config.convrot            = json.value("convrot", false);
        if (config.format == "convrot_w4a4" || config.format == "asym_w4a8_int8") {
            // Packed W4 formats imply rotation, including exports without the INT8 convrot flag.
            config.convrot = true;
        }
        config.group_size        = json.value("convrot_groupsize", config.convrot ? 256 : 0);
        config.weight_group_size = json.value("group_size", 0);
        if (config.format == "asym_w4a8_int8") {
            // ComfyUI defaults the W4A8 weight group size to 16 when the key is missing.
            config.weight_group_size = json.value("group_size", 16);
        }
    } catch (const std::exception&) {
        set_error(error, "parsing ComfyUI quantization metadata tensor failed: '" + tensor_name + "'");
        return false;
    }
    return true;
}

// https://huggingface.co/docs/safetensors/index
struct SafetensorsEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t elements = 1;
    size_t offset     = 0;
    size_t bytes      = 0;
};

struct SafetensorsHeader {
    nlohmann::json tensors;
    size_t data_start = 0;
    size_t data_size  = 0;

    bool read(const std::string& file_path, std::ifstream& file, std::string* error, size_t max_header = SIZE_MAX);
    bool parse_entry(const std::string& name, const nlohmann::json& info, SafetensorsEntry& entry, std::string* error, size_t max_rank = SIZE_MAX) const;
};

bool SafetensorsHeader::read(const std::string& file_path, std::ifstream& file, std::string* error, size_t max_header) {
    file.open(fs::u8path(file_path), std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        set_error(error, "failed to open '" + file_path + "'");
        return false;
    }

    const std::streamoff file_size = file.tellg();
    file.seekg(0, file.beg);

    if (file_size <= std::streamoff(ST_HEADER_SIZE_LEN) || uint64_t(file_size) > SIZE_MAX) {
        set_error(error, "invalid safetensor file '" + file_path + "'");
        return false;
    }

    uint8_t header_size_buf[ST_HEADER_SIZE_LEN];
    file.read((char*)header_size_buf, ST_HEADER_SIZE_LEN);
    if (!file) {
        set_error(error, "read safetensors header size failed: '" + file_path + "'");
        return false;
    }

    const uint64_t header_size = model_io::read_u64(header_size_buf);
    if (header_size > max_header || header_size > size_t(file_size) - ST_HEADER_SIZE_LEN) {
        set_error(error, "invalid safetensor file '" + file_path + "'");
        return false;
    }
    data_start = ST_HEADER_SIZE_LEN + size_t(header_size);
    data_size  = size_t(file_size) - data_start;

    std::string header_buf(size_t(header_size), '\0');
    file.read(header_buf.data(), header_buf.size());
    if (!file) {
        set_error(error, "read safetensors header failed: '" + file_path + "'");
        return false;
    }

    try {
        tensors = nlohmann::json::parse(header_buf);
    } catch (const std::exception&) {
        set_error(error, "parsing safetensors header failed: '" + file_path + "'");
        return false;
    }

    if (!tensors.is_object()) {
        set_error(error, "expected a safetensors header object in '" + file_path + "'");
        return false;
    }
    return true;
}

bool is_safetensors_file(const std::string& file_path) {
    std::ifstream file;
    SafetensorsHeader header;
    return header.read(file_path, file, nullptr) && header.data_start > ST_HEADER_SIZE_LEN + 2;
}

bool SafetensorsHeader::parse_entry(const std::string& name, const nlohmann::json& info, SafetensorsEntry& entry, std::string* error, size_t max_rank) const {
    if (!info.contains("dtype") || !info.at("dtype").is_string() || !info.contains("shape") || !info.contains("data_offsets")) {
        set_error(error, "invalid safetensors entry for tensor '" + name + "'");
        return false;
    }
    const auto& offsets = info.at("data_offsets");
    if (!offsets.is_array() || offsets.size() != 2 || !offsets[0].is_number_unsigned() || !offsets[1].is_number_unsigned()) {
        set_error(error, "invalid safetensors data offsets for tensor '" + name + "'");
        return false;
    }
    const auto begin = offsets[0].get<uint64_t>();
    const auto end   = offsets[1].get<uint64_t>();
    if (begin > end || end > data_size) {
        set_error(error, "data offsets out of bounds for tensor '" + name + "'");
        return false;
    }

    const auto& shape = info.at("shape");
    if (!shape.is_array() || shape.size() > max_rank) {
        set_error(error, "invalid shape or rank for tensor '" + name + "'");
        return false;
    }
    entry        = {};
    entry.dtype  = info.at("dtype").get<std::string>();
    entry.offset = data_start + size_t(begin);
    entry.bytes  = size_t(end - begin);
    entry.shape.reserve(shape.size());
    for (const auto& dim : shape) {
        if (!dim.is_number_unsigned() || dim.get<uint64_t>() > INT64_MAX) {
            set_error(error, "invalid dimensions for tensor '" + name + "'");
            return false;
        }
        entry.shape.push_back(dim.get<int64_t>());
        if (entry.shape.back() == 0)
            entry.elements = 0;
    }
    if (entry.elements) {
        for (const auto dim : entry.shape) {
            if (uint64_t(dim) > INT64_MAX / entry.elements) {
                set_error(error, "invalid dimensions for tensor '" + name + "'");
                return false;
            }
            entry.elements *= dim;
        }
    }
    if (entry.dtype == "U8" && entry.elements != entry.bytes) {
        set_error(error, "size mismatch for tensor '" + name + "' (U8)");
        return false;
    }
    return true;
}

SafetensorsTensor open_safetensors_tensor(const std::string& file_path, const std::optional<std::string>& name) {
    static constexpr size_t MAX_HEADER_SIZE = 100'000'000;
    SafetensorsTensor tensor;
    SafetensorsHeader header;
    std::string error;
    if (!header.read(file_path, tensor.file, &error, MAX_HEADER_SIZE))
        throw std::runtime_error(error);
    auto& tensors = header.tensors;
    tensors.erase("__metadata__");
    if (tensors.empty())
        throw std::runtime_error("no tensors in '" + file_path + "'");
    if (!name && tensors.size() != 1)
        throw std::runtime_error("specify name to select one of the tensors in '" + file_path + "'");
    const auto item = name ? tensors.find(*name) : tensors.begin();
    if (item == tensors.end())
        throw std::runtime_error("tensor '" + *name + "' not found in '" + file_path + "'");

    SafetensorsEntry entry;
    if (!header.parse_entry(item.key(), item.value(), entry, &error, 8))
        throw std::runtime_error(error);
    if (!tensor.file.seekg(std::streamoff(entry.offset)))
        throw std::runtime_error("cannot seek to tensor '" + item.key() + "'");
    tensor.dtype = std::move(entry.dtype);
    tensor.shape = std::move(entry.shape);
    std::reverse(tensor.shape.begin(), tensor.shape.end());
    tensor.bytes = entry.bytes;
    return tensor;
}

bool read_safetensors_file(const std::string& file_path,
                           std::vector<TensorStorage>& tensor_storages,
                           std::string* error,
                           std::map<std::string, std::string>* metadata,
                           std::set<std::string>* tensor_names) {
    std::ifstream file;
    SafetensorsHeader header;
    if (!header.read(file_path, file, error))
        return false;
    const auto& tensors = header.tensors;

    if (metadata != nullptr) {
        metadata->clear();
        auto metadata_item = tensors.find("__metadata__");
        if (metadata_item != tensors.end() && metadata_item->is_object()) {
            for (const auto& item : metadata_item->items()) {
                if (item.value().is_string()) {
                    metadata->emplace(item.key(), item.value().get<std::string>());
                }
            }
        }
    }

    std::unordered_map<std::string, ComfyQuantConfig> comfy_quant_configs;
    for (const auto& item : tensors.items()) {
        const std::string& name = item.key();
        if (name == "__metadata__" || !ends_with(name, ".comfy_quant")) {
            continue;
        }

        SafetensorsEntry entry;
        if (!header.parse_entry(name, item.value(), entry, error))
            return false;
        if (entry.dtype != "U8") {
            set_error(error, "invalid dtype for ComfyUI quantization metadata tensor '" + name + "'");
            return false;
        }
        if (tensor_names != nullptr)
            tensor_names->insert(name);
        ComfyQuantConfig config;
        if (!read_comfy_quant_config(file, file_path, name, entry.offset, entry.bytes, config, error)) {
            return false;
        }
#ifdef SD_USE_UPSTREAM_GGML
        if (1) {} else // kcpp: INT8 tensorwise/convrot is converted to F16 by the fallback below.
        if (config.format == "int8_tensorwise" || config.format == "convrot_w4a4" || config.format == "asym_w4a8_int8") {
            set_error(error, "ComfyUI INT8/packed INT4 is not supported by this ggml build (tensor '" + name + "')");
            return false;
        }
#endif
        const std::string module_name = name.substr(0, name.size() - std::string(".comfy_quant").size());
        comfy_quant_configs.emplace(module_name, std::move(config));
    }

    tensor_storages.clear();
#if !KCPP_MAINLINE_INT8_CONVROT
    auto quant_layers = kcpp_safetensors_quant::read_quantization_metadata(header.tensors);
#endif
    for (const auto& item : tensors.items()) {
        const std::string& name = item.key();
#if !KCPP_MAINLINE_INT8_CONVROT
        if (kcpp_safetensors_quant::should_skip_side_tensor(header.tensors, name, quant_layers)) {
            continue;
        }
#endif

        // ComfyUI FP8 activation scales cancel when inference uses F16/F32 activations.
        if (name == "__metadata__" || ends_with(name, ".comfy_quant") || ends_with(name, ".scale_input"))
            continue;

        SafetensorsEntry entry;
        if (!header.parse_entry(name, item.value(), entry, error))
            return false;
        if (tensor_names != nullptr)
            tensor_names->insert(name);

        const auto& dtype = entry.dtype;
        if (dtype == "U8")
            continue;

        ggml_type type = safetensors_dtype_to_ggml_type(dtype);
        if (type == GGML_TYPE_COUNT) {
            set_error(error, "unsupported dtype '" + dtype + "' (tensor '" + name + "')");
            return false;
        }
        if (entry.shape.size() > SD_MAX_DIMS) {
            set_error(error, "invalid tensor '" + name + "'");
            return false;
        }

        int n_dims              = (int)entry.shape.size();
        int64_t ne[SD_MAX_DIMS] = {1, 1, 1, 1, 1};
        std::copy(entry.shape.begin(), entry.shape.end(), ne);
        const auto elements         = entry.elements;
        const uint64_t storage_size = ggml_type_size(type) * ((dtype == "F64" || dtype == "I64") ? 2 : 1);
        if (elements % ggml_blck_size(type) != 0 ||
            elements / ggml_blck_size(type) > INT64_MAX / storage_size) {
            set_error(error, "invalid storage size for tensor '" + name + "'");
            return false;
        }

        if (n_dims == 5) {
            if (ne[0] && ne[1] > INT64_MAX / ne[0]) {
                set_error(error, "merged dimension overflows for tensor '" + name + "'");
                return false;
            }
            n_dims = 4;
            ne[0]  = ne[0] * ne[1];
            ne[1]  = ne[2];
            ne[2]  = ne[3];
            ne[3]  = ne[4];
        }

        // ggml_n_dims returns 1 for scalars
        if (n_dims == 0) {
            n_dims = 1;
        }

        TensorStorage tensor_storage(name, type, ne, n_dims, 0, entry.offset);
        tensor_storage.reverse_ne();

        #if KCPP_MAINLINE_INT8_CONVROT
        if (ends_with(name, ".weight")) {
            const std::string module_name = name.substr(0, name.size() - std::string(".weight").size());
            auto config                   = comfy_quant_configs.find(module_name);
            if (config != comfy_quant_configs.end() &&
                (config->second.format == "int8_tensorwise" || config->second.format == "convrot_w4a4" || config->second.format == "asym_w4a8_int8")) {
                const int w4_kind = config->second.format == "convrot_w4a4" ? 1 : config->second.format == "asym_w4a8_int8" ? 2
                                                                                                                            : 0;
                if (type != GGML_TYPE_I8) {
                    set_error(error, "ComfyUI quantized weight is not I8: '" + name + "'");
                    return false;
                }
                if (w4_kind && (tensor_storage.n_dims != 2 || tensor_storage.ne[0] <= 0 ||
                                tensor_storage.ne[0] > INT64_MAX / 2 || tensor_storage.ne[1] <= 0)) {
                    set_error(error, "invalid packed INT4 weight shape: '" + name + "'");
                    return false;
                }
                const int64_t input_features = tensor_storage.ne[0] * (w4_kind ? 2 : 1);
                if (config->second.convrot) {
                    int group_size_remainder = config->second.group_size;
                    while (group_size_remainder > 1 && group_size_remainder % 4 == 0) {
                        group_size_remainder /= 4;
                    }
                    if (group_size_remainder != 1 || config->second.group_size > 256 || input_features % config->second.group_size != 0) {
                        set_error(error, "invalid ComfyUI convrot group size for tensor '" + name + "'");
                        return false;
                    }
                }
                if (w4_kind) {
                    auto matches = [&](const std::string& suffix, const std::string& expected_dtype, const std::vector<int64_t>& expected_shape) {
                        const auto scale = tensors.find(module_name + suffix);
                        return scale != tensors.end() && scale->contains("dtype") && scale->at("dtype") == expected_dtype &&
                               scale->contains("shape") && scale->at("shape") == expected_shape;
                    };
                    const int64_t n  = tensor_storage.ne[1];
                    const bool valid = w4_kind == 1
                                           ? (matches(".weight_scale", "F32", {n}) || matches(".weight_scale", "F32", {n, 1}))
                                           : config->second.weight_group_size == 16 && input_features % 16 == 0 &&
                                                 matches(".weight_codebook", "F32", {16}) &&
                                                 (matches(".weight_s_channel", "F32", {n}) || matches(".weight_s_channel", "F32", {n, 1})) &&
                                                 matches(".weight_s_rel", "F8_E4M3", {n, input_features / 16});
                    if (!valid) {
                        set_error(error, "invalid packed INT4 scales/codebook for tensor '" + name + "'");
                        return false;
                    }
                }
                tensor_storage.is_int8_tensorwise      = w4_kind == 0;
                tensor_storage.w4_convrot_kind         = w4_kind;
                tensor_storage.int8_convrot            = config->second.convrot;
                tensor_storage.int8_convrot_group_size = config->second.group_size;
            }
        } else if (ends_with(name, ".weight_scale") || ends_with(name, ".weight_s_channel")) {
            const std::string module_name = name.substr(0, name.rfind('.'));
            auto config                   = comfy_quant_configs.find(module_name);
            if (config != comfy_quant_configs.end() &&
                (config->second.format == "int8_tensorwise" || config->second.format == "convrot_w4a4" || config->second.format == "asym_w4a8_int8") &&
                tensor_storage.n_dims == 2 && tensor_storage.ne[0] == 1) {
                tensor_storage.ne[0]  = tensor_storage.ne[1];
                tensor_storage.ne[1]  = 1;
                tensor_storage.n_dims = 1;
            }
        }
        #endif // kcpp

        tensor_storage.is_f8_e4m3 = dtype == "F8_E4M3";
        tensor_storage.is_f8_e5m2 = dtype == "F8_E5M2";
        tensor_storage.is_f64     = dtype == "F64";
        tensor_storage.is_i64     = dtype == "I64";
#if !KCPP_MAINLINE_INT8_CONVROT
        if (dtype == "I8") { //kcpp: INT8 tensorwise weights are converted to F16 here
            if (!kcpp_safetensors_quant::fill_i8_tensorwise_storage(header.tensors,
                                                                    file,
                                                                    quant_layers,
                                                                    name,
                                                                    header.data_start,
                                                                    header.data_start + header.data_size,
                                                                    entry.bytes,
                                                                    tensor_storage,
                                                                    error)) {
                return false;
            }
        } else
#endif
        if (uint64_t(tensor_storage.nbytes_to_read()) != entry.bytes) {
            set_error(error, "size mismatch for tensor '" + name + "' (" + dtype + ")");
            return false;
        }

        tensor_storages.push_back(tensor_storage);

        // LOG_VERBOSE("%s %s", tensor_storage.to_string().c_str(), dtype.c_str());
    }

    return true;
}

bool read_safetensors_index_file(const std::string& file_path,
                                 std::vector<std::string>& shard_paths,
                                 std::string* error) {
    shard_paths.clear();

    std::ifstream file(fs::u8path(file_path));
    if (!file.is_open()) {
        set_error(error, "failed to open '" + file_path + "'");
        return false;
    }

    nlohmann::json index;
    try {
        index = nlohmann::json::parse(file);
    } catch (const std::exception&) {
        set_error(error, "parsing safetensors index failed: '" + file_path + "'");
        return false;
    }

    if (!index.is_object() || !index.contains("weight_map") || !index["weight_map"].is_object()) {
        set_error(error, "invalid safetensors index '" + file_path + "'");
        return false;
    }

    std::unordered_set<std::string> seen_shard_paths;
    for (const auto& item : index["weight_map"].items()) {
        if (!item.value().is_string()) {
            set_error(error, "invalid shard path for tensor '" + item.key() + "'");
            return false;
        }

        std::string shard_path = resolve_index_shard_path(file_path,
                                                          item.value().get<std::string>());
        if (seen_shard_paths.insert(shard_path).second) {
            shard_paths.push_back(std::move(shard_path));
        }
    }

    if (shard_paths.empty()) {
        set_error(error, "safetensors index has no tensors: '" + file_path + "'");
        return false;
    }

    return true;
}

static bool ggml_type_to_safetensors_dtype(ggml_type type, std::string* dtype) {
    switch (type) {
        case GGML_TYPE_F16:
            *dtype = "F16";
            return true;
        case GGML_TYPE_BF16:
            *dtype = "BF16";
            return true;
        case GGML_TYPE_F32:
            *dtype = "F32";
            return true;
        case GGML_TYPE_I32:
            *dtype = "I32";
            return true;
        default:
            return false;
    }
}

bool write_safetensors_file(const std::string& file_path,
                            const std::vector<TensorWriteInfo>& tensors,
                            std::string* error) {
    nlohmann::ordered_json header = nlohmann::ordered_json::object();

    uint64_t data_offset = 0;
    for (const TensorWriteInfo& write_tensor : tensors) {
        ggml_tensor* tensor = write_tensor.tensor;
        if (tensor == nullptr) {
            set_error(error, "null tensor cannot be written to safetensors");
            return false;
        }

        const std::string name = ggml_get_name(tensor);
        std::string dtype;
        if (!ggml_type_to_safetensors_dtype(tensor->type, &dtype)) {
            set_error(error,
                      "unsupported safetensors dtype '" + std::string(ggml_type_name(tensor->type)) +
                          "' for tensor '" + name + "'");
            return false;
        }

        const uint64_t tensor_nbytes = ggml_nbytes(tensor);

        nlohmann::ordered_json json_tensor_info = nlohmann::ordered_json::object();
        json_tensor_info["dtype"]               = dtype;

        nlohmann::ordered_json shape = nlohmann::ordered_json::array();
        for (int i = 0; i < write_tensor.n_dims; ++i) {
            shape.push_back(write_tensor.ne[write_tensor.n_dims - 1 - i]);
        }
        json_tensor_info["shape"] = shape;

        nlohmann::ordered_json data_offsets = nlohmann::ordered_json::array();
        data_offsets.push_back(data_offset);
        data_offsets.push_back(data_offset + tensor_nbytes);
        json_tensor_info["data_offsets"] = data_offsets;

        header[name] = json_tensor_info;
        data_offset += tensor_nbytes;
    }

    const std::string header_str = header.dump();

    std::ofstream file(fs::u8path(file_path), std::ios::binary);
    if (!file.is_open()) {
        set_error(error, "failed to open '" + file_path + "' for writing");
        return false;
    }

    LOG_INFO("trying to save tensors to %s", file_path.c_str());
    model_io::write_u64(file, header_str.size());
    file.write(header_str.data(), header_str.size());
    if (!file) {
        set_error(error, "failed to write safetensors header to '" + file_path + "'");
        return false;
    }

    for (const TensorWriteInfo& write_tensor : tensors) {
        ggml_tensor* tensor        = write_tensor.tensor;
        const std::string name     = ggml_get_name(tensor);
        const size_t tensor_nbytes = ggml_nbytes(tensor);
        file.write((const char*)tensor->data, tensor_nbytes);
        if (!file) {
            set_error(error,
                      "failed to write tensor '" + name + "' to '" + file_path + "'");
            return false;
        }
    }

    return true;
}

bool SafetensorsStreamingWriter::write_metadata(const std::string& file_path,
                                                const std::vector<TensorWritePlan>& tensors,
                                                std::string* error) {
    file_path_ = file_path;
    tensors_   = tensors;
    tensor_offsets_.clear();
    data_start_ = 0;
    file_size_  = 0;

    // Validate every dtype before computing the layout: the sizes below are only defined for
    // types that safetensors can store.
    std::vector<std::string> dtypes(tensors.size());
    for (size_t i = 0; i < tensors.size(); i++) {
        if (!ggml_type_to_safetensors_dtype(tensors[i].type, &dtypes[i])) {
            set_error(error,
                      "unsupported safetensors dtype '" + std::string(ggml_type_name(tensors[i].type)) +
                          "' for tensor '" + tensors[i].name + "'");
            return false;
        }
    }

    // Lay the data out by element size, largest first, as the safetensors reference writer does.
    // Every safetensors dtype has a block size of 1, so ggml_type_size() is the element size.
    // With the header padded to a multiple of 8 bytes below, every tensor then starts at a
    // multiple of its element size, so a loader that maps the file can read it in place.
    std::vector<size_t> layout(tensors.size());
    for (size_t i = 0; i < layout.size(); i++) {
        layout[i] = i;
    }
    std::stable_sort(layout.begin(), layout.end(), [&](size_t a, size_t b) {
        return ggml_type_size(tensors[a].type) > ggml_type_size(tensors[b].type);
    });
    uint64_t data_offset = 0;
    tensor_offsets_.resize(tensors.size());
    for (size_t i : layout) {
        tensor_offsets_[i] = data_offset;
        data_offset += tensors[i].nbytes();
    }

    nlohmann::ordered_json header = nlohmann::ordered_json::object();
    for (size_t i = 0; i < tensors.size(); i++) {
        const TensorWritePlan& plan             = tensors[i];
        nlohmann::ordered_json json_tensor_info = nlohmann::ordered_json::object();
        json_tensor_info["dtype"]               = dtypes[i];

        nlohmann::ordered_json shape = nlohmann::ordered_json::array();
        for (int j = 0; j < plan.n_dims; ++j) {
            shape.push_back(plan.ne[plan.n_dims - 1 - j]);
        }
        json_tensor_info["shape"] = shape;

        nlohmann::ordered_json data_offsets = nlohmann::ordered_json::array();
        data_offsets.push_back(tensor_offsets_[i]);
        data_offsets.push_back(tensor_offsets_[i] + plan.nbytes());
        json_tensor_info["data_offsets"] = data_offsets;

        header[plan.name] = json_tensor_info;
    }

    std::string header_str = header.dump();
    // The safetensors format pads the header with spaces to a multiple of 8 bytes.
    header_str.append((8 - (ST_HEADER_SIZE_LEN + header_str.size()) % 8) % 8, ' ');
    data_start_ = ST_HEADER_SIZE_LEN + header_str.size();

    LOG_INFO("trying to save tensors to %s", file_path.c_str());
    std::ofstream file(fs::u8path(file_path), std::ios::binary | std::ios::trunc);
    if (!file.is_open()) {
        set_error(error, "failed to open '" + file_path + "' for writing");
        return false;
    }

    uint8_t header_size[ST_HEADER_SIZE_LEN];
    for (int i = 0; i < static_cast<int>(ST_HEADER_SIZE_LEN); ++i) {
        header_size[i] = static_cast<uint8_t>((header_str.size() >> (8 * i)) & 0xFF);
    }
    file.write(reinterpret_cast<const char*>(header_size), sizeof(header_size));
    file.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
    if (!file) {
        set_error(error, "failed to write safetensors header to '" + file_path + "'");
        return false;
    }

    file_size_ = data_start_ + data_offset;
    return true;
}

bool SafetensorsStreamingWriter::write_tensor(std::ostream& output,
                                              size_t tensor_index,
                                              const uint8_t* data,
                                              size_t size,
                                              std::string* error) const {
    if (tensor_index >= tensors_.size() || tensor_index >= tensor_offsets_.size()) {
        set_error(error, "invalid safetensors tensor index");
        return false;
    }
    const TensorWritePlan& plan = tensors_[tensor_index];
    if (size != plan.nbytes()) {
        set_error(error, "size mismatch while writing tensor '" + plan.name + "'");
        return false;
    }
    output.seekp(static_cast<std::streamoff>(data_start_ + tensor_offsets_[tensor_index]), std::ios::beg);
    if (!output) {
        set_error(error, "failed to seek output for tensor '" + plan.name + "'");
        return false;
    }
    if (size > 0) {
        output.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    }
    if (!output) {
        set_error(error, "failed to write tensor '" + plan.name + "' to '" + file_path_ + "'");
        return false;
    }
    return true;
}

uint64_t SafetensorsStreamingWriter::file_size() const {
    return file_size_;
}

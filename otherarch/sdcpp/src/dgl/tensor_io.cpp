#include "tensor_io.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <map>

#include "core/file_access.h"
#include "core/temporary_output.h"
#include "dgl/ops/tensor.h"
#include "model_io/npy_io.h"
#include "model_io/safetensors_io.h"

namespace sd::dgl {

    void from_little_endian(void* data, size_t size, size_t stride) {
        const uint16_t endian = 1;
        if (*reinterpret_cast<const uint8_t*>(&endian) != 0)
            return;
        auto* bytes = static_cast<uint8_t*>(data);
        for (size_t i = 0; i < size; i += stride)
            std::reverse(bytes + i, bytes + i + stride);
    }

    static void read_elements(std::ifstream& file, void* data, size_t bytes, size_t width) {
        if (bytes && !file.read(static_cast<char*>(data), bytes))
            throw std::runtime_error("cannot read safetensors tensor data");
        from_little_endian(data, bytes, width);
    }

    template <typename T>
    static void read_half(std::ifstream& file, float* output, size_t count, void (*convert)(const T*, float*, int64_t)) {
        T buffer[4096];
        while (count) {
            const auto n = std::min(count, std::size(buffer));
            read_elements(file, buffer, n * sizeof(T), sizeof(T));
            convert(buffer, output, n);
            output += n;
            count -= n;
        }
    }

    static std::shared_ptr<sd_tensor_t> load_safetensors(const std::string& path, const std::optional<std::string>& name) {
        static const std::map<std::string, sd_tensor_type_t> types{
            {"U8", SD_TENSOR_U8},
            {"I32", SD_TENSOR_I32},
            {"I64", SD_TENSOR_I64},
            {"F16", SD_TENSOR_F32},
            {"BF16", SD_TENSOR_F32},
            {"F32", SD_TENSOR_F32},
            {"F64", SD_TENSOR_F64},
        };
        auto input      = open_safetensors_tensor(path, name);
        const auto type = types.find(input.dtype);
        if (type == types.end())
            throw std::runtime_error("unsupported safetensors dtype '" + input.dtype + "'");
        const auto count = ops::element_count(input.shape, type->second);
        const auto width = input.dtype == "F16" || input.dtype == "BF16" ? 2 : ops::element_size(type->second);
        if (input.bytes != count * width)
            throw std::runtime_error("safetensors payload size does not match tensor shape and dtype");

        auto tensor = make_tensor(type->second, std::move(input.shape));
        auto* data  = tensor->mutable_data();
        if (input.dtype == "F16")
            read_half(input.file, static_cast<float*>(data), count, ggml_fp16_to_fp32_row);
        else if (input.dtype == "BF16")
            read_half(input.file, static_cast<float*>(data), count, ggml_bf16_to_fp32_row);
        else
            read_elements(input.file, data, tensor->bytes, width);
        return tensor;
    }

    std::shared_ptr<sd_tensor_t> load_tensor_file(const std::string& path, const std::optional<std::string>& name) {
        require_file_access(path, SD_DGL_FILE_READ);
        auto extension = std::filesystem::u8path(path).extension().u8string();
        std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        if (extension == ".safetensors")
            return load_safetensors(path, name);
        if (name)
            throw std::runtime_error("name is only supported for .safetensors files");
        npy::Reader reader(path, tensor_byte_limit);
        auto tensor = make_tensor(reader.type(), reader.shape());
        reader.read(tensor->mutable_data(), tensor->bytes);
        return tensor;
    }

    void save_npy_atomic(const sd_tensor_t& tensor, const std::string& path) {
        if (path.empty())
            throw std::runtime_error("tensor output path is required");
        require_file_access(path, SD_DGL_FILE_WRITE);
        const auto destination = std::filesystem::u8path(path);
        const TemporaryOutput temporary(destination, ".dgl-tensor-");
        npy::write(temporary.path(), tensor.type, tensor.shape(), tensor.data(), tensor.bytes);
        std::filesystem::rename(temporary.path(), destination);
    }

}  // namespace sd::dgl

#include "tensor_io.h"

#include <filesystem>

#include "core/file_access.h"
#include "core/temporary_output.h"
#include "model_io/npy_io.h"

namespace sd::dgl {

    std::shared_ptr<sd_tensor_t> load_npy(const std::string& path, size_t max_bytes) {
        require_file_access(path, SD_DGL_FILE_READ);
        npy::Reader reader(path, max_bytes);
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

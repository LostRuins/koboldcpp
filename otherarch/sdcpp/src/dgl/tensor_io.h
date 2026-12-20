#ifndef __SD_DGL_TENSOR_IO_H__
#define __SD_DGL_TENSOR_IO_H__

#include <optional>
#include <string>

#include "tensor.h"

namespace sd::dgl {

    void from_little_endian(void* data, size_t size, size_t stride);
    std::shared_ptr<sd_tensor_t> load_tensor_file(const std::string& path, const std::optional<std::string>& name);
    void save_npy_atomic(const sd_tensor_t& tensor, const std::string& path);

}  // namespace sd::dgl

#endif  // __SD_DGL_TENSOR_IO_H__

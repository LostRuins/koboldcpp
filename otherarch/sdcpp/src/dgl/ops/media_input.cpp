#include "dgl/ops/media_input.h"

#include <cstring>

#include "core/file_access.h"

namespace sd::dgl::ops {
    MediaInput::MediaInput(const std::filesystem::path& path)
        : path_(path) {
        require_file_access(path.u8string(), SD_DGL_FILE_READ);
        if (path.native().find(std::filesystem::path::value_type{}) != std::filesystem::path::string_type::npos ||
            !std::filesystem::is_regular_file(path))
            throw std::runtime_error("media input must be a regular file");
        file_.open(path, std::ios::binary | std::ios::ate);
        const auto end = file_.tellg();
        if (end < 0)
            throw std::runtime_error("cannot open media input");
        size_ = uint64_t(end);
    }

    void MediaInput::read(uint64_t offset, void* data, size_t size) {
        if (offset > size_ || size > size_ - offset)
            throw std::runtime_error("truncated media input");
        if (!size)
            return;
        if (bytes_) {
            std::memcpy(data, bytes_->data() + size_t(offset), size);
        } else {
            file_.seekg(std::streamoff(offset));
            if (!file_.read(static_cast<char*>(data), std::streamsize(size)))
                throw std::runtime_error("cannot read media input");
        }
    }

    std::vector<uint8_t> MediaInput::read(uint64_t offset, size_t size) {
        if (size > media_decode_limit)
            throw std::runtime_error("media data exceeds 256 MiB");
        std::vector<uint8_t> bytes(size);
        read(offset, bytes.data(), size);
        return bytes;
    }
}

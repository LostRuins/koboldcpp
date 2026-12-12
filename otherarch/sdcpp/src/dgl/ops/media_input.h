#ifndef __SD_DGL_OPS_MEDIA_INPUT_H__
#define __SD_DGL_OPS_MEDIA_INPUT_H__

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace sd::dgl::ops {
    constexpr size_t media_decode_limit = 256 * 1024 * 1024;

    class UnsupportedMedia : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };

    class MediaInput {
        std::filesystem::path path_;
        std::ifstream file_;
        const std::vector<uint8_t>* bytes_ = nullptr;
        uint64_t size_                     = 0;

    public:
        explicit MediaInput(const std::filesystem::path& path);
        explicit MediaInput(const std::vector<uint8_t>& bytes)
            : bytes_(&bytes), size_(bytes.size()) {}

        uint64_t size() const { return size_; }
        const auto& path() const { return path_; }
        const auto* bytes() const { return bytes_; }
        void read(uint64_t offset, void* data, size_t size);
        std::vector<uint8_t> read(uint64_t offset, size_t size);
    };
}

#endif  // __SD_DGL_OPS_MEDIA_INPUT_H__

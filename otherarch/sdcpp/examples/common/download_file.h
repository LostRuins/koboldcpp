#ifndef __SD_EXAMPLES_COMMON_DOWNLOAD_FILE_H__
#define __SD_EXAMPLES_COMMON_DOWNLOAD_FILE_H__

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace sd::download {

    class StagedFile {
        struct File;
        std::unique_ptr<File> file_;

    public:
        explicit StagedFile(const std::filesystem::path& target, const std::string& checkpoint = {});
        ~StagedFile();

        bool write(const char* data, size_t size);
        bool seek(int64_t offset);
        bool read(char* data, size_t size);
        int64_t size() const;
        void resize(int64_t size);
        bool persistent() const;
        void discard_checkpoint();
        void publish();
    };

}  // namespace sd::download

#endif

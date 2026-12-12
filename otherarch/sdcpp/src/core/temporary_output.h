#ifndef __SD_CORE_TEMPORARY_OUTPUT_H__
#define __SD_CORE_TEMPORARY_OUTPUT_H__

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>

namespace sd {
    class TemporaryOutput {
        std::filesystem::path directory_;
        std::filesystem::path path_;

    public:
        TemporaryOutput(const std::filesystem::path& destination, const std::string& prefix) {
            static std::atomic<uint64_t> sequence{0};
            const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
            const auto name      = prefix + std::to_string(timestamp) + "-";
            do {
                directory_ = destination.parent_path() / (name + std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)));
                path_      = directory_ / destination.filename();
            } while (!std::filesystem::create_directory(directory_));
        }

        TemporaryOutput(const TemporaryOutput&)            = delete;
        TemporaryOutput& operator=(const TemporaryOutput&) = delete;

        const std::filesystem::path& path() const { return path_; }

        ~TemporaryOutput() {
            std::error_code ignored;
            std::filesystem::remove(path_, ignored);
            std::filesystem::remove(directory_, ignored);
        }
    };
}

#endif  // __SD_CORE_TEMPORARY_OUTPUT_H__

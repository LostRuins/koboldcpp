#ifndef __SD_EXAMPLES_COMMON_DGL_MODEL_SOURCES_H__
#define __SD_EXAMPLES_COMMON_DGL_MODEL_SOURCES_H__

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "download.h"

struct ArgOptions;

struct DGLModelSourceOptions {
    std::optional<bool> autodl;
    std::optional<int> threads;
    std::vector<std::string> dirs;
    std::vector<std::string> hosts;

    void add_options(ArgOptions& options);
    bool has_options() const;
};

class DGLModelSources {
    std::filesystem::path cwd_;
    std::vector<std::filesystem::path> write_roots_;
    std::vector<std::filesystem::path> model_roots_;
    std::vector<std::string> hosts_;
    int threads_;

public:
    explicit DGLModelSources(const DGLModelSourceOptions& options,
                             std::vector<std::filesystem::path> model_roots = {});
    // Returns false when cancelled.
    bool prepare(std::string_view source, const sd::download::Events& events = {}) const;
};

#endif

#ifndef __SD_EXAMPLES_COMMON_DGL_MODEL_SOURCES_H__
#define __SD_EXAMPLES_COMMON_DGL_MODEL_SOURCES_H__

#include <condition_variable>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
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

struct DGLModelSourceDeclaration;

struct DGLModelSourceStatus {
    enum class State {
        Present,
        Missing,
        NoDigest,
        Blocked,
    };

    std::string path;
    std::string url;
    std::string sha256;
    size_t line = 0;
    State state = State::Missing;
    std::string reason;
};

const char* dgl_model_source_state_name(DGLModelSourceStatus::State state);

// Another pending download in this process expects a different file at the same path.
struct DGLModelSourceConflict : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class DGLModelSources {
    struct Target {
        std::filesystem::path path;
        std::string declared;
        std::string url;
        std::string sha256;
        size_t line = 0;
        bool exists = false;
    };
    // Orders paths with the same comparison as the path checks, so one file has one key.
    struct PathLess {
        bool operator()(const std::filesystem::path& lhs, const std::filesystem::path& rhs) const;
    };
    struct ActiveTarget {
        std::string sha256;
        int users = 0;
    };

    std::filesystem::path cwd_;
    std::vector<std::filesystem::path> write_roots_;
    std::vector<std::filesystem::path> model_roots_;
    std::function<bool(const std::filesystem::path&)> readable_;
    std::vector<std::string> hosts_;
    int threads_;
    mutable std::mutex active_mutex_;
    mutable std::condition_variable active_changed_;
    mutable std::map<std::filesystem::path, ActiveTarget, PathLess> active_;
    mutable bool fetching_ = false;

    std::filesystem::path download_target(const DGLModelSourceDeclaration& entry, bool& exists) const;
    // Missing declared files, and existing ones, which are checked against reservations but not reserved.
    std::vector<Target> declared_targets(std::string_view source, const std::vector<std::string>& paths) const;

public:
    // Holds missing targets with their digests so that no other download in this process can
    // expect a different file at the same path. Released on destruction.
    class Reservation {
        const DGLModelSources* owner_ = nullptr;
        std::vector<std::filesystem::path> keys_;
        friend class DGLModelSources;

    public:
        Reservation() = default;
        Reservation(Reservation&& other) noexcept;
        Reservation& operator=(Reservation&& other) noexcept;
        Reservation(const Reservation&)            = delete;
        Reservation& operator=(const Reservation&) = delete;
        ~Reservation();
        void release() noexcept;
    };

    // With model roots, declared files must be inside them. `readable` accepts existing files outside
    // them that the caller already lets scripts read, such as explicitly configured models. It must
    // decide from the path text alone: it also vets UNC paths before any file system access.
    explicit DGLModelSources(const DGLModelSourceOptions& options,
                             std::vector<std::filesystem::path> model_roots             = {},
                             std::function<bool(const std::filesystem::path&)> readable = {});
    // Reports each declared file without network access. Throws for malformed declarations.
    std::vector<DGLModelSourceStatus> inspect(std::string_view source) const;
    // Reserves the missing declared files, limited to `paths` when it is not empty. Throws
    // DGLModelSourceConflict when another reservation expects a different digest for a declared
    // file, including one that already exists.
    Reservation reserve(std::string_view source, const std::vector<std::string>& paths = {}) const;
    // Downloads missing declared files, only those whose declared path is in `paths` when it
    // is not empty. Returns false when cancelled.
    bool prepare(std::string_view source,
                 const sd::download::Events& events    = {},
                 const std::vector<std::string>& paths = {}) const;

private:
    Reservation reserve_targets(const std::vector<Target>& targets) const;
};

#endif

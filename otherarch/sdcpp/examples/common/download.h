#ifndef __SD_EXAMPLES_COMMON_DOWNLOAD_H__
#define __SD_EXAMPLES_COMMON_DOWNLOAD_H__

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace sd::download {

    inline constexpr int max_threads = 256;
    // Keep the original directory so existing checkpoints can be resumed.
    inline constexpr char cache_directory[] = ".dgl-download-cache";

    int default_threads();
    std::string ascii_lowercase(std::string_view value);
    bool valid_host(std::string_view host);
    // Reports whether this build supports HTTPS downloads.
    bool available();

    // Returns the lowercase host of an HTTPS URL. Throws for other URLs.
    std::string url_host(std::string_view url);

    struct Request {
        std::filesystem::path path;
        std::string url;
        std::string sha256;
        std::string error_context;
    };

    struct Progress {
        std::string detail;
        int64_t completed      = 0;
        int64_t total          = 0;
        uint64_t transferred   = 0;
        size_t files_completed = 0;
        size_t files_total     = 0;
    };

    struct Events {
        // Cancellation may be queried by any worker. Output callbacks are serialized.
        std::function<bool()> cancelled;
        std::function<void(const std::string& message)> log;
        std::function<void(const Progress&)> progress;
    };

    // Called on the original host and each redirect. Throw to reject a host.
    // The callback may be invoked concurrently.
    using HostCheck = std::function<void(std::string_view host)>;

    // Sent only when both the source URL and the current request match this origin.
    struct BearerAuth {
        std::string host;
        std::string token;
        int port = 443;
    };

    // Supply distinct authorized absolute paths and lowercase SHA-256 digests.
    // Returns false when cancelled.
    bool fetch(const std::vector<Request>& requests, const HostCheck& check_host, int threads, const Events& events = {}, const BearerAuth& auth = {});

}  // namespace sd::download

#endif

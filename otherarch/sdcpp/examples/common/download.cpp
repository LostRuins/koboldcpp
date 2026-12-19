#include "download.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "download_http.h"

namespace sd::download {

    int default_threads() {
        return static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 8u));
    }

    std::string ascii_lowercase(std::string_view value) {
        std::string result(value);
        for (char& c : result)
            if (c >= 'A' && c <= 'Z')
                c += 'a' - 'A';
        return result;
    }

    bool valid_host(std::string_view host) {
        if (host.empty() || host.size() > 253 || host.back() == '.')
            return false;
        while (!host.empty()) {
            const auto dot   = host.find('.');
            const auto label = host.substr(0, dot);
            if (label.empty() || label.size() > 63 || label.front() == '-' || label.back() == '-' ||
                !std::all_of(label.begin(), label.end(), [](unsigned char c) {
                    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-';
                }))
                return false;
            if (dot == std::string_view::npos)
                break;
            host.remove_prefix(dot + 1);
        }
        return true;
    }

    bool available() {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
        return true;
#else
        return false;
#endif
    }

    std::string url_host(std::string_view url) {
        if (ascii_lowercase(url.substr(0, 8)) != "https://")
            throw std::runtime_error("expected an HTTPS URL");
        url.remove_prefix(8);
        auto host        = url.substr(0, url.find_first_of("/?#"));
        const auto colon = host.find(':');
        if (colon != std::string_view::npos) {
            const auto text = host.substr(colon + 1);
            int port        = 0;
            const auto end  = std::from_chars(text.data(), text.data() + text.size(), port);
            if (end.ec != std::errc{} || end.ptr != text.data() + text.size() || port <= 0 || port > 65535)
                throw std::runtime_error("invalid URL port");
            host = host.substr(0, colon);
        }
        if (!valid_host(host))
            throw std::runtime_error("invalid URL hostname");
        return ascii_lowercase(host);
    }

    bool fetch(const std::vector<Request>& requests, const HostCheck& check_host, int threads, const Events& events, const BearerAuth& auth) {
        if (requests.empty())
            return true;
        if (threads < 1 || threads > max_threads)
            throw std::invalid_argument("invalid download thread count");
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
        if (!check_host)
            throw std::invalid_argument("missing download host policy");

        // Files download one at a time so each can use every connection. Progress covers the
        // current file, and the transferred count accumulates across files for rate estimates.
        uint64_t transferred_before = 0;
        std::mutex output_mutex;
        Progress progress;
        progress.files_total = requests.size();
        const auto cancelled = [&] { return events.cancelled && events.cancelled(); };
        for (size_t index = 0; index < requests.size() && !cancelled(); ++index) {
            const auto& request  = requests[index];
            const auto name      = request.path.filename().u8string();
            progress.detail      = requests.size() == 1 ? name : std::to_string(index + 1) + "/" + std::to_string(requests.size()) + ": " + name;
            uint64_t transferred = 0;
            // A file that is already present reports no progress, so it must not show the previous file's.
            progress.completed = 0;
            progress.total     = 0;
            const FileEvents transfer{cancelled,
                                      [&](const std::string& message) {
                                          std::lock_guard<std::mutex> lock(output_mutex);
                                          if (events.log)
                                              events.log(message);
                                      },
                                      [&](int64_t completed, int64_t total, uint64_t file_transferred) {
                                          std::lock_guard<std::mutex> lock(output_mutex);
                                          transferred          = file_transferred;
                                          progress.completed   = completed;
                                          progress.total       = total;
                                          progress.transferred = transferred_before + transferred;
                                          if (events.progress)
                                              events.progress(progress);
                                      }};
            try {
                if (!fetch_file(request, check_host, threads, transfer, auth))
                    return false;
            } catch (const std::exception& error) {
                const auto context = request.error_context.empty() ? request.path.u8string() : request.error_context;
                throw std::runtime_error(context + ": " + error.what());
            }
            transferred_before += transferred;
            progress.files_completed = index + 1;
            progress.total           = progress.completed;
            if (events.progress)
                events.progress(progress);
        }
        return !cancelled();
#else
        (void)check_host;
        (void)events;
        (void)auth;
        throw std::runtime_error("downloads require a build with SD_OPENSSL enabled and OpenSSL available");
#endif
    }

}  // namespace sd::download

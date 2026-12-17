#include "download.h"

#include <algorithm>
#include <atomic>
#include <future>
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

    bool fetch(const std::vector<Request>& requests, const HostCheck& check_host, int threads, const Events& events, const BearerAuth& auth) {
        if (requests.empty())
            return true;
        if (threads < 1 || threads > max_threads)
            throw std::invalid_argument("invalid download thread count");
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
        if (!check_host)
            throw std::invalid_argument("missing download host policy");

        struct FileProgress {
            int64_t completed    = 0;
            int64_t total        = 0;
            uint64_t transferred = 0;
            bool finished        = false;
        };
        std::vector<FileProgress> files(requests.size());
        std::mutex output_mutex;
        const auto report = [&] {
            if (!events.progress)
                return;
            Progress progress;
            progress.files_total = files.size();
            bool totals_known    = true;
            constexpr auto limit = std::numeric_limits<int64_t>::max();
            for (const auto& file : files) {
                progress.completed += std::min(file.completed, limit - progress.completed);
                progress.transferred += std::min(file.transferred, std::numeric_limits<uint64_t>::max() - progress.transferred);
                if ((!file.finished && file.total == 0) || file.total > limit - progress.total)
                    totals_known = false;
                else
                    progress.total += file.total;
                progress.files_completed += file.finished;
            }
            if (!totals_known)
                progress.total = 0;
            progress.detail = files.size() == 1 ? requests.front().path.filename().u8string()
                                                : std::to_string(progress.files_completed) + "/" + std::to_string(files.size()) + " files";
            events.progress(progress);
        };
        const auto log = [&](const std::string& message) {
            std::lock_guard<std::mutex> lock(output_mutex);
            if (events.log)
                events.log(message);
        };
        std::atomic<bool> stopped{false};
        std::atomic<size_t> next{0};
        const auto cancelled = [&] { return stopped.load() || (events.cancelled && events.cancelled()); };
        const int workers    = static_cast<int>(std::min<size_t>(threads, requests.size()));
        const auto worker    = [&](int slot) {
            const int file_threads = threads / workers + (slot < threads % workers ? 1 : 0);
            while (!cancelled()) {
                const auto index = next.fetch_add(1);
                if (index >= requests.size())
                    return;
                const auto& request = requests[index];
                const FileEvents transfer{cancelled, log, [&](int64_t completed, int64_t total, uint64_t transferred) {
                                              std::lock_guard<std::mutex> lock(output_mutex);
                                              files[index] = {completed, total, transferred, false};
                                              report();
                                          }};
                try {
                    if (!fetch_file(request, check_host, file_threads, transfer, auth)) {
                        stopped.store(true);
                        return;
                    }
                    std::lock_guard<std::mutex> lock(output_mutex);
                    auto& file    = files[index];
                    file.total    = file.completed;
                    file.finished = true;
                    report();
                } catch (const std::exception& error) {
                    stopped.store(true);
                    const auto context = request.error_context.empty() ? request.path.u8string() : request.error_context;
                    throw std::runtime_error(context + ": " + error.what());
                } catch (...) {
                    stopped.store(true);
                    throw;
                }
            }
        };

        std::vector<std::future<void>> background;
        background.reserve(workers - 1);
        try {
            for (int slot = 1; slot < workers; ++slot)
                background.push_back(std::async(std::launch::async, worker, slot));
            worker(0);
            for (auto& task : background)
                task.get();
        } catch (...) {
            stopped.store(true);
            throw;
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

#include "download_http.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>

#include <openssl/evp.h>
#include <openssl/sha.h>
#include "httplib.h"

#include "download_file.h"

namespace sd::download {

    struct Url {
        std::string host;
        int port;
        std::string target;
    };

    static constexpr int max_redirects      = 5;
    static constexpr int64_t min_range_size = 16 * 1024 * 1024;

    static bool invalid_url_character(unsigned char c) {
        return c <= 32 || c >= 127 || c == '\\';
    }

    static Url parse_authority(std::string_view authority, int default_port) {
        const auto colon = authority.find(':');
        auto host        = authority.substr(0, colon);
        if (!valid_host(host))
            throw std::runtime_error("invalid URL hostname");
        int port = default_port;
        if (colon != std::string_view::npos) {
            const auto text   = authority.substr(colon + 1);
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), port);
            if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || port <= 0 || port > 65535)
                throw std::runtime_error("invalid URL port");
        }
        return {ascii_lowercase(host), port, {}};
    }

    static Url parse_url(std::string_view url) {
        if (ascii_lowercase(url.substr(0, 8)) != "https://" ||
            std::any_of(url.begin(), url.end(), invalid_url_character))
            throw std::runtime_error("expected an HTTPS URL with percent-encoded special characters");
        url.remove_prefix(8);
        url            = url.substr(0, url.find('#'));
        const auto end = url.find_first_of("/?");
        auto parsed    = parse_authority(url.substr(0, end), 443);
        parsed.target  = end != std::string_view::npos && url[end] == '/' ? "" : "/";
        if (end != std::string_view::npos)
            parsed.target += url.substr(end);
        return parsed;
    }

    static std::string normalize_redirect_path(std::string_view target) {
        const auto query = target.find('?');
        auto path        = target.substr(0, query);
        std::vector<std::string_view> segments;
        path.remove_prefix(1);
        while (true) {
            const auto slash   = path.find('/');
            const auto segment = path.substr(0, slash);
            if (segment == ".." && !segments.empty())
                segments.pop_back();
            if (segment != "." && segment != "..")
                segments.push_back(segment);
            if (slash == std::string_view::npos) {
                if (segment == "." || segment == "..")
                    segments.emplace_back();
                break;
            }
            path.remove_prefix(slash + 1);
        }
        std::string result;
        for (auto segment : segments) {
            result += '/';
            result += segment;
        }
        if (query != std::string_view::npos)
            result += target.substr(query);
        return result;
    }

    static Url redirect_url(Url current, std::string_view location) {
        if (location.empty() || std::any_of(location.begin(), location.end(), invalid_url_character))
            throw std::runtime_error("missing or invalid redirect Location");
        location = location.substr(0, location.find('#'));
        if (location.substr(0, 2) == "//")
            return parse_url("https:" + std::string(location));
        if (location.substr(0, location.find_first_of("/?")).find(':') != std::string_view::npos)
            return parse_url(location);
        if (location.empty())
            return current;

        auto path = std::string_view(current.target);
        path      = path.substr(0, path.find('?'));
        if (location.front() == '?') {
            current.target = std::string(path) + std::string(location);
        } else if (location.front() == '/') {
            current.target = normalize_redirect_path(location);
        } else {
            current.target = normalize_redirect_path(std::string(path.substr(0, path.rfind('/') + 1)) +
                                                     std::string(location));
        }
        return current;
    }

    static std::string proxy_environment(const char* upper, const char* lower) {
        const char* value = std::getenv(lower);
        if (!value)
            value = std::getenv(upper);
        return value ? value : "";
    }

    static bool bypass_proxy(std::string_view list, const Url& url) {
        while (!list.empty()) {
            const auto comma = list.find(',');
            auto entry       = list.substr(0, comma);
            list             = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
            const auto start = entry.find_first_not_of(" \t");
            if (start == std::string_view::npos)
                continue;
            entry = entry.substr(start, entry.find_last_not_of(" \t") - start + 1);
            if (entry == "*")
                return true;
            if (entry.front() == '.')
                entry.remove_prefix(1);
            const auto colon = entry.find(':');
            if (colon != std::string_view::npos && entry.substr(colon + 1) != std::to_string(url.port))
                continue;
            const auto host = ascii_lowercase(entry.substr(0, colon));
            if (!host.empty() && (url.host == host ||
                                  (url.host.size() > host.size() && url.host.compare(url.host.size() - host.size() - 1,
                                                                                     host.size() + 1, "." + host) == 0)))
                return true;
        }
        return false;
    }

    static void configure_proxy(httplib::SSLClient& client, const Url& url) {
        const auto value = proxy_environment("HTTPS_PROXY", "https_proxy");
        if (value.empty() || bypass_proxy(proxy_environment("NO_PROXY", "no_proxy"), url))
            return;
        try {
            auto proxy = std::string_view(value);
            if (proxy.substr(0, 7) == "http://")
                proxy.remove_prefix(7);
            if (!proxy.empty() && proxy.back() == '/')
                proxy.remove_suffix(1);
            const auto parsed = parse_authority(proxy, 80);
            client.set_proxy(parsed.host, parsed.port);
        } catch (const std::exception&) {
            throw std::runtime_error("invalid HTTPS_PROXY (expected an HTTP proxy host and port)");
        }
    }

    static bool is_redirect(int status) {
        return status == 301 || status == 302 || status == 303 || status == 307 || status == 308;
    }

    static void set_raw_get_target(httplib::SSLClient& client, const std::string& target) {
        // httplib's Get handles proxy CONNECT but normalizes query parameters. Restore
        // the original target in its request buffer so CDN signatures survive.
        client.set_header_writer([&target](httplib::Stream& stream, httplib::Headers& headers) {
            const auto* request = dynamic_cast<const httplib::detail::BufferStream*>(&stream);
            if (!request)
                throw std::runtime_error("cannot preserve the HTTPS request target");
            auto& buffer = const_cast<std::string&>(request->get_buffer());
            if (buffer.compare(0, 4, "GET ") == 0)
                buffer = "GET " + target + " HTTP/1.1\r\n";
            return httplib::detail::write_headers(stream, headers);
        });
    }

    static std::string log_url(const Url& url) {
        const auto query = url.target.find('?');
        return "https://" + url.host + (url.port == 443 ? "" : ":" + std::to_string(url.port)) +
               url.target.substr(0, query) + (query == std::string::npos ? "" : "?[redacted]");
    }

    static void configure_client(httplib::SSLClient& client, const Url& url) {
        client.set_path_encode(false);
        client.set_follow_location(false);
        client.enable_server_certificate_verification(true);
        client.enable_server_hostname_verification(true);
        client.set_connection_timeout(10);
        client.set_read_timeout(15);
        client.set_write_timeout(10);
        client.set_decompress(false);
        if (const char* ca = std::getenv("SSL_CERT_FILE"); ca && *ca)
            client.set_ca_cert_path(ca);
        configure_proxy(client, url);
        if (url.target.find('?') != std::string::npos)
            set_raw_get_target(client, url.target);
    }

    static httplib::Headers download_headers(const Url& origin, const Url& url, const BearerAuth& auth) {
        httplib::Headers headers{{"Accept-Encoding", "identity"}};
        if (!auth.token.empty() && origin.host == auth.host && origin.port == auth.port &&
            url.host == auth.host && url.port == auth.port) {
            if (std::any_of(auth.token.begin(), auth.token.end(), invalid_url_character))
                throw std::runtime_error("invalid download bearer token");
            // Apply credentials to the HTTPS GET, after any proxy CONNECT.
            headers.emplace("Authorization", "Bearer " + auth.token);
        }
        return headers;
    }

    static bool identity_encoding(const httplib::Response& response) {
        const auto encoding = response.get_header_value("Content-Encoding");
        return encoding.empty() || ascii_lowercase(encoding) == "identity";
    }

    static constexpr int64_t checkpoint_interval = 1024 * 1024;
    using Sha256                                 = std::array<unsigned char, SHA256_DIGEST_LENGTH>;

    static Sha256 hash_key(std::string_view value) {
        Sha256 hash{};
        if (!SHA256(reinterpret_cast<const unsigned char*>(value.data()), value.size(), hash.data()))
            throw std::runtime_error("cannot hash download checkpoint key");
        return hash;
    }

    static std::string hex_digest(const Sha256& hash) {
        constexpr char hex[] = "0123456789abcdef";
        std::string result;
        for (auto byte : hash) {
            result += hex[byte >> 4];
            result += hex[byte & 15];
        }
        return result;
    }

    struct DownloadRanges {
        struct Footer {
            std::array<char, 8> version;
            Sha256 validator;
            int64_t count;
            std::array<int64_t, max_threads> received;
        };
        static constexpr std::array<char, 8> version{'S', 'D', 'D', 'G', 'L', 'D', 'L', '1'};

        int64_t total;
        Footer footer;

        int count() const { return static_cast<int>(footer.count); }
        int64_t first(int index) const { return (total / count()) * index; }
        int64_t end(int index) const { return index + 1 == count() ? total : first(index + 1); }

        int64_t completed() const {
            int64_t bytes = 0;
            for (int i = 0; i < count(); ++i)
                bytes += footer.received[i];
            return bytes;
        }

        DownloadRanges(StagedFile& file, int64_t length, int count, const std::string& etag)
            : total(length), footer{version, hash_key(etag), count, {}} {
            if (!file.persistent())
                return;

            const auto size = file.size();
            if (size == total) {
                // A process may have stopped between removing the footer and publishing.
                footer.count       = 1;
                footer.received[0] = total;
                return;
            }
            Footer saved{};
            // The footer starts after the payload, so verified data can be
            // published by truncating the footer and renaming the same file.
            if (size == total + static_cast<int64_t>(sizeof(Footer)) &&
                file.seek(total) && file.read(reinterpret_cast<char*>(&saved), sizeof(saved)) &&
                saved.version == version && saved.validator == footer.validator &&
                saved.count >= 1 && saved.count <= max_threads && saved.count <= total) {
                const auto fresh = footer;
                footer           = saved;
                int i            = 0;
                while (i < this->count() && footer.received[i] >= 0 && footer.received[i] <= end(i) - first(i))
                    ++i;
                if (i == this->count())
                    return;
                footer = fresh;
            }
            file.resize(0);
        }

        void save(StagedFile& file, int64_t position) const {
            if (file.persistent() &&
                (!file.seek(total) || !file.write(reinterpret_cast<const char*>(&footer), sizeof(footer)) || !file.seek(position)))
                throw std::runtime_error("cannot save download checkpoint");
        }
    };

    enum class RangeStatus { complete,
                             retryable,
                             ignored,
                             unauthorized,
                             failed };

    struct RangeResult {
        RangeStatus status = RangeStatus::complete;
        std::string detail;
    };

    static bool retryable_http_status(int status) {
        return status == 408 || status == 429 || (status >= 500 && status < 600);
    }

    static bool retryable_transport_error(httplib::Error error) {
        switch (error) {
            case httplib::Error::Connection:
            case httplib::Error::ConnectionTimeout:
            case httplib::Error::ProxyConnection:
            case httplib::Error::Read:
            case httplib::Error::Write:
            case httplib::Error::SSLConnection:
                return true;
            default:
                return false;
        }
    }

    static RangeResult range_failure(int status, bool accepted, httplib::Error error, int64_t received, int64_t length) {
        if (status == 206) {
            if (!accepted)
                return {RangeStatus::retryable, "HTTP 206 with an unexpected Content-Range or encoding"};
            std::string detail = "HTTP 206, received " + std::to_string(received) + " of " + std::to_string(length) + " bytes";
            if (error != httplib::Error::Success)
                detail += " (" + httplib::to_string(error) + ")";
            return {RangeStatus::retryable, std::move(detail)};
        }
        if (status != 0) {
            auto detail = "HTTP " + std::to_string(status);
            if (status == 200)
                return {RangeStatus::ignored, "HTTP 200 instead of HTTP 206"};
            if (status == 401 || status == 403)
                return {RangeStatus::unauthorized, std::move(detail)};
            if (retryable_http_status(status) || status == 412 || status == 416 || is_redirect(status))
                return {RangeStatus::retryable, std::move(detail)};
            return {RangeStatus::failed, std::move(detail)};
        }
        return {retryable_transport_error(error) ? RangeStatus::retryable : RangeStatus::failed, httplib::to_string(error)};
    }

    static RangeResult download_ranges(const Url& url, StagedFile& file, DownloadRanges& ranges, int threads, const std::string& etag, const httplib::Headers& request_headers, uint64_t& transferred, const FileEvents& events) {
        std::vector<int> pending;
        for (int index = 0; index < ranges.count(); ++index) {
            if (ranges.first(index) + ranges.footer.received[index] < ranges.end(index))
                pending.push_back(index);
        }
        if (pending.empty())
            return {};

        RangeResult result;
        std::atomic<bool> stopped{false};
        const auto cancelled = [&] { return stopped.load() || events.cancelled(); };
        std::mutex file_mutex;
        int64_t completed     = ranges.completed();
        int64_t checkpoint_at = completed;
        int64_t position      = -1;
        auto last_progress    = std::chrono::steady_clock::now();
        std::atomic<size_t> next{0};
        const auto worker = [&] {
            try {
                while (!cancelled()) {
                    const auto job = next.fetch_add(1);
                    if (job >= pending.size())
                        return;
                    const int index     = pending[job];
                    const auto start    = ranges.first(index) + ranges.footer.received[index];
                    int64_t offset      = start;
                    const auto end      = ranges.end(index);
                    const auto range    = std::to_string(offset) + "-" + std::to_string(end - 1);
                    const auto expected = "bytes " + range + "/" + std::to_string(ranges.total);
                    httplib::SSLClient client(url.host, url.port);
                    configure_client(client, url);
                    auto headers = request_headers;
                    headers.emplace("Range", "bytes=" + range);
                    if (!etag.empty())
                        headers.emplace("If-Match", etag);
                    int status          = 0;
                    bool accepted       = false;
                    const auto response = client.Get(
                        url.target.substr(0, url.target.find('?')), headers,
                        [&](const httplib::Response& res) {
                            if (cancelled())
                                return false;
                            status   = res.status;
                            accepted = status == 206 && identity_encoding(res) &&
                                       ascii_lowercase(res.get_header_value("Content-Range")) == expected;
                            return accepted;
                        },
                        [&](const char* data, size_t length) {
                            if (cancelled() || length > uint64_t(end - offset))
                                return false;
                            std::lock_guard<std::mutex> lock(file_mutex);
                            if ((position != offset && !file.seek(offset)) || !file.write(data, length))
                                throw std::runtime_error("cannot write downloaded range");
                            offset += int64_t(length);
                            position = offset;
                            ranges.footer.received[index] += int64_t(length);
                            completed += int64_t(length);
                            transferred += std::min<uint64_t>(length, std::numeric_limits<uint64_t>::max() - transferred);
                            if (completed - checkpoint_at >= checkpoint_interval) {
                                ranges.save(file, position);
                                checkpoint_at = completed;
                            }
                            const auto now = std::chrono::steady_clock::now();
                            if (completed == ranges.total || now - last_progress >= std::chrono::milliseconds(250)) {
                                events.progress(completed, ranges.total, transferred);
                                last_progress = now;
                            }
                            return true;
                        });
                    if (response && accepted && offset == end)
                        continue;
                    if (!events.cancelled() && !stopped.exchange(true)) {
                        result        = range_failure(status, accepted, response.error(), offset - start, end - start);
                        result.detail = "bytes " + range + ": " + result.detail;
                    }
                    return;
                }
            } catch (...) {
                stopped.store(true);
                throw;
            }
        };

        const int workers = std::min(threads, static_cast<int>(pending.size()));
        std::vector<std::future<void>> background;
        background.reserve(workers - 1);
        try {
            for (int index = 1; index < workers; ++index)
                background.push_back(std::async(std::launch::async, worker));
            worker();
            for (auto& task : background)
                task.get();
        } catch (...) {
            stopped.store(true);
            throw;
        }
        if (completed > checkpoint_at)
            ranges.save(file, position);
        return result;
    }

    using Digest = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>;

    static Digest make_digest() {
        Digest digest(EVP_MD_CTX_new(), &EVP_MD_CTX_free);
        if (!digest || EVP_DigestInit_ex(digest.get(), EVP_sha256(), nullptr) != 1)
            throw std::runtime_error("cannot start SHA-256");
        return digest;
    }

    static bool hash_download(StagedFile& file, int64_t size, EVP_MD_CTX* digest, const FileEvents& events) {
        std::vector<char> buffer(1024 * 1024);
        if (!file.seek(0))
            throw std::runtime_error("cannot seek in download");
        while (size > 0) {
            if (events.cancelled())
                return false;
            const auto chunk = static_cast<size_t>(std::min<int64_t>(size, buffer.size()));
            if (!file.read(buffer.data(), chunk) || EVP_DigestUpdate(digest, buffer.data(), chunk) != 1)
                throw std::runtime_error("cannot read or hash download");
            size -= chunk;
        }
        return true;
    }

    bool fetch_file(const Request& request, const HostCheck& check_host, int threads, const FileEvents& events, const BearerAuth& auth) {
        const auto origin     = parse_url(request.url);
        auto url              = origin;
        const auto& path      = request.path;
        const auto& sha256    = request.sha256;
        const auto& cancelled = events.cancelled;
        if (std::filesystem::is_regular_file(std::filesystem::symlink_status(path)))
            return !cancelled();
        const auto destination = path.filename().u8string();
        events.log("Attempting download of " + destination + " from " + log_url(url));

        constexpr int max_retries = 2;
        int retries               = 0;
        int64_t retry_progress    = 0;
        uint64_t transferred      = 0;
        bool retried_checkpoint   = false;
        bool refreshed_url        = false;
        bool sequential_only      = false;
        const auto report         = [&](int64_t completed, int64_t total) { events.progress(completed, total, transferred); };
        // `saved` is the byte count a retry resumes from. Only retries that make no saved progress
        // count toward the limit, so an unstable connection can keep resuming a large download.
        const auto retry_download = [&](std::string_view action, const std::string& detail, int64_t saved = 0) {
            if (saved > retry_progress) {
                retry_progress = saved;
                retries        = 0;
            }
            if (retries == max_retries || cancelled())
                return false;
            ++retries;
            events.log(std::string(action) + " for " + destination + " (" + std::to_string(retries) + "/" +
                       std::to_string(max_retries) + "): " + detail);
            std::this_thread::sleep_for(std::chrono::milliseconds(500 * retries));
            return true;
        };
        for (int hop = 0;;) {
            if (cancelled())
                return false;
            check_host(url.host);
            const bool can_refresh_url = !refreshed_url && hop != 0;
            const auto refresh_url     = [&] {
                refreshed_url = true;
                url           = origin;
                hop           = 0;
            };
            httplib::SSLClient client(url.host, url.port);
            configure_client(client, url);
            const auto request_headers = download_headers(origin, url, auth);

            int status = 0;
            std::string location;
            std::string etag;
            std::unique_ptr<StagedFile> file;
            std::optional<DownloadRanges> ranges;
            Digest digest(nullptr, &EVP_MD_CTX_free);
            int64_t completed      = 0;
            int64_t total          = 0;
            int64_t resumed        = 0;
            int64_t checkpoint_at  = 0;
            bool has_length        = false;
            bool fetch_ranges      = false;
            bool advertised_ranges = false;
            auto last_progress     = std::chrono::steady_clock::now();
            // A temporary file that is not a checkpoint is discarded before the next attempt.
            const auto saved_bytes = [&] { return ranges && file && file->persistent() ? ranges->completed() : 0; };

            const auto response = client.Get(
                url.target.substr(0, url.target.find('?')), request_headers,
                [&](const httplib::Response& headers) {
                    status = headers.status;
                    if (is_redirect(status))
                        location = headers.get_header_value("Location");
                    if (status != 200 || cancelled())
                        return false;
                    if (!identity_encoding(headers))
                        throw std::runtime_error("unexpected Content-Encoding from " + url.host);
                    has_length             = headers.has_header("Content-Length");
                    const auto length_hint = headers.get_header_value_u64("Content-Length");
                    if (length_hint > uint64_t(std::numeric_limits<int64_t>::max()))
                        throw std::runtime_error("download is too large");
                    total                    = int64_t(length_hint);
                    const auto accept_ranges = ascii_lowercase(headers.get_header_value("Accept-Ranges"));
                    advertised_ranges        = accept_ranges == "bytes";
                    if (!sequential_only && has_length && total > 0 &&
                        total <= std::numeric_limits<int64_t>::max() - static_cast<int64_t>(sizeof(DownloadRanges::Footer)) &&
                        (accept_ranges.empty() || accept_ranges == "bytes")) {
                        const int range_threads = advertised_ranges
                                                      ? static_cast<int>(std::clamp<int64_t>(total / min_range_size, 1, threads))
                                                      : 1;
                        const auto validator    = headers.get_header_value("ETag");
                        if (validator.size() >= 2 && validator.front() == '"' && validator.back() == '"')
                            etag = validator;
                        const auto key = hex_digest(hash_key(destination + '\0' + sha256));
                        file           = std::make_unique<StagedFile>(path, key + ".part");
                        ranges.emplace(*file, total, range_threads, etag);
                        resumed      = ranges->completed();
                        fetch_ranges = resumed > 0 || ranges->count() > 1;
                        if (fetch_ranges)
                            return false;
                    } else {
                        file = std::make_unique<StagedFile>(path);
                    }
                    if (!file->seek(0))
                        throw std::runtime_error("cannot seek in download");
                    digest = make_digest();
                    events.log("Downloading " + destination);
                    report(0, total);
                    return true;
                },
                [&](const char* data, size_t size) {
                    if (cancelled())
                        return false;
                    const auto limit = has_length ? total : std::numeric_limits<int64_t>::max();
                    if (size > uint64_t(limit - completed) ||
                        !file->write(data, size) || EVP_DigestUpdate(digest.get(), data, size) != 1)
                        throw std::runtime_error("cannot write or hash downloaded data");
                    completed += int64_t(size);
                    transferred += std::min<uint64_t>(size, std::numeric_limits<uint64_t>::max() - transferred);
                    if (ranges) {
                        ranges->footer.received[0] = completed;
                        if (completed - checkpoint_at >= checkpoint_interval) {
                            ranges->save(*file, completed);
                            checkpoint_at = completed;
                        }
                    }
                    const auto now = std::chrono::steady_clock::now();
                    if (completed == total || now - last_progress >= std::chrono::milliseconds(250)) {
                        report(completed, total);
                        last_progress = now;
                    }
                    return true;
                });

            if (!fetch_ranges && ranges && completed > checkpoint_at)
                ranges->save(*file, completed);
            if (!fetch_ranges && file && completed == 0)
                file->discard_checkpoint();
            if (cancelled())
                return false;
            if (is_redirect(status)) {
                if (hop++ == max_redirects)
                    throw std::runtime_error("too many download redirects");
                url = redirect_url(std::move(url), location);
                events.log("HTTP " + std::to_string(status) + " for " + destination + " -> " + log_url(url));
                continue;
            }
            if (!response && status == 0) {
                const auto detail = httplib::to_string(response.error());
                if (retryable_transport_error(response.error()) &&
                    retry_download("Retrying HTTPS download", detail, saved_bytes()))
                    continue;
                throw std::runtime_error("HTTPS request to " + url.host + " failed: " + detail);
            }
            if (response)
                status = response->status;
            if ((status == 401 || status == 403) && can_refresh_url &&
                retry_download("Refreshing download URL", "HTTP " + std::to_string(status))) {
                refresh_url();
                continue;
            }
            if (status != 200) {
                const auto detail = "HTTP " + std::to_string(status);
                if (retryable_http_status(status) && retry_download("Retrying HTTPS download", detail, saved_bytes()))
                    continue;
                throw std::runtime_error(detail + " from " + url.host);
            }
            if (fetch_ranges) {
                if (resumed > 0)
                    events.log("Resuming " + destination + " from " + std::to_string(resumed) + " saved bytes");
                else
                    events.log("Downloading " + destination + " in " + std::to_string(ranges->count()) + " parallel ranges");
                report(resumed, total);
                auto result  = download_ranges(url, *file, *ranges, threads, etag, request_headers, transferred, events);
                bool refresh = false;
                bool restart = false;
                while (result.status == RangeStatus::retryable || result.status == RangeStatus::ignored || result.status == RangeStatus::unauthorized) {
                    refresh = result.status == RangeStatus::unauthorized && can_refresh_url;
                    // A single-stream checkpoint can test Range support even when the origin never advertised it.
                    restart           = result.status == RangeStatus::ignored && !advertised_ranges && ranges->count() == 1;
                    const auto action = refresh   ? "Refreshing download URL"
                                        : restart ? "Restarting sequential download"
                                                  : "Retrying remaining HTTPS ranges";
                    if (!retry_download(action, result.detail, ranges->completed())) {
                        refresh = false;
                        restart = false;
                        break;
                    }
                    if (cancelled() || refresh || restart)
                        break;
                    report(ranges->completed(), total);
                    result = download_ranges(url, *file, *ranges, threads, etag, request_headers, transferred, events);
                }
                if (ranges->completed() == 0)
                    file->discard_checkpoint();
                if (cancelled())
                    return false;
                if (refresh) {
                    refresh_url();
                    continue;
                }
                if (restart) {
                    file->discard_checkpoint();
                    sequential_only = true;
                    continue;
                }
                if (result.status != RangeStatus::complete)
                    throw std::runtime_error("incomplete HTTPS ranges from " + url.host + " after " +
                                             std::to_string(retries) + " retries: " + result.detail);
                events.log("Received " + destination + ". Checking SHA-256.");
                digest = make_digest();
                if (!hash_download(*file, total, digest.get(), events))
                    return false;
            } else {
                if (!response || !file || (has_length && completed != total)) {
                    std::string detail = "received " + std::to_string(completed) + " bytes";
                    if (!response)
                        detail += " (" + httplib::to_string(response.error()) + ")";
                    if (file && (response || retryable_transport_error(response.error())) &&
                        retry_download("Retrying HTTPS download", detail, saved_bytes()))
                        continue;
                    throw std::runtime_error("incomplete HTTPS response from " + url.host + " after " +
                                             std::to_string(retries) + " retries: " + detail);
                }
                report(completed, has_length ? total : completed);
                events.log("Received " + destination + ". Checking SHA-256.");
            }

            Sha256 bytes{};
            unsigned int length = 0;
            if (EVP_DigestFinal_ex(digest.get(), bytes.data(), &length) != 1 || length != bytes.size())
                throw std::runtime_error("cannot finish SHA-256");
            if (hex_digest(bytes) != sha256) {
                file->discard_checkpoint();
                if (resumed > 0 && !retried_checkpoint &&
                    retry_download("Saved download failed SHA-256. Starting over", "discarding invalid checkpoint")) {
                    report(0, total);
                    retried_checkpoint = true;
                    continue;
                }
                throw std::runtime_error("SHA-256 mismatch");
            }
            if (cancelled())
                return false;
            if (file->persistent())
                file->resize(total);
            file->publish();
            file->discard_checkpoint();
            events.log("Verified " + destination + " (SHA-256)");
            return true;
        }
    }

}  // namespace sd::download

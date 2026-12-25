#include "dgl_model_sources.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <iterator>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "common.h"

namespace fs = std::filesystem;

void DGLModelSourceOptions::add_options(ArgOptions& options) {
    options.manual_options.push_back({"", "--autodl", "on|off (default: off). Download missing DGL models",
                                      [this](int argc, const char** argv, int index) {
                                          const std::string_view value = index + 1 < argc ? argv[index + 1] : "";
                                          if (value != "on" && value != "off") {
                                              LOG_ERROR("--autodl requires on or off");
                                              return -1;
                                          }
                                          autodl = value == "on";
                                          return 1;
                                      }});
    options.manual_options.push_back({"", "--download-threads",
                                      "connections per DGL download file (default: " + std::to_string(sd::download::default_threads()) +
                                          ", range: 1-" + std::to_string(sd::download::max_threads) + ")",
                                      [this](int argc, const char** argv, int index) {
                                          const std::string_view value = index + 1 < argc ? argv[index + 1] : "";
                                          int count                    = 0;
                                          const auto end               = value.data() + value.size();
                                          const auto parsed            = std::from_chars(value.data(), end, count);
                                          if (parsed.ec != std::errc{} || parsed.ptr != end || count < 1 || count > sd::download::max_threads) {
                                              LOG_ERROR("--download-threads requires a number from 1 to %d", sd::download::max_threads);
                                              return -1;
                                          }
                                          threads = count;
                                          return 1;
                                      }});
    options.manual_options.push_back({"", "--allow-download-dir", "allow downloads to this directory (repeatable)",
                                      [this](int argc, const char** argv, int index) {
                                          if (++index >= argc || !argv[index][0])
                                              return -1;
                                          dirs.push_back(argv_to_utf8(index, argv));
                                          return 1;
                                      }});
    options.manual_options.push_back({"", "--allow-download-host", "allow HTTPS downloads from this hostname (repeatable)",
                                      [this](int argc, const char** argv, int index) {
                                          if (++index >= argc || !sd::download::valid_host(argv[index])) {
                                              LOG_ERROR("--allow-download-host requires a hostname");
                                              return -1;
                                          }
                                          hosts.push_back(sd::download::ascii_lowercase(argv[index]));
                                          return 1;
                                      }});
}

bool DGLModelSourceOptions::has_options() const {
    return autodl.has_value() || threads.has_value() || !dirs.empty() || !hosts.empty();
}

static bool same_component(const fs::path& lhs, const fs::path& rhs) {
#ifdef _WIN32
    return CompareStringOrdinal(lhs.c_str(), -1, rhs.c_str(), -1, TRUE) == CSTR_EQUAL;
#else
    return lhs == rhs;
#endif
}

static bool inside(const fs::path& root, const fs::path& path) {
    const auto [parent, child] = std::mismatch(root.begin(), root.end(), path.begin(), path.end(), same_component);
    return parent == root.end() && child != path.end();
}

static fs::path canonical_download_root(const fs::path& path) {
    auto root = fs::weakly_canonical(fs::absolute(path));
    if (!root.has_filename() && root.has_relative_path())
        root = root.parent_path();
    const auto status = fs::status(root);
    if (fs::exists(status) && !fs::is_directory(status))
        throw std::runtime_error("download root is not a directory: " + path.u8string());
    return root;
}

DGLModelSources::DGLModelSources(const DGLModelSourceOptions& options,
                                 std::vector<fs::path> model_roots,
                                 std::function<bool(const fs::path&)> readable)
    : cwd_(fs::canonical(fs::current_path())), model_roots_(std::move(model_roots)), readable_(std::move(readable)), hosts_(options.hosts), threads_(options.threads.value_or(sd::download::default_threads())) {
    // A missing root keeps its trailing separator, which adds an empty component that no child has.
    for (auto& root : model_roots_)
        if (!root.has_filename() && root.has_relative_path())
            root = root.parent_path();
    write_roots_.push_back(cwd_);
    for (const auto& dir : options.dirs)
        write_roots_.push_back(canonical_download_root(cwd_ / fs::u8path(dir)));
    write_roots_.insert(write_roots_.end(), model_roots_.begin(), model_roots_.end());
}

static void check_model_host(std::string_view host, const std::vector<std::string>& extra) {
    // https://huggingface.co/docs/hub/en/models-downloading#downloading-behind-a-proxy-or-firewall
    constexpr std::string_view huggingface[] = {
        "huggingface.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs.hf.co",
        "cdn-lfs-us-1.hf.co",
        "cdn-lfs-eu-1.hf.co",
        "cas-bridge.xethub.hf.co",
        "cas-server.xethub.hf.co",
        "cas-server.xethub-eu.hf.co",
        "transfer.xethub.hf.co",
        "transfer.xethub-eu.hf.co",
        "us.aws.cdn.hf.co",
        "us.gcp.cdn.hf.co",
    };
    if (std::find(std::begin(huggingface), std::end(huggingface), host) == std::end(huggingface) &&
        std::find(extra.begin(), extra.end(), host) == extra.end())
        throw std::runtime_error("download hostname is not allowed: " + std::string(host) + " (use --allow-download-host)");
}

struct DGLModelSourceDeclaration {
    std::string path;
    std::string url;
    std::string sha256;
    size_t line = 0;
};

static constexpr std::string_view whitespace = " \t\r";

static std::string_view trim_source(std::string_view value) {
    const auto first = value.find_first_not_of(whitespace);
    if (first == std::string_view::npos)
        return {};
    return value.substr(first, value.find_last_not_of(whitespace) - first + 1);
}

static std::string source_location(size_t line) {
    return "DGL model-source line " + std::to_string(line);
}

static std::runtime_error source_error(size_t line, const std::string& message) {
    return std::runtime_error(source_location(line) + ": " + message);
}

static std::string parse_source_string(std::string_view& rest) {
    if (rest.empty() || rest.front() != '"')
        throw std::runtime_error("expected a double-quoted string");
    size_t end = 1;
    while (end < rest.size() && rest[end] != '"') {
        if (rest[end++] == '\\' && end < rest.size())
            ++end;
    }
    if (end == rest.size())
        throw std::runtime_error("unterminated string");
    auto str = nlohmann::json::parse(rest.begin(), rest.begin() + end + 1, nullptr, false);
    if (!str.is_string())
        throw std::runtime_error("invalid string escape or UTF-8");
    rest.remove_prefix(end + 1);
    auto value = str.get<std::string>();
    if (value.empty() || std::any_of(value.begin(), value.end(), [](unsigned char c) { return c < 32 || c == 127; }))
        throw std::runtime_error("expected a nonempty string without control characters");
    return value;
}

static DGLModelSourceDeclaration parse_model_source(std::string_view rest, size_t line) {
    DGLModelSourceDeclaration entry;
    entry.line = line;
    while (true) {
        const auto colon = rest.find(':');
        if (colon == std::string_view::npos)
            throw std::runtime_error("expected a key and ':'");
        const auto key = trim_source(rest.substr(0, colon));
        rest           = trim_source(rest.substr(colon + 1));
        if (key == "path" && entry.path.empty()) {
            entry.path = parse_source_string(rest);
        } else if (key == "url" && entry.url.empty()) {
            entry.url = parse_source_string(rest);
        } else if (key == "sha256" && entry.sha256.empty()) {
            const auto end = rest.find(',');
            entry.sha256   = sd::download::ascii_lowercase(trim_source(rest.substr(0, end)));
            if (entry.sha256.size() != 64 || entry.sha256.find_first_not_of("0123456789abcdef") != std::string::npos)
                throw std::runtime_error("sha256 must contain 64 hexadecimal digits");
            rest = end == std::string_view::npos ? std::string_view{} : rest.substr(end);
        } else {
            throw std::runtime_error("unknown or repeated field");
        }
        rest = trim_source(rest);
        if (rest.empty())
            break;
        if (rest.front() != ',')
            throw std::runtime_error("expected ',' between fields");
        rest.remove_prefix(1);
    }
    if (entry.path.empty() || entry.url.empty())
        throw std::runtime_error("path and url are required");
    return entry;
}

static std::vector<DGLModelSourceDeclaration> model_sources(std::string_view source) {
    if (source.substr(0, 3) == "\xef\xbb\xbf")
        source.remove_prefix(3);
    constexpr std::string_view directive = "model-source:";
    std::vector<DGLModelSourceDeclaration> entries;
    size_t line_number = 0;
    while (!source.empty()) {
        ++line_number;
        const auto end = source.find('\n');
        auto line      = trim_source(source.substr(0, end));
        source         = end == std::string_view::npos ? std::string_view{} : source.substr(end + 1);
        if (line.empty() || line.substr(0, 2) == "//")
            continue;
        if (line.front() != '#')
            break;
        line = trim_source(line.substr(1));
        if (line.substr(0, directive.size()) != directive)
            continue;
        try {
            entries.push_back(parse_model_source(line.substr(directive.size()), line_number));
        } catch (const std::exception& error) {
            throw source_error(line_number, error.what());
        }
    }
    return entries;
}

static fs::path model_source_path(const fs::path& cwd, const std::string& value) {
    auto path = fs::u8path(value);
#ifdef _WIN32
    path.make_preferred();
    if (path.native().compare(0, 4, L"\\\\?\\") == 0 || path.native().compare(0, 4, L"\\\\.\\") == 0 ||
        (path.has_root_name() && !path.has_root_directory()))
        throw std::runtime_error("invalid Windows model path");
    for (const auto& part : path.relative_path()) {
        const auto name = part.u8string();
        if (name.empty() || name == "." || name == "..")
            continue;
        if (name.back() == ' ' || name.back() == '.' || name.find_first_of(":*?<>|\"") != std::string::npos)
            throw std::runtime_error("invalid Windows model path component");
        auto device = sd::download::ascii_lowercase(name.substr(0, name.find('.')));
        device.erase(device.find_last_not_of(' ') + 1);
        if (device == "con" || device == "prn" || device == "aux" || device == "nul" ||
            device == "conin$" || device == "conout$" ||
            ((device.compare(0, 3, "com") == 0 || device.compare(0, 3, "lpt") == 0) &&
             device.size() >= 4 && (device.substr(3) == "\xc2\xb9" || device.substr(3) == "\xc2\xb2" || device.substr(3) == "\xc2\xb3" || (device.size() == 4 && device.back() >= '0' && device.back() <= '9'))))
            throw std::runtime_error("Windows device names cannot be model paths");
    }
#endif
    return cwd / path;
}

const char* dgl_model_source_state_name(DGLModelSourceStatus::State state) {
    switch (state) {
        case DGLModelSourceStatus::State::Present:
            return "present";
        case DGLModelSourceStatus::State::Missing:
            return "missing";
        case DGLModelSourceStatus::State::NoDigest:
            return "no_digest";
        case DGLModelSourceStatus::State::Blocked:
        default:
            return "blocked";
    }
}

fs::path DGLModelSources::download_target(const DGLModelSourceDeclaration& entry, bool& exists) const {
    exists          = false;
    const auto path = model_source_path(cwd_, entry.path);
#ifdef _WIN32
    // Checking an untrusted UNC path can contact its SMB server before any HTTPS request. A path that
    // the caller approves lexically, such as a configured model, is trusted.
    if (path.native().compare(0, 2, L"\\\\") == 0 &&
        std::none_of(write_roots_.begin(), write_roots_.end(),
                     [&](const auto& root) { return inside(root, path.lexically_normal()); }) &&
        !(readable_ && readable_(path.lexically_normal())))
        throw std::runtime_error("UNC model path requires an explicitly allowed download directory");
#endif
    const auto target = fs::weakly_canonical(path);
    // The server reports these states to clients, so do not reveal files outside its model directories.
    if (!model_roots_.empty() && std::none_of(model_roots_.begin(), model_roots_.end(),
                                              [&](const auto& root) { return inside(root, target); })) {
        exists = readable_ && fs::is_regular_file(fs::status(target)) && readable_(target);
        if (exists)
            return target;
        throw std::runtime_error("download target is outside the server model directories: " + entry.path);
    }
    exists = fs::is_regular_file(fs::status(path));
    if (exists)
        return target;
    if (fs::symlink_status(path).type() != fs::file_type::not_found)
        throw std::runtime_error("target is not a regular file: " + entry.path);
    if (std::any_of(target.begin(), target.end(), [](const auto& part) {
            return sd::download::ascii_lowercase(part.u8string()) == sd::download::cache_directory;
        }))
        throw std::runtime_error("model target is inside the download cache: " + entry.path);
    if (std::none_of(write_roots_.begin(), write_roots_.end(), [&](const auto& root) { return inside(root, target); }))
        throw std::runtime_error("download target is outside the allowed directories: " + entry.path +
                                 " (use --allow-download-dir)");
    return target;
}

std::vector<DGLModelSourceStatus> DGLModelSources::inspect(std::string_view source) const {
    const auto entries = model_sources(source);
    std::vector<DGLModelSourceStatus> result;
    std::vector<std::pair<fs::path, const DGLModelSourceDeclaration*>> targets;
    for (const auto& entry : entries) {
        DGLModelSourceStatus status{entry.path, entry.url, entry.sha256, entry.line};
        try {
            bool exists       = false;
            const auto target = download_target(entry, exists);
            if (exists) {
                status.state = DGLModelSourceStatus::State::Present;
            } else if (entry.sha256.empty()) {
                status.state  = DGLModelSourceStatus::State::NoDigest;
                status.reason = "declaration has no sha256 digest";
            } else {
                auto previous = std::find_if(targets.begin(), targets.end(), [&](const auto& item) {
                    return same_component(item.first, target);
                });
                if (previous != targets.end()) {
                    if (previous->second->url != entry.url || previous->second->sha256 != entry.sha256)
                        throw std::runtime_error("conflicting declaration for " + entry.path +
                                                 " on line " + std::to_string(previous->second->line));
                    // Another spelling of the same file stays selectable by its declared path.
                    if (previous->second->path == entry.path)
                        continue;
                } else {
                    check_model_host(sd::download::url_host(entry.url), hosts_);
                    targets.emplace_back(target, &entry);
                }
            }
        } catch (const std::exception& error) {
            status.state  = DGLModelSourceStatus::State::Blocked;
            status.reason = error.what();
        }
        result.push_back(std::move(status));
    }
    return result;
}

bool DGLModelSources::PathLess::operator()(const fs::path& lhs, const fs::path& rhs) const {
#ifdef _WIN32
    return CompareStringOrdinal(lhs.c_str(), -1, rhs.c_str(), -1, TRUE) == CSTR_LESS_THAN;
#else
    return lhs.native() < rhs.native();
#endif
}

std::vector<DGLModelSources::Target> DGLModelSources::declared_targets(std::string_view source, const std::vector<std::string>& paths) const {
    const auto entries = model_sources(source);
    for (const auto& path : paths)
        if (std::none_of(entries.begin(), entries.end(), [&](const auto& entry) { return entry.path == path; }))
            throw std::runtime_error("model path has no model-source declaration: " + path);
    std::vector<Target> targets;
    for (const auto& entry : entries) {
        if (!paths.empty() && std::find(paths.begin(), paths.end(), entry.path) == paths.end())
            continue;
        if (entry.sha256.empty()) {
            if (!paths.empty())
                throw source_error(entry.line, "a sha256 digest is required to download " + entry.path);
            continue;
        }
        try {
            bool exists       = false;
            const auto target = download_target(entry, exists);
            if (exists) {
                targets.push_back({target, entry.path, entry.url, entry.sha256, entry.line, true});
                continue;
            }
            auto previous = std::find_if(targets.begin(), targets.end(), [&](const auto& item) {
                return !item.exists && same_component(item.path, target);
            });
            if (previous != targets.end()) {
                if (previous->url != entry.url || previous->sha256 != entry.sha256)
                    throw std::runtime_error("conflicting declaration for " + entry.path +
                                             " on line " + std::to_string(previous->line));
                continue;
            }
            targets.push_back({target, entry.path, entry.url, entry.sha256, entry.line});
        } catch (const std::exception& error) {
            throw source_error(entry.line, error.what());
        }
    }
    return targets;
}

DGLModelSources::Reservation::Reservation(Reservation&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), keys_(std::move(other.keys_)) {}

DGLModelSources::Reservation& DGLModelSources::Reservation::operator=(Reservation&& other) noexcept {
    if (this != &other) {
        release();
        owner_ = std::exchange(other.owner_, nullptr);
        keys_  = std::move(other.keys_);
    }
    return *this;
}

DGLModelSources::Reservation::~Reservation() {
    release();
}

void DGLModelSources::Reservation::release() noexcept {
    if (!owner_)
        return;
    {
        std::lock_guard<std::mutex> lock(owner_->active_mutex_);
        for (const auto& key : keys_) {
            auto found = owner_->active_.find(key);
            if (found != owner_->active_.end() && --found->second.users == 0)
                owner_->active_.erase(found);
        }
    }
    owner_->active_changed_.notify_all();
    owner_ = nullptr;
    keys_.clear();
}

DGLModelSources::Reservation DGLModelSources::reserve_targets(const std::vector<Target>& targets) const {
    Reservation reservation;
    reservation.owner_ = this;
    reservation.keys_.reserve(targets.size());
    // Declared after the reservation so that an exception unlocks before the reservation releases.
    std::lock_guard<std::mutex> lock(active_mutex_);
    for (const auto& target : targets) {
        auto found = active_.find(target.path);
        if (found != active_.end() && found->second.sha256 != target.sha256)
            throw DGLModelSourceConflict(source_error(target.line, "another download of " + target.declared + " expects a different sha256").what());
        if (target.exists)
            continue;
        // Copies first, so that nothing that follows the count increment can throw.
        auto key = target.path;
        if (found == active_.end())
            found = active_.emplace(target.path, ActiveTarget{target.sha256, 0}).first;
        ++found->second.users;
        reservation.keys_.push_back(std::move(key));
    }
    return reservation;
}

DGLModelSources::Reservation DGLModelSources::reserve(std::string_view source, const std::vector<std::string>& paths) const {
    return reserve_targets(declared_targets(source, paths));
}

bool DGLModelSources::prepare(std::string_view source, const sd::download::Events& events, const std::vector<std::string>& paths) const {
    const auto cancelled = [&] { return events.cancelled && events.cancelled(); };
    const auto targets   = declared_targets(source, paths);
    if (std::all_of(targets.begin(), targets.end(), [](const auto& target) { return target.exists; }))
        return !cancelled();
    const auto reservation = reserve_targets(targets);

    // Downloads in one process take turns, so --download-threads bounds all of them. A target that
    // the previous holder finished already exists and is skipped.
    struct Slot {
        const DGLModelSources& owner;
        bool held = false;
        ~Slot() {
            if (!held)
                return;
            {
                std::lock_guard<std::mutex> lock(owner.active_mutex_);
                owner.fetching_ = false;
            }
            owner.active_changed_.notify_all();
        }
    } slot{*this};
    {
        std::unique_lock<std::mutex> lock(active_mutex_);
        if (fetching_ && events.log)
            events.log("Waiting for another model download to finish");
        while (fetching_) {
            if (cancelled())
                return false;
            active_changed_.wait_for(lock, std::chrono::milliseconds(100));
        }
        fetching_ = slot.held = true;
    }

    std::vector<sd::download::Request> requests;
    requests.reserve(targets.size());
    for (const auto& target : targets) {
        // A target that existed when reserving is not reserved, so it is never downloaded.
        std::error_code error;
        if (target.exists || fs::is_regular_file(target.path, error))
            continue;
        requests.push_back({target.path, target.url, target.sha256, source_location(target.line) + ": " + target.declared});
    }
    const char* token = std::getenv("HF_TOKEN");
    return sd::download::fetch(
        requests, [&](std::string_view host) { check_model_host(host, hosts_); }, threads_, events,
        {"huggingface.co", token ? token : ""});
}

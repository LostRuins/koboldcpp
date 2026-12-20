#include "routes.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

#include "server_access.h"
#include "stable-diffusion.h"

#ifdef _WIN32
#include <winternl.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace media_view {
    namespace fs = std::filesystem;

#ifdef _WIN32
    class FileHandle {
        HANDLE handle_;

    public:
        explicit FileHandle(HANDLE handle = INVALID_HANDLE_VALUE) : handle_(handle) {}
        ~FileHandle() {
            if (*this)
                CloseHandle(handle_);
        }
        FileHandle(FileHandle&& other) noexcept : handle_(std::exchange(other.handle_, INVALID_HANDLE_VALUE)) {}
        FileHandle& operator=(FileHandle&& other) noexcept {
            std::swap(handle_, other.handle_);
            return *this;
        }
        explicit operator bool() const { return handle_ != INVALID_HANDLE_VALUE; }
        HANDLE get() const { return handle_; }
    };

    static FileHandle open_directory(const fs::path& path) {
        return FileHandle(CreateFileW(path.c_str(), FILE_TRAVERSE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                      OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr));
    }

    static FileHandle open_child(const FileHandle& parent, const fs::path& part, bool directory) {
        static const auto open_file = reinterpret_cast<decltype(&NtOpenFile)>(
            GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtOpenFile"));
        if (!open_file)
            return FileHandle();
        auto name        = part.native();
        const auto bytes = static_cast<USHORT>(name.size() * sizeof(wchar_t));
        UNICODE_STRING relative{bytes, bytes, name.data()};
        OBJECT_ATTRIBUTES object;
        InitializeObjectAttributes(&object, &relative, OBJ_CASE_INSENSITIVE, parent.get(), nullptr);
        IO_STATUS_BLOCK status{};
        HANDLE handle     = INVALID_HANDLE_VALUE;
        const auto access = (directory ? FILE_TRAVERSE : FILE_READ_DATA) | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
        // A handle-relative open keeps every component under the directory already checked.
        if (open_file(&handle, access, &object, &status, FILE_SHARE_READ | FILE_SHARE_WRITE,
                      FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT) < 0)
            return FileHandle();
        FileHandle file(handle);
        BY_HANDLE_FILE_INFORMATION info{};
        if (GetFileType(handle) != FILE_TYPE_DISK || !GetFileInformationByHandle(handle, &info) ||
            (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
            static_cast<bool>(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != directory ||
            (!directory && info.nNumberOfLinks != 1))
            return FileHandle();
        return file;
    }

    static uint64_t file_size(const FileHandle& file) {
        LARGE_INTEGER size{};
        return GetFileSizeEx(file.get(), &size) && size.QuadPart > 0 ? static_cast<uint64_t>(size.QuadPart) : 0;
    }

    static size_t read_at(const FileHandle& file, size_t offset, char* buffer, size_t length) {
        LARGE_INTEGER position{};
        position.QuadPart = static_cast<LONGLONG>(offset);
        DWORD count       = 0;
        if (!SetFilePointerEx(file.get(), position, nullptr, FILE_BEGIN) ||
            !ReadFile(file.get(), buffer, static_cast<DWORD>(length), &count, nullptr))
            return 0;
        return count;
    }

    static HANDLE create_relative(const FileHandle& parent, const fs::path& part, ACCESS_MASK access, ULONG share,
                                  ULONG disposition, ULONG options) {
        static const auto create_file = reinterpret_cast<decltype(&NtCreateFile)>(
            GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtCreateFile"));
        if (!create_file)
            return INVALID_HANDLE_VALUE;
        auto name        = part.native();
        const auto bytes = static_cast<USHORT>(name.size() * sizeof(wchar_t));
        UNICODE_STRING relative{bytes, bytes, name.data()};
        OBJECT_ATTRIBUTES object;
        InitializeObjectAttributes(&object, &relative, OBJ_CASE_INSENSITIVE, parent.get(), nullptr);
        IO_STATUS_BLOCK status{};
        HANDLE handle = INVALID_HANDLE_VALUE;
        if (create_file(&handle, access, &object, &status, nullptr, FILE_ATTRIBUTE_NORMAL, share, disposition,
                        options | FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT, nullptr, 0) < 0)
            return INVALID_HANDLE_VALUE;
        return handle;
    }

    static FileHandle open_or_create_directory(const FileHandle& parent, const fs::path& part) {
        // Creating a child is checked against the directory's ACL, not the rights granted to this handle, so an
        // ancestor the server cannot write to still works.
        FileHandle directory(create_relative(parent, part, FILE_TRAVERSE | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
                                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_OPEN_IF, FILE_DIRECTORY_FILE));
        BY_HANDLE_FILE_INFORMATION info{};
        if (!directory || !GetFileInformationByHandle(directory.get(), &info) ||
            (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) || !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
            return FileHandle();
        return directory;
    }

    // FILE_CREATE fails on any existing entry, links included, so nothing outside the directory is opened.
    static FileHandle create_new_file(const FileHandle& parent, const fs::path& part) {
        return FileHandle(create_relative(parent, part, FILE_WRITE_DATA | DELETE | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
                                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_CREATE, FILE_NON_DIRECTORY_FILE));
    }

    static bool write_all(const FileHandle& file, std::string_view bytes) {
        while (!bytes.empty()) {
            DWORD count      = 0;
            const auto chunk = static_cast<DWORD>(std::min<size_t>(bytes.size(), 1u << 30));
            if (!WriteFile(file.get(), bytes.data(), chunk, &count, nullptr) || count == 0)
                return false;
            bytes.remove_prefix(count);
        }
        return true;
    }

    static bool replace_child(const FileHandle& parent, const FileHandle& file, const fs::path&, const fs::path& to) {
        using SetInformationFile  = LONG(NTAPI*)(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG, ULONG);
        static const auto set_info = reinterpret_cast<SetInformationFile>(
            GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtSetInformationFile"));
        if (!set_info)
            return false;
        const auto& name = to.native();
        std::vector<char> buffer(sizeof(FILE_RENAME_INFO) + name.size() * sizeof(wchar_t));
        auto* info            = reinterpret_cast<FILE_RENAME_INFO*>(buffer.data());
        info->ReplaceIfExists = TRUE;
        info->RootDirectory   = parent.get();
        info->FileNameLength  = static_cast<DWORD>(name.size() * sizeof(wchar_t));
        std::copy(name.begin(), name.end(), info->FileName);
        IO_STATUS_BLOCK status{};
        constexpr ULONG file_rename_information = 10;
        return set_info(file.get(), &status, info, static_cast<ULONG>(buffer.size()), file_rename_information) >= 0;
    }

    static void discard_new_file(const FileHandle&, const FileHandle& file, const fs::path&) {
        FILE_DISPOSITION_INFO disposition{TRUE};
        SetFileInformationByHandle(file.get(), FileDispositionInfo, &disposition, sizeof(disposition));
    }
#else
    class FileHandle {
        int fd_;

    public:
        explicit FileHandle(int fd = -1) : fd_(fd) {}
        ~FileHandle() {
            if (*this)
                close(fd_);
        }
        FileHandle(FileHandle&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
        FileHandle& operator=(FileHandle&& other) noexcept {
            std::swap(fd_, other.fd_);
            return *this;
        }
        explicit operator bool() const { return fd_ >= 0; }
        int get() const { return fd_; }
    };

    static FileHandle open_directory(const fs::path& path) {
        return FileHandle(open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    }

    static FileHandle open_child(const FileHandle& parent, const fs::path& part, bool directory) {
        const auto flags = O_RDONLY | O_NOFOLLOW | O_CLOEXEC | (directory ? O_DIRECTORY : O_NONBLOCK);
        return FileHandle(openat(parent.get(), part.c_str(), flags));
    }

    static uint64_t file_size(const FileHandle& file) {
        struct stat info{};
        if (fstat(file.get(), &info) != 0 || !S_ISREG(info.st_mode) || info.st_nlink != 1 || info.st_size <= 0)
            return 0;
        return static_cast<uint64_t>(info.st_size);
    }

    static size_t read_at(const FileHandle& file, size_t offset, char* buffer, size_t length) {
        ssize_t count;
        do {
            count = pread(file.get(), buffer, length, static_cast<off_t>(offset));
        } while (count < 0 && errno == EINTR);
        return count > 0 ? static_cast<size_t>(count) : 0;
    }

    static FileHandle open_or_create_directory(const FileHandle& parent, const fs::path& part) {
        if (mkdirat(parent.get(), part.c_str(), 0777) != 0 && errno != EEXIST)
            return FileHandle();
        return open_child(parent, part, true);
    }

    static FileHandle create_new_file(const FileHandle& parent, const fs::path& part) {
        return FileHandle(openat(parent.get(), part.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644));
    }

    static bool write_all(const FileHandle& file, std::string_view bytes) {
        while (!bytes.empty()) {
            const auto count = write(file.get(), bytes.data(), bytes.size());
            if (count < 0 && errno == EINTR)
                continue;
            if (count <= 0)
                return false;
            bytes.remove_prefix(static_cast<size_t>(count));
        }
        return true;
    }

    static bool replace_child(const FileHandle& parent, const FileHandle&, const fs::path& from, const fs::path& to) {
        return renameat(parent.get(), from.c_str(), parent.get(), to.c_str()) == 0;
    }

    static void discard_new_file(const FileHandle& parent, const FileHandle&, const fs::path& name) {
        unlinkat(parent.get(), name.c_str(), 0);
    }
#endif

    static bool valid_component(std::string_view part) {
        return !part.empty() && part.size() <= 1020 && part != "." && part != ".." &&
               part.back() != '.' && part.back() != ' ' && part.find_first_of("\\:*?\"<>|") == std::string_view::npos &&
               std::none_of(part.begin(), part.end(), [](unsigned char c) { return c < 32 || c == 127; });
    }

    static FileHandle open_output_root(const fs::path& path) {
        auto root           = path.root_path();
        const auto relative = path.relative_path();
        auto part           = relative.begin();
#ifdef _WIN32
        // A UNC path needs the share name before it can be opened as a directory.
        if (path.root_name().native().compare(0, 2, L"\\\\") == 0 && part != relative.end()) {
            root /= *part;
            ++part;
        }
#endif
        auto directory = open_directory(root);
        for (; directory && part != relative.end(); ++part)
            directory = open_child(directory, *part, true);
        return directory;
    }

    static FileHandle open_media(const fs::path& output_root, const std::string& root, std::string_view path) {
        FileHandle parent;
        if (root == "output") {
            parent = open_output_root(output_root);
        } else if (root == "input" || root == "assets") {
            const auto cwd = open_directory(".");
            if (cwd)
                parent = open_child(cwd, root, true);
        }
        while (parent) {
            const auto slash = path.find('/');
            const auto part  = path.substr(0, slash);
            if (!valid_component(part))
                break;
            const bool directory = slash != std::string_view::npos;
            auto child           = open_child(parent, fs::u8path(part), directory);
            if (!directory)
                return child;
            parent = std::move(child);
            path.remove_prefix(slash + 1);
        }
        return FileHandle();
    }

    static size_t ebml_vint_width(std::string_view bytes, size_t max_width) {
        if (bytes.empty())
            return 0;
        const auto first = static_cast<unsigned char>(bytes.front());
        for (size_t width = 1; width <= std::min(max_width, bytes.size()); ++width) {
            if (first & (0x80u >> (width - 1)))
                return width;
        }
        return 0;
    }

    static bool read_ebml_size(std::string_view& bytes, uint64_t& size) {
        const auto width = ebml_vint_width(bytes, 8);
        if (width == 0)
            return false;
        size = static_cast<unsigned char>(bytes.front()) & (0xffu >> width);
        for (size_t i = 1; i < width; ++i)
            size = (size << 8) | static_cast<unsigned char>(bytes[i]);
        bytes.remove_prefix(width);
        return size != (uint64_t{1} << (7 * width)) - 1;
    }

    static bool has_webm_doctype(std::string_view header, uint64_t file_size) {
        constexpr std::string_view ebml_id = "\x1a\x45\xdf\xa3";
        if (header.substr(0, ebml_id.size()) != ebml_id)
            return false;
        const auto probe_size = header.size();
        header.remove_prefix(ebml_id.size());
        uint64_t size;
        if (!read_ebml_size(header, size))
            return false;
        const auto prefix_size = probe_size - header.size();
        if (prefix_size > file_size || size > file_size - prefix_size)
            return false;
        header = header.substr(0, static_cast<size_t>(size));
        while (!header.empty()) {
            const auto width = ebml_vint_width(header, 4);
            if (width == 0)
                return false;
            const bool is_doctype = header.substr(0, width) == "\x42\x82";
            header.remove_prefix(width);
            if (!read_ebml_size(header, size) || size > header.size())
                return false;
            if (is_doctype)
                return header.substr(0, static_cast<size_t>(size)) == "webm";
            header.remove_prefix(static_cast<size_t>(size));
        }
        return false;
    }

    static const char* media_type(std::string extension, std::string_view header, uint64_t size) {
        for (auto& ch : extension) {
            if (ch >= 'A' && ch <= 'Z')
                ch += 'a' - 'A';
        }
        if (extension == ".png" && header.substr(0, 8) == "\x89PNG\r\n\x1a\n")
            return "image/png";
        if ((extension == ".jpg" || extension == ".jpeg") && header.substr(0, 3) == "\xff\xd8\xff")
            return "image/jpeg";
        if (extension == ".gif" && (header.substr(0, 6) == "GIF87a" || header.substr(0, 6) == "GIF89a"))
            return "image/gif";
        if (extension == ".webp" && header.size() >= 16 && header.substr(0, 4) == "RIFF" && header.substr(8, 7) == "WEBPVP8" &&
            (header[15] == ' ' || header[15] == 'L' || header[15] == 'X'))
            return "image/webp";
        if (extension == ".wav" && header.size() >= 12 && header.substr(0, 4) == "RIFF" && header.substr(8, 4) == "WAVE")
            return "audio/wav";
        if (extension == ".mp3" && (header.substr(0, 3) == "ID3" ||
                                    (header.size() >= 2 && static_cast<unsigned char>(header[0]) == 0xff &&
                                     (static_cast<unsigned char>(header[1]) & 0xe0) == 0xe0)))
            return "audio/mpeg";
        if (extension == ".flac" && header.substr(0, 4) == "fLaC")
            return "audio/flac";
        if (extension == ".ogg" && header.substr(0, 4) == "OggS")
            return "audio/ogg";
        if (extension == ".webm" && has_webm_doctype(header, size))
            return "video/webm";
        if (extension == ".avi" && header.size() >= 12 && header.substr(0, 4) == "RIFF" && header.substr(8, 4) == "AVI ")
            return "video/x-msvideo";
        if (extension == ".mp4" && header.size() >= 16 && header.substr(4, 4) == "ftyp") {
            uint32_t box_size = 0;
            for (size_t i = 0; i < 4; ++i)
                box_size = (box_size << 8) | static_cast<unsigned char>(header[i]);
            if (box_size >= 16 && box_size <= size)
                return "video/mp4";
        }
        return nullptr;
    }

    static bool set_media_content(const fs::path& output_root,
                                  const std::string& root,
                                  const std::string& path,
                                  httplib::Response& res) {
        auto file = open_media(output_root, root, path);
        if (!file)
            return false;
        const auto size = file_size(file);
        if (size == 0 || size > std::numeric_limits<size_t>::max())
            return false;
        std::array<char, 256> header;
        const auto count     = read_at(file, 0, header.data(), header.size());
        const auto extension = path.find_last_of('.');
        if (extension == std::string::npos)
            return false;
        const auto* type = media_type(path.substr(extension), {header.data(), count}, size);
        if (!type)
            return false;
        res.set_header("Accept-Ranges", "bytes");
        res.set_content_provider(static_cast<size_t>(size), type,
                                 [file = std::make_shared<FileHandle>(std::move(file))](size_t offset, size_t length, httplib::DataSink& sink) {
                                     std::array<char, 64 * 1024> buffer;
                                     const auto count = read_at(*file, offset, buffer.data(), std::min(length, buffer.size()));
                                     return count != 0 && sink.write(buffer.data(), count);
                                 });
        return true;
    }

    static const char* media_kind(std::string extension) {
        for (auto& ch : extension) {
            if (ch >= 'A' && ch <= 'Z')
                ch += 'a' - 'A';
        }
        if (extension == ".png" || extension == ".jpg" || extension == ".jpeg" || extension == ".gif" || extension == ".webp")
            return "image";
        if (extension == ".mp4" || extension == ".webm" || extension == ".avi")
            return "video";
        if (extension == ".wav" || extension == ".mp3" || extension == ".flac" || extension == ".ogg")
            return "audio";
        return nullptr;
    }

    static bool valid_utf8(std::string_view text) {
        for (size_t index = 0; index < text.size();) {
            const auto lead = static_cast<unsigned char>(text[index]);
            size_t length   = lead < 0x80 ? 1 : (lead >> 5) == 0x06 ? 2
                                            : (lead >> 4) == 0x0e   ? 3
                                            : (lead >> 3) == 0x1e   ? 4
                                                                    : 0;
            if (length == 0 || index + length > text.size())
                return false;
            uint32_t code = length == 1 ? lead : lead & (0x7f >> length);
            for (size_t offset = 1; offset < length; ++offset) {
                const auto next = static_cast<unsigned char>(text[index + offset]);
                if ((next & 0xc0) != 0x80)
                    return false;
                code = (code << 6) | (next & 0x3f);
            }
            static const uint32_t minimum[] = {0, 0, 0x80, 0x800, 0x10000};
            if (code < minimum[length] || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff))
                return false;
            index += length;
        }
        return true;
    }

    static void list_media(const std::string& root, json& items) {
        constexpr size_t max_files = 10000;
        std::error_code ec;
        const fs::path base = fs::u8path(root);
        if (!fs::is_directory(fs::symlink_status(base, ec)))
            return;
        fs::recursive_directory_iterator it(base, fs::directory_options::skip_permission_denied, ec), end;
        for (; !ec && it != end && items.size() < max_files; it.increment(ec)) {
            const auto type = it->symlink_status(ec).type();
            if (ec)
                break;
            if (type != fs::file_type::directory && type != fs::file_type::regular)
                it.disable_recursion_pending();
            if (type != fs::file_type::regular)
                continue;
            try {
                const auto path  = it->path().lexically_relative(base).generic_u8string();
                const auto* kind = media_kind(it->path().extension().u8string());
                if (!kind)
                    continue;
                bool valid = valid_utf8(path);
                for (size_t start = 0; valid && start <= path.size();) {
                    const auto slash = std::min(path.find('/', start), path.size());
                    valid            = valid_component(std::string_view(path).substr(start, slash - start));
                    start            = slash + 1;
                }
                if (valid)
                    items.push_back({{"root", root}, {"path", path}, {"kind", kind}});
            } catch (const std::system_error&) {
                // Names that cannot be represented as UTF-8 cannot be requested from the view endpoint.
            }
        }
    }

    static void write_metadata_response(httplib::Response& res, int status, const json& body) {
        res.status = status;
        res.set_header("Cache-Control", "no-store");
        res.set_content(body.dump(), "application/json");
    }

    constexpr size_t max_media_bytes = 256 * 1024 * 1024;

    static void write_dgl_source(httplib::Response& res, const std::string& bytes) {
        const char* report = sd_read_media_metadata(bytes.data(), bytes.size(), false);
        if (!report)
            return write_metadata_response(res, 422, {{"error", sd_get_last_error()}});
        write_metadata_response(res, 200, json::parse(report).at("dgl"));
    }

    static void reject_upload(httplib::Response& res, int status, const char* message) {
        SDHttpServer::close_after_response();
        write_metadata_response(res, status, {{"error", message}});
    }

    static void inspect_uploaded_metadata(const httplib::Request& req, httplib::Response& res, const httplib::ContentReader& reader) {
        if (req.get_header_value("Content-Type") != "application/octet-stream")
            return reject_upload(res, 415, "Expected binary media");
        if (req.get_header_value_u64("Content-Length") > max_media_bytes)
            return reject_upload(res, 413, "File is too large to inspect");
        std::string bytes;
        bool too_large = false;
        if (!reader([&](const char* data, size_t size) {
                too_large = size > max_media_bytes - bytes.size();
                if (!too_large)
                    bytes.append(data, size);
                return !too_large;
            }))
            return reject_upload(res, too_large ? 413 : 400, too_large ? "File is too large to inspect" : "Could not read the file");
        write_dgl_source(res, bytes);
    }

    static void inspect_saved_metadata(const fs::path& output_root, const httplib::Request& req, httplib::Response& res) {
        if (req.get_param_value_count("root") != 1 || req.get_param_value_count("path") != 1)
            return write_metadata_response(res, 404, {{"error", "Media file not found"}});
        std::string bytes;
        try {
            const auto file = open_media(output_root, req.get_param_value("root"), req.get_param_value("path"));
            const auto size = file ? file_size(file) : 0;
            if (size == 0)
                return write_metadata_response(res, 404, {{"error", "Media file not found"}});
            if (size > max_media_bytes)
                return write_metadata_response(res, 413, {{"error", "File is too large to inspect"}});
            bytes.resize(static_cast<size_t>(size));
            for (size_t offset = 0; offset < bytes.size();) {
                const auto count = read_at(file, offset, bytes.data() + offset, bytes.size() - offset);
                if (count == 0)
                    return write_metadata_response(res, 404, {{"error", "Media file not found"}});
                offset += count;
            }
        } catch (const std::system_error&) {
            // Match /view when a path cannot be represented or opened.
            return write_metadata_response(res, 404, {{"error", "Media file not found"}});
        }
        write_dgl_source(res, bytes);
    }

    static std::string upload_stem(std::string name) {
        const auto slash = name.find_last_of("/\\");
        if (slash != std::string::npos)
            name.erase(0, slash + 1);
        const auto dot = name.find_last_of('.');
        if (dot != std::string::npos)
            name.erase(dot);
        if (!valid_utf8(name))
            name.clear();
        for (auto& ch : name) {
            const auto c = static_cast<unsigned char>(ch);
            if (c < 32 || c == 127 || std::string_view(":*?\"<>|").find(ch) != std::string_view::npos)
                ch = '_';
        }
        // Keep room for the hash suffix and trim on a UTF-8 boundary.
        constexpr size_t max_stem_bytes = 80;
        if (name.size() > max_stem_bytes) {
            size_t end = max_stem_bytes;
            while (end > 0 && (static_cast<unsigned char>(name[end]) & 0xc0) == 0x80)
                --end;
            name.resize(end);
        }
        while (!name.empty() && (name.back() == '.' || name.back() == ' '))
            name.pop_back();
        while (!name.empty() && name.front() == ' ')
            name.erase(0, 1);
        return name.empty() ? "upload" : name;
    }

    static std::string content_hash(std::string_view bytes) {
        uint64_t hash = 0xcbf29ce484222325ull;
        for (const auto c : bytes) {
            hash ^= static_cast<unsigned char>(c);
            hash *= 0x100000001b3ull;
        }
        char text[17];
        std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash));
        return std::string(text, 12);
    }

    static bool same_content(const FileHandle& parent, const fs::path& part, std::string_view bytes) {
        const auto file = open_child(parent, part, false);
        if (!file || file_size(file) != bytes.size())
            return false;
        std::array<char, 64 * 1024> buffer;
        for (size_t offset = 0; offset < bytes.size();) {
            const auto count = read_at(file, offset, buffer.data(), std::min(buffer.size(), bytes.size() - offset));
            if (count == 0 || std::memcmp(buffer.data(), bytes.data() + offset, count) != 0)
                return false;
            offset += count;
        }
        return true;
    }

    static void upload_media(const httplib::Request& req, httplib::Response& res, const httplib::ContentReader& reader) {
        if (req.get_header_value("Content-Type") != "application/octet-stream")
            return reject_upload(res, 415, "Expected binary media");
        if (req.get_header_value_u64("Content-Length") > max_media_bytes)
            return reject_upload(res, 413, "File is too large to upload");
        const auto name       = req.get_param_value("name");
        const auto dot        = name.find_last_of('.');
        std::string extension = dot == std::string::npos ? "" : name.substr(dot);
        for (auto& ch : extension) {
            if (ch >= 'A' && ch <= 'Z')
                ch += 'a' - 'A';
        }
        const auto* kind = media_kind(extension);
        if (req.get_param_value_count("name") != 1 || !kind)
            return reject_upload(res, 400, "Expected a PNG, JPEG, GIF, WebP, MP4, WebM, AVI, WAV, MP3, FLAC, or Ogg file name");
        std::string bytes;
        bool too_large = false;
        if (!reader([&](const char* data, size_t size) {
                too_large = size > max_media_bytes - bytes.size();
                if (!too_large)
                    bytes.append(data, size);
                return !too_large;
            }))
            return reject_upload(res, too_large ? 413 : 400, too_large ? "File is too large to upload" : "Could not read the file");
        if (bytes.empty() || !media_type(extension, std::string_view(bytes).substr(0, 256), bytes.size()))
            return write_metadata_response(res, 415, {{"error", "The file content does not match its extension"}});

        // Every step goes through checked directory handles: media view refuses links, and a link planted in the
        // upload directory must not redirect a write outside it.
        const auto cwd       = open_directory(".");
        const auto input     = cwd ? open_or_create_directory(cwd, "input") : FileHandle();
        const auto directory = input ? open_or_create_directory(input, "web-uploads") : FileHandle();
        if (!directory)
            return write_metadata_response(res, 500, {{"error", "input/web-uploads is not a usable directory"}});

        const auto file_name = upload_stem(name) + "-" + content_hash(bytes) + extension;
        const auto target    = fs::u8path(file_name);
        bool reusable        = same_content(directory, target, bytes);
        if (!reusable) {
            static std::atomic<unsigned> counter{0};
            static const auto process_token = std::to_string(std::random_device{}());
            FileHandle file;
            fs::path temporary;
            for (int attempt = 0; !file && attempt < 8; ++attempt) {
                temporary = fs::u8path("." + file_name + "." + process_token + "-" + std::to_string(++counter) + ".tmp");
                file      = create_new_file(directory, temporary);
            }
            if (!file)
                return write_metadata_response(res, 500, {{"error", "Could not save the uploaded file"}});
            if (!write_all(file, bytes) || !replace_child(directory, file, temporary, target)) {
                discard_new_file(directory, file, temporary);
                file = FileHandle();
                // A concurrent upload of the same content may hold the target open; its copy is identical.
                reusable = same_content(directory, target, bytes);
                if (!reusable)
                    return write_metadata_response(res, 500, {{"error", "Could not save the uploaded file"}});
            }
        }
        write_metadata_response(res, reusable ? 200 : 201,
                                {{"root", "input"}, {"path", "web-uploads/" + file_name}, {"kind", kind}});
    }
}

void register_media_view_endpoint(httplib::Server& svr, bool enabled, const std::filesystem::path& output_root) {
    svr.Get("/sdcpp/v1/view", [enabled, output_root](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Cache-Control", "no-store");
        res.set_header("X-Content-Type-Options", "nosniff");
        if (!enabled) {
            res.status = 403;
            return;
        }
        try {
            if (req.get_param_value_count("root") == 1 && req.get_param_value_count("path") == 1 &&
                media_view::set_media_content(output_root, req.get_param_value("root"), req.get_param_value("path"), res))
                return;
        } catch (const std::system_error&) {
            // Invalid path encodings are treated like unavailable files.
        }
        res.status = 404;
    });
    svr.Get("/sdcpp/v1/media-files", [enabled](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-store");
        if (!enabled) {
            res.status = 403;
            return;
        }
        json items = json::array();
        media_view::list_media("input", items);
        media_view::list_media("assets", items);
        res.set_content(json({{"files", items}}).dump(), "application/json");
    });
    svr.Post("/sdcpp/v1/media/metadata", media_view::inspect_uploaded_metadata);
    svr.Post("/sdcpp/v1/media/upload", [enabled](const httplib::Request& req, httplib::Response& res, const httplib::ContentReader& reader) {
        if (!enabled) {
            SDHttpServer::close_after_response();
            return media_view::write_metadata_response(res, 403, {{"error", "Media view is disabled"}});
        }
        media_view::upload_media(req, res, reader);
    });
    svr.Get("/sdcpp/v1/media/metadata", [enabled, output_root](const httplib::Request& req, httplib::Response& res) {
        if (!enabled)
            return media_view::write_metadata_response(res, 403, {{"error", "Media view is disabled"}});
        media_view::inspect_saved_metadata(output_root, req, res);
    });
}

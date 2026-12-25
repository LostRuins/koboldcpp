#if !defined(_WIN32) && !defined(_FILE_OFFSET_BITS)
#define _FILE_OFFSET_BITS 64
#endif

#include "download_file.h"

#include "download.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <system_error>
#include <vector>

#include <openssl/rand.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace sd::download {

    namespace fs = std::filesystem;

    static std::string temporary_name() {
        std::array<unsigned char, 16> random{};
        if (RAND_bytes(random.data(), int(random.size())) != 1)
            throw std::runtime_error("cannot create a temporary download name");
        const char hex[]   = "0123456789abcdef";
        std::string result = ".download-";
        for (auto byte : random) {
            result += hex[byte >> 4];
            result += hex[byte & 15];
        }
        return result + ".part";
    }

    struct StagedFile::File {
        fs::path target;
        std::string temporary;
        bool owned     = false;
        bool resumable = false;
        bool keep      = false;
#ifdef _WIN32
        std::vector<HANDLE> parents;
        HANDLE handle = INVALID_HANDLE_VALUE;
        fs::path cache_path;
#else
        int parent        = -1;
        int cache         = -1;
        std::FILE* stream = nullptr;
        int temporary_dir() const { return cache >= 0 ? cache : parent; }
#endif

        explicit File(const fs::path& path)
            : target(path) {}
        ~File();
        void open(const std::string& checkpoint);
    };

#ifdef _WIN32
    static std::system_error file_error(const char* message) {
        return std::system_error(int(GetLastError()), std::system_category(), message);
    }

    void StagedFile::File::open(const std::string& checkpoint) {
        auto path = target.root_path();
        parents.reserve(std::distance(target.begin(), target.end()) + 1);
        const auto hold_directory = [&](const fs::path& part) {
            path /= part;
            // Hold each parent without sharing delete so path-based operations stay in this tree.
            const auto open_directory = [&] {
                return CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            };
            auto directory = open_directory();
            // Another download can remove an empty cache directory between creating and opening it.
            for (int attempt = 0; attempt < 3 && directory == INVALID_HANDLE_VALUE && GetLastError() == ERROR_FILE_NOT_FOUND; ++attempt) {
                if (!CreateDirectoryW(path.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
                    throw file_error("cannot create download directory");
                directory = open_directory();
            }
            if (directory == INVALID_HANDLE_VALUE)
                throw file_error("cannot open download directory");
            parents.push_back(directory);
            FILE_ATTRIBUTE_TAG_INFO info{};
            if (!GetFileInformationByHandleEx(directory, FileAttributeTagInfo, &info, sizeof(info)))
                throw file_error("cannot inspect download directory");
            if (!(info.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) || (info.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
                throw std::runtime_error("unsafe download directory");
        };
        for (const auto& part : target.parent_path().relative_path())
            hold_directory(part);

        constexpr DWORD access = GENERIC_READ | GENERIC_WRITE | DELETE;
        if (!checkpoint.empty()) {
            hold_directory(fs::u8path(cache_directory));
            cache_path = path;
            temporary  = checkpoint;
            handle     = CreateFileW((path / fs::u8path(temporary)).c_str(), access, 0, nullptr, OPEN_ALWAYS,
                                     FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (handle != INVALID_HANDLE_VALUE) {
                BY_HANDLE_FILE_INFORMATION info{};
                if (!GetFileInformationByHandle(handle, &info))
                    throw file_error("cannot inspect download checkpoint");
                if (GetFileType(handle) != FILE_TYPE_DISK || info.nNumberOfLinks != 1 ||
                    (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)))
                    throw std::runtime_error("unsafe download checkpoint");
                owned = resumable = keep = true;
                // The checkpoint footer sits past the end of the payload.
                DWORD bytes = 0;
                DeviceIoControl(handle, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &bytes, nullptr);
                return;
            }
            if (GetLastError() != ERROR_SHARING_VIOLATION)
                throw file_error("cannot open download checkpoint");
        }
        temporary           = temporary_name();
        const auto path_tmp = path / fs::u8path(temporary);
        handle              = CreateFileW(path_tmp.c_str(), access, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE)
            throw file_error("cannot create temporary download file");
        owned = true;
    }

    StagedFile::File::~File() {
        if (handle != INVALID_HANDLE_VALUE) {
            if (owned && !keep) {
                FILE_DISPOSITION_INFO discard{TRUE};
                SetFileInformationByHandle(handle, FileDispositionInfo, &discard, sizeof(discard));
            }
            CloseHandle(handle);
        }
        for (auto it = parents.rbegin(); it != parents.rend(); ++it)
            CloseHandle(*it);
        // Fails while the cache holds another checkpoint or another download holds the directory.
        if (!cache_path.empty())
            RemoveDirectoryW(cache_path.c_str());
    }

    bool StagedFile::write(const char* data, size_t size) {
        while (size) {
            const auto chunk = DWORD(std::min<size_t>(size, 1 << 20));
            DWORD written    = 0;
            if (!WriteFile(file_->handle, data, chunk, &written, nullptr) || written != chunk)
                return false;
            data += written;
            size -= written;
        }
        return true;
    }

    bool StagedFile::seek(int64_t offset) {
        LARGE_INTEGER position{};
        position.QuadPart = offset;
        return SetFilePointerEx(file_->handle, position, nullptr, FILE_BEGIN);
    }

    bool StagedFile::read(char* data, size_t size) {
        DWORD read = 0;
        return ReadFile(file_->handle, data, DWORD(size), &read, nullptr) && read == size;
    }

    int64_t StagedFile::size() const {
        LARGE_INTEGER length{};
        if (!GetFileSizeEx(file_->handle, &length))
            throw file_error("cannot get download size");
        return length.QuadPart;
    }

    void StagedFile::resize(int64_t size) {
        if (!seek(size) || !SetEndOfFile(file_->handle))
            throw file_error("cannot resize download");
    }

    void StagedFile::publish() {
        if (!FlushFileBuffers(file_->handle))
            throw file_error("cannot flush download");
        const auto& target     = file_->target.native();
        const auto bytes       = target.size() * sizeof(wchar_t);
        const auto buffer_size = sizeof(FILE_RENAME_INFO) + bytes;
        std::vector<FILE_RENAME_INFO> storage((buffer_size + sizeof(FILE_RENAME_INFO) - 1) / sizeof(FILE_RENAME_INFO));
        auto& rename          = storage.front();
        rename.FileNameLength = DWORD(bytes);
        std::copy(target.begin(), target.end(), reinterpret_cast<wchar_t*>(reinterpret_cast<char*>(&rename) + offsetof(FILE_RENAME_INFO, FileName)));
        if (!SetFileInformationByHandle(file_->handle, FileRenameInfo, &rename, DWORD(buffer_size))) {
            const auto error = file_error("cannot publish download");
            if (!fs::is_regular_file(fs::symlink_status(file_->target)))
                throw error;
            return;
        }
        file_->owned = false;
    }
#else
    static std::system_error file_error(const char* message) {
        return std::system_error(errno, std::generic_category(), message);
    }

    void StagedFile::File::open(const std::string& checkpoint) {
        constexpr int directory_flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
        parent                        = ::open(target.root_path().c_str(), directory_flags);
        if (parent < 0)
            throw file_error("cannot open download root");
        for (const auto& part : target.parent_path().relative_path()) {
            auto child = openat(parent, part.c_str(), directory_flags);
            if (child < 0 && errno == ENOENT) {
                if (mkdirat(parent, part.c_str(), 0777) < 0 && errno != EEXIST)
                    throw file_error("cannot create download directory");
                child = openat(parent, part.c_str(), directory_flags);
            }
            if (child < 0)
                throw file_error("cannot open download directory");
            close(parent);
            parent = child;
        }
        int fd = -1;
        if (!checkpoint.empty()) {
            temporary = checkpoint;
            struct stat status{};
            // Another download can remove the cache once it is empty, so retry if it disappears.
            for (int attempt = 0; fd < 0; ++attempt) {
                if (cache >= 0) {
                    close(cache);
                    cache = -1;
                }
                if (mkdirat(parent, cache_directory, 0700) < 0 && errno != EEXIST)
                    throw file_error("cannot create download cache");
                cache = openat(parent, cache_directory, directory_flags);
                if (cache < 0) {
                    if (errno == ENOENT && attempt < 2)
                        continue;
                    throw file_error("cannot open download cache");
                }
                if (fstat(cache, &status) < 0)
                    throw file_error("cannot inspect download cache");
                if (status.st_uid != geteuid() || (status.st_mode & 077) != 0)
                    throw std::runtime_error("unsafe download cache permissions");
                fd = openat(cache, temporary.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0644);
                if (fd < 0 && (errno != ENOENT || attempt >= 2))
                    throw file_error("cannot open download checkpoint");
            }
            if (fstat(fd, &status) < 0) {
                const auto error = file_error("cannot inspect download checkpoint");
                close(fd);
                throw error;
            }
            if (!S_ISREG(status.st_mode) || status.st_uid != geteuid()) {
                close(fd);
                throw std::runtime_error("unsafe download checkpoint");
            }
            if (flock(fd, LOCK_EX | LOCK_NB) < 0) {
                const auto error = file_error("cannot lock download checkpoint");
                close(fd);
                if (error.code().value() != EWOULDBLOCK && error.code().value() != EAGAIN)
                    throw error;
                fd = -1;
            } else {
                struct stat current{};
                // A waiter may have opened this inode before another process published it.
                if (fstatat(cache, temporary.c_str(), &current, AT_SYMLINK_NOFOLLOW) == 0 &&
                    current.st_dev == status.st_dev && current.st_ino == status.st_ino && current.st_nlink == 1) {
                    owned = resumable = keep = true;
                } else {
                    close(fd);
                    fd = -1;
                }
            }
        }
        if (fd < 0) {
            temporary = temporary_name();
            fd        = openat(temporary_dir(), temporary.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
            if (fd < 0 && errno == ENOENT && cache >= 0) {
                // Another download removed the cache after its last checkpoint; stage beside the target.
                close(cache);
                cache = -1;
                fd    = openat(parent, temporary.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
            }
            if (fd < 0)
                throw file_error("cannot create temporary download file");
            owned = true;
        }
        stream = fdopen(fd, "r+b");
        if (!stream) {
            const auto error = file_error("cannot open temporary download stream");
            close(fd);
            throw error;
        }
    }

    StagedFile::File::~File() {
        if (owned && !keep)
            unlinkat(temporary_dir(), temporary.c_str(), 0);
        if (stream)
            std::fclose(stream);
        if (cache >= 0) {
            close(cache);
            // Fails while the cache holds another checkpoint.
            unlinkat(parent, cache_directory, AT_REMOVEDIR);
        }
        if (parent >= 0)
            close(parent);
    }

    bool StagedFile::write(const char* data, size_t size) {
        return std::fwrite(data, 1, size, file_->stream) == size;
    }

    bool StagedFile::seek(int64_t offset) {
        return fseeko(file_->stream, offset, SEEK_SET) == 0;
    }

    bool StagedFile::read(char* data, size_t size) {
        return std::fread(data, 1, size, file_->stream) == size;
    }

    int64_t StagedFile::size() const {
        struct stat status{};
        if (fstat(fileno(file_->stream), &status) < 0)
            throw file_error("cannot get download size");
        return status.st_size;
    }

    void StagedFile::resize(int64_t size) {
        if (std::fflush(file_->stream) != 0 || ftruncate(fileno(file_->stream), size) < 0)
            throw file_error("cannot resize download");
    }

    void StagedFile::publish() {
        if (std::fflush(file_->stream) != 0)
            throw file_error("cannot flush download");
        const int fd = fileno(file_->stream);
        struct stat staged{};
        if (fstat(fd, &staged) < 0)
            throw file_error("cannot inspect staged download");
        // Checkpoints created by older builds may still have shared write permissions.
        constexpr mode_t shared_write = S_IWGRP | S_IWOTH;
        if ((staged.st_mode & shared_write) != 0 && fchmod(fd, (staged.st_mode & 0777) & ~shared_write) < 0)
            throw file_error("cannot restrict download permissions");
        const auto name = file_->target.filename();
        if (linkat(file_->temporary_dir(), file_->temporary.c_str(), file_->parent, name.c_str(), 0) < 0) {
            const auto error = file_error("cannot publish download");
            struct stat status{};
            if (errno != EEXIST || fstatat(file_->parent, name.c_str(), &status, AT_SYMLINK_NOFOLLOW) < 0 ||
                !S_ISREG(status.st_mode))
                throw error;
        }
    }
#endif

    StagedFile::StagedFile(const fs::path& target, const std::string& checkpoint)
        : file_(std::make_unique<File>(target)) {
        file_->open(checkpoint);
    }

    StagedFile::~StagedFile() = default;

    bool StagedFile::persistent() const {
        return file_->resumable;
    }

    void StagedFile::discard_checkpoint() {
        file_->keep = false;
    }

}  // namespace sd::download

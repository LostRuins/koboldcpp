#include "dgl/ops/ffmpeg_process.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>

#include "dgl/run_events.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#ifdef __APPLE__
#include <crt_externs.h>
#else
extern char** environ;
#endif
#endif

namespace sd::dgl::ops {
#ifdef _WIN32
    using NativePipe                  = HANDLE;
    constexpr NativePipe invalid_pipe = nullptr;
    static void close_pipe(NativePipe pipe) {
        CloseHandle(pipe);
    }
#else
    using NativePipe                  = int;
    constexpr NativePipe invalid_pipe = -1;
    static void close_pipe(NativePipe pipe) {
        close(pipe);
    }
#endif

    class ProcessHandle {
        NativePipe value_ = invalid_pipe;

    public:
        ProcessHandle()                                = default;
        ProcessHandle(const ProcessHandle&)            = delete;
        ProcessHandle& operator=(const ProcessHandle&) = delete;
        ~ProcessHandle() { reset(); }
        operator NativePipe() const { return value_; }
        void reset(NativePipe value = invalid_pipe) {
            if (value_ != invalid_pipe)
                close_pipe(value_);
            value_ = value;
        }
    };

    struct ProcessPipe {
        ProcessHandle reader, writer;

        ProcessPipe() {
#ifdef _WIN32
            HANDLE read_end, write_end;
            if (!CreatePipe(&read_end, &write_end, nullptr, 0))
                throw std::runtime_error("cannot create FFmpeg pipe");
            reader.reset(read_end);
            writer.reset(write_end);
#else
            int ends[2];
#ifdef __linux__
            if (pipe2(ends, O_CLOEXEC))
#else
            if (pipe(ends))
#endif
                throw std::runtime_error("cannot create FFmpeg pipe");
            reader.reset(ends[0]);
            writer.reset(ends[1]);
            for (auto* end : {&reader, &writer}) {
                const int fd = fcntl(*end, F_DUPFD_CLOEXEC, 3);
                if (fd < 0)
                    throw std::runtime_error("cannot configure FFmpeg pipe");
                end->reset(fd);
            }
#endif
        }
    };

#ifdef _WIN32
    static std::wstring environment_value(const wchar_t* key) {
        const DWORD size = GetEnvironmentVariableW(key, nullptr, 0);
        if (!size)
            return {};
        std::wstring value(size, L'\0');
        const auto length = GetEnvironmentVariableW(key, value.data(), size);
        if (length >= size)
            throw std::runtime_error("environment changed while resolving FFmpeg");
        value.resize(length);
        return value;
    }

    static std::wstring command_argument(const std::wstring& value) {
        std::wstring quoted = L"\"";
        size_t slashes      = 0;
        for (auto c : value) {
            if (c == L'\\') {
                ++slashes;
            } else {
                quoted.append(c == L'"' ? slashes * 2 + 1 : slashes, L'\\');
                quoted.push_back(c);
                slashes = 0;
            }
        }
        quoted.append(slashes * 2, L'\\');
        quoted.push_back(L'"');
        return quoted;
    }

    class FFmpegProcess {
        ProcessHandle process_;

    public:
        void start(const std::filesystem::path& executable, const std::vector<std::filesystem::path>& args, const ProcessPipe& in, const ProcessPipe& out, const ProcessPipe& err) {
            const auto& program = executable.native();
            auto command        = command_argument(program);
            for (const auto& arg : args) {
                command += L' ';
                command += command_argument(arg.native());
            }
            const HANDLE current = GetCurrentProcess();
            HANDLE originals[]   = {in.reader, out.writer, err.writer};
            ProcessHandle child_pipes[3];
            HANDLE inherited[3];
            for (size_t i = 0; i < 3; ++i) {
                if (!DuplicateHandle(current, originals[i], current, &inherited[i], 0, TRUE, DUPLICATE_SAME_ACCESS))
                    throw std::runtime_error("cannot configure FFmpeg standard streams");
                child_pipes[i].reset(inherited[i]);
            }
            STARTUPINFOEXW startup{};
            startup.StartupInfo.cb         = sizeof(startup);
            startup.StartupInfo.dwFlags    = STARTF_USESTDHANDLES;
            startup.StartupInfo.hStdInput  = inherited[0];
            startup.StartupInfo.hStdOutput = inherited[1];
            startup.StartupInfo.hStdError  = inherited[2];
            SIZE_T size                    = 0;
            InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
            std::vector<unsigned char> storage(size);
            startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
            if (!InitializeProcThreadAttributeList(startup.lpAttributeList, 1, 0, &size))
                throw std::runtime_error("cannot initialize FFmpeg process attributes");
            std::unique_ptr<std::remove_pointer_t<LPPROC_THREAD_ATTRIBUTE_LIST>, decltype(&DeleteProcThreadAttributeList)>
                attributes(startup.lpAttributeList, DeleteProcThreadAttributeList);
            if (!UpdateProcThreadAttribute(attributes.get(), 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited, sizeof(inherited), nullptr, nullptr))
                throw std::runtime_error("cannot restrict FFmpeg inherited handles");
            PROCESS_INFORMATION info{};
            if (!CreateProcessW(program.c_str(), command.data(), nullptr, nullptr, TRUE,
                                EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW, nullptr, nullptr, &startup.StartupInfo, &info)) {
                throw std::runtime_error(std::string("cannot start FFmpeg") +
                                         " (Windows error " + std::to_string(GetLastError()) + ")");
            }
            CloseHandle(info.hThread);
            process_.reset(info.hProcess);
        }

        bool wait(int& exit_code) {
            const auto status = WaitForSingleObject(process_, 20);
            if (status == WAIT_TIMEOUT)
                return false;
            DWORD code;
            if (status != WAIT_OBJECT_0 || !GetExitCodeProcess(process_, &code))
                throw std::runtime_error("cannot wait for FFmpeg");
            exit_code = int(code);
            return true;
        }

        void stop() noexcept {
            TerminateProcess(process_, 1);
            WaitForSingleObject(process_, INFINITE);
        }
    };

    static size_t pipe_read(NativePipe pipe, void* data, size_t count) {
        DWORD read_count;
        if (ReadFile(pipe, data, DWORD(count), &read_count, nullptr))
            return read_count;
        if (GetLastError() == ERROR_BROKEN_PIPE)
            return 0;
        throw std::runtime_error("cannot read FFmpeg pipe");
    }

    static size_t pipe_write(NativePipe pipe, const void* data, size_t count) {
        DWORD written;
        if (WriteFile(pipe, data, DWORD(count), &written, nullptr))
            return written;
        if (GetLastError() == ERROR_BROKEN_PIPE || GetLastError() == ERROR_NO_DATA)
            return 0;
        throw std::runtime_error("cannot write FFmpeg pipe");
    }
#else
    class FFmpegProcess {
        pid_t pid_ = -1;

    public:
        void start(const std::filesystem::path& executable, const std::vector<std::filesystem::path>& args, const ProcessPipe& in, const ProcessPipe& out, const ProcessPipe& err) {
            const auto& program = executable.native();
            std::vector<char*> argv{const_cast<char*>(program.c_str())};
            for (const auto& arg : args)
                argv.push_back(const_cast<char*>(arg.c_str()));
            argv.push_back(nullptr);

            posix_spawn_file_actions_t actions;
            if (posix_spawn_file_actions_init(&actions))
                throw std::runtime_error("cannot initialize FFmpeg process actions");
            const auto status = posix_spawn_file_actions_adddup2(&actions, in.reader, STDIN_FILENO) |
                                posix_spawn_file_actions_adddup2(&actions, out.writer, STDOUT_FILENO) |
                                posix_spawn_file_actions_adddup2(&actions, err.writer, STDERR_FILENO);
            if (status) {
                posix_spawn_file_actions_destroy(&actions);
                throw std::runtime_error("cannot configure FFmpeg standard streams");
            }
#ifdef __APPLE__
            auto env = *_NSGetEnviron();
#else
            auto env = environ;
#endif
            const auto error = posix_spawn(&pid_, program.c_str(), &actions, nullptr, argv.data(), env);
            posix_spawn_file_actions_destroy(&actions);
            if (error)
                throw std::runtime_error("cannot start FFmpeg (OS error " + std::to_string(error) + ")");
        }

        bool wait(int& exit_code) {
            int status;
            const auto result = waitpid(pid_, &status, WNOHANG);
            if (result == 0 || (result < 0 && errno == EINTR)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                return false;
            }
            if (result < 0) {
                if (errno == ECHILD)
                    pid_ = -1;
                throw std::runtime_error("cannot wait for FFmpeg");
            }
            pid_      = -1;
            exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
            return true;
        }

        void stop() noexcept {
            if (pid_ <= 0)
                return;
            kill(pid_, SIGKILL);
            while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {
            }
            pid_ = -1;
        }
    };

    static size_t pipe_read(NativePipe pipe, void* data, size_t count) {
        ssize_t actual;
        do {
            actual = read(pipe, data, count);
        } while (actual < 0 && errno == EINTR);
        if (actual < 0)
            throw std::runtime_error("cannot read FFmpeg pipe");
        return size_t(actual);
    }

    static size_t pipe_write(NativePipe pipe, const void* data, size_t count) {
        ssize_t actual;
        do {
            actual = write(pipe, data, count);
        } while (actual < 0 && errno == EINTR);
        if (actual < 0 && errno == EPIPE)
            return 0;
        if (actual < 0)
            throw std::runtime_error("cannot write FFmpeg pipe");
        return size_t(actual);
    }
#endif

    static std::filesystem::path find_ffmpeg(bool report_invalid_override) {
        using Path         = std::filesystem::path;
        auto is_executable = [](const Path& path) {
            std::error_code error;
            if (!std::filesystem::is_regular_file(path, error))
                return false;
#ifndef _WIN32
            return access(path.c_str(), X_OK) == 0;
#else
            return true;
#endif
        };
#ifdef _WIN32
        const auto override_path = environment_value(L"SD_FFMPEG_PATH");
        const auto paths         = environment_value(L"PATH");
        constexpr auto separator = L';';
        constexpr auto program   = L"ffmpeg.exe";
#else
        const char* configured          = std::getenv("SD_FFMPEG_PATH");
        const std::string override_path = configured ? configured : "";
        const char* path                = std::getenv("PATH");
        const std::string paths         = path ? path : "/usr/bin:/bin";
        constexpr auto separator        = ':';
        constexpr auto program          = "ffmpeg";
#endif
        if (!override_path.empty()) {
            const auto candidate = std::filesystem::absolute(Path(override_path));
            if (is_executable(candidate))
                return candidate;
            if (report_invalid_override)
                throw std::runtime_error("SD_FFMPEG_PATH does not name a usable FFmpeg executable");
            return {};
        }
        for (size_t offset = 0; offset < paths.size();) {
            const auto end = paths.find(separator, offset);
            auto directory = paths.substr(offset, end - offset);
            offset         = end == Path::string_type::npos ? paths.size() : end + 1;
#ifdef _WIN32
            if (directory.size() >= 2 && directory.front() == L'"' && directory.back() == L'"')
                directory = directory.substr(1, directory.size() - 2);
#endif
            if (directory.empty())
                continue;
            const auto candidate = std::filesystem::absolute(Path(directory) / program);
            if (is_executable(candidate))
                return candidate;
        }
        return {};
    }

    bool ffmpeg_available(bool report_invalid_override) {
        return !find_ffmpeg(report_invalid_override).empty();
    }

    FFmpegOutput run_ffmpeg(const std::vector<std::filesystem::path>& args, const std::vector<uint8_t>& input, size_t output_limit) {
        const auto executable = find_ffmpeg(true);
        if (executable.empty())
            return {};
#if !defined(_WIN32) && !defined(__linux__)
        // Keep another conversion from spawning during pipe() and F_DUPFD_CLOEXEC.
        static std::mutex pipe_spawn_mutex;
        std::unique_lock<std::mutex> pipe_spawn_lock(pipe_spawn_mutex);
#endif
        ProcessPipe in, out, err;
        FFmpegProcess process;
        process.start(executable, args, in, out, err);
#if !defined(_WIN32) && !defined(__linux__)
        pipe_spawn_lock.unlock();
#endif
        in.reader.reset();
        out.writer.reset();
        err.writer.reset();

        std::vector<uint8_t> output;
        std::string diagnostic;
        std::atomic<bool> io_failed{false};
        std::atomic<bool> overflow{false};
        std::thread writer, reader, errors;
        std::exception_ptr failure;
        int status = -1;
        try {
            writer = std::thread([&] {
                try {
#ifndef _WIN32
                    sigset_t mask;
                    sigemptyset(&mask);
                    sigaddset(&mask, SIGPIPE);
                    if (pthread_sigmask(SIG_BLOCK, &mask, nullptr))
                        throw std::runtime_error("cannot block SIGPIPE for FFmpeg writer");
#endif
                    for (size_t offset = 0; offset < input.size();) {
                        const size_t count = pipe_write(in.writer, input.data() + offset, std::min<size_t>(65536, input.size() - offset));
                        if (!count)
                            break;
                        offset += count;
                    }
                } catch (...) {
                    io_failed = true;
                }
                in.writer.reset();
            });
            reader              = std::thread([&] {
                try {
                    uint8_t buffer[65536];
                    while (size_t count = pipe_read(out.reader, buffer, sizeof(buffer))) {
                        if (count > output_limit - output.size()) {
                            overflow = true;
                            return;
                        }
                        output.insert(output.end(), buffer, buffer + count);
                    }
                } catch (...) {
                    io_failed = true;
                }
            });
            errors              = std::thread([&] {
                try {
                    constexpr size_t limit = 8192;
                    char buffer[4096];
                    while (size_t count = pipe_read(err.reader, buffer, sizeof(buffer)))
                        diagnostic.append(buffer, std::min(count, limit - diagnostic.size()));
                } catch (...) {
                    io_failed = true;
                }
            });
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(2);
            while (!process.wait(status)) {
                check_run_cancelled();
                if (io_failed || overflow)
                    break;
                if (std::chrono::steady_clock::now() > deadline)
                    throw std::runtime_error("FFmpeg conversion timed out");
            }
        } catch (...) {
            failure = std::current_exception();
        }
        if (failure || io_failed || overflow)
            process.stop();
        for (auto* thread : {&writer, &reader, &errors}) {
            if (thread->joinable())
                thread->join();
        }
        if (failure)
            std::rethrow_exception(failure);
        if (overflow)
            throw std::runtime_error("FFmpeg output exceeds the media size limit");
        if (io_failed)
            throw std::runtime_error("FFmpeg pipe I/O failed");
        if (status) {
            const auto last = diagnostic.find_last_not_of(" \t\r\n");
            diagnostic.resize(last == std::string::npos ? 0 : last + 1);
            throw std::runtime_error("FFmpeg exited with status " + std::to_string(status) + (diagnostic.empty() ? "" : ": " + diagnostic));
        }
        return {true, std::move(output)};
    }
}

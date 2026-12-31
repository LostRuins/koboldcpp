#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// cpp-httplib must include Winsock2 before other headers include windows.h.
#include "server_access.h"

#include "async_jobs.h"
#include "common/common.h"
#include "common/resource_owners.hpp"
#include "model_catalog.h"
#include "routes.h"
#include "runtime.h"

#ifdef HAVE_INDEX_HTML
#include "frontend/dist/gen_index_html.h"
#endif

// cpp-httplib treats a leading '@' as a Linux abstract socket; keep it a filesystem path.
static std::string unix_socket_bind_path(const std::string& address) {
    return address[0] == '@' ? "./" + address : address;
}

#ifdef _WIN32
static HANDLE bound_unix_socket_dir = INVALID_HANDLE_VALUE;
static std::filesystem::path bound_unix_socket_name;
static BY_HANDLE_FILE_INFORMATION bound_unix_socket_info;

static HANDLE open_bound_unix_socket(DWORD access) {
    std::wstring directory(MAX_PATH, L'\0');
    DWORD size = GetFinalPathNameByHandleW(bound_unix_socket_dir, directory.data(), DWORD(directory.size()), 0);
    if (size >= directory.size()) {
        directory.resize(size);
        size = GetFinalPathNameByHandleW(bound_unix_socket_dir, directory.data(), DWORD(directory.size()), 0);
    }
    if (size == 0 || size >= directory.size()) {
        return INVALID_HANDLE_VALUE;
    }
    directory.resize(size);
    const auto path = std::filesystem::path(directory) / bound_unix_socket_name;
    return CreateFileW(path.c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                       OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
}

static bool remember_bound_unix_socket(const std::string& path) {
    const auto socket_path = std::filesystem::u8path(path);
    const auto directory   = socket_path.parent_path().empty() ? std::filesystem::path(L".") : socket_path.parent_path();
    bound_unix_socket_name = socket_path.filename();
    // Hold the directory used at bind time, so a retargeted junction or symlink cannot redirect cleanup.
    bound_unix_socket_dir = CreateFileW(directory.c_str(), FILE_READ_ATTRIBUTES,
                                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                        FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    HANDLE handle         = open_bound_unix_socket(FILE_READ_ATTRIBUTES);
    if (handle == INVALID_HANDLE_VALUE) {
        return false;
    }
    FILE_ATTRIBUTE_TAG_INFO tag{};
    const bool found = GetFileInformationByHandle(handle, &bound_unix_socket_info) &&
                       GetFileInformationByHandleEx(handle, FileAttributeTagInfo, &tag, sizeof(tag)) &&
                       tag.ReparseTag == IO_REPARSE_TAG_AF_UNIX;
    CloseHandle(handle);
    return found;
}

static void remove_bound_unix_socket() {
    HANDLE handle = open_bound_unix_socket(DELETE | FILE_READ_ATTRIBUTES);
    if (handle == INVALID_HANDLE_VALUE) {
        return;
    }
    // Delete through the handle that was checked, so a replaced entry is left alone.
    BY_HANDLE_FILE_INFORMATION info{};
    if (GetFileInformationByHandle(handle, &info) &&
        info.dwVolumeSerialNumber == bound_unix_socket_info.dwVolumeSerialNumber &&
        info.nFileIndexHigh == bound_unix_socket_info.nFileIndexHigh &&
        info.nFileIndexLow == bound_unix_socket_info.nFileIndexLow) {
        FILE_DISPOSITION_INFO discard{TRUE};
        SetFileInformationByHandle(handle, FileDispositionInfo, &discard, sizeof(discard));
    }
    CloseHandle(handle);
}
#else
static int bound_unix_socket_dir = -1;
static std::string bound_unix_socket_name;
static struct stat bound_unix_socket_stat;

static bool remember_bound_unix_socket(const std::string& path) {
    const std::filesystem::path socket_path(path);
    const std::string directory = socket_path.parent_path().string();
    bound_unix_socket_name      = socket_path.filename().string();
    const char* directory_path  = directory.empty() ? "." : directory.c_str();
    // Hold the directory used at bind time, so a retargeted parent symlink cannot redirect cleanup.
    // Binding only needs write and search permission on the directory, so try a search-only open first.
#if defined(O_PATH)
    bound_unix_socket_dir = open(directory_path, O_PATH | O_DIRECTORY | O_CLOEXEC);
#elif defined(O_SEARCH)
    bound_unix_socket_dir = open(directory_path, O_SEARCH | O_DIRECTORY | O_CLOEXEC);
#endif
    if (bound_unix_socket_dir < 0) {
        bound_unix_socket_dir = open(directory_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    }
    return bound_unix_socket_dir >= 0 &&
           fstatat(bound_unix_socket_dir, bound_unix_socket_name.c_str(), &bound_unix_socket_stat, AT_SYMLINK_NOFOLLOW) == 0 &&
           S_ISSOCK(bound_unix_socket_stat.st_mode);
}

static void remove_bound_unix_socket() {
    struct stat current;
    if (fstatat(bound_unix_socket_dir, bound_unix_socket_name.c_str(), &current, AT_SYMLINK_NOFOLLOW) == 0 &&
        current.st_dev == bound_unix_socket_stat.st_dev && current.st_ino == bound_unix_socket_stat.st_ino) {
        unlinkat(bound_unix_socket_dir, bound_unix_socket_name.c_str(), 0);
    }
}
#endif

enum UnixSocketState {
    UNIX_SOCKET_UNTRACKED,
    UNIX_SOCKET_BINDING,
    UNIX_SOCKET_TRACKED,
};
static std::atomic<int> unix_socket_state{UNIX_SOCKET_UNTRACKED};

#ifdef _WIN32
static BOOL WINAPI remove_unix_socket_on_console_exit(DWORD event) {
    // Logoff and shutdown events do not stop a console program running as a service.
    if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT || event == CTRL_CLOSE_EVENT) {
        // This handler runs on its own thread, so let the bind and its tracking finish first.
        while (unix_socket_state == UNIX_SOCKET_BINDING) {
            Sleep(1);
        }
        if (unix_socket_state == UNIX_SOCKET_TRACKED) {
            remove_bound_unix_socket();
        }
    }
    // Return FALSE so the default handler still terminates the process.
    return FALSE;
}
#else
static const int unix_socket_cleanup_signals[] = {SIGINT, SIGTERM, SIGHUP};
static struct sigaction previous_signal_actions[std::size(unix_socket_cleanup_signals)];
static std::atomic<int> deferred_signal{0};

static void stop_on_signal(int sig) {
    if (unix_socket_state == UNIX_SOCKET_TRACKED) {
        remove_bound_unix_socket();
    }
    struct sigaction action = {};
    action.sa_handler       = SIG_DFL;
    sigemptyset(&action.sa_mask);
    sigaction(sig, &action, nullptr);
    raise(sig);
    // The default action is dropped for PID 1 in a container, so exit here.
    _exit(128 + sig);
}

static void remove_unix_socket_on_signal(int sig) {
    // Store the signal before reading the state. finish_unix_socket_cleanup() sets the state
    // before reading the signal, so one of the two always acts on it.
    deferred_signal = sig;
    if (unix_socket_state != UNIX_SOCKET_BINDING) {
        stop_on_signal(sig);
    }
}
#endif

// Install the handlers before binding. A signal that arrives while the socket is created
// is held until the socket is tracked, so it can still be removed.
static void begin_unix_socket_cleanup() {
    unix_socket_state = UNIX_SOCKET_BINDING;
#ifdef _WIN32
    SetConsoleCtrlHandler(remove_unix_socket_on_console_exit, TRUE);
#else
    struct sigaction action = {};
    action.sa_handler       = remove_unix_socket_on_signal;
    // Keep the signal unblocked in the handler, so raise() acts at once.
    action.sa_flags = SA_NODEFER;
    sigemptyset(&action.sa_mask);
    for (size_t i = 0; i < std::size(unix_socket_cleanup_signals); i++) {
        sigaction(unix_socket_cleanup_signals[i], nullptr, &previous_signal_actions[i]);
        // Keep signals the parent ignores, such as SIGINT for background jobs or SIGHUP under nohup.
        if (previous_signal_actions[i].sa_handler != SIG_IGN) {
            sigaction(unix_socket_cleanup_signals[i], &action, nullptr);
        }
    }
#endif
}

static void uninstall_unix_socket_cleanup() {
#ifdef _WIN32
    SetConsoleCtrlHandler(remove_unix_socket_on_console_exit, FALSE);
#else
    for (size_t i = 0; i < std::size(unix_socket_cleanup_signals); i++) {
        sigaction(unix_socket_cleanup_signals[i], &previous_signal_actions[i], nullptr);
    }
#endif
}

// Only track a socket this instance created. An occupied path fails to bind and is left alone.
static bool finish_unix_socket_cleanup(bool bound, const std::string& path) {
    const bool tracked = bound && remember_bound_unix_socket(path);
    unix_socket_state  = tracked ? UNIX_SOCKET_TRACKED : UNIX_SOCKET_UNTRACKED;
    if (!tracked) {
        uninstall_unix_socket_cleanup();
    }
#ifndef _WIN32
    const int sig = deferred_signal;
    if (sig != 0) {
        stop_on_signal(sig);
    }
#endif
    return tracked;
}

static void print_usage(const char* argv0, const std::vector<ArgOptions>& options_list) {
    std::cout << version_string() << "\n";
    std::cout << "Usage: " << argv0 << " [options]\n\n";
    std::cout << "Svr Options:\n";
    options_list[0].print();
    std::cout << "\nContext Options:\n";
    options_list[1].print();
    std::cout << "\nDefault Generation Options:\n";
    options_list[2].print();
}

static void parse_args(int argc,
                       const char** argv,
                       SDSvrParams& svr_params,
                       SDContextParams& ctx_params,
                       SDGenerationParams& default_gen_params) {
    std::vector<ArgOptions> options_vec = {
        svr_params.get_options(),
        ctx_params.get_options(),
        default_gen_params.get_options(),
    };
    svr_params.add_access_options(options_vec[0], options_vec);

    if (!parse_options(argc, argv, options_vec)) {
        print_usage(argv[0], options_vec);
        exit(svr_params.normal_exit ? 0 : 1);
    }

    log_level = svr_params.log_level;
    log_color = svr_params.color;

    if (ctx_params.list_devices) {
        exit(ctx_params.print_devices() ? 0 : 1);
    }

    if (!svr_params.resolve_and_validate() ||
        !ctx_params.resolve_and_validate(ctx_params.model_path.empty() && ctx_params.diffusion_model_path.empty() ? METADATA : IMG_GEN) ||
        !default_gen_params.resolve_and_validate(IMG_GEN,
                                                 ctx_params.lora_model_dir,
                                                 ctx_params.hires_upscalers_dir)) {
        print_usage(argv[0], options_vec);
        exit(1);
    }
}

void sd_log_cb(enum sd_log_level_t level, const char* log, void* data) {
    SDSvrParams* svr_params = (SDSvrParams*)data;
    log_print(level, log, svr_params->log_level, svr_params->color);
}

int main(int argc, const char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--version") {
        std::cout << version_string() << "\n";
        return EXIT_SUCCESS;
    }
    SDSvrParams svr_params;
    SDContextParams ctx_params;
    // Preserve the CLI default while disabling cwd scans for sd-server.
    ctx_params.lora_model_dir.clear();
    SDGenerationParams default_gen_params;

    parse_args(argc, argv, svr_params, ctx_params, default_gen_params);
    const LogCallbackRegistration log_callback(sd_log_cb, &svr_params);

    LOG_VERBOSE("version: %s", version_string().c_str());
    LOG_VERBOSE("%s", sd_get_system_info());
    LOG_DEBUG("%s", svr_params.to_string().c_str());
    LOG_DEBUG("%s", ctx_params.to_string().c_str());
    LOG_DEBUG("%s", default_gen_params.to_string().c_str());

    if (!ctx_params.register_rpc_devices()) {
        return 1;
    }
    ctx_params.rpc_servers.reset();

    SDOptPtr sd_ctx_params = ctx_params.to_context_opt();
    ServerModels models;
    models.context.reset(create_sd_context(sd_ctx_params));
    if (!models.context) {
        LOG_ERROR("sd_ctx_create failed: %s", sd_get_last_error());
        return 1;
    }
    try {
        configure_server_file_access(models, svr_params, ctx_params);
    } catch (const std::exception& error) {
        LOG_ERROR("Context setup failed: %s", error.what());
        return 1;
    }

    std::mutex sd_ctx_mutex;

    std::vector<LoraEntry> lora_cache;
    std::mutex lora_mutex;
    std::vector<UpscalerEntry> upscaler_cache;
    std::mutex upscaler_mutex;
    AsyncJobManager async_job_manager;
    async_job_manager.max_pending_jobs =
        static_cast<size_t>(svr_params.max_pending_jobs);
    async_job_manager.completed_ttl_seconds =
        static_cast<int64_t>(svr_params.completed_ttl_seconds);
    ServerRuntime runtime = {
        models.context.get(),
        &sd_ctx_mutex,
        &svr_params,
        &ctx_params,
        &default_gen_params,
        &lora_cache,
        &lora_mutex,
        &upscaler_cache,
        &upscaler_mutex,
        &async_job_manager,
        &models,
    };

    if (has_current_model(runtime)) {
        if (ctx_params.eager_load.value_or(false)) {
            LOG_INFO("Loading startup model before listening");
            if (sd_ctx_preload_models(runtime.sd_ctx) != SD_STATUS_OK) {
                LOG_ERROR("Startup model loading failed: %s", sd_get_last_error());
                return 1;
            }
        } else if (std::string_view(sd_get_model_version_name(runtime.sd_ctx)) == "Unknown") {
            LOG_ERROR("Startup model validation failed: %s", sd_get_last_error());
            return 1;
        }
    }

    try {
        initialize_server_models(runtime);
    } catch (const std::exception& e) {
        LOG_ERROR("model catalog initialization failed: %s", e.what());
        return 1;
    }

    std::thread async_worker(async_job_worker, std::ref(runtime));
    std::thread download_worker(download_job_worker, std::ref(runtime));

    SDHttpServer svr(svr_params);

    std::string index_html;
#ifdef HAVE_INDEX_HTML
    index_html.assign(reinterpret_cast<const char*>(index_html_bytes), index_html_size);
#else
    index_html = "Stable Diffusion Server is running";
#endif
    register_index_endpoints(svr, svr_params, index_html);
    register_media_view_endpoint(svr, svr_params.media_view, models.file_access.output);
    register_openai_api_endpoints(svr, runtime);
    register_sdapi_endpoints(svr, runtime);
    register_sdcpp_api_endpoints(svr, runtime);
    register_dgl_endpoints(svr, runtime);
    register_model_endpoints(svr, runtime);

    const bool unix_socket      = is_unix_socket_path(svr_params.listen_ip);
    const std::string bind_host = unix_socket ? unix_socket_bind_path(svr_params.listen_ip) : svr_params.listen_ip;
    if (unix_socket) {
        svr.set_address_family(AF_UNIX);
    }
    const std::string listen_address =
        unix_socket ? "unix:" + bind_host
                    : "http://" + bind_host + ":" + std::to_string(svr_params.listen_port);

    // cpp-httplib ignores the port for AF_UNIX, but port 0 makes it query the
    // bound IP port and fail.
    const int bind_port = unix_socket ? 1 : svr_params.listen_port;

    if (unix_socket) {
        begin_unix_socket_cleanup();
    }
    const bool bound          = svr.bind_to_port(bind_host, bind_port);
    const bool socket_cleanup = unix_socket && finish_unix_socket_cleanup(bound, bind_host);

    int exit_code = 0;
    if (bound) {
        if (unix_socket && !socket_cleanup) {
            LOG_WARN("cannot track %s, it will not be removed on exit", bind_host.c_str());
        }
        LOG_INFO("listening on: %s\n", listen_address.c_str());
        svr.listen_after_bind();
        if (socket_cleanup) {
            remove_bound_unix_socket();
            uninstall_unix_socket_cleanup();
        }
    } else {
        LOG_ERROR("failed to listen on: %s", listen_address.c_str());
        exit_code = 1;
    }

    {
        std::lock_guard<std::mutex> lock(async_job_manager.mutex);
        async_job_manager.stop = true;
        for (auto& entry : async_job_manager.jobs)
            if (entry.second->kind == AsyncJobKind::DglDownload)
                entry.second->cancel_requested.store(true);
    }
    async_job_manager.cv.notify_all();
    async_job_manager.download_cv.notify_all();
    async_worker.join();
    download_worker.join();
    return exit_code;
}

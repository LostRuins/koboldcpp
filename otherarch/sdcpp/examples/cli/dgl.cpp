#include "dgl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>

#include "common/common.h"
#include "stable-diffusion.h"

#ifndef _WIN32
#include <sys/ioctl.h>
#include <unistd.h>
#endif

int DGLModeParams::add_script_input(int argc, const char** argv, int index) {
    const auto arg   = index + 1 < argc ? argv_to_utf8(index + 1, argv) : std::string{};
    const auto equal = arg.find('=');
    if (equal == std::string::npos || equal == 0) {
        LOG_ERROR("--dgl-input requires NAME=TEXT or NAME=@PATH");
        return -1;
    }
    const auto name = arg.substr(0, equal);
    auto value      = arg.substr(equal + 1);
    const bool file = value.size() > 1 && value[0] == '@' && value[1] != '@';
    if (value == "@") {
        LOG_ERROR("--dgl-input '%s' requires a path after @", name.c_str());
        return -1;
    }
    if (!value.empty() && value[0] == '@')
        value.erase(0, 1);
    if (!script_inputs.emplace(name, DGLScriptInput{file, std::move(value)}).second) {
        LOG_ERROR("duplicate DGL input '%s'", name.c_str());
        return -1;
    }
    return 1;
}

ArgOptions DGLModeParams::get_options() {
    ArgOptions options;
    options.string_options = {
        {"", "--script", "path to the .dgl program", 0, &script_path},
        {"", "--write-builtins", "write the DGL built-in catalog to a file", 0, &write_builtins_path},
        {"", "--check-builtins", "verify a file against the DGL built-in catalog", 0, &check_builtins_path},
    };
    options.bool_options = {
        {"", "--check", "check the DGL script without loading models", true, &check_only},
        {"", "--list-builtins", "print the DGL built-in catalog", true, &list_builtins},
    };
    options.manual_options = {
        {"", "--dgl-arg", "override a DGL var value (NAME=VALUE, repeatable)",
         [this](int argc, const char** argv, int index) {
             const auto arg   = index + 1 < argc ? argv_to_utf8(index + 1, argv) : std::string{};
             const auto equal = arg.find('=');
             if (equal == std::string::npos || equal == 0) {
                 LOG_ERROR("--dgl-arg requires NAME=VALUE");
                 return -1;
             }
             const auto name = arg.substr(0, equal);
             if (!script_args.emplace(name, arg.substr(equal + 1)).second) {
                 LOG_ERROR("duplicate --dgl-arg '%s'", name.c_str());
                 return -1;
             }
             return 1;
         }},
        {"", "--dgl-input", "pass a fn main parameter: NAME=TEXT for a string, NAME=@PATH for a file's bytes, NAME=@@TEXT for text starting with @ (repeatable)",
         [this](int argc, const char** argv, int index) { return add_script_input(argc, argv, index); }},
        {"", "--run-once", "on|off (default: on). Release DGL models after their last use when on",
         [this](int argc, const char** argv, int index) {
             const std::string_view value = index + 1 < argc ? argv[index + 1] : "";
             if (value != "on" && value != "off") {
                 LOG_ERROR("--run-once requires on or off");
                 return -1;
             }
             run_once = value == "on";
             return 1;
         }},
        {"", "--tensor", "save a named result tensor as .npy (NAME FILE, repeatable)",
         [this](int argc, const char** argv, int index) {
             if (index + 2 >= argc)
                 return -1;
             tensor_paths.emplace_back(argv_to_utf8(index + 1, argv), argv_to_utf8(index + 2, argv));
             return 2;
         }},
    };
    download.add_options(options);
    return options;
}

bool DGLModeParams::has_options() const {
    return !script_path.empty() || !write_builtins_path.empty() || !check_builtins_path.empty() ||
           !tensor_paths.empty() || !script_args.empty() || !script_inputs.empty() || check_only || run_once.has_value() ||
           list_builtins || download.has_options();
}

bool DGLModeParams::validate() const {
    if (script_path.empty() && (!script_args.empty() || !script_inputs.empty())) {
        LOG_ERROR("--dgl-arg and --dgl-input require --script");
        return false;
    }
    const int actions = int(!script_path.empty()) + int(!write_builtins_path.empty()) + int(!check_builtins_path.empty()) + int(list_builtins);
    if (actions != 1) {
        LOG_ERROR("DGL mode requires exactly one of --script, --list-builtins, --write-builtins and --check-builtins");
        return false;
    }
    if (script_path.empty() && (check_only || run_once.has_value() || !tensor_paths.empty())) {
        LOG_ERROR("--check, --run-once and --tensor require --script");
        return false;
    }
    if (script_path.empty() && download.has_options()) {
        LOG_ERROR("DGL download options require --script");
        return false;
    }
    return true;
}

static void check_dgl(bool success) {
    if (!success)
        throw std::runtime_error(sd_dgl_error());
}

class DownloadDisplay {
    using Clock = std::chrono::steady_clock;

    struct SpeedSample {
        Clock::time_point time{};
        uint64_t bytes = 0;

        double rate_since(const SpeedSample& earlier) const {
            const double seconds = std::chrono::duration<double>(time - earlier.time).count();
            return seconds > 0 ? (bytes - earlier.bytes) / seconds : 0.0;
        }
    };

    static bool terminal() {
#ifdef _WIN32
        DWORD mode;
        return GetConsoleMode(GetStdHandle(STD_ERROR_HANDLE), &mode) != 0;
#else
        return isatty(fileno(stderr));
#endif
    }

    static int terminal_columns() {
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO info{};
        if (GetConsoleScreenBufferInfo(GetStdHandle(STD_ERROR_HANDLE), &info))
            return info.srWindow.Right - info.srWindow.Left + 1;
#else
        winsize size{};
        if (ioctl(fileno(stderr), TIOCGWINSZ, &size) == 0)
            return size.ws_col;
#endif
        return 0;
    }

    const bool terminal_ = terminal();
    int line_width_      = 0;
    Clock::time_point last_update_{};
    SpeedSample first_sample_;
    SpeedSample last_transfer_;
    std::deque<SpeedSample> recent_;

    double transfer_rate(SpeedSample now, bool finished) {
        if (recent_.empty()) {
            first_sample_ = now;
            recent_.push_back(now);
        }
        if (now.bytes > last_transfer_.bytes)
            last_transfer_ = now;
        if (finished)
            return last_transfer_.rate_since(first_sample_);

        const auto cutoff = now.time - std::chrono::seconds(1);
        while (recent_.size() > 1 && recent_[1].time <= cutoff)
            recent_.pop_front();
        const double rate = now.rate_since(recent_.front());
        if (now.time - recent_.back().time >= std::chrono::milliseconds(250))
            recent_.push_back(now);
        return rate;
    }

    static std::string download_eta(const sd::download::Progress& progress, double rate) {
        if (progress.total <= 0 || !(rate > 0.0))
            return " | ETA --";

        const auto remaining  = std::max<int64_t>(0, progress.total - progress.completed);
        const double estimate = std::ceil(remaining / rate);
        if (estimate >= static_cast<double>(std::numeric_limits<long long>::max()))
            return " | ETA --";
        const auto seconds = static_cast<long long>(estimate);
        char label[32];
        if (seconds >= 3600)
            std::snprintf(label, sizeof(label), " | ETA %lld:%02lld:%02lld", seconds / 3600, seconds / 60 % 60, seconds % 60);
        else
            std::snprintf(label, sizeof(label), " | ETA %02lld:%02lld", seconds / 60, seconds % 60);
        return label;
    }

public:
    ~DownloadDisplay() { clear(); }

    void clear() {
        if (line_width_ > 0) {
            std::fprintf(stderr, "\r%*s\r", line_width_, "");
            std::fflush(stderr);
            line_width_ = 0;
        }
    }

    void update(const sd::download::Progress& progress) {
        if (log_level > SD_LOG_INFO)
            return;
        const auto now            = Clock::now();
        const bool finished       = progress.files_completed == progress.files_total;
        const double rate         = transfer_rate({now, progress.transferred}, finished);
        const bool known          = progress.total > 0 || finished;
        const double fraction     = progress.total > 0
                                        ? std::clamp(double(progress.completed) / double(progress.total), 0.0, 1.0)
                                        : (finished ? 1.0 : 0.0);
        const std::string percent = known ? std::to_string(static_cast<int>(fraction * 100)) + "%" : " --";
        char amount[64];
        constexpr double mib = 1024 * 1024;
        if (progress.total > 0)
            std::snprintf(amount, sizeof(amount), "%.1f/%.1f MiB", progress.completed / mib, progress.total / mib);
        else
            std::snprintf(amount, sizeof(amount), "%.1f MiB", progress.completed / mib);

        char speed[32];
        if (rate >= mib)
            std::snprintf(speed, sizeof(speed), "%.1f MiB/s", rate / mib);
        else
            std::snprintf(speed, sizeof(speed), "%.1f KiB/s", rate / 1024.0);
        const auto eta = finished ? std::string{} : download_eta(progress, rate);
        char summary[160];
        const int summary_width = std::snprintf(summary, sizeof(summary), "] %4s %s | %s%s%s (%zu/%zu files)",
                                                percent.c_str(), amount, speed, finished ? " avg" : "", eta.c_str(),
                                                progress.files_completed, progress.files_total);
        constexpr char prefix[] = "Download [";
        constexpr int max_width = 40;
        const int columns       = terminal_ ? terminal_columns() : 0;
        const int available     = columns > 0 ? columns - static_cast<int>(sizeof(prefix)) - summary_width : max_width;
        const bool redraw       = terminal_ && available > 0;
        if (!redraw && !finished && now - last_update_ < std::chrono::seconds(2))
            return;
        last_update_ = now;

        const int width  = std::clamp(available, 0, max_width);
        const int filled = static_cast<int>(fraction * width);
        std::string bar(filled, '=');
        bar.resize(width, ' ');
        clear();
        const bool same_line = redraw && !finished;
        const int written    = std::fprintf(stderr, "%s%s%s%s", prefix, bar.c_str(), summary, same_line ? "" : "\n");
        line_width_          = same_line ? written : 0;
        std::fflush(stderr);
    }
};

int DGLModeParams::run(const SDContextParams& options,
                       bool embed_metadata,
                       bool dry_run,
                       sd_generation_progress_cb_t callback,
                       void* userdata,
                       const sd_progress_options_t& progress,
                       const LogCallbackRegistration& log_callback) const {
    try {
        if (script_path.empty()) {
            const auto* catalog = sd_dgl_builtin_catalog();
            check_dgl(catalog != nullptr);
            if (list_builtins) {
                std::cout << catalog;
            } else if (!write_builtins_path.empty()) {
                std::ofstream file(std::filesystem::u8path(write_builtins_path), std::ios::binary);
                file << catalog;
                file.close();
                if (!file)
                    throw std::runtime_error("cannot write the DGL built-in catalog");
            } else {
                std::ifstream file(std::filesystem::u8path(check_builtins_path));
                const std::string existing{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
                if (!file || existing != catalog)
                    throw std::runtime_error("DGL built-in catalog is out of date. Run the dgl-update-builtins CMake target.");
                std::cout << "DGL built-in catalog is current.\n";
            }
            return 0;
        }

        const auto path = std::filesystem::u8path(script_path);
        if (path.extension() != ".dgl")
            throw std::runtime_error("expected a .dgl file");
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot open program file");
        std::string source{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        if (!script_args.empty())
            apply_dgl_args(source, script_args);
        std::vector<std::string> input_files;
        input_files.reserve(script_inputs.size());
        std::vector<sd_dgl_input_t> inputs;
        inputs.reserve(script_inputs.size());
        for (const auto& [name, input] : script_inputs) {
            sd_dgl_input_t binding{};
            binding.name = name.c_str();
            if (input.file) {
                std::ifstream input_file(std::filesystem::u8path(input.value), std::ios::binary);
                if (!input_file)
                    throw std::runtime_error("cannot open DGL input file '" + input.value + "'");
                auto& bytes = input_files.emplace_back(std::istreambuf_iterator<char>(input_file), std::istreambuf_iterator<char>());
                if (input_file.bad())
                    throw std::runtime_error("cannot read DGL input file '" + input.value + "'");
                binding.kind        = SD_DGL_INPUT_BYTES;
                binding.value.bytes = {bytes.data(), bytes.size()};
            } else {
                binding.kind         = SD_DGL_INPUT_STRING;
                binding.value.string = input.value.c_str();
            }
            inputs.push_back(binding);
        }
        if (check_only || download.autodl.value_or(false))
            check_dgl(sd_dgl_check_inputs(source.c_str(), inputs.data(), inputs.size()) == SD_STATUS_OK);
        if (check_only) {
            std::cout << "DGL syntax and types are valid. Models were not loaded.\n";
            return 0;
        }
        if (!dry_run && download.autodl.value_or(false)) {
            DownloadDisplay display;
            sd::download::Events events;
            events.log = [&display](const std::string& message) {
                display.clear();
                LOG_INFO("%s", message.c_str());
            };
            events.progress = [&display](const sd::download::Progress& progress) { display.update(progress); };
            DGLModelSources(download).prepare(source, events);
        }
        if (!options.register_rpc_devices())
            return 1;
        auto* raw_context = run_once.value_or(true) ? sd_dgl_ctx_create_once() : sd_dgl_ctx_create();
        check_dgl(raw_context != nullptr);
        std::unique_ptr<sd_dgl_ctx_t, decltype(&sd_dgl_ctx_free)> context(raw_context, sd_dgl_ctx_free);
        check_dgl(options.configure_dgl(context.get()));
        if (dry_run)
            check_dgl(sd_dgl_ctx_set(context.get(), "dry_run", "on"));
        if (callback) {
            check_dgl(sd_dgl_ctx_set_progress_callback(context.get(), callback, userdata, &progress) == SD_STATUS_OK);
        }
        check_dgl(sd_dgl_ctx_set(context.get(), "embed_metadata", embed_metadata ? "on" : "off"));
        sd_dgl_result_t* raw_result = nullptr;
        const auto status           = sd_dgl_run(context.get(), source.c_str(), inputs.data(), inputs.size(), &raw_result);
        log_callback.flush();
        check_dgl(status == SD_STATUS_OK);
        std::unique_ptr<sd_dgl_result_t, decltype(&sd_dgl_result_free)> result(raw_result, sd_dgl_result_free);
        if (dry_run)
            return 0;
        for (const auto& [name, output_path] : tensor_paths) {
            auto tensor = sd_dgl_result_tensor(result.get(), name.c_str());
            if (!tensor)
                throw std::runtime_error("unknown output tensor '" + name + "'");
            check_dgl(sd_tensor_save(tensor, output_path.c_str()));
        }
        const std::string type = sd_dgl_result_type(result.get());
        if (type == "string") {
            const auto* tensor = sd_dgl_result_tensor(result.get(), "result");
            const auto* data   = static_cast<const char*>(sd_tensor_data(tensor));
            const auto size    = sd_tensor_byte_size(tensor);
            if (size) {
                std::cout.write(data, size);
                if (data[size - 1] != '\n')
                    std::cout << '\n';
            }
            return 0;
        }
        if (type == "dict") {
            const auto* root = sd_dgl_result_root(result.get());
            for (size_t i = 0; i < sd_dgl_value_count(root); ++i) {
                const auto* field = sd_dgl_value_at(root, i);
                const auto* name  = sd_dgl_value_name(field);
                const auto* value = name && sd_dgl_value_kind(field) == SD_DGL_VALUE_STRING ? sd_dgl_result_tensor(result.get(), name) : nullptr;
                if (value)
                    LOG_INFO("%s: %.*s", name, int(sd_tensor_byte_size(value)), static_cast<const char*>(sd_tensor_data(value)));
            }
        }
        const size_t count = sd_dgl_result_count(result.get());
        LOG_VERBOSE("Result: %s, tensors: %zu", type.c_str(), count);
        for (size_t i = 0; i < count; ++i) {
            LOG_VERBOSE("  %s", sd_dgl_result_name(result.get(), i));
        }
        return 0;
    } catch (const std::exception& error) {
        LOG_ERROR("%s", error.what());
        return 1;
    }
}

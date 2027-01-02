#include "runtime.h"

#include "common/media_io.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <regex>
#include <sstream>
#include <string_view>

#include "common/common.h"
#include "common/log.h"
#include "model_catalog.h"

#include <map>
#include <set>

namespace fs = std::filesystem;

bool PromptImageCallbackGuard::load_image(const char* source, void* data, const sd_tensor_t** image_out) {
    auto& guard        = *static_cast<PromptImageCallbackGuard*>(data);
    const auto& params = guard.params_;
    const auto it      = params.prompt_images.find(source);
    if (it == params.prompt_images.end()) {
        LOG_ERROR("Unknown prompt image ID: %s", source);
        return false;
    }
    guard.image_tensor_ = image_tensor(it->second.get());
    *image_out          = guard.image_tensor_.get();
    return *image_out != nullptr;
}

PromptImageCallbackGuard::PromptImageCallbackGuard(sd_ctx_t* ctx, const SDGenerationParams& params)
    : ctx_(ctx), params_(params) {
    sd_set_prompt_image_callback(ctx_, load_image, this);
}

PromptImageCallbackGuard::~PromptImageCallbackGuard() {
    sd_set_prompt_image_callback(ctx_, nullptr, nullptr);
}

bool SDSvrParams::validate_generation_dimensions(const SDGenerationParams& params, std::string& error_message) const {
    auto within_limits = [&](int64_t width, int64_t height) {
        if (width < 1 || height < 1 || width > k_max_generation_dimension || height > k_max_generation_dimension) {
            error_message = "generation dimensions must be in the range [1, " + std::to_string(k_max_generation_dimension) + "]";
            return false;
        }
        if (width * height > max_generation_pixels) {
            error_message = "generation pixel count must not exceed " + std::to_string(max_generation_pixels);
            return false;
        }
        return true;
    };

    // Explicit null clears recipe defaults and leaves the core's 512x512 defaults in effect.
    const int width  = params.width.value_or(512);
    const int height = params.height.value_or(512);
    if (!within_limits(width, height))
        return false;
    if (!params.hires_enabled.value_or(false))
        return true;

    const int target_width  = params.hires_width.value_or(0);
    const int target_height = params.hires_height.value_or(0);
    if (target_width || target_height)
        return within_limits(target_width ? target_width : target_height, target_height ? target_height : target_width);

    const double scale = params.hires_scale.value_or(2.f);
    return within_limits(std::llround(width * scale), std::llround(height * scale));
}

bool validate_server_img_gen_request(const ServerRuntime& runtime,
                                     const ImgGenJobRequest& request,
                                     std::string& error_message) {
    if (!runtime.svr_params->validate_generation_dimensions(request.gen_params, error_message))
        return false;
    if ((!runtime.default_gen_params->ad_model_path.empty() && request.adetailer_enabled) || !request.adetailer_passes.empty()) {
        error_message = "ADetailer requires a DGL script";
        return false;
    }
    return true;
}

static std::string lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

static bool is_supported_model_ext(const fs::path& p) {
    auto ext = lower_ascii(p.extension().u8string());
    return ext == ".gguf" || ext == ".pt" || ext == ".pth" || ext == ".safetensors";
}

static const std::string k_base64_chars =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789+/";

std::string base64_encode(const std::vector<uint8_t>& bytes) {
    return base64_encode(bytes.data(), bytes.size());
}

std::string base64_encode(const void* data, size_t size) {
    std::string ret;
    ret.reserve((size + 2) / 3 * 4);
    uint32_t val      = 0;
    int valb          = -6;
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        const auto c = bytes[i];
        val          = (val << 8) + c;
        valb += 8;
        while (valb >= 0) {
            ret.push_back(k_base64_chars[(val >> valb) & 0x3F]);
            valb -= 6;
        }
    }
    if (valb > -6) {
        ret.push_back(k_base64_chars[((val << 8) >> (valb + 8)) & 0x3F]);
    }
    while (ret.size() % 4) {
        ret.push_back('=');
    }
    return ret;
}

std::string normalize_output_format(std::string output_format) {
    std::transform(output_format.begin(), output_format.end(), output_format.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return output_format;
}

std::vector<std::string> supported_img_output_formats(bool allow_webp) {
    auto formats = media_output_formats("image");
    if (!allow_webp)
        formats.erase(std::remove(formats.begin(), formats.end(), "webp"), formats.end());
    if (formats.empty())
        return {"png", "jpeg"};
    return formats;
}

std::vector<std::string> supported_vid_output_formats() {
    auto formats = media_output_formats("video");
    if (formats.empty())
        return {"avi"};
    return formats;
}

static std::string valid_vid_output_formats_message() {
    const std::vector<std::string> formats = supported_vid_output_formats();

    std::string message = "invalid output_format, must be one of [";
    for (size_t i = 0; i < formats.size(); ++i) {
        if (i > 0) {
            message += ", ";
        }
        message += formats[i];
    }
    message += "]";
    return message;
}

bool assign_output_options(ImgGenJobRequest& request,
                           std::string output_format,
                           int output_compression,
                           bool allow_webp,
                           std::string& error_message) {
    request.output_format      = normalize_output_format(std::move(output_format));
    request.output_compression = std::clamp(output_compression, 0, 100);

    const std::vector<std::string> valid_formats = supported_img_output_formats(allow_webp);
    const bool valid_format                      = std::find(valid_formats.begin(),
                                                             valid_formats.end(),
                                                             request.output_format) != valid_formats.end();
    if (!valid_format) {
        error_message = "invalid output_format, must be one of [";
        for (size_t i = 0; i < valid_formats.size(); ++i) {
            if (i > 0) {
                error_message += ", ";
            }
            error_message += valid_formats[i];
        }
        error_message += "]";
        return false;
    }

    return true;
}

bool assign_output_options(VidGenJobRequest& request,
                           std::string output_format,
                           int output_compression,
                           std::string& error_message) {
    request.output_format      = normalize_output_format(std::move(output_format));
    request.output_compression = std::clamp(output_compression, 0, 100);

    const auto formats = supported_vid_output_formats();
    if (std::find(formats.begin(), formats.end(), request.output_format) != formats.end())
        return true;
    error_message = valid_vid_output_formats_message();
    return false;
}

bool runtime_supports_generation_mode(const ServerRuntime& runtime, SDMode mode) {
    if (!has_current_model(runtime)) {
        return false;
    }
    if (mode == VID_GEN) {
        return sd_ctx_supports_video_generation(runtime.sd_ctx);
    }
    if (mode == IMG_GEN) {
        return sd_ctx_supports_image_generation(runtime.sd_ctx);
    }
    return true;
}

bool has_current_model(const ServerRuntime& runtime) {
    return !runtime.ctx_params->model_path.empty() || !runtime.ctx_params->diffusion_model_path.empty();
}

bool generate_server_images(sd_ctx_t* ctx, ImgGenJobRequest& request, SDImageVec& results, std::string& error_message) {
    auto params = request.to_image_opt();
    PromptImageCallbackGuard prompt_images(ctx, request.gen_params);
    sd_result_t* generated = nullptr;
    if (!generate_sd_image(ctx, params, &generated)) {
        error_message = sd_get_last_error();
        if (error_message.empty())
            error_message = "generate_image returned no results";
        return false;
    }
    results.adopt(generated);
    if (results.empty()) {
        error_message = "generate_image returned no results";
        return false;
    }
    return true;
}

std::string unsupported_generation_mode_error(SDMode mode) {
    if (const auto* error = sd_get_last_error(); *error) {
        return error;
    }
    if (mode == VID_GEN) {
        return "current model does not support vid_gen";
    }
    if (mode == IMG_GEN) {
        return "current model does not support img_gen";
    }
    return "current model does not support requested mode";
}

static int parse_weight_ttl(int argc, const char** argv, int index, int& ttl) {
    if (index + 1 < argc) {
        const std::string_view value = argv[index + 1];
        const auto* end              = value.data() + value.size();
        int seconds                  = 0;
        const auto parsed            = std::from_chars(value.data(), end, seconds);
        if (parsed.ec == std::errc{} && parsed.ptr == end && seconds >= -1) {
            ttl = seconds;
            return 1;
        }
    }
    LOG_ERROR("%s expects an integer greater than or equal to -1", argv[index]);
    return -1;
}

ArgOptions SDSvrParams::get_options() {
    ArgOptions options;

    options.string_options = {
        {"-l", "--listen-ip", "server listen ip, or a unix socket path ending in .sock (default: 127.0.0.1)", 0,
         &listen_ip},
        {"", "--serve-html-path", "path to HTML file to serve at root (optional)", 0, &serve_html_path},
        {"", "--dgl-dir", "Web UI script directory (default: dgl)", 0, &dgl_dir},
        {"", "--output-dir", "directory for DGL writes and output previews (default: <working directory>/output)", 0,
         &output_dir},
    };

    options.int_options = {
        {"", "--listen-port", "server listen port, ignored for unix sockets (default: 8368)", &listen_port},
        {"", "--max-pending-jobs",
         "maximum number of pending async jobs (default: 64)",
         &max_pending_jobs},
        {"", "--max-generation-pixels",
         "maximum requested pixels per image or video frame, including hires (default: " + std::to_string(k_default_max_generation_pixels) + ")",
         &max_generation_pixels},
        {"", "--completed-ttl-seconds",
         "retention time for completed async jobs in seconds (default: 600)",
         &completed_ttl_seconds},
    };

    options.bool_options = {
        {"", "--color", "colors the logging tags according to level", true, &color},
        {"", "--no-media-view", "disable media file viewing", false, &media_view},
    };

    auto on_help_arg = [&](int, const char**, int, bool& valid) {
        normal_exit = true;
        valid       = true;
        return -1;
    };

    options.manual_options = {
        {"-h", "--help", "show this help message and exit", on_help_arg},
        {"", "--weight-residency-ttl",
         "idle seconds before unloading model components from RAM and VRAM (-1 disabled, 0 immediate; default: -1)",
         [this](int argc, const char** argv, int index) {
             return parse_weight_ttl(argc, argv, index, weight_residency_ttl);
         }},
        {"", "--model-dir", "model root; repeat to search multiple directories (default: models)",
         [this](int argc, const char** argv, int index) {
             if (++index >= argc || argv[index][0] == '\0')
                 return -1;
             model_dirs.push_back(argv_to_utf8(index, argv));
             return 1;
         }},
    };
    download.add_options(options);
    add_log_options(options, log_level);
    return options;
}

bool is_unix_socket_path(const std::string& address) {
    const std::string suffix = ".sock";
    return address.size() >= suffix.size() &&
           address.compare(address.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool SDSvrParams::validate() {
    if (listen_ip.empty()) {
        LOG_ERROR("error: the following arguments are required: listen_ip");
        return false;
    }

    if (!is_unix_socket_path(listen_ip) && (listen_port < 0 || listen_port > 65535)) {
        LOG_ERROR("error: listen_port should be in the range [0, 65535]");
        return false;
    }

    if (max_pending_jobs <= 0) {
        LOG_ERROR("error: max_pending_jobs must be greater than 0");
        return false;
    }

    constexpr int min_pixels = k_min_generation_dimension * k_min_generation_dimension;
    constexpr int max_pixels = 64 * 1024 * 1024;  // DGL image::encode pixel limit.
    if (max_generation_pixels < min_pixels || max_generation_pixels > max_pixels) {
        LOG_ERROR("error: --max-generation-pixels must be in the range [%d, %d]", min_pixels, max_pixels);
        return false;
    }

    if (completed_ttl_seconds < 0) {
        LOG_ERROR("error: completed_ttl_seconds must be non-negative");
        return false;
    }

    if (!serve_html_path.empty() && !fs::exists(fs::u8path(serve_html_path))) {
        LOG_ERROR("error: serve_html_path file does not exist: %s", serve_html_path.c_str());
        return false;
    }
    if (dgl_dir.empty()) {
        LOG_ERROR("--dgl-dir requires a directory path");
        return false;
    }
    return true;
}

bool SDSvrParams::resolve_and_validate() {
    return validate() && load_api_keys();
}

std::string SDSvrParams::to_string() const {
    std::ostringstream oss;
    oss << "SDSvrParams {\n"
        << "  log_level: " << log_level_name(log_level) << ",\n"
        << "  listen_ip: " << listen_ip << ",\n"
        << "  listen_port: \"" << listen_port << "\",\n"
        << "  max_pending_jobs: " << max_pending_jobs << ",\n"
        << "  max_generation_pixels: " << max_generation_pixels << ",\n"
        << "  completed_ttl_seconds: " << completed_ttl_seconds << ",\n"
        << "  weight_residency_ttl: " << weight_residency_ttl << ",\n"
        << "  serve_html_path: \"" << serve_html_path << "\",\n"
        << "  dgl_dir: \"" << dgl_dir << "\",\n"
        << "  api_keys: " << api_keys.size() << ",\n"
        << "  cors_origins: " << cors_origins.size() << ",\n"
        << "  media_view: " << std::boolalpha << media_view << ",\n"
        << "}";
    return oss.str();
}

void refresh_lora_cache(ServerRuntime& rt) {
    // The catalog accepts LoRA symlinks whose target stays inside the model root
    // (model_catalog.cpp); mirror that boundary here so such files are loadable.
    struct LoraDirectory {
        ModelRoot directory;
        std::filesystem::path containment_root;
    };
    std::vector<LoraEntry> new_cache;
    std::vector<LoraDirectory> directories;
    if (!rt.ctx_params->lora_model_dir.empty()) {
        const auto lora_root = make_model_root(fs::u8path(rt.ctx_params->lora_model_dir), true);
        directories.push_back({lora_root, lora_root.path});
    } else {
        for (const auto& root : get_model_roots(*rt.svr_params)) {
            try {
                const auto paths = model_category_directories(root, "loras");
                for (size_t i = 0; i < paths.size(); ++i) {
                    if (!model_path_inside(root.path, fs::canonical(paths[i]))) {
                        LOG_WARN("LoRA directory escapes model directory: %s", paths[i].u8string().c_str());
                        continue;
                    }
                    directories.push_back({make_model_root(paths[i], root.primary && lower_ascii(paths[i].filename().u8string()) == "loras"), root.path});
                }
            } catch (const std::exception& e) {
                LOG_WARN("error while finding LoRA directories in %s: %s", root.label.c_str(), e.what());
            }
        }
    }
    std::set<std::string> seen;
    std::map<std::string, size_t> names;
    for (const auto& lora_dir : directories) {
        const auto& directory = lora_dir.directory;
        try {
            if (!fs::exists(directory.path))
                continue;
            for (fs::recursive_directory_iterator it(directory.path), end; it != end; ++it) {
                std::error_code ec;
                const auto canonical = fs::canonical(it->path(), ec);
                if (ec || !model_path_inside(lora_dir.containment_root, canonical)) {
                    it.disable_recursion_pending();
                    LOG_WARN("skipping inaccessible LoRA or path outside LoRA directory: %s", it->path().u8string().c_str());
                    continue;
                }
                const auto ext = lower_ascii(it->path().extension().u8string());
                if (!it->is_regular_file() || (!is_supported_model_ext(it->path()) && ext != ".ckpt" && ext != ".sft") ||
                    !seen.insert(model_path_key(canonical)).second)
                    continue;
                const auto relative = it->path().lexically_relative(directory.path).generic_u8string();
                LoraEntry entry;
                entry.name         = it->path().stem().u8string();
                entry.path         = directory.primary ? relative : directory.id + "/" + relative;
                entry.fullpath     = it->path().u8string();
                entry.display_path = relative;
                entry.root         = lora_dir.containment_root;
                ++names[relative];
                new_cache.push_back(std::move(entry));
            }
        } catch (const std::exception& e) {
            LOG_WARN("error while scanning LoRA directory '%s': %s", directory.path.u8string().c_str(), e.what());
        }
    }
    for (auto& entry : new_cache) {
        if (names[entry.display_path] > 1)
            entry.display_path = fs::u8path(entry.fullpath).generic_u8string();
    }
    std::sort(new_cache.begin(), new_cache.end(), [](const LoraEntry& a, const LoraEntry& b) {
        return a.path < b.path;
    });
    std::lock_guard<std::mutex> lock(*rt.lora_mutex);
    *rt.lora_cache = std::move(new_cache);
}

std::string get_lora_full_path(ServerRuntime& rt, const std::string& path) {
    std::lock_guard<std::mutex> lock(*rt.lora_mutex);
    auto it = std::find_if(rt.lora_cache->begin(), rt.lora_cache->end(),
                           [&](const LoraEntry& entry) { return entry.path == path; });
    if (it == rt.lora_cache->end())
        return "";
    std::error_code ec;
    const auto canonical = fs::canonical(fs::u8path(it->fullpath), ec);
    if (ec || !model_path_inside(it->root, canonical) || !fs::is_regular_file(canonical, ec) || ec)
        return "";
    return canonical.u8string();
}

void refresh_upscaler_cache(ServerRuntime& rt) {
    std::vector<UpscalerEntry> new_cache;
    std::vector<UpscalerEntry> previous_cache;
    {
        std::lock_guard<std::mutex> lock(*rt.upscaler_mutex);
        previous_cache = *rt.upscaler_cache;
    }

    fs::path upscaler_dir = fs::u8path(rt.ctx_params->hires_upscalers_dir);
    std::error_code ec;
    if (fs::exists(upscaler_dir, ec) && !ec && fs::is_directory(upscaler_dir, ec) && !ec) {
        try {
            auto it = fs::directory_iterator(
                upscaler_dir,
                fs::directory_options::skip_permission_denied,
                ec);
            auto end = fs::directory_iterator();
            while (!ec && it != end) {
                std::error_code entry_ec;
                bool is_reg = it->is_regular_file(entry_ec);
                if (entry_ec || !is_reg) {
                    it.increment(ec);
                    continue;
                }
                const fs::path& p = it->path();
                if (!is_supported_model_ext(p)) {
                    it.increment(ec);
                    continue;
                }

                UpscalerEntry upscaler_entry;
                upscaler_entry.name = p.stem().u8string();
                std::error_code abs_ec;
                fs::path abs_path       = fs::absolute(p, abs_ec);
                upscaler_entry.fullpath = (abs_ec ? p : abs_path.lexically_normal()).u8string();
                upscaler_entry.path     = p.filename().u8string();

                std::error_code size_ec;
                upscaler_entry.file_size = it->file_size(size_ec);
                if (size_ec) {
                    it.increment(ec);
                    continue;
                }

                std::error_code time_ec;
                upscaler_entry.last_modified = it->last_write_time(time_ec);
                auto previous                = std::find_if(previous_cache.begin(), previous_cache.end(), [&](const UpscalerEntry& cached) {
                    return cached.fullpath == upscaler_entry.fullpath &&
                           cached.file_size == upscaler_entry.file_size &&
                           (!time_ec && cached.last_modified == upscaler_entry.last_modified);
                });
                const int scale              = previous != previous_cache.end() ? previous->scale : sd_upscaler_probe_scale(upscaler_entry.fullpath.c_str());
                upscaler_entry.scale         = scale > 0 ? scale : 4;
                upscaler_entry.model_name    = "ESRGAN_" + std::to_string(upscaler_entry.scale) + "x";

                new_cache.push_back(std::move(upscaler_entry));
                it.increment(ec);
            }
        } catch (const std::exception& e) {
            LOG_WARN("error while scanning upscalers directory '%s': %s", upscaler_dir.u8string().c_str(), e.what());
            return;
        }
    }

    if (ec) {
        LOG_WARN("error while scanning upscalers directory '%s': %s", upscaler_dir.u8string().c_str(), ec.message().c_str());
        return;
    }

    std::sort(new_cache.begin(), new_cache.end(), [](const UpscalerEntry& a, const UpscalerEntry& b) {
        return a.name < b.name;
    });

    {
        std::lock_guard<std::mutex> lock(*rt.upscaler_mutex);
        *rt.upscaler_cache = std::move(new_cache);
    }
}

int64_t unix_timestamp_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

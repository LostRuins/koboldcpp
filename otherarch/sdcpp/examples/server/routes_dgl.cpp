#include "routes.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string_view>

#ifdef _WIN32
#include <windows.h>
#include <cwctype>
#endif

#include "async_jobs.h"
#include "common/common.h"
#include "common/options.h"
#include "dgl_templates_builtin.h"

namespace {
    namespace fs   = std::filesystem;
    using Request  = httplib::Request;
    using Response = httplib::Response;

    struct DglWorkspace {
        fs::path directory;
        std::mutex mutex;

        explicit DglWorkspace(const std::string& path) : directory(fs::u8path(path)) {}
    };

    void send_json(Response& res, int status, const json& body) {
        res.status = status;
        res.set_content(body.dump(), "application/json");
    }

    void send_error(Response& res, int status, const std::string& message) {
        res.status = status;
        res.set_content(json({{"error", message}}).dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    }

    httplib::Server::Handler with_dgl_errors(httplib::Server::Handler handler) {
        return [handler = std::move(handler)](const Request& req, Response& res) {
            res.set_header("Cache-Control", "no-store");
            if (req.method == "POST") {
                const auto content_type = req.get_header_value("Content-Type");
                if (content_type.substr(0, content_type.find(';')) != "application/json") {
                    send_error(res, 415, "DGL requests require application/json");
                    return;
                }
            }
            try {
                handler(req, res);
            } catch (const json::exception&) {
                send_error(res, 400, "Expected valid UTF-8 JSON or script text");
            } catch (const std::exception& error) {
                send_error(res, 500, error.what());
            }
        };
    }

    bool valid_script_component(std::string_view name) {
        if (name.empty() || name == "." || name == ".." || name.find_first_of("/\\:*?\"<>|") != std::string_view::npos ||
            std::any_of(name.begin(), name.end(), [](unsigned char c) { return c < 32; }))
            return false;
#ifdef _WIN32
        if (name.back() == '.' || name.back() == ' ')
            return false;
        auto device = fs::u8path(name.substr(0, name.find('.'))).native();
        while (!device.empty() && device.back() == L' ')
            device.pop_back();
        std::transform(device.begin(), device.end(), device.begin(), [](wchar_t c) { return std::towupper(c); });
        if (device == L"CON" || device == L"PRN" || device == L"AUX" || device == L"NUL" ||
            device == L"CONIN$" || device == L"CONOUT$" ||
            (device.size() == 4 && (device.compare(0, 3, L"COM") == 0 || device.compare(0, 3, L"LPT") == 0) &&
             std::wstring_view(L"123456789\u00b9\u00b2\u00b3").find(device.back()) != std::wstring_view::npos))
            return false;
#endif
        return true;
    }

    bool valid_script_path(std::string_view name) {
        for (auto separator = name.find('/'); separator != std::string_view::npos; separator = name.find('/')) {
            if (!valid_script_component(name.substr(0, separator)))
                return false;
            name.remove_prefix(separator + 1);
        }
        return valid_script_component(name) && fs::u8path(name).extension() == ".dgl";
    }

    fs::file_status script_entry_status(const fs::path& path) {
        const auto status = fs::symlink_status(path);
#ifdef _WIN32
        // Junctions can report directory status even though they redirect traversal.
        if ((fs::is_directory(status) || fs::is_regular_file(status)) &&
            (GetFileAttributesW(path.c_str()) & FILE_ATTRIBUTE_REPARSE_POINT))
            return fs::file_status(fs::file_type::symlink);
#endif
        return status;
    }

    fs::file_status workspace_script_status(const fs::path& directory, const fs::path& relative) {
        auto parent = directory;
        for (const auto& component : relative.parent_path()) {
            parent /= component;
            const auto status = script_entry_status(parent);
            if (status.type() == fs::file_type::not_found)
                return status;
            if (!fs::is_directory(status))
                return fs::file_status(fs::file_type::none);
        }
        return script_entry_status(directory / relative);
    }

    bool valid_source(const std::string& source) {
        return source.find('\0') == std::string::npos;
    }

    bool request_allows_download(const ServerRuntime& runtime, const Request& req) {
        // The server authenticates POST requests before routing when API keys are configured.
        if (!runtime.svr_params->api_keys.empty())
            return true;
        const bool loopback = req.remote_addr == "127.0.0.1" || req.remote_addr == "::1" ||
                              req.remote_addr == "::ffff:127.0.0.1";
        return loopback && req.get_header_value("Origin") == "http://" + req.get_header_value("Host");
    }

    constexpr const char* download_auth_reason = "downloads require a server API key or a same-origin request from this machine";
    constexpr const char* download_tls_reason  = "this server was built without HTTPS download support (SD_OPENSSL)";

    std::string parse_source_body(const json& body) {
        const auto& source = body.at("source").get_ref<const std::string&>();
        if (source.empty() || !valid_source(source))
            throw std::invalid_argument("Expected non-empty UTF-8 source");
        return source;
    }

    std::string read_script(const fs::path& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto length = file.tellg();
        if (length < 0)
            throw std::runtime_error("Could not open script");
        if (static_cast<uintmax_t>(length) > std::string{}.max_size())
            throw std::runtime_error("Script is too large to read");
        std::string source(static_cast<size_t>(length), '\0');
        file.seekg(0);
        if (!file.read(source.data(), length) || file.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("Script changed while reading");
        if (!valid_source(source))
            throw std::runtime_error("Script must contain UTF-8 text");
        return source;
    }

    void save_script(const fs::path& path, const std::string& source) {
        const auto prefix = ".dgl-save-" + std::to_string(unix_timestamp_now_ms()) + "-";
        fs::path staging;
        for (size_t i = 0; staging.empty(); ++i) {
            auto candidate = path.parent_path() / (prefix + std::to_string(i));
            if (fs::create_directory(candidate))
                staging = std::move(candidate);
        }
        const auto temporary = staging / "script";
        try {
            std::ofstream file(temporary, std::ios::binary);
            file.write(source.data(), static_cast<std::streamsize>(source.size()));
            file.close();
            if (!file)
                throw std::runtime_error("Could not write script");
            fs::rename(temporary, path);
        } catch (...) {
            std::error_code ignored;
            fs::remove(temporary, ignored);
            fs::remove(staging, ignored);
            throw;
        }
        std::error_code ignored;
        fs::remove(staging, ignored);
    }
}

static std::vector<DglJobInput> parse_dgl_inputs(const json& inputs) {
    if (!inputs.is_object())
        throw std::invalid_argument("Expected inputs to be an object");
    std::vector<DglJobInput> parsed;
    parsed.reserve(inputs.size());
    for (const auto& [name, input] : inputs.items()) {
        if (name.empty() || name.find('\0') != std::string::npos)
            throw std::invalid_argument("Expected a non-empty DGL input name without NUL bytes");
        if (!input.is_object() || input.size() != 2 ||
            !input.contains("type") || !input.at("type").is_string() || !input.contains("value"))
            throw std::invalid_argument("DGL input '" + name + "' must be an object with a string type and a value");
        const auto& type = input.at("type").get_ref<const std::string&>();
        if (type != "string" && type != "bytes")
            throw std::invalid_argument("DGL input '" + name + "' has an unsupported type");
        const auto& value = input.at("value");
        if (!value.is_string())
            throw std::invalid_argument("DGL input '" + name + "' value must be a string");
        const auto& text = value.get_ref<const std::string&>();
        if (type == "string") {
            if (text.find('\0') != std::string::npos)
                throw std::invalid_argument("DGL string input '" + name + "' contains a NUL byte");
            parsed.push_back({name, text});
        } else {
            std::vector<uint8_t> bytes;
            if (!decode_base64_bytes_strict(text, bytes))
                throw std::invalid_argument("DGL input '" + name + "' has invalid base64");
            parsed.push_back({name, std::move(bytes)});
        }
    }
    return parsed;
}

void register_dgl_endpoints(httplib::Server& svr, ServerRuntime& runtime) {
    svr.Get("/sdcpp/v1/dgl/templates", with_dgl_errors([](const Request&, Response& res) {
                auto templates = json::array();
                for (const auto& entry : k_builtin_dgl_templates) {
                    templates.push_back(entry.id);
                }
                send_json(res, 200, {{"templates", std::move(templates)}});
            }));

    svr.Get("/sdcpp/v1/dgl/template", with_dgl_errors([](const Request& req, Response& res) {
                const auto id    = req.get_param_value("id");
                const auto entry = std::find_if(k_builtin_dgl_templates.begin(), k_builtin_dgl_templates.end(),
                                                [&id](const auto& candidate) { return candidate.id == id; });
                if (entry == k_builtin_dgl_templates.end()) {
                    send_error(res, 404, "Template not found");
                    return;
                }
                send_json(res, 200, {{"source", entry->source}});
            }));

    auto workspace = std::make_shared<DglWorkspace>(runtime.svr_params->dgl_dir);
    svr.Get("/sdcpp/v1/dgl/scripts", with_dgl_errors([workspace](const Request&, Response& res) {
                std::lock_guard<std::mutex> lock(workspace->mutex);
                std::vector<std::string> names;
                if (fs::exists(workspace->directory)) {
                    for (auto entry = fs::recursive_directory_iterator(workspace->directory, fs::directory_options::skip_permission_denied);
                         entry != fs::recursive_directory_iterator{}; ++entry) {
                        const auto status = script_entry_status(entry->path());
                        const auto name   = entry->path().filename().u8string();
                        if (!fs::is_directory(status) || !valid_script_component(name))
                            entry.disable_recursion_pending();
                        if (fs::is_regular_file(status) && valid_script_path(name))
                            names.push_back(entry->path().lexically_relative(workspace->directory).generic_u8string());
                    }
                }
                std::sort(names.begin(), names.end());
                send_json(res, 200, {{"directory", workspace->directory.generic_u8string()}, {"scripts", names}});
            }));

    svr.Get("/sdcpp/v1/dgl/script", with_dgl_errors([workspace](const Request& req, Response& res) {
                const auto name = req.get_param_value("name");
                if (!valid_script_path(name)) {
                    send_error(res, 400, "Expected a relative path to a .dgl script (use / between folders)");
                    return;
                }
                std::lock_guard<std::mutex> lock(workspace->mutex);
                const auto relative = fs::u8path(name);
                if (!fs::is_regular_file(workspace_script_status(workspace->directory, relative))) {
                    send_error(res, 404, "Script not found");
                    return;
                }
                send_json(res, 200, {{"source", read_script(workspace->directory / relative)}});
            }));

    svr.Post("/sdcpp/v1/dgl/script", with_dgl_errors([workspace](const Request& req, Response& res) {
                 const auto body   = json::parse(req.body);
                 const auto name   = body.at("name").get<std::string>();
                 const auto source = body.at("source").get<std::string>();
                 if (!valid_script_path(name) || !valid_source(source)) {
                     send_error(res, 400, "Expected a relative path to a .dgl script (use / between folders) and UTF-8 source");
                     return;
                 }
                 const bool updating = body.contains("previous_source");
                 std::lock_guard<std::mutex> lock(workspace->mutex);
                 const auto relative = fs::u8path(name);
                 const auto path     = workspace->directory / relative;
                 const auto status   = workspace_script_status(workspace->directory, relative);
                 if (!fs::status_known(status)) {
                     send_error(res, 409, "A parent path is not a script directory");
                     return;
                 }
                 if (updating) {
                     if (!fs::is_regular_file(status) || read_script(path) != body.at("previous_source").get<std::string>()) {
                         send_error(res, 409, "The script changed on disk. Reopen it or save with a new name.");
                         return;
                     }
                 } else if (fs::exists(status)) {
                     send_error(res, 409, "A file with that name already exists");
                     return;
                 }
                 fs::create_directories(path.parent_path());
                 save_script(path, source);
                 send_json(res, updating ? 200 : 201, {{"name", name}});
             }));

    svr.Post("/sdcpp/v1/dgl/jobs", with_dgl_errors([&runtime](const Request& req, Response& res) {
                 std::string source;
                 std::vector<DglJobInput> inputs;
                 std::string preview_mode;
                 int preview_interval = 1;
                 try {
                     auto body = json::parse(req.body);
                     source    = std::move(body.at("source").get_ref<std::string&>());
                     if (source.empty() || !valid_source(source)) {
                         send_error(res, 400, "Expected non-empty UTF-8 source");
                         return;
                     }
                     if (body.contains("inputs"))
                         inputs = parse_dgl_inputs(body.at("inputs"));
                     preview_mode = body.value("preview", std::string("none"));
                     if (!example_options::contains(example_options::preview_modes, preview_mode)) {
                         send_error(res, 400, "preview must be none, proj, tae or vae");
                         return;
                     }
                     const auto interval = body.value("preview_interval", json(1));
                     if (!interval.is_number_integer()) {
                         send_error(res, 400, "preview_interval must be an integer");
                         return;
                     }
                     // No range check: the useful maximum is the step count, which is unknown until the
                     // script runs. Any integer is safe because JobProgressGuard clamps it to at least 1.
                     preview_interval = interval.get<int>();
                 } catch (const std::invalid_argument& error) {
                     send_error(res, 400, error.what());
                     return;
                 }
                 const auto bindings = dgl_input_bindings(inputs);
                 const auto status   = sd_dgl_check_inputs(source.c_str(), bindings.data(), bindings.size());
                 if (status != SD_STATUS_OK) {
                     send_error(res, status == SD_STATUS_OUT_OF_MEMORY ? 500 : 400, sd_dgl_error());
                     return;
                 }
                 auto job                  = std::make_shared<AsyncGenerationJob>();
                 job->kind                 = AsyncJobKind::Dgl;
                 job->dgl_source           = std::move(source);
                 job->dgl_inputs           = std::move(inputs);
                 job->dgl_preview_mode     = std::move(preview_mode);
                 job->dgl_preview_interval = preview_interval;
                 job->dgl_allow_download   = request_allows_download(runtime, req);
                 if (job->dgl_allow_download && runtime.models->dgl_auto_download) {
                     try {
                         job->download_reservation = runtime.models->dgl_model_sources->reserve(job->dgl_source);
                     } catch (const DGLModelSourceConflict& error) {
                         send_error(res, 409, error.what());
                         return;
                     } catch (const std::runtime_error& error) {
                         send_error(res, 400, error.what());
                         return;
                     }
                 }
                 auto& manager = *runtime.async_job_manager;
                 {
                     std::lock_guard<std::mutex> lock(manager.mutex);
                     purge_expired_jobs(manager);
                     if (count_pending_jobs(manager) >= manager.max_pending_jobs) {
                         send_error(res, 429, "Job queue is full");
                         return;
                     }
                     job->id = make_async_job_id(manager);
                     manager.jobs.emplace(job->id, job);
                     manager.queue.push_back(job->id);
                     auto response        = make_async_job_json(manager, *job);
                     response["poll_url"] = "/sdcpp/v1/jobs/" + job->id;
                     send_json(res, 202, response);
                 }
                 manager.cv.notify_one();
             }));
    svr.Post("/sdcpp/v1/dgl/models/check", with_dgl_errors([&runtime](const Request& req, Response& res) {
                 std::string source;
                 try {
                     source = parse_source_body(json::parse(req.body));
                 } catch (const std::invalid_argument& error) {
                     send_error(res, 400, error.what());
                     return;
                 }
                 std::vector<DGLModelSourceStatus> statuses;
                 try {
                     statuses = runtime.models->dgl_model_sources->inspect(source);
                 } catch (const std::runtime_error& error) {
                     send_error(res, 400, error.what());
                     return;
                 }
                 json models = json::array();
                 for (const auto& status : statuses) {
                     json item = {
                         {"path", status.path},
                         {"url", status.url},
                         {"line", status.line},
                         {"state", dgl_model_source_state_name(status.state)},
                     };
                     if (!status.reason.empty())
                         item["reason"] = status.reason;
                     models.push_back(std::move(item));
                 }
                 const bool available = sd::download::available();
                 const bool allowed   = available && request_allows_download(runtime, req);
                 json response        = {{"download_allowed", allowed}, {"models", std::move(models)}};
                 if (!allowed)
                     response["download_reason"] = available ? download_auth_reason : download_tls_reason;
                 send_json(res, 200, response);
             }));

    svr.Post("/sdcpp/v1/dgl/downloads", with_dgl_errors([&runtime](const Request& req, Response& res) {
                 if (!request_allows_download(runtime, req)) {
                     send_error(res, 403, download_auth_reason);
                     return;
                 }
                 if (!sd::download::available()) {
                     send_error(res, 501, download_tls_reason);
                     return;
                 }
                 std::string source;
                 std::vector<std::string> paths;
                 try {
                     const auto body = json::parse(req.body);
                     source          = parse_source_body(body);
                     if (body.contains("paths")) {
                         if (!body.at("paths").is_array() || body.at("paths").empty())
                             throw std::invalid_argument("paths must be a non-empty array of strings; omit it to download every missing file");
                         for (const auto& path : body.at("paths")) {
                             if (!path.is_string())
                                 throw std::invalid_argument("paths must be an array of strings");
                             paths.push_back(path.get<std::string>());
                         }
                     }
                 } catch (const std::invalid_argument& error) {
                     send_error(res, 400, error.what());
                     return;
                 }
                 std::vector<DGLModelSourceStatus> statuses;
                 try {
                     statuses = runtime.models->dgl_model_sources->inspect(source);
                 } catch (const std::runtime_error& error) {
                     send_error(res, 400, error.what());
                     return;
                 }
                 std::vector<std::string> selected;
                 // Selected files that exist are checked against pending downloads but not fetched.
                 std::vector<std::string> checked;
                 std::string key;
                 std::string problem;
                 for (const auto& status : statuses) {
                     const bool requested = std::find(paths.begin(), paths.end(), status.path) != paths.end();
                     if (!paths.empty() && !requested)
                         continue;
                     // The key covers present files too, so it does not change as the job publishes them.
                     if (status.state == DGLModelSourceStatus::State::Present) {
                         if (!status.sha256.empty()) {
                             checked.push_back(status.path);
                             key += status.path + '\n' + status.url + '\n' + status.sha256 + '\n';
                         }
                     } else if (status.state == DGLModelSourceStatus::State::Missing) {
                         selected.push_back(status.path);
                         checked.push_back(status.path);
                         key += status.path + '\n' + status.url + '\n' + status.sha256 + '\n';
                     } else {
                         if (requested) {
                             send_error(res, 400, status.path + ": " + status.reason);
                             return;
                         }
                         if (problem.empty())
                             problem = status.path + ": " + status.reason;
                     }
                 }
                 for (const auto& path : paths) {
                     if (std::none_of(statuses.begin(), statuses.end(), [&](const auto& status) { return status.path == path; })) {
                         send_error(res, 400, "model path has no model-source declaration: " + path);
                         return;
                     }
                 }
                 if (selected.empty()) {
                     if (problem.empty())
                         send_error(res, 409, "no declared model files are missing");
                     else
                         send_error(res, 400, problem);
                     return;
                 }

                 DGLModelSources::Reservation reservation;
                 try {
                     reservation = runtime.models->dgl_model_sources->reserve(source, checked);
                 } catch (const DGLModelSourceConflict& error) {
                     send_error(res, 409, error.what());
                     return;
                 } catch (const std::runtime_error& error) {
                     send_error(res, 400, error.what());
                     return;
                 }
                 auto& manager = *runtime.async_job_manager;
                 {
                     std::lock_guard<std::mutex> lock(manager.mutex);
                     purge_expired_jobs(manager);
                     for (const auto& [id, existing] : manager.jobs) {
                         if (existing->kind == AsyncJobKind::DglDownload && existing->download_key == key &&
                             !existing->cancel_requested.load() &&
                             (existing->status == AsyncJobStatus::Queued || existing->status == AsyncJobStatus::Generating)) {
                             auto response        = make_async_job_json(manager, *existing);
                             response["poll_url"] = "/sdcpp/v1/jobs/" + id;
                             send_json(res, 202, response);
                             return;
                         }
                     }
                     if (count_pending_jobs(manager) >= manager.max_pending_jobs) {
                         send_error(res, 429, "Job queue is full");
                         return;
                     }
                     auto job                  = std::make_shared<AsyncGenerationJob>();
                     job->kind                 = AsyncJobKind::DglDownload;
                     job->dgl_source           = std::move(source);
                     job->download_paths       = std::move(selected);
                     job->download_key         = std::move(key);
                     job->download_reservation = std::move(reservation);
                     job->id                   = make_async_job_id(manager);
                     manager.jobs.emplace(job->id, job);
                     manager.download_queue.push_back(job->id);
                     auto response        = make_async_job_json(manager, *job);
                     response["poll_url"] = "/sdcpp/v1/jobs/" + job->id;
                     send_json(res, 202, response);
                 }
                 manager.download_cv.notify_one();
             }));
}

// Extracted from main.cpp during server refactor.

#include "async_jobs.h"

#include <algorithm>
#include <chrono>
#include <cwctype>
#include <functional>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>

#include "common/log.h"
#include "common/media_io.h"
#include "common/resource_owners.hpp"
#include "model_catalog.h"

class JobCancellationMonitor {
    std::mutex mutex_;
    std::condition_variable cv_;
    bool done_ = false;
    std::thread thread_;

public:
    // The caller holds sd_ctx_mutex until this monitor has joined, keeping the
    // context alive and preventing cancellation from reaching another request.
    template <typename Cancel>
    JobCancellationMonitor(const AsyncGenerationJob& job, Cancel cancel)
        : thread_([this, &job, cancel = std::move(cancel)]() {
              std::unique_lock<std::mutex> lock(mutex_);
              while (!done_) {
                  if (job.cancel_requested.load()) {
                      cancel();
                  }
                  cv_.wait_for(lock, std::chrono::milliseconds(10), [this]() { return done_; });
              }
          }) {}

    JobCancellationMonitor(sd_ctx_t* ctx, const AsyncGenerationJob& job)
        : JobCancellationMonitor(job, [ctx]() {
              // Each generation pass resets the library flag, including ADetailer.
              sd_cancel_generation(ctx, SD_CANCEL_ALL);
          }) {}

    ~JobCancellationMonitor() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_ = true;
        }
        cv_.notify_one();
        thread_.join();
    }
};

static void update_job_preview(AsyncGenerationJob& job, const sd_generation_progress_t& progress, const sd_sampling_progress_t& sampling) {
    if (sampling.denoised.frame_count == 0)
        return;
    const auto frame = tensor_image_view(sampling.denoised.frames[0]);
    if (!frame.data)
        return;

    auto image_bytes = encode_image_to_vector(EncodedImageFormat::PNG,
                                              frame.data,
                                              frame.width,
                                              frame.height,
                                              frame.channel,
                                              "",
                                              80);
    if (image_bytes.empty()) {
        return;
    }

    std::string b64 = base64_encode(image_bytes);
    std::lock_guard<std::mutex> lock(job.preview_mutex);
    job.preview_b64         = std::move(b64);
    job.preview_step        = int(progress.completed);
    job.preview_pass        = sampling.sample_pass;
    job.preview_total_steps = int(progress.total);
}

static void update_job_progress(AsyncGenerationJob& job, const char* stage, const char* detail = "", int sample_pass = -1, int64_t completed = 0, int64_t total = 0, const char* unit = "") {
    std::lock_guard<std::mutex> lock(job.progress_mutex);
    auto& progress = job.progress;
    if (sample_pass < 0) {
        sample_pass = progress.sample_pass;
    }
    if (progress.stage != stage || progress.detail != detail || progress.sample_pass != sample_pass) {
        progress.stage_started = std::chrono::steady_clock::now();
    }
    progress.stage       = stage;
    progress.detail      = detail;
    progress.sample_pass = sample_pass;
    progress.completed   = completed;
    progress.total       = total;
    progress.unit        = unit;
}

// Reports download progress with a smoothed transfer rate. Reused checkpoint bytes count as
// completed but not as transferred, so they do not inflate the rate.
static std::function<void(const sd::download::Progress&)> download_progress(AsyncGenerationJob& job) {
    struct Sample {
        std::chrono::steady_clock::time_point at{};
        uint64_t transferred = 0;
        double rate          = 0;
        // Retries and checkpoints report without new bytes; only new bytes keep the rate fresh.
        std::chrono::steady_clock::time_point received{};
        uint64_t latest = 0;
    };
    return [&job, sample = Sample{}](const sd::download::Progress& progress) mutable {
        const auto now = std::chrono::steady_clock::now();
        if (sample.at == std::chrono::steady_clock::time_point{} || progress.transferred < sample.transferred) {
            sample = {now, progress.transferred, 0, now, progress.transferred};
        } else if (const auto seconds = std::chrono::duration<double>(now - sample.at).count(); seconds >= 0.5) {
            const double current = double(progress.transferred - sample.transferred) / seconds;
            sample.rate          = sample.rate > 0 ? sample.rate * 0.7 + current * 0.3 : current;
            sample.at            = now;
            sample.transferred   = progress.transferred;
        }
        if (progress.transferred > sample.latest) {
            sample.latest   = progress.transferred;
            sample.received = now;
        }
        update_job_progress(job, "downloading", progress.detail.c_str(), 0, progress.completed, progress.total, "bytes");
        std::lock_guard<std::mutex> lock(job.progress_mutex);
        job.progress.rate         = sample.rate;
        job.progress.rate_updated = sample.received;
    };
}

static void finish_job_progress(AsyncGenerationJob& job) {
    std::lock_guard<std::mutex> lock(job.progress_mutex);
    job.progress.finished = std::chrono::steady_clock::now();
}

static void job_progress_callback(const sd_generation_progress_t* progress, void* data) noexcept {
    try {
        auto& job            = *static_cast<AsyncGenerationJob*>(data);
        const auto* sampling = std::string_view(progress->stage) == "sampling"
                                   ? static_cast<const sd_sampling_progress_t*>(progress->stage_data)
                                   : nullptr;
        update_job_progress(job, progress->stage, progress->detail,
                            sampling ? sampling->sample_pass : -1, progress->completed, progress->total, progress->unit);
        if (sampling)
            update_job_preview(job, *progress, *sampling);
    } catch (...) {
        // Progress callbacks must not unwind into the generation context.
    }
}

class JobProgressGuard {
    sd_ctx_t* ctx_;
    sd_status_t status_;

public:
    JobProgressGuard(sd_ctx_t* ctx, AsyncGenerationJob& job)
        : ctx_(ctx) {
        sd_progress_options_t options{};
        options.console_progress = true;
        if (job.kind == AsyncJobKind::ImgGen)
            options.preview = {job.img_gen.preview_mode.c_str(), std::max(1, job.img_gen.preview_interval), true, false};
        else if (job.kind == AsyncJobKind::VidGen)
            options.preview = {job.vid_gen.preview_mode.c_str(), std::max(1, job.vid_gen.preview_interval), true, false};
        else if (job.kind == AsyncJobKind::Dgl)
            options.preview = {job.dgl_preview_mode.c_str(), std::max(1, job.dgl_preview_interval), true, false};
        status_ = sd_ctx_set_progress_callback(ctx_, job_progress_callback, &job, &options);
    }

    ~JobProgressGuard() {
        if (status_ == SD_STATUS_OK && sd_ctx_set_progress_callback(ctx_, nullptr, nullptr, nullptr) != SD_STATUS_OK)
            LOG_WARN("could not clear job progress callback: %s", sd_get_last_error());
    }

    sd_status_t status() const { return status_; }

    JobProgressGuard(const JobProgressGuard&)            = delete;
    JobProgressGuard& operator=(const JobProgressGuard&) = delete;
};

const char* async_job_kind_name(AsyncJobKind kind) {
    switch (kind) {
        case AsyncJobKind::ImgGen:
            return "img_gen";
        case AsyncJobKind::VidGen:
            return "vid_gen";
        case AsyncJobKind::Dgl:
            return "dgl";
        case AsyncJobKind::DglDownload:
            return "dgl_download";
        default:
            return "img_gen";
    }
}

const char* async_job_status_name(AsyncJobStatus status) {
    switch (status) {
        case AsyncJobStatus::Queued:
            return "queued";
        case AsyncJobStatus::Generating:
            return "generating";
        case AsyncJobStatus::Completed:
            return "completed";
        case AsyncJobStatus::Failed:
            return "failed";
        case AsyncJobStatus::Cancelled:
            return "cancelled";
        default:
            return "failed";
    }
}

void purge_expired_jobs(AsyncJobManager& manager) {
    const int64_t now = unix_timestamp_now_ms();

    for (auto it = manager.expired_jobs.begin(); it != manager.expired_jobs.end();) {
        if (it->second <= now) {
            it = manager.expired_jobs.erase(it);
        } else {
            ++it;
        }
    }

    for (auto it = manager.jobs.begin(); it != manager.jobs.end();) {
        const auto& job = it->second;
        if (job->completed_at == 0) {
            ++it;
            continue;
        }

        int64_t ttl_seconds = job->status == AsyncJobStatus::Completed
                                  ? manager.completed_ttl_seconds
                                  : manager.failed_ttl_seconds;
        if (now - job->completed_at >= ttl_seconds * 1000) {
            manager.expired_jobs[job->id] = now + std::max<int64_t>(ttl_seconds, 60) * 1000;
            it                            = manager.jobs.erase(it);
        } else {
            ++it;
        }
    }
}

size_t count_pending_jobs(const AsyncJobManager& manager) {
    size_t pending = 0;
    for (const auto& entry : manager.jobs) {
        if (entry.second->status == AsyncJobStatus::Queued ||
            entry.second->status == AsyncJobStatus::Generating) {
            ++pending;
        }
    }
    return pending;
}

std::string make_async_job_id(AsyncJobManager& manager) {
    std::ostringstream oss;
    oss << "job_" << std::hex << unix_timestamp_now_ms() << "_" << std::setw(8)
        << std::setfill('0') << manager.next_id++;
    return oss.str();
}

bool cancel_queued_job(AsyncJobManager& manager, AsyncGenerationJob& job) {
    auto& queue  = job.kind == AsyncJobKind::DglDownload ? manager.download_queue : manager.queue;
    auto new_end = std::remove(queue.begin(), queue.end(), job.id);
    if (new_end == queue.end()) {
        return false;
    }

    queue.erase(new_end, queue.end());
    job.model.reset();
    job.request_body = nullptr;
    job.dgl_source.clear();
    job.dgl_inputs.clear();
    job.download_reservation.release();
    job.cancel_requested.store(true);
    job.status       = AsyncJobStatus::Cancelled;
    job.completed_at = unix_timestamp_now_ms();
    job.result_images_b64.clear();
    job.result_generation_info = nullptr;
    job.result_media_b64.clear();
    job.result_media_mime_type.clear();
    job.result_frame_count = 0;
    job.result_fps         = 0;
    job.error_code         = "cancelled";
    job.error_message      = "job cancelled by client";
    finish_job_progress(job);
    return true;
}

json make_async_job_json(const AsyncJobManager& manager, const AsyncGenerationJob& job) {
    json result;
    result["id"]               = job.id;
    result["kind"]             = async_job_kind_name(job.kind);
    result["status"]           = async_job_status_name(job.status);
    result["cancel_requested"] = job.cancel_requested.load();
    result["created"]          = job.created_at;
    result["started"]          = job.started_at == 0 ? json(nullptr) : json(job.started_at);
    result["completed"]        = job.completed_at == 0 ? json(nullptr) : json(job.completed_at);
    result["queue_position"]   = 0;

    {
        std::lock_guard<std::mutex> lock(job.progress_mutex);
        const auto& progress = job.progress;
        const auto end       = progress.finished == std::chrono::steady_clock::time_point{}
                                   ? std::chrono::steady_clock::now()
                                   : progress.finished;
        result["progress"]   = {
            {"stage", progress.stage},
            {"detail", progress.detail},
            {"pass", progress.sample_pass},
            {"completed", progress.total > 0 || progress.unit == "bytes" ? json(progress.completed) : json(nullptr)},
            {"total", progress.total > 0 ? json(progress.total) : json(nullptr)},
            {"unit", progress.unit.empty() ? json(nullptr) : json(progress.unit)},
            {"rate", progress.unit == "bytes" && progress.rate > 0 && job.completed_at == 0 &&
                             std::chrono::steady_clock::now() - progress.rate_updated < std::chrono::seconds(3)
                         ? json(progress.rate)
                         : json(nullptr)},
            {"stage_elapsed_ms", std::chrono::duration_cast<std::chrono::milliseconds>(end - progress.stage_started).count()},
            {"elapsed_ms", job.started_at == 0 ? 0 : std::max<int64_t>(0, (job.completed_at == 0 ? unix_timestamp_now_ms() : job.completed_at) - job.started_at)},
        };
    }

    if (job.status == AsyncJobStatus::Queued) {
        size_t position   = 1;
        const auto& queue = job.kind == AsyncJobKind::DglDownload ? manager.download_queue : manager.queue;
        for (const auto& queued_id : queue) {
            if (queued_id == job.id) {
                result["queue_position"] = position;
                break;
            }
            ++position;
        }
    }

    if (job.status == AsyncJobStatus::Completed) {
        if (job.kind == AsyncJobKind::Dgl) {
            result["result"] = job.dgl_result_info;
        } else if (job.kind == AsyncJobKind::DglDownload) {
            result["result"] = {{"paths", job.download_paths}};
        } else if (job.kind == AsyncJobKind::VidGen) {
            result["result"] = {
                {"output_format", job.vid_gen.output_format},
                {"mime_type", job.result_media_mime_type},
                {"fps", job.result_fps},
                {"frame_count", job.result_frame_count},
                {"b64_json", job.result_media_b64},
                {"generation_info", job.result_generation_info},
            };
        } else {
            json images = json::array();
            for (size_t i = 0; i < job.result_images_b64.size(); ++i) {
                images.push_back({{"index", i}, {"b64_json", job.result_images_b64[i]}, {"generation_info", job.result_generation_info.at(i)}});
            }
            result["result"] = {
                {"output_format", job.img_gen.output_format},
                {"images", images},
            };
        }
        result["error"] = nullptr;
    } else if (job.status == AsyncJobStatus::Failed ||
               job.status == AsyncJobStatus::Cancelled) {
        result["result"] = nullptr;
        result["error"]  = {
            {"code",
             job.error_code.empty()
                 ? (job.status == AsyncJobStatus::Cancelled ? "cancelled" : "generation_failed")
                 : job.error_code},
            {"message", job.error_message},
        };
    } else {
        result["result"] = nullptr;
        result["error"]  = nullptr;
    }

    if (job.status == AsyncJobStatus::Generating) {
        std::lock_guard<std::mutex> lock(job.preview_mutex);
        if (!job.preview_b64.empty()) {
            result["preview"] = {
                {"pass", job.preview_pass},
                {"step", job.preview_step},
                {"total_steps", job.preview_total_steps},
                {"b64_json", job.preview_b64},
            };
        }
    }

    return result;
}

static bool prepare_native_job(ServerRuntime& runtime, AsyncGenerationJob& job, std::string& error_message) {
    if (job.cancel_requested.load())
        return false;
    const SDMode mode = job.kind == AsyncJobKind::VidGen ? VID_GEN : IMG_GEN;
    if (job.model) {
        auto model = std::move(job.model);
        // Decode against the selected model first, so a clip that fails leaves the current model in place.
        return decode_native_job_control_video(runtime, job, error_message, model->options.get()) &&
               set_current_model(runtime, std::move(*model), mode, error_message);
    }
    auto body = std::move(job.request_body);
    if (job.model_revision == runtime.models->revision)
        return true;
    // An earlier queued job can change the model and its defaults before this job starts.
    if (!runtime_supports_generation_mode(runtime, mode)) {
        error_message = unsupported_generation_mode_error(mode);
        return false;
    }
    try {
        return parse_native_job_request(body, runtime, job, error_message);
    } catch (const std::exception& error) {
        error_message = error.what();
        return false;
    }
}

bool execute_img_gen_job(ServerRuntime& runtime,
                         AsyncGenerationJob& job,
                         std::vector<std::string>& output_images,
                         json& output_info,
                         std::string& error_message) {
    output_info = json::array();
    SDImageVec results;

    {
        std::lock_guard<std::mutex> lock(*runtime.sd_ctx_mutex);
        if (!prepare_native_job(runtime, job, error_message)) {
            return false;
        }
        JobProgressGuard progress(runtime.sd_ctx, job);
        if (progress.status() != SD_STATUS_OK) {
            error_message = sd_get_last_error();
            return false;
        }
        JobCancellationMonitor cancellation(runtime.sd_ctx, job);
        if (!generate_server_images(runtime.sd_ctx, job.img_gen, results, error_message) || job.cancel_requested.load()) {
            return false;
        }
    }

    const int num_results = results.count();
    if (job.cancel_requested.load() || num_results <= 0) {
        error_message = "generate_image returned no results";
        return false;
    }

    EncodedImageFormat encoded_format = EncodedImageFormat::PNG;
    if (job.img_gen.output_format == "jpeg") {
        encoded_format = EncodedImageFormat::JPEG;
    } else if (job.img_gen.output_format == "webp") {
        encoded_format = EncodedImageFormat::WEBP;
    }

    update_job_progress(job, "encoding", "image", -1, 0, num_results, "images");
    for (int i = 0; i < num_results; ++i) {
        if (results[i].data == nullptr) {
            continue;
        }

        const std::string metadata = job.img_gen.gen_params.embed_image_metadata
                                         ? results.generation_info(i)
                                         : "";
        auto image_bytes           = encode_image_to_vector(encoded_format,
                                                            results[i].data,
                                                            results[i].width,
                                                            results[i].height,
                                                            results[i].channel,
                                                            metadata,
                                                            job.img_gen.output_compression);
        if (image_bytes.empty()) {
            continue;
        }
        output_images.push_back(base64_encode(image_bytes));
        output_info.push_back(results.generation_info(i));
        update_job_progress(job, "encoding", "image", -1, i + 1, num_results, "images");
    }

    if (output_images.empty()) {
        error_message = "generate_image returned empty encoded outputs";
        return false;
    }

    return true;
}

bool execute_vid_gen_job(ServerRuntime& runtime,
                         AsyncGenerationJob& job,
                         std::string& output_media_b64,
                         std::string& output_media_mime_type,
                         int& output_frame_count,
                         int& output_fps,
                         json& output_info,
                         std::string& error_message) {
    std::string str_params;

    SDImageVec results;
    int num_results          = 0;
    SDAudio* generated_audio = nullptr;

    {
        std::lock_guard<std::mutex> lock(*runtime.sd_ctx_mutex);
        if (!prepare_native_job(runtime, job, error_message)) {
            return false;
        }
        auto params = job.vid_gen.to_video_opt();
        JobProgressGuard progress(runtime.sd_ctx, job);
        if (progress.status() != SD_STATUS_OK) {
            error_message = sd_get_last_error();
            return false;
        }
        PromptImageCallbackGuard prompt_images(runtime.sd_ctx, job.vid_gen.gen_params);
        JobCancellationMonitor cancellation(runtime.sd_ctx, job);
        sd_result_t* generated = nullptr;
        if (generate_sd_video(runtime.sd_ctx, params, &generated)) {
            output_fps      = sd_result_get_fps(generated);
            generated_audio = retain_result_audio(generated);

            results.adopt_video(generated);
            output_info = results.generation_info(0);
            if (job.vid_gen.gen_params.embed_image_metadata)
                str_params = results.generation_info(0);
        } else {
            error_message = sd_get_last_error();
        }
    }

    num_results = results.count();
    if (job.cancel_requested.load() || num_results <= 0) {
        free_sd_audio(generated_audio);
        if (error_message.empty())
            error_message = "generate_video returned no results";
        return false;
    }

    update_job_progress(job, "encoding", "video");
    std::vector<uint8_t> video_bytes = create_video_from_sd_images_to_vector(job.vid_gen.output_format,
                                                                             results.data(),
                                                                             num_results,
                                                                             output_fps,
                                                                             job.vid_gen.output_compression,
                                                                             generated_audio,
                                                                             str_params,
                                                                             &output_media_mime_type,
                                                                             results.video_frames());
    free_sd_audio(generated_audio);
    if (video_bytes.empty()) {
        const auto* detail = sd_dgl_error();
        error_message      = detail && *detail ? detail : "failed to encode generated video container";
        return false;
    }

    output_media_b64   = base64_encode(video_bytes);
    output_frame_count = num_results;
    return true;
}

static int64_t dgl_image_frame_count(const sd_tensor_t* tensor) {
    if (!tensor || sd_tensor_type(tensor) != SD_TENSOR_U8)
        return 0;
    const auto rank = sd_tensor_rank(tensor);
    if (rank != 3 && rank != 4)
        return 0;
    const auto channels = sd_tensor_dim(tensor, 0);
    const auto width    = sd_tensor_dim(tensor, 1);
    const auto height   = sd_tensor_dim(tensor, 2);
    if (channels < 1 || channels > 4 || width <= 0 || height <= 0 ||
        sd_tensor_byte_size(tensor) == 0 || sd_tensor_byte_size(tensor) > std::numeric_limits<int>::max())
        return 0;
    return rank == 3 ? 1 : sd_tensor_dim(tensor, 3);
}

static json describe_dgl_media(const sd_dgl_result_t* result) {
    json media       = json::array();
    size_t remaining = 64 * 1024 * 1024;
    auto append      = [&](const sd_dgl_value_t* value, const std::string& name) {
        if (sd_dgl_value_kind(value) != SD_DGL_VALUE_DICT)
            return;
        const auto* data = sd_dgl_value_field(value, "data");
        const auto* mime = sd_dgl_value_field(value, "mime_type");
        if (sd_dgl_value_kind(data) != SD_DGL_VALUE_BYTES || sd_dgl_value_kind(mime) != SD_DGL_VALUE_STRING)
            return;
        const char* mime_text = nullptr;
        size_t mime_size      = 0;
        const void* bytes     = nullptr;
        size_t size           = 0;
        if (sd_dgl_value_get_string(mime, &mime_text, &mime_size) != SD_STATUS_OK ||
            sd_dgl_value_get_bytes(data, &bytes, &size) != SD_STATUS_OK)
            throw std::runtime_error(sd_get_last_error());
        const std::string mime_type(mime_text, mime_size);
        if (mime_type != "image/png" && mime_type != "image/jpeg" && mime_type != "image/webp" &&
            mime_type != "video/webm" && mime_type != "video/x-msvideo" && mime_type != "video/mp4" &&
            mime_type != "audio/wav" && mime_type != "audio/flac" && mime_type != "audio/mpeg" && mime_type != "audio/mp4")
            return;
        json item = {{"name", name}, {"mime_type", mime_type}};
        if (size > remaining) {
            item["error"] = {{"code", "inline_too_large"}, {"message", "DGL media exceeds the 64 MiB inline result budget; use media::save"}};
        } else {
            item["b64_json"] = base64_encode(bytes, size);
            remaining -= size;
            if (mime_type.compare(0, 6, "audio/") != 0) {
                if (const char* report = sd_read_media_metadata(bytes, size, false)) {
                    auto dgl = json::parse(report).at("dgl");
                    if (dgl.at("status") == "found")
                        item["dgl"] = {{"source", dgl.at("source")}};
                } else {
                    LOG_DEBUG("cannot inspect DGL result media: %s", sd_get_last_error());
                }
            }
        }
        media.push_back(std::move(item));
    };
    const auto* root = sd_dgl_result_root(result);
    if (sd_dgl_value_kind(root) == SD_DGL_VALUE_DICT) {
        append(root, "result");
        if (media.empty())
            for (size_t i = 0; i < sd_dgl_value_count(root); ++i) {
                const auto* value = sd_dgl_value_at(root, i);
                if (const auto* name = sd_dgl_value_name(value))
                    append(value, name);
            }
    }
    return media;
}

static json describe_dgl_result(const sd_dgl_result_t* result) {
    const std::string type = sd_dgl_result_type(result);
    const auto* root       = sd_dgl_result_root(result);
    std::unordered_set<std::string_view> strings;
    if (type == "string") {
        strings.emplace("result");
    } else if (type == "dict") {
        for (size_t i = 0; i < sd_dgl_value_count(root); ++i) {
            const auto* field = sd_dgl_value_at(root, i);
            if (sd_dgl_value_kind(field) == SD_DGL_VALUE_STRING) {
                if (const auto* name = sd_dgl_value_name(field))
                    strings.emplace(name);
            }
        }
    }
    json outputs = json::array();
    for (size_t i = 0; i < sd_dgl_result_count(result); ++i) {
        const auto* name   = sd_dgl_result_name(result, i);
        const auto* tensor = sd_dgl_result_tensor(result, name);
        const auto dtype   = sd_tensor_type(tensor);
        const auto bytes   = sd_tensor_byte_size(tensor);
        std::vector<int64_t> shape;
        for (size_t axis = 0; axis < sd_tensor_rank(tensor); ++axis)
            shape.push_back(sd_tensor_dim(tensor, axis));
        json output      = {{"name", name}, {"dtype", dtype}, {"shape", shape}, {"bytes", bytes}, {"frames", dgl_image_frame_count(tensor)}};
        const auto* data = sd_tensor_data(tensor);
        if (strings.count(name)) {
            output["value"] = bytes ? std::string(static_cast<const char*>(data), bytes) : "";
        } else if (shape.empty() && bytes != 0) {
            switch (dtype) {
                case SD_TENSOR_U8:
                    output["value"] = *static_cast<const uint8_t*>(data);
                    break;
                case SD_TENSOR_I32:
                    output["value"] = *static_cast<const int32_t*>(data);
                    break;
                case SD_TENSOR_I64:
                    output["value"] = std::to_string(*static_cast<const int64_t*>(data));
                    break;
                case SD_TENSOR_F32:
                    output["value"] = *static_cast<const float*>(data);
                    break;
                case SD_TENSOR_F64:
                    output["value"] = *static_cast<const double*>(data);
                    break;
            }
        }
        outputs.push_back(std::move(output));
    }
    return {{"type", type}, {"outputs", std::move(outputs)}, {"media", describe_dgl_media(result)}};
}

namespace {
    namespace fs = std::filesystem;

    bool has_resolved_model_parent(const fs::path& path) {
        std::error_code error;
        for (auto part = path; !part.empty(); part = part.parent_path()) {
            const auto status = fs::symlink_status(part, error);
            if (status.type() != fs::file_type::not_found) {
                if (error || !fs::is_directory(status))
                    return false;
                // A dangling link or junction must not be treated as a missing dependency.
                const auto canonical = fs::canonical(part, error);
                return !error && model_path_key(canonical) == model_path_key(part);
            }
            if (part == part.root_path())
                break;
        }
        return false;
    }

    bool allowed_dgl_path(const char* path, sd_dgl_file_access_t access, void* userdata) try {
        const auto& policy = *static_cast<const ServerFileAccess*>(userdata);
        std::error_code error;
        const auto file = fs::u8path(path);
        if (file.empty())
            return false;
#ifdef _WIN32
        if (file.native().compare(0, 4, L"\\\\?\\") == 0 || file.native().compare(0, 4, L"\\\\.\\") == 0)
            return false;
        for (const auto& part : file.relative_path()) {
            const auto name = part.native();
            if (name.empty() || name == L"." || name == L"..")
                continue;
            if (name.back() == L'.' || name.back() == L' ' || name.find(L':') != std::wstring::npos)
                return false;
            auto device = name.substr(0, name.find(L'.'));
            while (!device.empty() && device.back() == L' ')
                device.pop_back();
            std::transform(device.begin(), device.end(), device.begin(), [](wchar_t ch) { return std::towupper(ch); });
            if (device == L"CON" || device == L"PRN" || device == L"AUX" || device == L"NUL" ||
                device == L"CONIN$" || device == L"CONOUT$" ||
                (device.size() == 4 && (device.compare(0, 3, L"COM") == 0 || device.compare(0, 3, L"LPT") == 0) &&
                 std::wstring_view(L"123456789\u00b9\u00b2\u00b3").find(device.back()) != std::wstring_view::npos))
                return false;
        }
#endif
        const auto absolute = fs::absolute(file, error);
        if (error)
            return false;
        const auto resolved = fs::weakly_canonical(absolute, error);
        if (error)
            return false;
        if (access == SD_DGL_FILE_WRITE) {
            if (!model_path_inside(policy.output, resolved))
                return false;
            for (auto part = absolute; part != part.root_path(); part = part.parent_path()) {
                const auto status = fs::symlink_status(part, error);
                if (fs::is_symlink(status) || (error && status.type() != fs::file_type::not_found))
                    return false;
                error.clear();
            }
            const auto status = fs::symlink_status(resolved, error);
            if (status.type() != fs::file_type::not_found) {
                return !error && fs::is_regular_file(status) && fs::hard_link_count(resolved, error) == 1 && !error;
            }
            error.clear();
            fs::create_directories(resolved.parent_path(), error);
            return !error;
        }
        const auto status   = fs::status(resolved, error);
        const bool readable = !error && (fs::is_regular_file(status) || fs::is_directory(status));
        if (access == SD_DGL_FILE_READ)
            return readable;
        if (!readable && status.type() != fs::file_type::not_found)
            return false;

        const auto key     = model_path_key(resolved);
        const bool allowed = policy.configured_files.count(key) ||
                             std::any_of(policy.model_bundles.begin(), policy.model_bundles.end(), [&](const fs::path& root) {
                                 return model_path_inside(root, resolved);
                             }) ||
                             std::any_of(policy.models.begin(), policy.models.end(), [&](const ModelRoot& root) {
                                 return model_path_key(root.path) == key || model_path_inside(root.path, resolved);
                             });
        return allowed && (readable || has_resolved_model_parent(resolved));
    } catch (const std::exception&) {
        return false;
    }
}

void configure_server_file_access(ServerModels& models, const SDSvrParams& params, const SDContextParams& config) {
    auto& policy = models.file_access;
    fs::path output_root =
        params.output_dir.empty()
            ? fs::weakly_canonical(fs::current_path()) / "output"
            : fs::weakly_canonical(fs::absolute(fs::u8path(params.output_dir)));
    if (output_root.has_relative_path() && !output_root.has_filename())
        output_root = output_root.parent_path();
    policy = {get_model_roots(params), output_root, {}, {}};
    for (const auto* directory : {&config.lora_model_dir, &config.hires_upscalers_dir})
        if (!directory->empty())
            policy.models.push_back(make_model_root(fs::u8path(*directory), false));
    for (const auto& entry : config.embedding_map)
        policy.configured_files.insert(model_path_key(fs::weakly_canonical(fs::absolute(fs::u8path(entry.second)))));
    add_startup_model_sources(policy, config);
    std::vector<fs::path> roots;
    for (const auto& root : policy.models)
        roots.push_back(root.path);
    // Explicitly configured model files may sit outside the model directories, which is fine when present.
    models.dgl_model_sources.emplace(params.download, std::move(roots), [&policy](const fs::path& path) {
        return policy.configured_files.count(model_path_key(path)) > 0 ||
               std::any_of(policy.model_bundles.begin(), policy.model_bundles.end(), [&](const fs::path& root) {
                   return model_path_inside(root, path);
               });
    });
    models.dgl_auto_download = params.download.autodl.value_or(false);

    if (sd_ctx_set_file_access_callback(models.context.get(), allowed_dgl_path, &policy) != SD_STATUS_OK)
        throw std::runtime_error(sd_get_last_error());
}

std::vector<sd_dgl_input_t> dgl_input_bindings(const std::vector<DglJobInput>& inputs) {
    std::vector<sd_dgl_input_t> bindings;
    bindings.reserve(inputs.size());
    for (const auto& input : inputs) {
        sd_dgl_input_t binding{};
        binding.name = input.name.c_str();
        if (const auto* text = std::get_if<std::string>(&input.value)) {
            binding.kind         = SD_DGL_INPUT_STRING;
            binding.value.string = text->c_str();
        } else {
            const auto& bytes   = std::get<std::vector<uint8_t>>(input.value);
            binding.kind        = SD_DGL_INPUT_BYTES;
            binding.value.bytes = {bytes.data(), bytes.size()};
        }
        bindings.push_back(binding);
    }
    return bindings;
}

// Downloads add files to the model directories, so update the catalog that model pickers use.
static void refresh_catalog_after_download(ServerRuntime& runtime) {
    try {
        refresh_model_catalog(runtime);
    } catch (const std::exception& error) {
        LOG_WARN("model catalog refresh after download failed: %s", error.what());
    }
}

static sd_status_t execute_dgl_job(ServerRuntime& runtime,
                                   AsyncGenerationJob& job,
                                   json& result_info,
                                   std::string& error_message) {
    try {
        auto source                 = std::move(job.dgl_source);
        auto inputs                 = std::move(job.dgl_inputs);
        sd_dgl_result_t* raw_result = nullptr;
        if (job.cancel_requested.load())
            return SD_STATUS_CANCELLED;
        if (job.dgl_allow_download && runtime.models->dgl_auto_download) {
            sd::download::Events events;
            events.cancelled = [&job] { return job.cancel_requested.load(); };
            events.log       = [](const std::string& message) { LOG_INFO("%s", message.c_str()); };
            bool transferred = false;
            events.progress  = [&transferred, report = download_progress(job)](const sd::download::Progress& progress) {
                transferred = true;
                report(progress);
            };
            const bool prepared = runtime.models->dgl_model_sources->prepare(source, events);
            job.download_reservation.release();
            if (transferred)
                refresh_catalog_after_download(runtime);
            if (!prepared)
                return SD_STATUS_CANCELLED;
        }
        const auto bindings = dgl_input_bindings(inputs);
        {
            std::lock_guard<std::mutex> lock(*runtime.sd_ctx_mutex);
            if (job.cancel_requested.load())
                return SD_STATUS_CANCELLED;
            auto* ctx = sd_ctx_get_dgl_ctx(runtime.sd_ctx);
            JobProgressGuard progress(runtime.sd_ctx, job);
            if (progress.status() != SD_STATUS_OK) {
                error_message = sd_get_last_error();
                return progress.status();
            }
            JobCancellationMonitor cancellation(job, [ctx]() {
                sd_dgl_ctx_cancel(ctx);
            });
            update_job_progress(job, "executing", "dgl");
            const auto status = sd_dgl_run(ctx, source.c_str(), bindings.data(), bindings.size(), &raw_result);
            if (status != SD_STATUS_OK) {
                error_message = sd_dgl_error();
                return status;
            }
        }
        std::unique_ptr<sd_dgl_result_t, decltype(&sd_dgl_result_free)> result(raw_result, sd_dgl_result_free);
        inputs.clear();
        result_info = describe_dgl_result(result.get());
        return SD_STATUS_OK;
    } catch (const std::exception& error) {
        error_message = error.what();
        return SD_STATUS_GENERATION_FAILED;
    }
}

void AsyncJobManager::record_context_job_completion(const SDSvrParams& params) {
    const auto now = std::chrono::steady_clock::now();
    if (params.weight_residency_ttl >= 0)
        residency_deadline = now + std::chrono::seconds(params.weight_residency_ttl);
}

static void wait_for_job(ServerRuntime& runtime, std::unique_lock<std::mutex>& lock) {
    auto& manager       = *runtime.async_job_manager;
    using Clock         = std::chrono::steady_clock;
    const auto disabled = Clock::time_point::max();
    while (!manager.stop && manager.queue.empty()) {
        const auto deadline = manager.residency_deadline;
        if (deadline == disabled || manager.synchronous_jobs != 0) {
            manager.cv.wait(lock);
            continue;
        }
        const auto now = Clock::now();
        if (now < deadline) {
            manager.cv.wait_until(lock, deadline);
            continue;
        }

        // Keep job admission serialized with the idle check and the DGL release.
        auto* ctx         = sd_ctx_get_dgl_ctx(runtime.sd_ctx);
        const auto status = sd_dgl_ctx_unload_models(ctx);
        if (status == SD_STATUS_BUSY) {
            manager.cv.wait_for(lock, std::chrono::milliseconds(100));
            continue;
        }
        if (status != SD_STATUS_OK)
            LOG_WARN("idle weight release failed: %s", sd_dgl_error());
        manager.residency_deadline = disabled;
    }
}

void async_job_worker(ServerRuntime& runtime) {
    AsyncJobManager& manager = *runtime.async_job_manager;

    while (true) {
        std::shared_ptr<AsyncGenerationJob> job;
        {
            std::unique_lock<std::mutex> lock(manager.mutex);
            wait_for_job(runtime, lock);

            if (manager.stop && manager.queue.empty()) {
                break;
            }

            purge_expired_jobs(manager);
            if (manager.queue.empty()) {
                continue;
            }

            const std::string job_id = manager.queue.front();
            manager.queue.pop_front();

            auto it = manager.jobs.find(job_id);
            if (it == manager.jobs.end()) {
                continue;
            }

            job             = it->second;
            job->status     = AsyncJobStatus::Generating;
            job->started_at = unix_timestamp_now_ms();
            update_job_progress(*job, "waiting");
        }

        std::vector<std::string> output_images;
        json output_info;
        std::string output_media_b64;
        std::string output_media_mime_type;
        int output_frame_count = 0;
        int output_fps         = 0;
        json dgl_result_info;
        std::string error_message;
        const char* error_code = "generation_failed";
        bool ok                = false;

        if (job->kind == AsyncJobKind::ImgGen) {
            ok = execute_img_gen_job(runtime, *job, output_images, output_info, error_message);
        } else if (job->kind == AsyncJobKind::VidGen) {
            ok = execute_vid_gen_job(runtime,
                                     *job,
                                     output_media_b64,
                                     output_media_mime_type,
                                     output_frame_count,
                                     output_fps,
                                     output_info,
                                     error_message);
        } else if (job->kind == AsyncJobKind::Dgl) {
            const auto status = execute_dgl_job(runtime, *job, dgl_result_info, error_message);
            ok                = status == SD_STATUS_OK;
            if (status == SD_STATUS_OUT_OF_MEMORY) {
                error_code = "out_of_memory";
            }
        } else {
            error_message = "unsupported job kind";
        }

        {
            std::lock_guard<std::mutex> lock(manager.mutex);
            manager.record_context_job_completion(*runtime.svr_params);
            auto it = manager.jobs.find(job->id);
            if (it == manager.jobs.end()) {
                continue;
            }

            job->completed_at = unix_timestamp_now_ms();
            job->download_reservation.release();
            finish_job_progress(*job);
            if (job->cancel_requested.load()) {
                job->status        = AsyncJobStatus::Cancelled;
                job->error_code    = "cancelled";
                job->error_message = "job cancelled by client";
            } else if (ok) {
                job->status                 = AsyncJobStatus::Completed;
                job->result_images_b64      = std::move(output_images);
                job->result_generation_info = std::move(output_info);
                job->result_media_b64       = std::move(output_media_b64);
                job->result_media_mime_type = std::move(output_media_mime_type);
                job->result_frame_count     = output_frame_count;
                job->result_fps             = output_fps;
                job->dgl_result_info        = std::move(dgl_result_info);
                job->error_code.clear();
                job->error_message.clear();
            } else {
                job->status        = AsyncJobStatus::Failed;
                job->error_code    = error_code;
                job->error_message = error_message.empty() ? "unknown generation error" : error_message;
                job->result_images_b64.clear();
                job->result_generation_info = nullptr;
                job->result_media_b64.clear();
                job->result_media_mime_type.clear();
                job->result_frame_count = 0;
                job->result_fps         = 0;
            }

            purge_expired_jobs(manager);
        }
    }
}

static bool execute_download_job(ServerRuntime& runtime, AsyncGenerationJob& job, std::string& error_message) {
    try {
        sd::download::Events events;
        events.cancelled = [&job] { return job.cancel_requested.load(); };
        events.log       = [](const std::string& message) { LOG_INFO("%s", message.c_str()); };
        events.progress  = download_progress(job);
        update_job_progress(job, "downloading", "", 0, 0, 0, "bytes");
        const bool prepared = runtime.models->dgl_model_sources->prepare(job.dgl_source, events, job.download_paths);
        refresh_catalog_after_download(runtime);
        return prepared;
    } catch (const std::exception& error) {
        refresh_catalog_after_download(runtime);
        error_message = error.what();
        return false;
    }
}

void download_job_worker(ServerRuntime& runtime) {
    AsyncJobManager& manager = *runtime.async_job_manager;
    while (true) {
        std::shared_ptr<AsyncGenerationJob> job;
        {
            std::unique_lock<std::mutex> lock(manager.mutex);
            manager.download_cv.wait(lock, [&] { return manager.stop || !manager.download_queue.empty(); });
            if (manager.stop)
                break;
            const auto job_id = manager.download_queue.front();
            manager.download_queue.pop_front();
            auto it = manager.jobs.find(job_id);
            if (it == manager.jobs.end())
                continue;
            job             = it->second;
            job->status     = AsyncJobStatus::Generating;
            job->started_at = unix_timestamp_now_ms();
        }

        std::string error_message;
        const bool ok = execute_download_job(runtime, *job, error_message);

        std::lock_guard<std::mutex> lock(manager.mutex);
        job->dgl_source.clear();
        job->download_reservation.release();
        job->completed_at = unix_timestamp_now_ms();
        finish_job_progress(*job);
        if (job->cancel_requested.load()) {
            job->status        = AsyncJobStatus::Cancelled;
            job->error_code    = "cancelled";
            job->error_message = "job cancelled by client";
        } else if (ok) {
            job->status = AsyncJobStatus::Completed;
        } else {
            job->status        = AsyncJobStatus::Failed;
            job->error_code    = "download_failed";
            job->error_message = error_message.empty() ? "download failed" : error_message;
        }
        purge_expired_jobs(manager);
    }
}

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>


#include "model_catalog.h"

enum class AsyncJobKind {
    ImgGen,
    VidGen,
    Dgl,
    DglDownload,
};

enum class AsyncJobStatus {
    Queued,
    Generating,
    Completed,
    Failed,
    Cancelled,
};

const char* async_job_kind_name(AsyncJobKind kind);
const char* async_job_status_name(AsyncJobStatus status);

struct AsyncJobProgress {
    std::string stage = "queued";
    std::string detail;
    std::string unit;
    int sample_pass                                     = 0;
    int64_t completed                                   = 0;
    int64_t total                                       = 0;
    std::chrono::steady_clock::time_point stage_started = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point finished{};
    // Transfer rate in bytes per second while downloading.
    double rate = 0;
    std::chrono::steady_clock::time_point rate_updated{};
};

struct DglJobInput {
    std::string name;
    std::variant<std::string, std::vector<uint8_t>> value;
};

std::vector<sd_dgl_input_t> dgl_input_bindings(const std::vector<DglJobInput>& inputs);

struct AsyncGenerationJob {
    std::string id;
    AsyncJobKind kind     = AsyncJobKind::ImgGen;
    AsyncJobStatus status = AsyncJobStatus::Queued;
    std::atomic<bool> cancel_requested{false};
    int64_t created_at   = unix_timestamp_now_ms();
    int64_t started_at   = 0;
    int64_t completed_at = 0;
    std::unique_ptr<ServerModelSelection> model;
    json request_body;
    uint64_t model_revision = 0;
    ImgGenJobRequest img_gen;
    VidGenJobRequest vid_gen;
    std::string dgl_source;
    std::vector<DglJobInput> dgl_inputs;
    bool dgl_allow_download      = false;
    std::string dgl_preview_mode = "none";
    int dgl_preview_interval     = 1;
    json dgl_result_info;
    std::vector<std::string> download_paths;
    std::string download_key;
    // Held from submission until the job no longer needs its downloads.
    DGLModelSources::Reservation download_reservation;
    std::vector<std::string> result_images_b64;
    json result_generation_info;
    std::string result_media_b64;
    std::string result_media_mime_type;
    int result_frame_count = 0;
    int result_fps         = 0;
    std::string error_code;
    std::string error_message;
    mutable std::mutex progress_mutex;
    AsyncJobProgress progress;
    mutable std::mutex preview_mutex;
    std::string preview_b64;
    int preview_pass          = 0;
    int preview_step          = 0;
    int preview_total_steps   = 0;
};

struct AsyncJobManager {
    std::mutex mutex;
    std::condition_variable cv;
    std::unordered_map<std::string, std::shared_ptr<AsyncGenerationJob>> jobs;
    std::unordered_map<std::string, int64_t> expired_jobs;
    std::deque<std::string> queue;
    // Downloads run on their own worker so they never hold the generation context.
    std::deque<std::string> download_queue;
    std::condition_variable download_cv;
    uint64_t next_id              = 0;
    bool stop                     = false;
    size_t max_pending_jobs       = 64;
    int64_t completed_ttl_seconds = 600;
    int64_t failed_ttl_seconds    = 600;

    size_t synchronous_jobs = 0;
    std::chrono::steady_clock::time_point residency_deadline = std::chrono::steady_clock::time_point::max();

    void record_context_job_completion(const SDSvrParams& params);
};

void purge_expired_jobs(AsyncJobManager& manager);
size_t count_pending_jobs(const AsyncJobManager& manager);
std::string make_async_job_id(AsyncJobManager& manager);
bool cancel_queued_job(AsyncJobManager& manager, AsyncGenerationJob& job);
json make_async_job_json(const AsyncJobManager& manager, const AsyncGenerationJob& job);
bool parse_native_job_request(const json& body, ServerRuntime& runtime, AsyncGenerationJob& job, std::string& error_message);
bool decode_native_job_control_video(ServerRuntime& runtime,
                                     AsyncGenerationJob& job,
                                     std::string& error_message,
                                     const sd_ctx_opt_t* model_options = nullptr);
bool execute_img_gen_job(ServerRuntime& runtime,
                         AsyncGenerationJob& job,
                         std::vector<std::string>& output_images,
                         json& output_info,
                         std::string& error_message);
bool execute_vid_gen_job(ServerRuntime& runtime,
                         AsyncGenerationJob& job,
                         std::string& output_media_b64,
                         std::string& output_media_mime_type,
                         int& output_frame_count,
                         int& output_fps,
                         json& output_info,
                         std::string& error_message);
void async_job_worker(ServerRuntime& runtime);
void download_job_worker(ServerRuntime& runtime);

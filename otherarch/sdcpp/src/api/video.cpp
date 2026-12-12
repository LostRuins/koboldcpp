#include "api.h"

#include "dgl/ops/ffmpeg.h"
#include "dgl/ops/media_input.h"

sd_status_t sd_video_decode(const void* data,
                            size_t size,
                            int fps,
                            size_t max_frames,
                            sd_tensor_t** frames_out,
                            sd_tensor_t** samples_out,
                            uint32_t* sample_rate_out) {
    if (frames_out)
        *frames_out = nullptr;
    if (samples_out)
        *samples_out = nullptr;
    if (sample_rate_out)
        *sample_rate_out = 0;
    return sd::api::call([&] {
        if (!data || !size || !frames_out || fps < 0 || fps > 1000000)
            return sd::api::error(SD_STATUS_INVALID_ARGUMENT, nullptr, "data, size and frames_out are required, and fps must be 0 to 1000000");
        if (size > sd::dgl::ops::media_decode_limit)
            return sd::api::error(SD_STATUS_INVALID_ARGUMENT, nullptr, "video data exceeds 256 MiB");
        const auto* bytes = static_cast<const uint8_t*>(data);
        const std::vector<uint8_t> buffer(bytes, bytes + size);
        sd::dgl::ops::MediaInput input(buffer);
        auto video = sd::dgl::ops::decode_video_with_fallback(input, max_frames, fps, 1, samples_out != nullptr);
        if (samples_out && video.audio.samples) {
            *samples_out = sd_tensor_retain(video.audio.samples.get());
            if (sample_rate_out)
                *sample_rate_out = uint32_t(video.audio.sample_rate);
        }
        *frames_out = sd_tensor_retain(video.frames.get());
        return SD_STATUS_OK;
    });
}

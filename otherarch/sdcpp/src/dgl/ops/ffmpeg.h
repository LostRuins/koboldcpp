#ifndef __SD_DGL_OPS_FFMPEG_H__
#define __SD_DGL_OPS_FFMPEG_H__

#include "dgl/ops/media_input.h"
#include "dgl/ops/video.h"

namespace sd::dgl::ops {
    AudioReadResult decode_audio(MediaInput& input);
    VideoReadResult decode_video_with_fallback(MediaInput& input, size_t max_frames, int64_t fps_num, int64_t fps_den, bool include_audio);
    std::vector<uint8_t> encode_audio(const AudioReadResult& audio, const std::string& format, bool pcm16);
    std::vector<uint8_t> encode_video_with_ffmpeg(const sd_tensor_t& frames, const VideoSaveOptions& options, const std::string& format, const std::filesystem::path* path = nullptr);
}

#endif  // __SD_DGL_OPS_FFMPEG_H__

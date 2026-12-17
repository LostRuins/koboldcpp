#ifndef __SD_DGL_OPS_AUDIO_H__
#define __SD_DGL_OPS_AUDIO_H__

#include "core/media.h"
#include "dgl/tensor.h"

namespace sd::dgl::ops {
    constexpr size_t wav_container_overhead = 64 * 1024;
    class MediaInput;
    struct AudioReadResult {
        std::shared_ptr<sd_tensor_t> samples;
        int64_t sample_rate = 0;
    };

    sd::Audio audio_view(const sd_tensor_t& samples, int64_t sample_rate);
    AudioReadResult copy_audio(const sd::Audio& audio);
    AudioReadResult decode_wav(MediaInput& input, bool streaming = false);
    int pcm_format_tag(const uint8_t* format, size_t size);
    std::vector<uint8_t> encode_wav(const sd_tensor_t& samples, int64_t sample_rate, bool pcm16);
    AudioReadResult decode_pcm_audio(const uint8_t* data, size_t bytes, int encoding, int bits, int channels, int64_t rate);
    std::vector<uint8_t> encode_pcm_audio(const sd::Audio& audio, bool pcm16, uint64_t first, uint64_t count);
}

#endif

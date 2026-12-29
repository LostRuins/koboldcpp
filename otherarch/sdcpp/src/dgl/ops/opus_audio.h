#ifndef __SD_DGL_OPS_OPUS_AUDIO_H__
#define __SD_DGL_OPS_OPUS_AUDIO_H__

#ifdef SD_USE_OPUS

#include <cstdint>
#include <memory>
#include <vector>

#include "core/media.h"
#include "runtime/audio_processing.h"

struct OpusEncoder;
struct OpusDecoder;

namespace sd::dgl::ops {
    constexpr int opus_sample_rate = 48000;

    struct OpusPacket {
        std::vector<uint8_t> data;
        uint64_t timestamp_ns      = 0;
        int64_t discard_padding_ns = 0;
    };

    class OpusTrackEncoder {
        std::unique_ptr<OpusEncoder, void (*)(OpusEncoder*)> encoder_;
        sd::audio::AudioResampler resampler_;
        std::vector<float> buffer_;
        std::vector<uint8_t> header_;
        uint64_t codec_delay_ns_;
        uint64_t total_;
        uint64_t position_ = 0;
        OpusPacket packet_;

    public:
        explicit OpusTrackEncoder(const sd::Audio& audio);
        const auto& header() const { return header_; }
        uint64_t codec_delay_ns() const { return codec_delay_ns_; }
        // The packet buffer is reused by the next call.
        const OpusPacket* next_packet(uint64_t until_ns);
    };

    class OpusTrackDecoder {
        std::unique_ptr<OpusDecoder, void (*)(OpusDecoder*)> decoder_;
        std::vector<float> buffer_;
        int channels_      = 0;
        size_t skip_       = 0;
        uint64_t position_ = 0;
        int64_t timecode_scale_;

    public:
        OpusTrackDecoder(const uint8_t* header, size_t size, uint64_t codec_delay_ns, int64_t timecode_scale);
        int channels() const { return channels_; }
        // Appends interleaved 48 kHz samples after removing the pre-skip and end padding.
        void decode(const std::vector<uint8_t>& packet, int64_t timestamp_ns, int64_t discard_padding_ns, std::vector<float>& output);
    };
}

#endif

#endif  // __SD_DGL_OPS_OPUS_AUDIO_H__

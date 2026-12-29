#include "dgl/ops/opus_audio.h"

#ifdef SD_USE_OPUS

#include <opus.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "dgl/ops/media_input.h"
#include "dgl/run_events.h"

namespace sd::dgl::ops {
    static constexpr char opus_magic[]         = {'O', 'p', 'u', 's', 'H', 'e', 'a', 'd'};
    static constexpr size_t opus_header_size   = 19;
    static constexpr int opus_packet_samples   = opus_sample_rate / 50;
    static constexpr int opus_max_samples      = opus_sample_rate * 120 / 1000;
    static constexpr size_t opus_max_frame     = 1275;
    static constexpr uint64_t nanos_per_second = 1000000000;

    static uint64_t opus_time_ns(uint64_t samples) {
        return samples / opus_sample_rate * nanos_per_second + samples % opus_sample_rate * nanos_per_second / opus_sample_rate;
    }

    static void check_opus(int status, const char* action) {
        if (status < 0)
            throw std::runtime_error(std::string("cannot ") + action + ": " + opus_strerror(status));
    }

    OpusTrackEncoder::OpusTrackEncoder(const sd::Audio& audio)
        : encoder_(nullptr, opus_encoder_destroy),
          resampler_(audio.data, audio.sample_count, audio.channels, audio.sample_rate, opus_sample_rate) {
        if (audio.channels > 2)
            throw UnsupportedMedia("Opus audio with more than two channels requires FFmpeg");
        int status         = OPUS_OK;
        const int channels = int(audio.channels);
        encoder_.reset(opus_encoder_create(opus_sample_rate, channels, OPUS_APPLICATION_AUDIO, &status));
        check_opus(status, "create Opus encoder");
        opus_int32 pre_skip = 0;
        check_opus(opus_encoder_ctl(encoder_.get(), OPUS_GET_LOOKAHEAD(&pre_skip)), "query Opus encoder delay");

        total_ = resampler_.output_count() + uint64_t(pre_skip);
        buffer_.resize(size_t(opus_packet_samples) * channels);
        codec_delay_ns_ = opus_time_ns(uint64_t(pre_skip));
        header_.assign(opus_magic, opus_magic + sizeof(opus_magic));
        const uint32_t rate = audio.sample_rate;
        header_.insert(header_.end(), {1, uint8_t(channels), uint8_t(pre_skip), uint8_t(pre_skip >> 8),
                                       uint8_t(rate), uint8_t(rate >> 8), uint8_t(rate >> 16), uint8_t(rate >> 24),
                                       0, 0, 0});
    }

    const OpusPacket* OpusTrackEncoder::next_packet(uint64_t until_ns) {
        if (position_ >= total_ || opus_time_ns(position_) > until_ns)
            return nullptr;
        check_run_cancelled();
        resampler_.read(position_, opus_packet_samples, buffer_.data());
        packet_.data.resize(opus_max_frame + 1);
        const auto size = opus_encode_float(encoder_.get(), buffer_.data(), opus_packet_samples, packet_.data.data(), opus_int32(packet_.data.size()));
        check_opus(size, "encode Opus audio");
        packet_.data.resize(size);
        packet_.timestamp_ns = opus_time_ns(position_);
        position_ += opus_packet_samples;
        if (position_ > total_)
            packet_.discard_padding_ns = int64_t(opus_time_ns(position_ - total_));
        return &packet_;
    }

    OpusTrackDecoder::OpusTrackDecoder(const uint8_t* header, size_t size, uint64_t codec_delay_ns, int64_t timecode_scale)
        : decoder_(nullptr, opus_decoder_destroy), timecode_scale_(timecode_scale) {
        if (!header || size < opus_header_size || std::memcmp(header, opus_magic, sizeof(opus_magic)))
            throw std::runtime_error("invalid WebM Opus header");
        channels_ = header[9];
        if ((header[8] & 0xf0) || header[18] != 0)
            throw UnsupportedMedia("built-in Opus decoding supports mono and stereo audio only");
        if (channels_ < 1 || channels_ > 2)
            throw std::runtime_error("invalid WebM Opus channel count");
        skip_ = size_t(header[10]) | (size_t(header[11]) << 8);
        // Raw block timestamps include CodecDelay, which must cancel the Opus pre-skip.
        const auto delay      = opus_time_ns(skip_);
        const auto difference = codec_delay_ns > delay ? codec_delay_ns - delay : delay - codec_delay_ns;
        if (difference > opus_time_ns(1))
            throw UnsupportedMedia("WebM codec delay differs from Opus pre-skip");
        const auto gain = int16_t(uint16_t(header[16]) | (uint16_t(header[17]) << 8));
        int status      = OPUS_OK;
        decoder_.reset(opus_decoder_create(opus_sample_rate, channels_, &status));
        check_opus(status, "create Opus decoder");
        check_opus(opus_decoder_ctl(decoder_.get(), OPUS_SET_GAIN(gain)), "set Opus gain");
        buffer_.resize(size_t(opus_max_samples) * channels_);
    }

    void OpusTrackDecoder::decode(const std::vector<uint8_t>& packet, int64_t timestamp_ns, int64_t discard_padding_ns, std::vector<float>& output) {
        const auto expected = int64_t(opus_time_ns(position_));
        const auto drift    = timestamp_ns > expected ? timestamp_ns - expected : expected - timestamp_ns;
        if ((!position_ && timestamp_ns != 0) || drift > timecode_scale_)
            throw UnsupportedMedia("built-in Opus decoding requires contiguous audio starting at time zero");
        const int decoded = opus_decode_float(decoder_.get(), packet.data(), opus_int32(packet.size()), buffer_.data(), opus_max_samples, 0);
        check_opus(decoded, "decode WebM Opus audio");
        if (discard_padding_ns < 0 || uint64_t(discard_padding_ns) > opus_time_ns(uint64_t(decoded)))
            throw UnsupportedMedia("unsupported WebM Opus discard padding");
        const auto padding = size_t((uint64_t(discard_padding_ns) * opus_sample_rate + nanos_per_second / 2) / nanos_per_second);
        const auto end     = size_t(decoded) - padding;
        position_ += end;
        const auto begin = std::min(skip_, end);
        skip_ -= std::min(skip_, size_t(decoded));
        output.insert(output.end(), buffer_.begin() + begin * channels_, buffer_.begin() + end * channels_);
    }
}

#endif

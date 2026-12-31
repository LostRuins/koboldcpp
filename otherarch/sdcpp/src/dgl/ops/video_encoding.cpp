#include "dgl/ops/media_encoding.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

#include "dgl/ops/image.h"
#include "dgl/ops/media_input.h"
#include "dgl/ops/opus_audio.h"
#include "dgl/ops/video_timing.h"
#include "dgl/run_events.h"

#ifdef SD_USE_WEBP
#include <webp/decode.h>
#include <webp/encode.h>
#include <webp/mux.h>
#endif

#ifdef SD_USE_WEBM
#include <mkvmuxer/mkvmuxer.h>
#endif

namespace sd::dgl::ops {
#ifdef SD_USE_WEBM
    namespace media_encoding_detail {
        class MemoryWebMWriter : public mkvmuxer::IMkvWriter {
            std::vector<uint8_t> bytes_;
            size_t position_ = 0;

        public:
            mkvmuxer::int32 Write(const void* data, mkvmuxer::uint32 size) override {
                if ((!data && size) || size > size_t(INT64_MAX) - position_)
                    return -1;
                const auto end = position_ + size;
                if (end > bytes_.size())
                    bytes_.resize(end);
                if (size)
                    std::memcpy(bytes_.data() + position_, data, size);
                position_ = end;
                return 0;
            }
            mkvmuxer::int64 Position() const override { return int64_t(position_); }
            mkvmuxer::int32 Position(mkvmuxer::int64 value) override {
                if (value < 0 || uint64_t(value) > bytes_.size())
                    return -1;
                position_ = size_t(value);
                return 0;
            }
            bool Seekable() const override { return true; }
            void ElementStartNotify(mkvmuxer::uint64, mkvmuxer::int64) override {}
            std::vector<uint8_t> take_bytes() { return std::move(bytes_); }
        };

        static std::vector<uint8_t> vp8_frame(const sd::Image& image, int quality) {
            uint8_t* data   = nullptr;
            const auto size = WebPEncodeRGB(image.data, image.width, image.height, image.width * 3, float(quality), &data);
            std::unique_ptr<uint8_t, decltype(&WebPFree)> encoded(data, WebPFree);
            if (!size)
                throw std::runtime_error("cannot encode WebM VP8 frame");
            for (size_t offset = 12; offset <= size && size - offset >= 8;) {
                const auto* chunk     = data + offset;
                const uint32_t length = uint32_t(chunk[4]) | (uint32_t(chunk[5]) << 8) | (uint32_t(chunk[6]) << 16) | (uint32_t(chunk[7]) << 24);
                if (length > size - offset - 8)
                    break;
                if (!std::memcmp(chunk, "VP8 ", 4))
                    return {chunk + 8, chunk + 8 + length};
                offset += 8 + size_t(length) + (length & 1);
            }
            throw std::runtime_error("WebP encoder did not produce a VP8 frame");
        }

    }
#endif

    std::vector<uint8_t> encode_webm(const sd_tensor_t& frames, const VideoSaveOptions& options) {
#ifndef SD_USE_WEBM
        throw UnsupportedMedia("video::encode WebM requires a build with SD_WEBM=ON");
#else
        using namespace media_encoding_detail;
#ifndef SD_USE_OPUS
        if (options.audio.samples && options.audio.samples->bytes)
            throw UnsupportedMedia("WebM audio encoding requires FFmpeg or a build with SD_OPUS=ON");
#endif
        validate_video_frames(frames);
        if (options.fps_num < 1 || options.fps_num > 1000000 || options.fps_den < 1 || options.fps_den > 1000000)
            throw std::runtime_error("WebM frame rate numerator and denominator must be in [1,1000000]");
#ifdef SD_USE_OPUS
        const auto audio = video_audio_view(options, size_t(frames.shape()[3]));
#endif
        MemoryWebMWriter writer;
        mkvmuxer::Segment segment;
        if (!segment.Init(&writer))
            throw std::runtime_error("cannot initialize WebM output");
        segment.set_mode(mkvmuxer::Segment::kFile);
        segment.OutputCues(true);
        segment.GetSegmentInfo()->set_timecode_scale(1000);
        segment.GetSegmentInfo()->set_writing_app("stable-diffusion.cpp");
        segment.GetSegmentInfo()->set_muxing_app("stable-diffusion.cpp");
        const auto first = video_frame_view(frames, 0);
        const auto track = segment.AddVideoTrack(first.width, first.height, 0);
        auto* video      = static_cast<mkvmuxer::VideoTrack*>(segment.GetTrackByNumber(track));
        if (!track || !video || !segment.CuesTrack(track))
            throw std::runtime_error("cannot create WebM VP8 track");
        video->set_codec_id("V_VP8");
        // libwebp converts RGB with BT.601. Without a label, players may assume BT.709.
        mkvmuxer::Colour colour;
        colour.set_matrix_coefficients(mkvmuxer::Colour::kSmpte170MMc);
        colour.set_range(mkvmuxer::Colour::kBroadcastRange);
        colour.set_transfer_characteristics(mkvmuxer::Colour::kIec6196621);
        colour.set_primaries(mkvmuxer::Colour::kIturBt709P);
        if (!video->SetColour(colour))
            throw std::runtime_error("cannot set WebM video colors");
        video->set_frame_rate(double(options.fps_num) / options.fps_den);
        const VideoSampling clock{{options.fps_num, options.fps_den}, size_t(frames.shape()[3])};
        video->set_default_duration(uint64_t(clock.time_ns(1)));
#ifdef SD_USE_OPUS
        std::unique_ptr<OpusTrackEncoder> opus;
        uint64_t audio_track = 0;
        if (audio.data) {
            opus        = std::make_unique<OpusTrackEncoder>(audio);
            audio_track = segment.AddAudioTrack(opus_sample_rate, int(audio.channels), 0);
            auto* sound = static_cast<mkvmuxer::AudioTrack*>(segment.GetTrackByNumber(audio_track));
            if (!audio_track || !sound || !sound->SetCodecPrivate(opus->header().data(), opus->header().size()))
                throw std::runtime_error("cannot create WebM Opus track");
            sound->set_codec_id(mkvmuxer::Tracks::kOpusCodecId);
            sound->set_codec_delay(opus->codec_delay_ns());
            // The WebM Opus mapping requires an 80 ms pre-roll after seeking.
            sound->set_seek_pre_roll(80000000);
        }
        const auto write_audio = [&](uint64_t until) {
            if (!opus)
                return;
            while (const auto* packet = opus->next_packet(until)) {
                if (!segment.AddFrameWithDiscardPadding(packet->data.data(), packet->data.size(), packet->discard_padding_ns, audio_track, packet->timestamp_ns, true))
                    throw std::runtime_error("cannot mux WebM audio packet");
            }
        };
#endif
        if (!options.metadata.empty()) {
            auto* tag = segment.AddTag();
            if (!tag || !tag->add_simple_tag("DGL", options.metadata.c_str()))
                throw std::runtime_error("cannot write WebM generation metadata");
        }
        for (size_t frame = 0; frame < clock.count; ++frame) {
            check_run_cancelled();
            auto packet = vp8_frame(video_frame_view(frames, frame), options.quality);
#ifdef SD_USE_OPUS
            write_audio(uint64_t(clock.time_ns(frame)));
#endif
            if (!segment.AddFrame(packet.data(), packet.size(), track, uint64_t(clock.time_ns(frame)), true))
                throw std::runtime_error("cannot mux WebM video frame");
        }
        auto duration = uint64_t(clock.time_ns(clock.count));
#ifdef SD_USE_OPUS
        if (audio.data) {
            write_audio(std::numeric_limits<uint64_t>::max());
            const VideoSampling audio_clock{{audio.sample_rate, 1}, size_t(audio.sample_count)};
            duration = std::max(duration, uint64_t(audio_clock.time_ns(audio_clock.count)));
        }
#endif
        segment.set_duration(double(duration) / segment.GetSegmentInfo()->timecode_scale());
        if (!segment.Finalize())
            throw std::runtime_error("cannot finalize WebM output");
        return writer.take_bytes();
#endif
    }

#ifdef SD_USE_WEBP
    static std::vector<uint8_t> timed_webp(const WebPData& still, int width, int height, int duration) {
        if (duration < 2)
            throw std::runtime_error("cannot represent the animated WebP duration");
        std::unique_ptr<WebPMux, decltype(&WebPMuxDelete)> mux(WebPMuxNew(), WebPMuxDelete);
        WebPMuxAnimParams animation{};
        if (!mux || WebPMuxSetCanvasSize(mux.get(), width, height) != WEBP_MUX_OK ||
            WebPMuxSetAnimationParams(mux.get(), &animation) != WEBP_MUX_OK)
            throw std::runtime_error("cannot initialize timed WebP");

        // The muxer collapses a single full-canvas frame to a still image.
        constexpr int max_frame_duration = (1 << 24) - 1;
        WebPMuxFrameInfo frame{};
        frame.bitstream    = still;
        frame.id           = WEBP_CHUNK_ANMF;
        frame.blend_method = WEBP_MUX_NO_BLEND;
        frame.duration     = std::min(max_frame_duration, duration - 1);
        do {
            if (WebPMuxPushFrame(mux.get(), &frame, 0) != WEBP_MUX_OK)
                throw std::runtime_error("cannot write a timed WebP frame");
            duration -= frame.duration;
            frame.duration = std::min(max_frame_duration, duration);
        } while (duration > 0);

        WebPData bytes{};
        std::unique_ptr<WebPData, decltype(&WebPDataClear)> output(&bytes, WebPDataClear);
        if (WebPMuxAssemble(mux.get(), &bytes) != WEBP_MUX_OK)
            throw std::runtime_error("cannot assemble timed WebP");
        return {bytes.bytes, bytes.bytes + bytes.size};
    }
#endif

    std::vector<uint8_t> encode_animated_webp(const sd_tensor_t& frames, const VideoSaveOptions& options) {
#ifdef SD_USE_WEBP
        const auto& shape = frames.shape();
        if (frames.type != SD_TENSOR_U8 || shape.size() != 4 || (shape[0] != 1 && shape[0] != 3 && shape[0] != 4) ||
            shape[1] < 1 || shape[1] > WEBP_MAX_DIMENSION || shape[2] < 1 || shape[2] > WEBP_MAX_DIMENSION || shape[3] < 1 ||
            options.fps_num < 1 || options.fps_den < 1)
            throw std::runtime_error("animated WebP requires U8 [channels, width, height, frames] and a positive frame rate");
        if (options.audio.samples && options.audio.samples->bytes)
            throw UnsupportedMedia("animated WebP does not support audio");
        const int channels = int(shape[0]), width = int(shape[1]), height = int(shape[2]);
        const size_t stride = size_t(width) * channels, frame_size = stride * height;
        const VideoSampling clock{{options.fps_num, options.fps_den}, size_t(shape[3])};
        const auto timestamp = [&](size_t index) {
            const auto time   = clock.time_ns(index);
            const auto millis = time / 1000000 + (time % 1000000 >= 500000);
            if (millis > std::numeric_limits<int>::max())
                throw std::runtime_error("animated WebP duration exceeds limit");
            return int(millis);
        };
        const int duration = timestamp(clock.count);
        // With a sub-millisecond period, each rounded step is at most 1 ms.
        if (size_t(duration) < clock.count)
            throw std::runtime_error("animated WebP frame rate cannot be represented with millisecond timestamps");

        WebPConfig config{};
        if (!WebPConfigInit(&config))
            throw std::runtime_error("cannot initialize WebP configuration");
        config.quality      = float(options.quality);
        config.thread_level = 1;
        config.exact        = channels == 4;
        std::unique_ptr<WebPAnimEncoder, decltype(&WebPAnimEncoderDelete)> encoder(WebPAnimEncoderNew(width, height, nullptr), WebPAnimEncoderDelete);
        if (!encoder)
            throw std::runtime_error("cannot create animated WebP encoder");
        const auto* pixels = static_cast<const uint8_t*>(frames.data());
        std::vector<uint8_t> rgb(channels == 1 ? frame_size * 3 : 0);
        WebPPicture picture{};
        if (!WebPPictureInit(&picture))
            throw std::runtime_error("cannot initialize WebP frame");
        std::unique_ptr<WebPPicture, decltype(&WebPPictureFree)> frame(&picture, WebPPictureFree);
        picture.use_argb = 1;
        picture.width    = width;
        picture.height   = height;
        for (size_t index = 0; index < clock.count; ++index) {
            check_run_cancelled();
            const auto* data = pixels + index * frame_size;
            for (size_t i = 0; i < rgb.size(); ++i)
                rgb[i] = data[i / 3];
            const bool imported = channels == 4 ? WebPPictureImportRGBA(&picture, data, int(stride))
                                                : WebPPictureImportRGB(&picture, rgb.empty() ? data : rgb.data(), width * 3);
            if (!imported || !WebPAnimEncoderAdd(encoder.get(), &picture, timestamp(index), &config))
                throw std::runtime_error("cannot encode animated WebP frame");
        }
        WebPData bytes{};
        std::unique_ptr<WebPData, decltype(&WebPDataClear)> output(&bytes, WebPDataClear);
        if (!WebPAnimEncoderAdd(encoder.get(), nullptr, duration, nullptr) ||
            !WebPAnimEncoderAssemble(encoder.get(), &bytes))
            throw std::runtime_error("cannot assemble animated WebP");
        WebPBitstreamFeatures features{};
        if (WebPGetFeatures(bytes.bytes, bytes.size, &features) != VP8_STATUS_OK)
            throw std::runtime_error("invalid animated WebP output");
        auto result = features.has_animation ? std::vector<uint8_t>(bytes.bytes, bytes.bytes + bytes.size)
                                             : timed_webp(bytes, width, height, duration);
        embed_webp_metadata(result, options.metadata);
        return result;
#else
        throw UnsupportedMedia("animated WebP output requires a build with SD_WEBP=ON");
#endif
    }
}

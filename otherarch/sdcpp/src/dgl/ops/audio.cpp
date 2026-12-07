#include "dgl/ops/audio.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "dgl/ops/media_input.h"

namespace sd::dgl::ops {
    sd::Audio audio_view(const sd_tensor_t& tensor, int64_t sample_rate) {
        if (tensor.type != SD_TENSOR_F32 || tensor.shape().size() != 2 ||
            tensor.shape()[0] < 1 || tensor.shape()[0] > 32 || tensor.shape()[1] < 1 || sample_rate < 1000 || sample_rate > 384000)
            throw std::runtime_error("audio requires F32 [channels, samples] and a sample rate in [1000,384000]");
        const auto* samples = static_cast<const float*>(tensor.data());
        if (!std::all_of(samples, samples + tensor.bytes / sizeof(float), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("audio samples must be finite");
        sd::Audio view{};
        view.data         = const_cast<float*>(samples);
        view.channels     = uint32_t(tensor.shape()[0]);
        view.sample_count = uint64_t(tensor.shape()[1]);
        view.sample_rate  = uint32_t(sample_rate);
        return view;
    }

    AudioReadResult copy_audio(const sd::Audio& view) {
        if (!view.data || !view.channels || view.channels > 32 || !view.sample_count || view.sample_count > 256 * 1024 * 1024 / (view.channels * sizeof(float)))
            throw std::runtime_error("invalid audio or audio exceeds 256 MiB");
        AudioReadResult audio;
        audio.sample_rate = view.sample_rate;
        audio.samples     = make_tensor(SD_TENSOR_F32, std::vector<int64_t>{view.channels, int64_t(view.sample_count)}, view.data, size_t(view.sample_count) * view.channels * sizeof(float));
        audio_view(*audio.samples, audio.sample_rate);
        return audio;
    }

    static uint32_t audio_u32(const uint8_t* data) {
        return uint32_t(data[0]) | (uint32_t(data[1]) << 8) | (uint32_t(data[2]) << 16) | (uint32_t(data[3]) << 24);
    }
    static uint16_t audio_u16(const uint8_t* data) {
        return uint16_t(data[0]) | (uint16_t(data[1]) << 8);
    }

    int pcm_format_tag(const uint8_t* format, size_t size) {
        const auto tag = audio_u16(format);
        if (tag != 0xfffe)
            return tag;
        constexpr uint8_t guid_suffix[] = {0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71};
        if (size < 40 || audio_u16(format + 16) < 22 || std::memcmp(format + 26, guid_suffix, sizeof(guid_suffix)))
            return tag;
        return audio_u16(format + 24);
    }

    static bool supported_pcm_format(int encoding, int bits) {
        return (encoding == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) ||
               (encoding == 3 && (bits == 32 || bits == 64));
    }

    AudioReadResult decode_wav(MediaInput& input, bool streaming) {
        uint8_t header[12]{};
        if (input.size() >= sizeof(header))
            input.read(0, header, sizeof(header));
        if (std::memcmp(header, "RIFF", 4) || std::memcmp(header + 8, "WAVE", 4))
            throw UnsupportedMedia("audio input requires a RIFF WAV file");
        if (input.size() > media_decode_limit + wav_container_overhead)
            throw std::runtime_error("WAV container exceeds the media size limit");
        const auto* memory = input.bytes();
        std::vector<uint8_t> file_bytes;
        if (!memory) {
            file_bytes.resize(size_t(input.size()));
            input.read(0, file_bytes.data(), file_bytes.size());
        }
        const auto& bytes    = memory ? *memory : file_bytes;
        const auto riff_size = audio_u32(bytes.data() + 4);
        if (uint64_t(riff_size) + 8 != bytes.size() && !(streaming && riff_size == UINT32_MAX))
            throw std::runtime_error("invalid WAV size");
        const uint8_t* format = nullptr;
        size_t format_size    = 0;
        const uint8_t* data   = nullptr;
        size_t count          = 0;
        for (size_t offset = 12; offset < bytes.size();) {
            if (bytes.size() - offset < 8)
                throw std::runtime_error("truncated WAV chunk");
            const bool sample_chunk = !std::memcmp(bytes.data() + offset, "data", 4);
            uint64_t size           = audio_u32(bytes.data() + offset + 4);
            const bool until_eof    = sample_chunk && streaming && size == UINT32_MAX;
            if (until_eof)
                size = bytes.size() - offset - 8;
            const uint64_t padded = size + (until_eof ? 0 : (size & 1));
            if (padded > bytes.size() - offset - 8)
                throw std::runtime_error("WAV chunk exceeds its container");
            if (!std::memcmp(bytes.data() + offset, "fmt ", 4)) {
                if (format || size < 16)
                    throw std::runtime_error("invalid WAV format chunk");
                format      = bytes.data() + offset + 8;
                format_size = size_t(size);
            } else if (sample_chunk) {
                if (data)
                    throw std::runtime_error("multiple WAV data chunks are unsupported");
                data  = bytes.data() + offset + 8;
                count = size_t(size);
            }
            offset += 8 + size_t(padded);
        }
        if (!format || !data || !count)
            throw std::runtime_error("WAV has no format or samples");
        int encoding = pcm_format_tag(format, format_size), channels = audio_u16(format + 2), bits = audio_u16(format + 14), block = audio_u16(format + 12);
        uint32_t rate = audio_u32(format + 4);
        if (!supported_pcm_format(encoding, bits))
            throw UnsupportedMedia("WAV requires interleaved PCM8/16/24/32 or float32/64 audio");
        if (channels < 1 || channels > 32 || rate < 1000 || rate > 384000 || block != channels * (bits / 8) || count % block)
            throw std::runtime_error("invalid WAV audio format or samples");
        return decode_pcm_audio(data, count, encoding, bits, channels, rate);
    }

    AudioReadResult decode_pcm_audio(const uint8_t* data, size_t bytes, int encoding, int bits, int channels, int64_t rate) {
        if (!data || !bytes || channels < 1 || channels > 32 || rate < 1000 || rate > 384000 ||
            !supported_pcm_format(encoding, bits) || bytes % (channels * (bits / 8)))
            throw std::runtime_error("invalid PCM/float audio format or samples");
        const size_t samples = bytes / size_t(bits / 8);
        if (samples > media_decode_limit / sizeof(float))
            throw std::runtime_error("decoded WAV exceeds 256 MiB");
        auto tensor   = make_tensor(SD_TENSOR_F32, std::vector<int64_t>{channels, int64_t(samples / channels)});
        auto* decoded = static_cast<float*>(tensor->mutable_data());
        for (size_t i = 0; i < samples; ++i) {
            const uint8_t* src = data + i * size_t(bits / 8);
            if (encoding == 3 && bits == 64) {
                const uint64_t word = uint64_t(audio_u32(src)) | (uint64_t(audio_u32(src + 4)) << 32);
                double sample;
                std::memcpy(&sample, &word, sizeof(sample));
                decoded[i] = float(sample);
            } else if (encoding == 3) {
                uint32_t word = audio_u32(src);
                std::memcpy(&decoded[i], &word, 4);
            } else if (bits == 8)
                decoded[i] = (int(src[0]) - 128) / 128.f;
            else {
                uint32_t word = 0;
                for (int j = 0; j < bits / 8; ++j)
                    word |= uint32_t(src[j]) << (j * 8);
                int64_t signed_value = word;
                if (word & (uint32_t(1) << (bits - 1)))
                    signed_value -= int64_t(1) << bits;
                decoded[i] = float(double(signed_value) / double(int64_t(1) << (bits - 1)));
            }
        }
        audio_view(*tensor, rate);
        return {std::move(tensor), rate};
    }

    std::vector<uint8_t> encode_pcm_audio(const sd::Audio& view, bool pcm16, uint64_t first, uint64_t count) {
        if (first > view.sample_count || count > view.sample_count - first)
            throw std::runtime_error("audio packet exceeds samples");
        std::vector<uint8_t> bytes(size_t(count) * view.channels * (pcm16 ? 2 : 4));
        for (uint64_t i = 0; i < count * view.channels; ++i) {
            float value   = view.data[first * view.channels + i];
            uint32_t word = 0;
            if (pcm16)
                word = uint16_t(std::clamp(int(std::lround(std::clamp(value, -1.f, 1.f) * 32768)), -32768, 32767));
            else
                std::memcpy(&word, &value, 4);
            int width = pcm16 ? 2 : 4;
            for (int j = 0; j < width; ++j)
                bytes[size_t(i) * width + j] = uint8_t(word >> (8 * j));
        }
        return bytes;
    }

    std::vector<uint8_t> encode_wav(const sd_tensor_t& samples, int64_t sample_rate, bool pcm16) {
        const auto view      = audio_view(samples, sample_rate);
        const uint32_t block = view.channels * (pcm16 ? 2 : 4);
        const auto data_size = view.sample_count * block;
        if (data_size > UINT32_MAX - 48)
            throw std::runtime_error("WAV exceeds RIFF size limit");
        auto bytes = encode_pcm_audio(view, pcm16, 0, view.sample_count);
        std::vector<uint8_t> header;
        auto tag = [&](const char* name) { header.insert(header.end(), name, name + 4); };
        auto u32 = [&](uint32_t value) {
            header.insert(header.end(), {uint8_t(value), uint8_t(value >> 8), uint8_t(value >> 16), uint8_t(value >> 24)});
        };
        auto u16 = [&](uint16_t value) { header.insert(header.end(), {uint8_t(value), uint8_t(value >> 8)}); };
        tag("RIFF");
        u32(uint32_t(data_size) + (pcm16 ? 36 : 48));
        tag("WAVE");
        tag("fmt ");
        u32(16);
        u16(pcm16 ? 1 : 3);
        u16(uint16_t(view.channels));
        u32(view.sample_rate);
        u32(view.sample_rate * block);
        u16(uint16_t(block));
        u16(pcm16 ? 16 : 32);
        if (!pcm16) {
            tag("fact");
            u32(4);
            u32(uint32_t(view.sample_count));
        }
        tag("data");
        u32(uint32_t(data_size));
        header.insert(header.end(), bytes.begin(), bytes.end());
        return header;
    }
}

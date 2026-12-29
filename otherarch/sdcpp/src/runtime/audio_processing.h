#ifndef __SD_RUNTIME_AUDIO_PROCESSING_H__
#define __SD_RUNTIME_AUDIO_PROCESSING_H__

#include <cstdint>
#include <vector>

namespace sd::audio {

    class AudioResampler {
        const float* samples_;
        uint64_t sample_count_;
        uint32_t channels_;
        int64_t orig_freq_, new_freq_;
        int64_t width_ = 0;
        std::vector<double> kernel_;

    public:
        AudioResampler(const float* samples, uint64_t sample_count, uint32_t channels, uint32_t orig_sample_rate, uint32_t target_sample_rate);
        uint64_t output_count() const;
        // Offsets and counts are per channel. Reads past the end are zero-padded.
        void read(uint64_t first, uint64_t count, float* interleaved) const;
    };

    // Returns the input unchanged when sample rates are equal, and an empty vector on invalid input.
    std::vector<float> resample_audio(const float* samples,
                                      uint64_t sample_count,
                                      uint32_t orig_sample_rate,
                                      uint32_t target_sample_rate);

    // Average interleaved channels; return an empty vector on invalid input.
    std::vector<float> downmix_to_mono(const float* interleaved_samples,
                                       uint64_t sample_count,
                                       uint32_t channels);

}  // namespace sd::audio

#endif  // __SD_RUNTIME_AUDIO_PROCESSING_H__

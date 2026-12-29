#include "audio_processing.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace sd::audio {

    // Match torchaudio's Hann-windowed sinc resampler.
    AudioResampler::AudioResampler(const float* samples, uint64_t sample_count, uint32_t channels, uint32_t orig_sample_rate, uint32_t target_sample_rate)
        : samples_(samples), sample_count_(sample_count), channels_(channels) {
        if (!samples || !channels || !orig_sample_rate || !target_sample_rate)
            throw std::invalid_argument("invalid audio resampler input");
        const auto gcd = std::gcd(orig_sample_rate, target_sample_rate);
        orig_freq_     = orig_sample_rate / gcd;
        new_freq_      = target_sample_rate / gcd;
        if (orig_freq_ == new_freq_)
            return;

        constexpr int kLowpassFilterWidth = 6;
        constexpr double kRolloff         = 0.99;
        constexpr double kPi              = 3.14159265358979323846;

        const double base_freq = static_cast<double>(std::min(orig_freq_, new_freq_)) * kRolloff;
        width_                 = static_cast<int64_t>(std::ceil(kLowpassFilterWidth * orig_freq_ / base_freq));
        // The window is zero beyond width, so each output phase only needs its nearby inputs.
        const int64_t kernel_size = 2 * width_ + 1;
        kernel_.resize(static_cast<size_t>(new_freq_) * kernel_size);
        for (int64_t j = 0; j < new_freq_; ++j) {
            const int64_t center = (j * orig_freq_ + new_freq_ / 2) / new_freq_;
            for (int64_t i = 0; i < kernel_size; ++i) {
                double t = -static_cast<double>(j) / new_freq_ + static_cast<double>(center + i - width_) / orig_freq_;
                t *= base_freq;
                t                            = std::clamp(t, -static_cast<double>(kLowpassFilterWidth), static_cast<double>(kLowpassFilterWidth));
                const double cos_arg         = std::cos(t * kPi / kLowpassFilterWidth / 2);
                const double window          = cos_arg * cos_arg;
                double s                     = t * kPi;
                const double sinc            = (s == 0.0) ? 1.0 : std::sin(s) / s;
                kernel_[j * kernel_size + i] = sinc * window * (base_freq / orig_freq_);
            }
        }
    }

    uint64_t AudioResampler::output_count() const {
        return (sample_count_ * new_freq_ + orig_freq_ - 1) / orig_freq_;
    }

    void AudioResampler::read(uint64_t first, uint64_t count, float* interleaved) const {
        const auto total     = output_count();
        const auto available = first < total ? std::min(count, total - first) : 0;
        std::fill(interleaved + available * channels_, interleaved + count * channels_, 0.f);
        if (!available)
            return;
        if (orig_freq_ == new_freq_) {
            std::copy_n(samples_ + first * channels_, available * channels_, interleaved);
            return;
        }

        const int64_t kernel_size = 2 * width_ + 1;
        for (uint64_t i = 0; i < available; ++i) {
            const uint64_t index   = first + i;
            const int64_t j        = static_cast<int64_t>(index % new_freq_);
            const int64_t center   = (j * orig_freq_ + new_freq_ / 2) / new_freq_;
            const int64_t src_base = static_cast<int64_t>(index / new_freq_ * orig_freq_) + center - width_;
            const double* k        = &kernel_[j * kernel_size];
            for (uint32_t channel = 0; channel < channels_; ++channel) {
                double acc = 0.0;
                for (int64_t tap = 0; tap < kernel_size; ++tap) {
                    const int64_t src = src_base + tap;
                    if (src >= 0 && uint64_t(src) < sample_count_)
                        acc += samples_[src * channels_ + channel] * k[tap];
                }
                interleaved[i * channels_ + channel] = static_cast<float>(acc);
            }
        }
    }

    std::vector<float> resample_audio(const float* samples,
                                      uint64_t sample_count,
                                      uint32_t orig_sample_rate,
                                      uint32_t target_sample_rate) {
        if (!samples || !sample_count || !orig_sample_rate || !target_sample_rate)
            return {};
        const AudioResampler resampler(samples, sample_count, 1, orig_sample_rate, target_sample_rate);
        std::vector<float> out(resampler.output_count());
        resampler.read(0, out.size(), out.data());
        return out;
    }

    std::vector<float> downmix_to_mono(const float* interleaved_samples,
                                       uint64_t sample_count,
                                       uint32_t channels) {
        std::vector<float> mono;
        if (interleaved_samples == nullptr || sample_count == 0 || channels == 0) {
            return mono;
        }
        mono.resize(static_cast<size_t>(sample_count));
        if (channels == 1) {
            std::memcpy(mono.data(), interleaved_samples, static_cast<size_t>(sample_count) * sizeof(float));
            return mono;
        }
        const float scale = 1.0f / static_cast<float>(channels);
        for (uint64_t i = 0; i < sample_count; ++i) {
            float sum = 0.0f;
            for (uint32_t c = 0; c < channels; ++c) {
                sum += interleaved_samples[i * channels + c];
            }
            mono[static_cast<size_t>(i)] = sum * scale;
        }
        return mono;
    }

}  // namespace sd::audio

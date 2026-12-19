// ACE Music's released Threefry noise and variable-step flow integration.
// Reference: ACE-Music/ACE-Music-V1-Flash (Apache-2.0),
// acemusic/backend/pytorch/dit_noise.py and dit_sampling.py.
#include "engine/models/ace_music/render.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace engine::models::ace_music {
namespace {

float inverse_erf(float input) {
    // Newton refinement solves the same inverse used by torch.erfinv. Evaluate
    // in double before the final F32 rounding, including the normal tails.
    const double x = input;
    const double logarithm = std::log1p(-x * x);
    const double first = 2 / (3.14159265358979323846 * .147) + logarithm / 2;
    double value = std::copysign(std::sqrt(std::sqrt(first * first - logarithm / .147) - first), x);
    for (int i = 0; i < 6; ++i)
        value -= (std::erf(value) - x) / (1.1283791670955125739 * std::exp(-value * value));
    return static_cast<float>(value);
}

std::vector<float> noise(int64_t frames, uint64_t seed) {
    const auto half = static_cast<size_t>(frames * 128 / 2);
    const auto high = static_cast<uint32_t>(seed >> 32), low = static_cast<uint32_t>(seed);
    const std::array<uint32_t, 3> keys{high, low, high ^ low ^ 0x1BD11BDAU};
    constexpr std::array<std::array<int, 4>, 2> rotations{{{13, 15, 26, 6}, {17, 29, 16, 24}}};
    const auto upper = std::nextafter(1.0F, 0.0F);
    std::vector<float> result(2 * half);
    for (size_t i = 0; i < half; ++i) {
        auto left = static_cast<uint32_t>(i) + high;
        auto right = static_cast<uint32_t>(i + half) + low;
        for (size_t block = 0; block < 5; ++block) {
            for (const auto shift : rotations[block % 2]) {
                left += right;
                right = left ^ ((right << shift) | (right >> (32 - shift)));
            }
            left += keys[(block + 1) % 3];
            right += keys[(block + 2) % 3] + static_cast<uint32_t>(block + 1);
        }
        for (size_t side = 0; side < 2; ++side) {
            float uniform = static_cast<float>(side ? right : left) * 0x1p-32F;
            uniform = std::min(uniform, upper);
            uniform *= 2;
            uniform -= upper;
            result[i + side * half] = inverse_erf(uniform) * std::sqrt(2.0F);
        }
    }
    return result;
}

std::vector<float> adams_weights(const std::vector<float> & nodes, float start, float end) {
    const double middle = (double(start) + end) / 2, half = (double(start) - end) / 2;
    const std::array<double, 2> points{middle - half / std::sqrt(3.0), middle + half / std::sqrt(3.0)};
    std::vector<float> weights(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        double sum = 0;
        for (const auto point : points) {
            double basis = 1;
            for (size_t j = 0; j < nodes.size(); ++j)
                if (j != i)
                    basis *= (point - nodes[j]) / (double(nodes[i]) - nodes[j]);
            sum += basis;
        }
        weights[i] = static_cast<float>(sum / 2);
    }
    return weights;
}

} // namespace

std::vector<float> render_latents(Denoiser & denoiser, const TextConditioning & text,
                                 const std::vector<float> & silence, const RenderRequest & request) {
    const auto frames = static_cast<int64_t>(request.music_tokens.size());
    const auto reference_frames = static_cast<int64_t>(request.reference.size() / 128);
    if (frames < 1 || (!request.full_context && frames > 768) || request.steps < 1 ||
        (request.solver != "ab3" && request.solver != "euler") || silence.empty() || silence.size() % 128 ||
        request.reference.size() % 128 || request.redo < 0 || request.redo > reference_frames || reference_frames >= frames)
        throw std::invalid_argument("Invalid ACE Music flow window, reference or solver settings");
    const auto padded = frames + (request.full_context ? frames % 2 : 0);
    auto codes = request.music_tokens;
    codes.resize(static_cast<size_t>(padded), codes.back());
    std::vector<float> source(static_cast<size_t>(padded * 128));
    for (size_t i = 0; i < source.size(); ++i)
        source[i] = silence[i % silence.size()];
    auto random = noise(request.full_context ? frames : 768, request.seed);
    random.resize(static_cast<size_t>(padded * 128));
    if (padded != frames)
        std::copy(source.begin() + frames * 128, source.end(), random.begin() + frames * 128);
    std::vector<int32_t> mask(static_cast<size_t>(padded), 1);
    if (padded != frames)
        mask.back() = 0;
    denoiser.prepare(text, codes, source, mask);
    const auto locked = (reference_frames - request.redo) * 128;
    const auto evaluate = [&](const std::vector<float> & x0, const std::vector<float> & eps, float t) {
        std::vector<float> value(source.size());
        for (size_t i = 0; i < value.size(); ++i) {
            value[i] = (1 - t) * x0[i] + t * eps[i];
            if (static_cast<int64_t>(i) < locked)
                value[i] = (1 - t) * request.reference[i] + t * random[i];
            if (static_cast<int64_t>(i) >= frames * 128)
                value[i] = source[i];
        }
        return denoiser.predict(value, t);
    };
    std::vector<float> x0(random.size(), 0), eps = random;
    std::vector<std::vector<float>> history;
    std::vector<float> nodes;
    for (int64_t step = 0; step < request.steps; ++step) {
        const auto t = static_cast<float>(1.0 - double(step) / request.steps);
        const auto next = static_cast<float>(1.0 - double(step + 1) / request.steps);
        std::vector<float> state(x0.size());
        for (size_t i = 0; i < state.size(); ++i)
            state[i] = (1 - t) * x0[i] + t * eps[i];
        auto velocity = evaluate(x0, eps, t);
        if (request.solver == "ab3") {
            history.insert(history.begin(), velocity);
            nodes.insert(nodes.begin(), t);
            if (history.size() > 3) {
                history.pop_back();
                nodes.pop_back();
            }
            if (step == 0) {
                std::vector<float> middle_x0(state.size()), middle_eps(state.size());
                for (size_t i = 0; i < state.size(); ++i) {
                    middle_x0[i] = state[i] - t * velocity[i];
                    middle_eps[i] = state[i] + (1 - t) * velocity[i];
                }
                velocity = evaluate(middle_x0, middle_eps, t - (t - next) / 2);
            } else {
                const auto weights = adams_weights(nodes, t, t - (t - next));
                std::fill(velocity.begin(), velocity.end(), 0);
                for (size_t j = 0; j < history.size(); ++j)
                    for (size_t i = 0; i < velocity.size(); ++i)
                        velocity[i] += weights[j] * history[j][i];
            }
        }
        for (size_t i = 0; i < state.size(); ++i) {
            x0[i] = state[i] - t * velocity[i];
            eps[i] = state[i] + (1 - t) * velocity[i];
        }
    }
    x0.resize(static_cast<size_t>(frames * 128));
    std::copy_n(request.reference.begin(), locked, x0.begin());
    for (int64_t row = 0; row < request.redo; ++row) {
        const auto blend = request.redo == 1 ? 0.0F : static_cast<float>(row) / static_cast<float>(request.redo - 1);
        for (int64_t channel = 0; channel < 128; ++channel) {
            const auto index = static_cast<size_t>(locked + row * 128 + channel);
            x0[index] = request.reference[index] + blend * (x0[index] - request.reference[index]);
        }
    }
    if (!std::all_of(x0.begin(), x0.end(), [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("ACE Music flow solver produced nonfinite latents");
    return x0;
}

} // namespace engine::models::ace_music

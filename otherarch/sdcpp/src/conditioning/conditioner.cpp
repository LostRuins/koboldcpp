#include "conditioning/conditioner.h"

#include <cmath>

#include "core/ggml_runner.h"

sd::Tensor<float> sd::apply_token_weights(sd::Tensor<float> hidden_states,
                                          const std::vector<float>& weights) {
    if (hidden_states.empty()) {
        return hidden_states;
    }

    bool all_one = true;
    for (float weight : weights) {
        if (weight != 1.0f) {
            all_one = false;
            break;
        }
    }
    if (all_one) {
        return hidden_states;
    }

    if (hidden_states.dim() == 1) {
        hidden_states.unsqueeze_(1);
    }

    GGML_ASSERT(static_cast<size_t>(hidden_states.shape()[1]) == weights.size());

    float original_mean = hidden_states.mean();
    auto chunk_weights  = sd::Tensor<float>::from_vector(weights);
    chunk_weights.reshape_({1, static_cast<int64_t>(weights.size())});
    hidden_states *= chunk_weights;
    float new_mean = hidden_states.mean();
    if (std::isfinite(original_mean) && std::isfinite(new_mean) && new_mean != 0.0f) {
        hidden_states *= (original_mean / new_mean);
    }

    return hidden_states;
}

void Conditioner::set_flash_attention_enabled(bool enabled) {
    for_each_runner([enabled](GGMLRunner& runner) { runner.set_flash_attention_enabled(enabled); });
}

void Conditioner::set_linear_i8_enabled(bool enabled) {
    for_each_runner([enabled](GGMLRunner& runner) { runner.set_linear_i8_enabled(enabled); });
}

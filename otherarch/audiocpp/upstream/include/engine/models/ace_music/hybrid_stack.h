#pragma once

#include "engine/models/ace_music/assets.h"

namespace engine::models::ace_music {

enum class StackKind { Causal, Text, Diffusion };

struct LayerState {
    core::TensorValue key, value, recurrent, convolution;
};

struct LayerOutput {
    core::TensorValue hidden;
    LayerState state;
};

// Model-local composition of the existing Qwen3.5 attention, GDN and FFN
// modules. Physical weights are shared; logical visits supply their own state.
class HybridStack {
public:
    HybridStack(core::ExecutionContext & execution, const assets::TensorSource & source,
                modules::Qwen35DecoderConfig config, std::string prefix,
                std::string final_norm, StackKind kind, assets::TensorStorageType storage);
    ~HybridStack();
    LayerOutput layer(core::ModuleBuildContext & ctx, int64_t physical_layer,
                      const core::TensorValue & hidden, const core::TensorValue & positions,
                      const core::TensorValue & mask, const LayerState & state = {},
                      const core::TensorValue & cache_indices = {},
                      const core::TensorValue & reversed_rows = {}, int64_t audio_start = -1);
    core::TensorValue normalize(core::ModuleBuildContext & ctx, const core::TensorValue & hidden);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace engine::models::ace_music

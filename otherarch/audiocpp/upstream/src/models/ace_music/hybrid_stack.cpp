#include "engine/models/ace_music/hybrid_stack.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/attention/grouped_query_attention.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/gated_delta_net_module.h"
#include "engine/framework/modules/optimizations/fast_kv_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <optional>
#include <stdexcept>

namespace engine::models::ace_music {
namespace {

using core::TensorShape;
using core::TensorValue;

struct AttentionWeights {
    modules::LinearWeights query, key, value, output;
    modules::NormWeights query_norm, key_norm;
};

struct LayerWeights {
    modules::NormWeights input_norm, post_norm;
    modules::GatedFeedForwardWeights feed_forward;
    std::optional<AttentionWeights> attention;
    std::optional<modules::GatedDeltaNetWeights> delta;
    TensorValue refiner_key, refiner_value, refiner_scale;
};

} // namespace

class HybridStack::Impl {
public:
    modules::Qwen35DecoderConfig config;
    StackKind kind;
    ggml_prec precision;
    core::BackendWeightStore store;
    modules::GatedDeltaNetModule delta_net;
    modules::GatedFeedForwardModule feed_forward;
    std::vector<LayerWeights> layers;
    modules::NormWeights final_norm;
    TensorValue zero_state;

    Impl(core::ExecutionContext & execution, const assets::TensorSource & source,
         modules::Qwen35DecoderConfig c, const std::string & prefix,
         const std::string & norm_name, StackKind k, assets::TensorStorageType storage)
        : config(std::move(c)), kind(k),
          precision(k == StackKind::Text &&
                    assets::resolve_tensor_storage_type(source, prefix + ".embed_tokens.weight", storage) ==
                        assets::TensorStorageType::F16 ? GGML_PREC_F32 : GGML_PREC_UNDEFINED),
          store(execution.backend(), execution.backend_type(), "ace_music." + prefix + ".weights", 8 * 1024 * 1024),
          delta_net({config.hidden_size, config.linear_key_head_dim, config.linear_num_key_heads,
                     config.linear_value_head_dim, config.linear_num_value_heads,
                     config.linear_conv_kernel_dim, config.rms_norm_eps, false,
                     modules::GatedDeltaNetQkNorm::L2, 1e-6F, precision}),
          feed_forward([&] {
              modules::GatedFeedForwardConfig f;
              f.hidden_size = config.hidden_size;
              f.intermediate_size = config.intermediate_size;
              f.projection_precision = precision;
              f.activation = modules::GatedFeedForwardActivation::Silu;
              return f;
          }()) {
        const auto linear = [&](const std::string & name, int64_t out, int64_t in) {
            return modules::binding::linear_from_source(store, source, name, storage, out, in, false);
        };
        const auto norm = [&](const std::string & name, int64_t width) {
            return modules::binding::norm_weight_from_source(store, source, name, width);
        };
        const auto keys = config.linear_num_key_heads * config.linear_key_head_dim;
        const auto values = config.linear_num_value_heads * config.linear_value_head_dim;
        const auto channels = 2 * keys + values;
        for (int64_t i = 0; i < config.layers; ++i) {
            const auto p = prefix + ".layers." + std::to_string(i);
            LayerWeights w;
            w.input_norm = norm(p + ".input_layernorm", config.hidden_size);
            w.post_norm = norm(p + ".post_attention_layernorm", config.hidden_size);
            w.feed_forward.gate_proj = linear(p + ".mlp.gate_proj", config.intermediate_size, config.hidden_size);
            w.feed_forward.up_proj = linear(p + ".mlp.up_proj", config.intermediate_size, config.hidden_size);
            w.feed_forward.down_proj = linear(p + ".mlp.down_proj", config.hidden_size, config.intermediate_size);
            if ((i + 1) % config.full_attention_interval == 0) {
                const auto a = p + ".self_attn";
                AttentionWeights full;
                full.query = linear(a + ".q_proj", 2 * config.heads * config.head_dim, config.hidden_size);
                full.key = linear(a + ".k_proj", config.kv_heads * config.head_dim, config.hidden_size);
                full.value = linear(a + ".v_proj", config.kv_heads * config.head_dim, config.hidden_size);
                full.output = linear(a + ".o_proj", config.hidden_size, config.heads * config.head_dim);
                full.query_norm = norm(a + ".q_norm", config.head_dim);
                full.key_norm = norm(a + ".k_norm", config.head_dim);
                w.attention = std::move(full);
            } else {
                const auto a = p + ".linear_attn";
                modules::GatedDeltaNetWeights delta;
                delta.in_proj_qkv = linear(a + ".in_proj_qkv", channels, config.hidden_size);
                delta.in_proj_z = linear(a + ".in_proj_z", values, config.hidden_size);
                delta.in_proj_a = linear(a + ".in_proj_a", config.linear_num_value_heads, config.hidden_size);
                delta.in_proj_b = linear(a + ".in_proj_b", config.linear_num_value_heads, config.hidden_size);
                delta.out_proj = linear(a + ".out_proj", config.hidden_size, values);
                delta.conv_weight = store.load_tensor(source, a + ".conv1d.weight", assets::TensorStorageType::F32,
                                                       {channels, 1, config.linear_conv_kernel_dim});
                delta.dt_bias = store.load_f32_tensor(source, a + ".dt_bias", {config.linear_num_value_heads});
                delta.a_log = store.load_f32_tensor(source, a + ".A_log", {config.linear_num_value_heads});
                delta.norm = norm(a + ".norm", config.linear_value_head_dim);
                w.delta = std::move(delta);
            }
            if (kind == StackKind::Diffusion && i >= 18) {
                w.refiner_key = store.load_f32_tensor(source, p + ".refiner_key", {16, config.hidden_size});
                w.refiner_value = store.load_f32_tensor(source, p + ".refiner_value", {16, config.hidden_size});
                w.refiner_scale = store.load_f32_tensor(source, p + ".refiner_scale", {1});
            }
            layers.push_back(std::move(w));
        }
        const auto state_size = config.linear_num_value_heads * config.linear_key_head_dim * config.linear_value_head_dim;
        zero_state = store.make_f32(TensorShape::from_dims({1, 1, state_size}),
                                   std::vector<float>(static_cast<size_t>(state_size), 0));
        final_norm = norm(norm_name, config.hidden_size);
        store.upload();
    }

    TensorValue norm(core::ModuleBuildContext & ctx, const TensorValue & x, const modules::NormWeights & weights) {
        return modules::GemmaRMSNormModule({x.shape.dims[x.shape.rank - 1], config.rms_norm_eps, true, false})
            .build(ctx, x, weights);
    }

    TensorValue project(core::ModuleBuildContext & ctx, const TensorValue & x, const modules::LinearWeights & weights) {
        return modules::LinearModule({weights.weight.shape.dims[1], weights.weight.shape.dims[0], false, precision})
            .build(ctx, x, weights);
    }

    TensorValue heads(core::ModuleBuildContext & ctx, TensorValue x, int64_t count, int64_t width) {
        return core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                    TensorShape::from_dims({1, x.shape.dims[1], count, width}));
    }

    TensorValue rope(core::ModuleBuildContext & ctx, const TensorValue & x, const TensorValue & positions) {
        const auto dimensions = static_cast<int64_t>(config.head_dim * config.partial_rotary_factor);
        auto rotated = modules::SliceModule({3, 0, dimensions}).build(ctx, x);
        rotated = modules::RoPEModule({dimensions, GGML_ROPE_TYPE_NEOX, config.rope_theta}).build(ctx, rotated, positions);
        const auto remaining = modules::SliceModule({3, dimensions, config.head_dim - dimensions}).build(ctx, x);
        return modules::ConcatModule({3}).build(ctx, rotated, remaining);
    }

    TensorValue reverse(core::ModuleBuildContext & ctx, TensorValue x, const TensorValue & rows) {
        const auto shape = x.shape;
        x = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, x),
                                 TensorShape::from_dims({shape.dims[1], shape.dims[2]}));
        return core::wrap_tensor(ggml_get_rows(ctx.ggml, x.tensor, rows.tensor), shape, x.type);
    }

    TensorValue attend(core::ModuleBuildContext & ctx, TensorValue query, const TensorValue & key,
                       const TensorValue & value, const TensorValue & mask, bool causal) {
        const auto transpose = [&](const TensorValue & x) {
            return modules::TransposeModule({{0, 2, 1, 3}, 4}).build(ctx, x);
        };
        query = transpose(query);
        query = core::ensure_backend_addressable_layout(ctx, query);
        std::optional<TensorValue> attention_mask;
        if (mask.valid())
            attention_mask = mask;
        return modules::GroupedQueryAttentionModule({query.shape.dims[3],
            modules::GroupedQueryAttentionLowering::FlashGroupedViewKV, GGML_PREC_F32,
            causal ? modules::AttentionCausality::Causal : modules::AttentionCausality::NonCausal})
            .build(ctx, query, transpose(key), transpose(value), attention_mask);
    }

    // As in upstream dit_tower._gdn_with_query, recover just the pre-L2 query
    // for the refiner while leaving recurrent math to GatedDeltaNetModule.
    TensorValue delta_query(core::ModuleBuildContext & ctx, const TensorValue & x,
                            const modules::GatedDeltaNetWeights & weights) {
        const auto width = config.linear_num_key_heads * config.linear_key_head_dim;
        const auto query_weights = modules::SliceModule({0, 0, width}).build(ctx, weights.in_proj_qkv.weight);
        auto projected = project(ctx, x, {query_weights, std::nullopt});
        projected = modules::TransposeModule({{0, 2, 1}, 3}).build(ctx, projected);
        projected = core::ensure_backend_addressable_layout(ctx, projected);
        const auto steps = x.shape.dims[1], history = config.linear_conv_kernel_dim - 1;
        auto * window = ggml_pad_ext(ctx.ggml, projected.tensor, static_cast<int>(history), 0, 0, 0, 0, 0, 0, 0);
        auto kernel = modules::SliceModule({0, 0, width}).build(ctx, weights.conv_weight);
        kernel = core::reshape_tensor(ctx, kernel, TensorShape::from_dims({width, config.linear_conv_kernel_dim}));
        auto query = core::wrap_tensor(ggml_ssm_conv(ctx.ggml, window, kernel.tensor),
                                       TensorShape::from_dims({1, steps, width}));
        query = modules::SiluModule().build(ctx, query);
        return heads(ctx, query, config.linear_num_key_heads, config.linear_key_head_dim);
    }

    LayerOutput layer(core::ModuleBuildContext & ctx, int64_t index, const TensorValue & input,
                      const TensorValue & positions, const TensorValue & mask, const LayerState & state,
                      const TensorValue & indices, const TensorValue & reversed_rows, int64_t audio_start) {
        const auto & weights = layers.at(static_cast<size_t>(index));
        auto normalized = norm(ctx, input, weights.input_norm);
        LayerOutput result;
        TensorValue mixed, query;
        const auto steps = input.shape.dims[1];
        if (weights.attention) {
            const auto & full = *weights.attention;
            auto query_gate = heads(ctx, project(ctx, normalized, full.query), config.heads, 2 * config.head_dim);
            query = modules::SliceModule({3, 0, config.head_dim}).build(ctx, query_gate);
            auto gate = modules::SliceModule({3, config.head_dim, config.head_dim}).build(ctx, query_gate);
            auto key = heads(ctx, project(ctx, normalized, full.key), config.kv_heads, config.head_dim);
            auto value = heads(ctx, project(ctx, normalized, full.value), config.kv_heads, config.head_dim);
            query = rope(ctx, norm(ctx, query, full.query_norm), positions);
            key = rope(ctx, norm(ctx, key, full.key_norm), positions);
            if (state.key.valid()) {
                const modules::FastKVSetRowsModule update({modules::FastKVSetRowsMode::BackendViewOptimized});
                result.state.key = update.build_block(ctx, state.key, key, indices);
                result.state.value = update.build_block(ctx, state.value, value, indices);
                key = result.state.key;
                value = result.state.value;
            }
            mixed = attend(ctx, query, key, value, mask, kind != StackKind::Diffusion && !state.key.valid());
            mixed = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, mixed),
                                          TensorShape::from_dims({1, steps, config.heads * config.head_dim}));
            gate = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, gate), mixed.shape);
            mixed = modules::MulModule().build(ctx, mixed, modules::SigmoidModule().build(ctx, gate));
            mixed = project(ctx, mixed, full.output);
        } else {
            const bool backwards = kind == StackKind::Diffusion && index % 2 == 1;
            auto scan = backwards ? reverse(ctx, normalized, reversed_rows) : normalized;
            const auto output = delta_net.build(ctx, scan, state.recurrent.valid() ? state.recurrent : zero_state,
                                                *weights.delta, state.convolution);
            mixed = backwards ? reverse(ctx, output.output, reversed_rows) : output.output;
            result.state.recurrent = output.next_recurrent_state;
            result.state.convolution = output.next_conv_tail;
            if (weights.refiner_key.valid()) {
                auto q = delta_query(ctx, scan, *weights.delta);
                const auto flattened = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, q),
                    TensorShape::from_dims({1, steps, config.linear_num_key_heads * config.linear_key_head_dim}));
                query = heads(ctx, backwards ? reverse(ctx, flattened, reversed_rows) : flattened,
                              config.linear_num_key_heads, config.linear_key_head_dim);
            }
        }
        if (weights.refiner_key.valid()) {
            if (audio_start < 0 || audio_start >= steps)
                throw std::invalid_argument("ACE Music refiner requires an audio suffix");
            const auto audio_query = modules::SliceModule({1, audio_start, steps - audio_start}).build(ctx, query);
            const auto refiner_heads = query.shape.dims[2], width = query.shape.dims[3];
            auto key = core::reshape_tensor(ctx, weights.refiner_key, TensorShape::from_dims({1, 16, refiner_heads, width}));
            auto value = core::reshape_tensor(ctx, weights.refiner_value, key.shape);
            auto update = attend(ctx, audio_query, key, value, {}, false);
            update = core::reshape_tensor(ctx, core::ensure_backend_addressable_layout(ctx, update),
                                         TensorShape::from_dims({1, steps - audio_start, config.hidden_size}));
            update = core::wrap_tensor(ggml_mul(ctx.ggml, update.tensor, weights.refiner_scale.tensor), update.shape);
            auto audio = modules::SliceModule({1, audio_start, steps - audio_start}).build(ctx, mixed);
            audio = modules::AddModule().build(ctx, audio, update);
            const auto prefix = modules::SliceModule({1, 0, audio_start}).build(ctx, mixed);
            mixed = modules::ConcatModule({1}).build(ctx, prefix, audio);
        }
        auto residual = modules::AddModule().build(ctx, input, mixed);
        auto hidden = feed_forward.build(ctx, norm(ctx, residual, weights.post_norm), weights.feed_forward);
        result.hidden = modules::AddModule().build(ctx, residual, hidden);
        return result;
    }
};

HybridStack::HybridStack(core::ExecutionContext & execution, const assets::TensorSource & source,
                         modules::Qwen35DecoderConfig config, std::string prefix,
                         std::string final_norm, StackKind kind, assets::TensorStorageType storage)
    : impl_(std::make_unique<Impl>(execution, source, std::move(config), prefix, final_norm, kind, storage)) {}
HybridStack::~HybridStack() = default;
LayerOutput HybridStack::layer(core::ModuleBuildContext & ctx, int64_t physical_layer,
    const TensorValue & hidden, const TensorValue & positions, const TensorValue & mask,
    const LayerState & state, const TensorValue & indices, const TensorValue & reversed_rows, int64_t audio_start) {
    return impl_->layer(ctx, physical_layer, hidden, positions, mask, state, indices, reversed_rows, audio_start);
}
TensorValue HybridStack::normalize(core::ModuleBuildContext & ctx, const TensorValue & hidden) {
    return impl_->norm(ctx, hidden, impl_->final_norm);
}

} // namespace engine::models::ace_music

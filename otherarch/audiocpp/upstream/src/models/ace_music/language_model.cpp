#include "engine/models/ace_music/language_model.h"
#include "engine/models/ace_music/hybrid_stack.h"

#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/core/prepared_graph.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include <limits>
#include <numeric>
#include <stdexcept>

namespace engine::models::ace_music {
namespace {
using core::TensorShape;
using core::TensorValue;

struct Inputs {
    TensorValue tokens, positions, mask, logits;
};
} // namespace

class LanguageModel::Impl {
public:
    core::ExecutionContext & execution;
    std::shared_ptr<const Assets> assets;
    HybridStack stack;
    core::BackendWeightStore store;
    TensorValue embedding, initial, scale, decay;
    modules::LinearWeights projection;
    std::unique_ptr<core::PreparedGraph> graph;
    std::vector<int64_t> physical;
    std::vector<LayerState> states;
    Inputs prefill_inputs, step_inputs;
    int64_t depth = 0, capacity = 0, prompt_steps = 0, valid = 0, logits_offset = 0, logits_count = 0;

    Impl(core::ExecutionContext & e, std::shared_ptr<const Assets> a, assets::TensorStorageType storage)
        : execution(e), assets(std::move(a)),
          stack(e, *assets->lm, assets->language_model, "model.language_model", "model.language_model.norm",
                StackKind::Causal, storage),
          store(e.backend(), e.backend_type(), "ace_music.lm.embedding.weights", 2 * 1024 * 1024) {
        const auto width = assets->language_model.hidden_size;
        embedding = store.load_tensor(*assets->lm, "model.language_model.embed_tokens.weight", storage,
                                      {assets->language_model.vocab_size, width});
        projection = modules::binding::linear_from_source(store, *assets->loop, "projection",
            assets::TensorStorageType::Native, width, width, false);
        scale = store.load_f32_tensor(*assets->loop, "scale", {width});
        decay = store.load_f32_tensor(*assets->loop, "decay", {width});
        initial = store.load_tensor(*assets->loop, "initial_state", assets::TensorStorageType::Native, {24576, width});
        store.upload();
    }

    void prepare(int64_t steps, int64_t visits, int64_t limit, int64_t offset, int64_t count) {
        if (graph && steps == prompt_steps && visits == depth && limit == capacity && offset == logits_offset && count == logits_count)
            return;
        graph.reset();
        states.clear();
        physical.clear();
        prompt_steps = steps;
        depth = visits;
        capacity = limit;
        logits_offset = offset;
        logits_count = count;
        for (int64_t i = 0; i < assets->prelude_layers; ++i)
            physical.push_back(i);
        for (int64_t visit = 0; visit < visits; ++visit)
            for (int64_t i = 0; i < assets->core_layers; ++i)
                physical.push_back(assets->prelude_layers + i);
        for (int64_t i = 0; i < assets->coda_layers; ++i)
            physical.push_back(assets->prelude_layers + assets->core_layers + i);
        graph = std::make_unique<core::PreparedGraph>(execution,
            core::PreparedGraphConfig{"ace_music.lm", 64 * 1024 * 1024, 65536, 4 * 1024 * 1024});
        auto & persistent = graph->persistent_build_context();
        const auto & config = assets->language_model;
        const auto channels = 2 * config.linear_num_key_heads * config.linear_key_head_dim +
                              config.linear_num_value_heads * config.linear_value_head_dim;
        const auto state_size = config.linear_num_value_heads * config.linear_key_head_dim * config.linear_value_head_dim;
        for (const auto index : physical) {
            LayerState state;
            if ((index + 1) % config.full_attention_interval == 0) {
                const auto shape = TensorShape::from_dims({1, capacity, config.kv_heads, config.head_dim});
                state.key = core::make_tensor(persistent, GGML_TYPE_F16, shape);
                state.value = core::make_tensor(persistent, GGML_TYPE_F16, shape);
            } else {
                state.recurrent = core::make_tensor(persistent, GGML_TYPE_F32, TensorShape::from_dims({1, 1, state_size}));
                state.convolution = core::make_tensor(persistent, GGML_TYPE_F32,
                    TensorShape::from_dims({1, channels, config.linear_conv_kernel_dim - 1}));
            }
            states.push_back(state);
        }
        graph->allocate_persistent();
        prefill_inputs = build(0, steps);
        const auto step_graph = graph->add_graph("ace_music.lm.step", 65536);
        step_inputs = build(step_graph, 1);
        graph->allocate();
    }

    Inputs build(core::PreparedGraph::GraphId id, int64_t steps) {
        auto & ctx = graph->build_context();
        const auto width = assets->language_model.hidden_size;
        Inputs inputs;
        inputs.tokens = core::make_tensor(ctx, GGML_TYPE_I32, TensorShape::from_dims({steps}));
        inputs.positions = core::make_tensor(ctx, GGML_TYPE_I32, inputs.tokens.shape);
        inputs.mask = core::make_tensor(ctx, GGML_TYPE_F16, TensorShape::from_dims({1, 1, steps, capacity}));
        for (const auto & input : {inputs.tokens, inputs.positions, inputs.mask})
            ggml_set_input(input.tensor);
        auto hidden = modules::EmbeddingModule({assets->language_model.vocab_size, width})
            .build(ctx, inputs.tokens, embedding);
        hidden = core::reshape_tensor(ctx, hidden, TensorShape::from_dims({1, steps, width}));
        TensorValue write;
        for (size_t slot = 0; slot < physical.size(); ++slot) {
            const auto index = physical[slot];
            if (index == assets->prelude_layers) {
                TensorValue state = hidden;
                if (!write.valid()) {
                    write = modules::LinearModule({width, width, false}).build(ctx, hidden, projection);
                    write = core::wrap_tensor(ggml_mul(ctx.ggml, write.tensor, scale.tensor), write.shape);
                    state = modules::EmbeddingModule({24576, width}).build(ctx, inputs.positions, initial);
                    state = core::reshape_tensor(ctx, state, hidden.shape);
                }
                auto * retained = ggml_mul(ctx.ggml, state.tensor, decay.tensor);
                auto * numerator = ggml_sum_rows(ctx.ggml, ggml_mul(ctx.ggml, retained, write.tensor));
                auto * denominator = ggml_sum_rows(ctx.ggml, ggml_sqr(ctx.ggml, write.tensor));
                denominator = ggml_scale_bias(ctx.ggml, denominator, 1, assets->orthogonal_epsilon);
                auto * coefficient = ggml_div(ctx.ggml, numerator, denominator);
                retained = ggml_sub(ctx.ggml, retained, ggml_mul(ctx.ggml, write.tensor, coefficient));
                hidden = core::wrap_tensor(ggml_add(ctx.ggml, retained, write.tensor), hidden.shape);
            }
            const auto output = stack.layer(ctx, index, hidden, inputs.positions, inputs.mask,
                                             states[slot], inputs.positions);
            if (states[slot].recurrent.valid()) {
                ggml_build_forward_expand(graph->graph(id),
                    ggml_cpy(ctx.ggml, output.state.recurrent.tensor, states[slot].recurrent.tensor));
                ggml_build_forward_expand(graph->graph(id),
                    ggml_cpy(ctx.ggml, output.state.convolution.tensor, states[slot].convolution.tensor));
            }
            hidden = output.hidden;
        }
        hidden = stack.normalize(ctx, hidden);
        hidden = modules::SliceModule({1, steps - 1, 1}).build(ctx, hidden);
        auto output_weights = embedding;
        if (logits_offset != 0 || logits_count != assets->language_model.vocab_size)
            output_weights = modules::SliceModule({0, logits_offset, logits_count}).build(ctx, embedding);
        inputs.logits = modules::LinearModule({width, logits_count, false})
            .build(ctx, hidden, {output_weights, std::nullopt});
        ggml_set_output(inputs.logits.tensor);
        ggml_build_forward_expand(graph->graph(id), inputs.logits.tensor);
        return inputs;
    }

    std::vector<float> run(const Inputs & inputs, const std::vector<int32_t> & tokens,
                           int64_t start, core::PreparedGraph::GraphId id) {
        std::vector<int32_t> positions(tokens.size());
        std::iota(positions.begin(), positions.end(), static_cast<int32_t>(start));
        std::vector<float> mask(tokens.size() * static_cast<size_t>(capacity),
                                 -std::numeric_limits<float>::infinity());
        for (size_t i = 0; i < tokens.size(); ++i)
            std::fill_n(mask.begin() + i * static_cast<size_t>(capacity), start + i + 1, 0.0F);
        core::write_tensor_i32(inputs.tokens, tokens);
        core::write_tensor_i32(inputs.positions, positions);
        core::write_tensor_float(inputs.mask, mask);
        graph->compute(id);
        valid = start + static_cast<int64_t>(tokens.size());
        return core::read_tensor_f32(inputs.logits.tensor);
    }
};

LanguageModel::LanguageModel(core::ExecutionContext & execution, std::shared_ptr<const Assets> assets,
                             assets::TensorStorageType storage)
    : impl_(std::make_unique<Impl>(execution, std::move(assets), storage)) {}
LanguageModel::~LanguageModel() = default;
std::vector<float> LanguageModel::prefill(const std::vector<int32_t> & tokens, int64_t depth, int64_t capacity,
                                          int64_t logits_offset, int64_t logits_count) {
    if (tokens.empty() || depth < 1 || depth > 3 || capacity < static_cast<int64_t>(tokens.size()) || capacity > 24576)
        throw std::invalid_argument("ACE Music LM requires nonempty tokens, loop_depth 1–3 and a sufficient context up to 24576");
    const auto vocabulary = impl_->assets->language_model.vocab_size;
    if (logits_count == 0)
        logits_count = vocabulary;
    if (logits_offset < 0 || logits_count <= 0 || logits_offset > vocabulary || logits_count > vocabulary - logits_offset)
        throw std::invalid_argument("ACE Music LM logit span is outside the vocabulary");
    impl_->prepare(static_cast<int64_t>(tokens.size()), depth, capacity, logits_offset, logits_count);
    impl_->graph->clear_persistent();
    impl_->valid = 0;
    return impl_->run(impl_->prefill_inputs, tokens, 0, 0);
}
std::vector<float> LanguageModel::step(int32_t token) {
    if (!impl_->graph || impl_->valid == 0 || impl_->valid >= impl_->capacity)
        throw std::runtime_error("ACE Music LM step requires prefill and remaining context");
    return impl_->run(impl_->step_inputs, {token}, impl_->valid, 1);
}
int64_t LanguageModel::valid_steps() const { return impl_->valid; }

} // namespace engine::models::ace_music

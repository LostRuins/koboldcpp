#ifndef __SD_MODEL_DIFFUSION_MINIMAX_H3_HPP__
#define __SD_MODEL_DIFFUSION_MINIMAX_H3_HPP__

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <functional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include "core/ggml_tensor_utils.h"

#include "core/ggml_graph_cut.h"
#include "core/indexed_modulation.h"
#include "model/common/block.hpp"
#include "model/diffusion/dit.hpp"
#include "model/diffusion/model.hpp"

namespace MiniMaxH3 {

    constexpr int H3_GRAPH_SIZE = 131072;
    // Graph nodes each token tile adds per transformer layer, and the node budget for all tiles.
    constexpr int64_t H3_TILE_GRAPH_NODES         = 80;
    constexpr int64_t H3_TILE_GRAPH_BUDGET        = 3 * H3_GRAPH_SIZE / 2;
    constexpr float DEFAULT_ATTN_CHUNK_BUDGET_GIB = 2.f;
    constexpr float FRAME_RESCALE                 = 5.f / 3.f;
    constexpr float VISUAL_COND_TIMESTEP          = 0.999f;

    inline constexpr std::array<float, 7> pdd_sigmas = {
        1.f, 0.9675236940383911f, 0.8875485062599182f, 0.75f,
        0.5327739119529724f, 0.23200887441635132f, 0.f};

    struct LowRankShape {
        int64_t q   = 0;
        int64_t k   = 0;
        int64_t v   = 0;
        int64_t out = 0;
        int64_t fc1 = 0;
        int64_t fc2 = 0;

        bool splits_qkv() const {
            return q > 0 || k > 0 || v > 0;
        }
    };

    struct Config {
        int64_t hidden_size              = 5376;
        int64_t num_layers               = 50;
        int64_t token_refiner_num_layers = 2;
        int64_t num_attention_heads      = 56;
        int64_t attention_head_dim       = 128;
        int64_t ffn_hidden_size          = 14336;
        int64_t video_latent_channels    = 24;
        int64_t audio_latent_channels    = 32;
        int64_t text_dim                 = 5120;
        int64_t timestep_input_dim       = 256;
        int64_t time_embed_hidden_size   = 5376;
        int64_t time_embed_dim           = 2688;
        int64_t rope_inv_freq_len        = 16;
        int64_t adaln_curve_grid         = 0;
        int64_t pdd_num_inference_steps  = 1;
        int patch_t                      = 1;
        int patch_h                      = 2;
        int patch_w                      = 2;
        float norm_eps                   = 1e-5f;
        float qk_norm_eps                = 1e-5f;
        float final_norm_eps             = 1e-5f;
        bool two_time                    = false;
        std::vector<LowRankShape> block_ranks;

        bool uses_adaln_curves() const {
            return adaln_curve_grid > 0;
        }

        static int64_t count_blocks(const String2TensorStorage& tensors,
                                    const std::string& prefix) {
            std::set<int> indices;
            for (const auto& [name, _] : tensors) {
                if (!starts_with(name, prefix)) {
                    continue;
                }
                size_t begin = prefix.size();
                size_t end   = name.find('.', begin);
                if (end != std::string::npos) {
                    indices.insert(std::atoi(name.substr(begin, end - begin).c_str()));
                }
            }
            return static_cast<int64_t>(indices.size());
        }

        static Config detect_from_weights(const String2TensorStorage& tensors,
                                          const std::string& prefix) {
            Config config;
            auto find = [&](const std::string& suffix) -> const TensorStorage* {
                auto it = tensors.find(prefix + "." + suffix);
                return it == tensors.end() ? nullptr : &it->second;
            };

            if (const auto* weight = find("video_patch_proj.weight")) {
                config.video_latent_channels = weight->logical_ne0() / 4;
                config.hidden_size           = weight->ne[1];
            }
            if (const auto* weight = find("audio_patch_proj.weight")) {
                config.audio_latent_channels = weight->logical_ne0();
            } else {
                config.audio_latent_channels = 0;
            }
            if (const auto* weight = find("final_layer.video_out.weight")) {
                const int64_t patch_dim = config.video_latent_channels * config.patch_t * config.patch_h * config.patch_w;
                if (patch_dim <= 0 || weight->ne[1] % patch_dim != 0) {
                    throw std::runtime_error("invalid MiniMax-H3 output head shape");
                }
                config.pdd_num_inference_steps = weight->ne[1] / patch_dim;
                if (config.pdd_num_inference_steps != 1 && (config.audio_latent_channels != 0 || config.pdd_num_inference_steps != 6)) {
                    throw std::runtime_error("unsupported MiniMax-H3 output head bank");
                }
            }
            if (config.audio_latent_channels == 0 && config.pdd_num_inference_steps != 6) {
                throw std::runtime_error("MiniMax-H3-Image requires a checkpoint with its six-step PDD heads included");
            }
            config.num_layers               = count_blocks(tensors, prefix + ".blocks.");
            config.token_refiner_num_layers = count_blocks(tensors, prefix + ".token_refiner.blocks.");
            if (const auto* weight = find("blocks.0.attn.q_norm.weight")) {
                config.attention_head_dim = weight->logical_ne0();
            }
            auto rank_of = [&](const std::string& name) -> int64_t {
                const auto* down = find(name + ".down.weight");
                return down == nullptr ? 0 : down->ne[1];
            };
            config.block_ranks.resize(static_cast<size_t>(config.num_layers));
            for (int64_t i = 0; i < config.num_layers; ++i) {
                std::string block = "blocks." + std::to_string(i) + ".";
                auto& ranks       = config.block_ranks[static_cast<size_t>(i)];
                ranks.q           = rank_of(block + "attn.q_proj");
                ranks.k           = rank_of(block + "attn.k_proj");
                ranks.v           = rank_of(block + "attn.v_proj");
                ranks.out         = rank_of(block + "attn.out_proj");
                ranks.fc1         = rank_of(block + "mlp.fc1");
                ranks.fc2         = rank_of(block + "mlp.fc2");
            }
            if (const auto* weight = find("blocks.0.attn.qkv_proj.weight")) {
                config.num_attention_heads = weight->ne[1] / (3 * config.attention_head_dim);
            } else {
                const auto* q_weight = find("blocks.0.attn.q_proj.up.weight");
                q_weight             = q_weight != nullptr ? q_weight : find("blocks.0.attn.q_proj.weight");
                if (q_weight != nullptr) {
                    config.num_attention_heads = q_weight->ne[1] / config.attention_head_dim;
                }
            }
            const auto* fc1 = find("blocks.0.mlp.fc1.weight");
            fc1             = fc1 != nullptr ? fc1 : find("blocks.0.mlp.fc1.up.weight");
            if (fc1 != nullptr) {
                config.ffn_hidden_size = fc1->ne[1] / 2;
            }
            config.two_time = find("endpoint_time_embedder.proj_in.weight") != nullptr;
            if (const auto* weight = find("condition_proj.weight")) {
                config.text_dim = weight->logical_ne0();
            }
            if (const auto* table = find("adaln_t_table")) {
                config.time_embed_dim   = table->ne[0];
                config.adaln_curve_grid = table->ne[1];
            } else {
                if (const auto* weight = find("time_embedder.proj_in.weight")) {
                    config.timestep_input_dim     = weight->logical_ne0();
                    config.time_embed_hidden_size = weight->ne[1];
                }
                if (const auto* weight = find("time_embedder.proj_out.weight")) {
                    config.time_embed_dim = weight->ne[1];
                }
            }
            if (const auto* inv_freq = find("rope.inv_freq")) {
                config.rope_inv_freq_len = inv_freq->ne[0];
            }

            LOG_VERBOSE("minimax_h3: layers=%" PRId64 ", hidden=%" PRId64 ", heads=%" PRId64
                        ", head_dim=%" PRId64 ", ffn=%" PRId64 ", adaln_curve=%" PRId64 ", two_time=%d, audio_latent_channels=%" PRId64 ", pdd_num_inference_steps=%" PRId64,
                        config.num_layers,
                        config.hidden_size,
                        config.num_attention_heads,
                        config.attention_head_dim,
                        config.ffn_hidden_size,
                        config.adaln_curve_grid,
                        config.two_time,
                        config.audio_latent_channels,
                        config.pdd_num_inference_steps);
            return config;
        }
    };

    static float time_shift_sigma(float sigma, float from_shift, float to_shift) {
        float base = sigma / (from_shift + sigma * (1.f - from_shift));
        return to_shift * base / (1.f + (to_shift - 1.f) * base);
    }

    struct TimeEmbedder : public GGMLBlock {
        TimeEmbedder(int64_t input_dim, int64_t hidden_dim, int64_t output_dim) {
            blocks["proj_in"]  = std::make_shared<Linear>(input_dim, hidden_dim, true, true);
            blocks["proj_out"] = std::make_shared<Linear>(hidden_dim, output_dim, true, true);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto proj_in  = std::dynamic_pointer_cast<Linear>(blocks["proj_in"]);
            auto proj_out = std::dynamic_pointer_cast<Linear>(blocks["proj_out"]);
            return proj_out->forward(ctx, ggml_silu(ctx->ggml_ctx, proj_in->forward(ctx, x)));
        }
    };

    struct LowRankLinear : public UnaryBlock {
        LowRankLinear(int64_t in_features, int64_t rank, int64_t out_features) {
            blocks["down"] = std::make_shared<Linear>(in_features, rank, false);
            blocks["up"]   = std::make_shared<Linear>(rank, out_features, false);
        }

        std::shared_ptr<Linear> part(const char* name) {
            return std::dynamic_pointer_cast<Linear>(blocks[name]);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
            auto down = std::dynamic_pointer_cast<Linear>(blocks["down"]);
            auto up   = std::dynamic_pointer_cast<Linear>(blocks["up"]);
            return up->forward(ctx, down->forward(ctx, x));
        }
    };

    static std::shared_ptr<UnaryBlock> make_linear(int64_t in_features, int64_t out_features, int64_t rank) {
        if (rank > 0) {
            return std::make_shared<LowRankLinear>(in_features, rank, out_features);
        }
        return std::make_shared<Linear>(in_features, out_features, false);
    }

    struct MLP : public UnaryBlock {
        int64_t ffn_hidden_size;

        MLP(int64_t hidden_size,
            int64_t ffn_hidden_size,
            int64_t fc1_rank = 0,
            int64_t fc2_rank = 0)
            : ffn_hidden_size(ffn_hidden_size) {
            blocks["fc1"] = make_linear(hidden_size, ffn_hidden_size * 2, fc1_rank);
            blocks["fc2"] = make_linear(ffn_hidden_size, hidden_size, fc2_rank);
        }

        void init_params(ggml_context* ctx,
                         const String2TensorStorage& tensors = {},
                         const std::string prefix            = "") override {
            // Block-quantized weights can also use FP16 GEMM and overflow on large activations.
            auto set_scale = [&](const std::shared_ptr<Linear>& linear, const std::string& name) {
                const auto type = get_type(prefix + name + ".weight", tensors, GGML_TYPE_F32);
                linear->set_scale(type == GGML_TYPE_F16 || ggml_is_quantized(type) ? 1.f / 128.f : 1.f);
            };
            for (const std::string name : {"fc1", "fc2"}) {
                if (auto low_rank = std::dynamic_pointer_cast<LowRankLinear>(blocks[name])) {
                    set_scale(low_rank->part("down"), name + ".down");
                    set_scale(low_rank->part("up"), name + ".up");
                } else {
                    set_scale(std::dynamic_pointer_cast<Linear>(blocks[name]), name);
                }
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
            auto fc1           = std::dynamic_pointer_cast<UnaryBlock>(blocks["fc1"]);
            auto fc2           = std::dynamic_pointer_cast<UnaryBlock>(blocks["fc2"]);
            auto forward_chunk = [&](ggml_tensor* input) {
                auto projected = fc1->forward(ctx, input);
                auto activated = ggml_swiglu(ctx->ggml_ctx, projected);
                return fc2->forward(ctx, activated);
            };

            int64_t chunk_size = x->ne[1];
            if (ctx->backend != nullptr) {
                auto buft           = ggml_backend_get_default_buffer_type(ctx->backend);
                size_t alignment    = ggml_backend_buft_get_alignment(buft);
                size_t chunk_budget = ggml_backend_buft_get_max_size(buft);
                chunk_budget -= chunk_budget % alignment;
                // Use the backend's preferred allocation size as a conservative chunk budget.
                // Matmul outputs are F32 even for quantized weights.
                size_t token_bytes = ggml_row_size(GGML_TYPE_F32, std::max(x->ne[0], 2 * ffn_hidden_size)) * x->ne[2] * x->ne[3];
                chunk_size         = static_cast<int64_t>(std::min<size_t>(chunk_size, std::max<size_t>(1, chunk_budget / token_bytes)));
#ifndef SD_USE_UPSTREAM_GGML
                // A fused projection stores only the activated half of the packed gate/up matrix.
                const size_t fused_bytes = ggml_row_size(GGML_TYPE_F32, std::max(x->ne[0], ffn_hidden_size));
                if (chunk_size < x->ne[1] && ggml_is_matrix(x) && ggml_is_contiguous(x) &&
                    size_t(x->ne[1]) <= chunk_budget / fused_bytes) {
                    auto* projected = fc1->forward(ctx, x);
                    if (sd_ggml_supports_fused_swiglu(ggml_backend_get_device(ctx->backend), projected))
                        return fc2->forward(ctx, ggml_swiglu(ctx->ggml_ctx, projected));
                }
#endif
            }
            if (chunk_size == x->ne[1]) {
                return forward_chunk(x);
            }

            std::vector<ggml_tensor*> chunks;
            ggml_ext_for_each_token_tile(ctx, x, 0, x->ne[1], chunk_size, false, [&](ggml_tensor* input, int64_t, int64_t) {
                if (!ggml_is_contiguous(input)) {
                    input = ggml_cont(ctx->ggml_ctx, input);
                }
                chunks.push_back(forward_chunk(input));
            });
            return ggml_ext_vec_concat(ctx, chunks, 1);
        }
    };

    static ggml_tensor* attention_layout(ggml_context* ctx, ggml_tensor* x) {
        x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        return ggml_reshape_3d(ctx, x, x->ne[0], x->ne[1], x->ne[2] * x->ne[3]);
    }

    static ggml_tensor* apply_partial_rope(GGMLRunnerContext* runner_ctx, ggml_tensor* x, ggml_tensor* pe) {
        return ggml_ext_rope_apply(runner_ctx, x, pe, false);
    }

    struct Attention : public GGMLBlock {
        int64_t heads;
        int64_t head_dim;
        float head_chunk_budget_gib = DEFAULT_ATTN_CHUNK_BUDGET_GIB;
        bool split_projections;

        Attention(int64_t hidden_size,
                  int64_t heads,
                  int64_t head_dim,
                  float eps,
                  const LowRankShape& ranks = {})
            : heads(heads), head_dim(head_dim), split_projections(ranks.splits_qkv()) {
            int64_t inner = heads * head_dim;
            if (split_projections) {
                blocks["q_proj"] = make_linear(hidden_size, inner, ranks.q);
                blocks["k_proj"] = make_linear(hidden_size, inner, ranks.k);
                blocks["v_proj"] = make_linear(hidden_size, inner, ranks.v);
            } else {
                blocks["qkv_proj"] = std::make_shared<Linear>(hidden_size, inner * 3, false);
            }
            blocks["q_norm"]   = std::make_shared<RMSNorm>(head_dim, eps);
            blocks["k_norm"]   = std::make_shared<RMSNorm>(head_dim, eps);
            blocks["out_proj"] = make_linear(inner, hidden_size, ranks.out);
        }

        ggml_tensor* project_packed_qkv(GGMLRunnerContext* ctx, ggml_tensor* x) {
            if (!split_projections) {
                return std::dynamic_pointer_cast<Linear>(blocks["qkv_proj"])->forward(ctx, x);
            }
            auto q = std::dynamic_pointer_cast<UnaryBlock>(blocks["q_proj"])->forward(ctx, x);
            auto k = std::dynamic_pointer_cast<UnaryBlock>(blocks["k_proj"])->forward(ctx, x);
            auto v = std::dynamic_pointer_cast<UnaryBlock>(blocks["v_proj"])->forward(ctx, x);
            return ggml_concat(ctx->ggml_ctx, ggml_concat(ctx->ggml_ctx, q, k, 0), v, 0);
        }

        ggml_tensor* packed_heads(GGMLRunnerContext* ctx, ggml_tensor* projected, int part) {
            return ggml_view_4d(ctx->ggml_ctx, projected, head_dim, heads,
                                projected->ne[1], projected->ne[2] * projected->ne[3],
                                head_dim * projected->nb[0], projected->nb[1], projected->nb[2],
                                part * heads * head_dim * projected->nb[0]);
        }

        std::vector<ggml_tensor*> split_qkv(GGMLRunnerContext* ctx, ggml_tensor* projected) {
            return {packed_heads(ctx, projected, 0), packed_heads(ctx, projected, 1), packed_heads(ctx, projected, 2)};
        }

        std::vector<ggml_tensor*> project_qkv(GGMLRunnerContext* ctx,
                                              const std::vector<ggml_tensor*>& inputs,
                                              const std::function<ggml_tensor*(ggml_tensor*, size_t)>& prepare_input = {}) {
            int64_t sequence = 0;
            for (auto input : inputs) {
                sequence += input->ne[1];
            }
            int64_t chunk_size = sequence;
            if (ctx->backend != nullptr) {
                auto buft        = ggml_backend_get_default_buffer_type(ctx->backend);
                size_t alignment = ggml_backend_buft_get_alignment(buft);
                // This is a conservative chunk budget, not an operation support limit.
                size_t chunk_budget = ggml_backend_buft_get_max_size(buft);
                chunk_budget -= chunk_budget % alignment;
                size_t token_bytes = ggml_row_size(GGML_TYPE_F32, 3 * heads * head_dim) * inputs[0]->ne[2] * inputs[0]->ne[3];
                chunk_size         = static_cast<int64_t>(std::min<size_t>(chunk_size, std::max<size_t>(1, chunk_budget / token_bytes)));
            }
            if (chunk_size == sequence) {
                ggml_tensor* projected = nullptr;
                for (size_t i = 0; i < inputs.size(); ++i) {
                    auto input = prepare_input ? prepare_input(inputs[i], i) : inputs[i];
                    auto part  = project_packed_qkv(ctx, input);
                    projected  = projected == nullptr ? part : ggml_concat(ctx->ggml_ctx, projected, part, 1);
                }
                return split_qkv(ctx, projected);
            }

            // Split Q/K/V before concatenating tokens to avoid materializing the full packed QKV.
            std::vector<ggml_tensor*> chunks[3];
            for (size_t i = 0; i < inputs.size(); ++i) {
                auto input = inputs[i];
                for (int64_t start = 0; start < input->ne[1]; start += chunk_size) {
                    auto part = ggml_ext_slice(ctx, input, 1, start, std::min(start + chunk_size, input->ne[1]), false);
                    if (!ggml_is_contiguous(part)) {
                        part = ggml_cont(ctx->ggml_ctx, part);
                    }
                    // Keep normalization/modulation adjacent to the projection's input quantization.
                    if (prepare_input) {
                        part = prepare_input(part, i);
                    }
                    auto qkv = split_qkv(ctx, project_packed_qkv(ctx, part));
                    for (int j = 0; j < 3; ++j) {
                        chunks[j].push_back(ggml_cont(ctx->ggml_ctx, qkv[j]));
                    }
                }
            }
            std::vector<ggml_tensor*> result;
            for (auto& parts : chunks) {
                result.push_back(ggml_ext_vec_concat(ctx, parts, 2));
            }
            return result;
        }

        ggml_tensor* project_output(GGMLRunnerContext* ctx, ggml_tensor* x) {
            return std::dynamic_pointer_cast<UnaryBlock>(blocks["out_proj"])->forward(ctx, x);
        }

        ggml_tensor* project_heads(GGMLRunnerContext* ctx, ggml_tensor* input, const char* name) {
            auto projected = std::dynamic_pointer_cast<UnaryBlock>(blocks[name])->forward(ctx, input);
            return ggml_reshape_4d(ctx->ggml_ctx, projected, head_dim, heads, projected->ne[1], input->ne[2]);
        }

        ggml_tensor* position_projected_heads(GGMLRunnerContext* ctx, ggml_tensor* value, ggml_tensor* pe, int64_t offset, const char* norm_name) {
            const int64_t tokens = value->ne[2];
            const int64_t batch  = value->ne[3];
            auto rope            = ggml_ext_slice(ctx, pe, 3, offset, offset + tokens, false);
            auto norm            = std::dynamic_pointer_cast<RMSNorm>(blocks[norm_name]);
            auto positioned      = apply_partial_rope(ctx, norm->forward(ctx, value), rope);
            return ggml_reshape_4d(ctx->ggml_ctx, positioned, head_dim, tokens, heads, batch);
        }

        GGMLAttentionKV project_kv(GGMLRunnerContext* ctx, ggml_tensor* input, ggml_tensor* pe, int64_t offset) {
            ggml_tensor* key;
            ggml_tensor* value;
            if (split_projections) {
                key   = project_heads(ctx, input, "k_proj");
                value = project_heads(ctx, input, "v_proj");
            } else {
                const int64_t inner = head_dim * heads;
                auto linear         = std::dynamic_pointer_cast<Linear>(blocks["qkv_proj"]);
                auto kv             = linear->forward_rows(ctx, input, inner, 3 * inner);
                key                 = packed_heads(ctx, kv, 0);
                value               = packed_heads(ctx, kv, 1);
            }
            return {position_projected_heads(ctx, key, pe, offset, "k_norm"), value};
        }

        ggml_tensor* project_query(GGMLRunnerContext* ctx, ggml_tensor* input, ggml_tensor* pe, int64_t offset) {
            if (split_projections) {
                return position_projected_heads(ctx, project_heads(ctx, input, "q_proj"), pe, offset, "q_norm");
            }
            auto linear = std::dynamic_pointer_cast<Linear>(blocks["qkv_proj"]);
            auto query  = packed_heads(ctx, linear->forward_rows(ctx, input, 0, head_dim * heads), 0);
            return position_projected_heads(ctx, query, pe, offset, "q_norm");
        }

        ggml_tensor* attend(GGMLRunnerContext* ctx,
                            const std::vector<ggml_tensor*>& qkv,
                            ggml_tensor* pe,
                            int64_t exact_prefix = -1) {
            // Budget one F32 Q/K tensor per group, not the full attention working set.
            const double head_bytes  = double(ggml_row_size(GGML_TYPE_F32, head_dim)) * qkv[0]->ne[2] * qkv[0]->ne[3];
            const int64_t head_chunk = head_chunk_budget_gib > 0
                                           ? static_cast<int64_t>(std::clamp(double(head_chunk_budget_gib) * (1024ULL * 1024 * 1024) / head_bytes,
                                                                             1.0, double(heads)))
                                           : heads;
            if (head_chunk < heads) {
                std::vector<ggml_tensor*> outputs;
                for (int64_t start = 0; start < heads; start += head_chunk) {
                    std::vector<ggml_tensor*> part;
                    for (auto tensor : qkv) {
                        part.push_back(ggml_ext_slice(ctx, tensor, 1, start, std::min(start + head_chunk, heads), false));
                    }
                    outputs.push_back(attend_heads(ctx, part, pe, exact_prefix));
                    // Keep each head group's temporaries out of the concatenation tree's live set.
                    ctx->expand_graph(outputs.back());
                }
                return ggml_ext_vec_concat(ctx, outputs, 0);
            }
            return attend_heads(ctx, qkv, pe, exact_prefix);
        }

        ggml_tensor* attend_heads(GGMLRunnerContext* ctx,
                                  const std::vector<ggml_tensor*>& qkv,
                                  ggml_tensor* pe,
                                  int64_t exact_prefix) {
            auto q_norm = std::dynamic_pointer_cast<RMSNorm>(blocks["q_norm"]);
            auto k_norm = std::dynamic_pointer_cast<RMSNorm>(blocks["k_norm"]);
            auto q      = qkv[0];
            auto k      = qkv[1];
            auto v      = qkv[2];
            q           = q_norm->forward(ctx, q);
            k           = k_norm->forward(ctx, k);
            if (pe != nullptr) {
                q = apply_partial_rope(ctx, q, pe);
                k = apply_partial_rope(ctx, k, pe);
            } else {
                q = attention_layout(ctx->ggml_ctx, q);
                k = attention_layout(ctx->ggml_ctx, k);
            }
            const int64_t group_heads = v->ne[1];
            const bool sparse         = ctx->attn_type == SDAttentionType::SOL || ctx->attn_type == SDAttentionType::SPARK;
            const auto attn_type      = sparse && exact_prefix < 0 ? SDAttentionType::FLASH : ctx->attn_type;
            auto out                  = ggml_ext_attention_ext(ctx,
                                                               q,
                                                               k,
                                                               v,
                                                               group_heads,
                                                               nullptr,
                                                               true,
                                                               attn_type,
                                                               1.f / 128.f,
                                                               nullptr,
                                                               exact_prefix);
            return out;
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* pe = nullptr) {
            return project_output(ctx, attend(ctx, project_qkv(ctx, {x}), pe));
        }
    };

    struct TokenRefinerBlock : public GGMLBlock {
        TokenRefinerBlock(const Config& config) {
            blocks["norm1"] = std::make_shared<RMSNorm>(config.hidden_size, config.norm_eps);
            blocks["norm2"] = std::make_shared<RMSNorm>(config.hidden_size, config.norm_eps);
            blocks["attn"]  = std::make_shared<Attention>(config.hidden_size,
                                                          config.num_attention_heads,
                                                          config.attention_head_dim,
                                                          config.qk_norm_eps);
            blocks["mlp"]   = std::make_shared<MLP>(config.hidden_size, config.ffn_hidden_size);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto norm1 = std::dynamic_pointer_cast<RMSNorm>(blocks["norm1"]);
            auto norm2 = std::dynamic_pointer_cast<RMSNorm>(blocks["norm2"]);
            auto attn  = std::dynamic_pointer_cast<Attention>(blocks["attn"]);
            auto mlp   = std::dynamic_pointer_cast<MLP>(blocks["mlp"]);
            x          = ggml_add(ctx->ggml_ctx, x, attn->forward(ctx, norm1->forward(ctx, x)));
            return ggml_add(ctx->ggml_ctx, x, mlp->forward(ctx, norm2->forward(ctx, x)));
        }
    };

    struct TokenRefiner : public GGMLBlock {
        int64_t num_layers;

        explicit TokenRefiner(const Config& config)
            : num_layers(config.token_refiner_num_layers) {
            for (int64_t i = 0; i < num_layers; ++i) {
                blocks["blocks." + std::to_string(i)] = std::make_shared<TokenRefinerBlock>(config);
            }
            blocks["final_norm"] = std::make_shared<RMSNorm>(config.hidden_size, config.final_norm_eps);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            for (int64_t i = 0; i < num_layers; ++i) {
                auto block = std::dynamic_pointer_cast<TokenRefinerBlock>(blocks["blocks." + std::to_string(i)]);
                x          = block->forward(ctx, x);
                sd::ggml_graph_cut::mark_graph_cut(x,
                                                   "minimax_h3.token_refiner.blocks." + std::to_string(i),
                                                   "hidden_states");
            }
            return std::dynamic_pointer_cast<RMSNorm>(blocks["final_norm"])->forward(ctx, x);
        }
    };

    struct AdaLayerNormModulation : public GGMLBlock {
        int64_t hidden_size;
        int expand;
        int modalities;
        bool apply_silu;

        AdaLayerNormModulation(int64_t time_dim,
                               int64_t hidden_size,
                               int expand,
                               int modalities,
                               bool apply_silu,
                               bool force_f32)
            : hidden_size(hidden_size),
              expand(expand),
              modalities(modalities),
              apply_silu(apply_silu) {
            blocks["linear"] = std::make_shared<Linear>(time_dim,
                                                        hidden_size * expand * modalities,
                                                        true,
                                                        force_f32);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* t_emb) {
            if (apply_silu) {
                t_emb = ggml_silu(ctx->ggml_ctx, t_emb);
            }
            return std::dynamic_pointer_cast<Linear>(blocks["linear"])->forward(ctx, t_emb);
        }
    };

    struct TokenModulationSpan {
        int64_t start;
        int64_t end;
        int64_t modulation_row;
    };

    enum class SequenceKind {
        TEXT,
        CONDITION_VIDEO,
        CONDITION_AUDIO,
        TARGET_AUDIO,
        TARGET_VIDEO,
    };

    struct SequenceSegment {
        int64_t start;
        int64_t end;
        SequenceKind kind;
        int32_t source_index = -1;
    };

    static std::vector<ggml_tensor*> modulation_row(GGMLRunnerContext* runner_ctx,
                                                    ggml_tensor* projection,
                                                    int64_t hidden_size,
                                                    int expand,
                                                    int modalities,
                                                    int64_t row) {
        auto ctx              = runner_ctx->ggml_ctx;
        int64_t timestep_rows = projection->ne[1];
        auto reshaped         = ggml_reshape_2d(ctx,
                                                projection,
                                                hidden_size * expand,
                                                timestep_rows * modalities);
        auto selected         = ggml_ext_slice(runner_ctx, reshaped, 1, row, row + 1, false);
        return ggml_ext_chunk(runner_ctx, selected, expand, 0, false);
    }

    struct TransformerBlock : public GGMLBlock {
        Config config;

        TransformerBlock(const Config& config, const LowRankShape& ranks)
            : config(config) {
            blocks["norm1"]      = std::make_shared<RMSNorm>(config.hidden_size, config.norm_eps);
            blocks["norm2"]      = std::make_shared<RMSNorm>(config.hidden_size, config.norm_eps);
            blocks["attn"]       = std::make_shared<Attention>(config.hidden_size,
                                                               config.num_attention_heads,
                                                               config.attention_head_dim,
                                                               config.qk_norm_eps,
                                                               ranks);
            blocks["mlp"]        = std::make_shared<MLP>(config.hidden_size,
                                                         config.ffn_hidden_size,
                                                         ranks.fc1,
                                                         ranks.fc2);
            blocks["adaln_proj"] = std::make_shared<AdaLayerNormModulation>(config.time_embed_dim,
                                                                            config.hidden_size,
                                                                            6,
                                                                            3,
                                                                            !config.uses_adaln_curves(),
                                                                            config.uses_adaln_curves());
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* t_emb,
                             const std::vector<TokenModulationSpan>& segments,
                             ggml_tensor* pe,
                             ggml_tensor* token_indices,
                             ggml_tensor* modulation_indices,
                             int64_t tile_rows,
                             int64_t exact_prefix,
                             const std::string& block_name) {
            auto norm1 = std::dynamic_pointer_cast<RMSNorm>(blocks["norm1"]);
            auto norm2 = std::dynamic_pointer_cast<RMSNorm>(blocks["norm2"]);
            auto attn  = std::dynamic_pointer_cast<Attention>(blocks["attn"]);
            auto mlp   = std::dynamic_pointer_cast<MLP>(blocks["mlp"]);
            auto adaln = std::dynamic_pointer_cast<AdaLayerNormModulation>(blocks["adaln_proj"]);
            auto mods  = adaln->forward(ctx, t_emb);

#ifndef SD_USE_UPSTREAM_GGML
            if (modulation_indices) {
                // Keep the six compact tables outside the projection chains so
                // fused kernels can look up the modulation row directly.
                ctx->expand_graph(x);
                ggml_tensor* tables[6];
                const size_t row_bytes = config.hidden_size * sizeof(float);
                GGML_ASSERT(mods->type == GGML_TYPE_F32 && ggml_is_contiguous(mods));
                for (int i = 0; i < 6; ++i) {
                    tables[i] = ggml_view_2d(ctx->ggml_ctx, mods, config.hidden_size, mods->ne[1] * 3, 6 * row_bytes, i * row_bytes);
                    ctx->expand_graph(tables[i]);
                }
                auto indexed = [&](ggml_tensor* value, int i, ggml_tensor* residual = nullptr) {
                    ggml_tensor* sources[] = {value, tables[i], residual ? residual : tables[i - 1], modulation_indices};
                    return ggml_ext_op_create(ctx->ggml_ctx, sd_ggml_indexed_modulation_op(residual != nullptr), sources, 4, nullptr);
                };
                auto input  = indexed(norm1->forward(ctx, x), 1);
                auto qkv    = attn->project_qkv(ctx, {input});
                auto proj   = attn->project_output(ctx, attn->attend(ctx, qkv, pe, exact_prefix));
                auto res    = indexed(proj, 2, x);
                auto hidden = indexed(norm2->forward(ctx, res), 4);
                return indexed(mlp->forward(ctx, hidden), 5, res);
            }
#endif

            std::vector<std::vector<ggml_tensor*>> rows;
            std::vector<ggml_tensor*> inputs;
            for (const auto& segment : segments) {
                rows.push_back(modulation_row(ctx, mods, config.hidden_size,
                                              6, 3, segment.modulation_row));
                inputs.push_back(ggml_ext_slice(ctx, x, 1, segment.start, segment.end, false));
            }
            auto modulate = [&](ggml_tensor* value, const std::vector<ggml_tensor*>& row, int shift, int scale) {
                return ggml_ext_modulate(ctx, value, row[shift], row[scale]);
            };
            auto prepare_input = [&](ggml_tensor* input, size_t i) {
                return modulate(norm1->forward(ctx, input), rows[i], 0, 1);
            };
            if (token_indices != nullptr) {
                GGML_ASSERT(x->ne[2] == 1 && x->ne[3] == 1);
                // Keeps H3 K/V activations inside FP16 range in the shared K/V buffers.
                constexpr float tiled_kv_scale = 1.f / 128.f;
                auto residual                  = x;
                ggml_ext_flash_attention_tiled(
                    ctx, inputs, token_indices, attn->head_dim, attn->heads, tile_rows, tiled_kv_scale,
                    [&](const GGMLAttentionTile& tile) {
                        auto input = prepare_input(tile.input, tile.input_index);
                        return attn->project_kv(ctx, input, pe, tile.sequence_offset);
                    },
                    [&](const GGMLAttentionTile& tile) {
                        auto input = prepare_input(tile.input, tile.input_index);
                        return attn->project_query(ctx, input, pe, tile.sequence_offset);
                    },
                    [&](const GGMLAttentionTile& tile, ggml_tensor* attended) {
                        auto projected = attn->project_output(ctx, attended);
                        auto updated   = ggml_add(ctx->ggml_ctx, tile.input, ggml_mul(ctx->ggml_ctx, projected, rows[tile.input_index][2]));
                        // Writing x in place relies on single-backend execution in graph order:
                        // K/V are complete, and this tile consumes the last use of these input rows.
                        residual = ggml_set_rows(ctx->ggml_ctx, residual, updated, tile.indices);
                        return residual;
                    });
                // Keep K/V construction and query tiles together while the input residual is updated in place.
                const auto attention_group = block_name + ".attn";
                sd::ggml_graph_cut::mark_graph_cut(mods, attention_group, "mods");
                sd::ggml_graph_cut::mark_graph_cut(residual, attention_group, "residual");

                std::vector<ggml_tensor*> tiles;
                for (size_t i = 0; i < segments.size(); ++i) {
                    const auto& segment = segments[i];
                    ggml_ext_for_each_token_tile(ctx, residual, segment.start, segment.end, tile_rows, false, [&](ggml_tensor* input, int64_t, int64_t) {
                        auto h = modulate(norm2->forward(ctx, input), rows[i], 3, 4);
                        tiles.push_back(ggml_add(ctx->ggml_ctx, input, ggml_mul(ctx->ggml_ctx, mlp->forward(ctx, h), rows[i][5])));
                        ctx->expand_graph(tiles.back());
                    });
                }
                return ggml_ext_vec_concat(ctx, tiles, 1);
            }
            auto qkv      = attn->project_qkv(ctx, inputs, prepare_input);
            auto attended = attn->attend(ctx, qkv, pe, exact_prefix);
            std::vector<ggml_tensor*> projections;
            for (const auto& segment : segments) {
                auto part = ggml_ext_slice(ctx, attended, 1, segment.start, segment.end, false);
                projections.push_back(attn->project_output(ctx, part));
            }
            ggml_tensor* output = nullptr;
            for (size_t i = 0; i < segments.size(); ++i) {
                auto residual = ggml_add(ctx->ggml_ctx, inputs[i],
                                         ggml_mul(ctx->ggml_ctx, projections[i], rows[i][2]));
                auto h        = modulate(norm2->forward(ctx, residual), rows[i], 3, 4);
                h             = ggml_add(ctx->ggml_ctx, residual, ggml_mul(ctx->ggml_ctx, mlp->forward(ctx, h), rows[i][5]));
                output        = output == nullptr ? h : ggml_concat(ctx->ggml_ctx, output, h, 1);
            }
            return output;
        }
    };

    static std::array<float, 6> pdd_head_weights(float sigma, float sigma_next) {
        auto nearest = [](float value) {
            size_t index = 0;
            for (size_t i = 1; i < pdd_sigmas.size(); ++i) {
                if (std::abs(pdd_sigmas[i] - value) < std::abs(pdd_sigmas[index] - value)) {
                    index = i;
                }
            }
            return index;
        };
        const size_t start = std::min(nearest(sigma), pdd_sigmas.size() - 2);
        const size_t stop  = std::max(nearest(sigma_next), start + 1);
        std::array<float, 6> weights{};
        // Comfy checkpoints keep head zero as the base and store offsets in the remaining heads.
        weights[0] = 1.f;
        for (size_t i = std::max<size_t>(start, 1); i < stop; ++i) {
            weights[i] = (pdd_sigmas[i] - pdd_sigmas[i + 1]) / (pdd_sigmas[start] - pdd_sigmas[stop]);
        }
        return weights;
    }

    struct FinalLayer : public GGMLBlock {
        Config config;

        explicit FinalLayer(const Config& config)
            : config(config) {
            int64_t video_dim    = config.video_latent_channels * config.patch_t * config.patch_h * config.patch_w;
            blocks["norm"]       = std::make_shared<RMSNorm>(config.hidden_size, config.final_norm_eps);
            blocks["adaln_proj"] = std::make_shared<AdaLayerNormModulation>(config.time_embed_dim,
                                                                            config.hidden_size,
                                                                            2,
                                                                            1,
                                                                            !config.uses_adaln_curves(),
                                                                            config.uses_adaln_curves());
            blocks["video_out"] =
                std::make_shared<Linear>(config.hidden_size, video_dim * config.pdd_num_inference_steps, true, true);
            if (config.audio_latent_channels > 0) {
                blocks["audio_out"] = std::make_shared<Linear>(config.hidden_size, config.audio_latent_channels, true, true);
            }
        }

        std::pair<ggml_tensor*, ggml_tensor*> forward(GGMLRunnerContext* ctx,
                                                      ggml_tensor* x,
                                                      ggml_tensor* t_emb,
                                                      const TokenModulationSpan& video,
                                                      const TokenModulationSpan& audio,
                                                      float sigma,
                                                      float sigma_next) {
            auto norm      = std::dynamic_pointer_cast<RMSNorm>(blocks["norm"]);
            auto adaln     = std::dynamic_pointer_cast<AdaLayerNormModulation>(blocks["adaln_proj"]);
            auto video_out = std::dynamic_pointer_cast<Linear>(blocks["video_out"]);
            auto mods      = adaln->forward(ctx, t_emb);
            auto apply     = [&](const TokenModulationSpan& segment) {
                auto row   = modulation_row(ctx, mods, config.hidden_size, 2, 1, segment.modulation_row);
                auto value = norm->forward(ctx, ggml_ext_slice(ctx, x, 1, segment.start, segment.end, false));
                return ggml_add(ctx->ggml_ctx,
                                ggml_add(ctx->ggml_ctx, value, ggml_mul(ctx->ggml_ctx, value, row[1])),
                                row[0]);
            };
            auto prediction = video_out->forward(ctx, apply(video));
            if (config.pdd_num_inference_steps > 1) {
                GGML_ASSERT(std::isfinite(sigma_next));
                auto weights      = pdd_head_weights(sigma, sigma_next);
                const int64_t dim = prediction->ne[0] / config.pdd_num_inference_steps;
                auto blended      = ggml_ext_scale(ctx, ggml_ext_slice(ctx, prediction, 0, 0, dim), weights[0]);
                for (int64_t i = 1; i < config.pdd_num_inference_steps; ++i) {
                    if (weights[i] != 0.f) {
                        auto offset = ggml_ext_slice(ctx, prediction, 0, i * dim, (i + 1) * dim);
                        blended     = ggml_add(ctx->ggml_ctx, blended, ggml_ext_scale(ctx, offset, weights[i]));
                    }
                }
                prediction = blended;
            }
            ggml_tensor* audio_prediction = nullptr;
            if (config.audio_latent_channels > 0) {
                audio_prediction = std::dynamic_pointer_cast<Linear>(blocks["audio_out"])->forward(ctx, apply(audio));
            }
            return {prediction, audio_prediction};
        }
    };

    struct MiniMaxH3Transformer3DModel : public GGMLBlock {
        Config config;

        explicit MiniMaxH3Transformer3DModel(const Config& config)
            : config(config) {
            int64_t video_dim          = config.video_latent_channels * config.patch_t * config.patch_h * config.patch_w;
            blocks["video_patch_proj"] = std::make_shared<Linear>(video_dim, config.hidden_size, true, true);
            if (config.audio_latent_channels > 0) {
                blocks["audio_patch_proj"] = std::make_shared<Linear>(config.audio_latent_channels, config.hidden_size, true, true);
            }
            blocks["condition_proj"] = std::make_shared<Linear>(config.text_dim, config.hidden_size, true);
            if (!config.uses_adaln_curves()) {
                blocks["time_embedder"] = std::make_shared<TimeEmbedder>(config.timestep_input_dim,
                                                                         config.time_embed_hidden_size,
                                                                         config.time_embed_dim);
                if (config.two_time) {
                    blocks["endpoint_time_embedder"] = std::make_shared<TimeEmbedder>(config.timestep_input_dim,
                                                                                      config.time_embed_hidden_size,
                                                                                      config.time_embed_dim);
                }
            }
            blocks["token_refiner"] = std::make_shared<TokenRefiner>(config);
            for (int64_t i = 0; i < config.num_layers; ++i) {
                blocks["blocks." + std::to_string(i)] =
                    std::make_shared<TransformerBlock>(config, config.block_ranks.empty() ? LowRankShape{} : config.block_ranks[static_cast<size_t>(i)]);
            }
            blocks["final_layer"] = std::make_shared<FinalLayer>(config);
        }

        void init_params(ggml_context* ctx,
                         const String2TensorStorage& tensors = {},
                         const std::string prefix            = "") override {
            GGMLBlock::init_params(ctx, tensors, prefix);
            params["rope.inv_freq"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config.rope_inv_freq_len);
            if (config.two_time) {
                params["hyperflow_gate"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
            }
            if (config.uses_adaln_curves()) {
                params["adaln_t_table"] = ggml_new_tensor_2d(ctx,
                                                             GGML_TYPE_F32,
                                                             config.time_embed_dim,
                                                             config.adaln_curve_grid);
            }
        }

        ggml_tensor* refine_context(GGMLRunnerContext* ctx, ggml_tensor* context) {
            if (context->ne[0] == config.hidden_size) {
                return context;
            }
            GGML_ASSERT(context->ne[0] == config.text_dim);
            auto condition_proj = std::dynamic_pointer_cast<Linear>(blocks["condition_proj"]);
            auto token_refiner  = std::dynamic_pointer_cast<TokenRefiner>(blocks["token_refiner"]);
            auto projected      = condition_proj->forward(ctx, context);
            if (projected->op == GGML_OP_ADD && projected->view_src == projected->src[0]) {
                // Give the cut an independent output that can be bound to the cache before execution.
                projected = ggml_add(ctx->ggml_ctx, projected->src[0], projected->src[1]);
            }
            sd::ggml_graph_cut::mark_graph_cut(projected,
                                               "minimax_h3.condition_proj",
                                               "hidden_states");
            return token_refiner->forward(ctx, projected);
        }

        ggml_tensor* time_embedding(GGMLRunnerContext* ctx,
                                    ggml_tensor* timestep_features,
                                    ggml_tensor* endpoint_features,
                                    ggml_tensor* curve_indices,
                                    ggml_tensor* curve_upper_indices,
                                    ggml_tensor* curve_fractions) {
            if (!config.uses_adaln_curves()) {
                auto current = std::dynamic_pointer_cast<TimeEmbedder>(blocks["time_embedder"])->forward(ctx, timestep_features);
                if (!config.two_time) {
                    return current;
                }
                GGML_ASSERT(endpoint_features != nullptr);
                auto endpoint = std::dynamic_pointer_cast<TimeEmbedder>(blocks["endpoint_time_embedder"])
                                    ->forward(ctx, endpoint_features);
                auto delta    = ggml_mul(ctx->ggml_ctx, ggml_sub(ctx->ggml_ctx, endpoint, current), params["hyperflow_gate"]);
                return ggml_add(ctx->ggml_ctx, current, delta);
            }
            auto lower = ggml_get_rows(ctx->ggml_ctx, params["adaln_t_table"], curve_indices);
            auto upper = ggml_get_rows(ctx->ggml_ctx, params["adaln_t_table"], curve_upper_indices);
            return ggml_add(ctx->ggml_ctx,
                            lower,
                            ggml_mul(ctx->ggml_ctx,
                                     ggml_sub(ctx->ggml_ctx, upper, lower),
                                     curve_fractions));
        }

        ggml_tensor* build_rope(GGMLRunnerContext* ctx,
                                ggml_tensor* position_ids) {
            auto inv            = ggml_reshape_2d(ctx->ggml_ctx,
                                                  params["rope.inv_freq"],
                                                  config.rope_inv_freq_len,
                                                  1);
            ggml_tensor* angles = nullptr;
            for (int axis = 0; axis < 3; ++axis) {
                auto pos          = ggml_ext_slice(ctx, position_ids, 0, axis, axis + 1);
                auto expanded_inv = ggml_repeat_4d(ctx->ggml_ctx,
                                                   inv,
                                                   inv->ne[0],
                                                   pos->ne[1],
                                                   1,
                                                   1);
                auto a            = ggml_mul(ctx->ggml_ctx, expanded_inv, pos);
                angles            = angles == nullptr ? a : ggml_concat(ctx->ggml_ctx, angles, a, 0);
            }
            auto c  = ggml_reshape_4d(ctx->ggml_ctx, ggml_cos(ctx->ggml_ctx, angles), 1, angles->ne[0], angles->ne[1], 1);
            auto s  = ggml_reshape_4d(ctx->ggml_ctx, ggml_sin(ctx->ggml_ctx, angles), 1, angles->ne[0], angles->ne[1], 1);
            auto ns = ggml_neg(ctx->ggml_ctx, s);
            auto pe = ggml_concat(ctx->ggml_ctx, c, ns, 0);
            pe      = ggml_concat(ctx->ggml_ctx, pe, s, 0);
            pe      = ggml_concat(ctx->ggml_ctx, pe, c, 0);
            sd::ggml_graph_cut::mark_graph_cut(pe, "minimax_h3.prelude", "rope");
            return ggml_reshape_4d(ctx->ggml_ctx, pe, 2, 2, angles->ne[0], angles->ne[1]);
        }

        std::pair<ggml_tensor*, ggml_tensor*> forward(GGMLRunnerContext* ctx,
                                                      ggml_tensor* video,
                                                      ggml_tensor* audio,
                                                      ggml_tensor* context,
                                                      const std::vector<ggml_tensor*>& condition_videos,
                                                      const std::vector<ggml_tensor*>& condition_audios,
                                                      ggml_tensor* position_ids,
                                                      ggml_tensor* timestep_features,
                                                      ggml_tensor* endpoint_features,
                                                      ggml_tensor* curve_indices,
                                                      ggml_tensor* curve_upper_indices,
                                                      ggml_tensor* curve_fractions,
                                                      const std::vector<TokenModulationSpan>& segments,
                                                      const std::vector<SequenceSegment>& sequence_segments,
                                                      ggml_tensor* token_indices,
                                                      ggml_tensor* modulation_indices,
                                                      int64_t tile_rows,
                                                      const TokenModulationSpan& video_segment,
                                                      const TokenModulationSpan& audio_segment,
                                                      float sigma,
                                                      float sigma_next) {
            auto video_proj = std::dynamic_pointer_cast<Linear>(blocks["video_patch_proj"]);

            std::vector<std::pair<int64_t, int64_t>> condition_video_ranges;
            ggml_tensor* video_rows = nullptr;
            int64_t video_offset    = 0;
            for (auto condition : condition_videos) {
                auto rows = DiT::patchify_3d(ctx,
                                             condition,
                                             config.patch_t,
                                             config.patch_h,
                                             config.patch_w,
                                             1,
                                             true);
                condition_video_ranges.push_back({video_offset, video_offset + rows->ne[1]});
                video_offset += rows->ne[1];
                video_rows = video_rows == nullptr ? rows : ggml_concat(ctx->ggml_ctx, video_rows, rows, 1);
            }
            auto target_video_rows                         = DiT::patchify_3d(ctx,
                                                                              video,
                                                                              config.patch_t,
                                                                              config.patch_h,
                                                                              config.patch_w,
                                                                              1,
                                                                              true);
            std::pair<int64_t, int64_t> target_video_range = {video_offset, video_offset + target_video_rows->ne[1]};
            video_rows                                     = video_rows == nullptr ? target_video_rows
                                                                                   : ggml_concat(ctx->ggml_ctx, video_rows, target_video_rows, 1);
            auto video_embeds                              = video_proj->forward(ctx, video_rows);

            auto pack_audio_rows = [&](ggml_tensor* value) {
                value = ggml_cont(ctx->ggml_ctx, ggml_ext_torch_permute(ctx, value, 2, 0, 1, 3));
                return ggml_reshape_3d(ctx->ggml_ctx,
                                       value,
                                       value->ne[0],
                                       value->ne[1] * value->ne[2],
                                       value->ne[3]);
            };
            std::vector<std::pair<int64_t, int64_t>> condition_audio_ranges;
            ggml_tensor* audio_rows = nullptr;
            int64_t audio_offset    = 0;
            for (auto condition : condition_audios) {
                auto rows = pack_audio_rows(condition);
                condition_audio_ranges.push_back({audio_offset, audio_offset + rows->ne[1]});
                audio_offset += rows->ne[1];
                audio_rows = audio_rows == nullptr ? rows : ggml_concat(ctx->ggml_ctx, audio_rows, rows, 1);
            }
            std::pair<int64_t, int64_t> target_audio_range{};
            ggml_tensor* audio_embeds = nullptr;
            if (audio != nullptr) {
                audio              = pack_audio_rows(audio);
                target_audio_range = {audio_offset, audio_offset + audio->ne[1]};
                audio_rows         = audio_rows == nullptr ? audio : ggml_concat(ctx->ggml_ctx, audio_rows, audio, 1);
                audio_embeds       = std::dynamic_pointer_cast<Linear>(blocks["audio_patch_proj"])->forward(ctx, audio_rows);
            }
            ggml_tensor* h = nullptr;
            auto append    = [&](ggml_tensor* value) {
                h = h == nullptr ? value : ggml_concat(ctx->ggml_ctx, h, value, 1);
            };
            for (const auto& sequence : sequence_segments) {
                if (sequence.kind == SequenceKind::TEXT) {
                    append(context);
                } else if (sequence.kind == SequenceKind::CONDITION_VIDEO) {
                    GGML_ASSERT(sequence.source_index >= 0 &&
                                sequence.source_index < static_cast<int32_t>(condition_video_ranges.size()));
                    auto range = condition_video_ranges[static_cast<size_t>(sequence.source_index)];
                    append(ggml_ext_slice(ctx, video_embeds, 1, range.first, range.second));
                } else if (sequence.kind == SequenceKind::CONDITION_AUDIO) {
                    GGML_ASSERT(sequence.source_index >= 0 &&
                                sequence.source_index < static_cast<int32_t>(condition_audio_ranges.size()));
                    auto range = condition_audio_ranges[static_cast<size_t>(sequence.source_index)];
                    append(ggml_ext_slice(ctx, audio_embeds, 1, range.first, range.second));
                } else if (sequence.kind == SequenceKind::TARGET_AUDIO) {
                    append(ggml_ext_slice(ctx,
                                          audio_embeds,
                                          1,
                                          target_audio_range.first,
                                          target_audio_range.second, false));
                } else {
                    append(ggml_ext_slice(ctx,
                                          video_embeds,
                                          1,
                                          target_video_range.first,
                                          target_video_range.second, false));
                }
            }
            GGML_ASSERT(h != nullptr);
            // Keep input packing out of the first transformer block's workspace.
            sd::ggml_graph_cut::mark_graph_cut(h, "minimax_h3.prelude", "hidden_states");

            auto t_emb = time_embedding(ctx,
                                        timestep_features,
                                        endpoint_features,
                                        curve_indices,
                                        curve_upper_indices,
                                        curve_fractions);
            sd::ggml_graph_cut::mark_graph_cut(t_emb, "minimax_h3.prelude", "t_emb");
            auto pe = build_rope(ctx, position_ids);
            if (modulation_indices) {
                modulation_indices = ggml_cont(ctx->ggml_ctx, modulation_indices);
                sd::ggml_graph_cut::mark_graph_cut(modulation_indices, "minimax_h3.prelude", "modulation_indices");
            }
            for (int64_t i = 0; i < config.num_layers; ++i) {
                const auto name = "blocks." + std::to_string(i);
                auto block      = std::dynamic_pointer_cast<TransformerBlock>(blocks[name]);
                const auto cut  = "minimax_h3." + name;
                h               = block->forward(ctx, h, t_emb, segments, pe, token_indices, modulation_indices, tile_rows, video_segment.start, cut);
                sd::ggml_graph_cut::mark_graph_cut(h, cut, "hidden_states");
            }

            auto final_layer = std::dynamic_pointer_cast<FinalLayer>(blocks["final_layer"]);
            auto output      = final_layer->forward(ctx, h, t_emb, video_segment, audio_segment, sigma, sigma_next);
            auto video_out   = DiT::unpatchify_3d(ctx,
                                                  output.first,
                                                  video->ne[2] / config.patch_t,
                                                  video->ne[1] / config.patch_h,
                                                  video->ne[0] / config.patch_w,
                                                  config.patch_t,
                                                  config.patch_h,
                                                  config.patch_w,
                                                  true);
            video_out        = ggml_ext_scale(ctx, video_out, -1.f);
            if (audio == nullptr) {
                return {video_out, nullptr};
            }
            auto audio_out = ggml_reshape_4d(ctx->ggml_ctx,
                                             output.second,
                                             config.audio_latent_channels,
                                             audio->ne[1] / 2,
                                             2,
                                             audio->ne[2]);
            audio_out      = ggml_cont(ctx->ggml_ctx, ggml_ext_torch_permute(ctx, audio_out, 1, 2, 0, 3));
            audio_out      = ggml_ext_scale(ctx, audio_out, -1.f);
            return {video_out, audio_out};
        }
    };

    struct PackedSequenceLayout {
        std::vector<float> positions;
        std::vector<TokenModulationSpan> segments;
        std::vector<SequenceSegment> sequence_segments;
        TokenModulationSpan video_segment{};
        TokenModulationSpan audio_segment{};
        // (t, r) rows of the modulation table; r == t for single-time checkpoints.
        std::vector<float> timesteps;
        std::vector<float> endpoints;
    };

    static float video_span(int64_t frame) {
        static const int spans[5] = {1, 4, 4, 4, 4};
        return FRAME_RESCALE * spans[frame % 5];
    }

    static std::vector<float> spatial_axis(int64_t dim,
                                           float sqrt_area) {
        int64_t count = dim / 2;
        float ratio   = static_cast<float>(dim) / sqrt_area;
        std::vector<float> result(static_cast<size_t>(count));
        for (int64_t i = 0; i < count; ++i) {
            result[static_cast<size_t>(i)] =
                (static_cast<float>(i) * (ratio / count) + (1.f - ratio) * 0.5f) * 32.f;
        }
        return result;
    }

    static PackedSequenceLayout build_layout(int64_t text_len,
                                             int64_t latent_t,
                                             int64_t latent_h,
                                             int64_t latent_w,
                                             int64_t audio_t,
                                             const std::vector<sd::Tensor<float>>& condition_videos,
                                             const std::vector<sd::Tensor<float>>& condition_audios,
                                             const sd::Tensor<int32_t>& keyframe_indices,
                                             const std::vector<MiniMaxH3ReferenceBlock>& reference_blocks,
                                             const sd::Tensor<int32_t>& text_tags,
                                             float video_t,
                                             float audio_timestep,
                                             float video_r,
                                             float audio_r) {
        PackedSequenceLayout layout;
        float sqrt_area    = std::sqrt(static_cast<float>(latent_h * latent_w));
        auto h_axis        = spatial_axis(latent_h, sqrt_area);
        auto w_axis        = spatial_axis(latent_w, sqrt_area);
        int64_t frame_rows = static_cast<int64_t>(h_axis.size() * w_axis.size());
        int64_t row        = 0;

        auto append_position = [&](float t, float h, float w) {
            layout.positions.push_back(t);
            layout.positions.push_back(h);
            layout.positions.push_back(w);
        };
        for (int64_t i = 0; i < text_len; ++i) {
            append_position(static_cast<float>(i), 0.f, 0.f);
        }
        layout.sequence_segments.push_back({0, text_len, SequenceKind::TEXT});

        // Keep the modulation shape stable even when schedules coincide or references are absent.
        constexpr int video_time_row           = 0;
        constexpr int audio_time_row           = 1;
        constexpr int condition_time_row       = 2;
        constexpr int audio_condition_time_row = 3;
        // Conditions stay at their own noise level, so their endpoint equals their timestep.
        const float condition_t       = std::max(video_t, VISUAL_COND_TIMESTEP);
        const float audio_condition_t = std::max(audio_timestep, 1.f);
        layout.timesteps              = {video_t, audio_timestep, condition_t, audio_condition_t};
        layout.endpoints              = {video_r, audio_r, condition_t, audio_condition_t};

        int64_t run_start = 0;
        int current_tag   = text_tags.empty() ? 1 : text_tags[0];
        for (int64_t i = 1; i <= text_len; ++i) {
            int tag = i < text_len ? (text_tags.empty() ? 1 : text_tags[i]) : -1;
            if (i == text_len || tag != current_tag) {
                layout.segments.push_back({run_start,
                                           i,
                                           video_time_row * 3 + current_tag});
                run_start   = i;
                current_tag = tag;
            }
        }
        row = text_len;

        auto condition_spatial_axes = [&](const sd::Tensor<float>& condition) {
            float area = std::sqrt(static_cast<float>(condition.shape()[0] * condition.shape()[1]));
            return std::make_pair(spatial_axis(condition.shape()[1], area),
                                  spatial_axis(condition.shape()[0], area));
        };
        auto append_video_positions = [&](const sd::Tensor<float>& condition,
                                          float cursor) {
            auto axes = condition_spatial_axes(condition);
            for (int64_t t = 0; t < condition.shape()[2]; ++t) {
                for (float h : axes.first) {
                    for (float w : axes.second) {
                        append_position(cursor, h, w);
                    }
                }
                cursor += video_span(t);
            }
        };
        auto append_audio_positions = [&](int64_t length,
                                          float cursor,
                                          float w_low,
                                          float w_high) {
            for (int channel = 0; channel < 2; ++channel) {
                float w = channel == 0 ? w_low : w_high;
                for (int64_t t = 0; t < length; ++t) {
                    append_position(cursor + static_cast<float>(t), 0.f, w);
                }
            }
        };

        float cursor       = static_cast<float>(text_len);
        auto reference_end = [&](const MiniMaxH3ReferenceBlock& block, float start) {
            float end = block.kind == MiniMaxH3ReferenceKind::IMAGE ? start + 1.f : start;
            if (block.video_index >= 0 && block.kind != MiniMaxH3ReferenceKind::IMAGE) {
                for (int64_t t = 0; t < condition_videos[block.video_index].shape()[2]; ++t) {
                    end += video_span(t);
                }
            }
            if (block.audio_index >= 0) {
                end = std::max(end, start + static_cast<float>(condition_audios[block.audio_index].shape()[0]));
            }
            return end;
        };
        if (reference_blocks.empty()) {
            float video_duration = 0.f;
            for (int64_t t = 0; t < latent_t; ++t) {
                video_duration += video_span(t);
            }
            for (size_t index = 0; index < condition_videos.size(); ++index) {
                const auto& condition = condition_videos[index];
                auto axes             = condition_spatial_axes(condition);
                int64_t count         = condition.shape()[2] *
                                        static_cast<int64_t>(axes.first.size() * axes.second.size());
                bool is_first         = keyframe_indices.empty() || keyframe_indices[static_cast<int64_t>(index)] == 0;
                float keyframe_t      = is_first ? static_cast<float>(text_len)
                                                 : static_cast<float>(text_len) + video_duration - FRAME_RESCALE;
                for (int64_t t = 0; t < condition.shape()[2]; ++t) {
                    for (float h : axes.first) {
                        for (float w : axes.second) {
                            append_position(keyframe_t, h, w);
                        }
                    }
                }
                layout.sequence_segments.push_back({row,
                                                    row + count,
                                                    SequenceKind::CONDITION_VIDEO,
                                                    static_cast<int32_t>(index)});
                layout.segments.push_back({row, row + count, condition_time_row * 3});
                row += count;
            }
        }
        float target_start = cursor;
        for (const auto& block : reference_blocks) {
            GGML_ASSERT(block.video_index < static_cast<int32_t>(condition_videos.size()));
            GGML_ASSERT(block.audio_index < static_cast<int32_t>(condition_audios.size()));
            if (block.frame_index < 0) {
                target_start = reference_end(block, target_start);
            }
        }
        for (const auto& block : reference_blocks) {
            const sd::Tensor<float>* ref_video = nullptr;
            const sd::Tensor<float>* ref_audio = nullptr;
            if (block.video_index >= 0) {
                ref_video = &condition_videos[static_cast<size_t>(block.video_index)];
            }
            if (block.audio_index >= 0) {
                ref_audio = &condition_audios[static_cast<size_t>(block.audio_index)];
            }

            float start = block.frame_index < 0 ? cursor : target_start + FRAME_RESCALE * block.frame_index;
            if (block.kind == MiniMaxH3ReferenceKind::AUDIO ||
                block.kind == MiniMaxH3ReferenceKind::VIDEO_AUDIO) {
                GGML_ASSERT(ref_audio != nullptr);
                float w_low  = w_axis.front();
                float w_high = w_axis.back();
                if (ref_video != nullptr) {
                    auto axes = condition_spatial_axes(*ref_video);
                    w_low     = axes.second.front();
                    w_high    = axes.second.back();
                }
                int64_t count = ref_audio->shape()[0] * 2;
                append_audio_positions(ref_audio->shape()[0], start, w_low, w_high);
                layout.sequence_segments.push_back({row,
                                                    row + count,
                                                    SequenceKind::CONDITION_AUDIO,
                                                    block.audio_index});
                layout.segments.push_back({row,
                                           row + count,
                                           audio_condition_time_row * 3 + 2});
                row += count;
            }

            if (block.kind != MiniMaxH3ReferenceKind::AUDIO) {
                GGML_ASSERT(ref_video != nullptr);
                auto axes     = condition_spatial_axes(*ref_video);
                int64_t count = ref_video->shape()[2] *
                                static_cast<int64_t>(axes.first.size() * axes.second.size());
                append_video_positions(*ref_video, start);
                layout.sequence_segments.push_back({row,
                                                    row + count,
                                                    SequenceKind::CONDITION_VIDEO,
                                                    block.video_index});
                layout.segments.push_back({row, row + count, condition_time_row * 3});
                row += count;
            }
            if (block.frame_index < 0) {
                cursor = reference_end(block, cursor);
            }
        }

        if (audio_t > 0) {
            int64_t audio_start = row;
            append_audio_positions(audio_t, cursor, w_axis.front(), w_axis.back());
            layout.audio_segment = {audio_start, row + audio_t * 2, audio_time_row};
            layout.sequence_segments.push_back({audio_start,
                                                row + audio_t * 2,
                                                SequenceKind::TARGET_AUDIO});
            layout.segments.push_back({audio_start,
                                       row + audio_t * 2,
                                       audio_time_row * 3 + 2});
            row += audio_t * 2;
        }

        int64_t video_start = row;
        for (int64_t t = 0; t < latent_t; ++t) {
            for (float h : h_axis) {
                for (float w : w_axis) {
                    append_position(cursor, h, w);
                }
            }
            cursor += video_span(t);
        }
        int64_t video_rows   = latent_t * frame_rows;
        layout.video_segment = {video_start, video_start + video_rows, video_time_row};
        layout.sequence_segments.push_back({video_start,
                                            video_start + video_rows,
                                            SequenceKind::TARGET_VIDEO});
        layout.segments.push_back({video_start,
                                   video_start + video_rows,
                                   video_time_row * 3});
        return layout;
    }

    struct MiniMaxH3Runner : public DiffusionModelRunner {
        Config config;
        MiniMaxH3Transformer3DModel model;
        sd::Tensor<float> position_input_cache;
        sd::Tensor<float> timestep_feature_input_cache;
        sd::Tensor<float> endpoint_feature_input_cache;
        sd::Tensor<int32_t> curve_index_input_cache;
        sd::Tensor<int32_t> curve_upper_index_input_cache;
        sd::Tensor<float> curve_fraction_input_cache;
        sd::Tensor<int32_t> token_index_input_cache;
        sd::Tensor<int32_t> modulation_index_input_cache;

        MiniMaxH3Runner(ggml_backend_t backend,
                        const String2TensorStorage& tensors,
                        const std::string& prefix                           = "model.diffusion_model",
                        std::shared_ptr<RunnerWeightManager> weight_manager = nullptr,
                        const char* model_args                              = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(Config::detect_from_weights(tensors, prefix)),
              model(config) {
            float head_chunk_budget_gib = DEFAULT_ATTN_CHUNK_BUDGET_GIB;
            for (const auto& [key, value] : parse_key_value_args(model_args, "model arg")) {
                if (key == "minimax_h3_attn_chunk_budget") {
                    float parsed = 0.f;
                    if (parse_strict_float(value, parsed) && std::isfinite(parsed) && parsed >= 0.f) {
                        head_chunk_budget_gib = parsed;
                    } else {
                        LOG_WARN("ignoring invalid MiniMax-H3 model arg '%s=%s': expected a finite non-negative GiB budget", key.c_str(), value.c_str());
                    }
                }
            }
            std::vector<GGMLBlock*> blocks;
            model.get_all_blocks(blocks);
            for (auto block : blocks) {
                if (auto attention = dynamic_cast<Attention*>(block)) {
                    attention->head_chunk_budget_gib = head_chunk_budget_gib;
                }
            }
            LOG_INFO("MiniMax-H3 attention chunk budget: %.3g GiB (0 disables grouping)", head_chunk_budget_gib);
            model.init(params_ctx, tensors, prefix);
        }

        std::string get_desc() override {
            return "minimax_h3";
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors,
                               const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        ggml_tensor* merge_av_latents(GGMLRunnerContext* runner_ctx, ggml_tensor* video, ggml_tensor* audio) const {
            auto ctx        = runner_ctx->ggml_ctx;
            int64_t divisor = video->ne[0] * video->ne[1] * video->ne[2];
            int64_t values  = ggml_nelements(audio);
            int64_t padding = (divisor - values % divisor) % divisor;
            audio           = ggml_reshape_4d(ctx, ggml_cont(ctx, audio), values, 1, 1, 1);
            if (padding > 0) {
                audio = ggml_ext_pad(runner_ctx, audio, static_cast<int>(padding), 0, 0, 0);
            }
            audio = ggml_reshape_4d(ctx,
                                    audio,
                                    video->ne[0],
                                    video->ne[1],
                                    video->ne[2],
                                    (values + padding) / divisor);
            return ggml_concat(ctx, video, audio, 3);
        }

        ggml_tensor* refined_context(GGMLRunnerContext* ctx, ggml_cgraph* graph, const sd::Tensor<float>& input, uint64_t prefix_id) {
            if (!prefix_id || input.shape()[0] == config.hidden_size) {
                return model.refine_context(ctx, make_input(input));
            }
            const auto key = "minimax_h3.context." + std::to_string(prefix_id);
            if (auto* cached = get_cache_tensor_by_name(key)) {
                return cached;
            }
            auto* context = model.refine_context(ctx, make_input(input));
            cache(key, context, graph);
            return context;
        }

        ggml_cgraph* build_graph(const sd::Tensor<float>& packed,
                                 const sd::Tensor<float>& context_tensor,
                                 uint64_t prefix_id,
                                 const std::vector<sd::Tensor<float>>& condition_videos,
                                 const std::vector<sd::Tensor<float>>& condition_audios,
                                 const PackedSequenceLayout& layout,
                                 int audio_length,
                                 float sigma_v,
                                 float sigma_a,
                                 float audio_scale,
                                 float video_sigma_next,
                                 int64_t tile_rows) {
            GGML_ASSERT(packed.dim() == 4 || packed.dim() == 5);
            GGML_ASSERT(audio_length > 0 || config.audio_latent_channels == 0);
            GGML_ASSERT(!context_tensor.empty());
            const int64_t spatial      = packed.shape()[0] * packed.shape()[1] * packed.shape()[2];
            const int64_t video_values = spatial * config.video_latent_channels;
            const int64_t audio_values = int64_t(audio_length) * 2 * config.audio_latent_channels;
            GGML_ASSERT(packed.numel() >= video_values + audio_values);
            auto packed_input          = make_input(packed);
            auto video                 = ggml_view_4d(compute_ctx, packed_input,
                                                      packed.shape()[0], packed.shape()[1], packed.shape()[2],
                                                      config.video_latent_channels,
                                                      packed.shape()[0] * sizeof(float),
                                                      packed.shape()[0] * packed.shape()[1] * sizeof(float),
                                                      spatial * sizeof(float), 0);
            ggml_tensor* audio_carrier = nullptr;
            if (config.audio_latent_channels > 0) {
                audio_carrier = ggml_view_4d(compute_ctx, packed_input,
                                             audio_length, 2, config.audio_latent_channels, 1,
                                             audio_length * sizeof(float),
                                             int64_t(audio_length) * 2 * sizeof(float),
                                             audio_values * sizeof(float),
                                             video_values * sizeof(float));
            }
            std::vector<ggml_tensor*> condition_inputs;
            condition_inputs.reserve(condition_videos.size());
            for (const auto& condition : condition_videos) {
                condition_inputs.push_back(make_input(condition));
            }
            std::vector<ggml_tensor*> audio_condition_inputs;
            audio_condition_inputs.reserve(condition_audios.size());
            for (const auto& condition : condition_audios) {
                audio_condition_inputs.push_back(make_input(condition));
            }

            // The sampler carries c_a = (sigma_v / sigma_a) * x_a so the packed
            // latent follows one sigma schedule. Restore x_a for the H3 network.
            auto audio_ctx = get_context();
            auto audio     = audio_carrier == nullptr ? nullptr : ggml_ext_scale(&audio_ctx, audio_carrier, sigma_a / sigma_v);

            position_input_cache = sd::Tensor<float>(
                {3, static_cast<int64_t>(layout.positions.size() / 3)},
                layout.positions);
            auto positions = make_input(position_input_cache);

            ggml_tensor* timestep_features   = nullptr;
            ggml_tensor* endpoint_features   = nullptr;
            ggml_tensor* curve_indices       = nullptr;
            ggml_tensor* curve_upper_indices = nullptr;
            ggml_tensor* curve_fractions     = nullptr;
            if (config.uses_adaln_curves()) {
                std::vector<int32_t> indices(layout.timesteps.size());
                std::vector<int32_t> upper_indices(layout.timesteps.size());
                std::vector<float> fractions(layout.timesteps.size());
                for (size_t i = 0; i < layout.timesteps.size(); ++i) {
                    float position   = std::clamp(layout.timesteps[i], 0.f, 1.f) * (config.adaln_curve_grid - 1);
                    int index        = std::min(static_cast<int>(std::floor(position)),
                                                static_cast<int>(config.adaln_curve_grid - 2));
                    indices[i]       = index;
                    upper_indices[i] = index + 1;
                    fractions[i]     = position - index;
                }
                curve_index_input_cache = sd::Tensor<int32_t>(
                    {static_cast<int64_t>(indices.size())},
                    indices);
                curve_upper_index_input_cache = sd::Tensor<int32_t>(
                    {static_cast<int64_t>(upper_indices.size())},
                    upper_indices);
                curve_fraction_input_cache = sd::Tensor<float>(
                    {1, static_cast<int64_t>(fractions.size())},
                    fractions);
                curve_indices       = make_input(curve_index_input_cache);
                curve_upper_indices = make_input(curve_upper_index_input_cache);
                curve_fractions     = make_input(curve_fraction_input_cache);
            } else {
                timestep_feature_input_cache = sd::Tensor<float>(
                    {config.timestep_input_dim, static_cast<int64_t>(layout.timesteps.size())},
                    timestep_embedding(layout.timesteps,
                                       static_cast<int>(config.timestep_input_dim),
                                       10000,
                                       true,
                                       1.f));
                timestep_features = make_input(timestep_feature_input_cache);
                if (config.two_time) {
                    endpoint_feature_input_cache = sd::Tensor<float>(
                        {config.timestep_input_dim, static_cast<int64_t>(layout.endpoints.size())},
                        timestep_embedding(layout.endpoints,
                                           static_cast<int>(config.timestep_input_dim),
                                           10000,
                                           true,
                                           1.f));
                    endpoint_features = make_input(endpoint_feature_input_cache);
                }
            }

            ggml_tensor* token_indices = nullptr;
            size_t graph_size          = H3_GRAPH_SIZE;
            if (tile_rows != 0) {
                int64_t tiles = 0;
                for (const auto& segment : layout.segments) {
                    tiles += (segment.end - segment.start + tile_rows - 1) / tile_rows;
                }
                graph_size += static_cast<size_t>(tiles * H3_TILE_GRAPH_NODES * config.num_layers);
                const int64_t tokens = static_cast<int64_t>(layout.positions.size() / 3);
                if (token_index_input_cache.empty() || token_index_input_cache.numel() != tokens) {
                    std::vector<int32_t> indices(tokens);
                    for (int64_t i = 0; i < tokens; ++i) {
                        indices[i] = static_cast<int32_t>(i);
                    }
                    token_index_input_cache = sd::Tensor<int32_t>({tokens}, std::move(indices));
                }
                token_indices = make_input(token_index_input_cache);
            }
            auto graph                      = new_graph_custom(graph_size);
            auto runner_ctx                 = get_context(graph);
            ggml_tensor* modulation_indices = nullptr;
#ifndef SD_USE_UPSTREAM_GGML
            const int64_t tokens  = static_cast<int64_t>(layout.positions.size() / 3);
            auto supports_indexed = [&]() {
                if (!runner_ctx.backend)
                    return false;
                const std::unique_ptr<ggml_context, decltype(&ggml_free)> probe(
                    ggml_init({6 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
                if (!probe)
                    return false;
                auto c     = probe.get();
                auto x     = ggml_new_tensor_2d(c, GGML_TYPE_F32, config.hidden_size, tokens);
                auto ids   = ggml_new_tensor_1d(c, GGML_TYPE_I32, tokens);
                auto mods  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 6 * config.hidden_size, 3 * layout.timesteps.size());
                auto table = ggml_view_2d(c, mods, config.hidden_size, mods->ne[1], mods->nb[1], x->nb[1]);
                for (bool residual : {false, true}) {
                    ggml_tensor* inputs[] = {x, table, residual ? x : table, ids};
                    auto op               = ggml_ext_op_create(c, sd_ggml_indexed_modulation_op(residual), inputs, 4, nullptr);
                    if (!op || !ggml_backend_supports_op(runner_ctx.backend, op))
                        return false;
                }
                return true;
            };
            if (!token_indices && supports_indexed()) {
                std::vector<int32_t> indices(tokens);
                for (const auto& span : layout.segments) {
                    GGML_ASSERT(span.start >= 0 && span.start <= span.end && span.end <= tokens &&
                                span.modulation_row >= 0 && span.modulation_row < int64_t(layout.timesteps.size()) * 3);
                    std::fill(indices.begin() + span.start, indices.begin() + span.end, static_cast<int32_t>(span.modulation_row));
                }
                modulation_index_input_cache = sd::Tensor<int32_t>({tokens}, std::move(indices));
                modulation_indices           = make_input(modulation_index_input_cache);
            }
#endif
            auto context = refined_context(&runner_ctx, graph, context_tensor, prefix_id);
            auto output  = model.forward(&runner_ctx,
                                         video,
                                         audio,
                                         context,
                                         condition_inputs,
                                         audio_condition_inputs,
                                         positions,
                                         timestep_features,
                                         endpoint_features,
                                         curve_indices,
                                         curve_upper_indices,
                                         curve_fractions,
                                         layout.segments,
                                         layout.sequence_segments,
                                         token_indices,
                                         modulation_indices,
                                         tile_rows,
                                         layout.video_segment,
                                         layout.audio_segment,
                                         sigma_v,
                                         video_sigma_next);
            // Convert the model's audio velocity to d(c_a) / d(sigma_v).
            if (output.second != nullptr) {
                output.second = ggml_add(compute_ctx,
                                         ggml_ext_scale(&runner_ctx, audio, 1.f - audio_scale),
                                         ggml_ext_scale(&runner_ctx,
                                                        output.second,
                                                        1.f + (audio_scale - 1.f) * sigma_a));
            }
            auto merged = output.second == nullptr ? output.first : merge_av_latents(&runner_ctx, output.first, output.second);
            ggml_build_forward_expand(graph, merged);
            return graph;
        }

        sd::Tensor<float> compute(int n_threads,
                                  const DiffusionParams& params) override {
            GGML_ASSERT(params.x != nullptr && params.timesteps != nullptr && params.context != nullptr);
            const auto* extra = diffusion_extra_as<MiniMaxH3DiffusionExtra>(params);
            static const std::vector<sd::Tensor<float>> empty_conditions;
            static const std::vector<MiniMaxH3ReferenceBlock> empty_reference_blocks;
            const auto& conditions       = params.ref_latents == nullptr ? empty_conditions : *params.ref_latents;
            const auto& audio_conditions = extra->reference_audio_latents == nullptr
                                               ? empty_conditions
                                               : *extra->reference_audio_latents;
            const auto& reference_blocks = extra->reference_blocks == nullptr
                                               ? empty_reference_blocks
                                               : *extra->reference_blocks;
            const sd::Tensor<int32_t> empty_int;
            float sigma_v     = std::clamp((*params.timesteps)[0] / 1000.f, 1e-6f, 1.f);
            float sigma_a     = time_shift_sigma(sigma_v, extra->video_sigma_shift, extra->audio_sigma_shift);
            float audio_scale = extra->video_sigma_shift / extra->audio_sigma_shift;
            float t_v         = 1.f - sigma_v;
            float t_a         = 1.f - sigma_a;
            float r_v         = t_v;
            float r_a         = t_a;
            if (config.two_time) {
                if (std::isfinite(extra->video_sigma_next)) {
                    float next = std::clamp(extra->video_sigma_next, 0.f, 1.f);
                    r_v        = 1.f - next;
                    r_a        = 1.f - time_shift_sigma(next, extra->video_sigma_shift, extra->audio_sigma_shift);
                } else {
                    LOG_WARN("two-time checkpoint without a step endpoint; using r = t");
                }
            }
            auto layout = build_layout(params.context->shape()[1],
                                       params.x->shape()[2],
                                       params.x->shape()[1],
                                       params.x->shape()[0],
                                       extra->audio_length,
                                       conditions,
                                       audio_conditions,
                                       extra->keyframe_indices == nullptr ? empty_int : *extra->keyframe_indices,
                                       reference_blocks,
                                       extra->text_token_tags == nullptr ? empty_int : *extra->text_token_tags,
                                       t_v,
                                       t_a,
                                       r_v,
                                       r_a);

            auto get_graph = [&](int64_t tile_rows) {
                return build_graph(*params.x, *params.context, extra->prefix_id, conditions, audio_conditions, layout,
                                   extra->audio_length, sigma_v, sigma_a, audio_scale, extra->video_sigma_next, tile_rows);
            };
            const auto whole_graph = [&] {
                return restore_trailing_singleton_dims(GGMLRunner::compute([&] { return get_graph(0); }, n_threads, false),
                                                       params.x->dim());
            };
            if (!can_segment_graph() || (attn_type != SDAttentionType::FLASH && attn_type != SDAttentionType::SOL &&
                                         attn_type != SDAttentionType::SPARK)) {
                return whole_graph();
            }

            // Bound the tiled graph metadata as well as the device workspace. Each span can
            // contribute a partial tile independently, and all layers are built before execution.
            const int64_t max_tiles  = H3_TILE_GRAPH_BUDGET / (H3_TILE_GRAPH_NODES * config.num_layers);
            const int64_t full_tiles = max_tiles - static_cast<int64_t>(layout.segments.size());
            if (full_tiles <= 0) {
                return whole_graph();
            }
            const int64_t tokens             = static_cast<int64_t>(layout.positions.size() / 3);
            constexpr int64_t tile_alignment = 256;
            const int64_t min_rows           = ((tokens - 1) / (full_tiles * tile_alignment) + 1) * tile_alignment;
            const int64_t max_rows           = std::max<int64_t>(4096, min_rows);
            if (tokens <= min_rows) {
                return whole_graph();
            }

            // Span boundaries come from the input sequence layout. Only modulation row indices vary with timestep.
            std::vector<int64_t> shape_key{tokens};
            for (const auto& segment : layout.segments) {
                shape_key.insert(shape_key.end(), {segment.start, segment.end});
            }
            auto supports_tile = [&](int64_t rows) {
                std::vector<int64_t> lengths;
                lengths.reserve(layout.segments.size() + 1);
                for (const auto& segment : layout.segments) {
                    const int64_t span = segment.end - segment.start;
                    if (span >= rows) {
                        lengths.push_back(rows);
                    }
                    if (span % rows != 0) {
                        lengths.push_back(span % rows);
                    }
                }
                std::sort(lengths.begin(), lengths.end());
                lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());
                // build_graph unpacks one video and one audio stream into a single sequence.
                constexpr int64_t batch = 1;
                if (!ggml_ext_supports_tiled_flash_attention(runtime_backend, config.attention_head_dim,
                                                             config.num_attention_heads, tokens, batch, lengths)) {
                    return false;
                }
                const std::unique_ptr<ggml_context, decltype(&ggml_free)> probe(
                    ggml_init({(1 + 3 * lengths.size()) * ggml_tensor_overhead(), nullptr, true}), ggml_free);
                if (!probe) {
                    return false;
                }
                auto c        = probe.get();
                auto residual = ggml_new_tensor_3d(c, GGML_TYPE_F32, config.hidden_size, tokens, batch);
                return std::all_of(lengths.begin(), lengths.end(), [&](int64_t length) {
                    auto update  = ggml_new_tensor_3d(c, GGML_TYPE_F32, config.hidden_size, length, batch);
                    auto indices = ggml_new_tensor_1d(c, GGML_TYPE_I32, length);
                    return ggml_backend_supports_op(runtime_backend, ggml_set_rows(c, residual, update, indices));
                });
            };
            return restore_trailing_singleton_dims(compute_with_token_tiles(get_graph, supports_tile, shape_key, max_rows, min_rows, n_threads),
                                                   params.x->dim());
        }
    };

}  // namespace MiniMaxH3

#endif  // __SD_MODEL_DIFFUSION_MINIMAX_H3_HPP__

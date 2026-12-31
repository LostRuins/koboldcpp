#ifndef __SD_MODEL_DIFFUSION_IDEOGRAM4_HPP__
#define __SD_MODEL_DIFFUSION_IDEOGRAM4_HPP__

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>
#include "core/pe_cache.h"

#include "core/ggml_extend.h"
#include "core/ggml_graph_cut.h"
#include "core/ggml_runner.h"
#include "core/util.h"
#include "model/common/ggml_block.hpp"
#include "model/common/rope.hpp"
#include "model/diffusion/dit.hpp"
#include "model/diffusion/model.hpp"

namespace Ideogram4 {
    constexpr int IDEOGRAM4_GRAPH_SIZE    = 65536;
    constexpr int IMAGE_POSITION_OFFSET   = 65536;
    constexpr int DEFAULT_MROPE_SECTION_T = 24;
    constexpr int DEFAULT_MROPE_SECTION_H = 20;
    constexpr int DEFAULT_MROPE_SECTION_W = 20;
    constexpr int TIMESTEP_MAX_PERIOD     = 10000;
    constexpr int LLM_HIDDEN_STATE_LAYERS = 13;
    constexpr int REFERENCE_PATCH_SIZE    = 4;

    struct Ideogram4Config {
        int64_t emb_dim                = 4608;
        int64_t num_layers             = 34;
        int64_t num_heads              = 18;
        int64_t intermediate_size      = 12288;
        int64_t adanln_dim             = 512;
        int64_t in_channels            = 128;
        int64_t llm_features_dim       = 53248;
        int64_t rope_theta             = 5000000;
        float norm_eps                 = 1e-5f;
        int patch_size                 = 2;
        int ae_channels                = 32;
        bool has_reference_projection  = false;
        bool split_qkv                 = false;
        std::vector<int> mrope_section = {DEFAULT_MROPE_SECTION_T,
                                          DEFAULT_MROPE_SECTION_H,
                                          DEFAULT_MROPE_SECTION_W};

        static Ideogram4Config detect_from_weights(const String2TensorStorage& tensor_storage_map,
                                                   const std::string& prefix,
                                                   SDVersion version) {
            Ideogram4Config config;
            int64_t detected_layers         = 0;
            std::string layer_prefix        = prefix.empty() ? "layers." : prefix + ".layers.";
            config.has_reference_projection = version == VERSION_IDEOGRAM4_6;
            config.split_qkv                = config.has_reference_projection && tensor_storage_map.count(layer_prefix + "0.attention.to_q.weight");
            for (const auto& [name, _] : tensor_storage_map) {
                if (name.find(layer_prefix) != 0) {
                    continue;
                }
                std::string tail = name.substr(layer_prefix.size());
                size_t dot       = tail.find('.');
                if (dot == std::string::npos) {
                    continue;
                }
                int layer_idx   = std::atoi(tail.substr(0, dot).c_str());
                detected_layers = std::max<int64_t>(detected_layers, layer_idx + 1);
            }
            if (detected_layers > 0) {
                config.num_layers = detected_layers;
                LOG_VERBOSE("ideogram4: num_layers = %" PRId64 ", emb_dim = %" PRId64 ", num_heads = %" PRId64 ", intermediate_size = %" PRId64,
                            config.num_layers,
                            config.emb_dim,
                            config.num_heads,
                            config.intermediate_size);
            }
            return config;
        }
    };

    __STATIC_INLINE__ ggml_tensor* timestep_embedding_sin_cos(GGMLRunnerContext* runner_ctx,
                                                              ggml_tensor* timesteps,
                                                              int dim) {
        auto ctx = runner_ctx->ggml_ctx;
        GGML_ASSERT(dim % 2 == 0);
        auto embedding = ggml_ext_timestep_embedding(runner_ctx, timesteps, dim, TIMESTEP_MAX_PERIOD, 10.f);
        auto chunks    = ggml_ext_chunk(runner_ctx, embedding, 2, 0);
        return ggml_concat(ctx, chunks[1], chunks[0], 0);
    }

    __STATIC_INLINE__ ggml_tensor* to_token_modulation(ggml_context* ctx, ggml_tensor* x) {
        // [N, C] -> [N, 1, C] in PyTorch layout.
        if (ggml_n_dims(x) < 3 || x->ne[1] != 1) {
            x = ggml_reshape_3d(ctx, x, x->ne[0], 1, x->ne[1]);
        }
        return x;
    }

    __STATIC_INLINE__ ggml_tensor* interleave_hidden_state_layers(ggml_context* ctx, ggml_tensor* x) {
        // Match upstream stack(...).permute(1, 2, 3, 0).reshape(...):
        // [layers * hidden, tokens, batch] -> [hidden * layers, tokens, batch].
        GGML_ASSERT(x->ne[0] % LLM_HIDDEN_STATE_LAYERS == 0);
        const int64_t hidden_size = x->ne[0] / LLM_HIDDEN_STATE_LAYERS;
        const int64_t token_count = x->ne[1];
        const int64_t batch_count = x->ne[2];

        x = ggml_reshape_4d(ctx, x, hidden_size, LLM_HIDDEN_STATE_LAYERS, token_count, batch_count);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
        return ggml_reshape_3d(ctx, x, hidden_size * LLM_HIDDEN_STATE_LAYERS, token_count, batch_count);
    }

    __STATIC_INLINE__ ggml_tensor* modulate(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* scale) {
        scale = to_token_modulation(ctx->ggml_ctx, scale);
        return ggml_ext_modulate(ctx, x, nullptr, scale);
    }

    __STATIC_INLINE__ ggml_tensor* patchify(GGMLRunnerContext* runner_ctx,
                                            ggml_tensor* x,
                                            const Ideogram4Config& config) {
        auto ctx = runner_ctx->ggml_ctx;
        // x: [N, 128, H, W] with channel order [ae, ph, pw].
        // return: [N, H*W, 128] with token channel order [ph, pw, ae].
        const int64_t W = x->ne[0];
        const int64_t H = x->ne[1];
        const int64_t C = x->ne[2];
        const int64_t N = x->ne[3];

        GGML_ASSERT(N == 1);
        GGML_ASSERT(C == config.ae_channels * config.patch_size * config.patch_size);

        x = ggml_cont(ctx, x);
        x = ggml_reshape_4d(ctx, x, W * H, config.patch_size, config.patch_size, config.ae_channels);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 3, 1, 2, 0));
        x = ggml_reshape_3d(ctx, x, C, W * H, N);
        return x;
    }

    __STATIC_INLINE__ ggml_tensor* unpatchify(GGMLRunnerContext* runner_ctx,
                                              ggml_tensor* x,
                                              int64_t H,
                                              int64_t W,
                                              const Ideogram4Config& config) {
        auto ctx        = runner_ctx->ggml_ctx;
        const int64_t C = x->ne[0];
        const int64_t N = x->ne[2];

        GGML_ASSERT(N == 1);
        GGML_ASSERT(C == config.ae_channels * config.patch_size * config.patch_size);
        GGML_ASSERT(x->ne[1] == H * W);

        x = ggml_reshape_4d(ctx, x, config.ae_channels, config.patch_size, config.patch_size, H * W);
        x = ggml_cont(ctx, ggml_permute(ctx, x, 3, 1, 2, 0));
        x = ggml_reshape_4d(ctx, x, W, H, C, N);
        return x;
    }

    __STATIC_INLINE__ std::shared_ptr<Linear> make_linear(int64_t in_features,
                                                          int64_t out_features,
                                                          bool bias = true) {
        return std::make_shared<Linear>(in_features, out_features, bias);
    }

    __STATIC_INLINE__ Rope::Embedding gen_ideogram4_pe(int grid_h,
                                                       int grid_w,
                                                       int bs,
                                                       int context_len,
                                                       int head_dim,
                                                       int rope_theta,
                                                       const std::vector<int>& mrope_section,
                                                       const std::vector<std::pair<int, int>>& reference_grids) {
        GGML_ASSERT(bs == 1);
        Rope::Embedding result;
        result.batch_size = bs;
        result.positions.append_tokens(context_len);
        auto& ids = result.ids;

        for (int i = 0; i < context_len; ++i) {
            const float position = static_cast<float>(i);
            ids.push_back({position, position, position});
        }
        int offset = context_len;
        for (const auto& [height, width] : reference_grids) {
            result.positions.append_image(height, width);
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    ids.push_back({static_cast<float>(offset), static_cast<float>(offset + y), static_cast<float>(offset + x)});
                }
            }
            offset += std::max(height, width) + 1;
        }

        result.positions.append_image(grid_h, grid_w);
        for (int y = 0; y < grid_h; ++y) {
            for (int x = 0; x < grid_w; ++x) {
                ids.push_back({static_cast<float>(IMAGE_POSITION_OFFSET),
                               static_cast<float>(IMAGE_POSITION_OFFSET + y),
                               static_cast<float>(IMAGE_POSITION_OFFSET + x)});
            }
        }

        result.values = Rope::embed_interleaved_mrope(ids,
                                                      bs,
                                                      static_cast<float>(rope_theta),
                                                      head_dim,
                                                      mrope_section,
                                                      &result.frequencies);
        return result;
    }

    class Ideogram4Attention : public GGMLBlock {
    protected:
        int64_t hidden_size;
        int64_t num_heads;
        int64_t head_dim;

    public:
        Ideogram4Attention(const Ideogram4Config& config)
            : hidden_size(config.emb_dim), num_heads(config.num_heads), head_dim(hidden_size / num_heads) {
            GGML_ASSERT(hidden_size % num_heads == 0);
            if (config.split_qkv) {
                for (const auto* name : {"to_q", "to_k", "to_v", "to_out.0"}) {
                    blocks[name] = make_linear(hidden_size, hidden_size, false);
                }
            } else {
                blocks["qkv"] = make_linear(hidden_size, hidden_size * 3, false);
                blocks["o"]   = make_linear(hidden_size, hidden_size, false);
            }
            blocks["norm_q"] = std::make_shared<RMSNorm>(head_dim, config.norm_eps);
            blocks["norm_k"] = std::make_shared<RMSNorm>(head_dim, config.norm_eps);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* pe,
                             ggml_tensor* mask = nullptr) {
            auto norm_q      = std::dynamic_pointer_cast<RMSNorm>(blocks["norm_q"]);
            auto norm_k      = std::dynamic_pointer_cast<RMSNorm>(blocks["norm_k"]);
            const auto fused = blocks.find("qkv");
            const bool split = fused == blocks.end();
            auto out_proj    = std::dynamic_pointer_cast<Linear>(blocks[split ? "to_out.0" : "o"]);

            ggml_tensor *q, *k, *v;
            if (split) {
                auto project = [&](const char* name) {
                    auto proj = std::dynamic_pointer_cast<Linear>(blocks[name]);
                    auto y    = proj->forward(ctx, x);
                    return ggml_reshape_4d(ctx->ggml_ctx, y, head_dim, num_heads, y->ne[1], y->ne[2] * y->ne[3]);
                };
                q = project("to_q");
                k = project("to_k");
                v = project("to_v");
            } else {
                auto qkv  = std::dynamic_pointer_cast<Linear>(fused->second)->forward(ctx, x);
                auto view = [&](int i) {
                    return ggml_view_4d(ctx->ggml_ctx, qkv, head_dim, num_heads, qkv->ne[1], qkv->ne[2] * qkv->ne[3],
                                        head_dim * qkv->nb[0], qkv->nb[1], qkv->nb[2], i * hidden_size * qkv->nb[0]);
                };
                q = view(0);
                k = view(1);
                v = view(2);
            }

            q = norm_q->forward(ctx, q);
            k = norm_k->forward(ctx, k);

            x = Rope::attention(ctx, q, k, v, pe, mask, 1.f / 128.f, false);
            x = out_proj->forward(ctx, x);
            return x;
        }
    };

    class Ideogram4MLP : public GGMLBlock {
    public:
        Ideogram4MLP(int64_t dim, int64_t hidden_dim) {
            blocks["w1"] = make_linear(dim, hidden_dim, false);
            blocks["w2"] = make_linear(hidden_dim, dim, false);
            blocks["w3"] = make_linear(dim, hidden_dim, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto w1 = std::dynamic_pointer_cast<Linear>(blocks["w1"]);
            auto w2 = std::dynamic_pointer_cast<Linear>(blocks["w2"]);
            auto w3 = std::dynamic_pointer_cast<Linear>(blocks["w3"]);

            auto x1 = w1->forward(ctx, x);
            auto x3 = w3->forward(ctx, x);
            x       = ggml_swiglu_split(ctx->ggml_ctx, x1, x3);
            x       = w2->forward(ctx, x);
            return x;
        }
    };

    class Ideogram4TransformerBlock : public GGMLBlock {
    public:
        Ideogram4TransformerBlock(const Ideogram4Config& config) {
            blocks["attention"]        = std::make_shared<Ideogram4Attention>(config);
            blocks["feed_forward"]     = std::make_shared<Ideogram4MLP>(config.emb_dim, config.intermediate_size);
            blocks["attention_norm1"]  = std::make_shared<RMSNorm>(config.emb_dim, config.norm_eps);
            blocks["ffn_norm1"]        = std::make_shared<RMSNorm>(config.emb_dim, config.norm_eps);
            blocks["attention_norm2"]  = std::make_shared<RMSNorm>(config.emb_dim, config.norm_eps);
            blocks["ffn_norm2"]        = std::make_shared<RMSNorm>(config.emb_dim, config.norm_eps);
            blocks["adaln_modulation"] = make_linear(config.adanln_dim, 4 * config.emb_dim, true);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* pe,
                             ggml_tensor* adaln_input,
                             ggml_tensor* mask = nullptr) {
            auto attention        = std::dynamic_pointer_cast<Ideogram4Attention>(blocks["attention"]);
            auto feed_forward     = std::dynamic_pointer_cast<Ideogram4MLP>(blocks["feed_forward"]);
            auto attention_norm1  = std::dynamic_pointer_cast<RMSNorm>(blocks["attention_norm1"]);
            auto ffn_norm1        = std::dynamic_pointer_cast<RMSNorm>(blocks["ffn_norm1"]);
            auto attention_norm2  = std::dynamic_pointer_cast<RMSNorm>(blocks["attention_norm2"]);
            auto ffn_norm2        = std::dynamic_pointer_cast<RMSNorm>(blocks["ffn_norm2"]);
            auto adaln_modulation = std::dynamic_pointer_cast<Linear>(blocks["adaln_modulation"]);

            auto mod       = adaln_modulation->forward(ctx, adaln_input);
            auto mods      = ggml_ext_chunk(ctx, mod, 4, 0);
            auto scale_msa = mods[0];
            auto gate_msa  = to_token_modulation(ctx->ggml_ctx, ggml_tanh(ctx->ggml_ctx, mods[1]));
            auto scale_mlp = mods[2];
            auto gate_mlp  = to_token_modulation(ctx->ggml_ctx, ggml_tanh(ctx->ggml_ctx, mods[3]));

            auto attn_out = attention_norm1->forward(ctx, x);
            attn_out      = modulate(ctx, attn_out, scale_msa);
            attn_out      = attention->forward(ctx, attn_out, pe, mask);
            attn_out      = attention_norm2->forward(ctx, attn_out);
            x             = ggml_add(ctx->ggml_ctx, x, ggml_mul(ctx->ggml_ctx, attn_out, gate_msa));

            auto ffn_out = ffn_norm1->forward(ctx, x);
            ffn_out      = modulate(ctx, ffn_out, scale_mlp);
            ffn_out      = feed_forward->forward(ctx, ffn_out);
            ffn_out      = ffn_norm2->forward(ctx, ffn_out);
            x            = ggml_add(ctx->ggml_ctx, x, ggml_mul(ctx->ggml_ctx, ffn_out, gate_mlp));

            return x;
        }
    };

    class Ideogram4EmbedScalar : public GGMLBlock {
    protected:
        int64_t dim;
        bool unit_timestep;

    public:
        explicit Ideogram4EmbedScalar(const Ideogram4Config& config)
            : dim(config.emb_dim), unit_timestep(config.has_reference_projection) {
            blocks["mlp_in"]  = make_linear(dim, dim, true);
            blocks["mlp_out"] = make_linear(dim, dim, true);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto mlp_in  = std::dynamic_pointer_cast<Linear>(blocks["mlp_in"]);
            auto mlp_out = std::dynamic_pointer_cast<Linear>(blocks["mlp_out"]);

            if (unit_timestep) {
                auto graph = ctx->ggml_ctx;
                auto index = ggml_arange(graph, 0, static_cast<float>(dim / 2), 1.f);
                auto freq  = ggml_exp(graph, ggml_scale(graph, index, -std::log(10000.f) / (dim / 2 - 1)));
                auto phase = ggml_mul(graph, freq, ggml_scale(graph, x, 10000.f));
                x          = ggml_concat(graph, ggml_sin(graph, phase), ggml_cos(graph, phase), 0);
            } else {
                x = timestep_embedding_sin_cos(ctx, x, static_cast<int>(dim));
            }
            x = ggml_silu(ctx->ggml_ctx, mlp_in->forward(ctx, x));
            x = mlp_out->forward(ctx, x);
            return x;
        }
    };

    class Ideogram4FinalLayer : public GGMLBlock {
    public:
        Ideogram4FinalLayer(const Ideogram4Config& config) {
            blocks["norm_final"]       = std::make_shared<LayerNorm>(config.emb_dim, 1e-6f, false);
            blocks["linear"]           = make_linear(config.emb_dim, config.in_channels, true);
            blocks["adaln_modulation"] = make_linear(config.adanln_dim, config.emb_dim, true);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* c) {
            auto norm_final       = std::dynamic_pointer_cast<LayerNorm>(blocks["norm_final"]);
            auto linear           = std::dynamic_pointer_cast<Linear>(blocks["linear"]);
            auto adaln_modulation = std::dynamic_pointer_cast<Linear>(blocks["adaln_modulation"]);

            auto scale = adaln_modulation->forward(ctx, ggml_silu(ctx->ggml_ctx, c));
            x          = norm_final->forward(ctx, x);
            x          = modulate(ctx, x, scale);
            x          = linear->forward(ctx, x);
            return x;
        }
    };

    class Ideogram4Transformer : public GGMLBlock {
    protected:
        Ideogram4Config config;

    public:
        Ideogram4Transformer() = default;
        explicit Ideogram4Transformer(Ideogram4Config config)
            : config(std::move(config)) {
            blocks["input_proj"]            = make_linear(this->config.in_channels, this->config.emb_dim, true);
            blocks["llm_cond_norm"]         = std::make_shared<RMSNorm>(this->config.llm_features_dim, 1e-6f);
            blocks["llm_cond_proj"]         = make_linear(this->config.llm_features_dim, this->config.emb_dim, true);
            blocks["t_embedding"]           = std::make_shared<Ideogram4EmbedScalar>(this->config);
            blocks["adaln_proj"]            = make_linear(this->config.emb_dim, this->config.adanln_dim, true);
            blocks["embed_image_indicator"] = std::make_shared<Embedding>(2, this->config.emb_dim);
            if (this->config.has_reference_projection) {
                const int ref_channels               = this->config.ae_channels * REFERENCE_PATCH_SIZE * REFERENCE_PATCH_SIZE;
                blocks["ref_latent_proj"]            = make_linear(ref_channels, this->config.emb_dim);
                blocks["reference_latent_indicator"] = std::make_shared<Embedding>(2, this->config.emb_dim);
            }

            for (int i = 0; i < this->config.num_layers; ++i) {
                blocks["layers." + std::to_string(i)] = std::make_shared<Ideogram4TransformerBlock>(this->config);
            }
            blocks["final_layer"] = std::make_shared<Ideogram4FinalLayer>(this->config);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* timestep,
                             ggml_tensor* context,
                             ggml_tensor* pe,
                             ggml_tensor* image_indicator_ids,
                             ggml_tensor* reference_indicator_ids,
                             const std::vector<ggml_tensor*>& references) {
            int64_t W = x->ne[0];
            int64_t H = x->ne[1];
            int64_t N = x->ne[3];
            GGML_ASSERT(N == 1);

            auto input_proj            = std::dynamic_pointer_cast<Linear>(blocks["input_proj"]);
            auto llm_cond_norm         = std::dynamic_pointer_cast<RMSNorm>(blocks["llm_cond_norm"]);
            auto llm_cond_proj         = std::dynamic_pointer_cast<Linear>(blocks["llm_cond_proj"]);
            auto t_embedding           = std::dynamic_pointer_cast<Ideogram4EmbedScalar>(blocks["t_embedding"]);
            auto adaln_proj            = std::dynamic_pointer_cast<Linear>(blocks["adaln_proj"]);
            auto embed_image_indicator = std::dynamic_pointer_cast<Embedding>(blocks["embed_image_indicator"]);
            auto final_layer           = std::dynamic_pointer_cast<Ideogram4FinalLayer>(blocks["final_layer"]);

            auto img = patchify(ctx, x, config);
            img      = input_proj->forward(ctx, img);

            ggml_tensor* h = nullptr;
            if (context != nullptr) {
                if (ggml_n_dims(context) < 3) {
                    context = ggml_reshape_3d(ctx->ggml_ctx, context, context->ne[0], context->ne[1], 1);
                }
                context = interleave_hidden_state_layers(ctx->ggml_ctx, context);
                h       = llm_cond_proj->forward(ctx, llm_cond_norm->forward(ctx, context));
            }

            if (!references.empty()) {
                auto ref_proj = std::dynamic_pointer_cast<Linear>(blocks["ref_latent_proj"]);
                for (auto ref : references) {
                    const auto width  = ref->ne[0];
                    const auto height = ref->ne[1];
                    auto tokens       = DiT::patchify(ctx, ref, 1, 1);
                    // Restore the VAE's spatial grid before packing 4x4 reference patches.
                    ref        = DiT::unpatchify(ctx, tokens, height, width, config.patch_size, config.patch_size);
                    tokens     = DiT::patchify(ctx, ref, REFERENCE_PATCH_SIZE, REFERENCE_PATCH_SIZE, false);
                    auto input = ref_proj->forward(ctx, tokens);
                    h          = h ? ggml_concat(ctx->ggml_ctx, h, input, 1) : input;
                }
            }
            h = h ? ggml_concat(ctx->ggml_ctx, h, img, 1) : img;

            auto indicator_embedding = embed_image_indicator->forward(ctx, image_indicator_ids);
            h                        = ggml_add(ctx->ggml_ctx, h, indicator_embedding);
            if (reference_indicator_ids) {
                auto embedding = std::dynamic_pointer_cast<Embedding>(blocks["reference_latent_indicator"]);
                h              = ggml_add(ctx->ggml_ctx, h, embedding->forward(ctx, reference_indicator_ids));
            }

            auto t_cond      = t_embedding->forward(ctx, timestep);
            auto adaln_input = ggml_silu(ctx->ggml_ctx, adaln_proj->forward(ctx, t_cond));

            for (int i = 0; i < config.num_layers; ++i) {
                auto block = std::dynamic_pointer_cast<Ideogram4TransformerBlock>(blocks["layers." + std::to_string(i)]);
                h          = block->forward(ctx, h, pe, adaln_input, nullptr);
                sd::ggml_graph_cut::mark_graph_cut(h, "ideogram4.layers." + std::to_string(i), "hidden");
            }

            if (h->ne[1] > W * H) {
                h = ggml_ext_slice(ctx, h, 1, h->ne[1] - W * H, h->ne[1]);
            }
            h = final_layer->forward(ctx, h, adaln_input);
            h = unpatchify(ctx, h, H, W, config);
            // The model predicts velocity along increasing time (decreasing sigma).
            return ggml_ext_scale(ctx, h, -1.f);
        }
    };

    class Ideogram4Runner : public DiffusionModelRunner {
        sd::PECache pe_cache_;

    protected:
        bool should_use_uncond_model(const DiffusionParams& diffusion_params) const {
            return has_uncond_model &&
                   diffusion_params.context == nullptr &&
                   diffusion_params.y != nullptr &&
                   !diffusion_params.y->empty();
        }

    public:
        Ideogram4Config config;
        Ideogram4Transformer model;
        Ideogram4Transformer uncond_model;
        bool has_uncond_model = false;
        std::string uncond_prefix;
        std::vector<int32_t> image_indicator_vec;
        std::vector<int32_t> reference_indicator_vec;

        Ideogram4Runner(ggml_backend_t backend,
                        const String2TensorStorage& tensor_storage_map      = {},
                        const std::string prefix                            = "",
                        std::shared_ptr<RunnerWeightManager> weight_manager = nullptr,
                        SDVersion version                                   = VERSION_IDEOGRAM4)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(Ideogram4Config::detect_from_weights(tensor_storage_map, prefix, version)),
              uncond_prefix(prefix + ".uncond") {
            model = Ideogram4Transformer(config);
            model.init(params_ctx, tensor_storage_map, prefix);
            has_uncond_model = version == VERSION_IDEOGRAM4 && tensor_storage_map.count(uncond_prefix + ".input_proj.weight");
            if (has_uncond_model) {
                LOG_VERBOSE("using uncond model");
                uncond_model = Ideogram4Transformer(config);
                uncond_model.init(params_ctx, tensor_storage_map, uncond_prefix);
            }
        }

        std::string get_desc() override {
            return config.has_reference_projection ? "ideogram4_6" : "ideogram4";
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
            if (has_uncond_model) {
                uncond_model.get_param_tensors(tensors, this->uncond_prefix);
            }
        }

        ggml_cgraph* build_graph(const sd::Tensor<float>& x_tensor,
                                 const sd::Tensor<float>& timesteps_tensor,
                                 const sd::Tensor<float>& context_tensor,
                                 const std::vector<sd::Tensor<float>>* reference_latents,
                                 bool use_uncond_model = false) {
            ggml_cgraph* gf        = new_graph_custom(IDEOGRAM4_GRAPH_SIZE);
            ggml_tensor* x         = make_input(x_tensor);
            ggml_tensor* timesteps = make_input(timesteps_tensor);
            GGML_ASSERT(x->ne[3] == 1);
            Ideogram4Transformer& active_model = use_uncond_model ? uncond_model : model;

            ggml_tensor* context = nullptr;
            int64_t context_len  = 0;
            if (!context_tensor.empty()) {
                context     = make_input(context_tensor);
                context_len = context->ne[1];
            }

            std::vector<ggml_tensor*> references;
            std::vector<std::pair<int, int>> reference_grids;
            int64_t ref_len = 0;
            if (config.has_reference_projection && reference_latents) {
                const int reference_stride = REFERENCE_PATCH_SIZE / config.patch_size;
                for (const auto& latent : *reference_latents) {
                    auto ref = make_input(latent);
                    references.push_back(ref);
                    const int height = static_cast<int>(ref->ne[1] / reference_stride);
                    const int width  = static_cast<int>(ref->ne[0] / reference_stride);
                    reference_grids.emplace_back(height, width);
                    ref_len += int64_t(height) * width;
                }
            }

            int64_t grid_w   = x->ne[0];
            int64_t grid_h   = x->ne[1];
            int64_t cond_len = context_len + ref_len;
            int64_t pos_len  = cond_len + grid_h * grid_w;
            int64_t head_dim = config.emb_dim / config.num_heads;

            auto runner_ctx = get_context();
            sd::PECacheKey pe_key("ideogram4.pe");
            pe_key.add(grid_h).add(grid_w).add(x->ne[3]).add(context_len).add(head_dim).add(pos_len).add(config.rope_theta);
            pe_key.add(config.mrope_section).add(circular_x_enabled).add(circular_y_enabled);
            for (const auto& [height, width] : reference_grids) {
                pe_key.add(height).add(width);
            }
            auto pe = make_input(pe_cache_.get_or_create(pe_key, [&]() {
                auto pe_vec = finish_rope_pe(gen_ideogram4_pe(static_cast<int>(grid_h),
                                                              static_cast<int>(grid_w),
                                                              static_cast<int>(x->ne[3]),
                                                              static_cast<int>(context_len),
                                                              static_cast<int>(head_dim),
                                                              static_cast<int>(config.rope_theta),
                                                              config.mrope_section,
                                                              reference_grids));
                return sd::Tensor<float>({2, 2, head_dim / 2, pos_len}, std::move(pe_vec));
            }));

            image_indicator_vec.assign(static_cast<size_t>(pos_len), 1);
            std::fill_n(image_indicator_vec.begin(), cond_len, 0);
            auto indicator = ggml_new_tensor_2d(compute_ctx, GGML_TYPE_I32, pos_len, x->ne[3]);
            set_backend_tensor_data(indicator, image_indicator_vec.data());

            ggml_tensor* ref_indicator = nullptr;
            if (config.has_reference_projection) {
                reference_indicator_vec.assign(static_cast<size_t>(pos_len), 0);
                std::fill_n(reference_indicator_vec.begin() + context_len, ref_len, 1);
                ref_indicator = ggml_new_tensor_2d(compute_ctx, GGML_TYPE_I32, pos_len, x->ne[3]);
                set_backend_tensor_data(ref_indicator, reference_indicator_vec.data());
            }

            ggml_tensor* out = active_model.forward(&runner_ctx, x, timesteps, context, pe, indicator, ref_indicator, references);
            ggml_build_forward_expand(gf, out);
            return gf;
        }

        sd::Tensor<float> compute(int n_threads,
                                  const sd::Tensor<float>& x,
                                  const sd::Tensor<float>& timesteps,
                                  const sd::Tensor<float>& context,
                                  const std::vector<sd::Tensor<float>>* references,
                                  bool use_uncond_model = false) {
            auto get_graph = [&]() -> ggml_cgraph* {
                return build_graph(x, timesteps, context, references, use_uncond_model);
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), x.dim());
        }

        sd::Tensor<float> compute(int n_threads,
                                  const DiffusionParams& diffusion_params) override {
            GGML_ASSERT(diffusion_params.x != nullptr);
            GGML_ASSERT(diffusion_params.timesteps != nullptr);
            if (config.has_reference_projection && diffusion_params.ref_latents) {
                const int stride = REFERENCE_PATCH_SIZE / config.patch_size;
                int64_t tokens   = 0;
                for (const auto& ref : *diffusion_params.ref_latents) {
                    const auto& shape = ref.shape();
                    if (shape.size() != 4 || shape[2] != config.in_channels || shape[3] != 1 ||
                        shape[0] <= 0 || shape[1] <= 0 || shape[0] % stride || shape[1] % stride) {
                        LOG_ERROR("Ideogram 4.6 reference latents require even spatial dimensions and 128 channels");
                        return {};
                    }
                    tokens += (shape[0] / stride) * (shape[1] / stride);
                }
                if (tokens > 20480) {
                    LOG_ERROR("Ideogram 4.6 reference images exceed the 20480-token limit");
                    return {};
                }
            }
            bool use_uncond_model = should_use_uncond_model(diffusion_params);
            return compute(n_threads,
                           *diffusion_params.x,
                           *diffusion_params.timesteps,
                           tensor_or_empty(diffusion_params.context),
                           diffusion_params.ref_latents,
                           use_uncond_model);
        }
    };
}  // namespace Ideogram4

#endif  // __SD_MODEL_DIFFUSION_IDEOGRAM4_HPP__

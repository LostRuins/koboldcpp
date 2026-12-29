#ifndef __SD_MODEL_DIFFUSION_Z_IMAGE_HPP__
#define __SD_MODEL_DIFFUSION_Z_IMAGE_HPP__

#include <algorithm>
#include <cinttypes>
#include "core/pe_cache.h"

#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#include "core/ggml_tensor_utils.h"
#include "core/util.h"
#include "model/common/ggml_block.hpp"
#include "model/diffusion/flux.hpp"
#include "model/diffusion/mmdit.hpp"
#include "model/diffusion/model.hpp"
#include "model_loader.h"

// Ref: https://github.com/Alpha-VLLM/Lumina-Image-2.0/blob/main/model/model.py
// Ref: https://github.com/huggingface/diffusers/pull/12703

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

namespace ZImage {
    constexpr int Z_IMAGE_GRAPH_SIZE  = 24576;
    constexpr int ADALN_EMBED_DIM     = 256;
    constexpr int SEQ_MULTI_OF        = 32;
    constexpr int CONTROL_IN_CHANNELS = 33;

    struct ZImageConfig {
        int patch_size             = 2;
        int64_t hidden_size        = 3840;
        int64_t in_channels        = 16;
        int64_t out_channels       = 16;
        int64_t num_layers         = 30;
        int64_t num_refiner_layers = 2;
        int64_t head_dim           = 128;
        int64_t num_heads          = 30;
        int64_t num_kv_heads       = 30;
        int64_t multiple_of        = 256;
        float ffn_dim_multiplier   = 8.0f / 3.0f;
        float norm_eps             = 1e-5f;
        bool qk_norm               = true;
        int64_t cap_feat_dim       = 2560;
        int theta                  = 256;
        std::vector<int> axes_dim  = {32, 48, 48};
        int64_t axes_dim_sum       = 128;

        static ZImageConfig detect_from_weights(const String2TensorStorage& tensor_storage_map, const std::string& prefix) {
            ZImageConfig config;
            int64_t detected_layers          = 0;
            int64_t detected_refiner_layers  = 0;
            int64_t detected_context_refiner = 0;
            int64_t detected_head_dim        = 0;
            int64_t detected_qkv_dim         = 0;

            for (const auto& [name, tensor_storage] : tensor_storage_map) {
                if (!starts_with(name, prefix)) {
                    continue;
                }
                if (ends_with(name, "x_embedder.weight") && tensor_storage.n_dims == 2) {
                    int64_t patch_area = config.patch_size * config.patch_size;
                    config.in_channels = tensor_storage.logical_ne0() / patch_area;
                    config.hidden_size = tensor_storage.ne[1];
                } else if (ends_with(name, "cap_embedder.1.weight") && tensor_storage.n_dims == 2) {
                    config.cap_feat_dim = tensor_storage.logical_ne0();
                    config.hidden_size  = tensor_storage.ne[1];
                } else if (ends_with(name, "layers.0.attention.q_norm.weight") && tensor_storage.n_dims == 1) {
                    detected_head_dim = tensor_storage.ne[0];
                } else if (ends_with(name, "layers.0.attention.qkv.weight") && tensor_storage.n_dims == 2) {
                    detected_qkv_dim = tensor_storage.ne[1];
                } else if (ends_with(name, "final_layer.linear.weight") && tensor_storage.n_dims == 2) {
                    int64_t patch_area  = config.patch_size * config.patch_size;
                    config.out_channels = tensor_storage.ne[1] / patch_area;
                }

                size_t pos = name.find("layers.");
                if (pos != std::string::npos) {
                    auto items = split_string(name.substr(pos), '.');
                    if (items.size() > 1) {
                        int block_index = atoi(items[1].c_str());
                        detected_layers = std::max<int64_t>(detected_layers, block_index + 1);
                    }
                }
                pos = name.find("noise_refiner.");
                if (pos != std::string::npos) {
                    auto items = split_string(name.substr(pos), '.');
                    if (items.size() > 1) {
                        int block_index         = atoi(items[1].c_str());
                        detected_refiner_layers = std::max<int64_t>(detected_refiner_layers, block_index + 1);
                    }
                }
                pos = name.find("context_refiner.");
                if (pos != std::string::npos) {
                    auto items = split_string(name.substr(pos), '.');
                    if (items.size() > 1) {
                        int block_index          = atoi(items[1].c_str());
                        detected_context_refiner = std::max<int64_t>(detected_context_refiner, block_index + 1);
                    }
                }
            }
            if (detected_layers > 0) {
                config.num_layers = detected_layers;
            }
            if (detected_refiner_layers > 0 || detected_context_refiner > 0) {
                config.num_refiner_layers = std::max(detected_refiner_layers, detected_context_refiner);
            }
            if (detected_head_dim > 0) {
                config.head_dim  = detected_head_dim;
                config.num_heads = config.hidden_size / config.head_dim;
                if (detected_qkv_dim > 0) {
                    int64_t qkv_heads   = detected_qkv_dim / config.head_dim;
                    config.num_kv_heads = std::max<int64_t>(1, (qkv_heads - config.num_heads) / 2);
                }
            }
            LOG_VERBOSE("z_image: num_layers = %" PRId64 ", num_refiner_layers = %" PRId64 ", hidden_size = %" PRId64 ", num_heads = %" PRId64 ", num_kv_heads = %" PRId64 ", in_channels = %" PRId64 ", out_channels = %" PRId64,
                        config.num_layers,
                        config.num_refiner_layers,
                        config.hidden_size,
                        config.num_heads,
                        config.num_kv_heads,
                        config.in_channels,
                        config.out_channels);
            return config;
        }
    };

    struct JointAttention : public GGMLBlock {
    protected:
        int64_t head_dim;
        int64_t num_heads;
        int64_t num_kv_heads;
        bool qk_norm;
        bool split_qkv;

    public:
        JointAttention(int64_t hidden_size,
                       int64_t head_dim,
                       int64_t num_heads,
                       int64_t num_kv_heads,
                       bool qk_norm,
                       bool norm_elementwise_affine = true,
                       bool split_qkv               = false,
                       float qk_norm_eps            = 1e-6f)
            : head_dim(head_dim), num_heads(num_heads), num_kv_heads(num_kv_heads), qk_norm(qk_norm), split_qkv(split_qkv) {
            float scale = 1.f;
            if (split_qkv) {
                blocks["to_q"]     = std::make_shared<Linear>(hidden_size, num_heads * head_dim, false);
                blocks["to_k"]     = std::make_shared<Linear>(hidden_size, num_kv_heads * head_dim, false);
                blocks["to_v"]     = std::make_shared<Linear>(hidden_size, num_kv_heads * head_dim, false);
                blocks["to_out.0"] = std::make_shared<Linear>(num_heads * head_dim, hidden_size, false, false, false, scale);
            } else {
                blocks["qkv"] = std::make_shared<Linear>(hidden_size, (num_heads + num_kv_heads * 2) * head_dim, false);
                blocks["out"] = std::make_shared<Linear>(num_heads * head_dim, hidden_size, false, false, false, scale);
            }
            if (qk_norm) {
                blocks["q_norm"] = std::make_shared<RMSNorm>(head_dim, qk_norm_eps, norm_elementwise_affine);
                blocks["k_norm"] = std::make_shared<RMSNorm>(head_dim, qk_norm_eps, norm_elementwise_affine);
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* pe,
                             ggml_tensor* mask = nullptr) {
            // x: [N, n_token, hidden_size]
            int64_t n_token = x->ne[1];
            int64_t N       = x->ne[2];
            auto out_proj   = std::dynamic_pointer_cast<Linear>(blocks[split_qkv ? "to_out.0" : "out"]);

            if (out_proj->has_quantized_weight()) {
                out_proj->set_scale(1.f / 16.f);
            }

            if (split_qkv) {
                auto q_proj = std::dynamic_pointer_cast<Linear>(blocks["to_q"]);
                auto k_proj = std::dynamic_pointer_cast<Linear>(blocks["to_k"]);
                auto v_proj = std::dynamic_pointer_cast<Linear>(blocks["to_v"]);

                out_proj->set_precision_flags(GGML_PRECISION_F32_ROCM);
                q_proj->set_precision_flags(GGML_PRECISION_F32_ROCM);
                k_proj->set_precision_flags(GGML_PRECISION_F32_ROCM);
                v_proj->set_precision_flags(GGML_PRECISION_F32_ROCM);

                auto q = ggml_reshape_4d(ctx->ggml_ctx, q_proj->forward(ctx, x), head_dim, num_heads, n_token, N);
                auto k = ggml_reshape_4d(ctx->ggml_ctx, k_proj->forward(ctx, x), head_dim, num_kv_heads, n_token, N);
                auto v = ggml_reshape_4d(ctx->ggml_ctx, v_proj->forward(ctx, x), head_dim, num_kv_heads, n_token, N);

                if (qk_norm) {
                    q = std::dynamic_pointer_cast<RMSNorm>(blocks["q_norm"])->forward(ctx, q);
                    k = std::dynamic_pointer_cast<RMSNorm>(blocks["k_norm"])->forward(ctx, k);
                }

                auto out = Rope::attention(ctx, q, k, v, pe, mask, 1.f / 128.f);
                return out_proj->forward(ctx, out);
            }

            auto qkv_proj = std::dynamic_pointer_cast<Linear>(blocks["qkv"]);

            out_proj->set_precision_flags(GGML_PRECISION_F32_ROCM);
            qkv_proj->set_precision_flags(GGML_PRECISION_F32_ROCM);

            auto qkv = qkv_proj->forward(ctx, x);                                                                            // [N, n_token, (num_heads + num_kv_heads*2)*head_dim]
            qkv      = ggml_reshape_4d(ctx->ggml_ctx, qkv, head_dim, num_heads + num_kv_heads * 2, qkv->ne[1], qkv->ne[2]);  // [N, n_token, num_heads + num_kv_heads*2, head_dim]

            auto q = ggml_view_4d(ctx->ggml_ctx,
                                  qkv,
                                  qkv->ne[0],
                                  num_heads,
                                  qkv->ne[2],
                                  qkv->ne[3],
                                  qkv->nb[1],
                                  qkv->nb[2],
                                  qkv->nb[3],
                                  0);  // [N, n_token, num_heads, head_dim]
            auto k = ggml_view_4d(ctx->ggml_ctx,
                                  qkv,
                                  qkv->ne[0],
                                  num_kv_heads,
                                  qkv->ne[2],
                                  qkv->ne[3],
                                  qkv->nb[1],
                                  qkv->nb[2],
                                  qkv->nb[3],
                                  num_heads * qkv->nb[1]);  // [N, n_token, num_kv_heads, head_dim]
            auto v = ggml_view_4d(ctx->ggml_ctx,
                                  qkv,
                                  qkv->ne[0],
                                  num_kv_heads,
                                  qkv->ne[2],
                                  qkv->ne[3],
                                  qkv->nb[1],
                                  qkv->nb[2],
                                  qkv->nb[3],
                                  (num_heads + num_kv_heads) * qkv->nb[1]);  // [N, n_token, num_kv_heads, head_dim]

            if (qk_norm) {
                auto q_norm = std::dynamic_pointer_cast<RMSNorm>(blocks["q_norm"]);
                auto k_norm = std::dynamic_pointer_cast<RMSNorm>(blocks["k_norm"]);

                q = q_norm->forward(ctx, q);
                k = k_norm->forward(ctx, k);
            }

            x = Rope::attention(ctx, q, k, v, pe, mask, 1.f / 128.f);  // [N, n_token, num_heads * head_dim]

            x = out_proj->forward(ctx, x);  // [N, n_token, hidden_size]
            return x;
        }
    };

    class FeedForward : public GGMLBlock {
    public:
        FeedForward(int64_t dim,
                    int64_t hidden_dim,
                    int64_t multiple_of,
                    float ffn_dim_multiplier = 0.f) {
            if (ffn_dim_multiplier > 0.f) {
                hidden_dim = static_cast<int64_t>(ffn_dim_multiplier * hidden_dim);
            }
            hidden_dim   = multiple_of * ((hidden_dim + multiple_of - 1) / multiple_of);
            blocks["w1"] = std::make_shared<Linear>(dim, hidden_dim, false);

            bool force_prec_f32 = false;
            float scale         = 1.f / 128.f;

            // The purpose of the scale here is to prevent NaN issues in certain situations.
            // For example, when using CUDA but the weights are k-quants.
            blocks["w2"] = std::make_shared<Linear>(hidden_dim, dim, false, false, force_prec_f32, scale);
            blocks["w3"] = std::make_shared<Linear>(dim, hidden_dim, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto w1 = std::dynamic_pointer_cast<Linear>(blocks["w1"]);
            auto w2 = std::dynamic_pointer_cast<Linear>(blocks["w2"]);
            auto w3 = std::dynamic_pointer_cast<Linear>(blocks["w3"]);

            w2->set_precision_flags(GGML_PRECISION_F32_VULKAN | GGML_PRECISION_F32_ROCM);

            auto x1 = w1->forward(ctx, x);
            auto x3 = w3->forward(ctx, x);
            x       = ggml_swiglu_split(ctx->ggml_ctx, x1, x3);
            x       = w2->forward(ctx, x);

            return x;
        }
    };

    __STATIC_INLINE__ ggml_tensor* modulate(GGMLRunnerContext* ctx,
                                            ggml_tensor* x,
                                            ggml_tensor* scale) {
        // x: [N, L, C]
        // scale: [N, C], or [N, L, C] when the caller modulates per token (LLaDA-Image editing
        // feeds a per-token timestep embedding so each segment carries its own modulation).
        if (scale->ne[1] != x->ne[1]) {
            scale = ggml_reshape_3d(ctx->ggml_ctx, scale, scale->ne[0], 1, scale->ne[1]);  // [N, 1, C]
        }
        return ggml_ext_modulate(ctx, x, nullptr, scale);
    }

    struct JointTransformerBlock : public GGMLBlock {
    protected:
        bool modulation;

    public:
        JointTransformerBlock(int layer_id,
                              int64_t hidden_size,
                              int64_t head_dim,
                              int64_t num_heads,
                              int64_t num_kv_heads,
                              int64_t multiple_of,
                              float ffn_dim_multiplier,
                              float norm_eps,
                              bool qk_norm,
                              bool modulation              = true,
                              bool norm_elementwise_affine = true,
                              bool split_qkv               = false,
                              float qk_norm_eps            = 1e-6f)
            : modulation(modulation) {
            blocks["attention"]       = std::make_shared<JointAttention>(hidden_size, head_dim, num_heads, num_kv_heads, qk_norm, norm_elementwise_affine, split_qkv, qk_norm_eps);
            blocks["feed_forward"]    = std::make_shared<FeedForward>(hidden_size, hidden_size, multiple_of, ffn_dim_multiplier);
            blocks["attention_norm1"] = std::make_shared<RMSNorm>(hidden_size, norm_eps, norm_elementwise_affine);
            blocks["ffn_norm1"]       = std::make_shared<RMSNorm>(hidden_size, norm_eps, norm_elementwise_affine);
            blocks["attention_norm2"] = std::make_shared<RMSNorm>(hidden_size, norm_eps, norm_elementwise_affine);
            blocks["ffn_norm2"]       = std::make_shared<RMSNorm>(hidden_size, norm_eps, norm_elementwise_affine);
            if (modulation) {
                blocks["adaLN_modulation.0"] = std::make_shared<Linear>(MIN(hidden_size, ADALN_EMBED_DIM), 4 * hidden_size);
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* pe,
                             ggml_tensor* mask        = nullptr,
                             ggml_tensor* adaln_input = nullptr) {
            auto attention       = std::dynamic_pointer_cast<JointAttention>(blocks["attention"]);
            auto feed_forward    = std::dynamic_pointer_cast<FeedForward>(blocks["feed_forward"]);
            auto attention_norm1 = std::dynamic_pointer_cast<RMSNorm>(blocks["attention_norm1"]);
            auto ffn_norm1       = std::dynamic_pointer_cast<RMSNorm>(blocks["ffn_norm1"]);
            auto attention_norm2 = std::dynamic_pointer_cast<RMSNorm>(blocks["attention_norm2"]);
            auto ffn_norm2       = std::dynamic_pointer_cast<RMSNorm>(blocks["ffn_norm2"]);

            if (modulation) {
                GGML_ASSERT(adaln_input != nullptr);
                auto adaLN_modulation_0 = std::dynamic_pointer_cast<Linear>(blocks["adaLN_modulation.0"]);

                auto m         = adaLN_modulation_0->forward(ctx, adaln_input);  // [N, 4 * hidden_size]
                auto mods      = ggml_ext_chunk(ctx, m, 4, 0);
                auto scale_msa = mods[0];
                auto gate_msa  = mods[1];
                auto scale_mlp = mods[2];
                auto gate_mlp  = mods[3];

                auto residual = x;
                x             = modulate(ctx, attention_norm1->forward(ctx, x), scale_msa);
                x             = attention->forward(ctx, x, pe, mask);
                x             = attention_norm2->forward(ctx, x);
                x             = ggml_mul(ctx->ggml_ctx, x, ggml_tanh(ctx->ggml_ctx, gate_msa));
                x             = ggml_add(ctx->ggml_ctx, x, residual);

                residual = x;
                x        = modulate(ctx, ffn_norm1->forward(ctx, x), scale_mlp);
                x        = feed_forward->forward(ctx, x);
                x        = ffn_norm2->forward(ctx, x);
                x        = ggml_mul(ctx->ggml_ctx, x, ggml_tanh(ctx->ggml_ctx, gate_mlp));
                x        = ggml_add(ctx->ggml_ctx, x, residual);
            } else {
                GGML_ASSERT(adaln_input == nullptr);

                auto residual = x;
                x             = attention_norm1->forward(ctx, x);
                x             = attention->forward(ctx, x, pe, mask);
                x             = attention_norm2->forward(ctx, x);
                x             = ggml_add(ctx->ggml_ctx, x, residual);

                residual = x;
                x        = ffn_norm1->forward(ctx, x);
                x        = feed_forward->forward(ctx, x);
                x        = ffn_norm2->forward(ctx, x);
                x        = ggml_add(ctx->ggml_ctx, x, residual);
            }

            return x;
        }
    };

    struct ZImageControlTransformerBlock : public GGMLBlock {
    protected:
        int block_id;
        bool has_before_proj;
        int64_t hidden_size;
        int64_t head_dim;
        int64_t num_heads;
        int64_t num_kv_heads;
        bool qk_norm;

    public:
        ZImageControlTransformerBlock(int block_id,
                                      int64_t hidden_size,
                                      int64_t head_dim,
                                      int64_t num_heads,
                                      int64_t num_kv_heads,
                                      int64_t multiple_of,
                                      float ffn_dim_multiplier,
                                      float norm_eps,
                                      bool qk_norm,
                                      bool with_before_proj        = false,
                                      bool norm_elementwise_affine = true,
                                      float qk_norm_eps            = 1e-6f)
            : block_id(block_id),
              has_before_proj(with_before_proj),
              hidden_size(hidden_size),
              head_dim(head_dim),
              num_heads(num_heads),
              num_kv_heads(num_kv_heads),
              qk_norm(qk_norm) {
            blocks["attention.to_q"]     = std::make_shared<Linear>(hidden_size, num_heads * head_dim, false);
            blocks["attention.to_k"]     = std::make_shared<Linear>(hidden_size, num_kv_heads * head_dim, false);
            blocks["attention.to_v"]     = std::make_shared<Linear>(hidden_size, num_kv_heads * head_dim, false);
            blocks["attention.to_out.0"] = std::make_shared<Linear>(num_heads * head_dim, hidden_size, false);
            if (qk_norm) {
                blocks["attention.norm_q"] = std::make_shared<RMSNorm>(head_dim, qk_norm_eps, norm_elementwise_affine);
                blocks["attention.norm_k"] = std::make_shared<RMSNorm>(head_dim, qk_norm_eps, norm_elementwise_affine);
            }
            blocks["attention_norm1"]    = std::make_shared<RMSNorm>(hidden_size, norm_eps, norm_elementwise_affine);
            blocks["ffn_norm1"]          = std::make_shared<RMSNorm>(hidden_size, norm_eps, norm_elementwise_affine);
            blocks["attention_norm2"]    = std::make_shared<RMSNorm>(hidden_size, norm_eps, norm_elementwise_affine);
            blocks["ffn_norm2"]          = std::make_shared<RMSNorm>(hidden_size, norm_eps, norm_elementwise_affine);
            blocks["feed_forward"]       = std::make_shared<FeedForward>(hidden_size, hidden_size, multiple_of, ffn_dim_multiplier);
            blocks["adaLN_modulation.0"] = std::make_shared<Linear>(MIN(hidden_size, ADALN_EMBED_DIM), 4 * hidden_size);
            if (with_before_proj) {
                blocks["before_proj"] = std::make_shared<Linear>(hidden_size, hidden_size);
            }
            blocks["after_proj"] = std::make_shared<Linear>(hidden_size, hidden_size);
        }

        ggml_tensor* forward_attention(GGMLRunnerContext* ctx,
                                       ggml_tensor* c,
                                       ggml_tensor* pe) {
            auto to_q     = std::dynamic_pointer_cast<Linear>(blocks["attention.to_q"]);
            auto to_k     = std::dynamic_pointer_cast<Linear>(blocks["attention.to_k"]);
            auto to_v     = std::dynamic_pointer_cast<Linear>(blocks["attention.to_v"]);
            auto out_proj = std::dynamic_pointer_cast<Linear>(blocks["attention.to_out.0"]);

            if (out_proj->has_quantized_weight()) {
                out_proj->set_scale(1.f / 16.f);
            }

            int64_t n_token = c->ne[1];
            int64_t N       = c->ne[2];

            out_proj->set_precision_flags(GGML_PRECISION_F32_ROCM);
            to_q->set_precision_flags(GGML_PRECISION_F32_ROCM);
            to_k->set_precision_flags(GGML_PRECISION_F32_ROCM);
            to_v->set_precision_flags(GGML_PRECISION_F32_ROCM);

            auto q = ggml_reshape_4d(ctx->ggml_ctx, to_q->forward(ctx, c), head_dim, num_heads, n_token, N);
            auto k = ggml_reshape_4d(ctx->ggml_ctx, to_k->forward(ctx, c), head_dim, num_kv_heads, n_token, N);
            auto v = ggml_reshape_4d(ctx->ggml_ctx, to_v->forward(ctx, c), head_dim, num_kv_heads, n_token, N);

            if (qk_norm) {
                q = std::dynamic_pointer_cast<RMSNorm>(blocks["attention.norm_q"])->forward(ctx, q);
                k = std::dynamic_pointer_cast<RMSNorm>(blocks["attention.norm_k"])->forward(ctx, k);
            }

            auto out = Rope::attention(ctx, q, k, v, pe, nullptr, 1.f / 128.f);
            return out_proj->forward(ctx, out);
        }

        std::pair<ggml_tensor*, ggml_tensor*> forward(GGMLRunnerContext* ctx,
                                                      ggml_tensor* c,
                                                      ggml_tensor* pe,
                                                      ggml_tensor* skip,
                                                      ggml_tensor* t_emb) {
            auto attention_norm1    = std::dynamic_pointer_cast<RMSNorm>(blocks["attention_norm1"]);
            auto ffn_norm1          = std::dynamic_pointer_cast<RMSNorm>(blocks["ffn_norm1"]);
            auto attention_norm2    = std::dynamic_pointer_cast<RMSNorm>(blocks["attention_norm2"]);
            auto ffn_norm2          = std::dynamic_pointer_cast<RMSNorm>(blocks["ffn_norm2"]);
            auto feed_forward       = std::dynamic_pointer_cast<FeedForward>(blocks["feed_forward"]);
            auto adaLN_modulation_0 = std::dynamic_pointer_cast<Linear>(blocks["adaLN_modulation.0"]);
            auto after_proj         = std::dynamic_pointer_cast<Linear>(blocks["after_proj"]);

            if (block_id == 0 && has_before_proj) {
                GGML_ASSERT(skip != nullptr);
                auto before_proj = std::dynamic_pointer_cast<Linear>(blocks["before_proj"]);
                c                = ggml_add(ctx->ggml_ctx, before_proj->forward(ctx, c), skip);
            }

            auto m         = adaLN_modulation_0->forward(ctx, t_emb);
            auto mods      = ggml_ext_chunk(ctx, m, 4, 0);
            auto scale_msa = mods[0];
            auto gate_msa  = mods[1];
            auto scale_mlp = mods[2];
            auto gate_mlp  = mods[3];

            auto residual = c;
            c             = modulate(ctx, attention_norm1->forward(ctx, c), scale_msa);
            c             = forward_attention(ctx, c, pe);
            c             = attention_norm2->forward(ctx, c);
            c             = ggml_mul(ctx->ggml_ctx, c, ggml_tanh(ctx->ggml_ctx, gate_msa));
            c             = ggml_add(ctx->ggml_ctx, c, residual);

            residual = c;
            c        = modulate(ctx, ffn_norm1->forward(ctx, c), scale_mlp);
            c        = feed_forward->forward(ctx, c);
            c        = ffn_norm2->forward(ctx, c);
            c        = ggml_mul(ctx->ggml_ctx, c, ggml_tanh(ctx->ggml_ctx, gate_mlp));
            c        = ggml_add(ctx->ggml_ctx, c, residual);

            return {after_proj->forward(ctx, c), c};
        }
    };

    struct FinalLayer : public GGMLBlock {
    public:
        FinalLayer(int64_t hidden_size,
                   int64_t patch_size,
                   int64_t out_channels) {
            blocks["norm_final"]         = std::make_shared<LayerNorm>(hidden_size, 1e-06f, false);
            blocks["linear"]             = std::make_shared<Linear>(hidden_size, patch_size * patch_size * out_channels, true, true);
            blocks["adaLN_modulation.1"] = std::make_shared<Linear>(MIN(hidden_size, ADALN_EMBED_DIM), hidden_size);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* c) {
            // x: [N, n_token, hidden_size]
            // c: [N, hidden_size]
            // return: [N, n_token, patch_size * patch_size * out_channels]
            auto norm_final         = std::dynamic_pointer_cast<LayerNorm>(blocks["norm_final"]);
            auto linear             = std::dynamic_pointer_cast<Linear>(blocks["linear"]);
            auto adaLN_modulation_1 = std::dynamic_pointer_cast<Linear>(blocks["adaLN_modulation.1"]);

            auto scale = adaLN_modulation_1->forward(ctx, ggml_silu(ctx->ggml_ctx, c));  // [N, hidden_size]
            x          = norm_final->forward(ctx, x);
            x          = modulate(ctx, x, scale);
            x          = linear->forward(ctx, x);

            return x;
        }
    };

    class ControlNet : public GGMLBlock {
        ZImageConfig config_;
        int num_layers         = 0;
        int num_refiner_layers = 0;

    public:
        static bool has_weights(const String2TensorStorage& weights) {
            return weights.count("control_all_x_embedder.2-1.weight") != 0;
        }

        static ZImageConfig detect_config(const String2TensorStorage& weights) {
            ZImageConfig config;
            const auto projection = weights.find("control_all_x_embedder.2-1.weight");
            const auto q          = weights.find("control_layers.0.attention.to_q.weight");
            const auto k          = weights.find("control_layers.0.attention.to_k.weight");
            const auto norm       = weights.find("control_layers.0.attention.norm_q.weight");
            if (projection == weights.end() || q == weights.end() || k == weights.end() ||
                projection->second.logical_ne0() != config.patch_size * config.patch_size * CONTROL_IN_CHANNELS)
                throw std::runtime_error("invalid Z-Image ControlNet weights");
            config.hidden_size = projection->second.ne[1];
            config.qk_norm     = norm != weights.end();
            if (config.qk_norm)
                config.head_dim = norm->second.ne[0];
            if (config.head_dim <= 0 || config.hidden_size <= 0 ||
                q->second.ne[1] % config.head_dim || k->second.ne[1] % config.head_dim ||
                q->second.ne[1] == 0 || k->second.ne[1] == 0)
                throw std::runtime_error("invalid Z-Image ControlNet attention dimensions");
            config.num_heads    = q->second.ne[1] / config.head_dim;
            config.num_kv_heads = k->second.ne[1] / config.head_dim;
            return config;
        }

        ControlNet(const ZImageConfig& config, const String2TensorStorage& tensor_storage_map)
            : config_(config) {
            for (const auto& pair : tensor_storage_map) {
                if (starts_with(pair.first, "control_layers.")) {
                    auto items = split_string(pair.first, '.');
                    if (items.size() > 1) {
                        num_layers = std::max(num_layers, atoi(items[1].c_str()) + 1);
                    }
                } else if (starts_with(pair.first, "control_noise_refiner.")) {
                    auto items = split_string(pair.first, '.');
                    if (items.size() > 1) {
                        num_refiner_layers = std::max(num_refiner_layers, atoi(items[1].c_str()) + 1);
                    }
                }
            }

            if (num_layers <= 0 || num_refiner_layers <= 0)
                throw std::runtime_error("Z-Image ControlNet requires main and noise refiner blocks");

            blocks["control_all_x_embedder.2-1"] = std::make_shared<Linear>(config.patch_size * config.patch_size * CONTROL_IN_CHANNELS, config.hidden_size);

            for (int i = 0; i < num_refiner_layers; i++) {
                std::string name = "control_noise_refiner." + std::to_string(i);
                auto block       = std::make_shared<ZImageControlTransformerBlock>(i,
                                                                                   config.hidden_size,
                                                                                   config.head_dim,
                                                                                   config.num_heads,
                                                                                   config.num_kv_heads,
                                                                                   config.multiple_of,
                                                                                   config.ffn_dim_multiplier,
                                                                                   config.norm_eps,
                                                                                   config.qk_norm,
                                                                                   tensor_storage_map.find(name + ".before_proj.weight") != tensor_storage_map.end());

                blocks[name] = block;
            }

            for (int i = 0; i < num_layers; i++) {
                std::string name = "control_layers." + std::to_string(i);
                auto block       = std::make_shared<ZImageControlTransformerBlock>(i,
                                                                                   config.hidden_size,
                                                                                   config.head_dim,
                                                                                   config.num_heads,
                                                                                   config.num_kv_heads,
                                                                                   config.multiple_of,
                                                                                   config.ffn_dim_multiplier,
                                                                                   config.norm_eps,
                                                                                   config.qk_norm,
                                                                                   tensor_storage_map.find(name + ".before_proj.weight") != tensor_storage_map.end());

                blocks[name] = block;
            }
        }

        bool compatible(const ZImageConfig& config) const {
            return config_.patch_size == config.patch_size && config_.hidden_size == config.hidden_size &&
                   config_.head_dim == config.head_dim && config_.num_heads == config.num_heads &&
                   config_.num_kv_heads == config.num_kv_heads && num_refiner_layers == config.num_refiner_layers &&
                   num_layers <= (config.num_layers + 1) / 2;
        }

        ggml_tensor* forward_refiner(GGMLRunnerContext* ctx,
                                     ggml_tensor* control,
                                     ggml_tensor* img,
                                     ggml_tensor* img_pe,
                                     ggml_tensor* img_pad_token,
                                     ggml_tensor* t_emb,
                                     float strength,
                                     const std::string& group,
                                     std::vector<ggml_tensor*>& ref_hints) const {
            auto all_x_embedder = std::dynamic_pointer_cast<Linear>(blocks.at("control_all_x_embedder.2-1"));

            auto c = all_x_embedder->forward(ctx, control);
            sd::ggml_graph_cut::mark_graph_cut(c, group + ".prelude", "control");

            int64_t N       = c->ne[2];
            int64_t n_token = c->ne[1];

            int64_t n_pad_token = Rope::bound_mod(static_cast<int>(n_token), SEQ_MULTI_OF);
            if (n_pad_token > 0) {
                auto ctrl_pad_tokens = ggml_repeat_4d(ctx->ggml_ctx, img_pad_token, img_pad_token->ne[0], n_pad_token, N, 1);
                c                    = ggml_concat(ctx->ggml_ctx, c, ctrl_pad_tokens, 1);
            }

            for (int i = 0; i < num_refiner_layers; i++) {
                auto block = std::dynamic_pointer_cast<ZImageControlTransformerBlock>(blocks.at("control_noise_refiner." + std::to_string(i)));

                auto out = block->forward(ctx, c, img_pe, img, t_emb);
                c        = out.second;
                ref_hints.push_back(ggml_ext_scale(ctx, out.first, strength));
                sd::ggml_graph_cut::mark_graph_cut(c, group + ".noise_refiner." + std::to_string(i), "control");
            }

            return c;
        }

        std::vector<ggml_tensor*> forward_main(GGMLRunnerContext* ctx,
                                               ggml_tensor* control_ctx,
                                               ggml_tensor* img_c,
                                               ggml_tensor* txt,
                                               ggml_tensor* pe,
                                               ggml_tensor* t_emb,
                                               float strength,
                                               const std::string& group) const {
            auto unified_c    = ggml_concat(ctx->ggml_ctx, txt, img_c, 1);
            auto ctrl_unified = ggml_concat(ctx->ggml_ctx, txt, control_ctx, 1);

            std::vector<ggml_tensor*> main_hints;
            main_hints.reserve(num_layers);

            for (int i = 0; i < num_layers; i++) {
                auto block = std::dynamic_pointer_cast<ZImageControlTransformerBlock>(blocks.at("control_layers." + std::to_string(i)));

                auto out     = block->forward(ctx, ctrl_unified, pe, unified_c, t_emb);
                ctrl_unified = out.second;
                main_hints.push_back(ggml_ext_scale(ctx, out.first, strength));
                sd::ggml_graph_cut::mark_graph_cut(ctrl_unified, group + ".layers." + std::to_string(i), "control");
            }

            return main_hints;
        }
    };

    struct ControlNetRunner : public GGMLRunner {
        ControlNet model;

        ControlNetRunner(ggml_backend_t backend, const String2TensorStorage& weights, const std::shared_ptr<RunnerWeightManager>& manager)
            : GGMLRunner(backend, manager), model(ControlNet::detect_config(weights), weights) {
            model.init(params_ctx, weights, "");
        }

        std::string get_desc() override { return "z_image_controlnet"; }
        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) { model.get_param_tensors(tensors, ""); }
        ggml_backend_t compute_backend() const { return runtime_backend; }
        size_t extra_graph_size() const { return weight_adapter ? weight_adapter->get_extra_graph_size() : 0; }
        void configure_branch(GGMLRunnerContext& ctx) const {
            ctx.weight_adapter = weight_adapter;
            ctx.attn_type      = attn_type;
            ctx.linear_scale   = linear_scale;
            ctx.attn_scale     = attn_scale;
        }
    };

    struct GraphControl {
        const ControlNet* model;
        ggml_tensor* hint;
        float strength;
        const ControlNetRunner* runner = nullptr;
    };

    class ZImageModel : public GGMLBlock {
    protected:
        ZImageConfig config;
        std::shared_ptr<ControlNet> embedded_control_;

        void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
            params["cap_pad_token"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config.hidden_size);
            params["x_pad_token"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config.hidden_size);

            if (embedded_control_)
                embedded_control_->init(ctx, tensor_storage_map, "");
        }

    public:
        bool control_enabled() const { return bool(embedded_control_); }

        ZImageModel() = default;
        ZImageModel(ZImageConfig config, const String2TensorStorage& tensor_storage_map = {})
            : config(config) {
            blocks["x_embedder"]     = std::make_shared<Linear>(config.patch_size * config.patch_size * config.in_channels, config.hidden_size);
            blocks["t_embedder"]     = std::make_shared<TimestepEmbedder>(MIN(config.hidden_size, 1024), 256, 256);
            blocks["cap_embedder.0"] = std::make_shared<RMSNorm>(config.cap_feat_dim, config.norm_eps);
            blocks["cap_embedder.1"] = std::make_shared<Linear>(config.cap_feat_dim, config.hidden_size);

            for (int i = 0; i < config.num_refiner_layers; i++) {
                auto block = std::make_shared<JointTransformerBlock>(i,
                                                                     config.hidden_size,
                                                                     config.head_dim,
                                                                     config.num_heads,
                                                                     config.num_kv_heads,
                                                                     config.multiple_of,
                                                                     config.ffn_dim_multiplier,
                                                                     config.norm_eps,
                                                                     config.qk_norm,
                                                                     true);

                blocks["noise_refiner." + std::to_string(i)] = block;
            }

            for (int i = 0; i < config.num_refiner_layers; i++) {
                auto block = std::make_shared<JointTransformerBlock>(i,
                                                                     config.hidden_size,
                                                                     config.head_dim,
                                                                     config.num_heads,
                                                                     config.num_kv_heads,
                                                                     config.multiple_of,
                                                                     config.ffn_dim_multiplier,
                                                                     config.norm_eps,
                                                                     config.qk_norm,
                                                                     false);

                blocks["context_refiner." + std::to_string(i)] = block;
            }

            for (int i = 0; i < config.num_layers; i++) {
                auto block = std::make_shared<JointTransformerBlock>(i,
                                                                     config.hidden_size,
                                                                     config.head_dim,
                                                                     config.num_heads,
                                                                     config.num_kv_heads,
                                                                     config.multiple_of,
                                                                     config.ffn_dim_multiplier,
                                                                     config.norm_eps,
                                                                     config.qk_norm,
                                                                     true);

                blocks["layers." + std::to_string(i)] = block;
            }

            blocks["final_layer"] = std::make_shared<FinalLayer>(config.hidden_size, config.patch_size, config.out_channels);

            if (ControlNet::has_weights(tensor_storage_map))
                embedded_control_ = std::make_shared<ControlNet>(config, tensor_storage_map);
        }

        void get_control_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
            if (embedded_control_)
                embedded_control_->get_param_tensors(tensors, "");
        }

        ggml_tensor* forward_noise_refiner_hinted(GGMLRunnerContext* ctx,
                                                  ggml_tensor* img,
                                                  ggml_tensor* img_pe,
                                                  ggml_tensor* t_emb,
                                                  const std::vector<ggml_tensor*>& ref_hints,
                                                  const std::string& group) {
            GGML_ASSERT(ref_hints.size() == static_cast<size_t>(config.num_refiner_layers));

            auto c = img;
            for (int i = 0; i < config.num_refiner_layers; i++) {
                auto block = std::dynamic_pointer_cast<JointTransformerBlock>(blocks["noise_refiner." + std::to_string(i)]);

                c = block->forward(ctx, c, img_pe, nullptr, t_emb);
                c = ggml_add(ctx->ggml_ctx, c, ref_hints[i]);
                sd::ggml_graph_cut::mark_graph_cut(c, group + ".noise_refiner_hinted." + std::to_string(i), "img");
            }

            return c;
        }

        ggml_tensor* forward_core(GGMLRunnerContext* ctx,
                                  ggml_tensor* x,
                                  ggml_tensor* timestep,
                                  ggml_tensor* context,
                                  ggml_tensor* pe,
                                  const std::vector<GraphControl>& controls) {
            auto x_embedder     = std::dynamic_pointer_cast<Linear>(blocks["x_embedder"]);
            auto t_embedder     = std::dynamic_pointer_cast<TimestepEmbedder>(blocks["t_embedder"]);
            auto cap_embedder_0 = std::dynamic_pointer_cast<RMSNorm>(blocks["cap_embedder.0"]);
            auto cap_embedder_1 = std::dynamic_pointer_cast<Linear>(blocks["cap_embedder.1"]);
            auto norm_final     = std::dynamic_pointer_cast<RMSNorm>(blocks["norm_final"]);
            auto final_layer    = std::dynamic_pointer_cast<FinalLayer>(blocks["final_layer"]);

            auto txt_pad_token = params["cap_pad_token"];
            auto img_pad_token = params["x_pad_token"];

            int64_t N           = x->ne[2];
            int64_t n_img_token = x->ne[1];
            int64_t n_txt_token = context->ne[1];

            auto t_emb = t_embedder->forward(ctx, timestep);

            auto txt = cap_embedder_1->forward(ctx, cap_embedder_0->forward(ctx, context));  // [N, n_txt_token, hidden_size]
            auto img = x_embedder->forward(ctx, x);                                          // [N, n_img_token, hidden_size]
            sd::ggml_graph_cut::mark_graph_cut(txt, "z_image.prelude", "txt");
            sd::ggml_graph_cut::mark_graph_cut(img, "z_image.prelude", "img");
            sd::ggml_graph_cut::mark_graph_cut(t_emb, "z_image.prelude", "t_emb");

            int64_t n_txt_pad_token = Rope::bound_mod(static_cast<int>(n_txt_token), SEQ_MULTI_OF);
            if (n_txt_pad_token > 0) {
                auto txt_pad_tokens = ggml_repeat_4d(ctx->ggml_ctx, txt_pad_token, txt_pad_token->ne[0], n_txt_pad_token, N, 1);
                txt                 = ggml_concat(ctx->ggml_ctx, txt, txt_pad_tokens, 1);  // [N, n_txt_token + n_txt_pad_token, hidden_size]
            }

            int64_t n_img_pad_token = Rope::bound_mod(static_cast<int>(n_img_token), SEQ_MULTI_OF);
            if (n_img_pad_token > 0) {
                auto img_pad_tokens = ggml_repeat_4d(ctx->ggml_ctx, img_pad_token, img_pad_token->ne[0], n_img_pad_token, N, 1);
                img                 = ggml_concat(ctx->ggml_ctx, img, img_pad_tokens, 1);  // [N, n_img_token + n_img_pad_token, hidden_size]
            }

            GGML_ASSERT(txt->ne[1] + img->ne[1] == pe->ne[3]);

            auto txt_pe = ggml_ext_slice(ctx, pe, 3, 0, txt->ne[1]);
            auto img_pe = ggml_ext_slice(ctx, pe, 3, txt->ne[1], pe->ne[3]);

            struct ControlFeatures {
                ggml_tensor* context;
                std::vector<ggml_tensor*> refiner_hints;
                std::string group;
            };
            std::vector<ControlFeatures> features;
            features.reserve(controls.size());
            for (const auto& control : controls) {
                auto& feature    = features.emplace_back();
                feature.group    = controls.size() == 1 ? "z_image.control" : "z_image.control." + std::to_string(features.size() - 1);
                auto control_ctx = *ctx;
                if (control.runner)
                    control.runner->configure_branch(control_ctx);
                feature.context = control.model->forward_refiner(&control_ctx, control.hint, img, img_pe, img_pad_token,
                                                                 t_emb, control.strength, feature.group, feature.refiner_hints);
            }

            ggml_tensor* img_pre_refiner = img;

            for (int i = 0; i < config.num_refiner_layers; i++) {
                auto block = std::dynamic_pointer_cast<JointTransformerBlock>(blocks["context_refiner." + std::to_string(i)]);

                txt = block->forward(ctx, txt, txt_pe, nullptr, nullptr);
                sd::ggml_graph_cut::mark_graph_cut(txt, "z_image.context_refiner." + std::to_string(i), "txt");
            }

            for (int i = 0; i < config.num_refiner_layers; i++) {
                auto block = std::dynamic_pointer_cast<JointTransformerBlock>(blocks["noise_refiner." + std::to_string(i)]);

                img = block->forward(ctx, img, img_pe, nullptr, t_emb);
                sd::ggml_graph_cut::mark_graph_cut(img, "z_image.noise_refiner." + std::to_string(i), "img");
            }

            auto txt_img = ggml_concat(ctx->ggml_ctx, txt, img, 1);  // [N, n_txt_token + n_txt_pad_token + n_img_token + n_img_pad_token, hidden_size]
            sd::ggml_graph_cut::mark_graph_cut(txt_img, "z_image.prelude", "txt_img");

            std::vector<ggml_tensor*> main_hints(config.num_layers, nullptr);
            for (size_t i = 0; i < controls.size(); ++i) {
                const auto& control = controls[i];
                const auto& feature = features[i];
                auto* img_c         = forward_noise_refiner_hinted(ctx, img_pre_refiner, img_pe, t_emb,
                                                                   feature.refiner_hints, feature.group);
                auto control_ctx    = *ctx;
                if (control.runner)
                    control.runner->configure_branch(control_ctx);
                auto hints = control.model->forward_main(&control_ctx, feature.context, img_c, txt, pe, t_emb,
                                                         control.strength, feature.group);
                // Checkpoints do not store the block placement; it is evenly spaced over the DiT layers.
                const size_t layer_stride = main_hints.size() / hints.size();
                for (size_t j = 0; j < hints.size(); ++j) {
                    auto& hint = main_hints[j * layer_stride];
                    hint       = hint ? ggml_add(ctx->ggml_ctx, hint, hints[j]) : hints[j];
                }
            }

            for (int i = 0; i < config.num_layers; i++) {
                auto block = std::dynamic_pointer_cast<JointTransformerBlock>(blocks["layers." + std::to_string(i)]);

                txt_img = block->forward(ctx, txt_img, pe, nullptr, t_emb);
                if (main_hints[i]) {
                    txt_img = ggml_add(ctx->ggml_ctx, txt_img, main_hints[i]);
                }
                sd::ggml_graph_cut::mark_graph_cut(txt_img, "z_image.layers." + std::to_string(i), "txt_img");
            }

            txt_img = final_layer->forward(ctx, txt_img, t_emb);  // [N, n_txt_token + n_txt_pad_token + n_img_token + n_img_pad_token, ph*pw*C]

            img = ggml_ext_slice(ctx, txt_img, 1, n_txt_token + n_txt_pad_token, n_txt_token + n_txt_pad_token + n_img_token);  // [N, n_img_token, ph*pw*C]

            return img;
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx,
                             ggml_tensor* x,
                             ggml_tensor* timestep,
                             ggml_tensor* context,
                             ggml_tensor* pe,
                             std::vector<ggml_tensor*> ref_latents = {},
                             ggml_tensor* control_latent           = nullptr,
                             float control_strength                = 0.f,
                             std::vector<GraphControl> controls    = {}) {
            // Forward pass of DiT.
            // x: [N, C, H, W]
            // timestep: [N,]
            // context: [N, L, D]
            // pe: [L, d_head/2, 2, 2]
            // return: [N, C, H, W]

            int64_t W = x->ne[0];
            int64_t H = x->ne[1];
            int64_t C = x->ne[2];
            int64_t N = x->ne[3];

            int patch_size = config.patch_size;

            auto img             = DiT::pad_and_patchify(ctx, x, patch_size, patch_size, false);
            uint64_t n_img_token = img->ne[1];

            if (ref_latents.size() > 0) {
                for (ggml_tensor* ref : ref_latents) {
                    ref = DiT::pad_and_patchify(ctx, ref, patch_size, patch_size, false);
                    img = ggml_concat(ctx->ggml_ctx, img, ref, 1);
                }
            }

            if (control_latent != nullptr) {
                GGML_ASSERT(embedded_control_ != nullptr);
                controls.push_back({embedded_control_.get(), control_latent, control_strength});
            }
            for (auto& control : controls) {
                if (!control.model->compatible(config) || control.hint->ne[2] != CONTROL_IN_CHANNELS ||
                    control.hint->ne[0] != W || control.hint->ne[1] != H || control.hint->ne[3] != N)
                    throw std::runtime_error("Z-Image ControlNet is incompatible with the model or latent shape");
                if (!ref_latents.empty())
                    throw std::runtime_error("Z-Image ControlNet cannot be combined with reference latents");
                control.hint = DiT::pad_and_patchify(ctx, control.hint, patch_size, patch_size, false);
            }

            auto out = forward_core(ctx, img, timestep, context, pe, controls);

            out = ggml_ext_slice(ctx, out, 1, 0, n_img_token);                              // [N, n_img_token, ph*pw*C]
            out = DiT::unpatchify_and_crop(ctx, out, H, W, patch_size, patch_size, false);  // [N, C, H, W]

            out = ggml_ext_scale(ctx, out, -1.f);

            return out;
        }
    };

    struct ZImageRunner : public DiffusionModelRunner {
        sd::PECache pe_cache_;

    public:
        ZImageConfig config;
        ZImageModel z_image;
        std::vector<float> timestep_vec;
        SDVersion version;

        ZImageRunner(ggml_backend_t backend,
                     const String2TensorStorage& tensor_storage_map      = {},
                     const std::string prefix                            = "",
                     SDVersion version                                   = VERSION_Z_IMAGE,
                     std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(ZImageConfig::detect_from_weights(tensor_storage_map, prefix)) {
            z_image = ZImageModel(config, tensor_storage_map);
            z_image.init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override {
            return "z_image";
        }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            z_image.get_param_tensors(tensors, prefix);
        }

        bool control_enabled() const {
            return z_image.control_enabled();
        }

        ggml_backend_t compute_backend() const { return runtime_backend; }

        void get_control_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
            z_image.get_control_param_tensors(tensors);
        }

        ggml_cgraph* build_graph(const sd::Tensor<float>& x_tensor,
                                 const sd::Tensor<float>& timesteps_tensor,
                                 const sd::Tensor<float>& context_tensor,
                                 const std::vector<sd::Tensor<float>>& ref_latents_tensor = {},
                                 Rope::RefIndexMode ref_index_mode                        = Rope::RefIndexMode::FIXED,
                                 const sd::Tensor<float>& control_latent_tensor           = {},
                                 float control_strength                                   = 0.f,
                                 const std::vector<ZImageControlInput>* external_controls = nullptr) {
            size_t graph_size = Z_IMAGE_GRAPH_SIZE;
            if (external_controls) {
                graph_size += external_controls->size() * size_t(Z_IMAGE_GRAPH_SIZE);
                for (const auto& control : *external_controls)
                    graph_size += control.runner->extra_graph_size();
            }
            ggml_cgraph* gf        = new_graph_custom(graph_size);
            ggml_tensor* x         = make_input(x_tensor);
            ggml_tensor* timesteps = make_input(timesteps_tensor);
            GGML_ASSERT(x->ne[3] == 1);
            GGML_ASSERT(!context_tensor.empty());
            ggml_tensor* context = make_input(context_tensor);
            std::vector<ggml_tensor*> ref_latents;
            ref_latents.reserve(ref_latents_tensor.size());
            for (const auto& ref_latent_tensor : ref_latents_tensor) {
                ref_latents.push_back(make_input(ref_latent_tensor));
            }

            ggml_tensor* control_latent = make_optional_input(control_latent_tensor);
            std::vector<GraphControl> controls;
            if (external_controls) {
                controls.reserve(external_controls->size());
                for (const auto& control : *external_controls)
                    controls.push_back({&control.runner->model, make_input(*control.latent), control.strength, control.runner});
            }

            sd::PECacheKey pe_key("z_image.pe");
            pe_key.add_shape(x).add_shape(context).add(config.theta).add(config.axes_dim).add(config.axes_dim_sum);
            pe_key.add(circular_x_enabled).add(circular_y_enabled).add(config.patch_size).add_shapes(ref_latents);
            pe_key.add(ref_index_mode);
            auto pe         = make_input(pe_cache_.get_or_create(pe_key, [&]() {
                auto pe_vec = finish_rope_pe(Rope::gen_z_image_pe(static_cast<int>(x->ne[1]),
                                                                  static_cast<int>(x->ne[0]),
                                                                  config.patch_size,
                                                                  static_cast<int>(x->ne[3]),
                                                                  static_cast<int>(context->ne[1]),
                                                                  SEQ_MULTI_OF,
                                                                  ref_latents,
                                                                  ref_index_mode,
                                                                  config.theta,
                                                                  config.axes_dim));
                int pos_len = static_cast<int>(pe_vec.size() / config.axes_dim_sum / 2);
                return sd::Tensor<float>({2, 2, config.axes_dim_sum / 2, pos_len}, std::move(pe_vec));
            }));
            auto runner_ctx = get_context();

            ggml_tensor* out = z_image.forward(&runner_ctx,
                                               x,
                                               timesteps,
                                               context,
                                               pe,
                                               ref_latents,
                                               control_latent,
                                               control_strength,
                                               std::move(controls));

            ggml_build_forward_expand(gf, out);

            return gf;
        }

        sd::Tensor<float> compute(int n_threads,
                                  const sd::Tensor<float>& x,
                                  const sd::Tensor<float>& timesteps,
                                  const sd::Tensor<float>& context,
                                  const std::vector<sd::Tensor<float>>& ref_latents = {},
                                  Rope::RefIndexMode ref_index_mode                 = Rope::RefIndexMode::FIXED,
                                  const sd::Tensor<float>& control_latent           = {},
                                  float control_strength                            = 0.f,
                                  const std::vector<ZImageControlInput>* controls   = nullptr) {
            // x: [N, in_channels, h, w]
            // timesteps: [N, ]
            // context: [N, max_position, hidden_size]
            auto get_graph = [&]() -> ggml_cgraph* {
                return build_graph(x, timesteps, context, ref_latents, ref_index_mode, control_latent, control_strength, controls);
            };

            return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), x.dim());
        }

        sd::Tensor<float> compute(int n_threads,
                                  const DiffusionParams& diffusion_params) override {
            GGML_ASSERT(diffusion_params.x != nullptr);
            GGML_ASSERT(diffusion_params.timesteps != nullptr);
            static const std::vector<sd::Tensor<float>> empty_ref_latents;
            static const sd::Tensor<float> empty_control_latent;

            const auto* z_image_extra               = std::get_if<ZImageDiffusionExtra>(&diffusion_params.extra);
            const sd::Tensor<float>& control_latent = (z_image_extra != nullptr && z_image_extra->control_latent != nullptr) ? *z_image_extra->control_latent
                                                                                                                             : empty_control_latent;
            float control_strength                  = z_image_extra != nullptr ? z_image_extra->strength : 0.f;

            return compute(n_threads,
                           *diffusion_params.x,
                           *diffusion_params.timesteps,
                           tensor_or_empty(diffusion_params.context),
                           diffusion_params.ref_latents ? *diffusion_params.ref_latents : empty_ref_latents,
                           diffusion_params.ref_index_mode,
                           control_latent,
                           control_strength,
                           z_image_extra ? z_image_extra->controls : nullptr);
        }

        void test() {
            ggml_init_params params;
            params.mem_size   = static_cast<size_t>(1024 * 1024) * 1024;  // 1GB
            params.mem_buffer = nullptr;
            params.no_alloc   = false;

            ggml_context* ctx = ggml_init(params);
            GGML_ASSERT(ctx != nullptr);

            {
                // auto x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 16, 1);
                // ggml_set_f32(x, 0.01f);
                auto x = sd::load_tensor_from_file_as_tensor<float>("./z_image_x.bin");
                print_sd_tensor(x);

                std::vector<float> timesteps_vec(1, 0.f);
                auto timesteps = sd::Tensor<float>::from_vector(timesteps_vec);

                // auto context = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2560, 256, 1);
                // ggml_set_f32(context, 0.01f);
                auto context = sd::load_tensor_from_file_as_tensor<float>("./z_image_context.bin");
                print_sd_tensor(context);

                sd::Tensor<float> out;

                int64_t t0   = ggml_time_ms();
                auto out_opt = compute(8,
                                       x,
                                       timesteps,
                                       context,
                                       {},
                                       Rope::RefIndexMode::FIXED);
                int64_t t1   = ggml_time_ms();

                GGML_ASSERT(!out_opt.empty());
                out = std::move(out_opt);
                print_sd_tensor(out);
                LOG_VERBOSE("z_image test done in %lldms", t1 - t0);
            }
        }

        static void load_from_file_and_test(const std::string& file_path) {
            // cuda q8: pass
            // cuda q8 fa: pass
            // ggml_backend_t backend = ggml_backend_cuda_init(0);
            ggml_backend_t backend    = sd_backend_cpu_init();
            ggml_type model_data_type = GGML_TYPE_Q8_0;

            auto model_manager = std::make_shared<ModelManager>();
            ModelLoader model_loader;
            if (!model_loader.init_from_file_and_convert_name(file_path, "model.diffusion_model.")) {
                LOG_ERROR("init model loader from file failed: '%s'", file_path.c_str());
                return;
            }

            auto& tensor_storage_map = model_loader.get_tensor_storage_map();
            if (model_data_type != GGML_TYPE_COUNT) {
                for (auto& [name, tensor_storage] : tensor_storage_map) {
                    if (ends_with(name, "weight")) {
                        tensor_storage.expected_type = model_data_type;
                    }
                }
            }

            std::shared_ptr<ZImageRunner> z_image = std::make_shared<ZImageRunner>(backend,
                                                                                   tensor_storage_map,
                                                                                   "model.diffusion_model",
                                                                                   VERSION_QWEN_IMAGE,
                                                                                   model_manager);

            if (!model_manager->set_loader(model_loader) ||
                !model_manager->register_runner_params(ModelComponent::Diffusion,
                                                       *z_image,
                                                       "model.diffusion_model",
                                                       ModelManager::ResidencyMode::ParamBackend,
                                                       backend,
                                                       backend) ||
                !model_manager->validate_registered_tensors()) {
                LOG_ERROR("register z_image tensors with model manager failed");
                return;
            }

            LOG_INFO("z_image model loaded");
            z_image->test();
        }
    };

}  // namespace ZImage

#endif  // __SD_MODEL_DIFFUSION_Z_IMAGE_HPP__

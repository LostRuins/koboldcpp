#ifndef __SD_MODEL_DIFFUSION_KANDINSKY_IMAGESR_HPP__
#define __SD_MODEL_DIFFUSION_KANDINSKY_IMAGESR_HPP__

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>

#include "model/common/ggml_block.hpp"
#include "model/common/rope.hpp"
#include "model/common/vsr.hpp"
#include "model/diffusion/dit.hpp"
#include "model/diffusion/model.hpp"

namespace KandinskyImageSR {
    // Timesteps (in the flow denoiser's 0..1000 units) in release checkpoint row order.
    static constexpr float baked_timesteps[] = {5, 10, 15, 20, 25, 35, 50, 70, 86, 100, 118, 134, 150,
                                                170, 180, 188.5f, 207, 210, 225.5f, 244, 270, 278, 300, 312, 346, 380};
    static constexpr int model_dim           = 2560;
    static constexpr int head_dim            = 128;
    static constexpr int time_dim            = 512;
    static constexpr int num_timesteps       = static_cast<int>(std::size(baked_timesteps));
    static constexpr int flash_window        = 31;

    struct ImageSRConfig {
        struct Layer {
            int heads;
            int ff_dim;
        };

        bool flash = false;
        std::vector<Layer> layers;

        static ImageSRConfig detect_from_weights(const String2TensorStorage& weights, const std::string& prefix) {
            ImageSRConfig config;
            const auto blocks = prefix + ".visual_transformer_blocks.";
            config.flash      = weights.count(blocks + "0.self_attention.qkv.weight") != 0;
            if (!config.flash) {
                config.layers.resize(50, {model_dim / head_dim, 10240});
                return config;
            }
            auto weight = [&](const std::string& name) -> const TensorStorage& {
                auto it = weights.find(name);
                if (it == weights.end())
                    throw std::runtime_error("missing Kandinsky ImageSR Flash tensor: " + name);
                return it->second;
            };
            const auto& bridge = weight(prefix + ".bridge.weight");
            if (bridge.logical_ne0() != model_dim || bridge.ne[1] != model_dim || weight(prefix + ".bridge_bias").ne[0] != model_dim)
                throw std::runtime_error("invalid Kandinsky ImageSR Flash residual bridge");
            for (int i = 0; i < 47; ++i) {
                const auto block  = blocks + std::to_string(i) + ".";
                const auto& qkv   = weight(block + "self_attention.qkv.weight");
                const auto& out   = weight(block + "self_attention.out_layer.weight");
                const auto& ff    = weight(block + "feed_forward.in_layer.weight");
                const auto& ffout = weight(block + "feed_forward.out_layer.weight");
                const auto inner  = out.logical_ne0();
                if (inner <= 0 || inner > model_dim || inner % head_dim || qkv.logical_ne0() != model_dim ||
                    qkv.ne[1] != 3 * inner || out.ne[1] != model_dim || ff.logical_ne0() != model_dim ||
                    ff.ne[1] <= 0 || ff.ne[1] > 10240 || ffout.logical_ne0() != ff.ne[1] || ffout.ne[1] != model_dim)
                    throw std::runtime_error("invalid Kandinsky ImageSR Flash projections in " + block);
                config.layers.push_back({int(inner / head_dim), int(ff.ne[1])});
            }
            LOG_VERBOSE("Kandinsky ImageSR Flash: %zu blocks", config.layers.size());
            return config;
        }
    };

    inline ggml_tensor* modulate(ggml_context* ctx, ggml_tensor* x, ggml_tensor* shift, ggml_tensor* scale) {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), ggml_scale_bias(ctx, scale, 1.f, 1.f)), shift);
    }

    class VisualBlock : public GGMLBlock {
        int heads_;

        void init_params(ggml_context* ctx, const String2TensorStorage&, std::string) override {
            params["visual_modulation_table"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6 * model_dim, num_timesteps);
            params["xattn_bias_table"]        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, model_dim, num_timesteps);
        }

        ggml_tensor* project(GGMLRunnerContext* ctx, const char* name, ggml_tensor* x) {
            return std::static_pointer_cast<UnaryBlock>(blocks.at(name))->forward(ctx, x);
        }

    public:
        VisualBlock(const ImageSRConfig::Layer& layer, bool flash) : heads_(layer.heads) {
            const int inner = heads_ * head_dim;
            if (flash) {
                blocks["self_attention.qkv"] = std::make_shared<Linear>(model_dim, 3 * inner);
            } else {
                for (const char* name : {"to_query", "to_key", "to_value"})
                    blocks[std::string("self_attention.") + name] = std::make_shared<Linear>(model_dim, inner);
            }
            blocks["self_attention.out_layer"] = std::make_shared<Linear>(inner, model_dim);
            for (const char* name : {"query_norm", "key_norm"}) {
                blocks[std::string("self_attention.") + name] = std::make_shared<RMSNorm>(head_dim, std::numeric_limits<float>::epsilon());
            }
            blocks["feed_forward.in_layer"]  = std::make_shared<Linear>(model_dim, layer.ff_dim, false);
            blocks["feed_forward.out_layer"] = std::make_shared<Linear>(layer.ff_dim, model_dim, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* pe, int row, const VSR::LocalAttention* local) {
            auto g          = ctx->ggml_ctx;
            auto modulation = params.at("visual_modulation_table");
            auto part       = [&](int index) {
                return ggml_view_1d(g, modulation, model_dim, row * modulation->nb[1] + index * model_dim * modulation->nb[0]);
            };
            auto h     = modulate(g, x, part(0), part(1));
            auto heads = [&](ggml_tensor* t) {
                return ggml_reshape_3d(g, t, head_dim, heads_, x->ne[1]);
            };
            if (local) {
                auto qkv    = ggml_ext_chunk(ctx, project(ctx, "self_attention.qkv", h), 3, 0);
                auto rotate = [&](ggml_tensor* t, const char* norm) {
                    auto normalized = project(ctx, norm, heads(t));
                    return VSR::apply_rope(ctx, ggml_reshape_2d(g, normalized, t->ne[0], t->ne[1]), pe, heads_);
                };
                auto q = rotate(qkv[0], "self_attention.query_norm");
                auto k = rotate(qkv[1], "self_attention.key_norm");
                h      = local->forward(ctx, q, k, qkv[2], heads_);
            } else {
                auto q = project(ctx, "self_attention.query_norm", heads(project(ctx, "self_attention.to_query", h)));
                auto k = project(ctx, "self_attention.key_norm", heads(project(ctx, "self_attention.to_key", h)));
                h      = Rope::attention(ctx, q, k, heads(project(ctx, "self_attention.to_value", h)), pe, nullptr);
            }
            x = ggml_add(g, x, ggml_mul(g, project(ctx, "self_attention.out_layer", h), part(2)));

            auto table = params.at("xattn_bias_table");
            x          = ggml_add(g, x, ggml_view_1d(g, table, model_dim, row * table->nb[1]));
            h          = modulate(g, x, part(3), part(4));
            h          = ggml_gelu_erf(g, project(ctx, "feed_forward.in_layer", h));
            return ggml_add(g, x, ggml_mul(g, project(ctx, "feed_forward.out_layer", h), part(5)));
        }
    };

    class Transformer : public GGMLBlock {
        std::vector<std::shared_ptr<VisualBlock>> layers_;
        std::shared_ptr<Linear> input_, modulation_, output_, bridge_;

        void init_params(ggml_context* ctx, const String2TensorStorage&, std::string) override {
            params["time_embed_table"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, time_dim, num_timesteps);
            if (bridge_)
                params["bridge_bias"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, model_dim);
        }

    public:
        explicit Transformer(const ImageSRConfig& config) {
            blocks["visual_embeddings.in_layer"] = input_ = std::make_shared<Linear>(64, model_dim);
            blocks["out_layer.modulation.out_layer"] = modulation_ = std::make_shared<Linear>(time_dim, 2 * model_dim);
            blocks["out_layer.out_layer"] = output_ = std::make_shared<Linear>(model_dim, 64);
            if (config.flash)
                blocks["bridge"] = bridge_ = std::make_shared<Linear>(model_dim, model_dim, false);
            for (size_t i = 0; i < config.layers.size(); ++i) {
                layers_.push_back(std::make_shared<VisualBlock>(config.layers[i], config.flash));
                blocks["visual_transformer_blocks." + std::to_string(i)] = layers_.back();
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* latent, ggml_tensor* pe, int row, const VSR::LocalAttention* local) {
            auto g     = ctx->ggml_ctx;
            auto table = params.at("time_embed_table");
            auto time  = ggml_silu(g, ggml_view_1d(g, table, time_dim, row * table->nb[1]));
            // The input projection packs (patch_y, patch_x, channel), the output packs (channel, patch_y, patch_x).
            auto x = input_->forward(ctx, DiT::patchify(ctx, latent, 2, 2, false));
            for (size_t i = 0; i < layers_.size(); ++i) {
                const auto before = ggml_used_mem(g);
                if (bridge_ && i == 35)
                    x = ggml_add(g, ggml_add(g, x, bridge_->forward(ctx, x)), params.at("bridge_bias"));
                x = layers_[i]->forward(ctx, x, pe, row, local);
                // The fallback builds a masked attention graph per tile. Avoid exhausting the fixed ggml arena.
                if (local && !local->tiles.empty() && ggml_get_mem_size(g) - ggml_used_mem(g) < ggml_used_mem(g) - before)
                    throw std::runtime_error("Kandinsky ImageSR Flash attention graph too large for this backend, reduce the output size");
                sd::ggml_graph_cut::mark_graph_cut(x, "imagesr.block." + std::to_string(i), "x");
            }
            auto m = modulation_->forward(ctx, time);
            x      = modulate(g, x, ggml_view_1d(g, m, model_dim, 0), ggml_view_1d(g, m, model_dim, model_dim * m->nb[0]));
            return DiT::unpatchify(ctx, output_->forward(ctx, x), latent->ne[1] / 2, latent->ne[0] / 2, 2, 2, true);
        }
    };

    struct Runner : DiffusionModelRunner {
        ImageSRConfig config;
        Transformer model;
        sd::Tensor<float> pe;

        Runner(ggml_backend_t backend, const String2TensorStorage& tensors, std::shared_ptr<RunnerWeightManager> manager)
            : DiffusionModelRunner(backend, "model.diffusion_model", manager),
              config(ImageSRConfig::detect_from_weights(tensors, prefix)),
              model(config) {
            if (!config.flash) {
                const auto ids = Rope::gen_flux_img_ids(128, 128, 2, 1, 3);
                pe             = sd::Tensor<float>({2, 2, 64, static_cast<int64_t>(ids.size())},
                                                   Rope::embed_nd(ids, 1, 10000.f, {32, 48, 48}));
            }
            model.init(params_ctx, tensors, prefix);
        }

        std::string get_desc() override { return config.flash ? "Kandinsky ImageSR Flash DiT" : "Kandinsky ImageSR DiT"; }
        int get_patch_size() const override { return 2; }
        using DiffusionModelRunner::get_param_tensors;
        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        sd::Tensor<float> compute(int threads, const DiffusionParams& params) override {
            const auto& latent = tensor_or_empty(params.x);
            const auto& times  = tensor_or_empty(params.timesteps);
            const auto& shape  = latent.shape();
            if (shape.size() != 4 || shape[2] != 16 || shape[3] != 1 || times.numel() != 1)
                throw std::runtime_error("Kandinsky ImageSR requires one 16-channel latent and one timestep");
            if (config.flash) {
                if (shape[0] < 2 * flash_window || shape[1] < 2 * flash_window || shape[0] % 2 || shape[1] % 2)
                    throw std::runtime_error("Kandinsky ImageSR Flash requires even latent dimensions of at least 62");
            } else if (shape[0] != 128 || shape[1] != 128) {
                throw std::runtime_error("Kandinsky ImageSR requires a 128x128 latent");
            }
            const auto row = std::find_if(std::begin(baked_timesteps), std::end(baked_timesteps),
                                          [&](float t) { return std::abs(t - times[0]) <= 1e-3f; });
            if (row == std::end(baked_timesteps))
                throw std::runtime_error("timestep is not baked in the Kandinsky ImageSR checkpoint");
            const int width = int(shape[0] / 2), height = int(shape[1] / 2);
            VSR::LocalAttention local(width, height, {{flash_window, flash_window}}, true);
            auto graph = [&]() {
                local.begin_graph();
                auto gf       = new_graph_custom(config.flash ? MAX_GRAPH_SIZE : 1 << 16);
                auto ctx      = get_context(gf);
                auto rotation = config.flash ? local.inputs.rope(&ctx, width, height, {0}, {32, 48, 48}) : make_input(pe);
                auto out      = model.forward(&ctx, make_input(latent), rotation, int(row - baked_timesteps), config.flash ? &local : nullptr);
                ggml_build_forward_expand(gf, out);
                return gf;
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(graph, threads), latent.dim());
        }
    };
}  // namespace KandinskyImageSR

#endif  // __SD_MODEL_DIFFUSION_KANDINSKY_IMAGESR_HPP__

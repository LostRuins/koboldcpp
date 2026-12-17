#ifndef __SD_MODEL_DIFFUSION_KANDINSKY_IMAGESR_HPP__
#define __SD_MODEL_DIFFUSION_KANDINSKY_IMAGESR_HPP__

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>

#include "model/common/ggml_block.hpp"
#include "model/common/rope.hpp"
#include "model/diffusion/dit.hpp"
#include "model/diffusion/model.hpp"

namespace KandinskyImageSR {
    // Timesteps (in the flow denoiser's 0..1000 units) in release checkpoint row order.
    static constexpr float baked_timesteps[] = {5, 10, 15, 20, 25, 35, 50, 70, 86, 100, 118, 134, 150,
                                                170, 180, 188.5f, 207, 210, 225.5f, 244, 270, 278, 300, 312, 346, 380};
    static constexpr int model_dim           = 2560;
    static constexpr int head_dim            = 128;
    static constexpr int time_dim            = 512;
    static constexpr int ff_dim              = 10240;
    static constexpr int num_layers          = 50;
    static constexpr int num_timesteps       = std::size(baked_timesteps);

    inline ggml_tensor* modulate(ggml_context* ctx, ggml_tensor* x, ggml_tensor* shift, ggml_tensor* scale) {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), ggml_scale_bias(ctx, scale, 1.f, 1.f)), shift);
    }

    class VisualBlock : public GGMLBlock {
        void init_params(ggml_context* ctx, const String2TensorStorage&, std::string) override {
            params["visual_modulation_table"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6 * model_dim, num_timesteps);
            params["xattn_bias_table"]        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, model_dim, num_timesteps);
        }

        ggml_tensor* project(GGMLRunnerContext* ctx, const char* name, ggml_tensor* x) {
            return std::static_pointer_cast<UnaryBlock>(blocks.at(name))->forward(ctx, x);
        }

    public:
        VisualBlock() {
            for (const char* name : {"to_query", "to_key", "to_value", "out_layer"}) {
                blocks[std::string("self_attention.") + name] = std::make_shared<Linear>(model_dim, model_dim);
            }
            for (const char* name : {"query_norm", "key_norm"}) {
                blocks[std::string("self_attention.") + name] = std::make_shared<RMSNorm>(head_dim, std::numeric_limits<float>::epsilon());
            }
            blocks["feed_forward.in_layer"]  = std::make_shared<Linear>(model_dim, ff_dim, false);
            blocks["feed_forward.out_layer"] = std::make_shared<Linear>(ff_dim, model_dim, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* pe, int row) {
            auto g          = ctx->ggml_ctx;
            auto modulation = params.at("visual_modulation_table");
            auto part       = [&](int index) {
                return ggml_view_1d(g, modulation, model_dim, row * modulation->nb[1] + index * model_dim * modulation->nb[0]);
            };
            auto h     = modulate(g, x, part(0), part(1));
            auto heads = [&](const char* name) {
                return ggml_reshape_3d(g, project(ctx, name, h), head_dim, model_dim / head_dim, x->ne[1]);
            };
            auto q = project(ctx, "self_attention.query_norm", heads("self_attention.to_query"));
            auto k = project(ctx, "self_attention.key_norm", heads("self_attention.to_key"));
            h      = Rope::attention(ctx, q, k, heads("self_attention.to_value"), pe, nullptr);
            x      = ggml_add(g, x, ggml_mul(g, project(ctx, "self_attention.out_layer", h), part(2)));

            auto table = params.at("xattn_bias_table");
            x          = ggml_add(g, x, ggml_view_1d(g, table, model_dim, row * table->nb[1]));
            h          = modulate(g, x, part(3), part(4));
            h          = ggml_gelu_erf(g, project(ctx, "feed_forward.in_layer", h));
            return ggml_add(g, x, ggml_mul(g, project(ctx, "feed_forward.out_layer", h), part(5)));
        }
    };

    class Transformer : public GGMLBlock {
        std::vector<std::shared_ptr<VisualBlock>> layers_;
        std::shared_ptr<Linear> input_, modulation_, output_;

        void init_params(ggml_context* ctx, const String2TensorStorage&, std::string) override {
            params["time_embed_table"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, time_dim, num_timesteps);
        }

    public:
        Transformer() {
            blocks["visual_embeddings.in_layer"] = input_ = std::make_shared<Linear>(64, model_dim);
            blocks["out_layer.modulation.out_layer"] = modulation_ = std::make_shared<Linear>(time_dim, 2 * model_dim);
            blocks["out_layer.out_layer"] = output_ = std::make_shared<Linear>(model_dim, 64);
            for (int i = 0; i < num_layers; ++i) {
                layers_.push_back(std::make_shared<VisualBlock>());
                blocks["visual_transformer_blocks." + std::to_string(i)] = layers_.back();
            }
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* latent, ggml_tensor* pe, int row) {
            auto g     = ctx->ggml_ctx;
            auto table = params.at("time_embed_table");
            auto time  = ggml_silu(g, ggml_view_1d(g, table, time_dim, row * table->nb[1]));
            // The input projection packs (patch_y, patch_x, channel), the output packs (channel, patch_y, patch_x).
            auto x = input_->forward(ctx, DiT::patchify(ctx, latent, 2, 2, false));
            for (size_t i = 0; i < layers_.size(); ++i) {
                x = layers_[i]->forward(ctx, x, pe, row);
                sd::ggml_graph_cut::mark_graph_cut(x, "imagesr.block." + std::to_string(i), "x");
            }
            auto m = modulation_->forward(ctx, time);
            x      = modulate(g, x, ggml_view_1d(g, m, model_dim, 0), ggml_view_1d(g, m, model_dim, model_dim * m->nb[0]));
            return DiT::unpatchify(ctx, output_->forward(ctx, x), latent->ne[1] / 2, latent->ne[0] / 2, 2, 2, true);
        }
    };

    struct Runner : DiffusionModelRunner {
        Transformer model;
        sd::Tensor<float> pe;

        Runner(ggml_backend_t backend, const String2TensorStorage& tensors, std::shared_ptr<RunnerWeightManager> manager)
            : DiffusionModelRunner(backend, "model.diffusion_model", manager) {
            const auto ids = Rope::gen_flux_img_ids(128, 128, 2, 1, 3);
            pe             = sd::Tensor<float>({2, 2, 64, static_cast<int64_t>(ids.size())},
                                               Rope::embed_nd(ids, 1, 10000.f, {32, 48, 48}));
            model.init(params_ctx, tensors, prefix);
        }

        std::string get_desc() override { return "Kandinsky ImageSR DiT"; }
        int get_patch_size() const override { return 2; }
        using DiffusionModelRunner::get_param_tensors;
        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        sd::Tensor<float> compute(int threads, const DiffusionParams& params) override {
            const auto& latent = tensor_or_empty(params.x);
            const auto& times  = tensor_or_empty(params.timesteps);
            if (latent.shape() != std::vector<int64_t>{128, 128, 16, 1} || times.numel() != 1)
                throw std::runtime_error("Kandinsky ImageSR requires one 128x128 latent with 16 channels and one timestep");
            const auto row = std::find_if(std::begin(baked_timesteps), std::end(baked_timesteps),
                                          [&](float t) { return std::abs(t - times[0]) <= 1e-3f; });
            if (row == std::end(baked_timesteps))
                throw std::runtime_error("timestep is not baked in the Kandinsky ImageSR checkpoint");
            auto graph = [&]() {
                auto gf  = new_graph_custom(1 << 16);
                auto ctx = get_context(gf);
                auto out = model.forward(&ctx, make_input(latent), make_input(pe), int(row - baked_timesteps));
                ggml_build_forward_expand(gf, out);
                return gf;
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(graph, threads), latent.dim());
        }
    };
}  // namespace KandinskyImageSR

#endif  // __SD_MODEL_DIFFUSION_KANDINSKY_IMAGESR_HPP__

#include "core/ggml_extend.h"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#ifndef SD_USE_UPSTREAM_GGML
#include "core/vae_fusion.h"
#endif

#if defined(GGML_USE_VULKAN) && !defined(SD_USE_UPSTREAM_GGML)
#include "core/vulkan/projection.hpp"
#endif

ggml_tensor* ggml_ext_cont(GGMLRunnerContext* runner_ctx, ggml_tensor* x) {
    auto ctx = runner_ctx->ggml_ctx;
    if (ggml_is_contiguous(x)) {
        return x;
    }
    return ggml_cont(ctx, x);
}

ggml_tensor* ggml_ext_torch_permute(GGMLRunnerContext* runner_ctx,
                                    ggml_tensor* x,
                                    int axis0,
                                    int axis1,
                                    int axis2,
                                    int axis3) {
    auto ctx          = runner_ctx->ggml_ctx;
    int torch_axes[4] = {axis0, axis1, axis2, axis3};

    int ggml_axes[4] = {0};
    for (int i = 0; i < 4; ++i) {
        int found = 0;
        for (int j = 0; j < 4; ++j) {
            if (torch_axes[j] == i) {
                ggml_axes[i] = j;
                found        = 1;
                break;
            }
        }
        GGML_ASSERT(found && "Invalid permute input: must be a permutation of 0-3");
    }

    return ggml_permute(ctx, x, ggml_axes[0], ggml_axes[1], ggml_axes[2], ggml_axes[3]);
}

ggml_tensor* ggml_ext_slice(GGMLRunnerContext* runner_ctx,
                            ggml_tensor* x,
                            int dim,
                            int64_t start,
                            int64_t end,
                            bool cont) {
    auto ctx = runner_ctx->ggml_ctx;
    GGML_ASSERT(dim >= 0 && dim < 4);
    if (x->ne[dim] == 1) {
        return x;
    }
    while (start < 0) {
        start = x->ne[dim] + start;
    }
    while (end < 0) {
        end = x->ne[dim] + end;
    }
    GGML_ASSERT(end > start);
    GGML_ASSERT(start >= 0 && start < x->ne[dim]);
    GGML_ASSERT(end > start && end <= x->ne[dim]);

    int64_t slice_size  = end - start;
    int64_t slice_ne[4] = {x->ne[0], x->ne[1], x->ne[2], x->ne[3]};
    slice_ne[dim]       = slice_size;

    x = ggml_view_4d(ctx, x,
                     slice_ne[0], slice_ne[1], slice_ne[2], slice_ne[3],
                     x->nb[1], x->nb[2], x->nb[3], start * x->nb[dim]);

    if (cont) {
        x = ggml_cont(ctx, x);
    }

    return x;
}

std::vector<ggml_tensor*> ggml_ext_chunk(GGMLRunnerContext* runner_ctx,
                                         ggml_tensor* x,
                                         int num,
                                         int64_t dim,
                                         bool cont) {
    auto ctx = runner_ctx->ggml_ctx;
    GGML_ASSERT(dim >= 0 && dim < 4);
    GGML_ASSERT(x->ne[dim] % num == 0);

    std::vector<ggml_tensor*> chunks;
    int64_t chunk_size  = x->ne[dim] / num;
    int64_t stride      = chunk_size * x->nb[dim];
    int64_t chunk_ne[4] = {x->ne[0], x->ne[1], x->ne[2], x->ne[3]};
    chunk_ne[dim]       = chunk_size;
    for (int i = 0; i < num; i++) {
        auto chunk = ggml_view_4d(
            ctx, x,
            chunk_ne[0], chunk_ne[1], chunk_ne[2], chunk_ne[3],
            x->nb[1], x->nb[2], x->nb[3], stride * i);
        if (cont) {
            chunk = ggml_cont(ctx, chunk);
        }
        chunks.push_back(chunk);
    }

    return chunks;
}

ggml_tensor* ggml_ext_silu_act(GGMLRunnerContext* runner_ctx, ggml_tensor* x, bool gate_first) {
    auto ctx = runner_ctx->ggml_ctx;
    // x: [ne3, ne2, ne1, ne0]
    // return: [ne3, ne2, ne1, ne0/2]

    GGML_ASSERT(x->ne[0] % 2 == 0);
    if (!ggml_is_contiguous_1(x)) {
        x = ggml_cont(ctx, x);
    }
    return gate_first ? ggml_swiglu(ctx, x) : ggml_swiglu_swapped(ctx, x);
}

ggml_tensor* ggml_ext_situ(GGMLRunnerContext* runner_ctx, ggml_tensor* hidden, ggml_tensor* gate) {
#ifndef SD_USE_UPSTREAM_GGML
    if (runner_ctx->backend != nullptr) {
        auto out = gate ? ggml_glu_split(runner_ctx->ggml_ctx, gate, hidden, GGML_GLU_OP_SITU)
                        : ggml_glu(runner_ctx->ggml_ctx, hidden, GGML_GLU_OP_SITU, true);
        if (ggml_backend_supports_op(runner_ctx->backend, out)) {
            return out;
        }
    }
#endif
    if (!gate) {
        const auto dim = hidden->ne[0] / 2;
        gate           = ggml_ext_slice(runner_ctx, hidden, 0, dim, 2 * dim);
        hidden         = ggml_ext_slice(runner_ctx, hidden, 0, 0, dim);
    }
    auto a = ggml_scale(runner_ctx->ggml_ctx, ggml_tanh(runner_ctx->ggml_ctx, ggml_scale(runner_ctx->ggml_ctx, gate, 0.25f)), 4.f);
    a      = ggml_mul(runner_ctx->ggml_ctx, a, ggml_sigmoid(runner_ctx->ggml_ctx, gate));
    auto b = ggml_scale(runner_ctx->ggml_ctx, ggml_tanh(runner_ctx->ggml_ctx, ggml_scale(runner_ctx->ggml_ctx, hidden, 1.f / 25.f)), 25.f);
    return ggml_mul(runner_ctx->ggml_ctx, a, b);
}

static bool ggml_ext_is_padded_1d(const ggml_tensor* x) {
    return x->nb[0] == ggml_type_size(x->type) &&
           x->nb[2] == x->nb[1] * x->ne[1] &&
           x->nb[3] == x->nb[2] * x->ne[2];
}

ggml_tensor* ggml_ext_modulate(GGMLRunnerContext* runner_ctx,
                               ggml_tensor* x,
                               ggml_tensor* shift,
                               ggml_tensor* scale) {
#ifndef SD_USE_UPSTREAM_GGML
    if (x->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 && (!shift || shift->type == GGML_TYPE_F32) &&
        (sd_backend_is_cpu(runner_ctx->backend) || sd_backend_is(runner_ctx->backend, "CUDA") ||
         sd_backend_is(runner_ctx->backend, "ROCm") || sd_backend_is(runner_ctx->backend, "MUSA") || sd_backend_is(runner_ctx->backend, "Vulkan"))) {
        ggml_tensor* inputs[] = {x, scale, shift};
        return ggml_ext_op_create(runner_ctx->ggml_ctx, sd_ggml_modulate_op(), inputs, shift ? 3 : 2, nullptr);
    }
#endif
    // Preserve separate multiply/add nodes for rounding and backend fusion matching.
    x = ggml_add(runner_ctx->ggml_ctx, x, ggml_mul(runner_ctx->ggml_ctx, x, scale));
    if (shift != nullptr) {
        x = ggml_add(runner_ctx->ggml_ctx, x, shift);
    }
    return x;
}

ggml_tensor* ggml_ext_scale(GGMLRunnerContext* runner_ctx, ggml_tensor* x, float factor, bool inplace) {
    auto ctx = runner_ctx->ggml_ctx;
    if (!ggml_ext_is_padded_1d(x)) {
        x = ggml_cont(ctx, x);
    }
    if (inplace) {
        x = ggml_scale_inplace(ctx, x, factor);
    } else {
        x = ggml_scale(ctx, x, factor);
    }
    return x;
}

ggml_tensor* ggml_ext_gelu(GGMLRunnerContext* runner_ctx, ggml_tensor* x, bool inplace) {
    auto ctx = runner_ctx->ggml_ctx;
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx, x);
    }
    if (inplace) {
        x = ggml_gelu_inplace(ctx, x);
    } else {
        x = ggml_gelu(ctx, x);
    }
    return x;
}

ggml_tensor* ggml_ext_gelu_quick(GGMLRunnerContext* runner_ctx, ggml_tensor* x, bool inplace) {
    auto ctx = runner_ctx->ggml_ctx;
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx, x);
    }
    if (inplace) {
        x = ggml_gelu_quick_inplace(ctx, x);
    } else {
        x = ggml_gelu_quick(ctx, x);
    }
    return x;
}

ggml_tensor* ggml_ext_linear(GGMLRunnerContext* runner_ctx,
                             ggml_tensor* x,
                             ggml_tensor* w,
                             ggml_tensor* b,
                             bool force_prec_f32,
                             float scale) {
    auto ctx = runner_ctx->ggml_ctx;
    w        = ggml_ext_prepare_linear_weight(runner_ctx, w, x, force_prec_f32);
    if (scale != 1.f) {
        x = ggml_ext_scale(runner_ctx, x, scale);
    }
    const auto mul_mat = [&](ggml_tensor* input) {
#ifndef SD_USE_UPSTREAM_GGML
        // The INT8 path accumulates in INT32 and rescales in FP32.
        if (runner_ctx->requantize_to_i8 && sd_ggml_requantize_i8_block(w->type).bytes && input->type == GGML_TYPE_F32 &&
            (sd_backend_is(runner_ctx->backend, "CUDA") ||
             sd_backend_is(runner_ctx->backend, "ROCm") ||
             sd_backend_is(runner_ctx->backend, "MUSA") ||
             sd_backend_is(runner_ctx->backend, "Vulkan"))) {
            constexpr int group = 256;
            auto* quantized     = ggml_ext_quantize_i8_convrot(runner_ctx, input, group);
            if (quantized && ggml_backend_supports_op(runner_ctx->backend, quantized)) {
                // Make the conversion depend on the activation so decoded weights only live near their GEMM.
                ggml_tensor* inputs[] = {w, quantized};
                auto* converted       = ggml_ext_op_create(ctx, sd_ggml_requantize_i8_op(), inputs, 2, nullptr);
                if (converted && ggml_backend_supports_op(runner_ctx->backend, converted)) {
                    const int64_t k = w->ne[0], n = w->ne[1];
                    auto* weight = ggml_view_2d(ctx, converted, k, n, k, 0);
                    auto* scales = ggml_view_1d(ctx, converted, n * sizeof(float), k * n);
                    // The output stores float scales after the dense INT8 matrix.
                    scales->type  = GGML_TYPE_F32;
                    scales->ne[0] = n;
                    scales->nb[0] = sizeof(float);
                    auto* result  = ggml_ext_mul_mat_i8_tensorwise(runner_ctx, weight, quantized, scales, nullptr, group);
                    if (result && ggml_backend_supports_op(runner_ctx->backend, result))
                        return result;
                }
            }
        }
#endif
        auto* result = ggml_mul_mat(ctx, w, input);
        if (force_prec_f32)
            ggml_prec_set_acc(result, GGML_PREC_F32);
#if defined(GGML_USE_VULKAN) && !defined(SD_USE_UPSTREAM_GGML)
        if ((input->op == GGML_OP_ADD || input->op == GGML_OP_RESHAPE || input->op == GGML_OP_GLU) && sd_backend_is(runner_ctx->backend, "Vulkan"))
            sd_vulkan_bf16::share_projection_input(ctx, runner_ctx->backend, result, runner_ctx->last_f16_projection_input);
#endif
        return result;
    };
    if (x->ne[2] * x->ne[3] > 1024) {
        // workaround: avoid ggml cuda error
        int64_t ne2 = x->ne[2];
        int64_t ne3 = x->ne[3];
        x           = ggml_reshape_2d(ctx, x, x->ne[0], x->ne[1] * x->ne[2] * x->ne[3]);
        x           = mul_mat(x);
        x           = ggml_reshape_4d(ctx, x, x->ne[0], x->ne[1] / ne2 / ne3, ne2, ne3);
    } else {
        x = mul_mat(x);
    }
    if (scale != 1.f) {
        x = ggml_ext_scale(runner_ctx, x, 1.f / scale);
    }
    if (b != nullptr) {
        x = ggml_add(ctx, x, b);
    }
    return x;
}

ggml_tensor* ggml_ext_linear_i8_tensorwise(GGMLRunnerContext* runner_ctx,
                                           ggml_tensor* x,
                                           ggml_tensor* w,
                                           ggml_tensor* weight_scale,
                                           ggml_tensor* b,
                                           int convrot_group_size,
                                           float scale) {
    auto ctx = runner_ctx->ggml_ctx;
#ifndef SD_USE_UPSTREAM_GGML
    x = ggml_ext_prepare_i8_input(runner_ctx, x);
    if (x->type == GGML_TYPE_F32 && convrot_group_size > 0 && scale == 1.f) {
        x = ggml_ext_quantize_i8_convrot(runner_ctx, x, convrot_group_size);
    }
    GGML_ASSERT(x->type == GGML_TYPE_F32 || (x->type == GGML_TYPE_I8 && scale == 1.f));
    if (scale != 1.f) {
        x = ggml_ext_scale(runner_ctx, x, scale);
    }

    ggml_tensor* fused_bias = scale == 1.f ? b : nullptr;
    auto mul_mat            = [&](ggml_tensor* input) {
        if (input->type == GGML_TYPE_F32 && convrot_group_size > 0) {
            input = ggml_ext_quantize_i8_convrot(runner_ctx, input, convrot_group_size);
        }
        return ggml_ext_mul_mat_i8_tensorwise(runner_ctx, w, input, weight_scale, fused_bias, convrot_group_size);
    };
    if (x->ne[2] * x->ne[3] > 1024) {
        int64_t ne2 = x->ne[2];
        int64_t ne3 = x->ne[3];
        x           = ggml_reshape_2d(ctx, x, x->ne[0], x->ne[1] * x->ne[2] * x->ne[3]);
        x           = mul_mat(x);
        x           = ggml_reshape_4d(ctx, x, x->ne[0], x->ne[1] / ne2 / ne3, ne2, ne3);
    } else {
        x = mul_mat(x);
    }

    if (scale != 1.f) {
        x = ggml_ext_scale(runner_ctx, x, 1.f / scale);
        if (b != nullptr) {
            x = ggml_add_inplace(ctx, x, b);
        }
    }
    return x;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(x);
    GGML_UNUSED(w);
    GGML_UNUSED(weight_scale);
    GGML_UNUSED(b);
    GGML_UNUSED(convrot_group_size);
    GGML_UNUSED(scale);
    throw std::runtime_error("INT8 tensorwise/convrot is not supported by this ggml build");
#endif
}

ggml_tensor* ggml_ext_pad_ext(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* x,
                              int lp0,
                              int rp0,
                              int lp1,
                              int rp1,
                              int lp2,
                              int rp2,
                              int lp3,
                              int rp3,
                              bool circular_x,
                              bool circular_y) {
    auto ctx     = runner_ctx->ggml_ctx;
    auto backend = runner_ctx->backend;
    if (circular_x && circular_y) {
        return ggml_pad_ext_circular(ctx, x, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3);
    }

    if (circular_x && (lp0 != 0 || rp0 != 0)) {
        x   = ggml_pad_ext_circular(ctx, x, lp0, rp0, 0, 0, 0, 0, 0, 0);
        lp0 = rp0 = 0;
    }
    if (circular_y && (lp1 != 0 || rp1 != 0)) {
        x   = ggml_pad_ext_circular(ctx, x, 0, 0, lp1, rp1, 0, 0, 0, 0);
        lp1 = rp1 = 0;
    }

    if (lp0 != 0 || rp0 != 0 || lp1 != 0 || rp1 != 0 || lp2 != 0 || rp2 != 0 || lp3 != 0 || rp3 != 0) {
        ggml_tensor* padded = ggml_pad_ext(ctx, x, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3);
        if (backend == nullptr || ggml_backend_supports_op(backend, padded)) {
            x = padded;
        } else {
            // Some backends (e.g. Metal) only implement right-padding for
            // GGML_OP_PAD (see #850): pad right by lp+rp instead, then roll
            // the padding around to the left. shift < ne always holds because
            // ne grew by lp+rp.
            x = ggml_pad_ext(ctx, x, 0, lp0 + rp0, 0, lp1 + rp1, 0, lp2 + rp2, 0, lp3 + rp3);
            x = ggml_roll(ctx, x, lp0, lp1, lp2, lp3);
        }
    }
    return x;
}

ggml_tensor* ggml_ext_pad(GGMLRunnerContext* runner_ctx,
                          ggml_tensor* x,
                          int p0,
                          int p1,
                          int p2,
                          int p3,
                          bool circular_x,
                          bool circular_y) {
    return ggml_ext_pad_ext(runner_ctx, x, 0, p0, 0, p1, 0, p2, 0, p3, circular_x, circular_y);
}

static ggml_tensor* conv_1d(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, int s0, int p0, int d0, bool force_prec_f32) {
    if (!force_prec_f32) {
        return ggml_conv_1d(ctx, w, x, s0, p0, d0);
    }
    ggml_tensor* patches = ggml_im2col(ctx, w, x, s0, 0, p0, 0, d0, 0, false, GGML_TYPE_F32);
    ggml_tensor* result  = ggml_mul_mat(ctx,
                                        ggml_reshape_2d(ctx, patches, patches->ne[0], patches->ne[2] * patches->ne[1]),
                                        ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1], w->ne[2]));
    result               = ggml_reshape_3d(ctx, result, patches->ne[1], patches->ne[2], w->ne[2]);
    return ggml_cont(ctx, ggml_permute(ctx, result, 0, 2, 1, 3));
}

ggml_tensor* ggml_ext_conv_1d(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* x,
                              ggml_tensor* w,
                              ggml_tensor* b,
                              int s0,
                              int p0,
                              int d0,
                              int64_t groups,
                              bool force_prec_f32) {
    auto ctx = runner_ctx->ggml_ctx;
    GGML_ASSERT(s0 > 0 && p0 >= 0 && d0 > 0 && groups > 0);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[3] == 1 && w->ne[3] == 1);
    GGML_ASSERT(x->ne[1] % groups == 0 && w->ne[2] % groups == 0);
    GGML_ASSERT(w->ne[1] == x->ne[1] / groups);
    GGML_ASSERT(b == nullptr || (b->type == GGML_TYPE_F32 && ggml_is_vector(b) && b->ne[0] == w->ne[2]));

    // im2col requires contiguous time rows; group views must retain the real channel and batch strides.
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx, x);
    }
    if (force_prec_f32 && w->type != GGML_TYPE_F32) {
        w = ggml_cast(ctx, w, GGML_TYPE_F32);
    }
    if (!ggml_is_contiguous(w)) {
        w = ggml_cont(ctx, w);
    }

    ggml_tensor* result = nullptr;
    if (groups == 1) {
        result = conv_1d(ctx, x, w, s0, p0, d0, force_prec_f32);
    } else {
        const int64_t ic_g = x->ne[1] / groups;
        const int64_t oc_g = w->ne[2] / groups;
        std::vector<ggml_tensor*> outputs;
        outputs.reserve(groups);
        for (int64_t group = 0; group < groups; ++group) {
            ggml_tensor* x_i = ggml_view_3d(ctx, x, x->ne[0], ic_g, x->ne[2], x->nb[1], x->nb[2], group * ic_g * x->nb[1]);
            ggml_tensor* w_i = ggml_view_3d(ctx, w, w->ne[0], ic_g, oc_g, w->nb[1], w->nb[2], group * oc_g * w->nb[2]);
            outputs.push_back(conv_1d(ctx, x_i, w_i, s0, p0, d0, force_prec_f32));
        }
        result = ggml_ext_vec_concat(runner_ctx, outputs, 1);
    }
    if (b != nullptr) {
        if (!ggml_is_contiguous(b)) {
            b = ggml_cont(ctx, b);
        }
        b      = ggml_reshape_3d(ctx, b, 1, w->ne[2], 1);
        result = ggml_add_inplace(ctx, result, b);
    }
    return result;
}

// True if the backend supports every node of the graph that produces root. The walk stops at x and w.
static bool ggml_ext_graph_supported(ggml_backend_t backend, ggml_tensor* root, ggml_tensor* x, ggml_tensor* w) {
    std::vector<ggml_tensor*> nodes{root};
    for (size_t i = 0; i < nodes.size(); ++i) {
        auto node = nodes[i];
        if (node == x || node == w) {
            continue;
        }
        if (!ggml_backend_supports_op(backend, node)) {
            return false;
        }
        for (auto source : node->src) {
            if (source != nullptr) {
                nodes.push_back(source);
            }
        }
    }
    return true;
}

template <typename Conv>
static ggml_tensor* conv_with_fallback(GGMLRunnerContext* runner_ctx,
                                       ggml_tensor* x,
                                       ggml_tensor* w,
                                       int stride_h,
                                       int pad_h,
                                       int dilation_h,
                                       bool direct,
                                       bool allow_direct_fallback,
                                       Conv conv) {
    auto backend = runner_ctx->backend;
    auto full    = conv(x, pad_h, direct);
    // A backend may support im2col but reject the resulting matrix as a GEMM input.
    if (!backend || ggml_ext_graph_supported(backend, full, x, w)) {
        return full;
    }
    if (!direct && allow_direct_fallback) {
        auto fallback = conv(x, pad_h, true);
        if (fallback->type == full->type && ggml_backend_supports_op(backend, fallback)) {
            return fallback;
        }
    }

    const int64_t height = full->ne[1];
    if (height < 2) {
        return full;
    }

    // Both layouts use axis 1 for height. Include the entire receptive field of each
    // output strip and pad only at the outer image boundaries.
    const int64_t kernel_h = dilation_h * (w->ne[1] - 1) + 1;
    int64_t rows           = (height + 1) / 2;
    std::vector<ggml_tensor*> strips;
    for (int64_t y = 0; y < height;) {
        const int64_t end    = std::min(height, y + rows);
        const int64_t top    = y * stride_h - pad_h;
        const int64_t bottom = (end - 1) * stride_h - pad_h + kernel_h;
        if (top >= x->ne[1] || bottom <= 0) {
            return full;
        }
        auto input = ggml_ext_slice(runner_ctx, x, 1, std::max<int64_t>(0, top), std::min(x->ne[1], bottom), false);
        input      = ggml_ext_pad_ext(runner_ctx, ggml_ext_cont(runner_ctx, input), 0, 0, int(std::max<int64_t>(0, -top)),
                                      int(std::max<int64_t>(0, bottom - x->ne[1])), 0, 0, 0, 0);
        auto strip = conv(input, 0, direct);
        if (!ggml_ext_graph_supported(backend, strip, x, w)) {
            if (end - y == 1) {
                return full;
            }
            rows = (end - y + 1) / 2;
            continue;
        }
        strips.push_back(strip);
        y = end;
    }
    return ggml_ext_vec_concat(runner_ctx, strips, 1);
}

ggml_tensor* ggml_ext_conv_2d(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* x,
                              ggml_tensor* w,
                              ggml_tensor* b,
                              int s0,
                              int s1,
                              int p0,
                              int p1,
                              int d0,
                              int d1,
                              bool direct,
                              bool circular_x,
                              bool circular_y,
                              float scale) {
    auto ctx = runner_ctx->ggml_ctx;
    if (scale != 1.f) {
        x = ggml_ext_scale(runner_ctx, x, scale);
    }
    if (w->ne[2] != x->ne[2] && ggml_n_dims(w) == 2) {
        w = ggml_reshape_4d(ctx, w, 1, 1, w->ne[0], w->ne[1]);
    }

    if ((p0 != 0 || p1 != 0) && (circular_x || circular_y)) {
        x  = ggml_ext_pad_ext(runner_ctx, x, p0, p0, p1, p1, 0, 0, 0, 0, circular_x, circular_y);
        p0 = 0;
        p1 = 0;
    }

    auto conv = [&](ggml_tensor* input, int pad_h, bool use_direct) {
        return use_direct ? ggml_conv_2d_direct(ctx, w, input, s0, s1, p0, pad_h, d0, d1)
                          : ggml_conv_2d(ctx, w, input, s0, s1, p0, pad_h, d0, d1);
    };
    x = conv_with_fallback(runner_ctx, x, w, s1, p1, d1, direct, true, conv);
    if (scale != 1.f) {
        x = ggml_ext_scale(runner_ctx, x, 1.f / scale);
    }
    if (b != nullptr) {
        b = ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1);
        x = ggml_add_inplace(ctx, x, b);
    }
    return x;
}

ggml_tensor* ggml_ext_conv_3d(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* x,
                              ggml_tensor* w,
                              ggml_tensor* b,
                              int64_t IC,
                              int s0,
                              int s1,
                              int s2,
                              int p0,
                              int p1,
                              int p2,
                              int d0,
                              int d1,
                              int d2,
                              bool force_prec_f32,
                              bool direct,
                              float scale,
                              bool allow_conv2d) {
    auto ctx         = runner_ctx->ggml_ctx;
    auto backend     = runner_ctx->backend;
    const int64_t OC = w->ne[3] / IC;
    const int64_t N  = x->ne[3] / IC;
    if (allow_conv2d && w->ne[2] == 1 && x->ne[2] == 1 && x->ne[3] == IC && p2 == 0) {
        auto w2     = ggml_reshape_4d(ctx, w, w->ne[0], w->ne[1], IC, OC);
        auto input  = ggml_reshape_4d(ctx, ggml_ext_cont(runner_ctx, x), x->ne[0], x->ne[1], IC, 1);
        auto output = ggml_ext_conv_2d(runner_ctx, input, w2, b, s0, s1, p0, p1, d0, d1, runner_ctx->conv2d_direct_enabled, false, false, scale);
        if (!backend || ggml_ext_graph_supported(backend, output, x, w)) {
            return ggml_reshape_4d(ctx, output, output->ne[0], output->ne[1], 1, OC);
        }
    }
    if (scale != 1.f) {
        x = ggml_ext_scale(runner_ctx, x, scale);
    }
    auto conv = [&](ggml_tensor* input, int pad_h, bool use_direct) {
        if (use_direct) {
            return ggml_conv_3d_direct(ctx, w, input, s0, s1, s2, p0, pad_h, p2, d0, d1, d2, (int)IC, (int)N, (int)OC);
        }
        if (!force_prec_f32) {
            return ggml_conv_3d(ctx, w, input, IC, s0, s1, s2, p0, pad_h, p2, d0, d1, d2);
        }
        auto im2col = ggml_im2col_3d(ctx, w, input, IC, s0, s1, s2, p0, pad_h, p2, d0, d1, d2, w->type);
        auto cols   = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[3] * im2col->ne[2] * im2col->ne[1]);
        auto kernel = ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1] * w->ne[2] * IC, OC);
        auto out    = ggml_mul_mat(ctx, cols, kernel);
        ggml_prec_set_acc(out, GGML_PREC_F32);
        int64_t OD = im2col->ne[3] / N;
        out        = ggml_reshape_4d(ctx, out, im2col->ne[1] * im2col->ne[2], OD, N, OC);
        out        = ggml_cont(ctx, ggml_permute(ctx, out, 0, 1, 3, 2));
        return ggml_reshape_4d(ctx, out, im2col->ne[1], im2col->ne[2], OD, OC * N);
    };
    x = conv_with_fallback(runner_ctx, x, w, s1, p1, d1, direct, !force_prec_f32, conv);

#ifndef SD_USE_UPSTREAM_GGML
    if (backend && x->op == GGML_OP_CONV_3D && b && b->ne[0] == OC && scale == 1.f &&
        s0 == 1 && s1 == 1 && s2 == 1 && d0 == 1 && d1 == 1 && d2 == 1 && p0 == 1 && p1 == 1 && p2 == 0) {
        ggml_tensor* previous = nullptr;
        if (auto* source = sd_depth_replicate_source(x->src[1], &previous)) {
            sd_ggml_register_extensions(backend);
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA) || defined(GGML_USE_VULKAN)
            const void* eps = nullptr;
            if (auto* raw = sd_silu_pixel_norm_input(source, &eps)) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
                ggml_tensor* args[] = {raw, previous};
                auto* packed        = ggml_ext_op_create(ctx, sd_ggml_norm_pack3d_op(), args, previous ? 2 : 1, eps);
                if (packed && ggml_backend_supports_op(backend, packed)) {
                    ggml_tensor* inputs[] = {w, packed, b};
                    auto* norm            = ggml_ext_op_create(ctx, sd_ggml_conv3d_replicate_op(), inputs, 3, nullptr);
                    if (norm && ggml_are_same_shape(norm, x) && ggml_backend_supports_op(backend, norm))
                        return norm;
                }
#endif
#if defined(GGML_USE_VULKAN)
                ggml_tensor* inputs[] = {w, raw, b, previous};
                auto* norm            = ggml_ext_op_create(ctx, sd_ggml_norm_conv3d_replicate_op(), inputs, previous ? 4 : 3, eps);
                if (norm && ggml_are_same_shape(norm, x) && ggml_backend_supports_op(backend, norm))
                    return norm;
#endif
            }
#endif
            ggml_tensor* inputs[] = {w, source, b, previous};
            auto* fused           = ggml_ext_op_create(ctx, sd_ggml_conv3d_replicate_op(), inputs, previous ? 4 : 3, nullptr);
            if (fused && ggml_are_same_shape(fused, x) && ggml_backend_supports_op(backend, fused))
                return fused;
        }
    }
#endif

    if (scale != 1.f) {
        x = ggml_ext_scale(runner_ctx, x, 1.f / scale);
    }
    if (b != nullptr) {
        b = ggml_reshape_4d(ctx, b, 1, 1, 1, b->ne[0]);  // [OC, 1, 1, 1]
#if defined(GGML_USE_VULKAN) && !defined(SD_USE_UPSTREAM_GGML)
        // An in-place write cannot start a Vulkan bias + residual or PixelNorm fusion.
        if (x->op == GGML_OP_CONV_3D && sd_backend_is(backend, "Vulkan"))
            return ggml_add(ctx, x, b);
#endif
        x = ggml_add_inplace(ctx, x, b);
    }
    return x;
}

ggml_tensor* ggml_ext_full(GGMLRunnerContext* runner_ctx,
                           float value,
                           int64_t ne0,
                           int64_t ne1,
                           int64_t ne2,
                           int64_t ne3) {
    auto ctx = runner_ctx->ggml_ctx;
    auto one = ggml_get_tensor(ctx, "ggml_runner_build_in_tensor:one");
    auto t   = ggml_ext_scale(runner_ctx, one, value);      // [1,]
    t        = ggml_repeat_4d(ctx, t, ne0, ne1, ne2, ne3);  // [ne0, ne1, ne2, ne3]
    return t;
}

ggml_tensor* ggml_ext_zeros(GGMLRunnerContext* runner_ctx, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    return ggml_ext_full(runner_ctx, 0.f, ne0, ne1, ne2, ne3);
}

ggml_tensor* ggml_ext_zeros_like(GGMLRunnerContext* runner_ctx, ggml_tensor* x) {
    return ggml_ext_zeros(runner_ctx, x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
}

ggml_tensor* ggml_ext_ones(GGMLRunnerContext* runner_ctx, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    return ggml_ext_full(runner_ctx, 1.f, ne0, ne1, ne2, ne3);
}

ggml_tensor* ggml_ext_ones_like(GGMLRunnerContext* runner_ctx, ggml_tensor* x) {
    return ggml_ext_ones(runner_ctx, x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
}

ggml_tensor* ggml_ext_cast_f32(GGMLRunnerContext* runner_ctx, ggml_tensor* a) {
    auto ctx     = runner_ctx->ggml_ctx;
    auto backend = runner_ctx->backend;
    if (sd_backend_is(backend, "Vulkan")) {
        auto zero_index = ggml_get_tensor(ctx, "ggml_runner_build_in_tensor:zero_int");
        auto out        = ggml_reshape_1d(ctx, a, ggml_nelements(a));
        out             = ggml_get_rows(ctx, out, zero_index);
        out             = ggml_reshape(ctx, out, a);
        // auto out = ggml_cast(ctx, a, GGML_TYPE_F32);
        return out;
    } else {
        auto out         = ggml_reshape_2d(ctx, a, 1, ggml_nelements(a));
        ggml_tensor* one = ggml_ext_ones(runner_ctx, 1, 1, 1, 1);  // [1,]
        if (ggml_is_transposed(out)) {
            out = ggml_mul_mat(ctx, one, out);
        } else {
            out = ggml_mul_mat(ctx, out, one);
        }
        out = ggml_reshape(ctx, out, a);
        return out;
    }
}

#ifndef SD_USE_UPSTREAM_GGML
// The CUDA extensions read views of the original Q/K/V. Layers sharing an INT8
// mask also share its F16 copy and block classification.
static ggml_tensor* ggml_ext_cuda_attention(GGMLRunnerContext* runner_ctx,
                                            ggml_tensor* q,
                                            ggml_tensor* k,
                                            ggml_tensor* v,
                                            ggml_tensor* mask,
                                            bool skip_reshape,
                                            SDAttentionType attn_type,
                                            int64_t n_head,
                                            int64_t n_kv_head,
                                            int64_t d_head,
                                            int64_t L_q,
                                            int64_t L_k,
                                            int64_t N,
                                            float scale,
                                            float kv_scale,
                                            int64_t sparse_exact_prefix) {
    auto ctx          = runner_ctx->ggml_ctx;
    const bool int8   = attn_type == SDAttentionType::INT8;
    const bool sol    = attn_type == SDAttentionType::SOL;
    const bool spark  = attn_type == SDAttentionType::SPARK;
    const bool sparse = sol || spark;
    // The reblocking and Top-K overhead outweighs the savings on short video sequences.
    constexpr int64_t spark_min_video_tokens = 8192;
    if (spark && (sparse_exact_prefix < 0 || L_q - sparse_exact_prefix < spark_min_video_tokens)) {
        return nullptr;
    }
    if (sparse ? (d_head != 128 || L_q != L_k || n_head != n_kv_head || mask != nullptr)
               : (d_head <= 0 || d_head > (int8 ? 256 : 128))) {
        return nullptr;
    }
    // INT8 attention takes the additive mask with the broadcast used by the default path:
    // key tokens, then query tokens or 1, then planes repeating over batch * heads.
    if (mask != nullptr && !(int8 && mask->ne[0] == L_k && (mask->ne[1] == 1 || mask->ne[1] == L_q) && mask->ne[3] == 1 &&
                             (N * n_head) % mask->ne[2] == 0)) {
        return nullptr;
    }
    auto supported_type = [sparse](const ggml_tensor* t) {
        return (t->type == GGML_TYPE_F32 || (!sparse && t->type == GGML_TYPE_F16)) && t->nb[0] == ggml_type_size(t->type);
    };
    if (!supported_type(q) || !supported_type(k) || !supported_type(v)) {
        return nullptr;
    }
#if defined(GGML_USE_VULKAN)
    if (!skip_reshape && !sparse && sd_backend_is(runner_ctx->backend, "Vulkan")) {
        auto* device = ggml_backend_get_device(runner_ctx->backend);
        for (auto** input : {&q, &k, &v}) {
            if (sd_vulkan_bf16::half_projection(device, *input))
                *input = ggml_cast(ctx, *input, GGML_TYPE_F16);
        }
    }
#endif
    // Views [d_head, tokens, heads, N].
    ggml_tensor *q_in, *k_in, *v_in;
    if (!skip_reshape) {
        q_in = ggml_view_4d(ctx, q, d_head, L_q, n_head, N, q->nb[1], d_head * q->nb[0], q->nb[2], 0);
        k_in = ggml_view_4d(ctx, k, d_head, L_k, n_kv_head, N, k->nb[1], d_head * k->nb[0], k->nb[2], 0);
        v_in = ggml_view_4d(ctx, v, d_head, L_k, n_kv_head, N, v->nb[1], d_head * v->nb[0], v->nb[2], 0);
    } else {
        q_in = ggml_view_4d(ctx, q, d_head, L_q, n_head, N, q->nb[1], q->nb[2], q->nb[2] * n_head, 0);
        k_in = ggml_view_4d(ctx, k, d_head, L_k, n_kv_head, N, k->nb[1], k->nb[2], k->nb[2] * n_kv_head, 0);
        v_in = ggml_view_4d(ctx, v, d_head, L_k, n_kv_head, N, v->nb[2], v->nb[1], v->nb[3], 0);
    }
    if (sparse) {
        ggml_tensor* out;
        if (spark) {
            const SDSparkAttentionParams params = {scale, 0.2f, sparse_exact_prefix};
            ggml_tensor* inputs[]               = {q_in, k_in, v_in};
            out                                 = ggml_ext_op_create(ctx, sd_ggml_spark_attn_op(), inputs, 3, &params);
        } else {
            out = ggml_ext_sol_attn(runner_ctx, q_in, k_in, v_in, scale, 1.f, std::max<int64_t>(0, sparse_exact_prefix));
        }
        return out && ggml_backend_supports_op(runner_ctx->backend, out) ? out : nullptr;
    }
    ggml_tensor* mask_in = nullptr;
    ggml_tensor* classes = nullptr;
    if (mask != nullptr) {
        const int32_t block_rows = sd_ggml_sage_mask_block_rows(d_head, mask->ne[1]);
        const auto key           = std::make_pair(mask, int(block_rows));
        auto cached              = runner_ctx->sage_mask_cache.find(key);
        if (cached != runner_ctx->sage_mask_cache.end()) {
            mask_in = cached->second.first;
            classes = cached->second.second;
        } else {
            mask_in = ggml_ext_cont(runner_ctx, mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx, mask, GGML_TYPE_F16));
            classes = ggml_ext_sage_mask_class(runner_ctx, mask_in, block_rows);
            if (!ggml_backend_supports_op(runner_ctx->backend, classes)) {
                return nullptr;
            }
            runner_ctx->sage_mask_cache.emplace(key, std::make_pair(mask_in, classes));
        }
    }
    auto out = ggml_ext_sage_attn(runner_ctx, q_in, k_in, v_in, scale, sd_sage_attn_mode(attn_type),
                                  mask_in, classes, kv_scale);
    if (out == nullptr || !ggml_backend_supports_op(runner_ctx->backend, out)) {
        return nullptr;
    }
    return out;  // [N, L_q, n_head, d_head]
}
#endif

#if (defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)) && !defined(SD_USE_UPSTREAM_GGML)
static ggml_tensor* cast_attention_rows(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* rows) {
    const bool concat = rows->op == GGML_OP_CONCAT && rows->op_params[0] == 1;
    ggml_tensor* inputs[4];
    for (int i = 0; i < (concat ? 2 : 1); ++i) {
        auto* part = concat ? rows->src[i] : rows;
        auto* get  = part->op == GGML_OP_RESHAPE ? part->src[0] : part;
        if (get->op != GGML_OP_GET_ROWS || get->ne[0] != part->ne[0] || part->ne[3] != 1 ||
            ((rows->flags | part->flags | get->flags) & GGML_TENSOR_FLAG_OUTPUT) ||
            !ggml_is_matrix(get->src[0]) || !ggml_is_vector(get->src[1]) || !ggml_is_contiguous(get->src[1]))
            return nullptr;
        inputs[2 * i]     = get->src[0];
        inputs[2 * i + 1] = ggml_reshape_2d(ctx, get->src[1], part->ne[1], part->ne[2]);
    }
    auto* result = ggml_ext_op_create(ctx, sd_ggml_gather_cast_op(), inputs, concat ? 4 : 2, nullptr);
    return result && ggml_backend_supports_op(backend, result) ? result : nullptr;
}
#endif

ggml_tensor* ggml_ext_attention_ext(GGMLRunnerContext* runner_ctx,
                                    ggml_tensor* q,
                                    ggml_tensor* k,
                                    ggml_tensor* v,
                                    int64_t n_head,
                                    ggml_tensor* mask,
                                    bool skip_reshape,
                                    SDAttentionType attn_type,
                                    float kv_scale,
                                    bool* used_flash_attn,
                                    int64_t sparse_exact_prefix) {
    auto ctx     = runner_ctx->ggml_ctx;
    auto backend = runner_ctx->backend;
    if (runner_ctx->attn_scale > 0.f) {
        kv_scale = runner_ctx->attn_scale;
    }
    if (used_flash_attn != nullptr) {
        *used_flash_attn = false;
    }
    int64_t L_q;
    int64_t L_k;
    int64_t C;
    int64_t N;
    int64_t d_head;
    int64_t n_kv_head;
    if (!skip_reshape) {
        L_q       = q->ne[1];
        L_k       = k->ne[1];
        C         = q->ne[0];
        N         = q->ne[2];
        d_head    = C / n_head;
        n_kv_head = k->ne[0] / d_head;
    } else {
        L_q       = q->ne[1];
        L_k       = k->ne[1];
        d_head    = v->ne[0];
        N         = v->ne[3];
        n_kv_head = k->ne[2] / N;
        C         = d_head * n_head;
    }

    float scale = (1.0f / sqrt((float)d_head));

#ifndef SD_USE_UPSTREAM_GGML
    if (attn_type != SDAttentionType::DEFAULT && attn_type != SDAttentionType::FLASH) {
        auto out = ggml_ext_cuda_attention(runner_ctx, q, k, v, mask, skip_reshape, attn_type,
                                           n_head, n_kv_head, d_head, L_q, L_k, N, scale, kv_scale, sparse_exact_prefix);
        if (out != nullptr) {
            return ggml_reshape_3d(ctx, out, d_head * n_head, L_q, N);  // [N, L_q, C]
        }
    }
#else
    (void)sparse_exact_prefix;
#endif

    constexpr int64_t cuda_mma_min_head = 64;
    if (!skip_reshape) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA) || defined(GGML_USE_VULKAN)
        // Keep batch separate from heads so flash attention writes token-major rows directly.
        constexpr size_t flash_alignment = 16;
        const auto query_layout          = reinterpret_cast<uintptr_t>(q->data) | q->view_offs | q->nb[1] | q->nb[2];
#if defined(GGML_USE_VULKAN) && !defined(SD_USE_UPSTREAM_GGML)
        const bool vulkan_rows = N > 1 && backend && sd_vulkan_attention::supports_direct_rows(ggml_backend_get_device(backend), d_head, L_q, L_k);
#else
        constexpr bool vulkan_rows = false;
#endif
        const bool direct_rows = vulkan_rows || sd_backend_is(backend, "ROCm") ||
                                 (N > 1 && d_head >= cuda_mma_min_head && sd_backend_is(backend, "CUDA"));
        if (attn_type != SDAttentionType::DEFAULT && !mask && kv_scale == 1.f && direct_rows &&
            q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 &&
            query_layout % flash_alignment == 0 && d_head * sizeof(ggml_fp16_t) % flash_alignment == 0 &&
            ggml_are_same_shape(k, v) && q->ne[2] == k->ne[2] && q->ne[3] == 1 && k->ne[3] == 1 &&
            ggml_is_contiguous(q) && ggml_is_contiguous(k) && ggml_is_contiguous(v)) {
            auto heads = [&](ggml_tensor* rows, int64_t count) {
                return ggml_view_4d(ctx, rows, d_head, rows->ne[1], count, N, rows->nb[1], d_head * rows->nb[0], rows->nb[2], 0);
            };
            auto kv_heads = [&](ggml_tensor* rows) {
                // Vulkan can transpose and narrow K/V in the same dispatch.
                if (vulkan_rows) {
#if defined(GGML_USE_VULKAN) && !defined(SD_USE_UPSTREAM_GGML)
                    if (sd_vulkan_bf16::half_projection(ggml_backend_get_device(backend), rows))
                        return heads(ggml_cast(ctx, rows, GGML_TYPE_F16), n_kv_head);
#endif
                    auto* packed = ggml_cast(ctx, heads(rows, n_kv_head), GGML_TYPE_F16);
                    if (ggml_backend_supports_op(backend, packed))
                        return packed;
                }
#if (defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)) && !defined(SD_USE_UPSTREAM_GGML)
                if (auto* packed = cast_attention_rows(ctx, backend, rows))
                    return heads(packed, n_kv_head);
#endif
                return heads(ggml_cast(ctx, rows, GGML_TYPE_F16), n_kv_head);
            };
            auto query = heads(q, n_head);
            auto key   = kv_heads(k);
            auto value = kv_heads(v);
            auto out   = ggml_flash_attn_ext(ctx, query, key, value, nullptr, scale, 0.f, 0.f);
            if (ggml_backend_supports_op(backend, out)) {
                ggml_prec_set_acc(out, GGML_PREC_F32);
                if (used_flash_attn)
                    *used_flash_attn = true;
                return ggml_reshape_3d(ctx, out, C, L_q, N);
            }
        }
#endif
        q = ggml_reshape_4d(ctx, q, d_head, n_head, L_q, N);              // [N, L_q, n_head, d_head]
        q = ggml_ext_cont(runner_ctx, ggml_permute(ctx, q, 0, 2, 1, 3));  // [N, n_head, L_q, d_head]
        q = ggml_reshape_3d(ctx, q, d_head, L_q, n_head * N);             // [N * n_head, L_q, d_head]

        k = ggml_reshape_4d(ctx, k, d_head, n_kv_head, L_k, N);           // [N, L_k, n_kv_head, d_head]
        k = ggml_ext_cont(runner_ctx, ggml_permute(ctx, k, 0, 2, 1, 3));  // [N, n_kv_head, L_k, d_head]
        k = ggml_reshape_3d(ctx, k, d_head, L_k, n_kv_head * N);          // [N * n_kv_head, L_k, d_head]

        v = ggml_reshape_4d(ctx, v, d_head, n_kv_head, L_k, N);  // [N, L_k, n_kv_head, d_head]
    }

    ggml_tensor* kqv = nullptr;

    auto build_kqv = [&](ggml_tensor* q_in, ggml_tensor* k_in, ggml_tensor* v_in, ggml_tensor* mask_in) -> ggml_tensor* {
        const bool pad_head = d_head > 0 && d_head < cuda_mma_min_head && q_in->ne[0] == d_head && k_in->ne[0] == d_head &&
                              q_in->type == GGML_TYPE_F32 && k_in->type == GGML_TYPE_F32 &&
                              v_in->type == GGML_TYPE_F32 && sd_backend_supports_cuda_mma(backend);
        if (pad_head) {
            // CUDA FA MMA starts at 64 channels; keep the original head's attention scale.
            const int padding = static_cast<int>(cuda_mma_min_head - d_head);
            q_in              = ggml_pad(ctx, q_in, padding, 0, 0, 0);
            k_in              = ggml_pad(ctx, k_in, padding, 0, 0, 0);
            v_in              = ggml_pad(ctx, v_in, padding, 0, 0, 0);
        }
        if (kv_scale != 1.0f) {
            k_in = ggml_ext_scale(runner_ctx, k_in, kv_scale);
        }
        k_in = ggml_cast(ctx, k_in, GGML_TYPE_F16);

        if (kv_scale != 1.0f) {
            v_in = ggml_ext_scale(runner_ctx, v_in, kv_scale);
        }
        auto values = ggml_permute(ctx, v_in, 0, 2, 1, 3);
        auto v_f16  = ggml_cast(ctx, values, GGML_TYPE_F16);
        if (!ggml_backend_supports_op(backend, v_f16)) {
            v_f16 = ggml_cast(ctx, ggml_ext_cont(runner_ctx, values), GGML_TYPE_F16);
        }
        v_in = v_f16;
        v_in = ggml_reshape_3d(ctx, v_in, v_in->ne[0], L_k, n_kv_head * N);

        if (mask_in != nullptr) {
            // ggml_flash_attn_ext expects the mask as a contiguous F16 tensor shaped
            // [n_kv, n_q, (heads), (batch)] (ne0 = key length, ne1 = query length) and,
            // unlike the manual-attention path, does not broadcast the query dimension.
            // Some callers (e.g. Chroma/T5) pass a per-key padding mask broadcast over
            // queries ([n_kv, 1, ...]); materialize the query dimension to L_q so the
            // kernel indexes it correctly. (A bare ggml_transpose here produced a
            // [1, n_kv, ...] mask that the kernel silently misreads, yielding NaN/blank
            // output for masked flash attention.)
            if (mask_in->ne[1] != L_q) {
                mask_in = ggml_repeat(ctx, mask_in,
                                      ggml_new_tensor_4d(ctx, mask_in->type, mask_in->ne[0], L_q, mask_in->ne[2], mask_in->ne[3]));
            }
            mask_in = ggml_cast(ctx, mask_in, GGML_TYPE_F16);
        }

        auto out = ggml_flash_attn_ext(ctx, q_in, k_in, v_in, mask_in, scale / kv_scale, 0, 0);
        if (!ggml_backend_supports_op(backend, out)) {
            return nullptr;
        }
        ggml_prec_set_acc(out, GGML_PREC_F32);
#ifndef SD_USE_UPSTREAM_GGML
        if (values->type == GGML_TYPE_F32 && values->ne[3] == 1 &&
            sd_ggml_supports_attention_v_cast(ggml_backend_get_device(backend), out, values))
            out->src[2] = values;
#endif
        if (kv_scale != 1.0f) {
            out = ggml_ext_scale(runner_ctx, out, 1.0f / kv_scale);
        }
        if (pad_head) {
            out = ggml_ext_slice(runner_ctx, out, 0, 0, d_head);
        }
        return out;
    };

    if (kqv == nullptr && attn_type != SDAttentionType::DEFAULT) {
        // LOG_VERBOSE("attention_ext L_q:%d L_k:%d n_head:%d C:%d d_head:%d N:%d", L_q, L_k, n_head, C, d_head, N);
        bool can_use_flash_attn = true;
        if (mask != nullptr) {
            // TODO: figure out if we can bend t5 to work too
            can_use_flash_attn = can_use_flash_attn && mask->ne[3] == 1;
        }

        if (can_use_flash_attn) {
            kqv = build_kqv(q, k, v, mask);
            if (kqv != nullptr) {
                if (used_flash_attn != nullptr) {
                    *used_flash_attn = true;
                }
                kqv = ggml_view_4d(ctx,
                                   kqv,
                                   d_head,
                                   n_head,
                                   L_q,
                                   N,
                                   kqv->nb[1],
                                   kqv->nb[2],
                                   kqv->nb[1] * n_head,
                                   0);
            }
        }
    }

    if (kqv == nullptr) {
        // if (flash_attn) {
        //     LOG_VERBOSE("fallback to default attention, L_q:%d L_k:%d n_head:%d C:%d d_head:%d N:%d", L_q, L_k, n_head, C, d_head, N);
        // }
        v = ggml_ext_cont(runner_ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [N, n_kv_head, d_head, L_k]
        v = ggml_reshape_3d(ctx, v, L_k, d_head, n_kv_head * N);          // [N * n_kv_head, d_head, L_k]

        // split large attention so the score matrix stays within backend limits
        int64_t chunk = L_q;
        if (mask == nullptr) {
            chunk = std::max<int64_t>(1, (1ll << 29) / (L_k * q->ne[2]));
        }
        std::vector<ggml_tensor*> outs;
        for (int64_t i = 0; i < L_q; i += chunk) {
            auto q_i = chunk < L_q ? ggml_ext_slice(runner_ctx, q, 1, i, std::min(i + chunk, L_q)) : q;
            auto kq  = ggml_mul_mat(ctx, k, q_i);  // [N * n_head, chunk, L_k]
            ggml_prec_set_acc(kq, GGML_PREC_F32);
            kq = ggml_scale_inplace(ctx, kq, scale);
            if (mask) {
                kq = ggml_add_inplace(ctx, kq, mask);
            }
            kq = ggml_soft_max_inplace(ctx, kq);

            outs.push_back(ggml_mul_mat(ctx, v, kq));  // [N * n_head, chunk, d_head]
        }
        kqv = ggml_ext_vec_concat(runner_ctx, outs, 1);

        kqv = ggml_reshape_4d(ctx, kqv, d_head, L_q, n_head, N);  // [N, n_head, L_q, d_head]
        kqv = ggml_permute(ctx, kqv, 0, 2, 1, 3);                 // [N, L_q, n_head, d_head]
    }

    kqv = ggml_ext_cont(runner_ctx, kqv);
    kqv = ggml_reshape_3d(ctx, kqv, d_head * n_head, L_q, N);  // [N, L_q, C]

    return kqv;
}

static GGMLAttentionKV make_tiled_kv(ggml_context* c, int64_t inner, int64_t tokens, int64_t batch) {
    return {ggml_new_tensor_3d(c, GGML_TYPE_F16, inner, tokens, batch),
            ggml_new_tensor_3d(c, GGML_TYPE_F16, inner, tokens, batch)};
}

static GGMLAttentionKV tiled_kv_views(ggml_context* c, GGMLAttentionKV kv, int64_t head_dim, int64_t heads) {
    auto view = [&](ggml_tensor* rows) {
        return ggml_permute(c, ggml_reshape_4d(c, rows, head_dim, heads, rows->ne[1], rows->ne[2]), 0, 2, 1, 3);
    };
    return {view(kv.key), view(kv.value)};
}

static GGMLAttentionKV write_tiled_kv(ggml_context* c, GGMLAttentionKV kv, GGMLAttentionKV update, ggml_tensor* indices) {
    return {ggml_set_rows(c, kv.key, update.key, indices), ggml_set_rows(c, kv.value, update.value, indices)};
}

static ggml_tensor* attend_tiled_query(ggml_context* c, ggml_tensor* q, GGMLAttentionKV kv, float scale) {
    auto attention = ggml_flash_attn_ext(c, q, kv.key, kv.value, nullptr, scale, 0.f, 0.f);
    ggml_prec_set_acc(attention, GGML_PREC_F32);
    return attention;
}

bool ggml_ext_supports_tiled_flash_attention(ggml_backend_t backend,
                                             int64_t head_dim,
                                             int64_t heads,
                                             int64_t tokens,
                                             int64_t batch,
                                             const std::vector<int64_t>& tile_lengths) {
    if (backend == nullptr || sd_backend_is_cpu(backend) || head_dim <= 0 || heads <= 0 ||
        tokens <= 0 || batch <= 0 || tile_lengths.empty()) {
        return false;
    }
    const auto tensors = 6 + 6 * tile_lengths.size();
    const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
        ggml_init({tensors * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    auto c = context.get();
    if (c == nullptr) {
        return false;
    }

    const int64_t inner = heads * head_dim;
    const auto storage  = make_tiled_kv(c, inner, tokens, batch);
    const auto kv       = tiled_kv_views(c, storage, head_dim, heads);
    for (int64_t rows : tile_lengths) {
        if (rows <= 0 || rows > tokens) {
            return false;
        }
        auto indices   = ggml_new_tensor_1d(c, GGML_TYPE_I32, rows);
        auto update    = ggml_new_tensor_3d(c, GGML_TYPE_F32, inner, rows, batch);
        auto written   = write_tiled_kv(c, storage, {update, update}, indices);
        auto q         = ggml_new_tensor_4d(c, GGML_TYPE_F32, head_dim, rows, heads, batch);
        auto attention = attend_tiled_query(c, q, kv, 1.f);
        if (!ggml_backend_supports_op(backend, written.key) || !ggml_backend_supports_op(backend, written.value) ||
            !ggml_backend_supports_op(backend, attention)) {
            return false;
        }
    }
    return true;
}

void ggml_ext_flash_attention_tiled(
    GGMLRunnerContext* ctx,
    const std::vector<ggml_tensor*>& inputs,
    ggml_tensor* token_indices,
    int64_t head_dim,
    int64_t heads,
    int64_t tile_rows,
    float kv_scale,
    const std::function<GGMLAttentionKV(const GGMLAttentionTile&)>& project_kv,
    const std::function<ggml_tensor*(const GGMLAttentionTile&)>& project_query,
    const std::function<ggml_tensor*(const GGMLAttentionTile&, ggml_tensor*)>& consume_output) {
    GGML_ASSERT(ctx->graph != nullptr && !inputs.empty() && token_indices != nullptr);
    GGML_ASSERT(ggml_is_vector(token_indices) && head_dim > 0 && heads > 0 && kv_scale > 0.f);
    auto c               = ctx->ggml_ctx;
    const int64_t tokens = token_indices->ne[0];
    const int64_t batch  = inputs.front()->ne[2];
    const int64_t inner  = heads * head_dim;
    kv_scale             = ctx->attn_scale > 0.f ? ctx->attn_scale : kv_scale;
    const float scale    = (1.f / std::sqrt(static_cast<float>(head_dim))) / kv_scale;

    auto for_each_tile = [&](const auto& visit) {
        int64_t offset = 0;
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto input = inputs[i];
            GGML_ASSERT(input->ne[2] == batch && input->ne[3] == 1);
            ggml_ext_for_each_token_tile(ctx, input, 0, input->ne[1], tile_rows, true,
                                         [&](ggml_tensor* part, int64_t start, int64_t stop) {
                                             auto indices = ggml_ext_slice(ctx, token_indices, 0, offset + start, offset + stop, false);
                                             visit(GGMLAttentionTile{part, i, offset + start, indices});
                                         });
            offset += input->ne[1];
        }
        GGML_ASSERT(offset == tokens);
    };

    // Write projection tiles straight into the FP16 K/V that Flash Attention reads.
    auto storage = make_tiled_kv(c, inner, tokens, batch);
    for_each_tile([&](const GGMLAttentionTile& tile) {
        const auto kv        = project_kv(tile);
        const int64_t length = tile.input->ne[1];
        auto key             = ggml_cont(c, ggml_permute(c, kv.key, 0, 2, 1, 3));
        key                  = ggml_reshape_3d(c, key, inner, length, batch);
        auto value           = ggml_reshape_3d(c, ggml_ext_cont(ctx, kv.value), inner, length, batch);
        storage              = write_tiled_kv(c, storage, {ggml_ext_scale(ctx, key, kv_scale), ggml_ext_scale(ctx, value, kv_scale)}, tile.indices);
        ctx->expand_graph(storage.key);
        ctx->expand_graph(storage.value);
    });
    const auto kv = tiled_kv_views(c, storage, head_dim, heads);

    for_each_tile([&](const GGMLAttentionTile& tile) {
        auto q      = project_query(tile);
        auto output = attend_tiled_query(c, q, kv, scale);
        output      = ggml_ext_scale(ctx, output, 1.f / kv_scale);
        output      = ggml_reshape_3d(c, output, inner, tile.input->ne[1], batch);
        ctx->expand_graph(consume_output(tile, output));
    });
}

ggml_tensor* ggml_ext_layer_norm(GGMLRunnerContext* runner_ctx,
                                 ggml_tensor* x,
                                 ggml_tensor* w,
                                 ggml_tensor* b,
                                 float eps) {
    auto ctx = runner_ctx->ggml_ctx;
    x        = ggml_norm(ctx, x, eps);
    if (w != nullptr) {
        x = ggml_mul(ctx, x, w);
        if (b != nullptr) {
            x = ggml_add(ctx, x, b);
        }
    }
    return x;
}

ggml_tensor* ggml_ext_group_norm(GGMLRunnerContext* runner_ctx,
                                 ggml_tensor* x,
                                 ggml_tensor* w,
                                 ggml_tensor* b,
                                 int num_groups,
                                 float eps,
                                 bool silu) {
    auto ctx = runner_ctx->ggml_ctx;
#ifndef SD_USE_UPSTREAM_GGML
    if (silu && runner_ctx->backend && w && b && x->ne[2] == w->ne[0] && ggml_is_contiguous(x)) {
        // FrameNorm stores [width, height, frames, channels * batch].
        auto* frames          = ggml_reshape_4d(ctx, x, x->ne[0], x->ne[1], 1, x->ne[2] * x->ne[3]);
        ggml_tensor* inputs[] = {frames, w, b};
        const SDVAEFrameNormParams params{num_groups, eps};
        sd_ggml_register_extensions(runner_ctx->backend);
        auto* fused = ggml_ext_op_create(ctx, sd_ggml_vae_frame_norm_op(), inputs, 3, &params);
        if (fused && ggml_backend_supports_op(runner_ctx->backend, fused))
            return ggml_reshape(ctx, fused, x);
    }
#endif
    if (ggml_n_dims(x) >= 3 && w != nullptr && b != nullptr) {
        w = ggml_reshape_4d(ctx, w, 1, 1, w->ne[0], 1);
        b = ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1);
    }

    x = ggml_group_norm(ctx, x, num_groups, eps);
    if (w != nullptr && b != nullptr) {
        x = ggml_mul_inplace(ctx, x, w);
        x = ggml_add_inplace(ctx, x, b);
    }
    return silu ? ggml_silu_inplace(ctx, x) : x;
}

ggml_tensor* ggml_ext_timestep_embedding(GGMLRunnerContext* runner_ctx,
                                         ggml_tensor* timesteps,
                                         int dim,
                                         int max_period,
                                         float time_factor) {
    auto ctx  = runner_ctx->ggml_ctx;
    timesteps = ggml_ext_scale(runner_ctx, timesteps, time_factor);
    return ggml_timestep_embedding(ctx, timesteps, dim, max_period);
}

ggml_tensor* ggml_ext_vec_concat(GGMLRunnerContext* runner_ctx, std::vector<ggml_tensor*>& tensors, int dim) {
    auto ctx = runner_ctx->ggml_ctx;
    while (tensors.size() > 1) {
        std::vector<ggml_tensor*> next_level;
        for (size_t i = 0; i < tensors.size(); i += 2) {
            if (i + 1 < tensors.size()) {
                next_level.push_back(ggml_concat(ctx, tensors[i], tensors[i + 1], dim));
            } else {
                next_level.push_back(tensors[i]);
            }
        }
        tensors = std::move(next_level);
    }
    return tensors[0];
}

#ifndef SD_USE_UPSTREAM_GGML
#ifdef GGML_USE_HIP
namespace sd_hip::wmma_i8 {
    ggml_tensor* build_ffn(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* down, ggml_tensor*& previous);
}
#endif

ggml_tensor* ggml_ext_mul_mat_i8_tensorwise(GGMLRunnerContext* runner_ctx,
                                            ggml_tensor* w,
                                            ggml_tensor* x,
                                            ggml_tensor* ws,
                                            ggml_tensor* bias,
                                            int group,
                                            ggml_tensor* xs,
                                            ggml_tensor* codebook,
                                            ggml_tensor* relative_scale) {
    auto ctx = runner_ctx->ggml_ctx;
    if (!w || !x || (codebook == nullptr) != (relative_scale == nullptr))
        return nullptr;
    const auto* logical = x;
    if (x->type == GGML_TYPE_I8 && !xs) {
        int packed_group;
        if (!sd_ggml_convrot_describe(x, &packed_group) || packed_group != group)
            return nullptr;
        logical = x->src[0];
    }
    SDI8Attributes attr    = {{logical->ne[1], logical->ne[2], logical->ne[3]}, group, logical != x ? SD_I8_PACKED : 0};
    ggml_tensor* inputs[7] = {w, x};
    int count              = 2;
    if (xs) {
        attr.flags |= SD_I8_INPUT_SCALE;
        inputs[count++] = xs;
    }
    if (ws) {
        attr.flags |= SD_I8_WEIGHT_SCALE;
        inputs[count++] = ws;
    }
    if (bias) {
        attr.flags |= SD_I8_BIAS;
        inputs[count++] = bias;
    }
    if (codebook) {
        attr.flags |= SD_I8_WEIGHT_W4;
        inputs[count++] = codebook;
        inputs[count++] = relative_scale;
    }
    auto* result = ggml_ext_op_create(ctx, sd_ggml_i8_op(), inputs, count, &attr);
#ifdef GGML_USE_HIP
    if (result && logical->op == GGML_OP_GLU && logical != x && runner_ctx->backend) {
        sd_ggml_register_extensions(runner_ctx->backend);
        result = sd_hip::wmma_i8::build_ffn(ctx, runner_ctx->backend, result, runner_ctx->last_i8_ffn);
    }
#endif
    return result;
}

ggml_tensor* ggml_ext_quantize_i8_convrot(GGMLRunnerContext* runner_ctx, ggml_tensor* x, int group) {
    auto ctx       = runner_ctx->ggml_ctx;
    const auto key = std::make_pair(x, group);
    auto cached    = runner_ctx->int8_convrot_cache.find(key);
    if (cached != runner_ctx->int8_convrot_cache.end()) {
        return cached->second;
    }
    int32_t attr = group;
    auto result  = ggml_ext_op_create(ctx, sd_ggml_convrot_op(), &x, 1, &attr);
    if (result) {
        runner_ctx->int8_convrot_cache.emplace(key, result);
    }
    return result;
}

ggml_tensor* ggml_ext_sage_attn(GGMLRunnerContext* runner_ctx,
                                ggml_tensor* q,
                                ggml_tensor* k,
                                ggml_tensor* v,
                                float scale,
                                ggml_sage_attn_mode mode,
                                ggml_tensor* mask,
                                ggml_tensor* mask_classes,
                                float v_scale) {
    auto ctx                           = runner_ctx->ggml_ctx;
    ggml_tensor* inputs[]              = {q, k, v, mask, mask_classes};
    const SDSageAttentionParams params = {scale, mode, v_scale};
    return ggml_ext_op_create(ctx, sd_ggml_sage_attn_op(), inputs, mask ? 5 : 3, &params);
}

ggml_tensor* ggml_ext_sage_mask_class(GGMLRunnerContext* runner_ctx, ggml_tensor* mask, int32_t block_rows) {
    ggml_tensor* inputs[]              = {mask};
    const SDSageMaskClassParams params = {block_rows};
    return ggml_ext_op_create(runner_ctx->ggml_ctx, sd_ggml_sage_mask_class_op(), inputs, 1, &params);
}

ggml_tensor* ggml_ext_sol_attn(GGMLRunnerContext* runner_ctx,
                               ggml_tensor* q,
                               ggml_tensor* k,
                               ggml_tensor* v,
                               float scale,
                               float tau,
                               int64_t exact_prefix) {
    auto ctx                          = runner_ctx->ggml_ctx;
    ggml_tensor* inputs[]             = {q, k, v};
    const SDSolAttentionParams params = {scale, tau, exact_prefix};
    return ggml_ext_op_create(ctx, sd_ggml_sol_attn_op(), inputs, 3, &params);
}

ggml_tensor* ggml_ext_window_attn(GGMLRunnerContext* runner_ctx,
                                  ggml_tensor* q,
                                  ggml_tensor* k,
                                  ggml_tensor* v,
                                  const SDWindowAttentionParams& params) {
    auto ctx              = runner_ctx->ggml_ctx;
    auto backend          = runner_ctx->backend;
    ggml_tensor* inputs[] = {q, k, v};
    ggml_ext_tensor_desc out;
    if (!backend || !sd_ggml_window_attn_infer(inputs, 3, &params, &out))
        return nullptr;
    sd_ggml_register_extensions(backend);
    auto result = ggml_ext_op_create(ctx, sd_ggml_window_attn_op(), inputs, 3, &params);
    return ggml_backend_supports_op(backend, result) ? result : nullptr;
}

#endif

ggml_tensor* ggml_ext_rope_apply(GGMLRunnerContext* runner_ctx,
                                 ggml_tensor* x,
                                 ggml_tensor* pe,
                                 bool rope_interleaved) {
    auto ctx              = runner_ctx->ggml_ctx;
    const int64_t rot_dim = pe->ne[2] * 2;
    GGML_ASSERT(rot_dim > 0 && rot_dim <= x->ne[0]);
#ifndef SD_USE_UPSTREAM_GGML
    auto backend = runner_ctx->backend;
    if (backend != nullptr && x->type == GGML_TYPE_F32 && pe->type == GGML_TYPE_F32 &&
        x->ne[0] % 2 == 0 && pe->ne[0] == 2 && pe->ne[1] == 2 &&
        pe->ne[2] <= x->ne[0] / 2 && pe->ne[3] == x->ne[2]) {
        sd_ggml_register_extensions(backend);
        ggml_tensor* inputs[] = {x, pe};
        int32_t interleaved   = rope_interleaved ? 1 : 0;
        auto out              = ggml_ext_op_create(ctx, sd_ggml_rope_op(), inputs, 2, &interleaved);
        if (out && ggml_backend_supports_op(backend, out)) {
            return out;
        }
    }
#endif
    if (rot_dim < x->ne[0]) {
        auto rotated = ggml_ext_rope_apply(runner_ctx, ggml_ext_slice(runner_ctx, x, 0, 0, rot_dim), pe, rope_interleaved);
        auto tail    = ggml_ext_slice(runner_ctx, x, 0, rot_dim, x->ne[0]);
        tail         = ggml_cont(ctx, ggml_permute(ctx, tail, 0, 2, 1, 3));
        tail         = ggml_reshape_3d(ctx, tail, tail->ne[0], tail->ne[1], tail->ne[2] * tail->ne[3]);
        return ggml_concat(ctx, rotated, tail, 0);
    }
    // x: [N, L, n_head, d_head]
    // pe: [L, d_head/2, 2, 2], [[cos, -sin], [sin, cos]]
    int64_t d_head = x->ne[0];
    int64_t n_head = x->ne[1];
    int64_t L      = x->ne[2];
    int64_t N      = x->ne[3];
    x              = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));  // [N, n_head, L, d_head]
    if (rope_interleaved) {
        x = ggml_reshape_4d(ctx, x, 2, d_head / 2, L, n_head * N);  // [N * n_head, L, d_head/2, 2]
        x = ggml_cont(ctx, ggml_permute(ctx, x, 3, 0, 1, 2));       // [2, N * n_head, L, d_head/2]
    } else {
        auto x_0 = ggml_view_3d(ctx, x, d_head / 2, L, n_head * N, x->nb[1], x->nb[2], 0);
        auto x_1 = ggml_view_3d(ctx, x, d_head / 2, L, n_head * N, x->nb[1], x->nb[2], (d_head / 2) * x->nb[0]);

        auto pe_2 = ggml_cont(ctx, ggml_permute(ctx, pe, 2, 3, 0, 1));
        auto cos  = ggml_view_2d(ctx, pe_2, d_head / 2, L, pe_2->nb[1], 0);
        auto sin  = ggml_view_2d(ctx, pe_2, d_head / 2, L, pe_2->nb[1], pe_2->nb[3]);

        auto part_0 = ggml_sub(ctx, ggml_mul(ctx, x_0, cos), ggml_mul(ctx, x_1, sin));
        auto part_1 = ggml_add(ctx, ggml_mul(ctx, x_0, sin), ggml_mul(ctx, x_1, cos));
        return ggml_concat(ctx, part_0, part_1, 0);
    }

    int64_t offset = x->nb[2] * x->ne[2];
    auto x_0       = ggml_view_3d(ctx, x, x->ne[0], x->ne[1], x->ne[2], x->nb[1], x->nb[2], offset * 0);  // [N * n_head, L, d_head/2]
    auto x_1       = ggml_view_3d(ctx, x, x->ne[0], x->ne[1], x->ne[2], x->nb[1], x->nb[2], offset * 1);  // [N * n_head, L, d_head/2]
    x_0            = ggml_reshape_4d(ctx, x_0, 1, x_0->ne[0], x_0->ne[1], x_0->ne[2]);                    // [N * n_head, L, d_head/2, 1]
    x_1            = ggml_reshape_4d(ctx, x_1, 1, x_1->ne[0], x_1->ne[1], x_1->ne[2]);                    // [N * n_head, L, d_head/2, 1]
    auto temp_x    = ggml_new_tensor_4d(ctx, x_0->type, 2, x_0->ne[1], x_0->ne[2], x_0->ne[3]);
    x_0            = ggml_repeat(ctx, x_0, temp_x);  // [N * n_head, L, d_head/2, 2]
    x_1            = ggml_repeat(ctx, x_1, temp_x);  // [N * n_head, L, d_head/2, 2]

    pe        = ggml_cont(ctx, ggml_permute(ctx, pe, 3, 0, 1, 2));  // [2, L, d_head/2, 2]
    offset    = pe->nb[2] * pe->ne[2];
    auto pe_0 = ggml_view_3d(ctx, pe, pe->ne[0], pe->ne[1], pe->ne[2], pe->nb[1], pe->nb[2], offset * 0);  // [L, d_head/2, 2]
    auto pe_1 = ggml_view_3d(ctx, pe, pe->ne[0], pe->ne[1], pe->ne[2], pe->nb[1], pe->nb[2], offset * 1);  // [L, d_head/2, 2]

    auto x_out = ggml_add_inplace(ctx, ggml_mul(ctx, x_0, pe_0), ggml_mul(ctx, x_1, pe_1));  // [N * n_head, L, d_head/2, 2]
    x_out      = ggml_reshape_3d(ctx, x_out, d_head, L, n_head * N);                         // [N*n_head, L, d_head]
    return x_out;
}

ggml_tensor* ggml_ext_repeat_4d(GGMLRunnerContext* runner_ctx,
                                ggml_tensor* x,
                                int64_t ne0,
                                int64_t ne1,
                                int64_t ne2,
                                int64_t ne3) {
    auto ctx = runner_ctx->ggml_ctx;
    if ((x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) && sd_backend_is(runner_ctx->backend, "Vulkan")) {
        auto repeated = ggml_repeat_4d(ctx, ggml_cast(ctx, x, GGML_TYPE_F32), ne0, ne1, ne2, ne3);
        return ggml_cast(ctx, repeated, x->type);
    }
    return ggml_repeat_4d(ctx, x, ne0, ne1, ne2, ne3);
}

ggml_tensor* ggml_ext_repeat(GGMLRunnerContext* runner_ctx, ggml_tensor* x, ggml_tensor* shape) {
    return ggml_ext_repeat_4d(runner_ctx, x, shape->ne[0], shape->ne[1], shape->ne[2], shape->ne[3]);
}

bool ggml_ext_force_prec_f32(GGMLRunnerContext* runner_ctx,
                             bool requested,
                             uint32_t flags) {
    return requested ||
           ((flags & GGML_PRECISION_F32_VULKAN) != 0 && sd_backend_is(runner_ctx->backend, "Vulkan")) ||
           ((flags & GGML_PRECISION_F32_ROCM) != 0 && sd_backend_is(runner_ctx->backend, "ROCm"));
}

static void ggml_ext_get_rows_i8(ggml_tensor* dst, int ith, int nth, void* userdata) {
    const int group_size      = static_cast<int>(reinterpret_cast<intptr_t>(userdata));
    const auto* weight        = dst->src[0];
    const auto* input_ids     = static_cast<const int32_t*>(dst->src[1]->data);
    const auto* scales        = static_cast<const float*>(dst->src[2]->data);
    const bool scalar_scale   = ggml_nelements(dst->src[2]) == 1;
    const float normalization = group_size > 0 ? 1.f / std::sqrt(static_cast<float>(group_size)) : 1.f;
    for (int64_t row = ith; row < dst->ne[1]; row += nth) {
        const int32_t token = input_ids[row];
        GGML_ASSERT(token >= 0 && token < weight->ne[1]);
        const auto* src   = reinterpret_cast<const int8_t*>(static_cast<const char*>(weight->data) + token * weight->nb[1]);
        auto* out         = reinterpret_cast<float*>(static_cast<char*>(dst->data) + row * dst->nb[1]);
        const float scale = scales[scalar_scale ? 0 : token] * normalization;
        for (int64_t i = 0; i < weight->ne[0]; ++i) {
            out[i] = static_cast<float>(src[i]) * scale;
        }
        // The regular Hadamard rotation is symmetric and its own inverse.
        for (int stride = 1; stride < group_size; stride *= 4) {
            for (int64_t base = 0; base < weight->ne[0]; base += 4 * stride) {
                for (int j = 0; j < stride; ++j) {
                    float* values      = out + base + j;
                    const float a      = values[0];
                    const float b      = values[stride];
                    const float c      = values[2 * stride];
                    const float d      = values[3 * stride];
                    values[0]          = a + b + c - d;
                    values[stride]     = a + b - c + d;
                    values[2 * stride] = a - b + c + d;
                    values[3 * stride] = -a + b + c + d;
                }
            }
        }
    }
}

ggml_tensor* ggml_ext_embedding(GGMLRunnerContext* runner_ctx,
                                ggml_tensor* weight,
                                ggml_tensor* input_ids,
                                ggml_tensor* weight_scale,
                                int group_size) {
    // input_ids: [N, n_token]

    // There are issues with ggml batch inference, so we are expanding it here first.
    // TODO: fix ggml batch inference
    int64_t n = input_ids->ne[1];
    input_ids = ggml_reshape_1d(runner_ctx->ggml_ctx, input_ids, input_ids->ne[0] * input_ids->ne[1]);

    ggml_tensor* embedding;
    if (weight->type == GGML_TYPE_I8) {
        GGML_ASSERT(input_ids->type == GGML_TYPE_I32);
        ggml_tensor* args[] = {weight, input_ids, weight_scale};
        embedding           = ggml_custom_4d(runner_ctx->ggml_ctx, GGML_TYPE_F32, weight->ne[0], input_ids->ne[0], 1, 1,
                                             args, 3, ggml_ext_get_rows_i8, GGML_N_TASKS_MAX, reinterpret_cast<void*>(static_cast<intptr_t>(group_size)));
    } else {
        input_ids = ggml_reshape_3d(runner_ctx->ggml_ctx, input_ids, input_ids->ne[0], 1, input_ids->ne[1]);
        embedding = ggml_get_rows(runner_ctx->ggml_ctx, weight, input_ids);
    }
    embedding = ggml_reshape_3d(runner_ctx->ggml_ctx, embedding, embedding->ne[0], embedding->ne[1] / n, n);

    // [N, n_token, weight->ne[0]]
    return embedding;
}

ggml_tensor* ggml_ext_prepare_linear_weight(GGMLRunnerContext* runner_ctx,
                                            ggml_tensor* w,
                                            ggml_tensor* x,
                                            bool force_prec_f32) {
#ifndef SD_USE_UPSTREAM_GGML
    if (w->type == GGML_TYPE_F8_E4M3 || w->type == GGML_TYPE_F8_E5M2) {
        bool supports_fp8_matmul = false;
        if (runner_ctx->backend != nullptr) {
            ggml_tensor* fp8_matmul = ggml_mul_mat(runner_ctx->ggml_ctx, w, x);
            if (force_prec_f32) {
                ggml_prec_set_acc(fp8_matmul, GGML_PREC_F32);
            }
            supports_fp8_matmul = ggml_backend_supports_op(runner_ctx->backend, fp8_matmul) && !sd_backend_is_cpu(runner_ctx->backend);
        }
        if (!supports_fp8_matmul) {
            w = ggml_cast(runner_ctx->ggml_ctx, w, GGML_TYPE_BF16);
        }
    }
#endif
    return w;
}

ggml_tensor* ggml_ext_prepare_i8_input(GGMLRunnerContext* runner_ctx, ggml_tensor* x) {
    if (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_I8) {
        x = ggml_ext_cast_f32(runner_ctx, x);
    }
    return ggml_ext_cont(runner_ctx, x);
}

#ifndef SD_USE_UPSTREAM_GGML
ggml_tensor* ggml_ext_linear_w4_convrot(GGMLRunnerContext* runner_ctx,
                                        ggml_tensor* x,
                                        ggml_tensor* w,
                                        ggml_tensor* ws,
                                        ggml_tensor* bias,
                                        int group,
                                        float scale,
                                        ggml_tensor* codebook,
                                        ggml_tensor* s_rel) {
    auto ctx = runner_ctx->ggml_ctx;
    x        = ggml_ext_prepare_i8_input(runner_ctx, x);
    if (scale != 1.f) {
        x = ggml_ext_scale(runner_ctx, x, scale);
    }
    group = group ? group : 1;
    if (x->type == GGML_TYPE_F32) {
        x = ggml_ext_quantize_i8_convrot(runner_ctx, x, group);
    }
    int packed_group;
    GGML_ASSERT(sd_ggml_convrot_describe(x, &packed_group) && packed_group == group);
    ggml_tensor* fused_bias = scale == 1.f ? bias : nullptr;
    ggml_tensor* out;
    if (codebook) {
        out = ggml_ext_mul_mat_i8_tensorwise(runner_ctx, w, x, ws, fused_bias, group, nullptr, codebook, s_rel);
    } else {
        const auto* logical   = x->src[0];
        SDW4Attributes attr   = {{logical->ne[1], logical->ne[2], logical->ne[3]}, fused_bias ? 1 : 0};
        ggml_tensor* inputs[] = {w, x, ws, fused_bias};
        out                   = ggml_ext_op_create(ctx, sd_ggml_w4_op(), inputs, fused_bias ? 4 : 3, &attr);
    }
    GGML_ASSERT(out);
    if (scale != 1.f) {
        out = ggml_ext_scale(runner_ctx, out, 1.f / scale);
        if (bias) {
            out = ggml_add_inplace(ctx, out, bias);
        }
    }
    return out;
}
#endif

ggml_tensor* ggml_ext_conv_2d_grouped(GGMLRunnerContext* runner_ctx,
                                      ggml_tensor* x,
                                      ggml_tensor* w,
                                      ggml_tensor* b,
                                      int groups,
                                      int s0,
                                      int s1,
                                      int p0,
                                      int p1,
                                      int d0,
                                      int d1,
                                      bool direct,
                                      bool circular_x,
                                      bool circular_y,
                                      float scale) {
    auto ctx = runner_ctx->ggml_ctx;
    GGML_ASSERT(groups > 0 && x->ne[2] % groups == 0 && w->ne[3] % groups == 0);
    if (groups == 1) {
        return ggml_ext_conv_2d(runner_ctx, x, w, b,
                                s0, s1, p0, p1, d0, d1,
                                direct, circular_x, circular_y, scale);
    }
    if (groups == x->ne[2] && groups == w->ne[3]) {
        auto out = direct ? ggml_conv_2d_dw_direct(ctx, w, x, s0, s1, p0, p1, d0, d1)
                          : ggml_conv_2d_dw(ctx, w, x, s0, s1, p0, p1, d0, d1);
        if (b) {
            out = ggml_add_inplace(ctx, out, ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
        }
        return out;
    }
    const int64_t ic_g = x->ne[2] / groups, oc_g = w->ne[3] / groups;
    std::vector<ggml_tensor*> outputs;
    for (int i = 0; i < groups; ++i) {
        auto xi = ggml_view_4d(ctx, x, x->ne[0], x->ne[1], ic_g, x->ne[3], x->nb[1], x->nb[2], x->nb[3], i * ic_g * x->nb[2]);
        auto wi = ggml_view_4d(ctx, w, w->ne[0], w->ne[1], w->ne[2], oc_g, w->nb[1], w->nb[2], w->nb[3], i * oc_g * w->nb[3]);
        auto bi = b ? ggml_view_1d(ctx, b, oc_g, i * oc_g * b->nb[0]) : nullptr;
        outputs.push_back(ggml_ext_conv_2d(runner_ctx, xi, wi, bi,
                                           s0, s1, p0, p1, d0, d1,
                                           direct, circular_x, circular_y, scale));
    }
    return ggml_ext_vec_concat(runner_ctx, outputs, 2);
}

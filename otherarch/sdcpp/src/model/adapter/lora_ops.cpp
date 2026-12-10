#include "model/adapter/lora_ops.h"

#include <cmath>

#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/ggml_runner.h"
#include "core/util.h"

ggml_tensor* build_lora_int8_merge(ggml_context* ctx, ggml_tensor* weight, const LoraInt8Weight& layout, ggml_tensor* diff, const std::string& weight_name, uint32_t adapter_index) {
#ifndef SD_USE_UPSTREAM_GGML
    // A merge can be retried in smaller batches or on another device.
    uint32_t seed = 2166136261u ^ adapter_index;
    for (unsigned char c : weight_name)
        seed = (seed ^ c) * 16777619u;
    const SDI8LoRAMergeAttributes attr = {layout.convrot_group, seed};
    ggml_tensor* inputs[]              = {weight, layout.scale, diff};
    return ggml_ext_op_create(ctx, sd_ggml_i8_lora_merge_op(), inputs, 3, &attr);
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(weight);
    GGML_UNUSED(layout);
    GGML_UNUSED(diff);
    GGML_UNUSED(weight_name);
    GGML_UNUSED(adapter_index);
    return nullptr;
#endif
}

#ifndef SD_USE_UPSTREAM_GGML
static ggml_tensor* lora_storage_view(ggml_context* ctx, ggml_tensor* tensor, size_t bytes, size_t offset, ggml_type type) {
    // Reinterpret the range as integers so CPY preserves weight and scale bits.
    const size_t stride = ggml_type_size(type);
    auto* view          = ggml_view_1d(ctx, tensor, bytes / ggml_type_size(tensor->type), offset);
    view->type          = type;
    view->ne[0]         = bytes / stride;
    view->nb[0]         = stride;
    view->nb[1] = view->nb[2] = view->nb[3] = bytes;
    return view;
}

static void copy_packed_lora_result(ggml_tensor* target, ggml_tensor* packed, size_t offset) {
    ggml_tensor view = *target;
    view.view_src    = packed;
    view.view_offs   = offset;
    view.buffer      = packed->buffer;
    view.data        = static_cast<char*>(packed->data) + offset;
    view.extra       = packed->extra;
    ggml_backend_tensor_copy(&view, target);
}

static uint32_t lora_int8_merge_flags(const ggml_tensor* status) {
    uint32_t flags;
    ggml_backend_tensor_get(status, &flags, 0, sizeof(flags));
    return flags;
}

static bool lora_int8_merge_valid(const ggml_tensor* weight, uint32_t flags) {
    if (flags & SD_I8_LORA_NONFINITE) {
        LOG_ERROR("non-finite INT8 LoRA merge for '%s'", ggml_get_name(weight));
        return false;
    }
    return true;
}
#endif

ggml_tensor* append_lora_int8_writeback(ggml_context* ctx, ggml_cgraph* graph, ggml_backend_t backend, ggml_tensor* weight, const LoraInt8Weight& layout, ggml_tensor* packed) {
#ifndef SD_USE_UPSTREAM_GGML
    SDI8LoRAMerge op;
    if (!sd_ggml_i8_lora_merge_describe(packed, &op))
        return nullptr;
    auto copy = [&](ggml_tensor* target, size_t offset) {
        const auto bytes = ggml_nbytes(target);
        const auto type  = bytes % sizeof(uint32_t) == 0 && offset % sizeof(uint32_t) == 0 &&
                                   target->view_offs % sizeof(uint32_t) == 0 && uintptr_t(target->data) % sizeof(uint32_t) == 0
                               ? GGML_TYPE_I32
                               : GGML_TYPE_I8;
        return ggml_cpy(ctx, lora_storage_view(ctx, packed, bytes, offset, type),
                        lora_storage_view(ctx, target, bytes, 0, type));
    };
    auto* status  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    auto* weights = copy(weight, op.weight_offset());
    auto* scales  = copy(layout.scale, op.scale_offset());
    auto* flags   = ggml_cpy(ctx, lora_storage_view(ctx, packed, sizeof(uint32_t), 0, GGML_TYPE_I32), status);
    if (!ggml_backend_supports_op(backend, weights) || !ggml_backend_supports_op(backend, scales) ||
        !ggml_backend_supports_op(backend, flags))
        return nullptr;

    ggml_set_output(status);
    ggml_build_forward_expand(graph, flags);
    ggml_build_forward_expand(graph, scales);
    ggml_build_forward_expand(graph, weights);
    return status;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(graph);
    GGML_UNUSED(backend);
    GGML_UNUSED(weight);
    GGML_UNUSED(layout);
    GGML_UNUSED(packed);
    return nullptr;
#endif
}

bool check_lora_int8_merge(const ggml_tensor* weight, const ggml_tensor* status) {
#ifndef SD_USE_UPSTREAM_GGML
    return lora_int8_merge_valid(weight, lora_int8_merge_flags(status));
#else
    GGML_UNUSED(weight);
    GGML_UNUSED(status);
    return false;
#endif
}

bool commit_lora_int8_merge(ggml_tensor* weight, const LoraInt8Weight& layout, ggml_tensor* packed) {
#ifndef SD_USE_UPSTREAM_GGML
    SDI8LoRAMerge op;
    if (!sd_ggml_i8_lora_merge_describe(packed, &op))
        return false;
    const auto flags = lora_int8_merge_flags(packed);
    if (!lora_int8_merge_valid(weight, flags))
        return false;
    if (flags & SD_I8_LORA_CHANGED) {
        copy_packed_lora_result(weight, packed, op.weight_offset());
        copy_packed_lora_result(layout.scale, packed, op.scale_offset());
    }
    return true;
#else
    GGML_UNUSED(weight);
    GGML_UNUSED(layout);
    GGML_UNUSED(packed);
    return false;
#endif
}

ggml_tensor* ggml_ext_mul_n_mode(GGMLRunnerContext* runner_ctx, ggml_tensor* a, ggml_tensor* b, int mode) {
    auto ctx = runner_ctx->ggml_ctx;
    // reshape A
    // swap 0th and nth axis
    a           = ggml_cont(ctx, ggml_permute(ctx, a, mode, mode != 1 ? 1 : 0, mode != 2 ? 2 : 0, mode != 3 ? 3 : 0));
    int64_t ne1 = a->ne[1];
    int64_t ne2 = a->ne[2];
    int64_t ne3 = a->ne[3];
    // make 2D
    a = ggml_cont(ctx, ggml_reshape_2d(ctx, a, a->ne[0], (ne3 * ne2 * ne1)));

    ggml_tensor* result = ggml_cont(ctx, ggml_transpose(ctx, ggml_mul_mat(ctx, a, b)));

    // reshape output (same shape as a after permutation except first dim)
    result = ggml_reshape_4d(ctx, result, result->ne[0], ne1, ne2, ne3);
    // swap back 0th and nth axis
    result = ggml_permute(ctx, result, mode, mode != 1 ? 1 : 0, mode != 2 ? 2 : 0, mode != 3 ? 3 : 0);
    return result;
}

ggml_tensor* ggml_ext_kronecker(GGMLRunnerContext* runner_ctx, ggml_tensor* a, ggml_tensor* b) {
    auto ctx = runner_ctx->ggml_ctx;
    return ggml_mul(ctx,
                    ggml_interpolate(ctx,
                                     a,
                                     a->ne[0] * b->ne[0],
                                     a->ne[1] * b->ne[1],
                                     a->ne[2] * b->ne[2],
                                     a->ne[3] * b->ne[3],
                                     GGML_SCALE_MODE_NEAREST),
                    b);
}

ggml_tensor* ggml_ext_merge_lora(GGMLRunnerContext* runner_ctx,
                                 ggml_tensor* lora_down,
                                 ggml_tensor* lora_up,
                                 ggml_tensor* lora_mid) {
    auto ctx = runner_ctx->ggml_ctx;
    ggml_tensor* updown;
    // flat lora tensors to multiply it
    // ggml_n_dims drops the output dimension when a linear layer has one output.
    int lora_up_n_dims    = ggml_n_dims(lora_up);
    int64_t lora_up_rows  = lora_up_n_dims == 1 ? 1 : lora_up->ne[lora_up_n_dims - 1];
    lora_up               = ggml_reshape_2d(ctx, lora_up, ggml_nelements(lora_up) / lora_up_rows, lora_up_rows);
    auto lora_down_n_dims = ggml_n_dims(lora_down);
    // assume n_dims should always be a multiple of 2 (otherwise rank 1 doesn't work)
    lora_down_n_dims       = (lora_down_n_dims + lora_down_n_dims % 2);
    int64_t lora_down_rows = lora_down->ne[lora_down_n_dims - 1];
    lora_down              = ggml_reshape_2d(ctx, lora_down, ggml_nelements(lora_down) / lora_down_rows, lora_down_rows);

    // ggml_mul_mat requires tensor b transposed
    lora_down = ggml_cont(ctx, ggml_transpose(ctx, lora_down));
    if (lora_mid == nullptr) {
        updown = ggml_mul_mat(ctx, lora_up, lora_down);
        updown = ggml_cont(ctx, ggml_transpose(ctx, updown));
    } else {
        // undoing tucker decomposition for conv layers.
        // lora_mid  has shape (3,    3,   Rank, Rank)
        // lora_down has shape (Rank, In,  1,    1)
        // lora_up   has shape (Rank, Out, 1,    1)
        // conv layer shape is (3,    3,   Out,  In)
        updown = ggml_ext_mul_n_mode(runner_ctx, ggml_ext_mul_n_mode(runner_ctx, lora_mid, lora_down, 3), lora_up, 2);
        updown = ggml_cont(ctx, updown);
    }
    return updown;
}

ggml_tensor* ggml_ext_lokr_forward(GGMLRunnerContext* runner_ctx,
                                   ggml_tensor* h,    // Input: [q, ...] or [W, H, q, batch]
                                   ggml_tensor* w1,   // Outer C (Full rank)
                                   ggml_tensor* w1a,  // Outer A (Low rank part 1)
                                   ggml_tensor* w1b,  // Outer B (Low rank part 2)
                                   ggml_tensor* w2,   // Inner BA (Full rank)
                                   ggml_tensor* w2a,  // Inner A (Low rank part 1)
                                   ggml_tensor* w2b,  // Inner B (Low rank part 2)
                                   bool is_conv,
                                   WeightAdapter::ForwardParams::conv2d_params_t conv_params,
                                   float scale) {
    auto ctx     = runner_ctx->ggml_ctx;
    auto backend = runner_ctx->backend;
    GGML_ASSERT((w1 != nullptr || (w1a != nullptr && w1b != nullptr)));
    GGML_ASSERT((w2 != nullptr || (w2a != nullptr && w2b != nullptr)));

    int uq = (w1 != nullptr) ? (int)w1->ne[0] : (int)w1a->ne[0];
    int up = (w1 != nullptr) ? (int)w1->ne[1] : (int)w1b->ne[1];

    int q_actual = is_conv ? (int)h->ne[2] : (int)h->ne[0];
    int vq       = q_actual / uq;

    int vp = (w2 != nullptr) ? (is_conv ? (int)w2->ne[3] : (int)w2->ne[1])
                             : (int)w2a->ne[1];
    GGML_ASSERT(q_actual == (uq * vq) && "Input dimension mismatch for LoKR split");

    ggml_tensor* hb;

    if (!is_conv) {
        int64_t batch          = ggml_nrows(h);
        int64_t merge_batch_uq = batch;
        int64_t merge_batch_vp = batch;

        if (sd_backend_is(backend, "Vulkan")) {
            if (batch > 1) {
                int max_batch    = 65535;
                int max_batch_uq = max_batch / uq;
                merge_batch_uq   = 1;
                for (int i = max_batch_uq; i > 0; i--) {
                    if (batch % i == 0) {
                        merge_batch_uq = i;
                        break;
                    }
                }

                int max_batch_vp = max_batch / vp;
                merge_batch_vp   = 1;
                for (int i = max_batch_vp; i > 0; i--) {
                    if (batch % i == 0) {
                        merge_batch_vp = i;
                        break;
                    }
                }
            }
        }

        if (!ggml_is_contiguous(h)) {
            h = ggml_cont(ctx, h);
        }
        ggml_tensor* h_split = ggml_reshape_3d(ctx, h, vq, uq * merge_batch_uq, batch / merge_batch_uq);
        if (w2 != nullptr) {
            hb = ggml_mul_mat(ctx, w2, h_split);
        } else {
            hb = ggml_mul_mat(ctx, w2b, ggml_mul_mat(ctx, w2a, h_split));
        }

        if (batch > 1) {
            hb = ggml_reshape_3d(ctx, hb, vp, uq, batch);
        }
        ggml_tensor* hb_t = ggml_cont(ctx, ggml_transpose(ctx, hb));
        hb_t              = ggml_reshape_3d(ctx, hb_t, uq, vp * merge_batch_vp, batch / merge_batch_vp);

        ggml_tensor* hc_t;
        if (w1 != nullptr) {
            hc_t = ggml_mul_mat(ctx, w1, hb_t);
        } else {
            hc_t = ggml_mul_mat(ctx, w1b, ggml_mul_mat(ctx, w1a, hb_t));
        }

        if (batch > 1) {
            hc_t = ggml_reshape_3d(ctx, hc_t, up, vp, batch);
        }

        ggml_tensor* hc  = ggml_transpose(ctx, hc_t);
        ggml_tensor* out = ggml_reshape_4d(ctx, ggml_cont(ctx, hc), up * vp, h->ne[1], h->ne[2], h->ne[3]);
        return ggml_ext_scale(runner_ctx, out, scale);
    } else {
        int batch = (int)h->ne[3];
        // 1. Reshape input: [W, H, vq*uq, batch] -> [W, H, vq, uq * batch]
        ggml_tensor* h_split = ggml_reshape_4d(ctx, h, h->ne[0], h->ne[1], vq, uq * batch);

        if (w2 != nullptr) {
            hb = ggml_ext_conv_2d(runner_ctx, h_split, w2, nullptr,
                                  conv_params.s0,
                                  conv_params.s1,
                                  conv_params.p0,
                                  conv_params.p1,
                                  conv_params.d0,
                                  conv_params.d1,
                                  conv_params.direct,
                                  conv_params.circular_x,
                                  conv_params.circular_y,
                                  conv_params.scale);
        } else {
            // swap a and b order for conv lora
            ggml_tensor* a = w2b;
            ggml_tensor* b = w2a;

            // unpack conv2d weights if needed
            if (ggml_n_dims(a) < 4) {
                int k = (int)sqrt(a->ne[0] / h_split->ne[2]);
                GGML_ASSERT(k * k * h_split->ne[2] == a->ne[0]);
                a = ggml_reshape_4d(ctx, a, k, k, a->ne[0] / (k * k), a->ne[1]);
            } else if (a->ne[2] != h_split->ne[2]) {
                int k = (int)sqrt(a->ne[2] / h_split->ne[2]);
                GGML_ASSERT(k * k * h_split->ne[2] == a->ne[2]);
                a = ggml_reshape_4d(ctx, a, a->ne[0] * k, a->ne[1] * k, a->ne[2] / (k * k), a->ne[3]);
            }
            ggml_tensor* ha = ggml_ext_conv_2d(runner_ctx, h_split, a, nullptr,
                                               conv_params.s0,
                                               conv_params.s1,
                                               conv_params.p0,
                                               conv_params.p1,
                                               conv_params.d0,
                                               conv_params.d1,
                                               conv_params.direct,
                                               conv_params.circular_x,
                                               conv_params.circular_y,
                                               conv_params.scale);

            // not supporting lora_mid here
            hb = ggml_ext_conv_2d(runner_ctx, ha,
                                  b,
                                  nullptr,
                                  1,
                                  1,
                                  0,
                                  0,
                                  1,
                                  1,
                                  conv_params.direct,
                                  conv_params.circular_x,
                                  conv_params.circular_y,
                                  conv_params.scale);
        }

        // Current hb shape: [W_out, H_out, vp, uq * batch]
        int w_out = (int)hb->ne[0];
        int h_out = (int)hb->ne[1];

        // ggml_tensor* hb_cat = ggml_reshape_4d(ctx, hb, w_out , h_out , vp * uq, batch);
        // [W_out, H_out, vp * uq,  batch]
        // Now left to compute (W1 kr Id) * hb_cat == (W1 kr W2) cv h

        // merge the uq groups of size vp*w_out*h_out
        ggml_tensor* hb_merged = ggml_reshape_2d(ctx, hb, w_out * h_out * vp, uq * batch);
        ggml_tensor* hc_t;
        ggml_tensor* hb_merged_t = ggml_cont(ctx, ggml_transpose(ctx, hb_merged));
        if (w1 != nullptr) {
            // Would be great to be able to transpose w1 instead to avoid transposing both hb and hc
            hc_t = ggml_mul_mat(ctx, w1, hb_merged_t);
        } else {
            hc_t = ggml_mul_mat(ctx, w1b, ggml_mul_mat(ctx, w1a, hb_merged_t));
        }
        ggml_tensor* hc = ggml_transpose(ctx, hc_t);
        // ungroup
        ggml_tensor* out = ggml_reshape_4d(ctx, ggml_cont(ctx, hc), w_out, h_out, up * vp, batch);
        return ggml_ext_scale(runner_ctx, out, scale);
    }
}

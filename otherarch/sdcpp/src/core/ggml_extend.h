#ifndef __SD_CORE_GGML_EXTEND_H__
#define __SD_CORE_GGML_EXTEND_H__

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

#include "core/ggml_extensions.h"
#include "ggml-backend.h"
#include "ggml.h"

struct GGMLRunnerContext;

// SAGE variants, INT8, SOL, and SPARK use the selected CUDA kernel where supported and flash
// attention for the remaining layers.
enum class SDAttentionType {
    DEFAULT,
    FLASH,
    SAGE,
    INT8,
    SOL,
    SPARK,
    SAGE1,
    SAGE2,
    SAGE2_PLUS_PLUS,
    SAGE3,
};

constexpr uint32_t GGML_PRECISION_F32_VULKAN = 1u << 0;
constexpr uint32_t GGML_PRECISION_F32_ROCM   = 1u << 1;

#define EPS 1e-05f

static_assert(GGML_MAX_NAME >= 160, "GGML_MAX_NAME must be at least 160");

ggml_tensor* ggml_ext_cont(GGMLRunnerContext* runner_ctx, ggml_tensor* x);

// torch like permute
ggml_tensor* ggml_ext_torch_permute(GGMLRunnerContext* runner_ctx,
                                    ggml_tensor* x,
                                    int axis0,
                                    int axis1,
                                    int axis2,
                                    int axis3);

ggml_tensor* ggml_ext_slice(GGMLRunnerContext* runner_ctx,
                            ggml_tensor* x,
                            int dim,
                            int64_t start,
                            int64_t end,
                            bool cont = true);

// Keep a producer and its tile-local consumers together up to their final write.
template <typename Visit>
void ggml_ext_for_each_token_tile(GGMLRunnerContext* ctx, ggml_tensor* input, int64_t begin, int64_t end, int64_t rows, bool contiguous, Visit&& visit) {
    GGML_ASSERT(rows > 0 && begin >= 0 && begin <= end && end <= input->ne[1]);
    for (int64_t start = begin; start < end;) {
        const int64_t stop = start + std::min(rows, end - start);
        visit(ggml_ext_slice(ctx, input, 1, start, stop, contiguous), start, stop);
        start = stop;
    }
}

// example: [N, 3*C, H, W] => ([N, C, H, W], [N, C, H, W], [N, C, H, W])
std::vector<ggml_tensor*> ggml_ext_chunk(GGMLRunnerContext* runner_ctx,
                                         ggml_tensor* x,
                                         int num,
                                         int64_t dim,
                                         bool cont = true);

ggml_tensor* ggml_ext_silu_act(GGMLRunnerContext* runner_ctx, ggml_tensor* x, bool gate_first = true);

// Without gate, hidden contains [hidden, gate] packed along ne[0].
ggml_tensor* ggml_ext_situ(GGMLRunnerContext* runner_ctx, ggml_tensor* hidden, ggml_tensor* gate = nullptr);

ggml_tensor* ggml_ext_scale(GGMLRunnerContext* runner_ctx, ggml_tensor* x, float factor, bool inplace = false);

// scale and optional shift must already be broadcastable to x in ggml layout.
// Computes (x + x * scale) + shift; F32 uses sd.modulate.v1 when supported by ctx->backend.
ggml_tensor* ggml_ext_modulate(GGMLRunnerContext* runner_ctx,
                               ggml_tensor* x,
                               ggml_tensor* shift,
                               ggml_tensor* scale);

ggml_tensor* ggml_ext_gelu(GGMLRunnerContext* runner_ctx, ggml_tensor* x, bool inplace = false);

ggml_tensor* ggml_ext_gelu_quick(GGMLRunnerContext* runner_ctx, ggml_tensor* x, bool inplace = false);

ggml_tensor* ggml_ext_linear(GGMLRunnerContext* runner_ctx,
                             ggml_tensor* x,
                             ggml_tensor* w,
                             ggml_tensor* b,
                             bool force_prec_f32 = false,
                             float scale         = 1.f);

ggml_tensor* ggml_ext_linear_i8_tensorwise(GGMLRunnerContext* runner_ctx,
                                           ggml_tensor* x,
                                           ggml_tensor* w,
                                           ggml_tensor* weight_scale,
                                           ggml_tensor* b,
                                           int convrot_group_size,
                                           float scale = 1.f);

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
                              bool circular_x = false,
                              bool circular_y = false);

ggml_tensor* ggml_ext_pad(GGMLRunnerContext* runner_ctx,
                          ggml_tensor* x,
                          int p0,
                          int p1,
                          int p2          = 0,
                          int p3          = 0,
                          bool circular_x = false,
                          bool circular_y = false);

// ggml layout: x [L, IC, N], w [K, IC/groups, OC], b [OC], result [OL, OC, N].
// force_prec_f32 keeps both input patches and weights in F32.
ggml_tensor* ggml_ext_conv_1d(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* x,
                              ggml_tensor* w,
                              ggml_tensor* b,
                              int s0              = 1,
                              int p0              = 0,
                              int d0              = 1,
                              int64_t groups      = 1,
                              bool force_prec_f32 = false);

// w: [OC，IC, KH, KW]
// x: [N, IC, IH, IW]
// b: [OC,]
// result: [N, OC, OH, OW]
ggml_tensor* ggml_ext_conv_2d(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* x,
                              ggml_tensor* w,
                              ggml_tensor* b,
                              int s0          = 1,
                              int s1          = 1,
                              int p0          = 0,
                              int p1          = 0,
                              int d0          = 1,
                              int d1          = 1,
                              bool direct     = false,
                              bool circular_x = false,
                              bool circular_y = false,
                              float scale     = 1.f);

// w: [OC，IC, KD, 1 * 1]
// x: [N, IC, IH, IW]
// b: [OC,]
// result: [N*OC, OD, OH, OW]
ggml_tensor* ggml_ext_conv_3d(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* x,
                              ggml_tensor* w,
                              ggml_tensor* b,
                              int64_t IC,
                              int s0              = 1,
                              int s1              = 1,
                              int s2              = 1,
                              int p0              = 0,
                              int p1              = 0,
                              int p2              = 0,
                              int d0              = 1,
                              int d1              = 1,
                              int d2              = 1,
                              bool force_prec_f32 = false,
                              bool direct         = false,
                              float scale         = 1.f,
                              bool allow_conv2d   = false);

// Constant and cast helpers require the built-in tensors initialized by GGMLRunner.
ggml_tensor* ggml_ext_full(GGMLRunnerContext* runner_ctx,
                           float value,
                           int64_t ne0,
                           int64_t ne1,
                           int64_t ne2,
                           int64_t ne3);

ggml_tensor* ggml_ext_zeros(GGMLRunnerContext* runner_ctx, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);

ggml_tensor* ggml_ext_zeros_like(GGMLRunnerContext* runner_ctx, ggml_tensor* x);

ggml_tensor* ggml_ext_ones(GGMLRunnerContext* runner_ctx, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);

ggml_tensor* ggml_ext_ones_like(GGMLRunnerContext* runner_ctx, ggml_tensor* x);

ggml_tensor* ggml_ext_cast_f32(GGMLRunnerContext* runner_ctx, ggml_tensor* a);

// q: [N, L_q, C(n_head*d_head)] or [N*n_head, L_q, d_head]
// k: [N, L_k, n_kv_head*d_head] or [N*n_kv_head, L_k, d_head]
// v: [N, L_k, n_kv_head*d_head] or [N, L_k, n_kv_head, d_head]
// mask: [N, L_q, L_k]
// return: [N, L_q, C]
ggml_tensor* ggml_ext_attention_ext(GGMLRunnerContext* runner_ctx,
                                    ggml_tensor* q,
                                    ggml_tensor* k,
                                    ggml_tensor* v,
                                    int64_t n_head,
                                    ggml_tensor* mask           = nullptr,
                                    bool skip_reshape           = false,
                                    SDAttentionType attn_type   = SDAttentionType::DEFAULT,
                                    float kv_scale              = 1.0f,
                                    bool* used_flash_attn       = nullptr,
                                    int64_t sparse_exact_prefix = -1);

struct GGMLAttentionTile {
    ggml_tensor* input;  // contiguous rows of inputs[input_index]
    size_t input_index;
    int64_t sequence_offset;
    ggml_tensor* indices;  // token_indices for these rows
};

struct GGMLAttentionKV {
    ggml_tensor* key;
    ggml_tensor* value;
};

// Probe the actual K/V storage and query tile shapes.
bool ggml_ext_supports_tiled_flash_attention(ggml_backend_t backend,
                                             int64_t head_dim,
                                             int64_t heads,
                                             int64_t tokens,
                                             int64_t batch,
                                             const std::vector<int64_t>& tile_lengths);

// Dense self-attention on backends where ggml_ext_supports_tiled_flash_attention holds.
// Input spans are consecutive [features, tokens, batch] tensors. token_indices
// is a vector of consecutive row indices starting at zero. In GGML dimension order, the
// projection callbacks return F32 Q/K as [head_dim, tokens, heads, batch] and V as
// [head_dim, heads, tokens, batch]. The consumer receives [head_dim * heads,
// tokens, batch] and returns its final node to schedule before the next tile.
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
    const std::function<ggml_tensor*(const GGMLAttentionTile&, ggml_tensor*)>& consume_output);

ggml_tensor* ggml_ext_layer_norm(GGMLRunnerContext* runner_ctx,
                                 ggml_tensor* x,
                                 ggml_tensor* w,
                                 ggml_tensor* b,
                                 float eps = EPS);

ggml_tensor* ggml_ext_group_norm(GGMLRunnerContext* runner_ctx,
                                 ggml_tensor* x,
                                 ggml_tensor* w,
                                 ggml_tensor* b,
                                 int num_groups = 32,
                                 float eps      = 1e-6f,
                                 bool silu      = false);

ggml_tensor* ggml_ext_timestep_embedding(GGMLRunnerContext* runner_ctx,
                                         ggml_tensor* timesteps,
                                         int dim,
                                         int max_period    = 10000,
                                         float time_factor = 1.0f);

ggml_tensor* ggml_ext_vec_concat(GGMLRunnerContext* runner_ctx, std::vector<ggml_tensor*>& tensors, int dim);

#ifndef SD_USE_UPSTREAM_GGML
ggml_tensor* ggml_ext_mul_mat_i8_tensorwise(GGMLRunnerContext* runner_ctx,
                                            ggml_tensor* weight,
                                            ggml_tensor* input,
                                            ggml_tensor* weight_scale,
                                            ggml_tensor* bias,
                                            int group_size,
                                            ggml_tensor* input_scale    = nullptr,
                                            ggml_tensor* codebook       = nullptr,
                                            ggml_tensor* relative_scale = nullptr);

ggml_tensor* ggml_ext_quantize_i8_convrot(GGMLRunnerContext* runner_ctx, ggml_tensor* input, int group_size);

inline ggml_sage_attn_mode sd_sage_attn_mode(SDAttentionType type) {
    switch (type) {
        case SDAttentionType::SAGE1:
            return GGML_SAGE_ATTN_1;
        case SDAttentionType::SAGE2:
            return GGML_SAGE_ATTN_2;
        case SDAttentionType::SAGE2_PLUS_PLUS:
            return GGML_SAGE_ATTN_2_PLUS_PLUS;
        case SDAttentionType::SAGE3:
            return GGML_SAGE_ATTN_3;
        case SDAttentionType::INT8:
            return GGML_SAGE_ATTN_INT8;
        default:
            return GGML_SAGE_ATTN_AUTO;
    }
}

// Q/K/V: F32 or F16 [D, tokens, heads, batch] with contiguous rows and any higher strides.
// Output: F32 [D, query heads, query tokens, batch]. CUDA-only inference. The optional
// additive mask is contiguous F16 [key tokens, 1 or query tokens, planes, 1] with its
// ggml_ext_sage_mask_class result; only the INT8 mode accepts it. v_scale scales V before
// FP16 conversion and divides the output.
ggml_tensor* ggml_ext_sage_attn(GGMLRunnerContext* runner_ctx,
                                ggml_tensor* q,
                                ggml_tensor* k,
                                ggml_tensor* v,
                                float scale,
                                ggml_sage_attn_mode mode,
                                ggml_tensor* mask         = nullptr,
                                ggml_tensor* mask_classes = nullptr,
                                float v_scale             = 1.0f);

// Block classes of a sage attention mask for query blocks of block_rows rows.
ggml_tensor* ggml_ext_sage_mask_class(GGMLRunnerContext* runner_ctx, ggml_tensor* mask, int32_t block_rows);

// Noncausal Sol-Attn: F32 Q/K/V [128, tokens, heads, batch] with contiguous rows.
// Output: [128, heads, tokens, batch]. Blocks intersecting the key prefix are evaluated exactly.
ggml_tensor* ggml_ext_sol_attn(GGMLRunnerContext* runner_ctx,
                               ggml_tensor* q,
                               ggml_tensor* k,
                               ggml_tensor* v,
                               float scale,
                               float tau,
                               int64_t exact_prefix);

// Contiguous F32 Q [D*heads, W*H], K/V [D*kv_heads, W*H*planes].
// Returns Q's layout, or nullptr when the backend has no compatible kernel.
ggml_tensor* ggml_ext_window_attn(GGMLRunnerContext* runner_ctx,
                                  ggml_tensor* q,
                                  ggml_tensor* k,
                                  ggml_tensor* v,
                                  const SDWindowAttentionParams& params);
#endif

// x: F32 [head_dim, heads, tokens, batch], pe: F32 [2, 2, rot_dim/2, tokens].
// Returns [head_dim, tokens, heads*batch]; channels beyond rot_dim are unchanged.
ggml_tensor* ggml_ext_rope_apply(GGMLRunnerContext* runner_ctx,
                                 ggml_tensor* x,
                                 ggml_tensor* pe,
                                 bool interleaved = true);

ggml_tensor* ggml_ext_repeat_4d(GGMLRunnerContext* runner_ctx,
                                ggml_tensor* x,
                                int64_t ne0,
                                int64_t ne1,
                                int64_t ne2,
                                int64_t ne3);

ggml_tensor* ggml_ext_repeat(GGMLRunnerContext* runner_ctx, ggml_tensor* x, ggml_tensor* shape);

ggml_tensor* ggml_ext_embedding(GGMLRunnerContext* runner_ctx,
                                ggml_tensor* weight,
                                ggml_tensor* input_ids,
                                ggml_tensor* weight_scale = nullptr,
                                int group_size            = 0);

ggml_tensor* ggml_ext_prepare_linear_weight(GGMLRunnerContext* runner_ctx,
                                            ggml_tensor* w,
                                            ggml_tensor* x,
                                            bool force_prec_f32);

ggml_tensor* ggml_ext_prepare_i8_input(GGMLRunnerContext* runner_ctx, ggml_tensor* x);

bool ggml_ext_force_prec_f32(GGMLRunnerContext* runner_ctx,
                             bool requested,
                             uint32_t flags);

#ifndef SD_USE_UPSTREAM_GGML
ggml_tensor* ggml_ext_linear_w4_convrot(GGMLRunnerContext* runner_ctx,
                                        ggml_tensor* x,
                                        ggml_tensor* w,
                                        ggml_tensor* ws,
                                        ggml_tensor* bias,
                                        int group,
                                        float scale,
                                        ggml_tensor* codebook = nullptr,
                                        ggml_tensor* s_rel    = nullptr);
#endif

ggml_tensor* ggml_ext_conv_2d_grouped(GGMLRunnerContext* runner_ctx,
                                      ggml_tensor* x,
                                      ggml_tensor* w,
                                      ggml_tensor* b,
                                      int groups,
                                      int s0          = 1,
                                      int s1          = 1,
                                      int p0          = 0,
                                      int p1          = 0,
                                      int d0          = 1,
                                      int d1          = 1,
                                      bool direct     = false,
                                      bool circular_x = false,
                                      bool circular_y = false,
                                      float scale     = 1.f);

#endif  // __SD_CORE_GGML_EXTEND_H__

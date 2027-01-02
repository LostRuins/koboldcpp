#ifndef __SD_CORE_GGML_EXTENSIONS_H__
#define __SD_CORE_GGML_EXTENSIONS_H__

#include "ggml-backend.h"

void sd_ggml_register_extensions(ggml_backend_t backend);
void sd_ggml_rotate_convrot(float* values, int64_t width, int group);

struct SDAudioActivation1D {
    static constexpr int ratio = 2;
    static constexpr int taps  = 12;
    static constexpr float eps = 1e-9f;
};

#ifndef SD_USE_UPSTREAM_GGML
#include "ggml-ext.h"

ggml_ext_op_t sd_ggml_modulate_op();

bool sd_ggml_modulate_describe(const ggml_tensor* node);

size_t sd_ggml_modulate_workspace_size(const ggml_tensor* node);

bool sd_ggml_supports_fused_swiglu(ggml_backend_dev_t device, const ggml_tensor* projected);

bool sd_ggml_supports_attention_v_cast(ggml_backend_dev_t device, const ggml_tensor* attention, ggml_tensor* values);

ggml_ext_op_t sd_ggml_gather_cast_op();

ggml_ext_op_t sd_ggml_rope_op();

bool sd_ggml_rope_describe(const ggml_tensor* node);

// Split-half RoPE after non-affine Q/K RMSNorm. [3*D, heads, tokens] -> [D*heads, tokens, 3].
ggml_ext_op_t sd_ggml_qkv_rms_rope_op();

bool sd_ggml_qkv_rms_rope_describe(const ggml_tensor* node);

struct SDVAEPad3DParams {
    int32_t left;
    int32_t right;
    int32_t top;
    int32_t bottom;
    int32_t front;
};

ggml_ext_op_t sd_ggml_vae_pad_3d_op();
bool sd_ggml_vae_pad_3d_describe(const ggml_tensor* node, SDVAEPad3DParams* params);

ggml_ext_op_t sd_ggml_conv3d_replicate_op();
ggml_ext_op_t sd_ggml_norm_pack3d_op();

struct SDVAEFrameNormParams {
    int32_t groups;
    float eps;
};

ggml_ext_op_t sd_ggml_vae_frame_norm_op();
bool sd_ggml_vae_frame_norm_describe(const ggml_tensor* node, SDVAEFrameNormParams* params);

ggml_ext_op_t sd_ggml_swiglu_bias_op();
bool sd_ggml_swiglu_bias_describe(const ggml_tensor* node);

ggml_ext_op_t sd_ggml_audio_activation1d_op();
bool sd_ggml_audio_activation1d_describe(const ggml_tensor* node);

struct SDI8Attributes {
    int64_t shape[3];
    int32_t group_size;
    int32_t flags;
};
enum SDI8Flags { SD_I8_PACKED       = 1,
                 SD_I8_INPUT_SCALE  = 2,
                 SD_I8_WEIGHT_SCALE = 4,
                 SD_I8_BIAS         = 8,
                 SD_I8_WEIGHT_W4    = 16 };

struct SDI8Operation {
    const ggml_tensor* weight;
    const ggml_tensor* input;
    const ggml_tensor* input_scale;
    const ggml_tensor* weight_scale;
    const ggml_tensor* bias;
    int group_size;
    bool packed;
    const ggml_tensor* codebook;
    const ggml_tensor* relative_scale;
    bool w4a4;

    int64_t k() const { return input->ne[0]; }
    size_t decoded_weight_bytes() const { return w4a4 || codebook ? size_t(k()) * weight->ne[1] : 0; }
};

bool sd_ggml_valid_convrot_group(int group);

ggml_ext_op_t sd_ggml_i8_op();
ggml_ext_op_t sd_ggml_requantize_i8_op();

struct SDI8QuantBlock {
    int size;
    size_t bytes;
};

constexpr SDI8QuantBlock sd_ggml_requantize_i8_block(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
            return {32, 18};
        case GGML_TYPE_Q4_1:
            return {32, 20};
        case GGML_TYPE_Q5_0:
            return {32, 22};
        case GGML_TYPE_Q5_1:
            return {32, 24};
        case GGML_TYPE_Q8_0:
            return {32, 34};
        case GGML_TYPE_Q2_K:
            return {256, 84};
        case GGML_TYPE_Q3_K:
            return {256, 110};
        case GGML_TYPE_Q4_K:
            return {256, 144};
        case GGML_TYPE_Q5_K:
            return {256, 176};
        case GGML_TYPE_Q6_K:
            return {256, 210};
        case GGML_TYPE_Q8_K:
            return {256, 292};
        default:
            return {};
    }
}

ggml_ext_op_t sd_ggml_convrot_op();

bool sd_ggml_i8_describe(const ggml_tensor* node, SDI8Operation* operation);

bool sd_ggml_convrot_describe(const ggml_tensor* node, int* group_size);

enum SDI8LoRAMergeFlags : uint32_t {
    SD_I8_LORA_CHANGED   = 1,
    SD_I8_LORA_NONFINITE = 2,
};

struct SDI8LoRARowStats {
    float maximum;
    uint32_t changed;
};

struct SDI8LoRAMergeAttributes {
    int32_t group;
    uint32_t rounding_seed;
};

struct SDI8LoRAMerge {
    const ggml_tensor* weight;
    const ggml_tensor* scale;
    const ggml_tensor* diff;
    SDI8LoRAMergeAttributes attributes;

    bool scalar_scale() const { return ggml_nelements(scale) == 1; }
    size_t scale_offset() const { return sizeof(uint32_t); }
    size_t weight_offset() const { return scale_offset() + ggml_nbytes(scale); }
    size_t workspace_size() const { return ggml_nbytes(diff) + ggml_nrows(weight) * sizeof(SDI8LoRARowStats); }
};

ggml_ext_op_t sd_ggml_i8_lora_merge_op();
bool sd_ggml_i8_lora_merge_describe(const ggml_tensor* node, SDI8LoRAMerge* op);

struct SDW4Attributes {
    int64_t shape[3];
    int32_t has_bias;
};

struct SDW4Operation {
    const ggml_tensor* weight;
    const ggml_tensor* input;
    const ggml_tensor* weight_scale;
    const ggml_tensor* bias;
};

ggml_ext_op_t sd_ggml_w4_op();

bool sd_ggml_w4_describe(const ggml_tensor* node, SDW4Operation* operation);

// AUTO selects the highest supported SageAttention version and never selects all-INT8.
// INT8 is the explicit all-INT8 kernel (INT8 QK^T and u8 x s8 PV).
enum ggml_sage_attn_mode {
    GGML_SAGE_ATTN_AUTO = 0,
    GGML_SAGE_ATTN_2,
    GGML_SAGE_ATTN_2_PLUS_PLUS,
    GGML_SAGE_ATTN_INT8,
    GGML_SAGE_ATTN_1,
    GGML_SAGE_ATTN_3,
};

// scale is the softmax scale. v_scale multiplies V before kernels that need an FP16 copy of
// it and divides their output; quantized kernels are invariant to it.
struct SDSageAttentionParams {
    float scale;
    ggml_sage_attn_mode mode;
    float v_scale;
};

// Inputs: q [D, Lq, Hq, N], k [D, Lk, Hk, N] and v shaped like k, each F32 or F16 with
// contiguous rows and arbitrary higher strides, then optionally an additive F16 mask
// [Lk, 1 or Lq, P, 1] and its sd.sage_mask_class result; query head h of batch b reads mask
// plane (b * Hq + h) % P. Output: F32 [D, Hq, Lq, N].
ggml_ext_op_t sd_ggml_sage_attn_op();

bool sd_ggml_sage_attn_describe(const ggml_tensor* node, SDSageAttentionParams* params);

struct SDSageMaskClassParams {
    int32_t block_rows;
};

// Classifies a contiguous F16 additive mask [Lk, R, P, 1] into I8
// [ceil(Lk / 64), R == 1 ? 1 : ceil(R / block_rows), P, 1] blocks of all-zero, mixed or fully
// masked entries for the INT8 attention kernel.
ggml_ext_op_t sd_ggml_sage_mask_class_op();

// Query rows per classified block that the INT8 attention kernel expects for a mask with
// mask_rows rows: its CTA query count, or 1 for a key-only mask.
int32_t sd_ggml_sage_mask_block_rows(int64_t head_dim, int64_t mask_rows);

bool sd_ggml_sage_mask_class_describe(const ggml_tensor* node, SDSageMaskClassParams* params);

struct SDSolAttentionParams {
    float scale;
    float tau;
    int64_t exact_prefix;
};

struct SDSparkAttentionParams {
    float scale;
    float density;
    int64_t exact_prefix;
};

struct SDWindowAttentionParams {
    int32_t width, height, heads, planes;
    int16_t window_height[4], window_width[4];
    int32_t preserve_boundary;
};

bool sd_ggml_window_attn_infer(ggml_tensor* const* inputs,
                               int count,
                               const void* attributes,
                               ggml_ext_tensor_desc* out);

ggml_ext_op_t sd_ggml_window_attn_op();

bool sd_ggml_window_attn_describe(const ggml_tensor* node, SDWindowAttentionParams* params);

ggml_ext_op_t sd_ggml_sol_attn_op();

bool sd_ggml_sol_attn_describe(const ggml_tensor* node, SDSolAttentionParams* params);

ggml_ext_op_t sd_ggml_spark_attn_op();

bool sd_ggml_spark_attn_describe(const ggml_tensor* node, SDSparkAttentionParams* params);

#endif

#endif

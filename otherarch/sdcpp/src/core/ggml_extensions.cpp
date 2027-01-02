#include "core/ggml_extensions.h"

#include <cmath>

void sd_ggml_rotate_convrot(float* values, int64_t width, int group) {
    if (group <= 1)
        return;
    const float scale = 1.f / std::sqrt(static_cast<float>(group));
    for (int64_t i = 0; i < width; ++i)
        values[i] *= scale;
    for (int stride = 1; stride < group; stride *= 4) {
        for (int64_t base = 0; base < width; base += 4 * stride) {
            for (int j = 0; j < stride; ++j) {
                const int64_t i = base + j;
                const float a = values[i], b = values[i + stride], c = values[i + 2 * stride], d = values[i + 3 * stride];
                values[i]              = a + b + c - d;
                values[i + stride]     = a + b - c + d;
                values[i + 2 * stride] = a - b + c + d;
                values[i + 3 * stride] = -a + b + c + d;
            }
        }
    }
}

#ifndef SD_USE_UPSTREAM_GGML
#include "core/cpu/registration.h"
#include "core/indexed_modulation.h"
#include "core/vae_fusion.h"
#include "ggml-ext.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <mutex>
#include <unordered_set>
#include <utility>

#ifdef SD_BACKEND_EXTENSIONS
#include "sd_backend_extensions.h"
#endif

#ifdef SD_USE_VULKAN
bool sd_ggml_vulkan_cm1_swiglu_supported(ggml_backend_dev_t device, const ggml_tensor* projected);
bool sd_ggml_vulkan_i8_swiglu_supported(ggml_backend_dev_t device, const ggml_tensor* projected);
bool sd_ggml_vulkan_attention_v_cast_supported(ggml_backend_dev_t device, const ggml_tensor* attention, ggml_tensor* values);
#endif

#ifdef SD_USE_HIP
namespace sd_hip {
    bool attention_v_cast_supported(ggml_backend_dev_t device, const ggml_tensor* attention, ggml_tensor* values);
}
#endif

bool sd_ggml_supports_attention_v_cast(ggml_backend_dev_t device, const ggml_tensor* attention, ggml_tensor* values) {
#ifdef SD_USE_HIP
    if (sd_hip::attention_v_cast_supported(device, attention, values))
        return true;
#endif
#ifdef SD_USE_VULKAN
    return sd_ggml_vulkan_attention_v_cast_supported(device, attention, values);
#else
    (void)device;
    (void)attention;
    (void)values;
    return false;
#endif
}

bool sd_ggml_supports_fused_swiglu(ggml_backend_dev_t device, const ggml_tensor* projected) {
#ifdef SD_USE_VULKAN
    return projected && (sd_ggml_vulkan_cm1_swiglu_supported(device, projected) ||
                         sd_ggml_vulkan_i8_swiglu_supported(device, projected));
#else
    (void)device;
    (void)projected;
    return false;
#endif
}

static bool modulate_infer(ggml_tensor* const* inputs, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count != 2 && count != 3) {
        return false;
    }
    const auto* x = inputs[0];
    for (int i = 0; i < count; ++i) {
        const auto* t = inputs[i];
        if (!t || t->type != GGML_TYPE_F32) {
            return false;
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (t->ne[d] <= 0 || x->ne[d] % t->ne[d] != 0 || t->nb[d] % sizeof(float)) {
                return false;
            }
        }
    }
    out->type = GGML_TYPE_F32;
    std::memcpy(out->ne, x->ne, sizeof(out->ne));
    return true;
}

ggml_ext_op_t sd_ggml_modulate_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.modulate.v1", 0, modulate_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

template <bool Residual>
static bool indexed_modulation_infer(ggml_tensor* const* inputs, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count != 4 || !inputs[0] || !inputs[1] || !inputs[2] || !inputs[3])
        return false;
    const auto* x     = inputs[0];
    const auto* table = inputs[1];
    const auto* other = inputs[2];
    const auto* ids   = inputs[3];
    if (x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) || !ggml_is_contiguous(x) || x->ne[1] > INT_MAX ||
        table->type != GGML_TYPE_F32 || !ggml_is_matrix(table) || table->ne[0] != x->ne[0] ||
        table->nb[0] != sizeof(float) || table->nb[1] % sizeof(float) ||
        ids->type != GGML_TYPE_I32 || !ggml_is_vector(ids) || !ggml_is_contiguous(ids) || ids->ne[0] != x->ne[1] ||
        other->type != GGML_TYPE_F32 || !ggml_are_same_shape(other, Residual ? x : table) ||
        (Residual ? !ggml_is_contiguous(other) : (other->nb[0] != sizeof(float) || other->nb[1] != table->nb[1])))
        return false;
    out->type = GGML_TYPE_F32;
    std::memcpy(out->ne, x->ne, sizeof(out->ne));
    return true;
}

ggml_ext_op_t sd_ggml_indexed_modulation_op(bool residual) {
    static const ggml_ext_op_desc mod  = {GGML_EXT_ABI_VERSION, "sd.indexed_modulate.v1", 0, indexed_modulation_infer<false>};
    static const ggml_ext_op_desc gate = {GGML_EXT_ABI_VERSION, "sd.indexed_residual.v1", 0, indexed_modulation_infer<true>};
    static const auto mod_op           = ggml_ext_register_op(&mod);
    static const auto gate_op          = ggml_ext_register_op(&gate);
    GGML_ASSERT(mod_op && gate_op);
    return residual ? gate_op : mod_op;
}

bool sd_ggml_modulate_describe(const ggml_tensor* node) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_modulate_op() || !ggml_is_contiguous(node) || node->src[3]) {
        return false;
    }
    ggml_ext_tensor_desc out;
    return modulate_infer(node->src, node->src[2] ? 3 : 2, nullptr, &out) &&
           node->type == out.type && std::memcmp(node->ne, out.ne, sizeof(out.ne)) == 0;
}

size_t sd_ggml_modulate_workspace_size(const ggml_tensor* node) {
    // Owning custom outputs cannot reuse live input storage. Segment outputs may
    // already be allocated, so reserve scratch only if their ranges can overlap.
    if (!node->data && !node->view_src) {
        return 0;
    }
    if (node->view_src || !node->buffer) {
        return ggml_nbytes(node);
    }
    for (const auto* input : node->src) {
        if (!input) {
            continue;
        }
        const size_t bytes = ggml_nbytes(input);
        size_t offset      = 0;
        while (!input->data && input->view_src) {
            offset += input->view_offs;
            input = input->view_src;
        }
        if (!input->data) {
            continue;
        }
        if (!input->buffer) {
            return ggml_nbytes(node);
        }
        if (node->buffer != input->buffer) {
            continue;
        }
        const auto dst = reinterpret_cast<uintptr_t>(node->data);
        const auto src = reinterpret_cast<uintptr_t>(input->data) + offset;
        if (dst < src + bytes && src < dst + ggml_nbytes(node)) {
            return ggml_nbytes(node);
        }
    }
    return 0;
}

static bool rope_infer(ggml_tensor* const* inputs, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count != 2) {
        return false;
    }
    const auto* x  = inputs[0];
    const auto* pe = inputs[1];
    if (x->type != GGML_TYPE_F32 || pe->type != GGML_TYPE_F32 || x->ne[0] % 2 != 0 ||
        pe->ne[0] != 2 || pe->ne[1] != 2 || pe->ne[2] <= 0 || pe->ne[2] > x->ne[0] / 2 ||
        pe->ne[3] != x->ne[2]) {
        return false;
    }
    out->type  = GGML_TYPE_F32;
    out->ne[0] = x->ne[0];
    out->ne[1] = x->ne[2];
    out->ne[2] = x->ne[1] * x->ne[3];
    out->ne[3] = 1;
    return true;
}

ggml_ext_op_t sd_ggml_rope_op() {
    static const ggml_ext_op_t op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.rope_apply.v1", sizeof(int32_t), rope_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_rope_describe(const ggml_tensor* node) {
    if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || !node->src[0] || !node->src[1]) {
        return false;
    }
    ggml_tensor* inputs[] = {node->src[0], node->src[1]};
    ggml_ext_tensor_desc output;
    return rope_infer(inputs, 2, nullptr, &output) &&
           std::memcmp(output.ne, node->ne, sizeof(output.ne)) == 0;
}

static bool qkv_rms_rope_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count != 2 || !inputs[0] || !inputs[1] || !attributes)
        return false;
    const auto* x  = inputs[0];
    const auto* pe = inputs[1];
    float eps;
    std::memcpy(&eps, attributes, sizeof(eps));
    if (!std::isfinite(eps) || eps < 0.f || x->type != GGML_TYPE_F32 || pe->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(pe) || x->ne[3] != 1 ||
        x->ne[0] <= 0 || x->ne[0] % 3 || x->ne[1] <= 0 || x->ne[2] <= 0 ||
        pe->ne[0] != 2 || pe->ne[1] != 2 || pe->ne[2] <= 0 || pe->ne[2] > (x->ne[0] / 3) / 2 ||
        pe->ne[3] != x->ne[2])
        return false;
    *out = {GGML_TYPE_F32, {x->ne[0] / 3 * x->ne[1], x->ne[2], 3, 1}};
    return true;
}

ggml_ext_op_t sd_ggml_qkv_rms_rope_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.qkv_rms_rope.v1", sizeof(float), qkv_rms_rope_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_qkv_rms_rope_describe(const ggml_tensor* node) {
    if (ggml_ext_op_get(node) != sd_ggml_qkv_rms_rope_op() || !ggml_is_contiguous(node))
        return false;
    ggml_ext_tensor_desc out;
    return qkv_rms_rope_infer(node->src, 2, ggml_ext_op_attributes(node), &out) &&
           node->type == out.type && std::memcmp(out.ne, node->ne, sizeof(out.ne)) == 0;
}

static bool vae_pad_3d_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count != 1 || !attributes || !inputs[0] || inputs[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(inputs[0]))
        return false;
    SDVAEPad3DParams pad;
    std::memcpy(&pad, attributes, sizeof(pad));
    const auto* x = inputs[0];
    for (auto p : {pad.left, pad.right, pad.top, pad.bottom}) {
        if (p < 0 || p > 1)
            return false;
    }
    if (pad.front < 0 || x->ne[0] <= std::max(pad.left, pad.right) || x->ne[1] <= std::max(pad.top, pad.bottom) ||
        x->ne[2] <= 0 || x->ne[3] <= 0)
        return false;
    *out = {GGML_TYPE_F32, {x->ne[0] + pad.left + pad.right, x->ne[1] + pad.top + pad.bottom, x->ne[2] + pad.front, x->ne[3]}};
    return true;
}

ggml_ext_op_t sd_ggml_vae_pad_3d_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.vae_pad_3d.v1", sizeof(SDVAEPad3DParams), vae_pad_3d_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_vae_pad_3d_describe(const ggml_tensor* node, SDVAEPad3DParams* params) {
    if (ggml_ext_op_get(node) != sd_ggml_vae_pad_3d_op() || !ggml_is_contiguous(node) || node->src[1])
        return false;
    const auto* attributes = ggml_ext_op_attributes(node);
    ggml_ext_tensor_desc out;
    if (!vae_pad_3d_infer(node->src, 1, attributes, &out) || node->type != out.type || std::memcmp(out.ne, node->ne, sizeof(out.ne)) != 0)
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

static bool valid_previous_frame(const ggml_tensor* x, const ggml_tensor* prev) {
    return prev->type == GGML_TYPE_F32 && ggml_is_contiguous(prev) && prev->ne[2] == 1 &&
           prev->ne[0] == x->ne[0] && prev->ne[1] == x->ne[1] && prev->ne[3] == x->ne[3];
}

static bool norm_pack3d_infer(ggml_tensor* const* inputs, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count != 1 && count != 2)
        return false;
    const auto* x = inputs[0];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || ggml_is_empty(x) ||
        (count == 2 && !valid_previous_frame(x, inputs[1])))
        return false;
    int64_t elements = x->ne[3];
    for (int i = 0; i < 3; ++i) {
        if (x->ne[i] > INT32_MAX / elements - 2)
            return false;
        elements *= x->ne[i] + 2;
    }
    *out = {GGML_TYPE_F16, {x->ne[0] + 2, x->ne[1] + 2, x->ne[2] + 2, x->ne[3]}};
    return true;
}

// The leading frame can come from the previous tile instead of repeating the first frame.
static bool conv3d_replicate_infer(ggml_tensor* const* inputs, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count != 3 && count != 4)
        return false;
    const auto* w     = inputs[0];
    const auto* x     = inputs[1];
    const auto* b     = inputs[2];
    const bool packed = ggml_ext_op_get(x) == sd_ggml_norm_pack3d_op();
    if (count == 4 && (packed || !valid_previous_frame(x, inputs[3])))
        return false;
    if (w->type != GGML_TYPE_F16 || x->type != (packed ? GGML_TYPE_F16 : GGML_TYPE_F32) || b->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(b) ||
        w->ne[0] != 3 || w->ne[1] != 3 || w->ne[2] != 3 || !ggml_is_vector(b) ||
        b->ne[0] <= 0 || w->ne[3] <= 0 || w->ne[3] % b->ne[0] != 0)
        return false;
    const auto ic = w->ne[3] / b->ne[0];
    if (x->ne[3] % ic || x->ne[3] / ic > INT64_MAX / b->ne[0])
        return false;
    const int border = packed ? 2 : 0;
    *out             = {GGML_TYPE_F32, {x->ne[0] - border, x->ne[1] - border, x->ne[2] - border, x->ne[3] / ic * b->ne[0]}};
    return true;
}

ggml_ext_op_t sd_ggml_conv3d_replicate_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.conv3d_replicate.v1", 0, conv3d_replicate_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

ggml_ext_op_t sd_ggml_norm_conv3d_replicate_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.norm_conv3d_replicate.v1", sizeof(float), conv3d_replicate_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

ggml_ext_op_t sd_ggml_norm_pack3d_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.norm_pack3d.v1", sizeof(float), norm_pack3d_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

static bool audio_activation1d_infer(ggml_tensor* const* inputs, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count != 5)
        return false;
    const auto* x      = inputs[0];
    const auto* up_f   = inputs[1];
    const auto* down_f = inputs[2];
    const auto* alpha  = inputs[3];
    const auto* beta   = inputs[4];
    for (int i = 0; i < count; ++i) {
        if (!inputs[i] || !ggml_is_contiguous(inputs[i]))
            return false;
    }
    if (x->type != GGML_TYPE_F32 || up_f->type != GGML_TYPE_F32 ||
        (down_f->type != GGML_TYPE_F32 && down_f->type != GGML_TYPE_F16) ||
        alpha->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32)
        return false;
    if (!ggml_is_matrix(x) || x->ne[0] <= 0 || x->ne[1] <= 0)
        return false;
    for (const auto* filter : {up_f, down_f}) {
        if (!ggml_is_vector(filter) || filter->ne[0] != SDAudioActivation1D::taps)
            return false;
    }
    for (const auto* param : {alpha, beta}) {
        if (!ggml_is_vector(param) || param->ne[0] != x->ne[1])
            return false;
    }
    *out = {GGML_TYPE_F32, {x->ne[0], x->ne[1], 1, 1}};
    return true;
}

ggml_ext_op_t sd_ggml_audio_activation1d_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.audio_activation1d.v1", 0, audio_activation1d_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_audio_activation1d_describe(const ggml_tensor* node) {
    if (ggml_ext_op_get(node) != sd_ggml_audio_activation1d_op() || !ggml_is_contiguous(node) || node->src[5])
        return false;
    ggml_ext_tensor_desc out;
    return audio_activation1d_infer(node->src, 5, nullptr, &out) &&
           node->type == out.type && std::memcmp(out.ne, node->ne, sizeof(out.ne)) == 0;
}

ggml_ext_op_t sd_ggml_gather_cast_op() {
    static const ggml_ext_op_desc desc = {
        GGML_EXT_ABI_VERSION, "sd.gather_cast.v1", 0,
        [](ggml_tensor* const* src, int count, const void*, ggml_ext_tensor_desc* out) {
            if (count != 2 && count != 4)
                return false;
            int64_t tokens = 0;
            for (int i = 0; i < count; i += 2) {
                const auto* rows = src[i];
                const auto* ids  = src[i + 1];
                if (!ggml_is_matrix(rows) || !ggml_is_matrix(ids) || rows->ne[0] != src[0]->ne[0] || ids->ne[1] != src[1]->ne[1] ||
                    rows->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || !ggml_is_contiguous(ids))
                    return false;
                tokens += ids->ne[0];
            }
            *out = {GGML_TYPE_F16, {src[0]->ne[0], tokens, src[1]->ne[1], 1}};
            return true;
        }};
    static const auto op = ggml_ext_register_op(&desc);
    GGML_ASSERT(op);
    return op;
}

static bool vae_frame_norm_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count != 3 || !attributes)
        return false;
    for (int i = 0; i < count; ++i) {
        if (!inputs[i] || inputs[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(inputs[i]))
            return false;
    }
    SDVAEFrameNormParams params;
    std::memcpy(&params, attributes, sizeof(params));
    const auto* x          = inputs[0];
    const int64_t channels = inputs[1]->ne[0];
    if (params.groups <= 0 || !(params.eps > 0.f) || channels <= 0 || channels % params.groups != 0 ||
        ggml_nelements(inputs[1]) != channels || inputs[2]->ne[0] != channels || ggml_nelements(inputs[2]) != channels ||
        ggml_nelements(x) == 0 || x->ne[3] % channels != 0)
        return false;
    *out = {x->type, {x->ne[0], x->ne[1], x->ne[2], x->ne[3]}};
    return true;
}

ggml_ext_op_t sd_ggml_vae_frame_norm_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.vae_frame_norm.v1", sizeof(SDVAEFrameNormParams), vae_frame_norm_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_vae_frame_norm_describe(const ggml_tensor* node, SDVAEFrameNormParams* params) {
    if (ggml_ext_op_get(node) != sd_ggml_vae_frame_norm_op() || !ggml_is_contiguous(node) || node->src[3])
        return false;
    const auto* attributes = ggml_ext_op_attributes(node);
    ggml_ext_tensor_desc out;
    if (!vae_frame_norm_infer(node->src, 3, attributes, &out) || node->type != out.type || !ggml_are_same_shape(node, node->src[0]))
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

static bool swiglu_bias_infer(ggml_tensor* const* inputs, int count, const void*, ggml_ext_tensor_desc* out) {
    if (count != 2)
        return false;
    const auto* x    = inputs[0];
    const auto* bias = inputs[1];
    if (!x || !bias || x->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(bias) || x->ne[0] % 2 != 0 || bias->ne[0] != x->ne[0] || ggml_nelements(bias) != x->ne[0])
        return false;
    *out = {GGML_TYPE_F32, {x->ne[0] / 2, x->ne[1], x->ne[2], x->ne[3]}};
    return true;
}

ggml_ext_op_t sd_ggml_swiglu_bias_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.swiglu_bias.v1", 0, swiglu_bias_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_swiglu_bias_describe(const ggml_tensor* node) {
    ggml_ext_tensor_desc out;
    return ggml_ext_op_get(node) == sd_ggml_swiglu_bias_op() && !node->src[2] && ggml_is_contiguous(node) &&
           swiglu_bias_infer(node->src, 2, nullptr, &out) && node->type == out.type && std::memcmp(out.ne, node->ne, sizeof(out.ne)) == 0;
}

bool sd_ggml_valid_convrot_group(int group) {
    return group == 1 || group == 4 || group == 16 || group == 64 || group == 256;
}

static constexpr int64_t i8_size_limit = int64_t(std::min(uint64_t(INT64_MAX), uint64_t(SIZE_MAX)));

static bool packed_height(int64_t k, int64_t rows, int64_t* height) {
    if (k <= 0 || rows <= 0 || rows > i8_size_limit / 4)
        return false;
    const int64_t padded = (rows + 3) / 4 * 4;
    const int64_t scales = (rows * 4 - 1) / k + 1;
    if (padded > i8_size_limit / k || scales > i8_size_limit / k - padded)
        return false;
    *height = padded + scales;
    return true;
}

static bool scale_matches(const ggml_tensor* scale, int64_t count) {
    return !scale || (scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) && ggml_nelements(scale) == count);
}

static bool i8_shape(const SDI8Operation& op, const int64_t* shape) {
    const auto* w = op.weight;
    const auto* x = op.input;
    if (!w || !x || w->type != GGML_TYPE_I8 || w->ne[2] != 1 || w->ne[3] != 1 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
        (op.group_size != 0 && (!sd_ggml_valid_convrot_group(op.group_size) || op.k() % op.group_size)))
        return false;
    int64_t rows = 1;
    for (int i = 0; i < 3; ++i) {
        if (shape[i] <= 0 || shape[i] > (INT64_MAX - 3) / rows)
            return false;
        rows *= shape[i];
    }
    const int64_t k = op.k(), n = w->ne[1];
    int64_t height;
    if (n <= 0 || n > (i8_size_limit - 4) / 4 || k <= 0 || k > i8_size_limit - 4 - n * 4 ||
        rows > (i8_size_limit - 3) / (k + 4 + n * 4) || !packed_height(k, rows, &height))
        return false;
    if (op.codebook) {
        const auto* scales = op.relative_scale;
        if (k % 16 || w->ne[0] != k / 2 || k > i8_size_limit / n || !op.weight_scale ||
            !scale_matches(op.codebook, 16) || scales->type != GGML_TYPE_F8_E4M3 ||
            !ggml_is_contiguous(scales) || ggml_n_dims(scales) > 2 ||
            scales->ne[0] != k / 16 || scales->ne[1] != n)
            return false;
    } else if (w->ne[0] != k) {
        return false;
    }
    if (op.packed) {
        if (x->type != GGML_TYPE_I8 || !sd_ggml_valid_convrot_group(op.group_size) || op.input_scale ||
            x->ne[1] != height || x->ne[2] != 1 || x->ne[3] != 1)
            return false;
    } else {
        if (std::memcmp(shape, x->ne + 1, 3 * sizeof(int64_t)))
            return false;
        if (x->type == GGML_TYPE_I8) {
            if (!op.input_scale || op.group_size != 0)
                return false;
        } else if (x->type != GGML_TYPE_F32 || op.input_scale)
            return false;
    }
    return scale_matches(op.input_scale, rows) && scale_matches(op.weight_scale, w->ne[1]) && scale_matches(op.bias, w->ne[1]);
}

static constexpr int i8_flags = SD_I8_PACKED | SD_I8_INPUT_SCALE | SD_I8_WEIGHT_SCALE | SD_I8_BIAS | SD_I8_WEIGHT_W4;

static bool i8_operands(ggml_tensor* const* inputs, int count, const SDI8Attributes& attr, SDI8Operation* op) {
    if (count < 2 || (attr.flags & ~i8_flags))
        return false;
    *op       = {inputs[0], inputs[1], nullptr, nullptr, nullptr, attr.group_size, (attr.flags & SD_I8_PACKED) != 0, nullptr, nullptr, false};
    int index = 2;
    for (auto entry : {std::make_pair(SD_I8_INPUT_SCALE, &op->input_scale), std::make_pair(SD_I8_WEIGHT_SCALE, &op->weight_scale), std::make_pair(SD_I8_BIAS, &op->bias)}) {
        if (attr.flags & entry.first) {
            if (index >= count || !inputs[index])
                return false;
            *entry.second = inputs[index++];
        }
    }
    if (attr.flags & SD_I8_WEIGHT_W4) {
        if (count - index != 2 || !inputs[index] || !inputs[index + 1])
            return false;
        op->codebook       = inputs[index++];
        op->relative_scale = inputs[index++];
    }
    return index == count && i8_shape(*op, attr.shape);
}

static bool i8_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* output) {
    SDI8Attributes attr;
    std::memcpy(&attr, attributes, sizeof(attr));
    SDI8Operation op;
    if (!i8_operands(inputs, count, attr, &op))
        return false;
    output->type  = GGML_TYPE_F32;
    output->ne[0] = op.weight->ne[1];
    std::memcpy(output->ne + 1, attr.shape, sizeof(attr.shape));
    return true;
}

static bool requantize_i8_infer(ggml_tensor* const* inputs, int count, const void*, ggml_ext_tensor_desc* output) {
    if (count != 2 || !inputs[0] || !inputs[1] || inputs[1]->type != GGML_TYPE_I8)
        return false;
    const auto* weight = inputs[0];
    const auto block   = sd_ggml_requantize_i8_block(weight->type);
    if (!block.bytes || ggml_blck_size(weight->type) != block.size || ggml_type_size(weight->type) != block.bytes)
        return false;
    const int64_t k = weight->ne[0], n = weight->ne[1];
    constexpr int64_t scale_bytes = sizeof(float);
    int group;
    if (!sd_ggml_convrot_describe(inputs[1], &group) || group != 256 || k % group ||
        weight->ne[2] != 1 || weight->ne[3] != 1 || !ggml_is_contiguous(weight) ||
        k <= 0 || k > i8_size_limit - scale_bytes || n <= 0 || inputs[1]->ne[0] != k || n > i8_size_limit / (k + scale_bytes))
        return false;
    output->type  = GGML_TYPE_I8;
    output->ne[0] = (k + scale_bytes) * n;
    output->ne[1] = output->ne[2] = output->ne[3] = 1;
    return true;
}

static bool convrot_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* output) {
    int32_t group;
    std::memcpy(&group, attributes, sizeof(group));
    if (count != 1 || inputs[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(inputs[0]) || !sd_ggml_valid_convrot_group(group) || inputs[0]->ne[0] <= 0 || inputs[0]->ne[0] % group)
        return false;
    const int64_t k = inputs[0]->ne[0], rows = ggml_nrows(inputs[0]);
    int64_t height;
    if (!packed_height(k, rows, &height))
        return false;
    output->type  = GGML_TYPE_I8;
    output->ne[0] = k;
    output->ne[1] = height;
    output->ne[2] = output->ne[3] = 1;
    return true;
}

ggml_ext_op_t sd_ggml_i8_op() {
    static const auto op = [] { ggml_ext_op_desc d = {GGML_EXT_ABI_VERSION, "sd.linear_i8.v1", sizeof(SDI8Attributes), i8_infer}; auto result = ggml_ext_register_op(&d); GGML_ASSERT(result); return result; }();
    return op;
}

ggml_ext_op_t sd_ggml_requantize_i8_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.requantize_i8.v1", 0, requantize_i8_infer};
        const auto result           = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

ggml_ext_op_t sd_ggml_convrot_op() {
    static const auto op = [] { ggml_ext_op_desc d = {GGML_EXT_ABI_VERSION, "sd.quantize_i8_convrot.v1", sizeof(int32_t), convrot_infer}; auto result = ggml_ext_register_op(&d); GGML_ASSERT(result); return result; }();
    return op;
}

bool sd_ggml_i8_describe(const ggml_tensor* node, SDI8Operation* op) {
    if (!node || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || ggml_ext_op_get(node) != sd_ggml_i8_op())
        return false;
    SDI8Attributes attr;
    std::memcpy(&attr, ggml_ext_op_attributes(node), sizeof(attr));
    if (std::memcmp(attr.shape, node->ne + 1, sizeof(attr.shape)))
        return false;
    int count = 0;
    while (count < GGML_MAX_SRC && node->src[count])
        ++count;
    return i8_operands(node->src, count, attr, op) && node->ne[0] == op->weight->ne[1];
}

bool sd_ggml_convrot_describe(const ggml_tensor* node, int* group) {
    if (!node || !node->src[0] || !ggml_is_contiguous(node))
        return false;
    if (ggml_ext_op_get(node) == sd_ggml_convrot_op())
        std::memcpy(group, ggml_ext_op_attributes(node), sizeof(int32_t));
    else
        return false;
    ggml_ext_tensor_desc output;
    return convrot_infer(node->src, 1, group, &output) && output.type == node->type && !std::memcmp(output.ne, node->ne, sizeof(output.ne));
}

static bool i8_lora_merge_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* output) {
    if (count != 3)
        return false;
    SDI8LoRAMergeAttributes attr;
    std::memcpy(&attr, attributes, sizeof(attr));
    const auto* weight = inputs[0];
    const auto* scale  = inputs[1];
    const auto* diff   = inputs[2];
    const int64_t k = weight->ne[0], rows = weight->ne[1];
    if (weight->type != GGML_TYPE_I8 || weight->ne[2] != 1 || weight->ne[3] != 1 ||
        k <= 0 || rows <= 0 || k > (i8_size_limit / rows - int64_t(sizeof(SDI8LoRARowStats))) / int64_t(sizeof(float)) ||
        diff->type != GGML_TYPE_F32 || !ggml_are_same_shape(weight, diff) ||
        scale->type != GGML_TYPE_F32 || (ggml_nelements(scale) != 1 && ggml_nelements(scale) != rows) ||
        !ggml_is_contiguous(weight) || !ggml_is_contiguous(diff) || !ggml_is_contiguous(scale) ||
        (attr.group != 0 && (!sd_ggml_valid_convrot_group(attr.group) || k % attr.group != 0)))
        return false;

    const SDI8LoRAMerge op = {weight, scale, diff, attr};
    const size_t bytes     = op.weight_offset() + ggml_nbytes(weight);
    output->type           = GGML_TYPE_I8;
    output->ne[0]          = GGML_PAD(bytes, sizeof(uint32_t));
    output->ne[1] = output->ne[2] = output->ne[3] = 1;
    return true;
}

ggml_ext_op_t sd_ggml_i8_lora_merge_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.i8_lora_merge.v2", sizeof(SDI8LoRAMergeAttributes), i8_lora_merge_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_i8_lora_merge_describe(const ggml_tensor* node, SDI8LoRAMerge* op) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_i8_lora_merge_op())
        return false;
    const void* attributes = ggml_ext_op_attributes(node);
    ggml_ext_tensor_desc output;
    if (!i8_lora_merge_infer(node->src, 3, attributes, &output) || output.type != node->type ||
        std::memcmp(output.ne, node->ne, sizeof(output.ne)) != 0 || !ggml_is_contiguous(node))
        return false;
    *op = {node->src[0], node->src[1], node->src[2], {}};
    std::memcpy(&op->attributes, attributes, sizeof(op->attributes));
    return true;
}

static bool w4_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (!attributes || count < 3)
        return false;
    SDW4Attributes attr;
    std::memcpy(&attr, attributes, sizeof(attr));
    if ((attr.has_bias != 0 && attr.has_bias != 1) || count != 3 + attr.has_bias)
        return false;
    for (int i = 0; i < count; ++i)
        if (!inputs[i] || !ggml_is_contiguous(inputs[i]))
            return false;
    const auto* w = inputs[0];
    const auto* x = inputs[1];
    if (w->type != GGML_TYPE_I8 || w->ne[0] <= 0 || w->ne[0] > i8_size_limit / 2 ||
        w->ne[1] <= 0 || w->ne[2] != 1 || w->ne[3] != 1)
        return false;
    const int64_t k = 2 * w->ne[0], n = w->ne[1];
    int64_t rows = 1;
    for (auto dim : attr.shape) {
        if (dim <= 0 || dim > i8_size_limit / rows)
            return false;
        rows *= dim;
    }
    int64_t height;
    if (!packed_height(k, rows, &height) || n > i8_size_limit / 4 / rows ||
        x->type != GGML_TYPE_I8 || x->ne[0] != k || x->ne[1] != height || x->ne[2] != 1 || x->ne[3] != 1 ||
        !scale_matches(inputs[2], n) ||
        (attr.has_bias && !scale_matches(inputs[count - 1], n)))
        return false;
    out->type  = GGML_TYPE_F32;
    out->ne[0] = n;
    std::memcpy(out->ne + 1, attr.shape, sizeof(attr.shape));
    return true;
}

ggml_ext_op_t sd_ggml_w4_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.linear_w4_convrot.v1", sizeof(SDW4Attributes), w4_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_w4_describe(const ggml_tensor* node, SDW4Operation* op) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_w4_op() || !ggml_is_contiguous(node))
        return false;
    SDW4Attributes attr;
    std::memcpy(&attr, ggml_ext_op_attributes(node), sizeof(attr));
    const int count = 3 + (attr.has_bias != 0);
    ggml_ext_tensor_desc out;
    if (!w4_infer(node->src, count, &attr, &out) || node->type != out.type ||
        std::memcmp(node->ne, out.ne, sizeof(out.ne)))
        return false;
    *op = {node->src[0], node->src[1], node->src[2], attr.has_bias ? node->src[3] : nullptr};
    return true;
}

static bool sage_shape_valid(const ggml_tensor* t) {
    int64_t elements = 1;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] <= 0 || t->ne[d] > INT64_MAX / int64_t(sizeof(float)) / elements)
            return false;
        elements *= t->ne[d];
    }
    return true;
}

static void sage_mask_class_shape(const ggml_tensor* mask, int64_t block_rows, int64_t* ne) {
    ne[0] = (mask->ne[0] + 63) / 64;
    ne[1] = mask->ne[1] == 1 ? 1 : (mask->ne[1] + block_rows - 1) / block_rows;
    ne[2] = mask->ne[2];
    ne[3] = 1;
}

static bool sage_mask_valid(const ggml_tensor* mask) {
    return mask && mask->type == GGML_TYPE_F16 && ggml_is_contiguous(mask) && sage_shape_valid(mask) && mask->ne[3] == 1;
}

static bool sage_attn_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if ((count != 3 && count != 5) || !attributes)
        return false;
    SDSageAttentionParams params;
    std::memcpy(&params, attributes, sizeof(params));
    if (!std::isfinite(params.scale) || params.scale <= 0.f || !std::isfinite(params.v_scale) || params.v_scale <= 0.f ||
        params.mode < GGML_SAGE_ATTN_AUTO || params.mode > GGML_SAGE_ATTN_3)
        return false;
    for (int i = 0; i < 3; ++i) {
        const auto* t = inputs[i];
        if (!t || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) || t->nb[0] != ggml_type_size(t->type) || !sage_shape_valid(t))
            return false;
        for (int d = 1; d < GGML_MAX_DIMS; ++d) {
            if (t->nb[d] % t->nb[0] != 0)
                return false;
        }
    }
    const auto* q = inputs[0];
    const auto* k = inputs[1];
    if (q->ne[0] != k->ne[0] || !ggml_are_same_shape(k, inputs[2]) || q->ne[2] % k->ne[2] != 0 || q->ne[3] != k->ne[3])
        return false;
    if (count == 5) {
        const auto* mask    = inputs[3];
        const auto* classes = inputs[4];
        if (!sage_mask_valid(mask) || mask->ne[0] != k->ne[1] || (mask->ne[1] != 1 && mask->ne[1] != q->ne[1]) ||
            (q->ne[2] * q->ne[3]) % mask->ne[2] != 0)
            return false;
        if (!classes || classes->type != GGML_TYPE_I8 || !ggml_is_contiguous(classes))
            return false;
        int64_t ne[4];
        sage_mask_class_shape(mask, sd_ggml_sage_mask_block_rows(q->ne[0], mask->ne[1]), ne);
        if (classes->ne[0] != ne[0] || classes->ne[1] != ne[1] || classes->ne[2] != ne[2] || classes->ne[3] != 1)
            return false;
    }
    *out = {GGML_TYPE_F32, {q->ne[0], q->ne[2], q->ne[1], q->ne[3]}};
    return true;
}

ggml_ext_op_t sd_ggml_sage_attn_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.sage_attn.v3", sizeof(SDSageAttentionParams), sage_attn_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_sage_attn_describe(const ggml_tensor* node, SDSageAttentionParams* params) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_sage_attn_op() || !ggml_is_contiguous(node))
        return false;
    const int count = node->src[3] ? 5 : 3;
    if (count == 5 ? node->src[5] != nullptr : node->src[4] != nullptr)
        return false;
    ggml_ext_tensor_desc output;
    const auto* attributes = ggml_ext_op_attributes(node);
    if (!sage_attn_infer(node->src, count, attributes, &output) || node->type != output.type || std::memcmp(node->ne, output.ne, sizeof(output.ne)))
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

static bool sage_mask_class_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count != 1 || !attributes || !sage_mask_valid(inputs[0]))
        return false;
    SDSageMaskClassParams params;
    std::memcpy(&params, attributes, sizeof(params));
    if (params.block_rows <= 0)
        return false;
    int64_t ne[4];
    sage_mask_class_shape(inputs[0], params.block_rows, ne);
    *out = {GGML_TYPE_I8, {ne[0], ne[1], ne[2], ne[3]}};
    return true;
}

int32_t sd_ggml_sage_mask_block_rows(int64_t head_dim, int64_t mask_rows) {
    return mask_rows == 1 ? 1 : head_dim > 128 ? 64
                                               : 128;
}

ggml_ext_op_t sd_ggml_sage_mask_class_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.sage_mask_class.v1", sizeof(SDSageMaskClassParams), sage_mask_class_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_sage_mask_class_describe(const ggml_tensor* node, SDSageMaskClassParams* params) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_sage_mask_class_op() || !ggml_is_contiguous(node) || node->src[1])
        return false;
    ggml_ext_tensor_desc output;
    const auto* attributes = ggml_ext_op_attributes(node);
    if (!sage_mask_class_infer(node->src, 1, attributes, &output) || node->type != output.type || std::memcmp(node->ne, output.ne, sizeof(output.ne)))
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

static bool sparse_attn_infer(ggml_tensor* const* inputs, float scale, int64_t exact_prefix, ggml_ext_tensor_desc* out) {
    if (!std::isfinite(scale) || scale <= 0.f)
        return false;
    const auto* q = inputs[0];
    if (!q || q->ne[0] != 128 || exact_prefix < 0 || exact_prefix > q->ne[1])
        return false;
    for (int i = 0; i < 3; ++i) {
        const auto* t = inputs[i];
        if (!t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || !ggml_are_same_shape(q, t))
            return false;
        for (int d = 1; d < GGML_MAX_DIMS; ++d) {
            if (t->nb[d] % sizeof(float) != 0)
                return false;
        }
    }
    int64_t elements = 1;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (q->ne[d] <= 0 || q->ne[d] > INT64_MAX / int64_t(sizeof(float)) / elements)
            return false;
        elements *= q->ne[d];
    }
    *out = {GGML_TYPE_F32, {q->ne[0], q->ne[2], q->ne[1], q->ne[3]}};
    return true;
}

static bool sol_attn_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count != 3 || !attributes)
        return false;
    SDSolAttentionParams params;
    std::memcpy(&params, attributes, sizeof(params));
    return std::isfinite(params.tau) && sparse_attn_infer(inputs, params.scale, params.exact_prefix, out);
}

static bool spark_attn_infer(ggml_tensor* const* inputs, int count, const void* attributes, ggml_ext_tensor_desc* out) {
    if (count != 3 || !attributes)
        return false;
    SDSparkAttentionParams params;
    std::memcpy(&params, attributes, sizeof(params));
    return params.density > 0.f && params.density <= 1.f &&
           sparse_attn_infer(inputs, params.scale, params.exact_prefix, out);
}

ggml_ext_op_t sd_ggml_sol_attn_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.sol_attn.v1", sizeof(SDSolAttentionParams), sol_attn_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_sol_attn_describe(const ggml_tensor* node, SDSolAttentionParams* params) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_sol_attn_op() || node->src[3] || !ggml_is_contiguous(node))
        return false;
    ggml_ext_tensor_desc output;
    const auto* attributes = ggml_ext_op_attributes(node);
    if (!sol_attn_infer(node->src, 3, attributes, &output) || node->type != output.type || std::memcmp(node->ne, output.ne, sizeof(output.ne)))
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

ggml_ext_op_t sd_ggml_spark_attn_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.spark_attn.v1", sizeof(SDSparkAttentionParams), spark_attn_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_spark_attn_describe(const ggml_tensor* node, SDSparkAttentionParams* params) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_spark_attn_op() || node->src[3] || !ggml_is_contiguous(node))
        return false;
    ggml_ext_tensor_desc output;
    const auto* attributes = ggml_ext_op_attributes(node);
    if (!spark_attn_infer(node->src, 3, attributes, &output) || node->type != output.type || std::memcmp(node->ne, output.ne, sizeof(output.ne)))
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

bool sd_ggml_window_attn_infer(ggml_tensor* const* inputs,
                               int count,
                               const void* attributes,
                               ggml_ext_tensor_desc* out) {
    if (count != 3 || !attributes)
        return false;
    SDWindowAttentionParams p;
    std::memcpy(&p, attributes, sizeof(p));
    if (p.width <= 0 || p.height <= 0 || int64_t(p.width) * p.height > INT32_MAX / 4 ||
        p.heads <= 0 || p.planes < 1 || p.planes > 4 || (p.preserve_boundary != 0 && p.preserve_boundary != 1))
        return false;
    for (int i = 0; i < p.planes; ++i)
        if (p.window_height[i] <= 0 || p.window_width[i] <= 0 ||
            (!p.preserve_boundary && (p.window_height[i] % 2 || p.window_width[i] % 2)))
            return false;
    for (int i = 0; i < 3; ++i) {
        const auto* t = inputs[i];
        if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1 ||
            t->ne[1] != int64_t(p.width) * p.height * (i ? p.planes : 1))
            return false;
    }
    const auto* q = inputs[0];
    const auto* k = inputs[1];
    if (q->ne[0] % p.heads || (q->ne[0] / p.heads != 64 && q->ne[0] / p.heads != 128) ||
        k->ne[0] <= 0 || k->ne[0] > q->ne[0] || q->ne[0] % k->ne[0] ||
        k->ne[0] % (q->ne[0] / p.heads) || !ggml_are_same_shape(k, inputs[2]))
        return false;
    *out = {GGML_TYPE_F32, {q->ne[0], q->ne[1], 1, 1}};
    return true;
}

ggml_ext_op_t sd_ggml_window_attn_op() {
    static const auto op = [] {
        const ggml_ext_op_desc desc = {GGML_EXT_ABI_VERSION, "sd.window_attn.v1", sizeof(SDWindowAttentionParams), sd_ggml_window_attn_infer};
        auto result                 = ggml_ext_register_op(&desc);
        GGML_ASSERT(result);
        return result;
    }();
    return op;
}

bool sd_ggml_window_attn_describe(const ggml_tensor* node, SDWindowAttentionParams* params) {
    if (!node || ggml_ext_op_get(node) != sd_ggml_window_attn_op() || node->src[3] || !ggml_is_contiguous(node))
        return false;
    const auto* attributes = ggml_ext_op_attributes(node);
    ggml_ext_tensor_desc out;
    if (!sd_ggml_window_attn_infer(node->src, 3, attributes, &out) || node->type != out.type || std::memcmp(node->ne, out.ne, sizeof(out.ne)))
        return false;
    std::memcpy(params, attributes, sizeof(*params));
    return true;
}

void sd_ggml_register_extensions(ggml_backend_t backend) {
    if (!backend) {
        return;
    }
    auto device    = ggml_backend_get_device(backend);
    auto reg       = ggml_backend_dev_backend_reg(device);
    const bool cpu = ggml_backend_reg_get_proc_address(reg, "ggml_ext_cpu_parallel_v1") != nullptr;
    static std::mutex mutex;
    static std::unordered_set<ggml_backend_dev_t> registered;
    std::lock_guard<std::mutex> lock(mutex);
    if (!registered.insert(device).second) {
        return;
    }
    if (!cpu) {
#ifdef SD_BACKEND_EXTENSIONS
#ifdef SD_USE_VULKAN
        // The fragment layout probe needs an initialized backend to submit GPU work.
        sd_ggml_register_vulkan_attention(backend);
#endif
        for (auto register_backend : sd_backend_extensions)
            register_backend(device);
#endif
        return;
    }
    sd_cpu::register_extensions(device);
}

#else
void sd_ggml_register_extensions(ggml_backend_t) {}
#endif

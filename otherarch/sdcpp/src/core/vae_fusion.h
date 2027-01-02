#pragma once

#include <climits>
#include "ggml-ext.h"
#include "ggml.h"

ggml_ext_op_t sd_ggml_norm_conv3d_replicate_op();

inline constexpr ggml_op sd_pixel_norm_ops[] = {GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_RMS_NORM,
                                                GGML_OP_RESHAPE, GGML_OP_TRANSPOSE, GGML_OP_CONT};
inline constexpr int sd_pixel_norm_count     = sizeof(sd_pixel_norm_ops) / sizeof(*sd_pixel_norm_ops);

inline bool sd_pixel_norm_chain(ggml_tensor* const* nodes) {
    const auto* src = nodes[0]->src[0];
    if (!src || src->op != GGML_OP_TRANSPOSE || src->type != GGML_TYPE_F32 || !ggml_is_matrix(src) ||
        !ggml_is_contiguous(src->src[0]) || ggml_is_empty(src) || ggml_nelements(src) > INT_MAX)
        return false;
    const auto* prev = src;
    for (int i = 0; i < sd_pixel_norm_count; ++i) {
        const auto* node = nodes[i];
        if (node->op != sd_pixel_norm_ops[i] || node->src[0] != prev || node->type != GGML_TYPE_F32)
            return false;
        prev = node;
    }
    return nodes[2]->ne[0] == src->ne[0] && ggml_are_same_shape(nodes[3], src) &&
           ggml_are_same_shape(prev, src->src[0]) && ggml_is_contiguous(prev);
}

inline int sd_pixel_norm_match(const ggml_cgraph* graph, int first) {
    auto* g = const_cast<ggml_cgraph*>(graph);
    if (first + sd_pixel_norm_count > ggml_graph_n_nodes(g))
        return 0;
    return sd_pixel_norm_chain(ggml_graph_nodes(g) + first) ? sd_pixel_norm_count : 0;
}

inline bool sd_pixel_norm_slice(const ggml_cgraph* graph, int first, int count) {
    auto* g = const_cast<ggml_cgraph*>(graph);
    if (first + count + 2 > ggml_graph_n_nodes(g))
        return false;
    const auto* act  = ggml_graph_node(g, first + count - 1);
    const auto* view = ggml_graph_node(g, first + count);
    const auto* out  = ggml_graph_node(g, first + count + 1);
    if (view->op != GGML_OP_VIEW || view->src[0] != act || out->op != GGML_OP_CONT || out->src[0] != view ||
        view->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 || !ggml_are_same_shape(view, out) ||
        !ggml_is_contiguous(out) || !ggml_are_same_stride(view, act) || view->ne[0] != act->ne[0] ||
        view->ne[1] != act->ne[1] || view->ne[3] != act->ne[3] || act->ne[3] != ggml_graph_node(g, first)->src[0]->ne[0] ||
        ggml_is_empty(view) || view->view_offs % act->nb[2] || view->view_offs / act->nb[2] + view->ne[2] > size_t(act->ne[2]))
        return false;
    return true;
}

inline ggml_tensor* sd_silu_pixel_norm_input(ggml_tensor* act, const void** eps) {
    if (act->op != GGML_OP_UNARY || act->view_src || ggml_get_unary_op(act) != GGML_UNARY_OP_SILU ||
        act->src[0]->op != GGML_OP_RESHAPE)
        return nullptr;
    ggml_tensor* nodes[sd_pixel_norm_count];
    auto* node = act->src[0];
    for (int i = sd_pixel_norm_count - 1; i >= 0; --i) {
        node = node->src[0];
        if (!node || node->op != sd_pixel_norm_ops[i])
            return nullptr;
        nodes[i] = node;
    }
    if (!sd_pixel_norm_chain(nodes) || nodes[2]->view_src)
        return nullptr;
    auto* matrix = nodes[0]->src[0]->src[0];
    if (matrix->op != GGML_OP_RESHAPE || matrix->ne[1] != act->ne[3] ||
        !ggml_are_same_shape(matrix->src[0], act))
        return nullptr;
    *eps = nodes[2]->op_params;
    return matrix->src[0];
}

inline ggml_tensor* sd_depth_replicate_source(ggml_tensor* padded, ggml_tensor** previous = nullptr) {
    if (padded->op != GGML_OP_CONCAT || padded->op_params[0] != 2)
        return nullptr;
    auto* front = padded->src[0];
    if (front->op != GGML_OP_CONCAT || front->op_params[0] != 2)
        return nullptr;
    auto* x    = front->src[1];
    auto frame = [](const ggml_tensor* src, const ggml_tensor* copy, int64_t index) {
        if (src->ne[2] == 1)
            return copy == src;
        if (copy->op != GGML_OP_CONT || copy->ne[2] != 1)
            return false;
        const auto* view = copy->src[0];
        return view->op == GGML_OP_VIEW && view->src[0] == src && ggml_are_same_shape(view, copy) &&
               ggml_are_same_stride(view, src) && view->view_offs == src->view_offs + index * src->nb[2];
    };
    // Streaming graphs slice the last frame after prepending the previous tile's context.
    if (x->ne[2] <= 0 || (!frame(x, padded->src[1], x->ne[2] - 1) &&
                          !frame(front, padded->src[1], front->ne[2] - 1)))
        return nullptr;
    auto* left = front->src[0];
    if (frame(x, left, 0))
        return x;
    if (!previous || left->ne[2] != 1 || left->op != GGML_OP_NONE)
        return nullptr;
    *previous = left;
    return x;
}

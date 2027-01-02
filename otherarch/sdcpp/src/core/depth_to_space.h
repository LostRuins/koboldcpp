#pragma once

#include "ggml.h"

#include <climits>

inline bool sd_subpixel_permutation(const ggml_tensor* view, int x, int y, int z) {
    const auto* src  = view->src[0];
    const int axes[] = {x, y, z, 3};
    if (!src || view->op != GGML_OP_PERMUTE || !ggml_is_contiguous(src))
        return false;
    for (int i = 0; i < 4; ++i)
        if (view->ne[i] != src->ne[axes[i]] || view->nb[i] != src->nb[axes[i]])
            return false;
    return true;
}

inline int sd_depth_to_space_match(const ggml_cgraph* graph, int first) {
    auto* g                 = const_cast<ggml_cgraph*>(graph);
    constexpr ggml_op ops[] = {GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT,
                               GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CONT};
    constexpr int count     = sizeof(ops) / sizeof(*ops);
    if (first + count > ggml_graph_n_nodes(g))
        return 0;
    const auto* src = ggml_graph_node(g, first)->src[0];
    if (!src || src->type != GGML_TYPE_F32 || ggml_is_empty(src) || ggml_nelements(src) > INT_MAX ||
        !sd_subpixel_permutation(src, 0, 2, 1))
        return 0;
    const auto* prev = src;
    for (int i = 0; i < count; ++i) {
        const auto* node = ggml_graph_node(g, first + i);
        if (node->op != ops[i] || node->src[0] != prev || node->type != GGML_TYPE_F32 ||
            (ops[i] == GGML_OP_CONT && (!ggml_are_same_shape(node, prev) || !ggml_is_contiguous(node))))
            return 0;
        prev = node;
    }
    const auto* cols = ggml_graph_node(g, first + 2);
    const auto* rows = ggml_graph_node(g, first + 5);
    const auto r = cols->ne[0], w = cols->ne[1], q = rows->ne[1], h = rows->ne[2];
    if (!sd_subpixel_permutation(cols, 2, 0, 1) || !sd_subpixel_permutation(rows, 0, 2, 1) ||
        (r != 2 && r != 4) || rows->ne[0] != w * r || src->ne[0] != w * h ||
        src->ne[1] % (r * q) || (cols->ne[2] != h && cols->ne[2] != h * q))
        return 0;
    return count;
}

#pragma once

#define KCPP_VULKAN_OFFLINE 1

// KoboldCpp builds SPIR-V offline. Implement the codegen entry points used by
// the backend here instead of linking ggml-vulkan-codegen.cpp and Shaderc.
// An empty plan keeps graph ordering and the handwritten fusions available.
inline bool ggml_vk_codegen_enabled(const vk_device &) {
    return false;
}

inline vk_epilogue_planner::vk_epilogue_planner(
        ggml_backend_vk_context * vk_ctx, const ggml_cgraph * cgraph,
        std::function<bool(const ggml_tensor *, const ggml_tensor *)>)
    : ctx(vk_ctx), graph(cgraph), enabled(false) {}

inline vk_epilogue_planner::result vk_epilogue_planner::plan(int, const placement &) const {
    return {};
}

inline bool ggml_vk_fuse_epilogue(ggml_backend_vk_context *, const ggml_cgraph *, int) {
    return false;
}

inline vk_pipeline ggml_vk_codegen_recompiled_pipeline(vk_device &, const vk_pipeline &) {
    return nullptr;
}

// Reaching these paths would mean a graph was scheduled for a shader we
// cannot supply. Fail explicitly instead of silently dropping fused operations.
inline std::vector<vk_epilogue> & vk_epilogue_cache::get(uint64_t, int) {
    GGML_ABORT("Unexpected Vulkan epilogue cache access in offline build");
}

inline const char * ggml_vk_codegen_name(const ggml_tensor *, const vk_epilogue &) {
    GGML_ABORT("Unexpected generated Vulkan epilogue in offline build");
}

inline void ggml_vk_codegen_dispatch_args(const ggml_backend_vk_context *, const void *, size_t,
        const vk::ArrayProxy<const vk::DescriptorBufferInfo> &, const vk_epilogue &, vk_epilogue_dispatch_args &) {
    GGML_ABORT("Unexpected Vulkan epilogue dispatch in offline build");
}

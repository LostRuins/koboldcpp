#include "core/probe/flash_attn.h"

#include <array>
#include <cstring>
#include <exception>
#include <regex>
#include <utility>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#include "core/probe/backend_probe.h"
#include "core/util.h"

static bool is_backend(ggml_backend_t backend, const char* name) {
    auto device = ggml_backend_get_device(backend);
    auto reg    = device != nullptr ? ggml_backend_dev_backend_reg(device) : nullptr;
    return reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), name) == 0;
}

static const char* vulkan_flash_attention_shortcut(ggml_backend_dev_t device) {
    const char* description = ggml_backend_dev_description(device);
    if (!description)
        return nullptr;

    // ggml's Vulkan device API exposes the driver description but no architecture ID.
    static const std::regex rtx(R"(\bNVIDIA\b.*\bRTX\b)", std::regex::icase);
    static const std::regex rdna(
        R"(\b(RDNA\s*(3(\.5)?|4)(?!\.)|GFX1[12][0-9A-F]{2}|NAVI\s*(3[1-3]|4[48]))\b|)"
        R"(\b(STRIX|GORGON)[ _-]?HALO\b|)"
        R"(\bRadeon(\(TM\))?\s+(RX\s*(7\d{3}|90\d{2})[MS]?|7[468]0M|8[24689]0M|80(40|50|60|65)S|)"
        R"(PRO\s+(W7\d{3}D?|V710)|AI PRO R9\d{3}[DS]?)\b)",
        std::regex::icase);
    if (std::regex_search(description, rtx))
        return "NVIDIA RTX";
    if (std::regex_search(description, rdna))
        return "AMD RDNA3/3.5/4";
    return nullptr;
}

static void build_flash_attention_probe(BackendProbeGraph& graph, ggml_backend_t backend, int length, int head_size, bool flash) {
    constexpr int heads = 4;
    auto q              = ggml_new_tensor_3d(graph.ctx, GGML_TYPE_F32, head_size * heads, length, 1);
    auto k              = ggml_dup_tensor(graph.ctx, q);
    auto v              = ggml_dup_tensor(graph.ctx, q);
    graph.inputs        = {q, k, v};
    GGMLRunnerContext runner_ctx;
    runner_ctx.ggml_ctx = graph.ctx;
    runner_ctx.backend  = backend;
    bool used_flash     = false;
    auto output         = ggml_ext_attention_ext(&runner_ctx, q, k, v, heads, nullptr, false,
                                                 flash ? SDAttentionType::FLASH : SDAttentionType::DEFAULT, 1.f, &used_flash);
    graph.output        = flash && !used_flash ? nullptr : output;
}

bool sd_probe_flash_attention(ggml_backend_t backend, int n_threads) {
    if (backend == nullptr) {
        return false;
    }
    const char* name = ggml_backend_name(backend);
    try {
        BackendProbeGraph capability(backend);
        if (capability.ctx == nullptr) {
            LOG_INFO("flash attention auto: %s -> off (probe graph unavailable)", name);
            return false;
        }
        build_flash_attention_probe(capability, backend, 512, 64, true);
        if (!capability.supported()) {
            LOG_INFO("flash attention auto: %s -> off (unsupported probe graph)", name);
            return false;
        }
        if (sd_backend_is_cpu(backend)) {
            LOG_INFO("flash attention auto: %s -> on (CPU)", name);
            return true;
        }
        if (sd_backend_supports_cuda_mma(backend)) {
            LOG_INFO("flash attention auto: %s -> on (CUDA MMA)", name);
            return true;
        }
        if (sd_backend_supports_hip_mma(backend)) {
            LOG_INFO("flash attention auto: %s -> on (HIP MMA)", name);
            return true;
        }
        if (is_backend(backend, "Vulkan")) {
            if (const char* gpu = vulkan_flash_attention_shortcut(ggml_backend_get_device(backend))) {
                LOG_INFO("flash attention auto: %s -> on (Vulkan %s)", name, gpu);
                return true;
            }
        }
        // On Apple GPUs the timed shapes below are far smaller than image token counts and land within run-to-run
        // noise of the 5% margin, so the result flips between loads; at real sizes flash attention is faster and
        // keeps the attention matrices out of memory.
        if (is_backend(backend, "MTL")) {
            LOG_INFO("flash attention auto: %s -> on (Metal)", name);
            return true;
        }
        std::vector<BackendProbeCase> cases;
        for (const auto& shape : {std::array<int, 2>{512, 64}, std::array<int, 2>{1024, 128}}) {
            BackendProbeCase test;
            test.build = [backend, shape](BackendProbeGraph& graph, bool candidate) {
                build_flash_attention_probe(graph, backend, shape[0], shape[1], candidate);
            };
            cases.push_back(std::move(test));
        }
        const auto result = sd_run_backend_probe(backend, n_threads, cases);
        if (!result.completed) {
            LOG_WARN("flash attention auto: %s -> off (%s)", name, result.error.c_str());
            return false;
        }
        LOG_INFO("flash attention auto: %s -> %s (probe: normal %.3f ms, flash %.3f ms)",
                 name, result.candidate_faster ? "on" : "off", result.reference_ms, result.candidate_ms);
        return result.candidate_faster;
    } catch (const std::exception& error) {
        LOG_WARN("flash attention auto: %s -> off (probe failed: %s)", name, error.what());
        return false;
    }
}

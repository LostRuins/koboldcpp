#pragma once

// Host-only helpers for vulkan-shaders-gen. Keep variant enumeration and the
// generated dispatch tables in upstream's generator.
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace kcpp {

constexpr bool bf16_output = KCPP_VULKAN_BF16_OUTPUT;
constexpr bool adreno = KCPP_VULKAN_ADRENO;

// Inherit glslc diagnostics and pass macros as argv, without a shell.
inline bool run_glslc(std::vector<std::string> & args) {
    std::vector<char *> argv;
    for (auto & arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);
#ifdef _WIN32
    return _spawnvp(_P_WAIT, argv[0], argv.data()) == 0;
#else
    pid_t pid;
    if (posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), environ) != 0) {
        return false;
    }
    int status;
    pid_t result;
    do {
        result = waitpid(pid, &status, 0);
    } while (result == -1 && errno == EINTR);
    return result == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
}

template<class Recipe>
std::vector<uint32_t> compile_shader(const std::string & compiler, const std::string & dir,
                                     const std::string & name, const Recipe & info, const std::string & output) {
    struct cleanup {
        const std::string & path;
        ~cleanup() { std::remove(path.c_str()); }
    } temp{output};
    std::vector<std::string> args = {compiler, "-fshader-stage=compute",
        info.spv16 ? "--target-env=vulkan1.3" : "--target-env=vulkan1.2",
        dir + "/" + info.source, "-o", output};
    // Match the spirv-opt workarounds in upstream ggml-vulkan-shaderc.cpp.
    if (name.find("_cm1") == std::string::npos && name.find("bf16") == std::string::npos &&
        name.find("rope") == std::string::npos && name.find("_dot2") == std::string::npos) {
        args.emplace_back("-O");
    }
    for (const auto & [key, value] : info.defines) {
        args.push_back("-D" + key + "=" + value);
    }
    if (!run_glslc(args)) {
        throw std::runtime_error("glslc failed for " + name + " (" + info.source + ")");
    }
    std::ifstream file(output, std::ios::binary | std::ios::ate);
    const std::streamoff size = file.tellg();
    if (size < 20 || size % 4 != 0) {
        throw std::runtime_error("Missing or truncated SPIR-V for " + name);
    }
    std::vector<uint32_t> words(size / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(words.data()), size) || words[0] != 0x07230203 ||
        words[1] != (info.spv16 ? 0x10600u : 0x10500u)) {
        throw std::runtime_error("Invalid SPIR-V header for " + name);
    }
    return words;
}

inline void write_words(std::ostream & src, const std::string & name, const std::vector<uint32_t> & words) {
    src << "static const uint32_t " << name << "_words[] = {\n" << std::hex;
    for (size_t i = 0; i < words.size(); ++i) {
        src << "0x" << words[i] << (i % 16 == 15 ? ",\n" : ",");
    }
    src << std::dec << "};\n";
}

template<class Recipes>
void write_shaders(const Recipes & recipes, const std::string & compiler, const std::string & dir,
                   const std::string & source, std::ostream & hdr, std::ostream & src) {
    // Let the backend read the capabilities of the generated shader set.
    hdr << "// kcpp shaders: bf16=" << bf16_output << " adreno=" << adreno << "\n"
        << "constexpr bool kcpp_vk_bf16_output = " << bf16_output << ";\n"
        << "constexpr bool kcpp_vk_adreno = " << adreno << ";\n";
    // Bound the live compiler processes and emit results in stable recipe order.
    const unsigned jobs = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    struct variants {
        std::vector<uint32_t> normal, avoid_8bit;
    };
    std::deque<std::future<variants>> pending;
    std::vector<std::string> alternatives;
    // Only filter matrix destinations. Keep BF16 weights, activations and SET_ROWS.
    const auto omitted = [](const auto & recipe) {
        return !bf16_output && recipe.second.defines.count("DATA_D_BF16") &&
               (recipe.first.rfind("matmul", 0) == 0 || recipe.first.rfind("mul_mat_vec", 0) == 0);
    };
    const size_t total = recipes.size() - std::count_if(recipes.begin(), recipes.end(), omitted);
    auto next = recipes.begin();
    size_t scheduled = 0;
    for (const auto & recipe : recipes) {
        const auto & name = recipe.first;
        if (omitted(recipe)) {
            // Preserve upstream's table layout without exporting unused data.
            hdr << "constexpr const char * " << name << "_data = nullptr;\n"
                << "constexpr size_t " << name << "_len = 0;\n";
            continue;
        }
        while (next != recipes.end() && pending.size() < jobs) {
            const auto item = next++;
            if (omitted(*item)) {
                continue;
            }
            const auto output = source + "." + std::to_string(scheduled % jobs) + ".spv";
            std::printf("[%4zu/%zu] Compiling %s\n", ++scheduled, total, item->first.c_str());
            std::fflush(stdout);
            pending.emplace_back(std::async(std::launch::async, [&, item, output] {
                variants shaders;
                shaders.normal = compile_shader(compiler, dir, item->first, item->second, output);
                // Upstream adds this define at device creation for Qualcomm drivers.
                // Build both versions offline and share byte-identical modules.
                if (adreno) {
                    auto alternate = item->second;
                    alternate.defines["AVOID_8BIT_VECTORS"] = "1";
                    shaders.avoid_8bit = compile_shader(compiler, dir, item->first, alternate, output);
                }
                return shaders;
            }));
        }
        const auto shaders = pending.front().get();
        pending.pop_front();
        // Keep upstream's byte-pointer interface with properly aligned word storage.
        hdr << "extern const char * const " << name << "_data;\n"
            << "extern const size_t " << name << "_len;\n";
        write_words(src, name, shaders.normal);
        if (adreno && shaders.normal != shaders.avoid_8bit) {
            write_words(src, name + "_avoid8", shaders.avoid_8bit);
            alternatives.push_back(name);
        }
        src << "const char * const " << name << "_data = reinterpret_cast<const char *>(" << name << "_words);\n"
            << "const size_t " << name << "_len = sizeof(" << name << "_words);\n";
    }

    // Only devices requesting the workaround look up variants, once per pipeline.
    if (alternatives.empty()) {
        hdr << "inline void kcpp_vk_avoid_8bit_vectors(const char *&, size_t &) {}\n";
        return;
    }
    hdr << "void kcpp_vk_avoid_8bit_vectors(const char *& data, size_t & size);\n";
    src << "void kcpp_vk_avoid_8bit_vectors(const char *& data, size_t & size) {\n"
           "    struct variant { const uint32_t * base; const uint32_t * replacement; size_t bytes; };\n"
           "    static const variant variants[] = {\n";
    for (const auto & name : alternatives) {
        src << "        {" << name << "_words, " << name << "_avoid8_words, sizeof(" << name << "_avoid8_words)},\n";
    }
    src << "    };\n"
           "    for (const auto & v : variants) {\n"
           "        if (data == reinterpret_cast<const char *>(v.base)) {\n"
           "            data = reinterpret_cast<const char *>(v.replacement);\n"
           "            size = v.bytes;\n"
           "            return;\n"
           "        }\n"
           "    }\n"
           "}\n";
}

} // namespace kcpp

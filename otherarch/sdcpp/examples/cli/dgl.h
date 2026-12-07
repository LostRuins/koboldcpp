#ifndef __EXAMPLES_CLI_DGL_H__
#define __EXAMPLES_CLI_DGL_H__

#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/dgl_model_sources.h"

#include "stable-diffusion.h"

struct ArgOptions;
struct SDContextParams;

using DGLScriptArgs = std::map<std::string, std::string, std::less<>>;

void apply_dgl_args(std::string& source, const DGLScriptArgs& args);

struct DGLPreviewOptions {
    sd_dgl_preview_cb_t callback = nullptr;
    int interval                 = 0;
    bool denoised                = false;
    bool noisy                   = false;
    void* data                   = nullptr;
};

struct DGLModeParams {
    std::string script_path;
    std::string write_builtins_path;
    std::string check_builtins_path;
    std::string max_ram;
    std::vector<std::pair<std::string, std::string>> tensor_paths;
    DGLScriptArgs script_args;
    bool check_only = false;
    std::optional<bool> run_once;
    bool list_builtins = false;
    DGLModelSourceOptions download;

    ArgOptions get_options();
    bool has_options() const;
    bool validate() const;
    int run(const SDContextParams& options, bool embed_metadata, const DGLPreviewOptions& preview) const;
};

#endif  // __EXAMPLES_CLI_DGL_H__

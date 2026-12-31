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
class LogCallbackRegistration;

using DGLScriptArgs = std::map<std::string, std::string, std::less<>>;

struct DGLScriptInput {
    bool file = false;
    std::string value;
};

using DGLScriptInputs = std::map<std::string, DGLScriptInput, std::less<>>;

void apply_dgl_args(std::string& source, const DGLScriptArgs& args);

struct DGLModeParams {
    std::string script_path;
    std::string write_builtins_path;
    std::string check_builtins_path;
    std::vector<std::pair<std::string, std::string>> tensor_paths;
    DGLScriptArgs script_args;
    DGLScriptInputs script_inputs;
    bool check_only = false;
    std::optional<bool> run_once;
    bool list_builtins = false;
    DGLModelSourceOptions download;

    ArgOptions get_options();
    int add_script_input(int argc, const char** argv, int index);
    bool has_options() const;
    bool validate() const;
    int run(const SDContextParams& options,
            bool embed_metadata,
            bool dry_run,
            sd_generation_progress_cb_t callback,
            void* userdata,
            const sd_progress_options_t& progress,
            const LogCallbackRegistration& log_callback) const;
};

#endif  // __EXAMPLES_CLI_DGL_H__

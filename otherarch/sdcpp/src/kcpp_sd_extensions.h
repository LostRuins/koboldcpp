#ifndef __KCPP_SD_EXTENSIONS_H__
#define __KCPP_SD_EXTENSIONS_H__

#include "stable-diffusion.h"
#include <vector>

#include <optional>
#include <string>
#include <string_view>

namespace kcpp_sd {

    struct sd_model_info {
        int version;
        int vae_scale_factor;
        int spatial_multiple;
    };

    sd_model_info sd_get_model_info(sd_ctx_t* ctx);

    void set_lora_cache(sd_ctx_t *ctx, bool enable);

    void apply_loras(sd_ctx_t *ctx, const std::vector<sd_lora_t>& lora_specs);

    void set_sd_quiet(bool quiet);

    void set_sd_log_level(int log);

    // registry of large in-memory payloads provided to sd.cpp as file paths
    // the host registers the payload under a stand-in value and puts that
    // stand-in as a file name
    void in_memory_file_set(const std::string& standin, std::string payload);

    // the payload registered for the value, or nullopt when it has none
    std::optional<std::string_view> in_memory_file_get(const std::string& standin);

}

#endif

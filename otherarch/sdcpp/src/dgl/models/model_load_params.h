#ifndef __SD_DGL_MODELS_MODEL_LOAD_PARAMS_H__
#define __SD_DGL_MODELS_MODEL_LOAD_PARAMS_H__

#include <string>

#include "model.h"
#include "stable-diffusion.h"

namespace sd::dgl::models {

    enum class OperatorMode { Auto,
                              On,
                              Off };

    // Sage variants, Int8, Sol, and Spark apply to diffusion models and use flash attention for unsupported
    // layers; other components use ModelLoadParams::fallback_attn_type.
    enum class AttnType { Auto,
                          Flash,
                          Sage,
                          Int8,
                          Off,
                          Sol,
                          Spark,
                          Sage1,
                          Sage2,
                          Sage2PlusPlus,
                          Sage3 };

    inline bool is_diffusion_attention(AttnType type) {
        return type != AttnType::Auto && type != AttnType::Flash && type != AttnType::Off;
    }

    struct ModelLoadParams {
        std::string path;
        std::string weights_override;
        SDVersion family = VERSION_COUNT;
        std::string family_from;
        std::string backend;
        std::string params_backend;
        std::string split_mode;
        sd_type_t wtype = SD_TYPE_COUNT;
        std::string tensor_type_rules;
        std::string model_args;
        AttnType attn_type = AttnType::Auto;
        // Attention mode for non-diffusion components.
        AttnType fallback_attn_type   = AttnType::Auto;
        OperatorMode conv_direct_mode = OperatorMode::Auto;
        bool linear_i8                = false;
        float conv_scale              = 0.f;
        float linear_scale            = 0.f;
        float attn_scale              = 0.f;
    };

}  // namespace sd::dgl::models

#endif  // __SD_DGL_MODELS_MODEL_LOAD_PARAMS_H__

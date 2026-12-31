#ifndef __SD_MODEL_DEFINITION_H__
#define __SD_MODEL_DEFINITION_H__

#include "core/option_types.h"

#include <limits>
#include <optional>
#include <string_view>
#include "model.h"
#include "stable-diffusion.h"

class TokenizerConfig;
struct VAE;
namespace sd::model_builders {
    struct Context;
    struct CoreRunners;
    struct VAEOptions;
}

struct ModelSamplingPolicy {
    prediction_t default_prediction         = EPS_PRED;
    float default_flow_shift                = std::numeric_limits<float>::infinity();
    sample_method_t default_sample_method   = EULER_A_SAMPLE_METHOD;
    scheduler_t default_scheduler           = DISCRETE_SCHEDULER;
    std::optional<int> default_sample_steps = std::nullopt;
    std::optional<float> default_txt_cfg    = std::nullopt;

    bool probe_v_prediction = false;

    prediction_t (*prediction_from_weights)(const String2TensorStorage&) = nullptr;
    float (*flow_shift_from_weights)(const String2TensorStorage&)        = nullptr;
};

struct ModelGeometry {
    int diffusion_down_factor = 8;
    int latent_channels       = 4;
    int image_channels        = 3;
};

struct ModelDefinition {
    SDVersion version = VERSION_COUNT;
    const char* name  = nullptr;
    const char* id    = nullptr;
    ModelTraits traits;
    ModelSamplingPolicy sampling;
    ModelGeometry geometry;
    void (*configure_vae)(const sd::model_builders::Context&, const sd::model_builders::VAEOptions&, VAE&)      = nullptr;
    bool (*build)(const sd::model_builders::Context&, const TokenizerConfig&, sd::model_builders::CoreRunners&) = nullptr;
};

const ModelDefinition* find_model_definition(SDVersion version);
const ModelDefinition* find_model_definition(std::string_view id);

#endif  // __SD_MODEL_DEFINITION_H__

#include "model_definition.h"

#include "conditioning/llm_conditioner.h"
#include "model/diffusion/nucleus_image.hpp"
#include "model_build_context.h"

static bool build_nucleus_image(const sd::model_builders::Context& ctx,
                                const TokenizerConfig& tokenizers,
                                sd::model_builders::CoreRunners& runners) {
    if (ctx.build_conditioner) {
        runners.conditioner = sd::make_llm_conditioner(ctx.backends.runtime_backend(SDBackendModule::TE),
                                                       ctx.tensor_storage_map, ctx.version, false,
                                                       ctx.weight_manager, tokenizers);
    }
    if (ctx.build_diffusion) {
        runners.diffusion = std::make_shared<NucleusImage::NucleusImageRunner>(ctx.backends.runtime_backend(SDBackendModule::DIFFUSION),
                                                                               ctx.tensor_storage_map, "model.diffusion_model", ctx.weight_manager);
    }
    return true;
}

const std::vector<ModelDefinition>& nucleus_image_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        ModelDefinition definition;
        definition.version                        = VERSION_NUCLEUS_IMAGE;
        definition.geometry                       = {1, 16, 3};
        definition.name                           = "Nucleus-Image";
        definition.id                             = "nucleus_image";
        definition.traits.is_dit                  = true;
        definition.traits.vae_kind                = ModelVAEKind::WAN;
        definition.traits.video_tae               = true;
        definition.sampling                       = {FLOW_PRED, 1.f};
        definition.sampling.default_sample_method = EULER_SAMPLE_METHOD;
        definition.sampling.default_scheduler     = DISCRETE_SCHEDULER;
        definition.build                          = build_nucleus_image;
        return std::vector<ModelDefinition>{std::move(definition)};
    }();
    return definitions;
}

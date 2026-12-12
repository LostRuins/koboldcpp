#include "model/diffusion/ideogram4.hpp"
#include "conditioning/llm_conditioner.h"
#include "model_build_context.h"
#include "model_definition.h"

static bool build_ideogram4(const sd::model_builders::Context& ctx, const TokenizerConfig& tokenizers, sd::model_builders::CoreRunners& result) {
    const auto& tensor_storage_map = ctx.tensor_storage_map;
    const auto version             = ctx.version;
    const auto& weight_manager     = ctx.weight_manager;
    if (ctx.build_conditioner) {
        result.conditioner = sd::make_llm_conditioner(ctx.backends.runtime_backend(SDBackendModule::TE),
                                                      tensor_storage_map,
                                                      version,
                                                      false,
                                                      weight_manager,
                                                      tokenizers);
    }
    if (ctx.build_diffusion) {
        result.diffusion = std::make_shared<Ideogram4::Ideogram4Runner>(ctx.backends.runtime_backend(SDBackendModule::DIFFUSION),
                                                                        tensor_storage_map,
                                                                        "model.diffusion_model",
                                                                        weight_manager,
                                                                        version);
    }
    return true;
}

const std::vector<ModelDefinition>& ideogram4_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        std::vector<ModelDefinition> result;
        ModelDefinition definition;
        definition.version                        = VERSION_IDEOGRAM4;
        definition.geometry                       = {1, 128, 3};
        definition.name                           = "Ideogram 4";
        definition.id                             = "ideogram4";
        definition.traits.is_dit                  = true;
        definition.traits.vae_kind                = ModelVAEKind::FLUX2;
        definition.sampling                       = {FLOW_PRED, 1.0f};
        definition.sampling.default_sample_method = EULER_SAMPLE_METHOD;
        definition.sampling.default_scheduler     = LOGIT_NORMAL_SCHEDULER;
        definition.build                          = build_ideogram4;
        result.push_back(definition);

        definition.version                       = VERSION_IDEOGRAM4_6;
        definition.name                          = "Ideogram 4.6";
        definition.id                            = "ideogram4_6";
        definition.sampling.default_sample_steps = 12;
        definition.sampling.default_txt_cfg      = 1.f;
        result.push_back(definition);
        return result;
    }();
    return definitions;
}

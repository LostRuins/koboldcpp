#include "model/diffusion/kandinsky_imagesr.hpp"
#include "model_build_context.h"
#include "model_definition.h"

static bool build_kandinsky_imagesr(const sd::model_builders::Context& ctx, const TokenizerConfig&, sd::model_builders::CoreRunners& runners) {
    if (!ctx.build_diffusion || ctx.build_conditioner)
        return false;
    runners.diffusion = std::make_shared<KandinskyImageSR::Runner>(ctx.backends.runtime_backend(SDBackendModule::DIFFUSION),
                                                                   ctx.tensor_storage_map, ctx.weight_manager);
    return true;
}

const std::vector<ModelDefinition>& kandinsky_imagesr_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        ModelDefinition definition;
        definition.version                        = VERSION_KANDINSKY_IMAGESR;
        definition.name                           = "Kandinsky ImageSR 2.0";
        definition.id                             = "kandinsky_imagesr";
        definition.geometry                       = {2, 16, 3};
        definition.traits.is_dit                  = true;
        definition.sampling                       = {FLOW_PRED, 1.f};
        definition.sampling.default_sample_method = EULER_SAMPLE_METHOD;
        definition.build                          = build_kandinsky_imagesr;
        return std::vector<ModelDefinition>{definition};
    }();
    return definitions;
}

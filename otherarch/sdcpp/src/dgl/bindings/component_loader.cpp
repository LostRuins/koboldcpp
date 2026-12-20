#include "dgl/bindings/component_loader.h"

#include "core/util.h"
#include "dgl/context.h"
#include "dgl/models/animatediff.h"
#include "dgl/models/audio_encoder.h"
#include "dgl/models/audio_vae.h"
#include "dgl/models/control.h"
#include "dgl/models/diffusion_model.h"
#include "dgl/models/dit.h"
#include "dgl/models/ip_adapter.h"
#include "dgl/models/latent_upscaler.h"
#include "dgl/models/photomaker.h"
#include "dgl/models/pulid.h"
#include "dgl/models/text_encoder.h"
#include "dgl/models/vae.h"
#include "dgl/models/vision_encoder.h"
#include "model_definition.h"
#include "tokenizers/tokenizer_config.h"

namespace sd::dgl {
    static const char* string_option(const Values& args, const char* name) {
        auto found = args.find(name);
        return found == args.end() ? "" : found->second.scalar.get_ref<const std::string&>().c_str();
    }

    // attn_type wins once it is not auto; flash_attn_mode and sage_attn remain aliases and
    // are rejected when they ask for a different attention type. With sage_attn alone,
    // flash_attn_mode still applies to components without quantized attention.
    static void read_attn_type(const Values& args, models::ModelLoadParams& params) {
        using models::AttnType;
        static const std::map<std::string, AttnType> types{
            {"auto", AttnType::Auto}, {"flash", AttnType::Flash}, {"sage", AttnType::Sage},
            {"sage1", AttnType::Sage1}, {"sage2", AttnType::Sage2}, {"sage2++", AttnType::Sage2PlusPlus}, {"sage3", AttnType::Sage3},
            {"int8", AttnType::Int8}, {"i8", AttnType::Int8}, {"sol", AttnType::Sol}, {"spark", AttnType::Spark}, {"off", AttnType::Off}};
        const auto attn_type = types.at(trim(get_string(args, "attn_type")));
        const auto flash_arg = trim(get_string(args, "flash_attn_mode"));
        const bool sage      = get_bool(args, "sage_attn");
        const auto flash     = flash_arg == "auto" ? AttnType::Auto : flash_arg == "on" ? AttnType::Flash
                                                                                        : AttnType::Off;
        if (attn_type == AttnType::Auto) {
            params.attn_type          = sage ? AttnType::Sage : flash;
            params.fallback_attn_type = flash;
            return;
        }
        const bool flash_fallback = models::is_diffusion_attention(attn_type);
        if ((sage && attn_type != AttnType::Sage) || (flash != AttnType::Auto && flash != attn_type && !(flash_fallback && flash == AttnType::Flash)))
            throw std::runtime_error("attn_type conflicts with flash_attn_mode or sage_attn");
        params.attn_type          = attn_type;
        params.fallback_attn_type = flash;
    }

    static models::ModelLoadParams read_model_params(const Values& args) {
        models::ModelLoadParams params;
        const auto family = get_string(args, "family");
        if (family != "auto") {
            const auto* definition = find_model_definition(family);
            if (!definition)
                throw std::runtime_error("unknown component family '" + family + "'");
            params.family = definition->version;
        }
        params.family_from       = string_option(args, "family_from");
        params.path              = get_string(args, "path");
        params.backend           = get_string(args, "backend");
        params.params_backend    = get_string(args, "params_backend");
        params.split_mode        = get_string(args, "split_mode");
        params.model_args        = get_string(args, "model_args");
        params.tensor_type_rules = get_string(args, "tensor_type_rules");
        static const std::map<std::string, models::OperatorMode> modes{
            {"auto", models::OperatorMode::Auto}, {"on", models::OperatorMode::On}, {"off", models::OperatorMode::Off}};
        read_attn_type(args, params);
        params.conv_direct_mode = modes.at(trim(get_string(args, "conv_direct_mode")));
        params.linear_i8        = get_string(args, "linear_type") == "i8";
        params.conv_scale       = float(get_number(args, "conv_scale"));
        params.linear_scale     = float(get_number(args, "linear_scale"));
        params.attn_scale       = float(get_number(args, "attn_scale"));
        if (get_string(args, "wtype") != "auto") {
            params.wtype = str_to_sd_type(string_option(args, "wtype"));
            if (params.wtype == SD_TYPE_COUNT)
                throw std::runtime_error("unknown weight type");
        }
        return params;
    }

    static nlohmann::json normalized_model_params(models::ModelLoadParams& params, PreparedResource& prepared) {
        prepared.revision     = nlohmann::json::object();
        params.path           = file_key(params.path, prepared.revision);
        params.family_from    = file_key(params.family_from, prepared.revision);
        params.backend        = trim(params.backend);
        params.params_backend = trim(params.params_backend);
        params.split_mode     = trim(params.split_mode);
        for (float* scale : {&params.conv_scale, &params.linear_scale, &params.attn_scale})
            if (*scale == 0.f)
                *scale = 0.f;
        return {
            {"path", params.path},
            {"family", int(params.family)},
            {"family_from", params.family_from},
            {"backend", params.backend},
            {"params_backend", params.params_backend},
            {"split_mode", params.split_mode},
            {"wtype", int(params.wtype)},
            {"tensor_type_rules", params.tensor_type_rules},
            {"model_args", params.model_args},
            {"attn_type", int(params.attn_type)},
            {"fallback_attn_type", int(params.fallback_attn_type)},
            {"conv_direct_mode", int(params.conv_direct_mode)},
            {"linear_i8", params.linear_i8},
            {"conv_scale", params.conv_scale},
            {"linear_scale", params.linear_scale},
            {"attn_scale", params.attn_scale},
        };
    }

    template <class T, class Params>
    static std::shared_ptr<T> load_model(ResourceLoadRequest& request, Params params, const std::string& path) {
        auto model = request.context.make_model<T>(request.weights_key);
        if (!model->init(std::move(params)))
            throw std::runtime_error("cannot load component from '" + path + "'");
        return model;
    }

    template <class T, class Params>
    static Value make_model(ResourceLoadRequest& request, Params params, const std::string& path) {
        return Value::object(load_model<T>(request, std::move(params), path));
    }

    PreparedResource load_dit(Values& args) {
        models::DiTLoadParams params{
            read_model_params(args),
        };
        PreparedResource prepared;
        prepared.key                     = normalized_model_params(params.model, prepared);
        params.model.weights_override    = file_key(get_string(args, "weights_override"), prepared.revision);
        prepared.key["weights_override"] = params.model.weights_override;
        prepared.load                    = [params = std::move(params)](ResourceLoadRequest& request) mutable {
            const auto path = params.model.path;
            auto model      = load_model<models::DiT>(request, std::move(params), path);
            return Value::object(std::make_shared<models::DiffusionModel>(models::DiffusionModel{std::move(model)}));
        };
        return prepared;
    }

    PreparedResource load_text_encoder(Values& args) {
        models::TextEncoderLoadParams params{
            read_model_params(args),
            TokenizerConfig(string_option(args, "tokenizer")),
            string_option(args, "vision_path"),
            string_option(args, "projection_path"),
            string_option(args, "connectors_path"),
            string_option(args, "t5_path"),
            string_option(args, "clip_l_path"),
            string_option(args, "clip_g_path"),
        };
        PreparedResource prepared;
        prepared.key = normalized_model_params(params.model, prepared);
        for (const auto& [name, member] : {std::pair{"vision_path", &models::TextEncoderLoadParams::vision_path},
                                           {"projection_path", &models::TextEncoderLoadParams::projection_path},
                                           {"connectors_path", &models::TextEncoderLoadParams::connectors_path},
                                           {"t5_path", &models::TextEncoderLoadParams::t5_path},
                                           {"clip_l_path", &models::TextEncoderLoadParams::clip_l_path},
                                           {"clip_g_path", &models::TextEncoderLoadParams::clip_g_path}}) {
            auto& path         = params.*member;
            path               = file_key(path, prepared.revision);
            prepared.key[name] = path;
        }
        auto paths = params.tokenizer.paths();
        for (auto& path : paths)
            path = file_key(path, prepared.revision);
        prepared.key["tokenizer"] = paths;
        params.tokenizer          = TokenizerConfig(std::move(paths));
        prepared.load             = [params = std::move(params)](ResourceLoadRequest& request) mutable {
            const auto path = params.model.path;
            return make_model<models::TextEncoder>(request, std::move(params), path);
        };
        return prepared;
    }

    PreparedResource load_vae(Values& args) {
        static const std::map<std::string, sd_vae_format_t> formats{
            {"auto", SD_VAE_FORMAT_AUTO},
            {"flux", SD_VAE_FORMAT_FLUX},
            {"sd3", SD_VAE_FORMAT_SD3},
            {"flux2", SD_VAE_FORMAT_FLUX2},
            {"wan", SD_VAE_FORMAT_WAN},
        };
        models::VAELoadParams params{
            read_model_params(args),
            formats.at(get_string(args, "vae_format")),
        };
        PreparedResource prepared;
        prepared.key           = normalized_model_params(params.model, prepared);
        prepared.key["format"] = int(params.format);
        prepared.load          = [params = std::move(params)](ResourceLoadRequest& request) mutable {
            const auto path = params.model.path;
            return make_model<models::VAE>(request, std::move(params), path);
        };
        return prepared;
    }

    PreparedResource load_tae(Values& args) {
        auto params            = read_model_params(args);
        const bool decode_only = get_bool(args, "decode_only");
        PreparedResource prepared;
        prepared.key                = normalized_model_params(params, prepared);
        prepared.key["decode_only"] = decode_only;
        prepared.load               = [params = std::move(params), decode_only](ResourceLoadRequest& request) mutable {
            auto model = request.context.make_model<models::VAE>(request.weights_key);
            if (!model->init_tae(std::move(params), decode_only))
                throw std::runtime_error("cannot load TAE");
            return Value::object(std::move(model));
        };
        return prepared;
    }

    template <class T>
    static PreparedResource prepare_model(Values& args) {
        auto params = read_model_params(args);
        PreparedResource prepared;
        prepared.key  = normalized_model_params(params, prepared);
        prepared.load = [params = std::move(params)](ResourceLoadRequest& request) mutable {
            const auto path = params.path;
            return make_model<T>(request, std::move(params), path);
        };
        return prepared;
    }

    PreparedResource load_controlnet(Values& args) {
        return prepare_model<models::ControlNet>(args);
    }

    PreparedResource load_vision_encoder(Values& args) {
        return prepare_model<models::VisionEncoder>(args);
    }

    PreparedResource load_audio_encoder(Values& args) {
        return prepare_model<models::AudioEncoder>(args);
    }

    PreparedResource load_audio_vae(Values& args) {
        return prepare_model<models::AudioVAE>(args);
    }

    PreparedResource load_ip_adapter(Values& args) {
        return prepare_model<models::IPAdapter>(args);
    }

    PreparedResource load_photomaker(Values& args) {
        return prepare_model<models::PhotoMaker>(args);
    }

    PreparedResource load_pulid(Values& args) {
        return prepare_model<models::PuLID>(args);
    }

    PreparedResource load_animatediff(Values& args) {
        return prepare_model<models::AnimateDiff>(args);
    }

    PreparedResource load_latent_upscaler(Values& args) {
        return prepare_model<models::LatentUpscaler>(args);
    }
}  // namespace sd::dgl

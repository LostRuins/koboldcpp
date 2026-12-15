#include "dgl/bindings/lora.h"

#include <cmath>

#include "core/file_access.h"
#include "dgl/context.h"
#include "dgl/executor.h"
#include "dgl/models/lora.h"

namespace sd::dgl {

    static std::shared_ptr<models::LoraFile> lora_file(std::string path) {
        require_file_access(path, SD_DGL_FILE_READ_MODEL);
        if (path.empty())
            throw std::runtime_error("LoRA path is empty");
        return std::make_shared<models::LoraFile>(models::LoraFile{std::move(path)});
    }

    static float finite_weight(double value) {
        const auto weight = float(value);
        if (!std::isfinite(weight))
            throw std::runtime_error("LoRA weight must be finite");
        return weight;
    }

    static float lora_weight(const Values& args) {
        return finite_weight(get_number(args, "weight"));
    }

    static std::shared_ptr<models::LoraConfig> lora_config(const Value& model, const Values& args) {
        auto config = model.loras ? std::make_shared<models::LoraConfig>(*model.loras)
                                  : std::make_shared<models::LoraConfig>();
        if (args.count("mode"))
            config->mode = str_to_lora_apply_mode(get_string(args, "mode").c_str());
        return config;
    }

    PreparedResource load_lora(Values& args) {
        PreparedResource prepared;
        prepared.revision = nlohmann::json::object();
        auto path         = file_key(get_string(args, "path"), prepared.revision);
        prepared.key      = {{"path", path}};
        prepared.load     = [path = std::move(path)](ResourceLoadRequest&) {
            return Value::object(lora_file(path));
        };
        return prepared;
    }

    PreparedResource load_loras(Values& args) {
        PreparedResource prepared;
        prepared.revision = nlohmann::json::object();
        std::vector<std::string> paths;
        for (const auto& item : args.at("paths").items)
            paths.push_back(file_key(item.scalar.get<std::string>(), prepared.revision));
        prepared.key  = {{"paths", paths}};
        prepared.load = [paths = std::move(paths)](ResourceLoadRequest&) {
            std::vector<Value> files;
            for (const auto& path : paths)
                files.push_back(Value::object(lora_file(path)));
            return Value::list(std::move(files), Kind::Lora);
        };
        return prepared;
    }

    Value apply_lora(Values& args, RunState& run) {
        const auto& model = args.at("model");
        auto config       = lora_config(model, args);
        config->bindings.push_back({args.at("lora").as<models::LoraFile>(), lora_weight(args)});
        return run.context.derive_model(model, std::move(config));
    }

    Value apply_loras(Values& args, RunState& run) {
        const auto& model   = args.at("model");
        const auto& loras   = args.at("loras").items;
        const auto& weights = args.at("weights").items;
        if (loras.size() != weights.size())
            throw std::runtime_error("apply_loras needs one weight per LoRA, got " + std::to_string(loras.size()) +
                                     " LoRAs and " + std::to_string(weights.size()) + " weights");
        if (loras.empty())
            return model;
        auto config              = lora_config(model, args);
        const bool require_match = get_bool(args, "require_match");
        for (size_t i = 0; i < loras.size(); ++i)
            config->bindings.push_back({loras[i].as<models::LoraFile>(), finite_weight(weights[i].scalar.get<double>()), require_match});
        return run.context.derive_model(model, std::move(config));
    }
}  // namespace sd::dgl

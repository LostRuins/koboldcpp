#ifndef __SD_MODEL_ADAPTER_LORA_HPP__
#define __SD_MODEL_ADAPTER_LORA_HPP__

#include <cmath>
#include <mutex>
#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#include "core/ggml_tensor_utils.h"
#include "core/util.h"
#include "json.hpp"
#include "model.h"
#include "model/adapter/lora_ops.h"
#include "model_loader.h"
#include "model_manager.h"
#include "name_conversion.h"

#define LORA_GRAPH_BASE_SIZE 10240

struct LoraModel : public GGMLRunner {
    std::string lora_id;
    float multiplier     = 1.0f;
    float metadata_alpha = -1.f;
    std::unordered_map<std::string, ggml_tensor*> lora_tensors;
    std::map<ggml_tensor*, ggml_tensor*> original_tensor_to_final_tensor;
    std::map<ggml_tensor*, ggml_tensor*> int8_merged_weights;
    std::map<ggml_tensor*, ggml_tensor*> int8_merge_status;
    std::set<std::string> applied_lora_tensors;
    std::set<std::string> swapped_lora_up_tensors;
    std::set<std::string> skipped_incompatible_lora_tensors;
    std::set<std::string> warned_incompatible_model_tensors;
    std::string file_path;
    ggml_backend_t params_backend              = nullptr;
    bool load_failed                           = false;
    bool applied                               = false;
    bool tensor_preprocessed                   = false;
    ModelLoader::FileId source_file            = 0;
    SDVersion source_version                   = VERSION_COUNT;
    ModelManager::ResidencyMode residency_mode = ModelManager::ResidencyMode::ParamBackend;
    bool params_follow_compute                 = false;
    std::vector<ggml_tensor*> registered_params;
    std::map<ggml_tensor*, float> scalar_values;

    typedef std::function<bool(const std::string&)> filter_t;

    const std::shared_ptr<ModelManager::ResourceHandle> weights;

    LoraModel(const std::string& id, ggml_backend_t backend, ggml_backend_t params, std::shared_ptr<ModelManager> manager, ModelLoader::FileId file, SDVersion version, ModelManager::ResidencyMode mode = ModelManager::ResidencyMode::ParamBackend, bool follow_compute = false)
        : LoraModel(id, backend, params, manager ? std::make_shared<ModelManager::ResourceHandle>(std::move(manager), 0) : nullptr, file, version, mode, follow_compute) {}

    LoraModel(const std::string& id, ggml_backend_t backend, ggml_backend_t params, std::shared_ptr<ModelManager::ResourceHandle> resource, ModelLoader::FileId file, SDVersion version, ModelManager::ResidencyMode mode = ModelManager::ResidencyMode::ParamBackend, bool follow_compute = false)
        : GGMLRunner(backend, resource), lora_id(id), params_backend(params), source_file(file), source_version(version), residency_mode(mode), params_follow_compute(follow_compute), weights(std::move(resource)) {
        load_failed = source_file == 0 || weights == nullptr || weights->loader().file_revision(source_file) == 0;
        if (!load_failed) {
            file_path = weights->loader().file_path(source_file);
        }
    }

    ~LoraModel() override {
        runner_end();
        if (weights) {
            GGML_ASSERT(weights->unregister_param_tensors(registered_params));
        }
    }

    std::string get_desc() override {
        return "lora";
    }

    ggml_backend_t backend() const { return runtime_backend; }

    void load_moss_edit_scales(const std::string& adapter_config) {
        try {
            const auto config = nlohmann::json::parse(adapter_config);
            if (config.value("format", "") != "moss-edit-lora" || config.value("format_version", 0) != 1)
                return;
            const auto modules = config.find("modules");
            if (modules == config.end() || !modules->is_object())
                return;
            for (const auto& [target, spec] : modules->items()) {
                const auto alpha = spec.find("alpha");
                if (alpha == spec.end() || !alpha->is_number())
                    continue;
                const float value = alpha->get<float>();
                if (!std::isfinite(value) || value < 0.f)
                    continue;

                auto name       = convert_tensor_name("lora." + target + ".scale", source_version);
                const auto base = name.substr(0, name.size() - (sizeof(".scale") - 1));
                const auto down = lora_tensors.find(base + ".lora_down");
                if (down == lora_tensors.end() || lora_tensors.count(name) || lora_tensors.count(base + ".alpha"))
                    continue;

                // Use the loaded linear tensor's rank and the same scale path as file-backed scalars.
                auto* scale = ggml_new_tensor_1d(params_ctx, GGML_TYPE_F32, 1);
                scale->data = &scalar_values.emplace(scale, value / down->second->ne[1]).first->second;
                lora_tensors.emplace(std::move(name), scale);
            }
        } catch (const nlohmann::json::exception& e) {
            LOG_WARN("invalid MOSS-Image Edit adapter_config in '%s': %s", file_path.c_str(), e.what());
        }
    }

    bool init_params(int n_threads, filter_t filter = nullptr) {
        if (!weights)
            return false;
        if (load_failed || !registered_params.empty())
            return false;
        weights->set_n_threads(n_threads);
        metadata_alpha      = -1.f;
        const auto metadata = weights->loader().file_metadata(source_file);
        const auto alpha    = metadata.find("alpha");
        // Converters that write "baked_scale" have already folded alpha / rank into lora_up.
        const bool baked_scale = metadata.count("baked_scale") != 0;
        if (alpha != metadata.end() && !baked_scale) {
            try {
                size_t parsed  = 0;
                metadata_alpha = std::stof(alpha->second, &parsed);
                if (parsed != alpha->second.size() || !std::isfinite(metadata_alpha) || metadata_alpha < 0.f) {
                    throw std::invalid_argument("invalid alpha");
                }
            } catch (const std::exception&) {
                LOG_ERROR("invalid LoRA alpha metadata '%s' in '%s'", alpha->second.c_str(), file_path.c_str());
                return false;
            }
            LOG_VERBOSE("LoRA '%s' uses metadata alpha %.6g when tensor alpha/scale is absent", file_path.c_str(), metadata_alpha);
        }
        if (sd_version_is_minimax_h3(source_version)) {
            for (const auto& entry : weights->loader().file_tensors(source_file)) {
                const auto name = convert_tensor_name(entry.first, VERSION_COUNT);
                if (ends_with(name, ".ff.net.0.proj.weight.lora_up")) {
                    // Diffusers SwiGLU stores [value, gate]; MiniMax-H3 uses [gate, value].
                    swapped_lora_up_tensors.insert(convert_tensor_name(entry.first, source_version));
                }
            }
        }
        const auto sources = weights->loader().file_tensors(source_file, source_version);
        std::map<std::string, ggml_tensor*> tensors;
        std::map<std::string, ggml_tensor*> scalars;
        std::set<std::string> scalar_names;
        for (const auto& [name, source] : sources) {
            if (filter && !filter(name))
                continue;
            const bool scalar  = source.nelements() == 1 && (ends_with(name, ".alpha") || ends_with(name, ".scale"));
            auto* tensor       = ggml_new_tensor(params_ctx, scalar ? GGML_TYPE_F32 : source.type, source.n_dims, source.ne);
            lora_tensors[name] = tensor;
            if (scalar) {
                tensor->data  = &scalar_values[tensor];
                scalars[name] = tensor;
                scalar_names.insert(name);
            } else {
                tensors[name] = tensor;
            }
        }
        // These values are consumed while constructing the graph, before weight preparation.
        if (!scalars.empty()) {
            auto callback = [&](const TensorStorage& source, ggml_tensor** dst) {
                auto found = scalars.find(source.name);
                *dst       = found == scalars.end() ? nullptr : found->second;
                return true;
            };
            if (!weights->loader().load_file_tensors(source_file, source_version, callback, scalar_names))
                return false;
        }
        const auto adapter_config = metadata.find("adapter_config");
        if (source_version == VERSION_MOSS_IMAGE && !baked_scale && metadata_alpha < 0.f && adapter_config != metadata.end())
            load_moss_edit_scales(adapter_config->second);
        if (!weights->register_param_tensors(ModelComponent::LoRA, tensors, residency_mode,
                                             runtime_backend, params_backend, nullptr, false, params_follow_compute,
                                             nullptr, source_file, source_version))
            return false;
        for (const auto& entry : tensors)
            registered_params.push_back(entry.second);
        return weights->validate_registered_tensors();
    }

    float scalar_value(ggml_tensor* tensor) const {
        auto found = scalar_values.find(tensor);
        return found != scalar_values.end() ? found->second : ggml_ext_backend_tensor_get_f32(tensor);
    }

    void release_loaded_tensors() {
        runner_end();
        if (weights) {
            GGML_ASSERT(weights->unregister_param_tensors(registered_params));
        }
        registered_params.clear();
        free_params_ctx();
        alloc_params_ctx();
        lora_tensors.clear();
        scalar_values.clear();
        original_tensor_to_final_tensor.clear();
        applied_lora_tensors.clear();
        swapped_lora_up_tensors.clear();
        metadata_alpha = -1.f;
        skipped_incompatible_lora_tensors.clear();
        warned_incompatible_model_tensors.clear();
        applied             = false;
        tensor_preprocessed = false;
    }

    static std::set<std::string> tensor_names(const std::map<std::string, ggml_tensor*>& model_tensors) {
        std::set<std::string> names;
        for (const auto& item : model_tensors) {
            names.insert(item.first);
        }
        return names;
    }

    void preprocess_lora_tensors(const std::set<std::string>& model_tensor_names) {
        if (tensor_preprocessed) {
            return;
        }
        tensor_preprocessed = true;
        // I really hate these hardcoded processes.
        if (model_tensor_names.find("cond_stage_model.1.transformer.text_model.encoder.layers.0.self_attn.in_proj.weight") != model_tensor_names.end()) {
            std::unordered_map<std::string, ggml_tensor*> new_lora_tensors;
            for (auto& [old_name, tensor] : lora_tensors) {
                std::string new_name = old_name;

                if (contains(new_name, "cond_stage_model.1.transformer.text_model.encoder.layers")) {
                    std::vector<std::pair<std::string, std::string>> qkv_name_map = {
                        {"self_attn.q_proj.weight", "self_attn.in_proj.weight"},
                        {"self_attn.q_proj.bias", "self_attn.in_proj.bias"},
                        {"self_attn.k_proj.weight", "self_attn.in_proj.weight.1"},
                        {"self_attn.k_proj.bias", "self_attn.in_proj.bias.1"},
                        {"self_attn.v_proj.weight", "self_attn.in_proj.weight.2"},
                        {"self_attn.v_proj.bias", "self_attn.in_proj.bias.2"},
                    };
                    for (auto kv : qkv_name_map) {
                        size_t pos = new_name.find(kv.first);
                        if (pos != std::string::npos) {
                            new_name.replace(pos, kv.first.size(), kv.second);
                        }
                    }
                }

                new_lora_tensors[new_name] = tensor;
            }

            lora_tensors = std::move(new_lora_tensors);
        }

        std::unordered_map<std::string, ggml_tensor*> new_lora_tensors;
        for (const auto& [old_name, tensor] : lora_tensors) {
            std::string new_name = old_name;
            if (starts_with(old_name, "lora.model.diffusion_model.transformer_blocks.")) {
                // Qwen Image 2.1 stores the gate before the projection in fused MLP weights.
                for (const auto& suffix : {std::string(".img_mlp.gate_layer.weight."), std::string(".img_mlp.proj.weight.")}) {
                    size_t pos = old_name.find(suffix);
                    if (pos == std::string::npos) {
                        continue;
                    }
                    std::string fused_name = old_name.substr(5, pos - 5) + ".img_mlp.gate_up.weight";
                    if (model_tensor_names.find(fused_name) != model_tensor_names.end()) {
                        new_name = "lora." + fused_name + (suffix == ".img_mlp.proj.weight." ? ".1." : ".") + old_name.substr(pos + suffix.size());
                    }
                    break;
                }
            }
            new_lora_tensors[new_name] = tensor;
        }
        lora_tensors = std::move(new_lora_tensors);
    }

    ggml_tensor* get_lora_weight_diff(const std::string& model_tensor_name, GGMLRunnerContext* runner_ctx) {
        auto ctx            = runner_ctx->ggml_ctx;
        ggml_tensor* updown = nullptr;
        int index           = 0;
        while (true) {
            std::string key;
            if (index == 0) {
                key = model_tensor_name;
            } else {
                key = model_tensor_name + "." + std::to_string(index);
            }

            std::string lora_down_name = "lora." + key + ".lora_down";
            std::string lora_up_name   = "lora." + key + ".lora_up";
            std::string lora_mid_name  = "lora." + key + ".lora_mid";
            std::string scale_name     = "lora." + key + ".scale";
            std::string alpha_name     = "lora." + key + ".alpha";

            ggml_tensor* lora_up   = nullptr;
            ggml_tensor* lora_mid  = nullptr;
            ggml_tensor* lora_down = nullptr;

            auto iter = lora_tensors.find(lora_up_name);
            if (iter != lora_tensors.end()) {
                lora_up = ggml_ext_cast_f32(runner_ctx, iter->second);
                if (swapped_lora_up_tensors.count(lora_up_name)) {
                    auto halves = ggml_ext_chunk(runner_ctx, lora_up, 2, 1);
                    lora_up     = ggml_concat(ctx, halves[1], halves[0], 1);
                }
            }

            iter = lora_tensors.find(lora_mid_name);
            if (iter != lora_tensors.end()) {
                lora_mid = ggml_ext_cast_f32(runner_ctx, iter->second);
            }

            iter = lora_tensors.find(lora_down_name);
            if (iter != lora_tensors.end()) {
                lora_down = ggml_ext_cast_f32(runner_ctx, iter->second);
            }

            if (lora_up == nullptr || lora_down == nullptr) {
                break;
            }

            applied_lora_tensors.insert(lora_up_name);
            applied_lora_tensors.insert(lora_down_name);

            if (lora_mid) {
                applied_lora_tensors.insert(lora_mid_name);
            }

            float scale_value = 1.0f;

            int64_t rank = lora_down->ne[ggml_n_dims(lora_down) - 1];
            scale_value  = metadata_alpha >= 0.f ? metadata_alpha / rank : 1.f;
            iter         = lora_tensors.find(scale_name);
            if (iter != lora_tensors.end()) {
                scale_value = scalar_value(iter->second);
                applied_lora_tensors.insert(scale_name);
            } else {
                iter = lora_tensors.find(alpha_name);
                if (iter != lora_tensors.end()) {
                    float alpha = scalar_value(iter->second);
                    scale_value = alpha / rank;
                    // LOG_VERBOSE("rank %s %ld %.2f %.2f", alpha_name.c_str(), rank, alpha, scale_value);
                    applied_lora_tensors.insert(alpha_name);
                }
            }
            scale_value *= multiplier;

            auto curr_updown = ggml_ext_merge_lora(runner_ctx, lora_down, lora_up, lora_mid);
            curr_updown      = ggml_ext_scale(runner_ctx, curr_updown, scale_value, true);

            if (updown == nullptr) {
                updown = curr_updown;
            } else {
                updown = ggml_concat(ctx, updown, curr_updown, ggml_n_dims(updown) - 1);
            }

            index++;
        }
        return updown;
    }

    ggml_tensor* get_raw_weight_diff(const std::string& model_tensor_name, GGMLRunnerContext* runner_ctx) {
        auto ctx            = runner_ctx->ggml_ctx;
        ggml_tensor* updown = nullptr;
        int index           = 0;
        while (true) {
            std::string key;
            if (index == 0) {
                key = model_tensor_name;
            } else {
                key = model_tensor_name + "." + std::to_string(index);
            }

            std::string diff_name = "lora." + key + ".diff";

            ggml_tensor* curr_updown = nullptr;

            auto iter = lora_tensors.find(diff_name);
            if (iter != lora_tensors.end()) {
                curr_updown = ggml_ext_cast_f32(runner_ctx, iter->second);
            } else {
                break;
            }

            applied_lora_tensors.insert(diff_name);

            float scale_value = 1.0f;
            scale_value *= multiplier;

            curr_updown = ggml_ext_scale(runner_ctx, curr_updown, scale_value, true);

            if (updown == nullptr) {
                updown = curr_updown;
            } else {
                updown = ggml_concat(ctx, updown, curr_updown, ggml_n_dims(updown) - 1);
            }

            index++;
        }
        return updown;
    }

    ggml_tensor* get_loha_weight_diff(const std::string& model_tensor_name, GGMLRunnerContext* runner_ctx) {
        auto ctx            = runner_ctx->ggml_ctx;
        ggml_tensor* updown = nullptr;
        int index           = 0;
        while (true) {
            std::string key;
            if (index == 0) {
                key = model_tensor_name;
            } else {
                key = model_tensor_name + "." + std::to_string(index);
            }
            std::string hada_1_down_name = "lora." + key + ".hada_w1_b";
            std::string hada_1_mid_name  = "lora." + key + ".hada_t1";
            std::string hada_1_up_name   = "lora." + key + ".hada_w1_a";
            std::string hada_2_down_name = "lora." + key + ".hada_w2_b";
            std::string hada_2_mid_name  = "lora." + key + ".hada_t2";
            std::string hada_2_up_name   = "lora." + key + ".hada_w2_a";
            std::string alpha_name       = "lora." + key + ".alpha";

            ggml_tensor* hada_1_mid  = nullptr;  // tau for tucker decomposition
            ggml_tensor* hada_1_up   = nullptr;
            ggml_tensor* hada_1_down = nullptr;

            ggml_tensor* hada_2_mid  = nullptr;  // tau for tucker decomposition
            ggml_tensor* hada_2_up   = nullptr;
            ggml_tensor* hada_2_down = nullptr;

            auto iter = lora_tensors.find(hada_1_down_name);
            if (iter != lora_tensors.end()) {
                hada_1_down = ggml_ext_cast_f32(runner_ctx, iter->second);
            }

            iter = lora_tensors.find(hada_1_up_name);
            if (iter != lora_tensors.end()) {
                hada_1_up = ggml_ext_cast_f32(runner_ctx, iter->second);
            }

            iter = lora_tensors.find(hada_1_mid_name);
            if (iter != lora_tensors.end()) {
                hada_1_mid = ggml_ext_cast_f32(runner_ctx, iter->second);
                if (hada_1_up != nullptr) {
                    hada_1_up = ggml_cont(ctx, ggml_transpose(ctx, hada_1_up));
                }
            }

            iter = lora_tensors.find(hada_2_down_name);
            if (iter != lora_tensors.end()) {
                hada_2_down = ggml_ext_cast_f32(runner_ctx, iter->second);
            }

            iter = lora_tensors.find(hada_2_up_name);
            if (iter != lora_tensors.end()) {
                hada_2_up = ggml_ext_cast_f32(runner_ctx, iter->second);
            }

            iter = lora_tensors.find(hada_2_mid_name);
            if (iter != lora_tensors.end()) {
                hada_2_mid = ggml_ext_cast_f32(runner_ctx, iter->second);
                if (hada_2_up != nullptr) {
                    hada_2_up = ggml_cont(ctx, ggml_transpose(ctx, hada_2_up));
                }
            }

            if (hada_1_up == nullptr || hada_1_down == nullptr || hada_2_up == nullptr || hada_2_down == nullptr) {
                break;
            }

            applied_lora_tensors.insert(hada_1_down_name);
            applied_lora_tensors.insert(hada_1_up_name);
            applied_lora_tensors.insert(hada_2_down_name);
            applied_lora_tensors.insert(hada_2_up_name);
            applied_lora_tensors.insert(alpha_name);

            if (hada_1_mid) {
                applied_lora_tensors.insert(hada_1_mid_name);
            }

            if (hada_2_mid) {
                applied_lora_tensors.insert(hada_2_mid_name);
            }

            float scale_value = 1.0f;

            // calc_scale
            // TODO: .dora_scale?
            int64_t rank = hada_1_down->ne[ggml_n_dims(hada_1_down) - 1];
            iter         = lora_tensors.find(alpha_name);
            if (iter != lora_tensors.end()) {
                float alpha = scalar_value(iter->second);
                scale_value = alpha / rank;
                applied_lora_tensors.insert(alpha_name);
            }
            scale_value *= multiplier;

            ggml_tensor* updown_1 = ggml_ext_merge_lora(runner_ctx, hada_1_down, hada_1_up, hada_1_mid);
            ggml_tensor* updown_2 = ggml_ext_merge_lora(runner_ctx, hada_2_down, hada_2_up, hada_2_mid);
            auto curr_updown      = ggml_mul_inplace(ctx, updown_1, updown_2);
            curr_updown           = ggml_ext_scale(runner_ctx, curr_updown, scale_value, true);
            if (updown == nullptr) {
                updown = curr_updown;
            } else {
                updown = ggml_concat(ctx, updown, curr_updown, ggml_n_dims(updown) - 1);
            }
            index++;
        }
        return updown;
    }

    ggml_tensor* get_lokr_weight_diff(const std::string& model_tensor_name, GGMLRunnerContext* runner_ctx) {
        auto ctx            = runner_ctx->ggml_ctx;
        ggml_tensor* updown = nullptr;
        int index           = 0;
        while (true) {
            std::string key;
            if (index == 0) {
                key = model_tensor_name;
            } else {
                key = model_tensor_name + "." + std::to_string(index);
            }
            std::string lokr_w1_name   = "lora." + key + ".lokr_w1";
            std::string lokr_w1_a_name = "lora." + key + ".lokr_w1_a";
            std::string lokr_w1_b_name = "lora." + key + ".lokr_w1_b";
            std::string lokr_w2_name   = "lora." + key + ".lokr_w2";
            std::string lokr_w2_a_name = "lora." + key + ".lokr_w2_a";
            std::string lokr_w2_b_name = "lora." + key + ".lokr_w2_b";
            std::string alpha_name     = "lora." + key + ".alpha";

            ggml_tensor* lokr_w1   = nullptr;
            ggml_tensor* lokr_w1_a = nullptr;
            ggml_tensor* lokr_w1_b = nullptr;
            ggml_tensor* lokr_w2   = nullptr;
            ggml_tensor* lokr_w2_a = nullptr;
            ggml_tensor* lokr_w2_b = nullptr;

            auto iter = lora_tensors.find(lokr_w1_name);
            if (iter != lora_tensors.end()) {
                lokr_w1 = ggml_ext_cast_f32(runner_ctx, iter->second);
            }

            iter = lora_tensors.find(lokr_w2_name);
            if (iter != lora_tensors.end()) {
                lokr_w2 = ggml_ext_cast_f32(runner_ctx, iter->second);
            }

            int64_t rank = 1;
            if (lokr_w1 == nullptr) {
                iter = lora_tensors.find(lokr_w1_a_name);
                if (iter != lora_tensors.end()) {
                    lokr_w1_a = ggml_ext_cast_f32(runner_ctx, iter->second);
                }

                iter = lora_tensors.find(lokr_w1_b_name);
                if (iter != lora_tensors.end()) {
                    lokr_w1_b = ggml_ext_cast_f32(runner_ctx, iter->second);
                }

                if (lokr_w1_a == nullptr || lokr_w1_b == nullptr) {
                    break;
                }

                rank = lokr_w1_b->ne[ggml_n_dims(lokr_w1_b) - 1];

                lokr_w1 = ggml_ext_merge_lora(runner_ctx, lokr_w1_b, lokr_w1_a);
            }

            if (lokr_w2 == nullptr) {
                iter = lora_tensors.find(lokr_w2_a_name);
                if (iter != lora_tensors.end()) {
                    lokr_w2_a = ggml_ext_cast_f32(runner_ctx, iter->second);
                }

                iter = lora_tensors.find(lokr_w2_b_name);
                if (iter != lora_tensors.end()) {
                    lokr_w2_b = ggml_ext_cast_f32(runner_ctx, iter->second);
                }

                if (lokr_w2_a == nullptr || lokr_w2_b == nullptr) {
                    break;
                }

                rank = lokr_w2_b->ne[ggml_n_dims(lokr_w2_b) - 1];

                lokr_w2 = ggml_ext_merge_lora(runner_ctx, lokr_w2_b, lokr_w2_a);
            }

            if (!lokr_w1_a) {
                applied_lora_tensors.insert(lokr_w1_name);
            } else {
                applied_lora_tensors.insert(lokr_w1_a_name);
                applied_lora_tensors.insert(lokr_w1_b_name);
            }

            if (!lokr_w2_a) {
                applied_lora_tensors.insert(lokr_w2_name);
            } else {
                applied_lora_tensors.insert(lokr_w2_a_name);
                applied_lora_tensors.insert(lokr_w2_b_name);
            }

            float scale_value = 1.0f;
            iter              = lora_tensors.find(alpha_name);
            if (iter != lora_tensors.end()) {
                float alpha = scalar_value(iter->second);
                scale_value = alpha / rank;
                applied_lora_tensors.insert(alpha_name);
            }

            if (rank == 1) {
                scale_value = 1.0f;
            }

            scale_value *= multiplier;

            auto curr_updown = ggml_ext_kronecker(runner_ctx, lokr_w1, lokr_w2);
            curr_updown      = ggml_ext_scale(runner_ctx, curr_updown, scale_value, true);

            if (updown == nullptr) {
                updown = curr_updown;
            } else {
                updown = ggml_concat(ctx, updown, curr_updown, ggml_n_dims(updown) - 1);
            }
            index++;
        }
        return updown;
    }

    ggml_tensor* get_weight_diff(const std::string& model_tensor_name,
                                 GGMLRunnerContext* runner_ctx,
                                 ggml_tensor* model_tensor,
                                 bool with_lora_and_lokr = true) {
        auto ctx = runner_ctx->ggml_ctx;
        // lora
        ggml_tensor* diff = nullptr;
        if (with_lora_and_lokr) {
            diff = get_lora_weight_diff(model_tensor_name, runner_ctx);
        }
        // diff
        if (diff == nullptr) {
            diff = get_raw_weight_diff(model_tensor_name, runner_ctx);
        }
        // loha
        if (diff == nullptr) {
            diff = get_loha_weight_diff(model_tensor_name, runner_ctx);
        }
        // lokr
        if (diff == nullptr && with_lora_and_lokr) {
            diff = get_lokr_weight_diff(model_tensor_name, runner_ctx);
        }
        if (diff != nullptr) {
            if (ggml_nelements(diff) < ggml_nelements(model_tensor)) {
                if (ggml_n_dims(diff) == 2 && ggml_n_dims(model_tensor) == 2 && diff->ne[0] == model_tensor->ne[0]) {
                    LOG_WARN("pad for %s", model_tensor_name.c_str());
                    auto pad_tensor = ggml_ext_zeros(runner_ctx, diff->ne[0], model_tensor->ne[1] - diff->ne[1], 1, 1);
                    diff            = ggml_concat(ctx, diff, pad_tensor, 1);
                }
            }

            if (ggml_nelements(diff) != ggml_nelements(model_tensor)) {
                const std::string lora_tensor_prefix = "lora." + model_tensor_name + ".";
                for (const auto& tensor_name : applied_lora_tensors) {
                    if (starts_with(tensor_name, lora_tensor_prefix)) {
                        skipped_incompatible_lora_tensors.insert(tensor_name);
                    }
                }
                if (warned_incompatible_model_tensors.insert(model_tensor_name).second) {
                    LOG_WARN("skip incompatible LoRA tensor |%s|: model shape = [%lld, %lld, %lld, %lld], LoRA shape = [%lld, %lld, %lld, %lld]",
                             model_tensor_name.c_str(),
                             static_cast<long long>(model_tensor->ne[0]),
                             static_cast<long long>(model_tensor->ne[1]),
                             static_cast<long long>(model_tensor->ne[2]),
                             static_cast<long long>(model_tensor->ne[3]),
                             static_cast<long long>(diff->ne[0]),
                             static_cast<long long>(diff->ne[1]),
                             static_cast<long long>(diff->ne[2]),
                             static_cast<long long>(diff->ne[3]));
                }
                return nullptr;
            }
            diff = ggml_reshape(ctx, diff, model_tensor);
        }
        return diff;
    }

    ggml_tensor* get_out_diff(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* x,
                              ggml_tensor* model_weight,
                              WeightAdapter::ForwardParams forward_params,
                              const std::string& model_tensor_name) {
        auto ctx              = runner_ctx->ggml_ctx;
        ggml_tensor* out_diff = nullptr;
        int index             = 0;

        std::vector<std::string> used_tensors;
        bool is_conv2d = forward_params.op_type == WeightAdapter::ForwardParams::op_type_t::OP_CONV2D;

        while (true) {
            std::string key;
            if (index == 0) {
                key = model_tensor_name;
            } else {
                key = model_tensor_name + "." + std::to_string(index);
            }

            std::string lokr_w1_name   = "lora." + key + ".lokr_w1";
            std::string lokr_w1_a_name = "lora." + key + ".lokr_w1_a";
            // if either of these is found, then we have a lokr lora
            auto iter   = lora_tensors.find(lokr_w1_name);
            auto iter_a = lora_tensors.find(lokr_w1_a_name);
            if (iter != lora_tensors.end() || iter_a != lora_tensors.end()) {
                std::string lokr_w1_b_name = "lora." + key + ".lokr_w1_b";
                std::string lokr_w2_name   = "lora." + key + ".lokr_w2";
                std::string lokr_w2_a_name = "lora." + key + ".lokr_w2_a";
                std::string lokr_w2_b_name = "lora." + key + ".lokr_w2_b";
                std::string alpha_name     = "lora." + key + ".alpha";

                ggml_tensor* lokr_w1   = nullptr;
                ggml_tensor* lokr_w1_a = nullptr;
                ggml_tensor* lokr_w1_b = nullptr;
                ggml_tensor* lokr_w2   = nullptr;
                ggml_tensor* lokr_w2_a = nullptr;
                ggml_tensor* lokr_w2_b = nullptr;

                if (iter != lora_tensors.end()) {
                    lokr_w1 = iter->second;
                }
                iter = iter_a;
                if (iter != lora_tensors.end()) {
                    lokr_w1_a = iter->second;
                }
                iter = lora_tensors.find(lokr_w1_b_name);
                if (iter != lora_tensors.end()) {
                    lokr_w1_b = iter->second;
                }

                iter = lora_tensors.find(lokr_w2_name);
                if (iter != lora_tensors.end()) {
                    lokr_w2 = iter->second;
                    if (is_conv2d && lokr_w2->type != GGML_TYPE_F16) {
                        lokr_w2 = ggml_cast(ctx, lokr_w2, GGML_TYPE_F16);
                    }
                }
                iter = lora_tensors.find(lokr_w2_a_name);
                if (iter != lora_tensors.end()) {
                    lokr_w2_a = iter->second;
                    if (is_conv2d && lokr_w2_a->type != GGML_TYPE_F16) {
                        lokr_w2_a = ggml_cast(ctx, lokr_w2_a, GGML_TYPE_F16);
                    }
                }
                iter = lora_tensors.find(lokr_w2_b_name);
                if (iter != lora_tensors.end()) {
                    lokr_w2_b = iter->second;
                    if (is_conv2d && lokr_w2_b->type != GGML_TYPE_F16) {
                        lokr_w2_b = ggml_cast(ctx, lokr_w2_b, GGML_TYPE_F16);
                    }
                }

                int rank = 1;
                if (lokr_w1_b) {
                    rank = (int)lokr_w1_b->ne[ggml_n_dims(lokr_w1_b) - 1];
                }
                if (lokr_w2_b) {
                    rank = (int)lokr_w2_b->ne[ggml_n_dims(lokr_w2_b) - 1];
                }

                float scale_value = 1.0f;
                iter              = lora_tensors.find(alpha_name);
                if (iter != lora_tensors.end()) {
                    float alpha = scalar_value(iter->second);
                    scale_value = alpha / rank;
                }

                if (rank == 1) {
                    scale_value = 1.0f;
                }
                scale_value *= multiplier;

                auto curr_out_diff = ggml_ext_lokr_forward(runner_ctx, x, lokr_w1, lokr_w1_a, lokr_w1_b, lokr_w2, lokr_w2_a, lokr_w2_b, is_conv2d, forward_params.conv2d, scale_value);
                if (out_diff == nullptr) {
                    out_diff = curr_out_diff;
                } else {
                    out_diff = ggml_concat(ctx, out_diff, curr_out_diff, 0);
                }

                if (lokr_w1) {
                    used_tensors.push_back(lokr_w1_name);
                }
                if (lokr_w1_a) {
                    used_tensors.push_back(lokr_w1_a_name);
                }
                if (lokr_w1_b) {
                    used_tensors.push_back(lokr_w1_b_name);
                }
                if (lokr_w2) {
                    used_tensors.push_back(lokr_w2_name);
                }
                if (lokr_w2_a) {
                    used_tensors.push_back(lokr_w2_a_name);
                }
                if (lokr_w2_b) {
                    used_tensors.push_back(lokr_w2_b_name);
                }
                if (iter != lora_tensors.end()) {
                    used_tensors.push_back(alpha_name);
                }

                index++;
                continue;
            }

            // not a lokr, normal lora path

            std::string lora_down_name = "lora." + key + ".lora_down";
            std::string lora_up_name   = "lora." + key + ".lora_up";
            std::string lora_mid_name  = "lora." + key + ".lora_mid";
            std::string scale_name     = "lora." + key + ".scale";
            std::string alpha_name     = "lora." + key + ".alpha";

            ggml_tensor* lora_up   = nullptr;
            ggml_tensor* lora_mid  = nullptr;
            ggml_tensor* lora_down = nullptr;

            iter = lora_tensors.find(lora_up_name);
            if (iter != lora_tensors.end()) {
                lora_up = iter->second;
                if (swapped_lora_up_tensors.count(lora_up_name)) {
                    auto halves = ggml_ext_chunk(runner_ctx, lora_up, 2, 1);
                    lora_up     = ggml_concat(ctx, halves[1], halves[0], 1);
                }
                if (is_conv2d && lora_up->type != GGML_TYPE_F16) {
                    lora_up = ggml_cast(ctx, lora_up, GGML_TYPE_F16);
                }
            }

            iter = lora_tensors.find(lora_mid_name);
            if (iter != lora_tensors.end()) {
                lora_mid = iter->second;
                if (is_conv2d && lora_mid->type != GGML_TYPE_F16) {
                    lora_mid = ggml_cast(ctx, lora_mid, GGML_TYPE_F16);
                }
            }

            iter = lora_tensors.find(lora_down_name);
            if (iter != lora_tensors.end()) {
                lora_down = iter->second;
                if (is_conv2d && lora_down->type != GGML_TYPE_F16) {
                    lora_down = ggml_cast(ctx, lora_down, GGML_TYPE_F16);
                }
            }

            if (lora_up == nullptr || lora_down == nullptr) {
                break;
            }

            if (!is_conv2d) {
                const int64_t down_in  = lora_down->ne[0];
                const int64_t down_out = lora_down->ne[1];
                const int64_t up_in    = lora_up->ne[0];

                bool compatible = down_in == model_weight->ne[0];
                if (lora_mid != nullptr) {
                    compatible = compatible &&
                                 lora_mid->ne[0] == down_out &&
                                 up_in == lora_mid->ne[1];
                } else {
                    compatible = compatible && up_in == down_out;
                }

                if (!compatible) {
                    skipped_incompatible_lora_tensors.insert(lora_down_name);
                    skipped_incompatible_lora_tensors.insert(lora_up_name);
                    if (lora_mid != nullptr) {
                        skipped_incompatible_lora_tensors.insert(lora_mid_name);
                    }
                    if (lora_tensors.find(scale_name) != lora_tensors.end()) {
                        skipped_incompatible_lora_tensors.insert(scale_name);
                    } else if (lora_tensors.find(alpha_name) != lora_tensors.end()) {
                        skipped_incompatible_lora_tensors.insert(alpha_name);
                    }
                    if (warned_incompatible_model_tensors.insert(model_tensor_name).second) {
                        LOG_WARN("skip incompatible LoRA tensor |%s|: model input dim = %lld, down shape = [%lld, %lld], up shape = [%lld, %lld]",
                                 model_tensor_name.c_str(),
                                 static_cast<long long>(model_weight->ne[0]),
                                 static_cast<long long>(down_in),
                                 static_cast<long long>(down_out),
                                 static_cast<long long>(up_in),
                                 static_cast<long long>(lora_up->ne[1]));
                    }
                    index++;
                    continue;
                }
            }

            float scale_value = 1.0f;
            std::string scale_tensor_name;

            int64_t rank = lora_down->ne[ggml_n_dims(lora_down) - 1];
            scale_value  = metadata_alpha >= 0.f ? metadata_alpha / rank : 1.f;
            iter         = lora_tensors.find(scale_name);
            if (iter != lora_tensors.end()) {
                scale_value       = scalar_value(iter->second);
                scale_tensor_name = scale_name;
            } else {
                iter = lora_tensors.find(alpha_name);
                if (iter != lora_tensors.end()) {
                    float alpha       = scalar_value(iter->second);
                    scale_value       = alpha / rank;
                    scale_tensor_name = alpha_name;
                    // LOG_VERBOSE("rank %s %ld %.2f %.2f", alpha_name.c_str(), rank, alpha, scale_value);
                }
            }
            scale_value *= multiplier;

            ggml_tensor* lx;
            if (!is_conv2d) {
                lx = ggml_ext_linear(runner_ctx, x, lora_down, nullptr, forward_params.linear.force_prec_f32, forward_params.linear.scale);
                if (lora_mid) {
                    lx = ggml_ext_linear(runner_ctx, lx, lora_mid, nullptr, forward_params.linear.force_prec_f32, forward_params.linear.scale);
                }
                lx = ggml_ext_linear(runner_ctx, lx, lora_up, nullptr, forward_params.linear.force_prec_f32, forward_params.linear.scale);
            } else {  // OP_CONV2D
                lx = ggml_ext_conv_2d(runner_ctx,
                                      x,
                                      lora_down,
                                      nullptr,
                                      forward_params.conv2d.s0,
                                      forward_params.conv2d.s1,
                                      forward_params.conv2d.p0,
                                      forward_params.conv2d.p1,
                                      forward_params.conv2d.d0,
                                      forward_params.conv2d.d1,
                                      forward_params.conv2d.direct,
                                      forward_params.conv2d.circular_x,
                                      forward_params.conv2d.circular_y,
                                      forward_params.conv2d.scale);
                if (lora_mid) {
                    lx = ggml_ext_conv_2d(runner_ctx,
                                          lx,
                                          lora_mid,
                                          nullptr,
                                          1,
                                          1,
                                          0,
                                          0,
                                          1,
                                          1,
                                          forward_params.conv2d.direct,
                                          forward_params.conv2d.circular_x,
                                          forward_params.conv2d.circular_y,
                                          forward_params.conv2d.scale);
                }
                lx = ggml_ext_conv_2d(runner_ctx,
                                      lx,
                                      lora_up,
                                      nullptr,
                                      1,
                                      1,
                                      0,
                                      0,
                                      1,
                                      1,
                                      forward_params.conv2d.direct,
                                      forward_params.conv2d.circular_x,
                                      forward_params.conv2d.circular_y,
                                      forward_params.conv2d.scale);
            }

#ifndef SD_USE_UPSTREAM_GGML
            const bool fuse_scale = !is_conv2d && !lora_mid && !out_diff &&
                                    lx->op == GGML_OP_MUL_MAT && lx->type == GGML_TYPE_F32 &&
                                    lx->ne[0] == model_weight->ne[1] && ggml_is_contiguous(lx) &&
                                    sd_backend_is(runner_ctx->backend, "CUDA");
#else
            const bool fuse_scale = false;
#endif
            auto curr_out_diff = ggml_ext_scale(runner_ctx, lx, scale_value, !fuse_scale);
            if (out_diff == nullptr) {
                out_diff = curr_out_diff;
            } else {
                out_diff = ggml_concat(ctx, out_diff, curr_out_diff, is_conv2d ? 2 : 0);
            }

            used_tensors.push_back(lora_up_name);
            used_tensors.push_back(lora_down_name);
            if (lora_mid) {
                used_tensors.push_back(lora_mid_name);
            }
            if (!scale_tensor_name.empty()) {
                used_tensors.push_back(scale_tensor_name);
            }

            index++;
        }

        if (out_diff == nullptr)
            return nullptr;

        int64_t expected_out_dim = is_conv2d ? model_weight->ne[3] : model_weight->ne[1];
        int64_t actual_out_dim   = out_diff->ne[is_conv2d ? 2 : 0];

        if (actual_out_dim != expected_out_dim) {
            for (const auto& name : used_tensors) {
                skipped_incompatible_lora_tensors.insert(name);
            }
            if (warned_incompatible_model_tensors.insert(model_tensor_name).second) {
                LOG_WARN("skip incompatible LoRA tensors for |%s|: output dim %lld != model dim %lld",
                         model_tensor_name.c_str(), actual_out_dim, expected_out_dim);
            }
            return nullptr;
        }

        for (const auto& name : used_tensors) {
            applied_lora_tensors.insert(name);
        }

        return out_diff;
    }

    ggml_cgraph* build_lora_graph(const std::map<std::string, ggml_tensor*>& model_tensors,
                                  const std::set<std::string>& model_tensor_names,
                                  const std::map<ggml_tensor*, LoraInt8Weight>& int8_weights,
                                  uint32_t adapter_index) {
        const size_t lora_graph_size = LORA_GRAPH_BASE_SIZE + lora_tensors.size() * 10 + int8_weights.size() * 12;
        ggml_cgraph* gf              = ggml_new_graph_custom(compute_ctx, lora_graph_size, false);

        auto runner_ctx = get_context();
        preprocess_lora_tensors(model_tensor_names);

        original_tensor_to_final_tensor.clear();
        int8_merged_weights.clear();
        int8_merge_status.clear();

        for (auto it : model_tensors) {
            std::string model_tensor_name = it.first;
            ggml_tensor* model_tensor     = it.second;

            // lora
            ggml_tensor* diff = get_weight_diff(model_tensor_name, &runner_ctx, model_tensor);
            if (diff == nullptr) {
                continue;
            }
            auto int8 = int8_weights.find(model_tensor);
            if (int8 != int8_weights.end()) {
                if (diff->type != GGML_TYPE_F32)
                    diff = ggml_ext_cast_f32(&runner_ctx, diff);
                auto* merged = build_lora_int8_merge(compute_ctx, model_tensor, int8->second, diff, model_tensor_name, adapter_index);
                if (!merged) {
                    LOG_ERROR("invalid INT8 LoRA merge layout for '%s'", model_tensor_name.c_str());
                    return nullptr;
                }
                auto* status = append_lora_int8_writeback(compute_ctx, gf, runtime_backend, model_tensor, int8->second, merged);
                if (status) {
                    int8_merge_status[model_tensor] = status;
                } else {
                    ggml_set_output(merged);
                    ggml_build_forward_expand(gf, merged);
                    int8_merged_weights[model_tensor] = merged;
                }
                continue;
            }

            ggml_tensor* original_tensor = model_tensor;
            if (!sd_backend_is_cpu(runtime_backend) && ggml_backend_buffer_is_host(original_tensor->buffer)) {
                model_tensor = ggml_dup_tensor(compute_ctx, model_tensor);
                set_backend_tensor_data(model_tensor, original_tensor->data);
            }

            ggml_tensor* final_tensor;
            if (model_tensor->type != GGML_TYPE_F32 && model_tensor->type != GGML_TYPE_F16) {
#ifndef SD_USE_UPSTREAM_GGML
                if (model_tensor->type == GGML_TYPE_F8_E5M2) {
                    LOG_ERROR("LoRA mode 'merge' cannot write to %s weight '%s' on %s; use --lora-apply-mode forward",
                              ggml_type_name(model_tensor->type), model_tensor_name.c_str(), ggml_backend_name(runtime_backend));
                    return nullptr;
                }
#endif
                final_tensor = ggml_ext_cast_f32(&runner_ctx, model_tensor);
                final_tensor = ggml_add_inplace(compute_ctx, final_tensor, diff);
                final_tensor = ggml_cpy(compute_ctx, final_tensor, model_tensor);
                // GGML aborts the process if the backend can't write back to an allocated weight.
                if (model_tensor->buffer != nullptr && !ggml_backend_supports_op(runtime_backend, final_tensor)) {
                    LOG_ERROR("LoRA mode 'merge' cannot write to %s weight '%s' on %s; use --lora-apply-mode forward",
                              ggml_type_name(model_tensor->type), model_tensor_name.c_str(), ggml_backend_name(runtime_backend));
                    return nullptr;
                }
            } else {
                final_tensor = ggml_add_inplace(compute_ctx, model_tensor, diff);
                if (diff->type != model_tensor->type && !ggml_backend_supports_op(runtime_backend, final_tensor)) {
                    // Rounding the delta before adding can erase a representable result.
                    final_tensor = ggml_cast(compute_ctx, model_tensor, GGML_TYPE_F32);
                    final_tensor = ggml_add_inplace(compute_ctx, final_tensor, diff);
                    final_tensor = ggml_cpy(compute_ctx, final_tensor, model_tensor);
                }
            }
            ggml_build_forward_expand(gf, final_tensor);
            if (!sd_backend_is_cpu(runtime_backend) && ggml_backend_buffer_is_host(original_tensor->buffer)) {
                original_tensor_to_final_tensor[original_tensor] = final_tensor;
            }
        }
        return gf;
    }

    bool apply_batch(const std::map<std::string, ggml_tensor*>& model_tensors,
                     const std::set<std::string>& model_tensor_names,
                     int n_threads,
                     const std::map<ggml_tensor*, LoraInt8Weight>& int8_weights = {},
                     uint32_t adapter_index                                     = 0) {
        // Graph construction records matches even for a batch that fails and needs splitting.
        std::set<std::string> previous;
        previous.swap(applied_lora_tensors);
        auto get_graph = [&]() {
            return build_lora_graph(model_tensors, model_tensor_names, int8_weights, adapter_index);
        };
        auto read_outputs = [&]() {
            for (const auto& [weight, status] : int8_merge_status) {
                if (!check_lora_int8_merge(weight, status))
                    return false;
            }
            for (const auto& [weight, merged] : int8_merged_weights) {
                if (!commit_lora_int8_merge(weight, int8_weights.at(weight), merged))
                    return false;
            }
            for (const auto& item : original_tensor_to_final_tensor) {
                ggml_backend_tensor_copy(item.second, item.first);
            }
            return true;
        };
        const bool success = GGMLRunner::compute(get_graph, n_threads, false, true, read_outputs).has_value();
        if (!success) {
            if (device_capacity_failure() && capacity_failure_recoverable)
                LOG_DEBUG("LoRA graph did not fit in device memory");
            else
                LOG_ERROR("LoRA graph execution failed");
        } else {
            previous.merge(applied_lora_tensors);
        }
        applied_lora_tensors.swap(previous);
        int8_merged_weights.clear();
        int8_merge_status.clear();
        original_tensor_to_final_tensor.clear();
        runner_end();
        return success;
    }

    bool apply(const std::map<std::string, ggml_tensor*>& model_tensors, SDVersion, int n_threads, bool warn_unused = true) {
        applied_lora_tensors.clear();
        if (!apply_batch(model_tensors, tensor_names(model_tensors), n_threads))
            return false;
        stat(!warn_unused);
        return true;
    }

    void stat(bool allow_unused, const char* component = nullptr) {
        size_t total_lora_tensors_count   = 0;
        size_t applied_lora_tensors_count = 0;
        size_t skipped_lora_tensors_count = 0;

        for (auto& kv : lora_tensors) {
            total_lora_tensors_count++;
            if (skipped_incompatible_lora_tensors.find(kv.first) != skipped_incompatible_lora_tensors.end()) {
                skipped_lora_tensors_count++;
            } else if (applied_lora_tensors.find(kv.first) == applied_lora_tensors.end()) {
                if (!allow_unused) {
                    LOG_WARN("unused lora tensor |%s|", kv.first.c_str());
                    //print_ggml_tensor(kv.second, true);
                }
            } else {
                applied_lora_tensors_count++;
            }
        }
        const std::string prefix             = component ? std::string(component) + ": " : "";
        size_t compatible_lora_tensors_count = total_lora_tensors_count - skipped_lora_tensors_count;
        if (!allow_unused && applied_lora_tensors_count != compatible_lora_tensors_count) {
            LOG_WARN("Only (%zu / %zu) LoRA tensors have been applied, lora_file_path = %s",
                     applied_lora_tensors_count, compatible_lora_tensors_count, file_path.c_str());
        } else {
            LOG_INFO("%s(%zu / %zu) LoRA tensors have been applied, lora_file_path = %s",
                     prefix.c_str(), applied_lora_tensors_count, compatible_lora_tensors_count, file_path.c_str());
        }
        if (skipped_lora_tensors_count > 0) {
            LOG_WARN("%s(%zu / %zu) incompatible LoRA tensors have been skipped, lora_file_path = %s",
                     prefix.c_str(), skipped_lora_tensors_count, total_lora_tensors_count, file_path.c_str());
        }
    }
};

struct MultiLoraAdapter : public WeightAdapter {
protected:
    std::vector<std::shared_ptr<LoraModel>> lora_models;

    static ggml_tensor* add_out_diff(ggml_context* ctx, ggml_tensor* output, ggml_tensor* diff) {
        if (diff->op == GGML_OP_SCALE && !diff->view_src && diff->src[0]->op == GGML_OP_MUL_MAT &&
            output->type == GGML_TYPE_F32 && ggml_is_contiguous(output) && ggml_are_same_shape(output, diff)) {
            return ggml_add(ctx, output, diff);
        }
        return ggml_add_inplace(ctx, output, diff);
    }

public:
    explicit MultiLoraAdapter(const std::vector<std::shared_ptr<LoraModel>>& lora_models)
        : lora_models(lora_models) {
    }

    ggml_tensor* patch_weight(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* weight,
                              const std::string& weight_name,
                              bool with_lora_and_lokr) {
        auto ctx = runner_ctx->ggml_ctx;
        for (auto& lora_model : lora_models) {
            ggml_tensor* diff = lora_model->get_weight_diff(weight_name, runner_ctx, weight, with_lora_and_lokr);
            if (diff == nullptr) {
                continue;
            }

            if (weight->type != GGML_TYPE_F32 && weight->type != GGML_TYPE_F16) {
                weight = ggml_ext_cast_f32(runner_ctx, weight);
            }
            weight = ggml_add(ctx, weight, diff);
        }
        return weight;
    }

    ggml_tensor* patch_weight(GGMLRunnerContext* runner_ctx,
                              ggml_tensor* weight,
                              const std::string& weight_name) override {
        return patch_weight(runner_ctx, weight, weight_name, true);
    }

    ggml_tensor* forward_with_lora(GGMLRunnerContext* runner_ctx,
                                   ggml_tensor* x,
                                   ggml_tensor* w,
                                   ggml_tensor* b,
                                   const std::string& prefix,
                                   WeightAdapter::ForwardParams forward_params) override {
        auto ctx = runner_ctx->ggml_ctx;
        w        = patch_weight(runner_ctx, w, prefix + "weight", false);
        if (b) {
            b = patch_weight(runner_ctx, b, prefix + "bias", false);
        }
        ggml_tensor* out;
        if (forward_params.op_type == ForwardParams::op_type_t::OP_LINEAR) {
            out = ggml_ext_linear(runner_ctx, x, w, b, forward_params.linear.force_prec_f32, forward_params.linear.scale);
        } else {  // OP_CONV2D
            out = ggml_ext_conv_2d(runner_ctx,
                                   x,
                                   w,
                                   b,
                                   forward_params.conv2d.s0,
                                   forward_params.conv2d.s1,
                                   forward_params.conv2d.p0,
                                   forward_params.conv2d.p1,
                                   forward_params.conv2d.d0,
                                   forward_params.conv2d.d1,
                                   forward_params.conv2d.direct,
                                   forward_params.conv2d.circular_x,
                                   forward_params.conv2d.circular_y,
                                   forward_params.conv2d.scale);
        }
        for (auto& lora_model : lora_models) {
            ggml_tensor* out_diff = lora_model->get_out_diff(runner_ctx, x, w, forward_params, prefix + "weight");
            if (out_diff == nullptr) {
                continue;
            }
            out = add_out_diff(ctx, out, out_diff);
        }
        return out;
    }

    ggml_tensor* add_lora_to_output(GGMLRunnerContext* runner_ctx,
                                    ggml_tensor* x,
                                    ggml_tensor* w,
                                    ggml_tensor* output,
                                    const std::string& prefix,
                                    WeightAdapter::ForwardParams forward_params) override {
        auto ctx = runner_ctx->ggml_ctx;
        // Packed INT4 stores half the logical input width. Adapter shape checks
        // and reshapes need the logical weight dimensions, without decoding it.
        ggml_tensor logical_weight = *w;
        if (forward_params.op_type == WeightAdapter::ForwardParams::op_type_t::OP_LINEAR &&
            w->type == GGML_TYPE_I8 && x->ne[0] == 2 * w->ne[0]) {
            logical_weight.ne[0] = x->ne[0];
            for (int i = 1; i < GGML_MAX_DIMS; ++i)
                logical_weight.nb[i] = logical_weight.nb[i - 1] * logical_weight.ne[i - 1];
            w = &logical_weight;
        }
        for (auto& lora_model : lora_models) {
            ggml_tensor* weight_diff = lora_model->get_weight_diff(prefix + "weight", runner_ctx, w, false);
            if (weight_diff != nullptr) {
                GGML_ASSERT(forward_params.op_type == ForwardParams::op_type_t::OP_LINEAR);
                ggml_tensor* out_diff = ggml_ext_linear(runner_ctx,
                                                        x,
                                                        weight_diff,
                                                        nullptr,
                                                        forward_params.linear.force_prec_f32,
                                                        forward_params.linear.scale);
                output                = ggml_add_inplace(ctx, output, out_diff);
            }

            ggml_tensor* out_diff = lora_model->get_out_diff(runner_ctx, x, w, forward_params, prefix + "weight");
            if (out_diff != nullptr) {
                output = add_out_diff(ctx, output, out_diff);
            }
        }
        return output;
    }

    size_t get_extra_graph_size() override {
        size_t lora_tensor_num = 0;
        for (auto& lora_model : lora_models) {
            lora_tensor_num += lora_model->lora_tensors.size();
        }
        return LORA_GRAPH_BASE_SIZE + lora_tensor_num * 10;
    }
};

#endif  // __SD_MODEL_ADAPTER_LORA_HPP__

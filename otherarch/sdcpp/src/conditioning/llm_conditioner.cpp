#include "conditioning/llm_conditioner.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <iomanip>
#include <iterator>
#include <limits>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "conditioning/conditioner.h"
#include "conditioning/prompt_templates.h"
#include "core/image_geometry.h"
#include "core/image_tensor.h"
#include "core/util.h"
#include "json.hpp"
#include "model/te/clipproj_connector.hpp"
#include "model/te/llm.hpp"
#include "model/te/ph3_image_connector.hpp"
#include "model/te/t5.hpp"
#include "tokenizers/mistral_tokenizer.h"
#include "tokenizers/qwen2_tokenizer.h"
#include "tokenizers/tokenizer_config.h"

struct LLMEmbedder : public Conditioner {
    bool supports_prompt_formatting() const override { return true; }

    SDVersion version;
    std::shared_ptr<Tokenizer> tokenizer;
    std::shared_ptr<LLM::LLMRunner> llm;
    std::shared_ptr<T5Runner> byt5;
    std::shared_ptr<PH3ImageTextConnectorRunner> ph3_connector;
    std::shared_ptr<ClipProjConnectorRunner> clipproj_connector;

    bool supports_prompt_images() const override {
        return llm->supports_prompt_images();
    }

    size_t max_reference_images() const override {
        if (!llm->enable_vision)
            return 0;
        return sd_version_is_minimax_h3(version) || sd_version_is_lingbot_video(version) ||
                       sd_version_is_qwen_image(version) || sd_version_is_mage_flow(version) ||
                       sd_version_is_boogu_image(version) || sd_version_is_krea2(version) || sd_version_is_longcat(version) ||
                       version == VERSION_MOSS_IMAGE
                   ? std::numeric_limits<size_t>::max()
                   : 0;
    }

    bool supports_multimodal_prompt() const override {
        return llm->enable_vision && sd_version_is_minimax_h3(version) &&
               version != VERSION_MINIMAX_H3_IMAGE && version != VERSION_P_H3_IMAGE;
    }

    LLMEmbedder(ggml_backend_t backend,
                const String2TensorStorage& tensor_storage_map,
                SDVersion version,
                bool enable_vision,
                std::shared_ptr<RunnerWeightManager> weight_manager,
                const TokenizerConfig& tokenizers)
        : version(version) {
        if (!tokenizers.has(TokenizerConfig::MAIN)) {
            if (sd_version_is_lens(version)) {
                throw std::runtime_error("Lens requires an external GPT-OSS tokenizer.json; pass --tokenizer FILE or set the tokenizer context option");
            }
            if (sd_version_is_pid(version)) {
                throw std::runtime_error("PiD requires an external Gemma 2 tokenizer.json; pass --tokenizer FILE or set the tokenizer context option");
            }
            if (version == VERSION_MOSS_IMAGE) {
                throw std::runtime_error("MOSS-Image requires the official Qwen3.5 tokenizer.json; pass --tokenizer FILE or set the tokenizer context option");
            }
        }
        LLM::LLMArch arch = LLM::LLMArch::QWEN2_5_VL;
        if (version == VERSION_FLUX2) {
            arch = LLM::LLMArch::MISTRAL_SMALL_3_2;
        } else if (sd_version_is_ernie_image(version)) {
            arch = LLM::LLMArch::MINISTRAL_3_3B;
        } else if (sd_version_is_lens(version)) {
            arch = LLM::LLMArch::GPT_OSS_20B;
        } else if (sd_version_is_pid(version)) {
            arch = LLM::LLMArch::GEMMA2_2B;
        } else if (version == VERSION_FIBO2 ||
                   version == VERSION_QWEN_IMAGE_2_1 ||
                   version == VERSION_NUCLEUS_IMAGE ||
                   sd_version_is_flux3(version) ||
                   sd_version_is_lingbot_video(version) ||
                   sd_version_is_ideogram4(version) ||
                   sd_version_is_boogu_image(version) ||
                   sd_version_is_sefi_image(version) ||
                   sd_version_is_krea2(version) ||
                   sd_version_is_minimax_h3(version) ||
                   sd_version_is_mage_flow(version) ||
                   version == VERSION_IRIS) {
            arch = LLM::LLMArch::QWEN3_VL;
        } else if (sd_version_is_z_image(version) || sd_version_is_z_image_l2p(version) || version == VERSION_OVIS_IMAGE || version == VERSION_FLUX2_KLEIN) {
            arch = LLM::LLMArch::QWEN3;
        } else if (version == VERSION_MOSS_IMAGE) {
            arch = LLM::LLMArch::QWEN3_5;
        }
        if (arch == LLM::LLMArch::QWEN2_5_VL || arch == LLM::LLMArch::QWEN3_VL || arch == LLM::LLMArch::QWEN3_5) {
            for (const auto& entry : tensor_storage_map) {
                if (starts_with(entry.first, "text_encoders.llm.visual.")) {
                    enable_vision = true;
                    break;
                }
            }
        }
        llm = std::make_shared<LLM::LLMRunner>(arch,
                                               backend,
                                               tensor_storage_map,
                                               "text_encoders.llm",
                                               enable_vision,
                                               weight_manager);
        if (sd_version_is_minimax_h3(version)) {
            const bool has_ph3_connector      = tensor_storage_map.count(std::string(PH3ImageTextConnectorRunner::prefix) + ".proj.weight") != 0;
            const bool has_clipproj_connector = tensor_storage_map.count(std::string(ClipProjConnectorRunner::prefix) + ".mean_in") != 0;
            if (has_ph3_connector) {
                if (llm->config.num_layers != 36 || llm->config.hidden_size != 2560) {
                    throw std::runtime_error("The P-H3-Image text connector requires the Qwen3-VL-4B text encoder");
                }
                ph3_connector = std::make_shared<PH3ImageTextConnectorRunner>(backend, tensor_storage_map, weight_manager);
            } else if (has_clipproj_connector) {
                clipproj_connector = std::make_shared<ClipProjConnectorRunner>(backend, llm->config.hidden_size, 5120, tensor_storage_map, weight_manager);
            } else if (llm->config.hidden_size == 2560) {
                throw std::runtime_error(
                    sd_format("%s with Qwen3-VL-4B requires a text connector; pass the P-H3-Image text connector "
                              "or a ClipProj projection with --embeddings-connectors, or use the MiniMax-H3 Qwen3-VL-32B text encoder",
                              sd_version_name(version)));
            } else if (llm->config.hidden_size == 4096) {
                throw std::runtime_error(
                    sd_format("%s with Qwen3-VL-8B requires a ClipProj text connector; "
                              "pass it with --embeddings-connectors or use the MiniMax-H3 Qwen3-VL-32B text encoder",
                              sd_version_name(version)));
            } else if (llm->config.hidden_size != 5120 || (llm->config.num_layers != 50 && llm->config.num_layers != 64)) {
                throw std::runtime_error(
                    sd_format("%s requires the MiniMax-H3 Qwen3-VL-32B text encoder or Qwen3-VL-4B with the P-H3-Image (or a ClipProj) text connector, or Qwen3-VL-8B with a ClipProj projection",
                              sd_version_name(version)));
            }
        }
        int pad_id = 151643;
        if (arch == LLM::LLMArch::MISTRAL_SMALL_3_2 || arch == LLM::LLMArch::MINISTRAL_3_3B) {
            pad_id = 11;
        } else if (arch == LLM::LLMArch::GPT_OSS_20B) {
            pad_id = 199999;
        } else if (arch == LLM::LLMArch::GEMMA2_2B) {
            pad_id = 0;
        } else if (arch == LLM::LLMArch::QWEN3_5) {
            pad_id = 248044;
        }
        tokenizer = tokenizers.create(TokenizerConfig::MAIN, llm->config.vocab_size, pad_id);
        if (!tokenizer) {
            if (arch == LLM::LLMArch::MISTRAL_SMALL_3_2 || arch == LLM::LLMArch::MINISTRAL_3_3B) {
                tokenizer = std::make_shared<MistralTokenizer>();
            } else {
                tokenizer = std::make_shared<Qwen2Tokenizer>();
            }
        }
        if (sd_version_is_hunyuan_video(version)) {
            const std::string byt5_prefix = "text_encoders.t5xxl.transformer";
            for (const auto& [name, _] : tensor_storage_map) {
                if (starts_with(name, byt5_prefix + ".")) {
                    byt5 = std::make_shared<T5Runner>(backend,
                                                      tensor_storage_map,
                                                      byt5_prefix,
                                                      false,
                                                      weight_manager);
                    break;
                }
            }
        }
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) override {
        llm->get_param_tensors(tensors, "text_encoders.llm");
        if (ph3_connector) {
            ph3_connector->get_param_tensors(tensors);
        }
        if (clipproj_connector) {
            clipproj_connector->get_param_tensors(tensors);
        }
        if (byt5) {
            byt5->get_param_tensors(tensors, "text_encoders.t5xxl.transformer");
        }
    }

    void get_param_tensor_ops(std::map<ggml_tensor*, enum ggml_op>& tensor_ops) override {
        llm->get_param_tensor_ops(tensor_ops);
    }

    void set_max_graph_vram_bytes(size_t max_vram_bytes) override {
        llm->set_max_graph_vram_bytes(max_vram_bytes);
        if (ph3_connector) {
            ph3_connector->set_max_graph_vram_bytes(max_vram_bytes);
        }
        if (clipproj_connector) {
            clipproj_connector->set_max_graph_vram_bytes(max_vram_bytes);
        }
        if (byt5) {
            byt5->set_max_graph_vram_bytes(max_vram_bytes);
        }
    }

    void set_runtime_backends(const std::vector<ggml_backend_t>& backends) override {
        llm->set_runtime_backends(backends);
        if (ph3_connector) {
            ph3_connector->set_runtime_backends(backends);
        }
        if (clipproj_connector) {
            clipproj_connector->set_runtime_backends(backends);
        }
        if (byt5) {
            byt5->set_runtime_backends(backends);
        }
    }

    void set_graph_cut_layer_split_enabled(bool enabled) override {
        if (llm) {
            llm->set_graph_cut_layer_split_enabled(enabled);
        }
        if (byt5) {
            byt5->set_graph_cut_layer_split_enabled(enabled);
        }
    }

    void set_graph_cut_layer_split_backend_vram_limits(const std::vector<size_t>& limits) override {
        if (llm) {
            llm->set_graph_cut_layer_split_backend_vram_limits(limits);
        }
        if (byt5) {
            byt5->set_graph_cut_layer_split_backend_vram_limits(limits);
        }
    }

    void get_layer_split_param_tensors(std::map<std::string, ggml_tensor*>& tensors) override {
        llm->get_param_tensors(tensors, "text_encoders.llm");
        if (byt5) {
            byt5->get_param_tensors(tensors, "text_encoders.t5xxl.transformer");
        }
    }

    void for_each_runner(const std::function<void(GGMLRunner&)>& visit) override {
        visit(*llm);
        if (ph3_connector) {
            visit(*ph3_connector);
        }
        if (clipproj_connector) {
            visit(*clipproj_connector);
        }
        if (byt5) {
            visit(*byt5);
        }
    }

    void set_scale_overrides(float linear_scale, float attn_scale) override {
        llm->set_scale_overrides(linear_scale, attn_scale);
        if (ph3_connector) {
            ph3_connector->set_scale_overrides(linear_scale, attn_scale);
        }
        if (clipproj_connector) {
            clipproj_connector->set_scale_overrides(linear_scale, attn_scale);
        }
        if (byt5) {
            byt5->set_scale_overrides(linear_scale, attn_scale);
        }
    }

    void set_weight_adapter(const std::shared_ptr<WeightAdapter>& adapter) override {
        if (ph3_connector) {
            ph3_connector->set_weight_adapter(adapter);
        }
        if (clipproj_connector) {
            clipproj_connector->set_weight_adapter(adapter);
        }
        if (llm) {
            llm->set_weight_adapter(adapter);
        }
        if (byt5) {
            byt5->set_weight_adapter(adapter);
        }
    }

    void runner_end() override {
        if (ph3_connector) {
            ph3_connector->runner_end();
        }
        if (clipproj_connector) {
            clipproj_connector->runner_end();
        }
        if (llm) {
            llm->runner_end();
        }
        if (byt5) {
            byt5->runner_end();
        }
    }

    static std::vector<std::pair<std::string, float>> parse_text_attention(const std::string& text,
                                                                           const std::pair<int, int>& attn_range,
                                                                           bool spell_quotes) {
        std::vector<std::pair<std::string, float>> parsed_attention;
        if (attn_range.first >= 0 && attn_range.second > 0) {
            if (attn_range.first > 0) {
                parsed_attention.emplace_back(text.substr(0, attn_range.first), 1.f);
            }
            if (attn_range.second - attn_range.first > 0) {
                auto new_parsed_attention = parse_prompt_attention(text.substr(attn_range.first, attn_range.second - attn_range.first));
                if (spell_quotes) {
                    new_parsed_attention = split_quotation_attention(new_parsed_attention);
                }
                parsed_attention.insert(parsed_attention.end(),
                                        new_parsed_attention.begin(),
                                        new_parsed_attention.end());
            }
            if (attn_range.second < text.size()) {
                parsed_attention.emplace_back(text.substr(attn_range.second), 1.f);
            }
        } else {
            parsed_attention.emplace_back(text, 1.f);
        }

        return parsed_attention;
    }

    std::tuple<std::vector<int>, std::vector<float>, std::vector<float>> tokenize(std::string text,
                                                                                  const std::pair<int, int>& attn_range,
                                                                                  size_t min_length                                                  = 0,
                                                                                  size_t max_length                                                  = 100000000,
                                                                                  bool spell_quotes                                                  = false,
                                                                                  const std::string& suffix                                          = "",
                                                                                  const std::vector<std::pair<int, sd::Tensor<float>>>& image_embeds = {}) {
        auto parsed_attention = parse_text_attention(text, attn_range, spell_quotes);

        {
            std::stringstream ss;
            ss << "[";
            for (const auto& item : parsed_attention) {
                ss << "['" << item.first << "', " << item.second << "], ";
            }
            ss << "]";
            LOG_VERBOSE("parse '%s' to %s", escape_newlines(text).c_str(), escape_newlines(ss.str()).c_str());
        }

        std::vector<int> tokens;
        std::vector<float> weights;
        for (const auto& item : parsed_attention) {
            const std::string& curr_text = item.first;
            float curr_weight            = item.second;
            std::vector<int> curr_tokens;
            if (!tokenizer->encode(curr_text, curr_tokens, nullptr)) {
                return {};
            }
            tokens.insert(tokens.end(), curr_tokens.begin(), curr_tokens.end());
            weights.insert(weights.end(), curr_tokens.size(), curr_weight);
        }

        for (const auto& image_embed : image_embeds) {
            const int index     = image_embed.first;
            const int64_t count = image_embed.second.shape()[1];
            if (index < 0 || static_cast<size_t>(index) >= tokens.size() || count < 1) {
                LOG_ERROR("Invalid reference image token range");
                return {};
            }
            const int token    = tokens[index];
            const float weight = weights[index];
            tokens.insert(tokens.begin() + index, count - 1, token);
            weights.insert(weights.begin() + index, count - 1, weight);
        }

        if (!suffix.empty()) {
            std::vector<int> suffix_tokens;
            if (!tokenizer->encode(suffix, suffix_tokens) || suffix_tokens.size() >= max_length) {
                return {};
            }
            // Reserve the assistant-turn marker before truncating the caption.
            if (tokens.size() > max_length - suffix_tokens.size()) {
                tokens.resize(max_length - suffix_tokens.size());
                weights.resize(tokens.size());
            }
            tokens.insert(tokens.end(), suffix_tokens.begin(), suffix_tokens.end());
            weights.insert(weights.end(), suffix_tokens.size(), 1.f);
        }

        if (sd_version_is_flux3(version)) {
            min_length = std::min(max_length, ((tokens.size() + 79) / 80) * 80);
        }
        std::vector<float> mask;
        tokenizer->pad_tokens(tokens, &weights, &mask, min_length, max_length);

        // Keep masks and weights in expanded coordinates, but only look up one token per image.
        for (auto it = image_embeds.rbegin(); it != image_embeds.rend(); ++it) {
            const int64_t begin = it->first;
            const int64_t end   = begin + it->second.shape()[1];
            if (begin < 0 || end > static_cast<int64_t>(tokens.size())) {
                LOG_ERROR("Reference image exceeds the tokenized context");
                return {};
            }
            tokens.erase(tokens.begin() + begin + 1, tokens.begin() + end);
        }

        // for (int i = 0; i < tokens.size(); i++) {
        //     std::cout << tokens[i] << ":" << weights[i] << ", " << i << std::endl;
        // }
        // std::cout << std::endl;

        return {tokens, weights, mask};
    }

    bool prepare_prompt_tokens(int n_threads,
                               const sd::PromptInputTemplate& input_template,
                               const std::string& prompt,
                               const std::pair<int, int>& attn_range,
                               int min_length,
                               int max_length,
                               bool spell_quotes,
                               const std::string& suffix,
                               const LLM::ImageEmbeds& images,
                               const LLM::DeepStackImageEmbeds& deepstack,
                               const std::vector<LLM::ImageGrid>& grids,
                               LLM::PromptTokens& result) {
        sd::PromptInput input;
        auto text = parse_text_attention(prompt, attn_range, spell_quotes);
        text.emplace_back(suffix, 1.f);
        for (const auto& span : text) {
            auto parts = input_template.expand(span.first, span.second);
            input.insert(input.end(), std::make_move_iterator(parts.begin()), std::make_move_iterator(parts.end()));
        }
        max_length = std::min(max_length, static_cast<int>(llm->config.max_position_embeddings));
        if (!llm->prepare_prompt(n_threads, *tokenizer, input, max_length, result, images, deepstack, grids)) {
            return false;
        }
        auto expanded = result.tokens;
        for (const auto& image : result.image_embeds) {
            expanded.insert(expanded.begin() + image.first, image.second.shape()[1] - 1, expanded[image.first]);
        }
        if (sd_version_is_flux3(version)) {
            min_length = std::min(max_length, ((result.expanded_length + 79) / 80) * 80);
        }
        tokenizer->pad_tokens(expanded, &result.weights, &result.mask, min_length, max_length);
        const int leading_padding = static_cast<int>(std::find(result.mask.begin(), result.mask.end(), 1.f) - result.mask.begin());
        for (auto& image : result.image_embeds) {
            image.first += leading_padding;
        }
        for (auto& layer : result.deepstack_image_embeds) {
            for (auto& image : layer) {
                image.first += leading_padding;
            }
        }
        for (auto& grid : result.image_grids) {
            grid.index += leading_padding;
        }
        for (auto it = result.image_embeds.rbegin(); it != result.image_embeds.rend(); ++it) {
            expanded.erase(expanded.begin() + it->first + 1, expanded.begin() + it->first + it->second.shape()[1]);
        }
        result.tokens          = std::move(expanded);
        result.expanded_length = static_cast<int>(result.weights.size());
        return true;
    }

    sd::Tensor<float> encode_prompt(int n_threads,
                                    const std::string prompt,
                                    const std::pair<int, int>& prompt_attn_range,
                                    int min_length,
                                    int hidden_states_min_length,
                                    const std::vector<std::pair<int, sd::Tensor<float>>>& image_embeds,
                                    const std::set<int>& out_layers,
                                    int prompt_template_encode_start_idx,
                                    bool spell_quotes                                       = false,
                                    int max_length                                          = 100000000,
                                    const LLM::DeepStackImageEmbeds& deepstack_image_embeds = {},
                                    const std::vector<LLM::ImageGrid>& image_grids          = {},
                                    const std::string& prompt_suffix                        = "",
                                    sd::Tensor<float>* output_mask                          = nullptr,
                                    const sd::PromptInputTemplate* input_template           = nullptr,
                                    LLM::PromptTokens* output_prompt_tokens                 = nullptr) {
        LLM::PromptTokens prepared;
        if (input_template != nullptr &&
            !prepare_prompt_tokens(n_threads, *input_template, prompt, prompt_attn_range, min_length, max_length,
                                   spell_quotes, prompt_suffix, image_embeds, deepstack_image_embeds, image_grids, prepared)) {
            return {};
        }
        auto tokens_weights_mask = input_template == nullptr
                                       ? tokenize(prompt, prompt_attn_range, min_length, max_length, spell_quotes, prompt_suffix, image_embeds)
                                       : std::make_tuple(prepared.tokens, prepared.weights, prepared.mask);
        auto& tokens             = std::get<0>(tokens_weights_mask);
        auto& weights            = std::get<1>(tokens_weights_mask);
        auto& mask               = std::get<2>(tokens_weights_mask);

        if (tokens.empty()) {
            return {};
        }
        if (prompt_template_encode_start_idx < 0 || static_cast<size_t>(prompt_template_encode_start_idx) >= weights.size()) {
            LOG_ERROR("Prompt template exceeds the text encoder context; shorten system or prompt");
            return {};
        }

        sd::Tensor<int32_t> input_ids({static_cast<int64_t>(tokens.size())}, tokens);
        sd::Tensor<float> attention_mask;
        if (!mask.empty()) {
            attention_mask                     = sd::Tensor<float>({static_cast<int64_t>(mask.size()), static_cast<int64_t>(mask.size())});
            const float masked_attention_value = -std::numeric_limits<float>::max() / 4.0f;
            for (size_t i1 = 0; i1 < mask.size(); ++i1) {
                for (size_t i0 = 0; i0 < mask.size(); ++i0) {
                    float value = 0.0f;
                    if (mask[i0] == 0.0f) {
                        value += masked_attention_value;
                    }
                    if (i0 > i1) {
                        value += masked_attention_value;
                    }
                    attention_mask[static_cast<int64_t>(i0 + mask.size() * i1)] = value;
                }
            }
        }

        sd::Tensor<int32_t> position_ids;
        if (sd_version_is_flux3(version)) {
            position_ids = sd::Tensor<int32_t>::zeros({static_cast<int64_t>(weights.size() * 4)});
            if (input_template != nullptr) {
                position_ids.values() = LLM::LLMRunner::build_position_ids(llm->config, weights.size(), prepared.image_grids);
            }
            for (size_t axis = 0; axis < 4; ++axis) {
                for (size_t i = 0; i < weights.size(); ++i) {
                    position_ids[axis * weights.size() + i] = mask[i] == 0.f ? 1 : (input_template == nullptr ? static_cast<int32_t>(i) : position_ids[axis * weights.size() + i]);
                }
            }
        }
        auto hidden_states = llm->compute(n_threads,
                                          input_ids,
                                          attention_mask,
                                          input_template == nullptr ? image_embeds : prepared.image_embeds,
                                          out_layers,
                                          false,
                                          false,
                                          input_template == nullptr ? deepstack_image_embeds : prepared.deepstack_image_embeds,
                                          input_template == nullptr ? image_grids : prepared.image_grids,
                                          position_ids);
        if (hidden_states.empty()) {
            LOG_ERROR("LLM prompt encoding failed");
            return {};
        }
        if (ph3_connector) {
            hidden_states = ph3_connector->compute(n_threads, hidden_states);
            if (hidden_states.empty()) {
                return {};
            }
        } else if (clipproj_connector) {
            hidden_states = clipproj_connector->compute(n_threads, hidden_states);
            if (hidden_states.empty()) {
                return {};
            }
        }
        hidden_states = sd::apply_token_weights(std::move(hidden_states), weights);
        GGML_ASSERT(hidden_states.shape()[1] > prompt_template_encode_start_idx);

        int64_t zero_pad_len = 0;
        if (hidden_states_min_length > 0) {
            if (hidden_states.shape()[1] - prompt_template_encode_start_idx < hidden_states_min_length) {
                zero_pad_len = hidden_states_min_length - hidden_states.shape()[1] + prompt_template_encode_start_idx;
            }
        }

        sd::Tensor<float> new_hidden_states = sd::ops::slice(hidden_states,
                                                             1,
                                                             prompt_template_encode_start_idx,
                                                             hidden_states.shape()[1]);
        if (zero_pad_len > 0) {
            auto pad_shape    = new_hidden_states.shape();
            pad_shape[1]      = zero_pad_len;
            new_hidden_states = sd::ops::concat(new_hidden_states,
                                                sd::Tensor<float>::zeros(std::move(pad_shape)),
                                                1);
        }

        if (output_mask != nullptr) {
            *output_mask = sd::Tensor<float>::zeros({new_hidden_states.shape()[1]});
            for (size_t i = prompt_template_encode_start_idx; i < mask.size(); ++i) {
                output_mask->data()[i - prompt_template_encode_start_idx] = mask[i];
            }
        }
        if (output_prompt_tokens != nullptr && input_template != nullptr) {
            *output_prompt_tokens = std::move(prepared);
        }
        return new_hidden_states;
    }

    static void fit_h3_vision_dims(int height, int width, int& h_bar, int& w_bar, int factor) {
        const double area = static_cast<double>(h_bar) * w_bar;
        if (area > 12845056) {
            const double beta = std::sqrt(static_cast<double>(height) * width / 12845056);
            h_bar             = std::max(factor, static_cast<int>(std::floor(height / beta / factor)) * factor);
            w_bar             = std::max(factor, static_cast<int>(std::floor(width / beta / factor)) * factor);
        } else if (area < 3136) {
            const double beta = std::sqrt(3136.0 / (static_cast<double>(height) * width));
            h_bar             = static_cast<int>(std::ceil(height * beta / factor)) * factor;
            w_bar             = static_cast<int>(std::ceil(width * beta / factor)) * factor;
        }
    }

    bool expand_vision_marker(const std::string& prompt,
                              size_t& marker_start,
                              std::vector<sd::Tensor<float>> outputs,
                              int grid_h,
                              int grid_w,
                              std::vector<std::pair<int, sd::Tensor<float>>>& image_embeds,
                              LLM::DeepStackImageEmbeds& deepstack_image_embeds,
                              std::vector<LLM::ImageGrid>& image_grids,
                              int max_length = std::numeric_limits<int>::max()) {
        if (outputs.empty()) {
            return false;
        }
        const std::string placeholder = "<|image_pad|>";
        size_t position               = prompt.find(placeholder, marker_start);
        if (position == std::string::npos) {
            LOG_ERROR("Reference image marker is missing");
            return false;
        }
        std::vector<int> prefix_tokens;
        if (!tokenizer->encode(prompt.substr(0, position), prefix_tokens, nullptr)) {
            return false;
        }
        int index = static_cast<int>(prefix_tokens.size());
        for (const auto& image_embed : image_embeds) {
            index += static_cast<int>(image_embed.second.shape()[1]) - 1;
        }
        int count = static_cast<int>(outputs[0].shape()[1]);
        if (index > max_length || count > max_length - index) {
            LOG_ERROR("Reference images exceed the %d-token context", max_length);
            return false;
        }
        if (deepstack_image_embeds.empty()) {
            deepstack_image_embeds.resize(outputs.size() - 1);
        }
        GGML_ASSERT(deepstack_image_embeds.size() == outputs.size() - 1);
        image_embeds.emplace_back(index, std::move(outputs[0]));
        for (size_t layer = 1; layer < outputs.size(); ++layer) {
            deepstack_image_embeds[layer - 1].emplace_back(index, std::move(outputs[layer]));
        }
        image_grids.push_back({index, count, grid_h, grid_w});
        marker_start = position + placeholder.size();
        return true;
    }

    SDCondition get_learned_condition(int n_threads,
                                      const ConditionerParams& params) override {
        ConditionerParams conditioner_params = params;
        sd::PromptInput prompt_with_references;
        if (version == VERSION_MOSS_IMAGE && params.ref_images && !params.ref_images->empty()) {
            for (size_t i = 0; i < params.ref_images->size(); ++i) {
                const auto& source = (*params.ref_images)[i];
                const auto width = source.shape()[0], height = source.shape()[1];
                const double scale = std::min(1.0, std::sqrt(384.0 * 384.0 / (double(width) * height)));
                const auto w       = std::max<int64_t>(32, std::llround(width * scale));
                const auto h       = std::max<int64_t>(32, std::llround(height * scale));
                auto rgb           = sd::ensure_image_tensor_channels(source, 3);
                if (w != width || h != height)
                    rgb = sd::ops::interpolate(rgb, {w, h, 3, 1}, sd::ops::InterpolateMode::Bicubic, false, true);
                prompt_with_references.push_back({sd::PromptPart::Type::TEXT, "Picture " + std::to_string(i + 1) + ": "});
                prompt_with_references.push_back({sd::PromptPart::Type::IMAGE, {}, std::make_shared<sd::Tensor<float>>(std::move(rgb))});
            }
            if (params.prompt_input)
                prompt_with_references.insert(prompt_with_references.end(), params.prompt_input->begin(), params.prompt_input->end());
            else
                prompt_with_references.push_back({sd::PromptPart::Type::TEXT, params.text});
            conditioner_params.prompt_input = &prompt_with_references;
        }
        sd::PromptInputTemplate input_template(conditioner_params.prompt_input);
        if (conditioner_params.prompt_input != nullptr) {
            if (!supports_prompt_images()) {
                LOG_ERROR("This conditioner does not support inline prompt images");
                return {};
            }
            conditioner_params.text = input_template.text;
        }
        std::string prompt;
        std::pair<int, int> prompt_attn_range;
        std::vector<std::string> extra_prompts;
        std::vector<std::pair<int, int>> extra_prompts_attn_range;
        std::vector<std::pair<int, sd::Tensor<float>>> image_embeds;
        LLM::DeepStackImageEmbeds deepstack_image_embeds;
        std::vector<LLM::ImageGrid> image_grids;
        int prompt_template_encode_start_idx = 34;
        int min_length                       = 0;  // pad tokens
        int max_length                       = 100000000;
        int hidden_states_min_length         = 0;  // zero pad hidden_states
        bool spell_quotes                    = false;
        std::set<int> out_layers;
        std::string prompt_suffix;
        sd::Tensor<float> text_mask;

        int template_token_delta          = 0;
        bool dynamic_template_crop        = false;
        bool max_length_includes_template = false;
        auto system_prefix                = [&](const std::string& prefix) {
            auto format = version == VERSION_FLUX2      ? sd::prompt_templates::RoleFormat::Mistral
                          : sd_version_is_lens(version) ? sd::prompt_templates::RoleFormat::GPTOSS
                          : sd_version_is_pid(version)  ? sd::prompt_templates::RoleFormat::Gemma
                                                        : sd::prompt_templates::RoleFormat::ChatML;
            auto result = sd::prompt_templates::with_system(prefix, conditioner_params.system_prompt, format);
            if (result != prefix && !dynamic_template_crop) {
                std::vector<int> before, after;
                if ((!prefix.empty() && !tokenizer->encode(prefix, before)) ||
                    (!result.empty() && !tokenizer->encode(result, after)))
                    throw std::runtime_error("cannot tokenize prompt template");
                template_token_delta += static_cast<int>(after.size()) - static_cast<int>(before.size());
            }
            return result;
        };

        int64_t t0 = ggml_time_ms();

        if (sd_version_is_minimax_h3(version)) {
            prompt                           = system_prefix("");
            prompt_template_encode_start_idx = 0;
            // The final tap is normalized; LLMRunner exposes it at num_layers + 1.
            // clipproj taps out at layer 24 in all versions so far, so it should be fine to hardcode it there
            out_layers        = ph3_connector ? std::set<int>{13, 19, 25, 31, 37} : std::set<int>{clipproj_connector ? 24 : 50};
            prompt_attn_range = {0, 0};

            if (llm->enable_vision) {
                const int patch_size = llm->config.vision.patch_size;
                const int factor     = patch_size * llm->config.vision.spatial_merge_size;

                auto resize_for_vision = [&](const sd::Tensor<float>& image) {
                    int height = static_cast<int>(image.shape()[1]);
                    int width  = static_cast<int>(image.shape()[0]);
                    int h_bar  = std::max(factor, static_cast<int>(std::round(static_cast<double>(height) / factor)) * factor);
                    int w_bar  = std::max(factor, static_cast<int>(std::round(static_cast<double>(width) / factor)) * factor);
                    fit_h3_vision_dims(height, width, h_bar, w_bar, factor);
                    auto resized = sd::ops::interpolate(
                        image,
                        std::vector<int64_t>{w_bar, h_bar, image.shape()[2], image.shape()[3]});
                    for (int64_t i = 0; i < resized.numel(); ++i) {
                        resized[i] = std::clamp(resized[i], 0.f, 1.f) * 2.f - 1.f;
                    }
                    return resized;
                };

                auto add_vision_outputs = [&](std::vector<sd::Tensor<float>> image_outputs,
                                              int grid_h,
                                              int grid_w) {
                    GGML_ASSERT(image_outputs.size() == 4);
                    prompt += "<|vision_start|>";
                    size_t marker_start = prompt.size();
                    prompt += "<|image_pad|><|vision_end|>";
                    return expand_vision_marker(prompt, marker_start, std::move(image_outputs), grid_h, grid_w,
                                                image_embeds, deepstack_image_embeds, image_grids);
                };

                const auto* references = conditioner_params.minimax_h3_references;
                if (references != nullptr && !references->empty()) {
                    int picture_index = 0;
                    int video_index   = 0;
                    int audio_index   = 0;
                    for (const auto& item : *references) {
                        if (item.kind == MiniMaxH3PresentationKind::AUDIO) {
                            prompt += "<Audio " + std::to_string(++audio_index) + ">: ";
                            continue;
                        }
                        if (item.kind == MiniMaxH3PresentationKind::IMAGE) {
                            GGML_ASSERT(item.frames.size() == 1);
                            auto resized = resize_for_vision(item.frames[0]);
                            prompt += "<Picture " + std::to_string(++picture_index) + ">: ";
                            if (!add_vision_outputs(llm->encode_image_outputs(n_threads,
                                                                              resized,
                                                                              false),
                                                    static_cast<int>(resized.shape()[1]) / patch_size,
                                                    static_cast<int>(resized.shape()[0]) / patch_size)) {
                                return {};
                            }
                            continue;
                        }

                        GGML_ASSERT(!item.frames.empty());
                        prompt += "<Video " + std::to_string(++video_index) + ">: ";
                        for (size_t frame = 0; frame < item.frames.size(); frame += 2) {
                            size_t next = std::min(frame + 1, item.frames.size() - 1);
                            float t0    = frame < item.timestamps.size() ? item.timestamps[frame] : frame / 2.f;
                            float t1    = next < item.timestamps.size() ? item.timestamps[next] : next / 2.f;
                            std::ostringstream timestamp;
                            timestamp << '<' << std::fixed << std::setprecision(1) << (t0 + t1) * 0.5f << " seconds>";
                            prompt += timestamp.str();

                            auto first  = resize_for_vision(item.frames[frame]);
                            auto second = resize_for_vision(item.frames[next]);
                            if (first.shape()[0] != second.shape()[0] || first.shape()[1] != second.shape()[1]) {
                                second = sd::ops::interpolate(second,
                                                              std::vector<int64_t>{first.shape()[0],
                                                                                   first.shape()[1],
                                                                                   second.shape()[2],
                                                                                   second.shape()[3]});
                            }
                            auto pair = sd::ops::concat(first.unsqueeze(2), second.unsqueeze(2), 2);
                            if (!add_vision_outputs(llm->encode_video_block_outputs(n_threads,
                                                                                    pair,
                                                                                    false),
                                                    static_cast<int>(first.shape()[1]) / patch_size,
                                                    static_cast<int>(first.shape()[0]) / patch_size)) {
                                return {};
                            }
                        }
                    }
                } else if (conditioner_params.ref_images != nullptr) {
                    for (size_t i = 0; i < conditioner_params.ref_images->size(); ++i) {
                        auto resized = resize_for_vision((*conditioner_params.ref_images)[i]);
                        prompt += version == VERSION_MINIMAX_H3_IMAGE
                                      ? "Picture " + std::to_string(i + 1) + ": "
                                      : "<Picture " + std::to_string(i + 1) + ">: ";
                        if (!add_vision_outputs(llm->encode_image_outputs(n_threads,
                                                                          resized,
                                                                          false),
                                                static_cast<int>(resized.shape()[1]) / patch_size,
                                                static_cast<int>(resized.shape()[0]) / patch_size)) {
                            return {};
                        }
                    }
                }
            }
            auto text = conditioner_params.text;
            if (version == VERSION_P_H3_IMAGE && !image_embeds.empty()) {
                // Preserve explicit picture targets and structured briefs from the upstream upsampler.
                static const std::regex verbatim(R"(^\s*(Edit <Picture \d+>|subject_definitions:))");
                if (!std::regex_search(text, verbatim)) {
                    text = "Edit <Picture 1>. " + text;
                } else {
                    text = trim(text);
                }
            }
            prompt += text;
        } else if (sd_version_is_hunyuan_video(version)) {
            prompt_template_encode_start_idx = 98;
            out_layers                       = {26};

            prompt =
                system_prefix(
                    "<|im_start|>system\nYou are a helpful assistant. Describe the video by detailing the following aspects:\n"
                    "1. The main content and theme of the video.\n"
                    "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects.\n"
                    "3. Actions, events, behaviors temporal relationships, physical movement changes of the objects.\n"
                    "4. background environment, light, style and atmosphere.\n"
                    "5. camera angles, movements, and transitions used in the video.<|im_end|>\n"
                    "<|im_start|>user\n");

            prompt_attn_range.first = static_cast<int>(prompt.size());
            prompt += conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());
            prompt += "<|im_end|>\n<|im_start|>assistant\n";
        } else if (sd_version_is_lingbot_video(version)) {
            dynamic_template_crop = true;
            const int pad_token   = 151643;
            const std::string prompt_prefix =
                system_prefix(
                    "<|im_start|>system\nGiven a user input that may include a text prompt alone, "
                    "a text prompt with an image reference, or a text prompt with a video reference "
                    "or a video reference alone, generate an \"Enhanced prompt\" that provides detailed "
                    "visual descriptions suitable for video generation. Evaluate the level of detail "
                    "in the user's input: if it is simple, enrich it by adding specifics about colors, "
                    "shapes, sizes, textures, lighting, motion dynamics, camera movement, temporal "
                    "progression, and spatial relationships to create vivid, concrete, and temporally "
                    "coherent scenes to create vivid and concrete scenes. Please generate only the "
                    "enhanced description for the prompt below and avoid including any additional "
                    "commentary or evaluations:<|im_end|>\n<|im_start|>user\n");

            std::vector<int> prefix_tokens;
            if (!conditioner_params.raw && !tokenizer->encode(prompt_prefix, prefix_tokens, nullptr)) {
                return {};
            }
            prompt_template_encode_start_idx = 0;
            for (int token : prefix_tokens) {
                if (token != pad_token) {
                    prompt_template_encode_start_idx++;
                }
            }
            LOG_VERBOSE("prompt_template_encode_start_idx %d", prompt_template_encode_start_idx);

            prompt = prompt_prefix;
            if (llm->enable_vision && conditioner_params.ref_images != nullptr && !conditioner_params.ref_images->empty()) {
                LOG_INFO("LingBotVideoI2VPipeline");
                const std::string placeholder = "<|image_pad|>";
                std::string img_prompt;

                for (int i = 0; i < conditioner_params.ref_images->size(); i++) {
                    const auto& image = (*conditioner_params.ref_images)[i];
                    const int factor  = llm->config.vision.patch_size * llm->config.vision.spatial_merge_size;
                    int height        = static_cast<int>(image.shape()[1]);
                    int width         = static_cast<int>(image.shape()[0]);

                    int h_bar = std::max(factor, static_cast<int>(std::round(static_cast<double>(height) / factor) * factor));
                    int w_bar = std::max(factor, static_cast<int>(std::round(static_cast<double>(width) / factor) * factor));

                    if (std::max(height, width) > 200 * std::min(height, width)) {
                        LOG_WARN("LingBotVideo image aspect ratio is very large: %dx%d", width, height);
                    }

                    LOG_VERBOSE("resize LingBotVideo ref image %d from %dx%d to %dx%d", i, height, width, h_bar, w_bar);
                    auto resized_image = clip_preprocess(image, w_bar, h_bar);
                    auto image_embed   = llm->encode_image(n_threads, resized_image, false);
                    if (image_embed.empty())
                        return {};

                    std::string image_prefix = prompt + img_prompt + "<|vision_start|>";
                    std::vector<int> prefix_tokens;
                    if (!tokenizer->encode(image_prefix, prefix_tokens, nullptr)) {
                        return {};
                    }
                    int image_embed_idx = static_cast<int>(prefix_tokens.size());
                    for (const auto& previous_image : image_embeds) {
                        image_embed_idx += static_cast<int>(previous_image.second.shape()[1]) - 1;
                    }
                    image_embeds.emplace_back(image_embed_idx, image_embed);

                    img_prompt += "<|vision_start|>";
                    img_prompt += placeholder;
                    img_prompt += "<|vision_end|>";
                }
                prompt += img_prompt;
            }

            prompt += conditioner_params.text;
            prompt_attn_range = {0, 0};
            prompt += "<|im_end|>\n<|im_start|>assistant\n";
        } else if (version == VERSION_QWEN_IMAGE_2_1) {
            if (!llm->enable_vision && conditioner_params.ref_images != nullptr && !conditioner_params.ref_images->empty()) {
                LOG_ERROR("Qwen Image 2.1 editing requires Qwen3-VL vision weights; provide --llm_vision or a combined encoder");
                return {};
            }
            prompt = sd::prompt_templates::system_message(conditioner_params.system_prompt, "Comprehend and analyze the provided prompt.");
            std::vector<int> system_tokens;
            if (!conditioner_params.raw && !prompt.empty() && !tokenizer->encode(prompt, system_tokens, nullptr)) {
                return {};
            }
            prompt_template_encode_start_idx = static_cast<int>(system_tokens.size());
            out_layers                       = {static_cast<int>(llm->config.num_layers)};
            prompt += "<|im_start|>user\n";
            if (llm->enable_vision && conditioner_params.ref_images != nullptr) {
                for (size_t i = 0; i < conditioner_params.ref_images->size(); ++i) {
                    const auto& source = (*conditioner_params.ref_images)[i];
                    const auto resized = sd::fit_image_tensor(source, 32, "Qwen Image 2.1 reference encoding");
                    const auto& image  = resized.empty() ? source : resized;
                    int64_t width      = image.shape()[0];
                    int64_t height     = image.shape()[1];
                    int64_t pixels     = width * height;
                    auto rgb           = sd::Tensor<float>({width, height, 3, 1});
                    for (int64_t p = 0; p < pixels; ++p) {
                        float alpha = image.shape()[2] == 4 ? image[p + 3 * pixels] : 1.f;
                        for (int c = 0; c < 3; ++c) {
                            rgb[p + c * pixels] = 2.f * (image[p + c * pixels] * alpha + 1.f - alpha) - 1.f;
                        }
                    }
                    auto outputs = llm->encode_image_outputs(n_threads, rgb, false);
                    if (outputs.empty()) {
                        return {};
                    }
                    prompt += (i == 0 ? "" : " ") + std::string("<image") + std::to_string(i + 1) + "><|vision_start|>";
                    size_t marker_start = prompt.size();
                    prompt += "<|image_pad|><|vision_end|>";
                    if (!expand_vision_marker(prompt, marker_start, std::move(outputs),
                                              static_cast<int>(height) / llm->config.vision.patch_size,
                                              static_cast<int>(width) / llm->config.vision.patch_size,
                                              image_embeds, deepstack_image_embeds, image_grids)) {
                        return {};
                    }
                }
            }
            prompt_attn_range.first = static_cast<int>(prompt.size());
            prompt += conditioner_params.text.empty() ? " " : conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());
            prompt += "<|im_end|>\n<|im_start|>assistant\n";
        } else if (sd_version_is_qwen_image(version) || sd_version_is_mage_flow(version)) {
            if (llm->enable_vision && conditioner_params.ref_images != nullptr && !conditioner_params.ref_images->empty()) {
                LOG_INFO("%s", sd_version_is_mage_flow(version) ? "MageFlowEditPipeline" : "QwenImageEditPlusPipeline");
                prompt_template_encode_start_idx = 64;

                prompt                  = system_prefix("<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n");
                std::string placeholder = "<|image_pad|>";
                std::string img_prompt;

                for (int i = 0; i < conditioner_params.ref_images->size(); i++) {
                    const auto& image = (*conditioner_params.ref_images)[i];
                    const int factor  = llm->config.vision.patch_size * llm->config.vision.spatial_merge_size;
                    int height        = static_cast<int>(image.shape()[1]);
                    int width         = static_cast<int>(image.shape()[0]);
                    int h_bar         = static_cast<int>(std::round(static_cast<double>(height) / factor) * factor);
                    int w_bar         = static_cast<int>(std::round(static_cast<double>(width) / factor) * factor);

                    if (version == VERSION_QWEN_IMAGE) {
                        constexpr double target_area = 384.0 * 384.0;
                        const double scale           = std::sqrt(target_area / (static_cast<double>(width) * height));
                        h_bar                        = std::max(factor, static_cast<int>(std::round(height * scale / factor)) * factor);
                        w_bar                        = std::max(factor, static_cast<int>(std::round(width * scale / factor)) * factor);
                    }

                    LOG_VERBOSE("resize conditioner ref image %d from %dx%d to %dx%d", i, height, width, h_bar, w_bar);

                    auto resized_image = clip_preprocess(image, w_bar, h_bar);

                    auto image_embed = llm->encode_image(n_threads, resized_image, false);
                    if (image_embed.empty())
                        return {};
                    std::string image_prefix = prompt + img_prompt + (sd_version_is_mage_flow(version) ? "Image " : "Picture ") + std::to_string(i + 1) + ": <|vision_start|>";
                    std::vector<int> prefix_tokens;
                    if (!tokenizer->encode(image_prefix, prefix_tokens, nullptr)) {
                        return {};
                    }
                    int image_embed_idx = static_cast<int>(prefix_tokens.size());
                    for (const auto& previous_image : image_embeds) {
                        image_embed_idx += static_cast<int>(previous_image.second.shape()[1]) - 1;
                    }
                    image_embeds.emplace_back(image_embed_idx, image_embed);

                    img_prompt += (sd_version_is_mage_flow(version) ? "Image " : "Picture ") + std::to_string(i + 1) + ": <|vision_start|>";
                    img_prompt += placeholder;
                    img_prompt += "<|vision_end|>";
                }

                prompt += img_prompt;

                prompt_attn_range.first = static_cast<int>(prompt.size());
                prompt += conditioner_params.text;
                prompt_attn_range.second = static_cast<int>(prompt.size());

                prompt += "<|im_end|>\n<|im_start|>assistant\n";
            } else {
                prompt_template_encode_start_idx = 34;

                prompt = system_prefix("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n");

                prompt_attn_range.first = static_cast<int>(prompt.size());
                prompt += conditioner_params.text;
                prompt_attn_range.second = static_cast<int>(prompt.size());

                prompt += "<|im_end|>\n<|im_start|>assistant\n";
            }
            if (sd_version_is_mage_flow(version)) {
                max_length                   = 2048 + prompt_template_encode_start_idx;
                max_length_includes_template = true;
            }
        } else if (sd_version_is_boogu_image(version)) {
            prompt_template_encode_start_idx = 0;

            const std::string t2i_system_prompt =
                "You are a helpful assistant that generates high-quality images based on user instructions. The instructions are as follows.";
            const std::string edit_system_prompt =
                "Describe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.";
            const bool has_ref_images = llm->enable_vision && conditioner_params.ref_images != nullptr && !conditioner_params.ref_images->empty();
            const bool text_empty     = conditioner_params.text.find_first_not_of(" \t\r\n") == std::string::npos;

            if (has_ref_images) {
                LOG_INFO("BooguImageEditPipeline");
                const std::string prompt_prefix = system_prefix("<|im_start|>system\n" + edit_system_prompt + "<|im_end|>\n<|im_start|>user\n");
                std::string img_prompt;
                const std::string placeholder = "<|image_pad|>";

                for (int i = 0; i < conditioner_params.ref_images->size(); i++) {
                    const auto& image = (*conditioner_params.ref_images)[i];
                    const int factor  = llm->config.vision.patch_size * llm->config.vision.spatial_merge_size;
                    int height        = static_cast<int>(image.shape()[1]);
                    int width         = static_cast<int>(image.shape()[0]);

                    int h_bar = std::max(factor,
                                         static_cast<int>(std::round(static_cast<double>(height) / factor)) * factor);
                    int w_bar = std::max(factor,
                                         static_cast<int>(std::round(static_cast<double>(width) / factor)) * factor);

                    LOG_VERBOSE("resize conditioner ref image %d from %dx%d to %dx%d", i, height, width, h_bar, w_bar);

                    auto resized_image = clip_preprocess(image, w_bar, h_bar);
                    auto image_embed   = llm->encode_image(n_threads, resized_image, false);
                    if (image_embed.empty())
                        return {};

                    std::string image_prefix = prompt_prefix + img_prompt + "<|vision_start|>";
                    std::vector<int> prefix_tokens;
                    if (!tokenizer->encode(image_prefix, prefix_tokens, nullptr)) {
                        return {};
                    }
                    int image_embed_idx = static_cast<int>(prefix_tokens.size());
                    for (const auto& previous_image : image_embeds) {
                        image_embed_idx += static_cast<int>(previous_image.second.shape()[1]) - 1;
                    }
                    image_embeds.emplace_back(image_embed_idx, image_embed);

                    img_prompt += "<|vision_start|>";
                    img_prompt += placeholder;
                    img_prompt += "<|vision_end|>";
                }

                prompt                  = prompt_prefix + img_prompt;
                prompt_attn_range.first = static_cast<int>(prompt.size());
                prompt += conditioner_params.text;
                prompt_attn_range.second = static_cast<int>(prompt.size());
                prompt += "<|im_end|>\n";
            } else {
                const std::string& system_prompt = text_empty ? edit_system_prompt : t2i_system_prompt;
                prompt                           = system_prefix("<|im_start|>system\n" + system_prompt + "<|im_end|>\n<|im_start|>user\n");
                prompt_attn_range.first          = static_cast<int>(prompt.size());
                prompt += conditioner_params.text;
                prompt_attn_range.second = static_cast<int>(prompt.size());
                prompt += "<|im_end|>\n";
            }
        } else if (sd_version_is_krea2(version)) {
            prompt_template_encode_start_idx = 34;
            out_layers                       = {2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35};

            prompt = system_prefix("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n");
            if (llm->enable_vision && conditioner_params.ref_images != nullptr && !conditioner_params.ref_images->empty()) {
                std::string img_prompt        = "";
                const std::string placeholder = "<|image_pad|>";
                for (int i = 0; i < conditioner_params.ref_images->size(); i++) {
                    const auto& image = (*conditioner_params.ref_images)[i];
                    const int factor  = llm->config.vision.patch_size * llm->config.vision.spatial_merge_size;
                    int height        = static_cast<int>(image.shape()[1]);
                    int width         = static_cast<int>(image.shape()[0]);

                    int h_bar = std::max(factor,
                                         static_cast<int>(std::round(static_cast<double>(height) / factor)) * factor);
                    int w_bar = std::max(factor,
                                         static_cast<int>(std::round(static_cast<double>(width) / factor)) * factor);

                    LOG_VERBOSE("resize conditioner ref image %d from %dx%d to %dx%d", i, height, width, h_bar, w_bar);

                    auto resized_image = clip_preprocess(image, w_bar, h_bar);
                    auto image_embed   = llm->encode_image(n_threads, resized_image, false);
                    if (image_embed.empty())
                        return {};

                    std::string image_prefix = prompt + img_prompt + "Picture " + std::to_string(i + 1) + ": <|vision_start|>";
                    std::vector<int> prefix_tokens;
                    if (!tokenizer->encode(image_prefix, prefix_tokens, nullptr)) {
                        return {};
                    }
                    int image_embed_idx = static_cast<int>(prefix_tokens.size());
                    for (const auto& previous_image : image_embeds) {
                        image_embed_idx += static_cast<int>(previous_image.second.shape()[1]) - 1;
                    }
                    image_embeds.emplace_back(image_embed_idx, image_embed);

                    img_prompt += "Picture " + std::to_string(i + 1) + ": <|vision_start|>";
                    img_prompt += placeholder;
                    img_prompt += "<|vision_end|>";
                }
                prompt += img_prompt;
            }

            prompt_attn_range.first = static_cast<int>(prompt.size());
            prompt += conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());

            prompt += "<|im_end|>\n<|im_start|>assistant\n";
        } else if (sd_version_is_longcat(version)) {
            spell_quotes = true;

            if (llm->enable_vision && conditioner_params.ref_images != nullptr && !conditioner_params.ref_images->empty()) {
                LOG_INFO("LongCatEditPipeline");
                prompt_template_encode_start_idx = 67;
                min_length                       = 512 + prompt_template_encode_start_idx;

                prompt                  = system_prefix("<|im_start|>system\nAs an image editing expert, first analyze the content and attributes of the input image(s). Then, based on the user's editing instructions, clearly and precisely determine how to modify the given image(s), ensuring that only the specified parts are altered and all other aspects remain consistent with the original(s).<|im_end|>\n<|im_start|>user\n");
                std::string placeholder = "<|image_pad|>";
                std::string img_prompt;

                for (int i = 0; i < conditioner_params.ref_images->size(); i++) {
                    const auto& image = (*conditioner_params.ref_images)[i];
                    const int factor  = llm->config.vision.patch_size * llm->config.vision.spatial_merge_size;
                    int height        = static_cast<int>(image.shape()[1]);
                    int width         = static_cast<int>(image.shape()[0]);
                    int h_bar         = static_cast<int>(std::round(static_cast<double>(height) / factor) * factor);
                    int w_bar         = static_cast<int>(std::round(static_cast<double>(width) / factor) * factor);

                    LOG_VERBOSE("resize conditioner ref image %d from %dx%d to %dx%d", i, height, width, h_bar, w_bar);

                    auto resized_image = clip_preprocess(image, w_bar, h_bar);
                    auto image_embed   = llm->encode_image(n_threads, resized_image, false);
                    if (image_embed.empty())
                        return {};
                    std::string image_prefix = prompt + img_prompt + "<|vision_start|>";
                    std::vector<int> prefix_tokens;
                    if (!tokenizer->encode(image_prefix, prefix_tokens, nullptr)) {
                        return {};
                    }
                    int image_embed_idx = static_cast<int>(prefix_tokens.size());
                    for (const auto& previous_image : image_embeds) {
                        image_embed_idx += static_cast<int>(previous_image.second.shape()[1]) - 1;
                    }
                    image_embeds.emplace_back(image_embed_idx, image_embed);

                    img_prompt += "<|vision_start|>";
                    img_prompt += placeholder;
                    img_prompt += "<|vision_end|>";
                }

                prompt += img_prompt;
            } else {
                prompt_template_encode_start_idx = 36;
                min_length                       = 512 + prompt_template_encode_start_idx;

                prompt = system_prefix("<|im_start|>system\nAs an image captioning expert, generate a descriptive text prompt based on an image content, suitable for input to a text-to-image model.<|im_end|>\n<|im_start|>user\n");
            }

            prompt_attn_range.first = static_cast<int>(prompt.size());
            prompt += conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());

            prompt += "<|im_end|>\n<|im_start|>assistant\n";
        } else if (version == VERSION_FLUX2) {
            prompt_template_encode_start_idx = 0;
            hidden_states_min_length         = 512;
            out_layers                       = {10, 20, 30};

            prompt = system_prefix("[SYSTEM_PROMPT]You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object\nattribution and actions without speculation.[/SYSTEM_PROMPT][INST]");

            prompt_attn_range.first = static_cast<int>(prompt.size());
            prompt += conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());

            prompt += "[/INST]";
        } else if (sd_version_is_ideogram4(version)) {
            prompt_template_encode_start_idx = 0;
            out_layers                       = {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36};

            prompt = system_prefix("<|im_start|>user\n");
            prompt += conditioner_params.text;
            prompt += "<|im_end|>\n<|im_start|>assistant\n";
            prompt_attn_range = {0, 0};
        } else if (sd_version_is_ernie_image(version)) {
            prompt                           = system_prefix("");
            prompt_template_encode_start_idx = 0;
            out_layers                       = {25};  // -2

            prompt_attn_range.first = static_cast<int>(prompt.size());
            prompt += conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());
        } else if (sd_version_is_lens(version)) {
            prompt_template_encode_start_idx = 97;
            min_length                       = 0;
            max_length                       = 512;
            out_layers                       = {6, 12, 18, 24};

            prompt =
                system_prefix(
                    "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
                    "Knowledge cutoff: 2024-06\n"
                    "Current date: 2026-05-26\n"  // fix for current date
                    "\n"
                    "Reasoning: medium\n"
                    "\n"
                    "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>developer<|message|># Instructions\n"
                    "\n"
                    "Describe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background.\n"
                    "\n"
                    "<|end|><|start|>user<|message|>");

            prompt_attn_range.first = static_cast<int>(prompt.size());
            prompt += conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());

            prompt += "<|end|><|start|>assistant<|channel|>analysis<|message|>Need to generate one image according to the description.<|end|><|start|>assistant<|channel|>final<|message|>";
        } else if (sd_version_is_z_image(version) || sd_version_is_z_image_l2p(version)) {
            prompt_template_encode_start_idx = 0;
            out_layers                       = {35};  // -2
            if (conditioner_params.ref_images != nullptr && !conditioner_params.ref_images->empty()) {
                LOG_ERROR("Z-Image currently does not support reference-image conditioning");
                return {};
            }
            if (conditioner_params.ref_images != nullptr && !conditioner_params.ref_images->empty()) {
                LOG_INFO("ZImageOmniPipeline");
                prompt = system_prefix("<|im_start|>user\n<|vision_start|>");
                for (int i = 0; i < conditioner_params.ref_images->size() - 1; i++) {
                    extra_prompts.push_back("<|vision_end|><|vision_start|>");
                }
                extra_prompts.push_back("<|vision_end|>" + conditioner_params.text + "<|im_end|>\n<|im_start|>assistant\n<|vision_start|>");
                extra_prompts.push_back("<|vision_end|><|im_end|>");
            } else {
                prompt = system_prefix("<|im_start|>user\n");

                prompt_attn_range.first = static_cast<int>(prompt.size());
                prompt += conditioner_params.text;
                prompt_attn_range.second = static_cast<int>(prompt.size());

                prompt += "<|im_end|>\n<|im_start|>assistant\n";
            }
        } else if (version == VERSION_MOSS_IMAGE) {
            prompt_template_encode_start_idx = 0;
            max_length                       = 4096;
            prompt                           = system_prefix("<|im_start|>user\n");
            prompt_attn_range.first          = static_cast<int>(prompt.size());
            prompt += conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());
            prompt += "<|im_end|>\n<|im_start|>assistant\n<think>\n";
        } else if (version == VERSION_NUCLEUS_IMAGE) {
            prompt_template_encode_start_idx = 0;
            out_layers                       = {static_cast<int>(llm->config.num_layers) - 7};  // -8

            prompt = system_prefix("<|im_start|>system\nYou are an image generation assistant. Follow the user's prompt literally. Pay careful attention to spatial layout: objects described as on the left must appear on the left, on the right on the right. Match exact object counts and assign colors to the correct objects.<|im_end|>\n<|im_start|>user\n");

            prompt_attn_range.first = static_cast<int>(prompt.size());
            prompt += conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());

            prompt += "<|im_end|>\n<|im_start|>assistant\n";
        } else if (sd_version_is_flux3(version)) {
            prompt_template_encode_start_idx = 0;
            max_length                       = 4096;
            out_layers                       = {4, 8, 12, 16, 20, 24, 28, 32};
            prompt                           = system_prefix("<|im_start|>user\n");
            prompt_attn_range.first          = static_cast<int>(prompt.size());
            prompt += conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());
            prompt += "<|im_end|>\n<|im_start|>assistant\n";
        } else if (version == VERSION_FLUX2_KLEIN) {
            prompt_template_encode_start_idx = 0;
            min_length                       = 512;
            out_layers                       = {9, 18, 27};

            prompt = system_prefix("<|im_start|>user\n");

            prompt_attn_range.first = static_cast<int>(prompt.size());
            prompt += conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());

            prompt += "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        } else if (sd_version_is_sefi_image(version)) {
            prompt_template_encode_start_idx = 0;
            min_length                       = 1024;
            out_layers                       = {9, 18, 27};

            prompt = system_prefix("<|im_start|>user\n");

            prompt_attn_range.first = static_cast<int>(prompt.size());
            prompt += conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());

            prompt += "<|im_end|>\n<|im_start|>assistant\n";
        } else if (version == VERSION_OVIS_IMAGE) {
            prompt_template_encode_start_idx = 28;
            min_length                       = prompt_template_encode_start_idx + 256;

            prompt = system_prefix("<|im_start|>user\nDescribe the image by detailing the color, quantity, text, shape, size, texture, spatial relationships of the objects and background:");

            prompt_attn_range.first = static_cast<int>(prompt.size());
            prompt += " " + conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());

            prompt += "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        } else if (sd_version_is_pid(version)) {
            prompt                            = system_prefix("");
            constexpr int pixeldit_max_length = 300;
            const std::string chi_prompt =
                "Given a user prompt, generate an \"Enhanced prompt\" that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:\n"
                "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.\n"
                "- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.\n"
                "Here are examples of how to transform or refine prompts:\n"
                "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.\n"
                "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.\n"
                "Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:\n"
                "User Prompt: ";
            auto chi_tokens = conditioner_params.raw ? std::vector<int>{} : std::get<0>(tokenize(chi_prompt, {0, 0}));
            if (!conditioner_params.raw && chi_tokens.empty()) {
                return {};
            }
            size_t num_chi_tokens = chi_tokens.size();
            max_length            = conditioner_params.raw ? pixeldit_max_length : (int)num_chi_tokens + pixeldit_max_length - 2;
            min_length            = max_length;

            prompt_attn_range.first = static_cast<int>(prompt.size());
            prompt += " " + conditioner_params.text;
            if (conditioner_params.raw)
                prompt = conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());
            if (conditioner_params.raw)
                prompt_attn_range = {0, 0};

            auto hidden_states = encode_prompt(n_threads,
                                               prompt,
                                               prompt_attn_range,
                                               min_length,
                                               0,
                                               image_embeds,
                                               out_layers,
                                               0,
                                               false,
                                               max_length);
            if (hidden_states.empty()) {
                return {};
            }

            if (hidden_states.shape()[1] > pixeldit_max_length) {
                auto bos      = sd::ops::slice(hidden_states, 1, 0, 1);
                auto tail     = sd::ops::slice(hidden_states,
                                               1,
                                               hidden_states.shape()[1] - (pixeldit_max_length - 1),
                                               hidden_states.shape()[1]);
                hidden_states = sd::ops::concat(bos, tail, 1);
            }

            int64_t t1 = ggml_time_ms();
            LOG_INFO("computing condition graph completed, taking %" PRId64 " ms", t1 - t0);

            SDCondition result;
            result.c_crossattn = std::move(hidden_states);
            return result;
        } else if (version == VERSION_IRIS) {
            dynamic_template_crop = true;
            prompt =
                system_prefix(
                    "<|im_start|>system\n"
                    "Describe the image by detailing the color, shape, size, texture, quantity, text, spatial "
                    "relationships of the objects and background:<|im_end|>\n<|im_start|>user\n");
            auto prefix_tokens = conditioner_params.raw ? std::vector<int>{} : std::get<0>(tokenize(prompt, {0, 0}));
            if (!conditioner_params.raw && prefix_tokens.empty()) {
                return {};
            }
            prompt_template_encode_start_idx = static_cast<int>(prefix_tokens.size());
            hidden_states_min_length         = 300;
            max_length                       = prompt_template_encode_start_idx + hidden_states_min_length;
            out_layers                       = {2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35};
            prompt_attn_range.first          = static_cast<int>(prompt.size());
            prompt += conditioner_params.text;
            prompt_attn_range.second = static_cast<int>(prompt.size());
            prompt_suffix            = "<|im_end|>\n<|im_start|>assistant\n";
        } else {
            GGML_ABORT("unknown version %d", version);
        }

        if (conditioner_params.raw) {
            prompt = conditioner_params.text;
            prompt_suffix.clear();
            prompt_attn_range = {0, 0};
            spell_quotes      = false;
            if (min_length > 0)
                min_length = std::max(0, min_length - prompt_template_encode_start_idx);
            if (max_length_includes_template)
                max_length -= prompt_template_encode_start_idx;
            prompt_template_encode_start_idx = 0;
        } else if (conditioner_params.system_prompt && !dynamic_template_crop && prompt_template_encode_start_idx > 0) {
            prompt_template_encode_start_idx += template_token_delta;
            if (min_length > 0)
                min_length += template_token_delta;
            if (max_length_includes_template)
                max_length += template_token_delta;
        }

        LLM::PromptTokens prompt_tokens;
        auto hidden_states = encode_prompt(n_threads,
                                           prompt,
                                           prompt_attn_range,
                                           min_length,
                                           hidden_states_min_length,
                                           image_embeds,
                                           out_layers,
                                           prompt_template_encode_start_idx,
                                           spell_quotes,
                                           max_length,
                                           deepstack_image_embeds,
                                           image_grids,
                                           prompt_suffix,
                                           version == VERSION_IRIS ? &text_mask : nullptr,
                                           conditioner_params.prompt_input == nullptr ? nullptr : &input_template,
                                           &prompt_tokens);
        if (hidden_states.empty()) {
            return {};
        }
        std::vector<sd::Tensor<float>> extra_hidden_states_vec;
        if (sd_version_is_hunyuan_video(version) && byt5) {
            std::vector<std::string> quoted_texts;
            auto collect_quoted = [&](const std::string& open, const std::string& close) {
                size_t begin = 0;
                while ((begin = conditioner_params.text.find(open, begin)) != std::string::npos) {
                    size_t content_begin = begin + open.size();
                    size_t end           = conditioner_params.text.find(close, content_begin);
                    if (end == std::string::npos) {
                        break;
                    }
                    quoted_texts.push_back(conditioner_params.text.substr(content_begin, end - content_begin));
                    begin = end + close.size();
                }
            };
            collect_quoted("\"", "\"");
            collect_quoted("\xE2\x80\x98", "\xE2\x80\x99");
            collect_quoted("\xE2\x80\x9C", "\xE2\x80\x9D");

            if (!quoted_texts.empty()) {
                std::string byt5_text;
                for (const auto& text : quoted_texts) {
                    byt5_text += "Text \"" + text + "\". ";
                }
                std::vector<int> tokens;
                tokens.reserve(byt5_text.size() + 1);
                for (unsigned char byte : byt5_text) {
                    tokens.push_back(static_cast<int>(byte) + 3);
                }
                tokens.push_back(1);
                sd::Tensor<int32_t> input_ids({static_cast<int64_t>(tokens.size())}, tokens);
                auto byt5_hidden_states = byt5->compute(n_threads,
                                                        input_ids,
                                                        sd::Tensor<float>(),
                                                        false);
                if (byt5_hidden_states.empty())
                    return {};
                extra_hidden_states_vec.push_back(std::move(byt5_hidden_states));
            }
        }
        for (int i = 0; i < extra_prompts.size(); i++) {
            auto extra_hidden_states = encode_prompt(n_threads,
                                                     extra_prompts[i],
                                                     extra_prompts_attn_range[i],
                                                     min_length,
                                                     hidden_states_min_length,
                                                     image_embeds,
                                                     out_layers,
                                                     prompt_template_encode_start_idx,
                                                     spell_quotes,
                                                     max_length);
            if (extra_hidden_states.empty()) {
                return {};
            }
            extra_hidden_states_vec.push_back(std::move(extra_hidden_states));
        }

        int64_t t1 = ggml_time_ms();
        LOG_INFO("computing condition graph completed, taking %" PRId64 " ms", t1 - t0);
        SDCondition result;
        result.c_crossattn        = std::move(hidden_states);
        result.extra_c_crossattns = std::move(extra_hidden_states_vec);
        result.c_vector           = std::move(text_mask);
        if (version == VERSION_QWEN_IMAGE_2_1) {
            auto slots             = sd::Tensor<int32_t>::zeros({result.c_crossattn.shape()[1]});
            const auto& references = params.prompt_input == nullptr ? image_embeds : prompt_tokens.image_embeds;
            for (size_t i = 0; i < references.size(); ++i) {
                int64_t begin = references[i].first - prompt_template_encode_start_idx;
                int64_t end   = begin + references[i].second.shape()[1];
                if (begin < 0 || end > slots.numel()) {
                    LOG_ERROR("Qwen Image 2.1 image slots exceed the encoded prompt");
                    return {};
                }
                for (int64_t j = begin; j < end; ++j) {
                    slots[j] = static_cast<int32_t>(i + 1);
                }
            }
            result.c_token_types = std::move(slots);
        }
        if (sd_version_is_minimax_h3(version)) {
            std::vector<int32_t> tags(static_cast<size_t>(result.c_crossattn.shape()[1]), 1);
            const auto& images = params.prompt_input == nullptr ? image_embeds : prompt_tokens.image_embeds;
            for (const auto& [index, image_embed] : images) {
                int64_t begin = std::max<int64_t>(0, index - 1);
                int64_t end   = std::min<int64_t>(static_cast<int64_t>(tags.size()),
                                                  index + image_embed.shape()[1] + 1);
                std::fill(tags.begin() + begin, tags.begin() + end, 0);
            }
            int64_t tag_count    = static_cast<int64_t>(tags.size());
            result.c_token_types = sd::Tensor<int32_t>({tag_count}, std::move(tags));
        }

        return result;
    }
};

struct Fibo2Conditioner : public LLMEmbedder {
    size_t max_reference_images() const override { return std::numeric_limits<size_t>::max(); }
    using JSON = nlohmann::ordered_json;

    Fibo2Conditioner(ggml_backend_t backend, const String2TensorStorage& weights, std::shared_ptr<RunnerWeightManager> weight_manager, const TokenizerConfig& tokenizers)
        : LLMEmbedder(backend, weights, VERSION_FIBO2, true, weight_manager, tokenizers) {
        if (llm->config.hidden_size != 2560 || llm->config.num_layers != 36) {
            throw std::runtime_error("Fibo 2.0 requires its Qwen3-VL-4B text encoder");
        }
    }

    static bool empty_value(const JSON& value) {
        return value.is_null() ||
               (value.is_string() && value.get_ref<const std::string&>().empty()) ||
               ((value.is_array() || value.is_object()) && value.empty());
    }

    static JSON clean_caption(const JSON& value) {
        if (value.is_object()) {
            auto result = JSON::object();
            for (auto it = value.begin(); it != value.end(); ++it) {
                auto cleaned = clean_caption(it.value());
                if (!empty_value(cleaned)) {
                    result[it.key()] = std::move(cleaned);
                }
            }
            return result;
        }
        if (value.is_array()) {
            auto result = JSON::array();
            for (const auto& item : value) {
                auto cleaned = clean_caption(item);
                if (!empty_value(cleaned)) {
                    result.push_back(std::move(cleaned));
                }
            }
            return result;
        }
        return value;
    }

    static std::pair<JSON, JSON> parse_prompt(const std::string& prompt) {
        auto caption = JSON::parse(prompt, nullptr, false);
        if (!caption.is_object()) {
            return {prompt, nullptr};
        }
        JSON instruction;
        if (caption.contains("edit_instruction")) {
            instruction = caption["edit_instruction"];
            caption.erase("edit_instruction");
        }
        if (caption.contains("structured_caption")) {
            caption = JSON(caption["structured_caption"]);
            if (!caption.is_object()) {
                return {caption, instruction};
            }
        }
        bool short_form = caption.size() == 2 && caption.contains("short_description") && caption.contains("text_render");
        caption         = clean_caption(caption);
        for (const char* score : {"aesthetic_score", "preference_score"}) {
            caption.erase(score);
            for (auto& value : caption) {
                if (value.is_object()) {
                    value.erase(score);
                }
            }
        }
        caption = clean_caption(caption);
        if (short_form) {
            caption = JSON{{"short_description", caption.value("short_description", JSON(""))},
                           {"text_render", caption.value("text_render", JSON::array())}};
        }
        return {caption, instruction};
    }

    static std::string format_prompt(const std::string& text, int num_images) {
        auto [caption, instruction] = parse_prompt(text);
        if (num_images > 0) {
            if (instruction.is_null()) {
                caption     = nullptr;
                instruction = text;
            }
            auto edit = JSON::object();
            for (int i = 0; i < num_images; ++i) {
                edit[num_images == 1 ? "image" : "image_" + std::to_string(i + 1)] = "<|vision_start|><|image_pad|><|vision_end|>";
            }
            if (!empty_value(caption)) {
                edit["structured_caption"] = caption;
            }
            edit["edit_instruction"] = instruction;
            return edit.dump();
        }
        if (text.empty()) {
            return R"({"short_description":"","objects":[],"background_setting":"","lighting":{},"aesthetics":{},"photographic_characteristics":{},"style_medium":"","context":"","artistic_style":""})";
        }
        if (caption.is_string()) {
            return caption.get<std::string>();
        }
        return empty_value(caption) ? "{}" : caption.dump();
    }

    static sd::Tensor<float> make_bundles(sd::Tensor<float> states, const std::set<int>& layers) {
        constexpr int width         = 2560;
        constexpr int bundles[6][3] = {{9, 20, 31}, {5, 16, 27}, {7, 18, 29}, {9, 20, 31}, {11, 22, 33}, {13, 24, 35}};
        for (int64_t token = 0; token < states.shape()[1]; ++token) {
            for (size_t layer = 0; layer < layers.size(); ++layer) {
                float sum      = 0.f;
                int64_t offset = token * states.shape()[0] + layer * width;
                for (int i = 0; i < width; ++i) {
                    sum += states[offset + i] * states[offset + i];
                }
                float scale = 1.f / std::sqrt(sum / width + 1e-6f);
                for (int i = 0; i < width; ++i) {
                    states[offset + i] *= scale;
                }
            }
        }
        sd::Tensor<float> result({6 * 3 * width, states.shape()[1]});
        for (int b = 0; b < 6; ++b) {
            for (int j = 0; j < 3; ++j) {
                int index = static_cast<int>(std::distance(layers.begin(), layers.find(bundles[b][j])));
                for (int64_t token = 0; token < states.shape()[1]; ++token) {
                    std::copy_n(states.data() + token * states.shape()[0] + index * width, width,
                                result.data() + token * result.shape()[0] + (b * 3 + j) * width);
                }
            }
        }
        return result;
    }

    SDCondition get_learned_condition(int n_threads, const ConditionerParams& params) override {
        auto p = params;
        sd::PromptInputTemplate input_template(p.prompt_input);
        if (p.prompt_input != nullptr) {
            p.text = input_template.text;
        }
        int image_count = p.ref_images ? static_cast<int>(p.ref_images->size()) : 0;
        if (image_count && !llm->enable_vision) {
            LOG_ERROR("Fibo 2.0 editing requires vision weights");
            return {};
        }
        std::string prompt = p.raw ? p.text : sd::prompt_templates::with_system("<|im_start|>user\n", p.system_prompt) + format_prompt(p.text, image_count) + "<|im_end|>\n<|im_start|>assistant\n";
        std::vector<std::pair<int, sd::Tensor<float>>> images;
        LLM::DeepStackImageEmbeds deepstack;
        std::vector<LLM::ImageGrid> grids;
        size_t marker_start = 0;
        for (int i = 0; i < image_count; ++i) {
            const auto& image = (*p.ref_images)[i];
            int factor        = llm->config.vision.patch_size * llm->config.vision.spatial_merge_size;
            int height = static_cast<int>(image.shape()[1]), width = static_cast<int>(image.shape()[0]);
            int h       = std::max(factor, static_cast<int>(std::round(static_cast<double>(height) / factor)) * factor);
            int w       = std::max(factor, static_cast<int>(std::round(static_cast<double>(width) / factor)) * factor);
            auto pixels = sd::ops::interpolate(image, {w, h, image.shape()[2], image.shape()[3]}, sd::ops::InterpolateMode::Bicubic, false, true);
            auto rgb    = sd::Tensor<float>({w, h, 3, 1});
            for (int64_t pixel = 0; pixel < int64_t(w) * h; ++pixel) {
                float alpha = pixels.shape()[2] == 4 ? pixels[pixel + 3 * w * h] : 1.f;
                for (int channel = 0; channel < 3; ++channel) {
                    rgb[pixel + channel * w * h] = 2.f * std::clamp(pixels[pixel + channel * w * h] * alpha + 1.f - alpha, 0.f, 1.f) - 1.f;
                }
            }
            auto outputs = llm->encode_image_outputs(n_threads, rgb, false);
            if (!expand_vision_marker(prompt, marker_start, std::move(outputs),
                                      h / llm->config.vision.patch_size, w / llm->config.vision.patch_size,
                                      images, deepstack, grids, 4096)) {
                return {};
            }
        }
        const std::set<int> layers = {5, 7, 9, 11, 13, 16, 18, 20, 22, 24, 27, 29, 31, 33, 35};
        auto states                = encode_prompt(n_threads, prompt, {0, 0}, 0, 0, images, layers, 0, false, 4096, deepstack, grids,
                                                   "", nullptr, p.prompt_input == nullptr ? nullptr : &input_template);
        if (states.empty()) {
            return {};
        }
        SDCondition result;
        result.c_crossattn = make_bundles(std::move(states), layers);
        return result;
    }
};

namespace sd {

    std::shared_ptr<Conditioner> make_llm_conditioner(ggml_backend_t backend,
                                                      const String2TensorStorage& weights,
                                                      SDVersion version,
                                                      bool enable_vision,
                                                      std::shared_ptr<DeviceResidencyManager> weight_manager,
                                                      const TokenizerConfig& tokenizers) {
        return std::make_shared<LLMEmbedder>(backend, weights, version, enable_vision, std::move(weight_manager), tokenizers);
    }

    std::shared_ptr<Conditioner> make_fibo2_conditioner(ggml_backend_t backend,
                                                        const String2TensorStorage& weights,
                                                        std::shared_ptr<DeviceResidencyManager> weight_manager,
                                                        const TokenizerConfig& tokenizers) {
        return std::make_shared<Fibo2Conditioner>(backend, weights, std::move(weight_manager), tokenizers);
    }

}  // namespace sd

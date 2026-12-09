#ifndef __SD_CONDITIONING_CONDITIONER_H__
#define __SD_CONDITIONING_CONDITIONER_H__

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "conditioning/prompt_input.h"
#include "core/tensor.hpp"
#include "ggml-backend.h"
#include "model/diffusion/minimax_h3_reference.hpp"

struct GGMLRunner;
enum class SDAttentionType;
struct WeightAdapter;

namespace sd {
    struct TextualInversion;
    Tensor<float> apply_token_weights(Tensor<float> hidden_states, const std::vector<float>& weights);
}

struct SDCondition {
    sd::Tensor<float> c_crossattn;
    sd::Tensor<float> c_vector;
    sd::Tensor<float> c_concat;
    sd::Tensor<int32_t> c_t5_ids;
    sd::Tensor<float> c_t5_weights;
    sd::Tensor<int32_t> c_input_ids;
    sd::Tensor<int32_t> c_position_ids;
    sd::Tensor<int32_t> c_token_types;
    sd::Tensor<int32_t> c_vinput_mask;
    std::vector<std::pair<int, sd::Tensor<float>>> c_image_embeds;
    std::vector<sd::Tensor<float>> c_ref_images;
    std::vector<sd::Tensor<float>> c_ref_audios;
    std::vector<MiniMaxH3ReferenceBlock> c_reference_blocks;

    std::vector<sd::Tensor<float>> extra_c_crossattns;

    SDCondition() = default;

    SDCondition(sd::Tensor<float> c_crossattn,
                sd::Tensor<float> c_vector,
                sd::Tensor<float> c_concat)
        : c_crossattn(std::move(c_crossattn)), c_vector(std::move(c_vector)), c_concat(std::move(c_concat)) {}

    bool empty() const {
        if (!c_crossattn.empty() || !c_vector.empty() || !c_concat.empty() ||
            !c_t5_ids.empty() || !c_t5_weights.empty() ||
            !c_input_ids.empty() || !c_position_ids.empty() ||
            !c_token_types.empty() || !c_vinput_mask.empty()) {
            return false;
        }

        for (const auto& image_embed : c_image_embeds) {
            if (!image_embed.second.empty()) {
                return false;
            }
        }

        for (const auto& tensor : c_ref_images) {
            if (!tensor.empty()) {
                return false;
            }
        }

        for (const auto& tensor : c_ref_audios) {
            if (!tensor.empty()) {
                return false;
            }
        }

        for (const auto& tensor : extra_c_crossattns) {
            if (!tensor.empty()) {
                return false;
            }
        }

        return true;
    }
};

enum class MiniMaxH3PresentationKind {
    IMAGE,
    VIDEO,
    AUDIO,
};

struct MiniMaxH3PresentationItem {
    MiniMaxH3PresentationKind kind = MiniMaxH3PresentationKind::IMAGE;
    std::vector<sd::Tensor<float>> frames;
    std::vector<float> timestamps;
};

struct ConditionerParams {
    std::string text;
    const sd::PromptInput* prompt_input                                 = nullptr;
    int clip_skip                                                       = -1;
    int width                                                           = -1;
    int height                                                          = -1;
    bool zero_out_masked                                                = false;
    const std::vector<sd::Tensor<float>>* ref_images                    = nullptr;  // for qwen image edit
    const std::vector<MiniMaxH3PresentationItem>* minimax_h3_references = nullptr;
    std::optional<std::string> system_prompt;
    bool raw = false;
    std::shared_ptr<sd::TextualInversion> textual_inversion;
};

struct Conditioner {
    virtual int resolve_clip_skip(int) const { return 0; }
    virtual bool supports_prompt_images() const { return false; }
    virtual size_t max_reference_images() const { return 0; }
    virtual bool supports_multimodal_prompt() const { return false; }
    virtual bool supports_prompt_formatting() const { return false; }
    virtual ~Conditioner() = default;

public:
    virtual SDCondition get_learned_condition(int n_threads,
                                              const ConditionerParams& conditioner_params) = 0;
    virtual void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors)           = 0;
    virtual void get_param_tensor_ops(std::map<ggml_tensor*, enum ggml_op>& tensor_ops) {}
    virtual void set_max_graph_vram_bytes(size_t max_vram_bytes) {}
    virtual void set_runtime_backends(const std::vector<ggml_backend_t>& backends) {}
    virtual void set_graph_cut_layer_split_enabled(bool enabled) {}
    virtual void set_graph_cut_layer_split_backend_vram_limits(const std::vector<size_t>& limits) {}
    virtual void get_layer_split_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {}
    virtual void for_each_runner(const std::function<void(GGMLRunner&)>& visit) = 0;
    void set_attention_type(SDAttentionType type);
    void set_linear_i8_enabled(bool enabled);
    virtual void set_scale_overrides(float linear_scale, float attn_scale) {}
    virtual void set_weight_adapter(const std::shared_ptr<WeightAdapter>& adapter) {}
    virtual void runner_end() {}
};

#endif  // __SD_CONDITIONING_CONDITIONER_H__

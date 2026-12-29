#include <initializer_list>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>

#include "core/util.h"
#include "name_conversion.h"

std::string convert_relayvsr_tensor_name(std::string name) {
    if (!starts_with(name, "wan."))
        return name;
    const std::vector<std::pair<std::string, std::string>> mappings = {
        {"positive_conditioning", "prompt_embeds"},
        {"lq_proj_in.linear.", "lq_proj.out_proj."},
        {"lq_proj_in.", "lq_proj."},
        {"text_embedding.0.", "condition_embedder.text_embedder.linear_1."},
        {"text_embedding.2.", "condition_embedder.text_embedder.linear_2."},
        {"time_embedding.0.", "condition_embedder.time_embedder.linear_1."},
        {"time_embedding.2.", "condition_embedder.time_embedder.linear_2."},
        {"time_projection.1.", "condition_embedder.time_proj."},
        {"head.head.", "proj_out."},
        {"head.modulation", "scale_shift_table"},
        {".norm3.", ".norm2."},
        {".modulation", ".scale_shift_table"},
        {".ffn.0.", ".ffn.net.0.proj."},
        {".ffn.2.", ".ffn.net.2."},
        {".self_attn.", ".attn1."},
        {".cross_attn.", ".attn2."},
        {".q.", ".to_q."},
        {".k.", ".to_k."},
        {".v.", ".to_v."},
        {".o.", ".to_out.0."},
    };
    for (const auto& mapping : mappings) {
        auto pos = name.find(mapping.first);
        if (pos != std::string::npos)
            name.replace(pos, mapping.first.size(), mapping.second);
    }
    return name;
}

void replace_with_name_map(std::string& name, const std::vector<std::pair<std::string, std::string>>& name_map) {
    for (auto kv : name_map) {
        size_t pos = name.find(kv.first);
        if (pos != std::string::npos) {
            name.replace(pos, kv.first.size(), kv.second);
        }
    }
}

void replace_with_prefix_map(std::string& name, const std::vector<std::pair<std::string, std::string>>& prefix_map) {
    for (const auto& [old_prefix, new_prefix] : prefix_map) {
        if (starts_with(name, old_prefix)) {
            name = new_prefix + name.substr(old_prefix.size());
            break;
        }
    }
}

void replace_with_prefix_map(std::string& name, const std::unordered_map<std::string, std::string>& prefix_map) {
    for (const auto& [old_prefix, new_prefix] : prefix_map) {
        if (starts_with(name, old_prefix)) {
            name = new_prefix + name.substr(old_prefix.size());
            break;
        }
    }
}

std::string convert_open_clip_to_hf_clip_name(std::string name) {
    static const std::unordered_map<std::string, std::string> open_clip_to_hf_clip_model = {
        {"model.ln_final.bias", "transformer.text_model.final_layer_norm.bias"},
        {"model.ln_final.weight", "transformer.text_model.final_layer_norm.weight"},
        {"model.positional_embedding", "transformer.text_model.embeddings.position_embedding.weight"},
        {"model.token_embedding.weight", "transformer.text_model.embeddings.token_embedding.weight"},
        {"model.text_projection", "transformer.text_model.text_projection"},
        {"model.visual.class_embedding", "transformer.vision_model.embeddings.class_embedding"},
        {"model.visual.conv1.weight", "transformer.vision_model.embeddings.patch_embedding.weight"},
        {"model.visual.ln_post.bias", "transformer.vision_model.post_layernorm.bias"},
        {"model.visual.ln_post.weight", "transformer.vision_model.post_layernorm.weight"},
        {"model.visual.ln_pre.bias", "transformer.vision_model.pre_layernorm.bias"},
        {"model.visual.ln_pre.weight", "transformer.vision_model.pre_layernorm.weight"},
        {"model.visual.positional_embedding", "transformer.vision_model.embeddings.position_embedding.weight"},
        {"model.visual.proj", "transformer.visual_projection.weight"},
    };

    static const std::unordered_map<std::string, std::string> open_clip_to_hf_clip_resblock = {
        {"attn.in_proj_bias", "self_attn.in_proj.bias"},
        {"attn.in_proj_weight", "self_attn.in_proj.weight"},
        {"attn.out_proj.bias", "self_attn.out_proj.bias"},
        {"attn.out_proj.weight", "self_attn.out_proj.weight"},
        {"ln_1.bias", "layer_norm1.bias"},
        {"ln_1.weight", "layer_norm1.weight"},
        {"ln_2.bias", "layer_norm2.bias"},
        {"ln_2.weight", "layer_norm2.weight"},
        {"mlp.c_fc.bias", "mlp.fc1.bias"},
        {"mlp.c_fc.weight", "mlp.fc1.weight"},
        {"mlp.c_proj.bias", "mlp.fc2.bias"},
        {"mlp.c_proj.weight", "mlp.fc2.weight"},
    };

    static const std::unordered_map<std::string, std::string> cond_model_name_map = {
        {"transformer.vision_model.pre_layrnorm.weight", "transformer.vision_model.pre_layernorm.weight"},
        {"transformer.vision_model.pre_layrnorm.bias", "transformer.vision_model.pre_layernorm.bias"},
    };

    if (open_clip_to_hf_clip_model.find(name) != open_clip_to_hf_clip_model.end()) {
        name = open_clip_to_hf_clip_model.at(name);
    }

    if (cond_model_name_map.find(name) != cond_model_name_map.end()) {
        name = cond_model_name_map.at(name);
    }

    std::string open_clip_resblock_prefix = "model.transformer.resblocks.";
    std::string hf_clip_resblock_prefix   = "transformer.text_model.encoder.layers.";

    auto replace_suffix = [&]() {
        if (name.find(open_clip_resblock_prefix) == 0) {
            std::string remain = name.substr(open_clip_resblock_prefix.length());
            std::string idx    = remain.substr(0, remain.find("."));
            if (idx.length() == remain.length()) {
                return;
            }
            std::string suffix = remain.substr(idx.length() + 1);

            if (open_clip_to_hf_clip_resblock.find(suffix) != open_clip_to_hf_clip_resblock.end()) {
                std::string new_suffix = open_clip_to_hf_clip_resblock.at(suffix);
                name                   = hf_clip_resblock_prefix + idx + "." + new_suffix;
            }
        }
    };

    replace_suffix();

    open_clip_resblock_prefix = "model.visual.transformer.resblocks.";
    hf_clip_resblock_prefix   = "transformer.vision_model.encoder.layers.";

    replace_suffix();

    return name;
}

std::string convert_llada2_moe_te_name(std::string name);

static std::string convert_ming_image_te_name(std::string name) {
    if (name == "llm.query_tokens") {
        name = "llm.query_tokens_dict.16x16";
    }
    if (name == "connector.query_tokens") {
        name = "connector.query_tokens_dict.16x16";
    }
    static const std::vector<std::pair<std::string, std::string>> name_map = {
        {"thinker.", "backbone."},
        {"attention.", "self_attn."},
        {"self_attn.dense.", "self_attn.o_proj."},
        {"gate.proj.", "gate."},
    };
    replace_with_name_map(name, name_map);
    return name;
}

std::string convert_cond_stage_model_name(std::string name, std::string prefix, SDVersion version) {
    const bool connector = prefix == "text_encoders." && starts_with(name, "connector.");
    if (connector && version != VERSION_MING_IMAGE)
        return name;
    if (version == VERSION_MING_IMAGE && prefix == "text_encoders." && (starts_with(name, "llm.") || connector)) {
        name = convert_ming_image_te_name(name);
    }

    static const std::vector<std::pair<std::string, std::string>> clip_name_map{
        {"transformer.text_projection.weight", "transformer.text_model.text_projection"},
        {"model.text_projection.weight", "transformer.text_model.text_projection"},
        {"vision_model.visual_projection.weight", "visual_projection.weight"},
    };

    // llama.cpp to original
    static const std::vector<std::pair<std::string, std::string>> t5_name_map{
        {"enc.", "encoder."},
        {"blk.", "block."},
        {"output_norm.", "final_layer_norm."},
        {"attn_q.", "layer.0.SelfAttention.q."},
        {"attn_k.", "layer.0.SelfAttention.k."},
        {"attn_v.", "layer.0.SelfAttention.v."},
        {"attn_o.", "layer.0.SelfAttention.o."},
        {"attn_norm.", "layer.0.layer_norm."},
        {"ffn_norm.", "layer.1.layer_norm."},
        {"ffn_up.", "layer.1.DenseReluDense.wi_1."},
        {"ffn_down.", "layer.1.DenseReluDense.wo."},
        {"ffn_gate.", "layer.1.DenseReluDense.wi_0."},
        {"attn_rel_b.", "layer.0.SelfAttention.relative_attention_bias."},
        {"token_embd.", "shared."},
    };

    static const std::vector<std::pair<std::string, std::string>> llm_name_map{
        {"attn_sinks.weight", "self_attn.sinks"},
        {"token_embd.", "model.embed_tokens."},
        {"blk.", "model.layers."},
        {"attn_q.", "self_attn.q_proj."},
        {"attn_k.", "self_attn.k_proj."},
        {"attn_v.", "self_attn.v_proj."},
        {"attn_q_norm.", "self_attn.q_norm."},
        {"attn_k_norm.", "self_attn.k_norm."},
        {"attn_output.", "self_attn.o_proj."},
        {"attn_norm.", "input_layernorm."},
        {"attn_post_norm.", "post_attention_norm."},
        {"ffn_gate_inp.", "mlp.router."},
        {"ffn_gate_exps.", "mlp.experts.gate_proj."},
        {"ffn_up_exps.", "mlp.experts.up_proj."},
        {"ffn_down_exps.", "mlp.experts.down_proj."},
        {"ffn_down.", "mlp.down_proj."},
        {"ffn_gate.", "mlp.gate_proj."},
        {"ffn_up.", "mlp.up_proj."},
        {"ffn_post_norm.", "post_ffw_norm."},
        {"ffn_norm.", "post_attention_layernorm."},
        {"layer_output_scale.weight", "layer_scalar"},
        {"output_norm.", "model.norm."},
    };

    static const std::vector<std::pair<std::string, std::string>> llm_vision_name_map{
        {"mm.", "merger.mlp."},
        {"v.post_ln.", "merger.ln_q."},
        {"v.patch_embd.weight", "patch_embed.proj.0.weight"},
        {"patch_embed.proj.0.weight.1", "patch_embed.proj.1.weight"},
        {"v.patch_embd.weight.1", "patch_embed.proj.1.weight"},
        {"v.blk.", "blocks."},
        {"attn_q.", "attn.q_proj."},
        {"attn_k.", "attn.k_proj."},
        {"attn_v.", "attn.v_proj."},
        {"attn_out.", "attn.proj."},
        {"ffn_down.", "mlp.down_proj."},
        {"ffn_gate.", "mlp.gate_proj."},
        {"ffn_up.", "mlp.up_proj."},
        {"ln1.", "norm1."},
        {"ln2.", "norm2."},
    };
    if (contains(name, "t5xxl")) {
        replace_with_name_map(name, t5_name_map);
    } else if (contains(name, "llm") || connector) {
        if (contains(name, "llm.visual")) {
            replace_with_name_map(name, llm_vision_name_map);
        } else {
            replace_with_name_map(name, llm_name_map);
            name                              = convert_llada2_moe_te_name(name);
            const std::string language_prefix = "llm.model.language_model.";
            if (starts_with(name, language_prefix)) {
                name = "llm.model." + name.substr(language_prefix.size());
            }
        }
    } else {
        name = convert_open_clip_to_hf_clip_name(name);
        replace_with_name_map(name, clip_name_map);
    }
    return name;
}

std::string convert_qwen3_vl_vision_name(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> qwen3_vl_deepstack_name_map{
        {"v.deepstack_merger_list.", "deepstack_merger_list."},
        {"v.deepstack.5.", "deepstack_merger_list.0."},
        {"v.deepstack.8.", "deepstack_merger_list.0."},
        {"v.deepstack.11.", "deepstack_merger_list.1."},
        {"v.deepstack.16.", "deepstack_merger_list.1."},
        {"v.deepstack.17.", "deepstack_merger_list.2."},
        {"v.deepstack.24.", "deepstack_merger_list.2."},
        {"fc1.", "linear_fc1."},
        {"fc2.", "linear_fc2."},
        {"ffn_up.", "linear_fc1."},
        {"ffn_down.", "linear_fc2."},
        {"ffn_norm.", "norm."},
    };
    static const std::vector<std::pair<std::string, std::string>> qwen3_vl_vision_name_map{
        {"mm.0.", "merger.linear_fc1."},
        {"mm.2.", "merger.linear_fc2."},
        {"v.post_ln.", "merger.norm."},
        {"v.position_embd.weight", "pos_embed.weight"},
        {"v.patch_embd.weight.1", "patch_embed.proj.1.weight"},
        {"v.patch_embd.weight", "patch_embed.proj.0.weight"},
        {"v.patch_embd.bias", "patch_embed.bias"},
        {"v.blk.", "blocks."},
        {"attn_qkv.", "attn.qkv."},
        {"attn_out.", "attn.proj."},
        {"ffn_up.", "mlp.linear_fc1."},
        {"ffn_down.", "mlp.linear_fc2."},
        {"ln1.", "norm1."},
        {"ln2.", "norm2."},
    };
    if (contains(name, "v.deepstack_merger_list.") || contains(name, "v.deepstack.")) {
        replace_with_name_map(name, qwen3_vl_deepstack_name_map);
        return name;
    }
    replace_with_name_map(name, qwen3_vl_vision_name_map);
    return name;
}

// ref: https://github.com/huggingface/diffusers/blob/main/scripts/convert_diffusers_to_original_stable_diffusion.py
std::string convert_diffusers_unet_to_original_sd1(std::string name) {
    // (stable-diffusion, HF Diffusers)
    static const std::vector<std::pair<std::string, std::string>> unet_conversion_map = {
        {"time_embed.0.weight", "time_embedding.linear_1.weight"},
        {"time_embed.0.bias", "time_embedding.linear_1.bias"},
        {"time_embed.2.weight", "time_embedding.linear_2.weight"},
        {"time_embed.2.bias", "time_embedding.linear_2.bias"},
        {"input_blocks.0.0.weight", "conv_in.weight"},
        {"input_blocks.0.0.bias", "conv_in.bias"},
        {"out.0.weight", "conv_norm_out.weight"},
        {"out.0.bias", "conv_norm_out.bias"},
        {"out.2.weight", "conv_out.weight"},
        {"out.2.bias", "conv_out.bias"},
    };

    static const std::vector<std::pair<std::string, std::string>> unet_conversion_map_resnet = {
        {"in_layers.0", "norm1"},
        {"in_layers.2", "conv1"},
        {"out_layers.0", "norm2"},
        {"out_layers.3", "conv2"},
        {"emb_layers.1", "time_emb_proj"},
        {"skip_connection", "conv_shortcut"},
    };

    static const auto unet_conversion_map_layer = [] {
        std::vector<std::pair<std::string, std::string>> unet_conversion_map_layer;
        for (int i = 0; i < 4; ++i) {
            // down_blocks
            for (int j = 0; j < 2; ++j) {
                std::string hf_down_res_prefix = "down_blocks." + std::to_string(i) + ".resnets." + std::to_string(j) + ".";
                std::string sd_down_res_prefix = "input_blocks." + std::to_string(3 * i + j + 1) + ".0.";
                unet_conversion_map_layer.emplace_back(sd_down_res_prefix, hf_down_res_prefix);

                if (i < 3) {
                    std::string hf_down_atn_prefix = "down_blocks." + std::to_string(i) + ".attentions." + std::to_string(j) + ".";
                    std::string sd_down_atn_prefix = "input_blocks." + std::to_string(3 * i + j + 1) + ".1.";
                    unet_conversion_map_layer.emplace_back(sd_down_atn_prefix, hf_down_atn_prefix);
                }
            }

            // up_blocks
            for (int j = 0; j < 3; ++j) {
                std::string hf_up_res_prefix = "up_blocks." + std::to_string(i) + ".resnets." + std::to_string(j) + ".";
                std::string sd_up_res_prefix = "output_blocks." + std::to_string(3 * i + j) + ".0.";
                unet_conversion_map_layer.emplace_back(sd_up_res_prefix, hf_up_res_prefix);

                if (/*i > 0*/ true) {  // for tiny unet
                    std::string hf_up_atn_prefix = "up_blocks." + std::to_string(i) + ".attentions." + std::to_string(j) + ".";
                    std::string sd_up_atn_prefix = "output_blocks." + std::to_string(3 * i + j) + ".1.";
                    unet_conversion_map_layer.emplace_back(sd_up_atn_prefix, hf_up_atn_prefix);
                }
            }

            if (i < 3) {
                std::string hf_downsample_prefix = "down_blocks." + std::to_string(i) + ".downsamplers.0.conv.";
                std::string sd_downsample_prefix = "input_blocks." + std::to_string(3 * (i + 1)) + ".0.op.";
                unet_conversion_map_layer.emplace_back(sd_downsample_prefix, hf_downsample_prefix);

                std::string hf_upsample_prefix = "up_blocks." + std::to_string(i) + ".upsamplers.0.";
                std::string sd_upsample_prefix = "output_blocks." + std::to_string(3 * i + 2) + "." + std::to_string(i == 0 ? 1 : 2) + ".";
                unet_conversion_map_layer.emplace_back(sd_upsample_prefix, hf_upsample_prefix);
            }
        }

        // mid block
        unet_conversion_map_layer.emplace_back("middle_block.1.", "mid_block.attentions.0.");
        for (int j = 0; j < 2; ++j) {
            std::string hf_mid_res_prefix = "mid_block.resnets." + std::to_string(j) + ".";
            std::string sd_mid_res_prefix = "middle_block." + std::to_string(2 * j) + ".";
            unet_conversion_map_layer.emplace_back(sd_mid_res_prefix, hf_mid_res_prefix);
        }
        return unet_conversion_map_layer;
    }();

    std::string result = name;

    for (const auto& p : unet_conversion_map) {
        if (result == p.second) {
            result = p.first;
            return result;
        }
    }

    if (contains(result, "resnets")) {
        for (const auto& p : unet_conversion_map_resnet) {
            size_t pos = result.find(p.second);
            if (pos != std::string::npos) {
                result.replace(pos, p.second.size(), p.first);
            }
        }
    }

    for (const auto& p : unet_conversion_map_layer) {
        size_t pos = result.find(p.second);
        if (pos != std::string::npos) {
            result.replace(pos, p.second.size(), p.first);
        }
    }

    static const std::vector<std::pair<std::string, std::string>> name_map{
        {"to_out.weight", "to_out.0.weight"},
        {"to_out.bias", "to_out.0.bias"},
    };
    replace_with_name_map(result, name_map);

    return result;
}

// ref: https://github.com/huggingface/diffusers/blob/main/scripts/convert_diffusers_to_original_sdxl.py

std::string convert_diffusers_unet_to_original_sdxl(std::string name) {
    // (stable-diffusion, HF Diffusers)
    static const std::vector<std::pair<std::string, std::string>> unet_conversion_map = {
        {"time_embed.0.weight", "time_embedding.linear_1.weight"},
        {"time_embed.0.bias", "time_embedding.linear_1.bias"},
        {"time_embed.2.weight", "time_embedding.linear_2.weight"},
        {"time_embed.2.bias", "time_embedding.linear_2.bias"},
        {"input_blocks.0.0.weight", "conv_in.weight"},
        {"input_blocks.0.0.bias", "conv_in.bias"},
        {"out.0.weight", "conv_norm_out.weight"},
        {"out.0.bias", "conv_norm_out.bias"},
        {"out.2.weight", "conv_out.weight"},
        {"out.2.bias", "conv_out.bias"},

        // --- SDXL add_embedding mappings ---
        {"label_emb.0.0.weight", "add_embedding.linear_1.weight"},
        {"label_emb.0.0.bias", "add_embedding.linear_1.bias"},
        {"label_emb.0.2.weight", "add_embedding.linear_2.weight"},
        {"label_emb.0.2.bias", "add_embedding.linear_2.bias"},
    };

    static const std::vector<std::pair<std::string, std::string>> unet_conversion_map_resnet = {
        {"in_layers.0", "norm1"},
        {"in_layers.2", "conv1"},
        {"out_layers.0", "norm2"},
        {"out_layers.3", "conv2"},
        {"emb_layers.1", "time_emb_proj"},
        {"skip_connection", "conv_shortcut"},
    };

    static const auto unet_conversion_map_layer = [] {
        std::vector<std::pair<std::string, std::string>> unet_conversion_map_layer;
        for (int i = 0; i < 3; ++i) {
            // --- down_blocks ---
            for (int j = 0; j < 2; ++j) {
                std::string hf_down_res_prefix = "down_blocks." + std::to_string(i) + ".resnets." + std::to_string(j) + ".";
                std::string sd_down_res_prefix = "input_blocks." + std::to_string(3 * i + j + 1) + ".0.";
                unet_conversion_map_layer.emplace_back(sd_down_res_prefix, hf_down_res_prefix);

                if (i > 0) {
                    std::string hf_down_atn_prefix = "down_blocks." + std::to_string(i) + ".attentions." + std::to_string(j) + ".";
                    std::string sd_down_atn_prefix = "input_blocks." + std::to_string(3 * i + j + 1) + ".1.";
                    unet_conversion_map_layer.emplace_back(sd_down_atn_prefix, hf_down_atn_prefix);
                }
            }

            // --- up_blocks ---
            for (int j = 0; j < 4; ++j) {
                std::string hf_up_res_prefix = "up_blocks." + std::to_string(i) + ".resnets." + std::to_string(j) + ".";
                std::string sd_up_res_prefix = "output_blocks." + std::to_string(3 * i + j) + ".0.";
                unet_conversion_map_layer.emplace_back(sd_up_res_prefix, hf_up_res_prefix);

                if (i < 2) {
                    std::string hf_up_atn_prefix = "up_blocks." + std::to_string(i) + ".attentions." + std::to_string(j) + ".";
                    std::string sd_up_atn_prefix = "output_blocks." + std::to_string(3 * i + j) + ".1.";
                    unet_conversion_map_layer.emplace_back(sd_up_atn_prefix, hf_up_atn_prefix);
                }
            }

            if (i < 3) {
                std::string hf_downsample_prefix = "down_blocks." + std::to_string(i) + ".downsamplers.0.conv.";
                std::string sd_downsample_prefix = "input_blocks." + std::to_string(3 * (i + 1)) + ".0.op.";
                unet_conversion_map_layer.emplace_back(sd_downsample_prefix, hf_downsample_prefix);

                std::string hf_upsample_prefix = "up_blocks." + std::to_string(i) + ".upsamplers.0.";
                std::string sd_upsample_prefix =
                    "output_blocks." + std::to_string(3 * i + 2) + "." + std::to_string(i == 0 ? 1 : 2) + ".";
                unet_conversion_map_layer.emplace_back(sd_upsample_prefix, hf_upsample_prefix);
            }
        }

        unet_conversion_map_layer.emplace_back("output_blocks.2.2.conv.", "output_blocks.2.1.conv.");

        // mid block
        unet_conversion_map_layer.emplace_back("middle_block.1.", "mid_block.attentions.0.");
        for (int j = 0; j < 2; ++j) {
            std::string hf_mid_res_prefix = "mid_block.resnets." + std::to_string(j) + ".";
            std::string sd_mid_res_prefix = "middle_block." + std::to_string(2 * j) + ".";
            unet_conversion_map_layer.emplace_back(sd_mid_res_prefix, hf_mid_res_prefix);
        }
        return unet_conversion_map_layer;
    }();

    std::string result = name;

    for (const auto& p : unet_conversion_map) {
        if (result == p.second) {
            result = p.first;
            return result;
        }
    }

    if (contains(result, "resnets")) {
        for (const auto& p : unet_conversion_map_resnet) {
            size_t pos = result.find(p.second);
            if (pos != std::string::npos) {
                result.replace(pos, p.second.size(), p.first);
            }
        }
    }

    for (const auto& p : unet_conversion_map_layer) {
        size_t pos = result.find(p.second);
        if (pos != std::string::npos) {
            result.replace(pos, p.second.size(), p.first);
        }
    }

    static const std::vector<std::pair<std::string, std::string>> name_map{
        {"to_out.weight", "to_out.0.weight"},
        {"to_out.bias", "to_out.0.bias"},
    };
    replace_with_name_map(result, name_map);

    return result;
}

std::string convert_diffusers_dit_to_original_sd3(std::string name) {
    static const auto sd3_name_map = [] {
        int num_layers = 38;
        std::unordered_map<std::string, std::string> sd3_name_map;
        // --- time_text_embed ---
        sd3_name_map["time_text_embed.timestep_embedder.linear_1.weight"] = "t_embedder.mlp.0.weight";
        sd3_name_map["time_text_embed.timestep_embedder.linear_1.bias"]   = "t_embedder.mlp.0.bias";
        sd3_name_map["time_text_embed.timestep_embedder.linear_2.weight"] = "t_embedder.mlp.2.weight";
        sd3_name_map["time_text_embed.timestep_embedder.linear_2.bias"]   = "t_embedder.mlp.2.bias";

        sd3_name_map["time_text_embed.text_embedder.linear_1.weight"] = "y_embedder.mlp.0.weight";
        sd3_name_map["time_text_embed.text_embedder.linear_1.bias"]   = "y_embedder.mlp.0.bias";
        sd3_name_map["time_text_embed.text_embedder.linear_2.weight"] = "y_embedder.mlp.2.weight";
        sd3_name_map["time_text_embed.text_embedder.linear_2.bias"]   = "y_embedder.mlp.2.bias";

        sd3_name_map["pos_embed.pos_embed"]   = "pos_embed";
        sd3_name_map["pos_embed.proj.weight"] = "x_embedder.proj.weight";
        sd3_name_map["pos_embed.proj.bias"]   = "x_embedder.proj.bias";

        // --- transformer blocks ---
        for (int i = 0; i < num_layers; ++i) {
            std::string block_prefix = "transformer_blocks." + std::to_string(i) + ".";
            std::string dst_prefix   = "joint_blocks." + std::to_string(i) + ".";

            sd3_name_map[block_prefix + "norm1.linear.weight"]         = dst_prefix + "x_block.adaLN_modulation.1.weight";
            sd3_name_map[block_prefix + "norm1.linear.bias"]           = dst_prefix + "x_block.adaLN_modulation.1.bias";
            sd3_name_map[block_prefix + "norm1_context.linear.weight"] = dst_prefix + "context_block.adaLN_modulation.1.weight";
            sd3_name_map[block_prefix + "norm1_context.linear.bias"]   = dst_prefix + "context_block.adaLN_modulation.1.bias";

            // attn
            sd3_name_map[block_prefix + "attn.to_q.weight"] = dst_prefix + "x_block.attn.qkv.weight";
            sd3_name_map[block_prefix + "attn.to_q.bias"]   = dst_prefix + "x_block.attn.qkv.bias";
            sd3_name_map[block_prefix + "attn.to_k.weight"] = dst_prefix + "x_block.attn.qkv.weight.1";
            sd3_name_map[block_prefix + "attn.to_k.bias"]   = dst_prefix + "x_block.attn.qkv.bias.1";
            sd3_name_map[block_prefix + "attn.to_v.weight"] = dst_prefix + "x_block.attn.qkv.weight.2";
            sd3_name_map[block_prefix + "attn.to_v.bias"]   = dst_prefix + "x_block.attn.qkv.bias.2";

            sd3_name_map[block_prefix + "attn.add_q_proj.weight"] = dst_prefix + "context_block.attn.qkv.weight";
            sd3_name_map[block_prefix + "attn.add_q_proj.bias"]   = dst_prefix + "context_block.attn.qkv.bias";
            sd3_name_map[block_prefix + "attn.add_k_proj.weight"] = dst_prefix + "context_block.attn.qkv.weight.1";
            sd3_name_map[block_prefix + "attn.add_k_proj.bias"]   = dst_prefix + "context_block.attn.qkv.bias.1";
            sd3_name_map[block_prefix + "attn.add_v_proj.weight"] = dst_prefix + "context_block.attn.qkv.weight.2";
            sd3_name_map[block_prefix + "attn.add_v_proj.bias"]   = dst_prefix + "context_block.attn.qkv.bias.2";

            // attn2
            sd3_name_map[block_prefix + "attn2.to_q.weight"] = dst_prefix + "x_block.attn2.qkv.weight";
            sd3_name_map[block_prefix + "attn2.to_q.bias"]   = dst_prefix + "x_block.attn2.qkv.bias";
            sd3_name_map[block_prefix + "attn2.to_k.weight"] = dst_prefix + "x_block.attn2.qkv.weight.1";
            sd3_name_map[block_prefix + "attn2.to_k.bias"]   = dst_prefix + "x_block.attn2.qkv.bias.1";
            sd3_name_map[block_prefix + "attn2.to_v.weight"] = dst_prefix + "x_block.attn2.qkv.weight.2";
            sd3_name_map[block_prefix + "attn2.to_v.bias"]   = dst_prefix + "x_block.attn2.qkv.bias.2";

            sd3_name_map[block_prefix + "attn2.add_q_proj.weight"] = dst_prefix + "context_block.attn2.qkv.weight";
            sd3_name_map[block_prefix + "attn2.add_q_proj.bias"]   = dst_prefix + "context_block.attn2.qkv.bias";
            sd3_name_map[block_prefix + "attn2.add_k_proj.weight"] = dst_prefix + "context_block.attn2.qkv.weight.1";
            sd3_name_map[block_prefix + "attn2.add_k_proj.bias"]   = dst_prefix + "context_block.attn2.qkv.bias.1";
            sd3_name_map[block_prefix + "attn2.add_v_proj.weight"] = dst_prefix + "context_block.attn2.qkv.weight.2";
            sd3_name_map[block_prefix + "attn2.add_v_proj.bias"]   = dst_prefix + "context_block.attn2.qkv.bias.2";

            // norm
            sd3_name_map[block_prefix + "attn.norm_q.weight"]       = dst_prefix + "x_block.attn.ln_q.weight";
            sd3_name_map[block_prefix + "attn.norm_k.weight"]       = dst_prefix + "x_block.attn.ln_k.weight";
            sd3_name_map[block_prefix + "attn.norm_added_q.weight"] = dst_prefix + "context_block.attn.ln_q.weight";
            sd3_name_map[block_prefix + "attn.norm_added_k.weight"] = dst_prefix + "context_block.attn.ln_k.weight";

            // norm2
            sd3_name_map[block_prefix + "attn2.norm_q.weight"] = dst_prefix + "x_block.attn2.ln_q.weight";
            sd3_name_map[block_prefix + "attn2.norm_k.weight"] = dst_prefix + "x_block.attn2.ln_k.weight";

            // ff
            sd3_name_map[block_prefix + "ff.net.0.proj.weight"] = dst_prefix + "x_block.mlp.fc1.weight";
            sd3_name_map[block_prefix + "ff.net.0.proj.bias"]   = dst_prefix + "x_block.mlp.fc1.bias";
            sd3_name_map[block_prefix + "ff.net.2.weight"]      = dst_prefix + "x_block.mlp.fc2.weight";
            sd3_name_map[block_prefix + "ff.net.2.bias"]        = dst_prefix + "x_block.mlp.fc2.bias";

            sd3_name_map[block_prefix + "ff_context.net.0.proj.weight"] = dst_prefix + "context_block.mlp.fc1.weight";
            sd3_name_map[block_prefix + "ff_context.net.0.proj.bias"]   = dst_prefix + "context_block.mlp.fc1.bias";
            sd3_name_map[block_prefix + "ff_context.net.2.weight"]      = dst_prefix + "context_block.mlp.fc2.weight";
            sd3_name_map[block_prefix + "ff_context.net.2.bias"]        = dst_prefix + "context_block.mlp.fc2.bias";

            // output projections
            sd3_name_map[block_prefix + "attn.to_out.0.weight"]   = dst_prefix + "x_block.attn.proj.weight";
            sd3_name_map[block_prefix + "attn.to_out.0.bias"]     = dst_prefix + "x_block.attn.proj.bias";
            sd3_name_map[block_prefix + "attn.to_add_out.weight"] = dst_prefix + "context_block.attn.proj.weight";
            sd3_name_map[block_prefix + "attn.to_add_out.bias"]   = dst_prefix + "context_block.attn.proj.bias";

            // output projections 2
            sd3_name_map[block_prefix + "attn2.to_out.0.weight"]   = dst_prefix + "x_block.attn2.proj.weight";
            sd3_name_map[block_prefix + "attn2.to_out.0.bias"]     = dst_prefix + "x_block.attn2.proj.bias";
            sd3_name_map[block_prefix + "attn2.to_add_out.weight"] = dst_prefix + "context_block.attn2.proj.weight";
            sd3_name_map[block_prefix + "attn2.to_add_out.bias"]   = dst_prefix + "context_block.attn2.proj.bias";
        }

        // --- final layers ---
        sd3_name_map["proj_out.weight"]        = "final_layer.linear.weight";
        sd3_name_map["proj_out.bias"]          = "final_layer.linear.bias";
        sd3_name_map["norm_out.linear.weight"] = "final_layer.adaLN_modulation.1.weight";
        sd3_name_map["norm_out.linear.bias"]   = "final_layer.adaLN_modulation.1.bias";
        return sd3_name_map;
    }();

    replace_with_prefix_map(name, sd3_name_map);

    return name;
}

std::string convert_diffusers_dit_to_original_flux(std::string name) {
    static const auto flux_name_map = [] {
        int num_layers        = 19;
        int num_single_layers = 38;
        std::unordered_map<std::string, std::string> flux_name_map;
        // --- time_embed (longcat) ---
        flux_name_map["time_embed.timestep_embedder.linear_1.weight"] = "time_in.in_layer.weight";
        flux_name_map["time_embed.timestep_embedder.linear_1.bias"]   = "time_in.in_layer.bias";
        flux_name_map["time_embed.timestep_embedder.linear_2.weight"] = "time_in.out_layer.weight";
        flux_name_map["time_embed.timestep_embedder.linear_2.bias"]   = "time_in.out_layer.bias";

        // --- time_text_embed ---
        flux_name_map["time_text_embed.timestep_embedder.linear_1.weight"] = "time_in.in_layer.weight";
        flux_name_map["time_text_embed.timestep_embedder.linear_1.bias"]   = "time_in.in_layer.bias";
        flux_name_map["time_text_embed.timestep_embedder.linear_2.weight"] = "time_in.out_layer.weight";
        flux_name_map["time_text_embed.timestep_embedder.linear_2.bias"]   = "time_in.out_layer.bias";

        flux_name_map["time_text_embed.text_embedder.linear_1.weight"] = "vector_in.in_layer.weight";
        flux_name_map["time_text_embed.text_embedder.linear_1.bias"]   = "vector_in.in_layer.bias";
        flux_name_map["time_text_embed.text_embedder.linear_2.weight"] = "vector_in.out_layer.weight";
        flux_name_map["time_text_embed.text_embedder.linear_2.bias"]   = "vector_in.out_layer.bias";

        // guidance
        flux_name_map["time_text_embed.guidance_embedder.linear_1.weight"] = "guidance_in.in_layer.weight";
        flux_name_map["time_text_embed.guidance_embedder.linear_1.bias"]   = "guidance_in.in_layer.bias";
        flux_name_map["time_text_embed.guidance_embedder.linear_2.weight"] = "guidance_in.out_layer.weight";
        flux_name_map["time_text_embed.guidance_embedder.linear_2.bias"]   = "guidance_in.out_layer.bias";

        // --- context_embedder / x_embedder ---
        flux_name_map["context_embedder.weight"] = "txt_in.weight";
        flux_name_map["context_embedder.bias"]   = "txt_in.bias";
        flux_name_map["x_embedder.weight"]       = "img_in.weight";
        flux_name_map["x_embedder.bias"]         = "img_in.bias";

        // --- double transformer blocks ---
        for (int i = 0; i < num_layers; ++i) {
            std::string block_prefix = "transformer_blocks." + std::to_string(i) + ".";
            std::string dst_prefix   = "double_blocks." + std::to_string(i) + ".";

            flux_name_map[block_prefix + "norm1.linear.weight"]         = dst_prefix + "img_mod.lin.weight";
            flux_name_map[block_prefix + "norm1.linear.bias"]           = dst_prefix + "img_mod.lin.bias";
            flux_name_map[block_prefix + "norm1_context.linear.weight"] = dst_prefix + "txt_mod.lin.weight";
            flux_name_map[block_prefix + "norm1_context.linear.bias"]   = dst_prefix + "txt_mod.lin.bias";

            // attn
            flux_name_map[block_prefix + "attn.to_q.weight"] = dst_prefix + "img_attn.qkv.weight";
            flux_name_map[block_prefix + "attn.to_q.bias"]   = dst_prefix + "img_attn.qkv.bias";
            flux_name_map[block_prefix + "attn.to_k.weight"] = dst_prefix + "img_attn.qkv.weight.1";
            flux_name_map[block_prefix + "attn.to_k.bias"]   = dst_prefix + "img_attn.qkv.bias.1";
            flux_name_map[block_prefix + "attn.to_v.weight"] = dst_prefix + "img_attn.qkv.weight.2";
            flux_name_map[block_prefix + "attn.to_v.bias"]   = dst_prefix + "img_attn.qkv.bias.2";

            flux_name_map[block_prefix + "attn.add_q_proj.weight"] = dst_prefix + "txt_attn.qkv.weight";
            flux_name_map[block_prefix + "attn.add_q_proj.bias"]   = dst_prefix + "txt_attn.qkv.bias";
            flux_name_map[block_prefix + "attn.add_k_proj.weight"] = dst_prefix + "txt_attn.qkv.weight.1";
            flux_name_map[block_prefix + "attn.add_k_proj.bias"]   = dst_prefix + "txt_attn.qkv.bias.1";
            flux_name_map[block_prefix + "attn.add_v_proj.weight"] = dst_prefix + "txt_attn.qkv.weight.2";
            flux_name_map[block_prefix + "attn.add_v_proj.bias"]   = dst_prefix + "txt_attn.qkv.bias.2";

            // norm
            flux_name_map[block_prefix + "attn.norm_q.weight"]       = dst_prefix + "img_attn.norm.query_norm.scale";
            flux_name_map[block_prefix + "attn.norm_k.weight"]       = dst_prefix + "img_attn.norm.key_norm.scale";
            flux_name_map[block_prefix + "attn.norm_added_q.weight"] = dst_prefix + "txt_attn.norm.query_norm.scale";
            flux_name_map[block_prefix + "attn.norm_added_k.weight"] = dst_prefix + "txt_attn.norm.key_norm.scale";
            // Comfy-Org/LongCat-Image stores already-converted RMSNorm tensors as *.weight.
            flux_name_map[dst_prefix + "img_attn.norm.query_norm.weight"] = dst_prefix + "img_attn.norm.query_norm.scale";
            flux_name_map[dst_prefix + "img_attn.norm.key_norm.weight"]   = dst_prefix + "img_attn.norm.key_norm.scale";
            flux_name_map[dst_prefix + "txt_attn.norm.query_norm.weight"] = dst_prefix + "txt_attn.norm.query_norm.scale";
            flux_name_map[dst_prefix + "txt_attn.norm.key_norm.weight"]   = dst_prefix + "txt_attn.norm.key_norm.scale";

            // ff
            flux_name_map[block_prefix + "ff.net.0.proj.weight"] = dst_prefix + "img_mlp.0.weight";
            flux_name_map[block_prefix + "ff.net.0.proj.bias"]   = dst_prefix + "img_mlp.0.bias";
            flux_name_map[block_prefix + "ff.net.2.weight"]      = dst_prefix + "img_mlp.2.weight";
            flux_name_map[block_prefix + "ff.net.2.bias"]        = dst_prefix + "img_mlp.2.bias";

            flux_name_map[block_prefix + "ff_context.net.0.proj.weight"] = dst_prefix + "txt_mlp.0.weight";
            flux_name_map[block_prefix + "ff_context.net.0.proj.bias"]   = dst_prefix + "txt_mlp.0.bias";
            flux_name_map[block_prefix + "ff_context.net.2.weight"]      = dst_prefix + "txt_mlp.2.weight";
            flux_name_map[block_prefix + "ff_context.net.2.bias"]        = dst_prefix + "txt_mlp.2.bias";

            // output projections
            flux_name_map[block_prefix + "attn.to_out.0.weight"]   = dst_prefix + "img_attn.proj.weight";
            flux_name_map[block_prefix + "attn.to_out.0.bias"]     = dst_prefix + "img_attn.proj.bias";
            flux_name_map[block_prefix + "attn.to_add_out.weight"] = dst_prefix + "txt_attn.proj.weight";
            flux_name_map[block_prefix + "attn.to_add_out.bias"]   = dst_prefix + "txt_attn.proj.bias";
        }

        // --- single transformer blocks ---
        for (int i = 0; i < num_single_layers; ++i) {
            std::string block_prefix = "single_transformer_blocks." + std::to_string(i) + ".";
            std::string dst_prefix   = "single_blocks." + std::to_string(i) + ".";

            flux_name_map[block_prefix + "norm.linear.weight"] = dst_prefix + "modulation.lin.weight";
            flux_name_map[block_prefix + "norm.linear.bias"]   = dst_prefix + "modulation.lin.bias";

            flux_name_map[block_prefix + "attn.to_q.weight"] = dst_prefix + "linear1.weight";
            flux_name_map[block_prefix + "attn.to_q.bias"]   = dst_prefix + "linear1.bias";
            flux_name_map[block_prefix + "attn.to_k.weight"] = dst_prefix + "linear1.weight.1";
            flux_name_map[block_prefix + "attn.to_k.bias"]   = dst_prefix + "linear1.bias.1";
            flux_name_map[block_prefix + "attn.to_v.weight"] = dst_prefix + "linear1.weight.2";
            flux_name_map[block_prefix + "attn.to_v.bias"]   = dst_prefix + "linear1.bias.2";
            flux_name_map[block_prefix + "proj_mlp.weight"]  = dst_prefix + "linear1.weight.3";
            flux_name_map[block_prefix + "proj_mlp.bias"]    = dst_prefix + "linear1.bias.3";

            flux_name_map[block_prefix + "attn.norm_q.weight"] = dst_prefix + "norm.query_norm.scale";
            flux_name_map[block_prefix + "attn.norm_k.weight"] = dst_prefix + "norm.key_norm.scale";
            // Comfy-Org/LongCat-Image stores already-converted RMSNorm tensors as *.weight.
            flux_name_map[dst_prefix + "norm.query_norm.weight"] = dst_prefix + "norm.query_norm.scale";
            flux_name_map[dst_prefix + "norm.key_norm.weight"]   = dst_prefix + "norm.key_norm.scale";
            flux_name_map[block_prefix + "proj_out.weight"]      = dst_prefix + "linear2.weight";
            flux_name_map[block_prefix + "proj_out.bias"]        = dst_prefix + "linear2.bias";
        }

        // --- final layers ---
        flux_name_map["proj_out.weight"]        = "final_layer.linear.weight";
        flux_name_map["proj_out.bias"]          = "final_layer.linear.bias";
        flux_name_map["norm_out.linear.weight"] = "final_layer.adaLN_modulation.1.weight";
        flux_name_map["norm_out.linear.bias"]   = "final_layer.adaLN_modulation.1.bias";
        return flux_name_map;
    }();

    replace_with_prefix_map(name, flux_name_map);

    return name;
}

static std::string convert_diffusers_dit_to_original_flux3(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> prefix_map = {
        {"single_transformer_blocks.", "single_blocks."},
        {"mode_blocks.", "content_mode_blocks."},
    };
    static const std::vector<std::pair<std::string, std::string>> name_map = {
        {".attn.to_q.", ".q_proj."},
        {".attn.to_k.", ".k_proj."},
        {".attn.to_v.", ".v_proj."},
        {".attn.to_out.0.", ".attn_out."},
        {".norm.query_norm.weight", ".norm.query_norm.scale"},
        {".norm.key_norm.weight", ".norm.key_norm.scale"},
        {".ff.linear_in.", ".mlp_in."},
        {".ff.linear_out.", ".mlp_out."},
    };
    replace_with_prefix_map(name, prefix_map);
    replace_with_name_map(name, name_map);
    return name;
}

std::string convert_hunyuan_video_to_original_flux(std::string name) {
    static const auto hy_name_map = [] {
        int num_layers        = 54;
        int num_single_layers = 0;
        std::unordered_map<std::string, std::string> hy_name_map;
        // --- double transformer blocks ---
        for (int i = 0; i < num_layers; ++i) {
            std::string block_prefix = "double_blocks." + std::to_string(i) + ".";
            std::string dst_prefix   = "double_blocks." + std::to_string(i) + ".";

            hy_name_map[block_prefix + "img_mod.linear"] = dst_prefix + "img_mod.lin";
            hy_name_map[block_prefix + "txt_mod.linear"] = dst_prefix + "txt_mod.lin";

            // attn
            hy_name_map[block_prefix + "img_attn_qkv"] = dst_prefix + "img_attn.qkv";
            hy_name_map[block_prefix + "txt_attn_qkv"] = dst_prefix + "txt_attn.qkv";

            // norm
            hy_name_map[block_prefix + "img_attn_q_norm.weight"] = dst_prefix + "img_attn.norm.query_norm.scale";
            hy_name_map[block_prefix + "img_attn_k_norm.weight"] = dst_prefix + "img_attn.norm.key_norm.scale";
            hy_name_map[block_prefix + "txt_attn_q_norm.weight"] = dst_prefix + "txt_attn.norm.query_norm.scale";
            hy_name_map[block_prefix + "txt_attn_k_norm.weight"] = dst_prefix + "txt_attn.norm.key_norm.scale";

            // ff
            hy_name_map[block_prefix + "img_mlp.fc1"] = dst_prefix + "img_mlp.0";
            hy_name_map[block_prefix + "img_mlp.fc2"] = dst_prefix + "img_mlp.2";

            hy_name_map[block_prefix + "txt_mlp.fc1"] = dst_prefix + "txt_mlp.0";
            hy_name_map[block_prefix + "txt_mlp.fc2"] = dst_prefix + "txt_mlp.2";

            // output projections
            hy_name_map[block_prefix + "img_attn_proj"] = dst_prefix + "img_attn.proj";
            hy_name_map[block_prefix + "txt_attn_proj"] = dst_prefix + "txt_attn.proj";
        }

        hy_name_map["time_in.mlp.0"]     = "time_in.in_layer";
        hy_name_map["time_in.mlp.2"]     = "time_in.out_layer";
        hy_name_map["time_r_in.mlp.0"]   = "time_r_in.in_layer";
        hy_name_map["time_r_in.mlp.2"]   = "time_r_in.out_layer";
        hy_name_map["vector_in.mlp.0"]   = "vector_in.in_layer";
        hy_name_map["vector_in.mlp.2"]   = "vector_in.out_layer";
        hy_name_map["guidance_in.mlp.0"] = "guidance_in.in_layer";
        hy_name_map["guidance_in.mlp.2"] = "guidance_in.out_layer";

        hy_name_map["txt_in.c_embedder.linear_1"] = "txt_in.c_embedder.in_layer";
        hy_name_map["txt_in.c_embedder.linear_2"] = "txt_in.c_embedder.out_layer";

        hy_name_map["txt_in.t_embedder.mlp.0"] = "txt_in.t_embedder.in_layer";
        hy_name_map["txt_in.t_embedder.mlp.2"] = "txt_in.t_embedder.out_layer";
        return hy_name_map;
    }();

    replace_with_prefix_map(name, hy_name_map);

    static const std::vector<std::pair<std::string, std::string>> generic_name_map = {
        {"_attn_qkv.", "_attn.qkv."},
        {"_attn_proj.", "_attn.proj."},
        {"mlp.fc1.", "mlp.0."},
        {"mlp.fc2.", "mlp.2."},
        {".modulation.linear.", ".modulation.lin."},
    };
    replace_with_name_map(name, generic_name_map);

    return name;
}

// LLaDA-Image's LLaDA2-MoE text encoder. Both published layouts use these names; the ComfyUI
// GGUF repack differs only by appending ".weight" to the bare 3-D expert parameters.
// Called with the "text_encoders." prefix already stripped, so the name still carries "llm.".
std::string convert_llada2_moe_te_name(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> name_map = {
        {"model.language_model.word_embeddings.", "model.embed_tokens."},
        {"model.language_model.norm.", "model.norm."},
        {"model.language_model.lm_head.", "lm_head."},
        {"model.language_model.layers.", "model.layers."},
        {"attention.query_key_value.", "self_attn.query_key_value."},
        {"attention.dense.", "self_attn.o_proj."},
        {"attention.query_layernorm.", "self_attn.q_norm."},
        {"attention.key_layernorm.", "self_attn.k_norm."},
    };
    replace_with_name_map(name, name_map);

    // The HF checkpoint stores the stacked experts as bare nn.Parameters with no ".weight".
    static const std::vector<std::string> bare_expert_params = {
        "mlp.experts.gate_proj",
        "mlp.experts.up_proj",
        "mlp.experts.down_proj",
    };
    for (const auto& suffix : bare_expert_params) {
        if (ends_with(name, suffix)) {
            name += ".weight";
            break;
        }
    }

    return name;
}

// The attention projections keep their diffusers names (JointAttention's split_qkv mode), so
// only the patch-size-keyed dicts need flattening. Latents arrive already patchified from the
// Flux2 VAE, so the only patch key is 1-1.
std::string convert_diffusers_dit_to_original_llada_image(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> prefix_map = {
        {"all_x_embedder.1-1.", "x_embedder."},
        {"all_final_layer.1-1.", "final_layer."},
    };

    replace_with_prefix_map(name, prefix_map);

    return name;
}

std::string convert_diffusers_dit_to_original_lumina2(std::string name) {
    static const auto z_image_name_map = [] {
        int num_layers         = 30;
        int num_refiner_layers = 2;
        std::unordered_map<std::string, std::string> z_image_name_map;
        z_image_name_map["all_x_embedder.2-1."]  = "x_embedder.";
        z_image_name_map["all_final_layer.2-1."] = "final_layer.";
        z_image_name_map["all_x_embedder.16-1."] = "x_embedder.";

        // --- transformer blocks ---
        auto add_attention_map = [&](const std::string& prefix, int num) {
            for (int i = 0; i < num; ++i) {
                std::string block_prefix = prefix + std::to_string(i) + ".";
                std::string dst_prefix   = prefix + std::to_string(i) + ".";

                z_image_name_map[block_prefix + "attention.norm_q."]   = dst_prefix + "attention.q_norm.";
                z_image_name_map[block_prefix + "attention.norm_k."]   = dst_prefix + "attention.k_norm.";
                z_image_name_map[block_prefix + "attention.to_out.0."] = dst_prefix + "attention.out.";

                z_image_name_map[block_prefix + "attention.to_q.weight"] = dst_prefix + "attention.qkv.weight";
                z_image_name_map[block_prefix + "attention.to_q.bias"]   = dst_prefix + "attention.qkv.bias";
                z_image_name_map[block_prefix + "attention.to_k.weight"] = dst_prefix + "attention.qkv.weight.1";
                z_image_name_map[block_prefix + "attention.to_k.bias"]   = dst_prefix + "attention.qkv.bias.1";
                z_image_name_map[block_prefix + "attention.to_v.weight"] = dst_prefix + "attention.qkv.weight.2";
                z_image_name_map[block_prefix + "attention.to_v.bias"]   = dst_prefix + "attention.qkv.bias.2";
            }
        };

        add_attention_map("noise_refiner.", num_refiner_layers);
        add_attention_map("context_refiner.", num_refiner_layers);
        add_attention_map("layers.", num_layers);
        return z_image_name_map;
    }();

    replace_with_prefix_map(name, z_image_name_map);

    return name;
}

std::string convert_other_dit_to_original_anima(std::string name) {
    static const std::string anima_net_prefix = "net.";
    if (!starts_with(name, anima_net_prefix)) {
        name = anima_net_prefix + name;
    }
    return name;
}

std::string convert_diffusers_dit_to_original_krea2(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> prefix_map = {
        {"img_in.", "first."},
        {"time_embed.linear_1.", "tmlp.0."},
        {"time_embed.linear_2.", "tmlp.2."},
        {"time_mod_proj.", "tproj.1."},
        {"txt_in.linear_1.", "txtmlp.1."},
        {"txt_in.linear_2.", "txtmlp.3."},
        {"text_fusion.", "txtfusion."},
        {"transformer_blocks.", "blocks."},
        {"final_layer.", "last."},
    };
    static const std::vector<std::pair<std::string, std::string>> name_map = {
        {"attn.to_out.0.", "attn.wo."},
        {"attn.to_out.", "attn.wo."},
        {"attn.to_gate.", "attn.gate."},
        {"attn.to_q.", "attn.wq."},
        {"attn.to_k.", "attn.wk."},
        {"attn.to_v.", "attn.wv."},
        {"ff.gate.", "mlp.gate."},
        {"ff.up.", "mlp.up."},
        {"ff.down.", "mlp.down."},
        {"txt_in.norm.", "txtmlp.0."},
        {"last.norm.weight", "last.norm.scale"},
        {"last.modulation.weight", "last.modulation.lin"},
        // LoRA suffix conversion adds .weight, but Krea2 registers these parameters directly.
        {".scale.weight.", ".scale."},
        {".lin.weight.", ".lin."},
    };

    replace_with_prefix_map(name, prefix_map);
    replace_with_name_map(name, name_map);
    return name;
}

// Convert a diffusers-format ControlNet tensor name to the original (LDM/lllyasviel) layout
// declared by ControlNetBlock. Reuses the UNet down/mid conversion for the shared encoder
// (down_blocks, mid_block, time_embedding, add_embedding, conv_in) and adds the ControlNet-only
// mappings: input_hint_block, zero_convs, middle_block_out.
std::string convert_diffusers_controlnet_to_original_sdxl(std::string name) {
    name = convert_diffusers_unet_to_original_sdxl(std::move(name));

    static const std::vector<std::pair<std::string, std::string>> prefix_map = {
        {"controlnet_cond_embedding.conv_in.", "input_hint_block.0."},
        {"controlnet_cond_embedding.blocks.0.", "input_hint_block.2."},
        {"controlnet_cond_embedding.blocks.1.", "input_hint_block.4."},
        {"controlnet_cond_embedding.blocks.2.", "input_hint_block.6."},
        {"controlnet_cond_embedding.blocks.3.", "input_hint_block.8."},
        {"controlnet_cond_embedding.blocks.4.", "input_hint_block.10."},
        {"controlnet_cond_embedding.blocks.5.", "input_hint_block.12."},
        {"controlnet_cond_embedding.conv_out.", "input_hint_block.14."},
        {"controlnet_mid_block.", "middle_block_out.0."},
    };
    for (const auto& p : prefix_map) {
        if (starts_with(name, p.first)) {
            return p.second + name.substr(p.first.size());
        }
    }

    static const std::string controlnet_down_prefix = "controlnet_down_blocks.";
    if (starts_with(name, controlnet_down_prefix)) {
        size_t rest_start = controlnet_down_prefix.size();
        size_t dot        = name.find('.', rest_start);
        if (dot != std::string::npos) {
            std::string idx = name.substr(rest_start, dot - rest_start);
            return "zero_convs." + idx + ".0" + name.substr(dot);
        }
    }

    return name;
}

static bool is_diffusers_controlnet_name(const std::string& name) {
    static const std::vector<std::string> heads = {
        "controlnet_cond_embedding.",
        "controlnet_down_blocks.",
        "controlnet_mid_block.",
        "down_blocks.",
        "mid_block.",
        "time_embedding.",
        "add_embedding.",
        "conv_in.",
    };
    for (const auto& h : heads) {
        if (starts_with(name, h)) {
            return true;
        }
    }
    return false;
}

static std::string convert_diffusers_dit_to_original_pixart(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> prefix_map = {
        {"pos_embed.proj.", "x_embedder.proj."},
        {"adaln_single.emb.timestep_embedder.linear_1.", "t_embedder.mlp.0."},
        {"adaln_single.emb.timestep_embedder.linear_2.", "t_embedder.mlp.2."},
        {"adaln_single.emb.resolution_embedder.linear_1.", "csize_embedder.mlp.0."},
        {"adaln_single.emb.resolution_embedder.linear_2.", "csize_embedder.mlp.2."},
        {"adaln_single.emb.aspect_ratio_embedder.linear_1.", "ar_embedder.mlp.0."},
        {"adaln_single.emb.aspect_ratio_embedder.linear_2.", "ar_embedder.mlp.2."},
        {"adaln_single.linear.", "t_block.1."},
        {"caption_projection.linear_1.", "y_embedder.y_proj.fc1."},
        {"caption_projection.linear_2.", "y_embedder.y_proj.fc2."},
        {"proj_out.", "final_layer.linear."},
    };
    for (const auto& entry : prefix_map) {
        if (starts_with(name, entry.first)) {
            return entry.second + name.substr(entry.first.size());
        }
    }
    if (name == "scale_shift_table") {
        return "final_layer.scale_shift_table";
    }
    const std::string block_prefix = "transformer_blocks.";
    if (!starts_with(name, block_prefix)) {
        return name;
    }
    const size_t block_end = name.find('.', block_prefix.size());
    if (block_end == std::string::npos) {
        return name;
    }
    const std::string prefix                                                = "blocks." + name.substr(block_prefix.size(), block_end - block_prefix.size()) + ".";
    name                                                                    = name.substr(block_end + 1);
    static const std::vector<std::pair<std::string, std::string>> block_map = {
        {"attn1.to_q.", "attn.qkv."},
        {"attn1.to_out.0.", "attn.proj."},
        {"attn2.to_q.", "cross_attn.q_linear."},
        {"attn2.to_k.", "cross_attn.kv_linear."},
        {"attn2.to_out.0.", "cross_attn.proj."},
        {"ff.net.0.proj.", "mlp.fc1."},
        {"ff.net.2.", "mlp.fc2."},
    };
    for (const auto& entry : block_map) {
        if (starts_with(name, entry.first)) {
            return prefix + entry.second + name.substr(entry.first.size());
        }
    }
    static const std::vector<std::pair<std::string, std::string>> part_map = {
        {"attn1.to_k.weight", "attn.qkv.weight.1"},
        {"attn1.to_k.bias", "attn.qkv.bias.1"},
        {"attn1.to_v.weight", "attn.qkv.weight.2"},
        {"attn1.to_v.bias", "attn.qkv.bias.2"},
        {"attn2.to_v.weight", "cross_attn.kv_linear.weight.1"},
        {"attn2.to_v.bias", "cross_attn.kv_linear.bias.1"},
    };
    for (const auto& entry : part_map) {
        if (name == entry.first || starts_with(name, entry.first + ".")) {
            return prefix + entry.second + name.substr(entry.first.size());
        }
    }
    return prefix + name;
}

static std::string convert_moss_image_dit_name(std::string name) {
    if (starts_with(name, "transformer.layers."))
        name.erase(0, sizeof("transformer.") - 1);
    static const std::vector<std::pair<std::string, std::string>> name_map = {
        {".proj.q.weight", ".proj.qkv.weight"},
        {".proj.k.weight", ".proj.qkv.weight.1"},
        {".proj.v.weight", ".proj.qkv.weight.2"},
    };
    replace_with_name_map(name, name_map);
    return name;
}

static std::string convert_ming_image_dit_name(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> name_map = {
        {"all_x_embedder.2-1.", "x_embedder."},
        {"all_final_layer.2-1.", "final_layer."},
        {"attention.norm_q.", "attention.q_norm."},
        {"attention.norm_k.", "attention.k_norm."},
    };
    replace_with_name_map(name, name_map);
    return name;
}

static std::string convert_fibo2_dit_name(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> name_map = {
        {".attention.q_norm.", ".attention.norm_q."},
        {".attention.k_norm.", ".attention.norm_k."},
        {".attention.out.", ".attention.to_out.0."},
        {".cross_attention.to_out.weight", ".cross_attention.to_out.0.weight"},
        {".self_attention.to_out.weight", ".self_attention.to_out.0.weight"},
    };
    replace_with_name_map(name, name_map);
    return name;
}

std::string convert_diffusers_dit_to_original_minimax_h3(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> prefix_map = {
        {"transformer_blocks.", "blocks."},
        {"token_refiner.refiner_blocks.", "token_refiner.blocks."},
        {"norm_out.norm.", "final_layer.norm."},
        {"norm_out.linear.", "final_layer.adaln_proj.linear."},
        {"proj_out.", "final_layer.video_out."},
        {"audio_proj_out.", "final_layer.audio_out."},
    };
    static const std::vector<std::pair<std::string, std::string>> name_map = {
        {".attn.to_q.weight", ".attn.qkv_proj.weight"},
        {".attn.to_k.weight", ".attn.qkv_proj.weight.1"},
        {".attn.to_v.weight", ".attn.qkv_proj.weight.2"},
        {".attn.to_out.0.", ".attn.out_proj."},
        {".ff.net.0.proj.", ".mlp.fc1."},
        {".ff.net.2.", ".mlp.fc2."},
    };
    replace_with_prefix_map(name, prefix_map);
    replace_with_name_map(name, name_map);
    return name;
}

static std::string convert_diffusers_to_original_wan(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> mappings = {
        {"condition_embedder.time_embedder.linear_1.", "time_embedding.0."},
        {"condition_embedder.time_embedder.linear_2.", "time_embedding.2."},
        {"condition_embedder.time_proj.", "time_projection.1."},
        {"condition_embedder.text_embedder.linear_1.", "text_embedding.0."},
        {"condition_embedder.text_embedder.linear_2.", "text_embedding.2."},
        {"proj_out.", "head.head."},
        {".norm2.", ".norm3."},
        {".attn1.", ".self_attn."},
        {".attn2.", ".cross_attn."},
        {".to_q.", ".q."},
        {".to_k.", ".k."},
        {".to_v.", ".v."},
        {".to_out.0.", ".o."},
        {".ffn.net.0.proj.", ".ffn.0."},
        {".ffn.net.2.", ".ffn.2."},
        {".scale_shift_table", ".modulation"},
    };
    if (name == "scale_shift_table")
        return "head.modulation";
    replace_with_name_map(name, mappings);
    return name;
}

std::string convert_diffusion_model_name(std::string name, std::string prefix, SDVersion version) {
    if (sd_version_is_sd1(version) || sd_version_is_sd2(version)) {
        name = convert_diffusers_unet_to_original_sd1(name);
    } else if (sd_version_is_sdxl(version)) {
        name = convert_diffusers_unet_to_original_sdxl(name);
    } else if (sd_version_is_sd3(version)) {
        name = convert_diffusers_dit_to_original_sd3(name);
    } else if (sd_version_is_flux(version) || sd_version_is_flux2(version) || sd_version_is_longcat(version) || sd_version_is_sefi_image(version)) {
        name = convert_diffusers_dit_to_original_flux(name);
    } else if (sd_version_is_flux3(version)) {
        name = convert_diffusers_dit_to_original_flux3(name);
    } else if (sd_version_is_hunyuan_video(version)) {
        name = convert_hunyuan_video_to_original_flux(name);
    } else if (version == VERSION_MOSS_IMAGE) {
        name = convert_moss_image_dit_name(name);
    } else if (version == VERSION_MING_IMAGE) {
        name = convert_ming_image_dit_name(name);
    } else if (version == VERSION_FIBO2) {
        name = convert_fibo2_dit_name(name);
    } else if (sd_version_is_z_image(version) || sd_version_is_z_image_l2p(version)) {
        name = convert_diffusers_dit_to_original_lumina2(name);
    } else if (sd_version_is_llada_image(version)) {
        name = convert_diffusers_dit_to_original_llada_image(name);
    } else if (sd_version_is_anima(version)) {
        name = convert_other_dit_to_original_anima(name);
    } else if (sd_version_is_krea2(version)) {
        name = convert_diffusers_dit_to_original_krea2(name);
    } else if (sd_version_is_pixart(version)) {
        name = convert_diffusers_dit_to_original_pixart(name);
    } else if (sd_version_is_wan(version)) {
        name = convert_diffusers_to_original_wan(name);
    } else if (sd_version_is_minimax_h3(version)) {
        name = convert_diffusers_dit_to_original_minimax_h3(name);
    }
    return name;
}

std::string convert_diffusers_vae_to_original_sd1(std::string name) {
    static const std::vector<std::pair<std::string, std::string>> vae_conversion_map_base = {
        {"nin_shortcut", "conv_shortcut"},
        {"norm_out", "conv_norm_out"},
        {"mid.attn_1.", "mid_block.attentions.0."},
    };

    static const auto vae_conversion_map_layer = [] {
        std::vector<std::pair<std::string, std::string>> mappings;
        for (int i = 0; i < 4; ++i) {
            // --- encoder down blocks ---
            for (int j = 0; j < 2; ++j) {
                std::string hf_down_prefix = "encoder.down_blocks." + std::to_string(i) + ".resnets." + std::to_string(j) + ".";
                std::string sd_down_prefix = "encoder.down." + std::to_string(i) + ".block." + std::to_string(j) + ".";
                mappings.emplace_back(sd_down_prefix, hf_down_prefix);
            }

            if (i < 3) {
                std::string hf_downsample_prefix = "down_blocks." + std::to_string(i) + ".downsamplers.0.";
                std::string sd_downsample_prefix = "down." + std::to_string(i) + ".downsample.";
                mappings.emplace_back(sd_downsample_prefix, hf_downsample_prefix);

                std::string hf_upsample_prefix = "up_blocks." + std::to_string(i) + ".upsamplers.0.";
                std::string sd_upsample_prefix = "up." + std::to_string(3 - i) + ".upsample.";
                mappings.emplace_back(sd_upsample_prefix, hf_upsample_prefix);
            }

            // --- decoder up blocks (reverse) ---
            for (int j = 0; j < 3; ++j) {
                std::string hf_up_prefix = "decoder.up_blocks." + std::to_string(i) + ".resnets." + std::to_string(j) + ".";
                std::string sd_up_prefix = "decoder.up." + std::to_string(3 - i) + ".block." + std::to_string(j) + ".";
                mappings.emplace_back(sd_up_prefix, hf_up_prefix);
            }
        }

        // --- mid block (encoder + decoder) ---
        for (int i = 0; i < 2; ++i) {
            std::string hf_mid_res_prefix = "mid_block.resnets." + std::to_string(i) + ".";
            std::string sd_mid_res_prefix = "mid.block_" + std::to_string(i + 1) + ".";
            mappings.emplace_back(sd_mid_res_prefix, hf_mid_res_prefix);
        }
        return mappings;
    }();

    static const std::vector<std::pair<std::string, std::string>> vae_conversion_map_attn = {
        {"norm.", "group_norm."},
        {"q.", "query."},
        {"k.", "key."},
        {"v.", "value."},
        {"proj_out.", "proj_attn."},
    };

    static const std::vector<std::pair<std::string, std::string>> vae_extra_conversion_map = {
        {"to_q", "q"},
        {"to_k", "k"},
        {"to_v", "v"},
        {"to_out.0", "proj_out"},
    };

    std::string result = name;

    for (const auto& p : vae_conversion_map_base) {
        size_t pos = result.find(p.second);
        if (pos != std::string::npos) {
            result.replace(pos, p.second.size(), p.first);
        }
    }

    for (const auto& p : vae_conversion_map_layer) {
        size_t pos = result.find(p.second);
        if (pos != std::string::npos) {
            result.replace(pos, p.second.size(), p.first);
        }
    }

    if (name.find("attentions") != std::string::npos) {
        for (const auto& p : vae_conversion_map_attn) {
            size_t pos = result.find(p.second);
            if (pos != std::string::npos) {
                result.replace(pos, p.second.size(), p.first);
            }
        }
    }

    if (result.find("mid.attn_1.") != std::string::npos) {
        for (const auto& p : vae_extra_conversion_map) {
            size_t pos = result.find(p.first);
            if (pos != std::string::npos) {
                result.replace(pos, p.first.size(), p.second);
            }
        }
    }

    return result;
}

std::string convert_diffusers_to_original_wan_vae(std::string name, bool qwen_image_2_1 = false) {
    if (qwen_image_2_1) {
        for (int i = 0; i < 5; ++i) {
            const auto index = std::to_string(i);
            for (const auto& side : {std::string("encoder"), std::string("decoder")}) {
                const bool encoder           = side == "encoder";
                const std::string old_prefix = side + (encoder ? ".down_blocks." : ".up_blocks.") + index + ".";
                const std::string new_prefix = side + (encoder ? ".downsamples." : ".upsamples.") + index + ".";
                if (!starts_with(name, old_prefix)) {
                    continue;
                }
                name.replace(0, old_prefix.size(), new_prefix);
                const std::string layers = encoder ? "downsamples." : "upsamples.";
                for (int j = 0; j < (encoder ? 2 : 3); ++j) {
                    const auto old_resnet = new_prefix + "resnets." + std::to_string(j) + ".";
                    const auto new_resnet = new_prefix + layers + std::to_string(j) + ".";
                    replace_with_prefix_map(name, std::vector<std::pair<std::string, std::string>>{{old_resnet + "conv_shortcut.", new_resnet + "shortcut."},
                                                                                                   {old_resnet, new_resnet + "residual."}});
                }
                replace_with_prefix_map(name, std::vector<std::pair<std::string, std::string>>{{new_prefix + (encoder ? "downsampler." : "upsampler."),
                                                                                                new_prefix + layers + (encoder ? "2." : "3.")}});
            }
        }
    }
    static const std::vector<std::pair<std::string, std::string>> prefix_map = {
        {"quant_conv.", "conv1."},
        {"post_quant_conv.", "conv2."},

        {"decoder.up_blocks.0.resnets.0.", "decoder.upsamples.0.residual."},
        {"decoder.up_blocks.0.resnets.1.", "decoder.upsamples.1.residual."},
        {"decoder.up_blocks.0.resnets.2.", "decoder.upsamples.2.residual."},
        {"decoder.up_blocks.0.upsamplers.0.", "decoder.upsamples.3."},

        {"decoder.up_blocks.1.resnets.0.conv_shortcut.", "decoder.upsamples.4.shortcut."},
        {"decoder.up_blocks.1.resnets.0.", "decoder.upsamples.4.residual."},
        {"decoder.up_blocks.1.resnets.1.", "decoder.upsamples.5.residual."},
        {"decoder.up_blocks.1.resnets.2.", "decoder.upsamples.6.residual."},
        {"decoder.up_blocks.1.upsamplers.0.", "decoder.upsamples.7."},
        {"decoder.up_blocks.2.resnets.0.", "decoder.upsamples.8.residual."},
        {"decoder.up_blocks.2.resnets.1.", "decoder.upsamples.9.residual."},
        {"decoder.up_blocks.2.resnets.2.", "decoder.upsamples.10.residual."},
        {"decoder.up_blocks.2.upsamplers.0.", "decoder.upsamples.11."},
        {"decoder.up_blocks.3.resnets.0.", "decoder.upsamples.12.residual."},
        {"decoder.up_blocks.3.resnets.1.", "decoder.upsamples.13.residual."},
        {"decoder.up_blocks.3.resnets.2.", "decoder.upsamples.14.residual."},

        {"encoder.down_blocks.0.", "encoder.downsamples.0.residual."},
        {"encoder.down_blocks.1.", "encoder.downsamples.1.residual."},
        {"encoder.down_blocks.2.", "encoder.downsamples.2."},
        {"encoder.down_blocks.3.conv_shortcut.", "encoder.downsamples.3.shortcut."},
        {"encoder.down_blocks.3.", "encoder.downsamples.3.residual."},
        {"encoder.down_blocks.4.", "encoder.downsamples.4.residual."},
        {"encoder.down_blocks.5.", "encoder.downsamples.5."},
        {"encoder.down_blocks.6.conv_shortcut.", "encoder.downsamples.6.shortcut."},
        {"encoder.down_blocks.6.", "encoder.downsamples.6.residual."},
        {"encoder.down_blocks.7.", "encoder.downsamples.7.residual."},
        {"encoder.down_blocks.8.", "encoder.downsamples.8."},
        {"encoder.down_blocks.9.", "encoder.downsamples.9.residual."},
        {"encoder.down_blocks.10.", "encoder.downsamples.10.residual."},
    };

    static const std::vector<std::pair<std::string, std::string>> shared_name_map = {
        {".conv_in.", ".conv1."},
        {".norm_out.", ".head.0."},
        {".conv_out.", ".head.2."},

        {".mid_block.attentions.0.", ".middle.1."},
        {".mid_block.resnets.0.", ".middle.0.residual."},
        {".mid_block.resnets.1.", ".middle.2.residual."},
    };

    static const std::vector<std::pair<std::string, std::string>> resnet_name_map = {
        {".norm1.", ".0."},
        {".conv1.", ".2."},
        {".norm2.", ".3."},
        {".conv2.", ".6."},
    };

    replace_with_name_map(name, shared_name_map);
    if (qwen_image_2_1) {
        replace_with_prefix_map(name, std::vector<std::pair<std::string, std::string>>{{"quant_conv.", "conv1."}, {"post_quant_conv.", "conv2."}});
    } else {
        replace_with_prefix_map(name, prefix_map);
    }

    // Only apply the ResNet-specific renaming if the tensor belongs to a ResNet block.
    // This prevents generic ".conv1." or ".conv2." matching on top-level encoder/decoder convolutions.
    if (name.find(".residual.") != std::string::npos) {
        replace_with_name_map(name, resnet_name_map);
    }

    return name;
}

std::string convert_first_stage_model_name(std::string name, std::string prefix, SDVersion version) {
    if (sd_version_is_hunyuan_video(version) || sd_version_is_mage_flow(version) || sd_version_is_minimax_h3(version) || version == VERSION_SEEDVR2) {
        return name;
    }
    if (sd_version_uses_wan_vae(version)) {
        return convert_diffusers_to_original_wan_vae(name, version == VERSION_QWEN_IMAGE_2_1);
    }
    static const std::unordered_map<std::string, std::string> vae_name_map = {
        {"decoder.post_quant_conv.", "post_quant_conv."},
        {"encoder.quant_conv.", "quant_conv."},
    };
    replace_with_prefix_map(name, vae_name_map);
    name = convert_diffusers_vae_to_original_sd1(name);
    return name;
}

std::string convert_pmid_name(const std::string& name) {
    static const std::unordered_map<std::string, std::string> pmid_name_map = {
        {"pmid.vision_model.visual_projection.weight", "pmid.visual_projection.weight"},
    };
    if (pmid_name_map.find(name) != pmid_name_map.end()) {
        return pmid_name_map.at(name);
    }
    return name;
}

std::string convert_pmid_v2_name(const std::string& name) {
    static const std::unordered_map<std::string, std::string> pmid_v2_name_map = {
        {"pmid.qformer_perceiver.perceiver_resampler.layers.0.1.1.weight",
         "pmid.qformer_perceiver.perceiver_resampler.layers.0.1.1.fc1.weight"},
        {"pmid.qformer_perceiver.perceiver_resampler.layers.0.1.3.weight",
         "pmid.qformer_perceiver.perceiver_resampler.layers.0.1.1.fc2.weight"},
        {"pmid.qformer_perceiver.perceiver_resampler.layers.1.1.1.weight",
         "pmid.qformer_perceiver.perceiver_resampler.layers.1.1.1.fc1.weight"},
        {"pmid.qformer_perceiver.perceiver_resampler.layers.1.1.3.weight",
         "pmid.qformer_perceiver.perceiver_resampler.layers.1.1.1.fc2.weight"},
        {"pmid.qformer_perceiver.perceiver_resampler.layers.2.1.1.weight",
         "pmid.qformer_perceiver.perceiver_resampler.layers.2.1.1.fc1.weight"},
        {"pmid.qformer_perceiver.perceiver_resampler.layers.2.1.3.weight",
         "pmid.qformer_perceiver.perceiver_resampler.layers.2.1.1.fc2.weight"},
        {"pmid.qformer_perceiver.perceiver_resampler.layers.3.1.1.weight",
         "pmid.qformer_perceiver.perceiver_resampler.layers.3.1.1.fc1.weight"},
        {"pmid.qformer_perceiver.perceiver_resampler.layers.3.1.3.weight",
         "pmid.qformer_perceiver.perceiver_resampler.layers.3.1.1.fc2.weight"},
        {"pmid.qformer_perceiver.token_proj.0.bias",
         "pmid.qformer_perceiver.token_proj.fc1.bias"},
        {"pmid.qformer_perceiver.token_proj.2.bias",
         "pmid.qformer_perceiver.token_proj.fc2.bias"},
        {"pmid.qformer_perceiver.token_proj.0.weight",
         "pmid.qformer_perceiver.token_proj.fc1.weight"},
        {"pmid.qformer_perceiver.token_proj.2.weight",
         "pmid.qformer_perceiver.token_proj.fc2.weight"},
    };
    if (pmid_v2_name_map.find(name) != pmid_v2_name_map.end()) {
        return pmid_v2_name_map.at(name);
    }
    return name;
}

std::string convert_sep_to_dot(std::string name, SDVersion version) {
    std::vector<std::string> protected_tokens = {
        "self_attn",
        "out_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "to_k",
        "to_q",
        "to_v",
        "to_out",
        "text_model",
        "down_blocks",
        "mid_block",
        "up_block",
        "proj_in",
        "proj_out",
        "transformer_blocks",
        "single_transformer_blocks",
        "single_blocks",
        "diffusion_model",
        "cond_stage_model",
        "first_stage_model",
        "conv_in",
        "conv_out",
        "lora_down",
        "lora_mid",
        "lora_up",
        "diff_b",
        "hada_w1_a",
        "hada_w1_b",
        "hada_w2_a",
        "hada_w2_b",
        "hada_t1",
        "hada_t2",
        ".lokr_w1",
        ".lokr_w1_a",
        ".lokr_w1_b",
        ".lokr_w2",
        ".lokr_w2_a",
        ".lokr_w2_b",
        "time_emb_proj",
        "conv_shortcut",
        "time_embedding",
        "conv_norm_out",
        "double_blocks",
        "txt_attn",
        "img_attn",
        "input_blocks",
        "output_blocks",
        "middle_block",
        "skip_connection",
        "emb_layers",
        "in_layers",
        "out_layers",
        "add_q_proj",
        "add_k_proj",
        "add_v_proj",
        "add_out_proj",
        "ff_context",
        "norm_added_q",
        "norm_added_v",
        "to_add_out",
        "txt_mod",
        "img_mod",
        "txt_mlp",
        "img_mlp",
        "proj_mlp",
        "wi_0",
        "wi_1",
        "norm1_context",
        "ff_context",
        "x_embedder",
        "cross_attn",
        "output_proj",
        "token_refiner",
    };
    if (sd_version_is_anima(version) && (starts_with(name, "te_") || starts_with(name, "te1_"))) {
        for (const char* token : {"down_proj", "gate_proj", "up_proj", "o_proj", "q_norm", "k_norm",
                                  "input_layernorm", "post_attention_layernorm", "embed_tokens"}) {
            protected_tokens.push_back(token);
        }
    }
    if (sd_version_is_krea2(version)) {
        protected_tokens.push_back("text_fusion");
        protected_tokens.push_back("layerwise_blocks");
        protected_tokens.push_back("refiner_blocks");
    }
    if (sd_version_is_flux3(version)) {
        for (const char* token : {"content_mode_blocks", "txt_mode_blocks", "image_cond",
                                  "attn_out", "mlp_in", "mlp_out"}) {
            protected_tokens.push_back(token);
        }
    }

    // record the positions of underscores that should NOT be replaced
    std::unordered_set<size_t> protected_positions;

    for (const auto& token : protected_tokens) {
        size_t start = 0;
        while ((start = name.find(token, start)) != std::string::npos) {
            size_t local_pos = token.find('_');
            while (local_pos != std::string::npos) {
                protected_positions.insert(start + local_pos);
                local_pos = token.find('_', local_pos + 1);
            }
            start += token.size();
        }
    }

    for (size_t i = 0; i < name.size(); ++i) {
        if (name[i] == '_' && !protected_positions.count(i)) {
            name[i] = '.';
        }
    }

    return name;
}

std::vector<std::string> cond_stage_model_prefix_vec = {
    "cond_stage_model.1.",
    "cond_stage_model.",
    "conditioner.embedders.",
    "text_encoders.",
};

std::vector<std::string> diffuison_model_prefix_vec = {
    "model.diffusion_model.",
};

std::vector<std::string> first_stage_model_prefix_vec = {
    "first_stage_model.",
    "vae.",
};

bool is_cond_stage_model_name(const std::string& name) {
    for (const auto& prefix : cond_stage_model_prefix_vec) {
        if (starts_with(name, prefix) || starts_with(name, "lora." + prefix)) {
            return true;
        }
    }
    return false;
}

bool is_diffusion_model_name(const std::string& name) {
    for (const auto& prefix : diffuison_model_prefix_vec) {
        if (starts_with(name, prefix) || starts_with(name, "lora." + prefix)) {
            return true;
        }
    }
    return false;
}

bool is_first_stage_model_name(const std::string& name) {
    for (const auto& prefix : first_stage_model_prefix_vec) {
        if (starts_with(name, prefix) || starts_with(name, "lora." + prefix)) {
            return true;
        }
    }
    return false;
}

static std::string convert_esrgan_tensor_name(std::string name) {
    static const auto esrgan_name_map = [] {
        std::unordered_map<std::string, std::string> esrgan_name_map;
        esrgan_name_map["model.0."] = "conv_first.";

        constexpr int max_num_blocks = 64;
        for (int i = 0; i < max_num_blocks; i++) {
            std::string block_prefix = "model.1.sub." + std::to_string(i) + ".";
            for (int rdb = 1; rdb <= 3; rdb++) {
                for (int conv = 1; conv <= 5; conv++) {
                    esrgan_name_map[block_prefix + "RDB" + std::to_string(rdb) + ".conv" + std::to_string(conv) + ".0."] =
                        "body." + std::to_string(i) + ".rdb" + std::to_string(rdb) + ".conv" + std::to_string(conv) + ".";
                }
            }
            esrgan_name_map[block_prefix + "weight"] = "conv_body.weight";
            esrgan_name_map[block_prefix + "bias"]   = "conv_body.bias";
        }

        // RealESRGAN stores only the learned layers in a Sequential. These indices
        // cover the common x1, x2 and x4 layouts.
        esrgan_name_map["model.2."]  = "conv_hr.";
        esrgan_name_map["model.3."]  = "conv_up1.";
        esrgan_name_map["model.4."]  = "conv_last.";
        esrgan_name_map["model.5."]  = "conv_hr.";
        esrgan_name_map["model.6."]  = "conv_up2.";
        esrgan_name_map["model.7."]  = "conv_last.";
        esrgan_name_map["model.8."]  = "conv_hr.";
        esrgan_name_map["model.10."] = "conv_last.";
        return esrgan_name_map;
    }();

    replace_with_prefix_map(name, esrgan_name_map);
    return name;
}

static const std::map<int, std::string>& ip_adapter_index_map(SDVersion version) {
    static const std::map<int, std::string> sd15_map = {
        {1, "input_blocks.1.1.transformer_blocks.0"}, {3, "input_blocks.2.1.transformer_blocks.0"}, {5, "input_blocks.4.1.transformer_blocks.0"}, {7, "input_blocks.5.1.transformer_blocks.0"}, {9, "input_blocks.7.1.transformer_blocks.0"}, {11, "input_blocks.8.1.transformer_blocks.0"}, {13, "output_blocks.3.1.transformer_blocks.0"}, {15, "output_blocks.4.1.transformer_blocks.0"}, {17, "output_blocks.5.1.transformer_blocks.0"}, {19, "output_blocks.6.1.transformer_blocks.0"}, {21, "output_blocks.7.1.transformer_blocks.0"}, {23, "output_blocks.8.1.transformer_blocks.0"}, {25, "output_blocks.9.1.transformer_blocks.0"}, {27, "output_blocks.10.1.transformer_blocks.0"}, {29, "output_blocks.11.1.transformer_blocks.0"}, {31, "middle_block.1.transformer_blocks.0"}};

    static const auto sdxl_map = [] {
        std::map<int, std::string> sdxl_map;
        std::vector<std::pair<std::string, int>> order = {
            {"input_blocks.4.1", 2}, {"input_blocks.5.1", 2}, {"input_blocks.7.1", 10}, {"input_blocks.8.1", 10}, {"output_blocks.0.1", 10}, {"output_blocks.1.1", 10}, {"output_blocks.2.1", 10}, {"output_blocks.3.1", 2}, {"output_blocks.4.1", 2}, {"output_blocks.5.1", 2}, {"middle_block.1", 10}};
        int idx = 1;
        for (const auto& [block, depth] : order) {
            for (int m = 0; m < depth; m++) {
                sdxl_map[idx] = block + ".transformer_blocks." + std::to_string(m);
                idx += 2;
            }
        }
        return sdxl_map;
    }();
    return sd_version_is_sdxl(version) ? sdxl_map : sd15_map;
}

static std::string convert_ip_adapter_name(std::string name, SDVersion version) {
    if (starts_with(name, "image_proj.")) {
        return "ip_adapter." + name;
    }
    if (starts_with(name, "ip_adapter.")) {
        auto items = split_string(name, '.');
        if (items.size() < 4) {
            return name;
        }
        int idx        = atoi(items[1].c_str());
        const auto& mp = ip_adapter_index_map(version);
        auto blk       = mp.find(idx);
        if (blk == mp.end()) {
            return name;
        }
        return "model.diffusion_model." + blk->second + ".attn2." + items[2] + "." + items[3];
    }
    return name;
}

static std::string convert_connector_name(std::string name, SDVersion version) {
    const std::string canonical = "text_encoders.connector.";
    const std::string source    = "embeddings_connectors.";
    const bool connector_file   = starts_with(name, source);
    if (connector_file)
        name.erase(0, source.size());
    if (starts_with(name, canonical))
        return name;

    if (sd_version_is_minimax_h3(version)) {
        for (const auto* prefix : {"text_encoders.ph3_image_connector.", "text_encoders.llm.text_connector."}) {
            if (starts_with(name, prefix))
                return canonical + name.substr(strlen(prefix));
        }
        if (connector_file && !starts_with(name, "text_encoders."))
            return canonical + name;
    }

    const auto move_modules = [&](std::initializer_list<const char*> modules) {
        for (const auto* prefix : {"", "model.diffusion_model.", "diffusion_model.", "transformer.", "unet.", "text_encoders.", "text_encoders.llm."}) {
            for (const auto* module : modules) {
                const auto from = std::string(prefix) + module + ".";
                if (starts_with(name, from)) {
                    name = canonical + name.substr(strlen(prefix));
                    return;
                }
            }
        }
    };
    if (sd_version_is_ltxav(version)) {
        move_modules({"text_embedding_projection", "video_embeddings_connector", "audio_embeddings_connector",
                      "caption_projection", "audio_caption_projection"});
    } else if (sd_version_is_llada_image(version)) {
        move_modules({"queryformer", "text_projection", "sigvq"});
    } else if (version == VERSION_MING_IMAGE) {
        for (const auto* prefix : {"text_encoders.llm.connector.", "connector."}) {
            if (starts_with(name, prefix))
                return canonical + name.substr(strlen(prefix));
        }
        move_modules({"query_tokens_dict", "proj_in", "proj_out", "proj_directvlm"});
        for (const auto* prefix : {"text_encoders.llm.", ""}) {
            if (name == std::string(prefix) + "query_tokens")
                return canonical + "query_tokens_dict.16x16";
        }
    }
    return name;
}

static std::string convert_tiny_flux2_tae_name(const std::string& name) {
    // Raw TAESD checkpoints (e.g. tiny_klein3_*.safetensors) keep nn.Sequential
    // indices instead of the repacked ".layers." names the TAE blocks expect.
    // Decoder indices are offset by one: index 0 there is the parameter-free
    // Clamp module, which has no weights to convert.
    const bool is_decoder = starts_with(name, "tae.decoder.");
    if (!is_decoder && !starts_with(name, "tae.encoder."))
        return name;
    const std::string prefix = is_decoder ? "tae.decoder." : "tae.encoder.";
    const std::string rest   = name.substr(prefix.size());
    if (starts_with(rest, "layers."))
        return name;
    const size_t dot = rest.find('.');
    if (dot == std::string::npos || dot == 0)
        return name;
    for (size_t i = 0; i < dot; i++) {
        if (rest[i] < '0' || rest[i] > '9')
            return name;
    }
    const int index = atoi(rest.substr(0, dot).c_str());
    if (is_decoder && index == 0)
        return name;
    return prefix + "layers." + std::to_string(is_decoder ? index - 1 : index) + rest.substr(dot);
}

std::string convert_tensor_name(std::string name, SDVersion version) {
    if (version == VERSION_ESRGAN) {
        return convert_esrgan_tensor_name(std::move(name));
    }

    if (starts_with(name, "ip_adapter.") || starts_with(name, "image_proj.")) {
        return convert_ip_adapter_name(std::move(name), version);
    }

    if (sd_version_uses_flux2_vae(version) && version != VERSION_SEFI_IMAGE &&
        (starts_with(name, "tae.decoder.") || starts_with(name, "tae.encoder."))) {
        name = convert_tiny_flux2_tae_name(name);
    }

    bool is_lora                             = false;
    bool is_lycoris_underline                = false;
    bool is_underline                        = false;
    std::vector<std::string> lora_prefix_vec = {
        "lora.lora.",
        "lora.lora_",
        "lora.lycoris_",
        "lora.lycoris.",
        "lora.",
    };
    std::vector<std::string> underline_lora_prefix_vec = {
        "unet_",
        "te_",
        "te1_",
        "te2_",
        "te3_",
        "vae_",
    };
    for (const auto& prefix : lora_prefix_vec) {
        if (starts_with(name, prefix)) {
            is_lora = true;
            name    = name.substr(prefix.size());
            if (contains(prefix, "lycoris_")) {
                is_lycoris_underline = true;
            } else {
                for (const auto& underline_lora_prefix : underline_lora_prefix_vec) {
                    if (starts_with(name, underline_lora_prefix)) {
                        is_underline = true;
                        break;
                    }
                }
            }
            break;
        }
    }
    // preprocess lora tensor name
    if (is_lora) {
        std::map<std::string, std::string> lora_suffix_map = {
            {".lora_down.weight", ".weight.lora_down"},
            {".lora_mid.weight", ".weight.lora_mid"},
            {".lora_up.weight", ".weight.lora_up"},
            {".lora.down.weight", ".weight.lora_down"},
            {".lora.mid.weight", ".weight.lora_mid"},
            {".lora.up.weight", ".weight.lora_up"},
            {"_lora.down.weight", ".weight.lora_down"},
            {"_lora.mid.weight", ".weight.lora_mid"},
            {"_lora.up.weight", ".weight.lora_up"},
            {".lora_A.weight", ".weight.lora_down"},
            {".lora_B.weight", ".weight.lora_up"},
            {".lora_A.default.weight", ".weight.lora_down"},
            {".lora_B.default.weight", ".weight.lora_up"},
            {".lora_A", ".weight.lora_down"},
            {".lora_B", ".weight.lora_up"},
            {".lora_linear", ".weight.alpha"},
            {".alpha", ".weight.alpha"},
            {".scale", ".weight.scale"},
            {".diff", ".weight.diff"},
            {".diff_b", ".bias.diff"},
            {".hada_w1_a", ".weight.hada_w1_a"},
            {".hada_w1_b", ".weight.hada_w1_b"},
            {".hada_w2_a", ".weight.hada_w2_a"},
            {".hada_w2_b", ".weight.hada_w2_b"},
            {".hada_t1", ".weight.hada_t1"},
            {".hada_t2", ".weight.hada_t2"},
            {".lokr_w1", ".weight.lokr_w1"},
            {".lokr_w1_a", ".weight.lokr_w1_a"},
            {".lokr_w1_b", ".weight.lokr_w1_b"},
            {".lokr_w2", ".weight.lokr_w2"},
            {".lokr_w2_a", ".weight.lokr_w2_a"},
            {".lokr_w2_b", ".weight.lokr_w2_b"},
        };

        for (const auto& [old_suffix, new_suffix] : lora_suffix_map) {
            if (ends_with(name, old_suffix)) {
                name.replace(name.size() - old_suffix.size(), old_suffix.size(), new_suffix);
                break;
            }
        }

        size_t pos = name.find(".processor");
        if (pos != std::string::npos) {
            name.replace(pos, strlen(".processor"), "");
        }

        std::vector<std::string> dit_prefix_vec = {
            "transformer_blocks",
            "single_transformer_blocks",
            "token_refiner",
        };
        for (const auto& prefix : dit_prefix_vec) {
            if (starts_with(name, prefix)) {
                name = "transformer." + name;
                break;
            }
        }

        // LOG_VERBOSE("name %s %d", name.c_str(), version);

        if (sd_version_is_unet(version) || is_underline || is_lycoris_underline) {
            name = convert_sep_to_dot(name, version);
        }
    }

    std::unordered_map<std::string, std::string> prefix_map = {
        {"diffusion_model.", "model.diffusion_model."},
        {"unet.", "model.diffusion_model."},
        {"transformer.", "model.diffusion_model."},  // dit
        {"vae.", "first_stage_model."},
        {"text_encoder.", "cond_stage_model.transformer."},
        {"te.", "cond_stage_model.transformer."},
        {"text_encoder.2.", "cond_stage_model.1.transformer."},
        {"conditioner.embedders.0.open_clip.", "cond_stage_model."},
        // https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0
        {"conditioner.embedders.0.", "cond_stage_model."},
        {"conditioner.embedders.1.", "cond_stage_model.1."},
        // {"te2.text_model.encoder.layers.", "cond_stage_model.1.model.transformer.resblocks."},
        {"te2.", "cond_stage_model.1.transformer."},
        {"te1.", "cond_stage_model.transformer."},
        {"te3.", "text_encoders.t5xxl.transformer."},
        {"clip_vision.", "cond_stage_model.transformer."},
    };

    if (sd_version_is_flux(version)) {
        prefix_map["te1."] = "text_encoders.clip_l.transformer.";
    }

    if (is_lora && sd_version_is_anima(version)) {
        for (const std::string prefix : {"te.", "te1.", "text_encoder."}) {
            prefix_map[prefix] = starts_with(name, prefix + "model.") ? "text_encoders.llm." : "text_encoders.llm.model.";
        }
    }

    if (sd_version_is_unet(version)) {
        prefix_map["clip_l."] = "cond_stage_model.transformer.";
        prefix_map["clip_g."] = "cond_stage_model.1.transformer.";
    } else {
        prefix_map["clip_l."] = "text_encoders.clip_l.transformer.";
        prefix_map["clip_g."] = "text_encoders.clip_g.transformer.";
    }

    if (sd_version_is_sdxl(version)) {
        if (starts_with(name, "te.1."))
            name = "cond_stage_model.1.transformer." + name.substr(sizeof("te.1.") - 1);
        else if (starts_with(name, "te.2."))
            name = "cond_stage_model.1.transformer." + name.substr(sizeof("te.2.") - 1);
        else if (starts_with(name, "text_encoder.2."))
            name = "cond_stage_model.1.transformer." + name.substr(sizeof("text_encoder.2.") - 1);
    }

    replace_with_prefix_map(name, prefix_map);
    name = convert_connector_name(std::move(name), version);

    if (sd_version_is_ltxav(version)) {
        static const std::unordered_set<std::string> blocks{
            "patchify_proj",
            "audio_patchify_proj",
            "adaln_single",
            "audio_adaln_single",
            "prompt_adaln_single",
            "audio_prompt_adaln_single",
            "av_ca_video_scale_shift_adaln_single",
            "av_ca_a2v_gate_adaln_single",
            "av_ca_audio_scale_shift_adaln_single",
            "av_ca_v2a_gate_adaln_single",
            "transformer_blocks",
            "norm_out",
            "proj_out",
            "audio_norm_out",
            "audio_proj_out",
            "scale_shift_table",
            "audio_scale_shift_table",
            "keyframes_abs_pos_embedding",
        };
        if (blocks.count(name.substr(0, name.find('.'))))
            name = "model.diffusion_model." + name;
    }

    if (version == VERSION_HIDREAM_O1 || version == VERSION_SENSENOVA_U1_5 ||
        version == VERSION_SEEDVR2 || version == VERSION_RELAY_VSR) {
        static const std::vector<std::string> wrappers{
            "model.diffusion_model.", "diffusion_model.", "diffusion.", "transformer.", "unet."};
        bool wrapped;
        do {
            wrapped = false;
            for (const auto& prefix : wrappers) {
                if (starts_with(name, prefix)) {
                    name.erase(0, prefix.size());
                    wrapped = true;
                    break;
                }
            }
        } while (wrapped);
        if (version == VERSION_SEEDVR2) {
            if (starts_with(name, "vae."))
                name = "first_stage_model." + name.substr(4);
            else if (starts_with(name, "encoder.") || starts_with(name, "decoder."))
                name = "first_stage_model." + name;
            else if (!starts_with(name, "first_stage_model."))
                name = "model.diffusion_model." + name;
        } else if (version == VERSION_RELAY_VSR) {
            if (starts_with(name, "first_stage_model."))
                name = "flash." + name.substr(18);
            else if (starts_with(name, "condition_encoder.") || starts_with(name, "lr_encoder.") ||
                     starts_with(name, "backbone.") || starts_with(name, "spatial_head.") ||
                     starts_with(name, "residual_projection.") || name == "video_type_embedding" || name == "condition_type_embedding")
                name = "flash." + name;
            else if (!starts_with(name, "flash.") && !starts_with(name, "wan."))
                name = "wan." + name;
            name = convert_relayvsr_tensor_name(std::move(name));
            return is_lora ? "lora." + name : name;
        }
    }

    if (version == VERSION_MOSS_IMAGE) {
        const std::string te_prefix = "text_encoders.llm.";
        if (starts_with(name, te_prefix + "blk.")) {
            static const std::vector<std::pair<std::string, std::string>> qwen35_name_map = {
                {"attn_post_norm.", "post_attention_layernorm."},
                {"post_attention_norm.", "post_attention_layernorm."},
                {"attn_qkv.", "linear_attn.in_proj_qkv."},
                {"attn_gate.", "linear_attn.in_proj_z."},
                {"ssm_conv1d.", "linear_attn.conv1d."},
                {"ssm_dt.bias", "linear_attn.dt_bias"},
                {"ssm_norm.", "linear_attn.norm."},
                {"ssm_out.", "linear_attn.out_proj."},
                {"ssm_alpha.", "linear_attn.in_proj_a."},
                {"ssm_beta.", "linear_attn.in_proj_b."},
                {"ssm_a", "linear_attn.A"},
            };
            replace_with_name_map(name, qwen35_name_map);
        }
    }

    if (version == VERSION_IDEOGRAM4_6) {
        static const std::set<std::string> blocks{
            "input_proj", "ref_latent_proj", "llm_cond_norm", "llm_cond_proj", "t_embedding", "adaln_proj",
            "embed_image_indicator", "reference_latent_indicator", "layers", "final_layer"};
        if (blocks.count(name.substr(0, name.find('.')))) {
            name = "model.diffusion_model." + name;
        }
    }

    if (version == VERSION_FIBO2 || version == VERSION_QWEN_IMAGE_2_1 || version == VERSION_MOSS_IMAGE ||
        version == VERSION_IRIS || sd_version_is_flux3(version) || sd_version_is_lingbot_video(version) ||
        sd_version_is_ideogram4(version) || sd_version_is_sefi_image(version) || sd_version_is_boogu_image(version) ||
        sd_version_is_krea2(version) || sd_version_is_mage_flow(version) || sd_version_is_minimax_h3(version)) {
        const std::string hf_vision_prefix = "text_encoders.llm.model.visual.";
        if (starts_with(name, hf_vision_prefix)) {
            name = "text_encoders.llm.visual." + name.substr(hf_vision_prefix.size());
        }
        if (starts_with(name, "text_encoders.llm.visual.")) {
            name = convert_qwen3_vl_vision_name(std::move(name));
        }
    }

    // diffusion model
    {
        bool matched = false;
        for (const auto& prefix : diffuison_model_prefix_vec) {
            if (starts_with(name, prefix)) {
                name    = convert_diffusion_model_name(name.substr(prefix.size()), prefix, version);
                name    = prefix + name;
                matched = true;
                break;
            }
        }
        if (is_lora && !matched && !diffuison_model_prefix_vec.empty()) {
            if (starts_with(name, "down_blocks.") || starts_with(name, "up_blocks.") ||
                starts_with(name, "mid_block.") || starts_with(name, "conv_in.") ||
                starts_with(name, "conv_out.") || starts_with(name, "time_embedding.") ||
                starts_with(name, "conv_norm_out.") ||
                (version == VERSION_MOSS_IMAGE && starts_with(name, "layers."))) {
                const std::string& canonical_prefix = diffuison_model_prefix_vec.front();
                name                                = convert_diffusion_model_name(name, canonical_prefix, version);
                name                                = canonical_prefix + name;
            }
        }
    }

    // cond_stage_model
    {
        for (const auto& prefix : cond_stage_model_prefix_vec) {
            if (starts_with(name, prefix)) {
                name = convert_cond_stage_model_name(name.substr(prefix.size()), prefix, version);
                name = prefix + name;
                break;
            }
        }
    }

    // first_stage_model
    {
        for (const auto& prefix : first_stage_model_prefix_vec) {
            if (starts_with(name, prefix)) {
                name = convert_first_stage_model_name(name.substr(prefix.size()), prefix, version);
                if (version == VERSION_SDXS_512_DS || version == VERSION_SDXS_09) {
                    name = "tae." + name;
                } else {
                    name = prefix + name;
                }
                break;
            }
        }
    }

    // pmid
    {
        if (starts_with(name, "pmid.")) {
            name = convert_pmid_name(name);
        }
        if (starts_with(name, "pmid.qformer_perceiver")) {
            name = convert_pmid_v2_name(name);
        }
    }

    // controlnet
    {
        if (starts_with(name, "control_model.")) {  // for controlnet pth models
            size_t pos = name.find('.');
            if (pos != std::string::npos) {
                name = name.substr(pos + 1);
            }
        }
        if (sd_version_is_sdxl(version) && is_diffusers_controlnet_name(name)) {
            name = convert_diffusers_controlnet_to_original_sdxl(name);
        }
        // controlnet union fusion: nn.MultiheadAttention has in_proj_weight/in_proj_bias,
        // MultiheadAttention here has in_proj.weight/in_proj.bias
        if (starts_with(name, "transformer_layes.")) {
            const std::string from = "attn.in_proj_";
            size_t pos             = name.find(from);
            if (pos != std::string::npos) {
                name.replace(pos, from.size(), "attn.in_proj.");
            }
        }
    }

    static const std::vector<std::pair<std::string, std::string>> generic_name_map = {
        {".scale_weight", ".weight_scale"},
    };
    replace_with_name_map(name, generic_name_map);

    if (is_lora) {
        name = "lora." + name;
    }

    return name;
}

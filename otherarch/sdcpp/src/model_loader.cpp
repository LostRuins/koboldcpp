#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdarg>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "core/file_access.h"
#include "core/util.h"
#include "model_io/bf16_conversion.h"
#include "model_io/gguf_io.h"
#include "model_io/kcpp_sdcpp_quantized_safetensors.hpp"
#include "model_io/safetensors_io.h"
#include "model_io/torch_legacy_io.h"
#include "model_io/torch_zip_io.h"
#include "model_loader.h"
#include "runtime/imatrix.h"
#include "stable-diffusion.h"

#include "core/ggml_extend_backend.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "json.hpp"
#include "zip.h"

#include "name_conversion.h"

/*================================================= Preprocess ==================================================*/

#ifdef SD_USE_UPSTREAM_GGML
uint16_t f8_e4m3_to_f16(uint8_t f8) {
    const uint32_t exponent_bias = 7;
    if (f8 == 0xff) {
        return ggml_fp32_to_fp16(-NAN);
    } else if (f8 == 0x7f) {
        return ggml_fp32_to_fp16(NAN);
    }

    uint32_t sign     = f8 & 0x80;
    uint32_t exponent = (f8 & 0x78) >> 3;
    uint32_t mantissa = f8 & 0x07;
    uint32_t result   = sign << 24;
    if (exponent == 0) {
        if (mantissa > 0) {
            exponent = 0x7f - exponent_bias;

            // yes, 2 times
            if ((mantissa & 0x04) == 0) {
                mantissa &= 0x03;
                mantissa <<= 1;
                exponent -= 1;
            }
            if ((mantissa & 0x04) == 0) {
                mantissa &= 0x03;
                mantissa <<= 1;
                exponent -= 1;
            }

            result |= (mantissa & 0x03) << 21;
            result |= exponent << 23;
        }
    } else {
        result |= mantissa << 20;
        exponent += 0x7f - exponent_bias;
        result |= exponent << 23;
    }

    return ggml_fp32_to_fp16(*reinterpret_cast<const float*>(&result));
}

uint16_t f8_e5m2_to_f16(uint8_t fp8) {
    return static_cast<uint16_t>(fp8) << 8;
}

void f8_e4m3_to_f16_vec(uint8_t* src, uint16_t* dst, int64_t n) {
    // support inplace op
    for (int64_t i = n - 1; i >= 0; i--) {
        dst[i] = f8_e4m3_to_f16(src[i]);
    }
}

void f8_e5m2_to_f16_vec(uint8_t* src, uint16_t* dst, int64_t n) {
    // support inplace op
    for (int64_t i = n - 1; i >= 0; i--) {
        dst[i] = f8_e5m2_to_f16(src[i]);
    }
}
#endif

std::string kcpp_fix_wrong_img_tensor_name(const std::string& name) //kcpp function that fixes common wrong tensor names
{
    if (starts_with(name, "text_encoders.qwen25_7b.transformer.model.")) {
        return "text_encoders.llm.model." + name.substr(strlen("text_encoders.qwen25_7b.transformer.model."));
    }
    if (starts_with(name, "text_encoders.qwen25_7b.transformer.visual.")) {
        return "text_encoders.llm.visual." + name.substr(strlen("text_encoders.qwen25_7b.transformer.visual."));
    }
    if (starts_with(name, "text_encoders.umt5xxl.")) {
        return "text_encoders.t5xxl." + name.substr(strlen("text_encoders.umt5xxl."));
    }
    return name;
}

void f64_to_f32_vec(double* src, float* dst, int64_t n) {
    // support inplace op
    for (int64_t i = 0; i < n; i++) {
        dst[i] = (float)src[i];
    }
}

void i64_to_i32_vec(int64_t* src, int32_t* dst, int64_t n) {
    // support inplace op
    for (int64_t i = 0; i < n; i++) {
        dst[i] = (int32_t)src[i];
    }
}

// ggml_quantize_chunk() asserts on any other type, such as the integer types and f8_e5m2.
static bool can_convert_to_type(ggml_type type) {
    const ggml_type_traits* traits = ggml_get_type_traits(type);
    return type == GGML_TYPE_F32 ||
           (traits->to_float != nullptr && (traits->is_quantized || traits->from_float_ref != nullptr));
}

void convert_tensor(void* src,
                    ggml_type src_type,
                    void* dst,
                    ggml_type dst_type,
                    int64_t nrows,
                    int64_t n_per_row,
                    std::vector<float> imatrix) {
    const int64_t n = nrows * n_per_row;
    if (src_type == dst_type) {
        size_t nbytes = n * ggml_type_size(src_type) / ggml_blck_size(src_type);
        memcpy(((char*)dst), ((char*)src), nbytes);
    } else if (!can_convert_to_type(dst_type)) {
        throw std::runtime_error(sd_format("conversion from %s to %s is not supported",
                                           ggml_type_name(src_type), ggml_type_name(dst_type)));
    } else if (src_type == GGML_TYPE_F32) {
        if (dst_type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row((float*)src, (ggml_fp16_t*)dst, n);
        } else {
            imatrix.resize(n_per_row, 1.0f);
            const float* im = imatrix.data();
            ggml_quantize_chunk(dst_type, (float*)src, dst, 0, nrows, n_per_row, im);
        }
    } else if (dst_type == GGML_TYPE_F32) {
        if (src_type == GGML_TYPE_F16) {
            ggml_fp16_to_fp32_row((ggml_fp16_t*)src, (float*)dst, n);
        } else if (src_type == GGML_TYPE_I32) {
            for (int64_t i = 0; i < n; i++) {
                ((float*)dst)[i] = static_cast<float>(((int32_t*)src)[i]);
            }
        } else {
            auto qtype = ggml_get_type_traits(src_type);
            if (qtype->to_float == nullptr) {
                throw std::runtime_error(sd_format("type %s unsupported for integer quantization: no dequantization available",
                                                   ggml_type_name(src_type)));
            }
            qtype->to_float(src, (float*)dst, n);
        }
    } else {
        // src_type == GGML_TYPE_F16 => dst_type is quantized
        // src_type is quantized => dst_type == GGML_TYPE_F16 or dst_type is quantized
        auto qtype = ggml_get_type_traits(src_type);
        if (qtype->to_float == nullptr) {
            throw std::runtime_error(sd_format("type %s unsupported for integer quantization: no dequantization available",
                                               ggml_type_name(src_type)));
        }
        std::vector<char> buf;
        buf.resize(sizeof(float) * n);
        char* src_data_f32 = buf.data();
        qtype->to_float(src, (float*)src_data_f32, n);
        if (dst_type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row((float*)src_data_f32, (ggml_fp16_t*)dst, n);
        } else {
            imatrix.resize(n_per_row, 1.0f);
            const float* im = imatrix.data();
            ggml_quantize_chunk(dst_type, (float*)src_data_f32, dst, 0, nrows, n_per_row, im);
        }
    }
}

/*================================================= ModelLoader ==================================================*/

ModelLoader::ModelLoader()
    : n_threads_(sd_get_num_physical_cores()) {
}

size_t ModelLoader::add_file_path(const std::string& file_path) {
    auto it = std::find(file_paths_.begin(), file_paths_.end(), file_path);
    if (it != file_paths_.end()) {
        return static_cast<size_t>(it - file_paths_.begin());
    }
    invalidate_file_data();
    file_paths_.push_back(file_path);
    return file_paths_.size() - 1;
}

void ModelLoader::add_tensor_storage(const TensorStorage& tensor_storage) {
    if (tensor_storage_map.count(tensor_storage.name) != 0) {
        throw std::runtime_error("duplicate tensor in model source: " + tensor_storage.name);
    }
    tensor_storage_map[tensor_storage.name] = tensor_storage;
}

void ModelLoader::set_n_threads(int n_threads) {
    n_threads_ = n_threads > 0 ? n_threads : sd_get_num_physical_cores();
    LOG_DEBUG("using %d threads for model loading", n_threads_);
}

bool ModelLoader::init_from_file(const std::string& file_path, const std::string& prefix) {
    return add_file(file_path, prefix);
}

bool ModelLoader::parse_file(const std::string& file_path, const std::string& prefix) {
    FileStamp stamp;
    if (!read_file_stamp(file_path, stamp)) {
        return false;
    }
    parsed_dependencies_.push_back(stamp);
    if (is_directory(file_path)) {
        const std::string diffusers_index_path   = path_join(file_path, "model_index.json");
        const std::string diffusers_unet_path    = path_join(file_path, "unet/diffusion_pytorch_model.safetensors");
        const std::string safetensors_index_path = path_join(file_path, "model.safetensors.index.json");
        bool has_index, has_unet, has_shard_index;
        if (!inspect_optional_file(diffusers_index_path, has_index) ||
            !inspect_optional_file(diffusers_unet_path, has_unet) ||
            !inspect_optional_file(safetensors_index_path, has_shard_index))
            return false;
        if (!has_index && !has_unet && has_shard_index) {
            LOG_VERBOSE("parse '%s' using root safetensors index, prefix = '%s'", file_path.c_str(), prefix.c_str());
            return parse_file(safetensors_index_path, prefix);
        }
        LOG_VERBOSE("parse '%s' using diffusers format, prefix = '%s'", file_path.c_str(), prefix.c_str());
        return init_from_diffusers_file(file_path, prefix);
    } else if (is_gguf_file(file_path)) {
        LOG_VERBOSE("parse '%s' using gguf format, prefix = '%s'", file_path.c_str(), prefix.c_str());
        return init_from_gguf_file(file_path, prefix);
    } else if (ends_with(file_path, ".json")) {
        LOG_VERBOSE("parse '%s' using safetensors index format, prefix = '%s'", file_path.c_str(), prefix.c_str());
        return init_from_safetensors_index_file(file_path, prefix);
    } else if (is_safetensors_file(file_path)) {
        LOG_VERBOSE("parse '%s' using safetensors format, prefix = '%s'", file_path.c_str(), prefix.c_str());
        return init_from_safetensors_file(file_path, prefix);
    } else if (is_torch_zip_file(file_path)) {
        LOG_VERBOSE("parse '%s' using torch zip format, prefix = '%s'", file_path.c_str(), prefix.c_str());
        return init_from_torch_zip_file(file_path, prefix);
    } else if (init_from_torch_legacy_file(file_path, prefix)) {
        LOG_VERBOSE("parse '%s' using torch legacy format, prefix = '%s'", file_path.c_str(), prefix.c_str());
        return true;
    } else {
        if (file_exists(file_path)) {
            LOG_WARN("unknown format %s", file_path.c_str());
        } else {
            LOG_WARN("file %s not found", file_path.c_str());
        }
        return false;
    }
}

void ModelLoader::convert_tensors_name(SDVersion version) {
    if (version_ == VERSION_COUNT && version != VERSION_COUNT)
        version_ = version;
    if (names_converted_) {
        return;
    }
    names_converted_ = true;
    rebuild_catalog();
}

bool ModelLoader::init_from_file_and_convert_name(const std::string& file_path, const std::string& prefix, SDVersion version) {
    if (version_ == VERSION_COUNT && version != VERSION_COUNT) {
        version_ = version;
    }
    if (!init_from_file(file_path, prefix)) {
        return false;
    }
    convert_tensors_name();
    return true;
}

/*================================================= GGUFModelLoader ==================================================*/

bool ModelLoader::init_from_gguf_file(const std::string& file_path, const std::string& prefix) {
    std::vector<TensorStorage> tensor_storages;
    std::string error;
    if (!read_gguf_file(file_path, tensor_storages, &error)) {
        LOG_ERROR("%s", error.c_str());
        return false;
    }

    size_t file_index = add_file_path(file_path);

    for (auto& tensor_storage : tensor_storages) {
        // LOG_VERBOSE("%s", tensor_storage.name.c_str());

        if (!starts_with(tensor_storage.name, prefix)) {
            tensor_storage.name = prefix + tensor_storage.name;
        }
        tensor_storage.file_index = file_index;

        add_tensor_storage(tensor_storage);
    }

    return true;
}

/*================================================= SafeTensorsModelLoader ==================================================*/

bool ModelLoader::init_from_safetensors_file(const std::string& file_path, const std::string& prefix) {
    std::vector<TensorStorage> tensor_storages;
    std::string error;
    if (!read_safetensors_file(file_path, tensor_storages, &error, &metadata_, &parsed_tensor_names_[file_path])) {
        LOG_ERROR("%s", error.c_str());
        return false;
    }

    size_t file_index = add_file_path(file_path);

    for (auto& tensor_storage : tensor_storages) {
        if (!starts_with(tensor_storage.name, prefix)) {
            tensor_storage.name = prefix + tensor_storage.name;
        }
        tensor_storage.file_index = file_index;

        tensor_storage.name = kcpp_fix_wrong_img_tensor_name(tensor_storage.name);

        add_tensor_storage(tensor_storage);

        // LOG_VERBOSE("%s", tensor_storage.to_string().c_str());
    }

    return true;
}

bool ModelLoader::init_from_safetensors_index_file(const std::string& file_path, const std::string& prefix) {
    std::vector<std::string> shard_paths;
    std::string error;
    if (!read_safetensors_index_file(file_path, shard_paths, &error)) {
        LOG_ERROR("%s", error.c_str());
        return false;
    }

    for (const std::string& shard_path : shard_paths) {
        FileStamp stamp;
        if (!read_file_stamp(shard_path, stamp)) {
            return false;
        }
        parsed_dependencies_.push_back(stamp);
        LOG_VERBOSE("parse '%s' using safetensors format, prefix = '%s'", shard_path.c_str(), prefix.c_str());
        if (!init_from_safetensors_file(shard_path, prefix)) {
            return false;
        }
    }

    std::ifstream index_file(std::filesystem::u8path(file_path));
    const auto index = nlohmann::json::parse(index_file);
    for (const auto& entry : index.at("weight_map").items()) {
        const auto expected = (std::filesystem::u8path(file_path).parent_path() /
                               std::filesystem::u8path(entry.value().get<std::string>()))
                                  .lexically_normal();
        bool found          = false;
        for (const auto& shard : parsed_tensor_names_) {
            if (std::filesystem::u8path(shard.first).lexically_normal() == expected) {
                found = shard.second.count(entry.key()) != 0;
                break;
            }
        }
        if (!found) {
            LOG_ERROR("safetensors index tensor '%s' is missing from its declared shard", entry.key().c_str());
            return false;
        }
    }

    return true;
}

/*================================================= TorchLegacyModelLoader ==================================================*/

bool ModelLoader::init_from_torch_legacy_file(const std::string& file_path, const std::string& prefix) {
    std::vector<TensorStorage> tensor_storages;
    std::string error;
    if (!read_torch_legacy_file(file_path, tensor_storages, &error)) {
        if ((!error.empty()) && (ends_with(file_path, ".pt") || ends_with(file_path, ".pth"))) {
            LOG_WARN("%s", error.c_str());
        }
        return false;
    }

    size_t file_index = add_file_path(file_path);

    for (auto& tensor_storage : tensor_storages) {
        if (!starts_with(tensor_storage.name, prefix)) {
            tensor_storage.name = prefix + tensor_storage.name;
        }
        tensor_storage.file_index = file_index;

        add_tensor_storage(tensor_storage);
    }

    return true;
}

/*================================================= TorchZipModelLoader ==================================================*/

bool ModelLoader::init_from_torch_zip_file(const std::string& file_path, const std::string& prefix) {
    std::vector<TensorStorage> tensor_storages;
    std::string error;
    if (!read_torch_zip_file(file_path, tensor_storages, &error)) {
        LOG_ERROR("%s", error.c_str());
        return false;
    }

    size_t file_index = add_file_path(file_path);

    for (auto& tensor_storage : tensor_storages) {
        if (!starts_with(tensor_storage.name, prefix)) {
            tensor_storage.name = prefix + tensor_storage.name;
        }
        tensor_storage.file_index = file_index;

        add_tensor_storage(tensor_storage);

        // LOG_VERBOSE("%s", tensor_storage.to_string().c_str());
    }

    return true;
}

/*================================================= DiffusersModelLoader ==================================================*/

bool ModelLoader::init_from_diffusers_file(const std::string& file_path, const std::string& prefix) {
    std::string unet_path   = path_join(file_path, "unet/diffusion_pytorch_model.safetensors");
    std::string vae_path    = path_join(file_path, "vae/diffusion_pytorch_model.safetensors");
    std::string clip_path   = path_join(file_path, "text_encoder/model.safetensors");
    std::string clip_g_path = path_join(file_path, "text_encoder_2/model.safetensors");

    if (!parse_file(unet_path, prefix + "unet.")) {
        return false;
    }

    for (const auto& [path, component_prefix] : {std::pair{vae_path, "vae."},
                                                 {clip_path, "te."},
                                                 {clip_g_path, "te.1."}}) {
        bool exists;
        if (!inspect_optional_file(path, exists) || (exists && !parse_file(path, prefix + component_prefix)))
            return false;
    }
    return true;
}

SDVersion ModelLoader::get_sd_version() const {
    TensorStorage token_embedding_weight, input_block_weight, context_ebedding_weight;

    for (const std::string prefix : {"", "model.diffusion_model.", "diffusion_model.", "transformer.", "unet.", "diffusion.", "wan."}) {
        if ((tensor_storage_map.count(prefix + "positive_conditioning") || tensor_storage_map.count(prefix + "prompt_embeds")) &&
            (tensor_storage_map.count(prefix + "lq_proj_in.conv1.weight") || tensor_storage_map.count(prefix + "lq_proj.conv1.weight")))
            return VERSION_RELAY_VSR;
        if (tensor_storage_map.count(prefix + "time_embed_table") &&
            tensor_storage_map.count(prefix + "visual_transformer_blocks.0.visual_modulation_table"))
            return VERSION_KANDINSKY_IMAGESR;
        if (prefix != "wan." && tensor_storage_map.count(prefix + "vid_in.proj.weight") &&
            tensor_storage_map.count(prefix + "blocks.0.attn.rope.rope.freqs") &&
            tensor_storage_map.count(prefix + "positive_conditioning"))
            return VERSION_SEEDVR2;
        if (tensor_storage_map.count(prefix + "model.x_embedder.proj1.weight") &&
            tensor_storage_map.count(prefix + "model.language_model.layers.0.self_attn.q_proj.weight"))
            return VERSION_HIDREAM_O1;
    }
    for (const std::string prefix : {"", "first_stage_model.", "vae.", "flash."}) {
        if (tensor_storage_map.count(prefix + "condition_encoder.projection.weight") &&
            tensor_storage_map.count(prefix + "residual_projection.weight"))
            return VERSION_RELAY_VSR;
        if (prefix != "flash." && tensor_storage_map.count(prefix + "encoder.conv_out.bias") &&
            tensor_storage_map.count(prefix + "decoder.up_blocks.0.upsamplers.0.upscale_conv.weight"))
            return VERSION_SEEDVR2;
    }

    if (tensor_storage_map.count("model.diffusion_model.perceiver.latent_queries")) {
        return VERSION_FIBO2;
    }

    if (tensor_storage_map.count("model.diffusion_model.emb_in.image.weight") &&
        (tensor_storage_map.count("model.diffusion_model.txt_mode_blocks.0.q_proj.weight") ||
         tensor_storage_map.count("model.diffusion_model.single_blocks.0.qkv.weight") ||
         tensor_storage_map.count("model.diffusion_model.single_transformer_blocks.0.qkv.weight"))) {
        return VERSION_FLUX3;
    }

    if (tensor_storage_map.count("model.diffusion_model.video_embedder.weight") &&
        tensor_storage_map.count("model.diffusion_model.shared_block_modulation.weight")) {
        return VERSION_MOSS_IMAGE;
    }

    if (tensor_storage_map.count("model.diffusion_model.transformer_blocks.3.img_mlp.experts.gate_up_proj") &&
        tensor_storage_map.count("model.diffusion_model.img_in.weight") &&
        tensor_storage_map.count("model.diffusion_model.time_text_embed.timestep_embedder.linear_1.weight")) {
        return VERSION_NUCLEUS_IMAGE;
    }

    bool has_multiple_encoders = false;
    bool is_unet               = false;

    bool is_xl                       = false;
    bool is_flux                     = false;
    bool is_flux2                    = false;
    bool has_single_block_47         = false;
    bool is_wan                      = false;
    bool is_s2v                      = false;
    int64_t patch_embedding_channels = 0;
    bool has_img_emb                 = false;
    bool has_middle_block_1          = false;
    bool has_output_block_311        = false;
    bool has_output_block_71         = false;
    bool has_attn_1024               = false;
    bool has_distilled_guidance      = false;
    bool has_sdxl_add_embedding      = false;

    for (const std::string prefix : {"", "model.diffusion_model.", "diffusion_model.", "transformer."}) {
        if (tensor_storage_map.count(prefix + "reference_latent_indicator.weight") &&
            tensor_storage_map.count(prefix + "ref_latent_proj.weight")) {
            return VERSION_IDEOGRAM4_6;
        }
    }

    for (auto& [name, tensor_storage] : tensor_storage_map) {
        if (tensor_storage.name.find("model.diffusion_model.double_blocks.") != std::string::npos ||
            tensor_storage.name.find("model.diffusion_model.single_transformer_blocks.") != std::string::npos) {
            is_flux = true;
        }
        if (tensor_storage.name.find("model.diffusion_model.net.lq_proj.latent_proj.0.weight") != std::string::npos) {
            return VERSION_PID;
        }
        if (tensor_storage.name.find("embed_image_indicator.weight") != std::string::npos) {
            return VERSION_IDEOGRAM4;
        }
        if (tensor_storage.name.find("model.diffusion_model.txtfusion.projector.weight") != std::string::npos ||
            tensor_storage.name.find("model.diffusion_model.text_fusion.projector.weight") != std::string::npos) {
            return VERSION_KREA2;
        }
        if (tensor_storage.name.find("model.diffusion_model.nerf_final_layer_conv.") != std::string::npos) {
            return VERSION_CHROMA_RADIANCE;
        }
        if (tensor_storage.name.find("distilled_guidance_layer.in_proj.weight") != std::string::npos) {
            has_distilled_guidance = true;
        }
        if (tensor_storage.name.find("model.diffusion_model.joint_blocks.") != std::string::npos) {
            return VERSION_SD3;
        }
        if (tensor_storage.name.find("model.diffusion_model.transformer_blocks.0.attn.norm_added_q.weight") != std::string::npos &&
            tensor_storage_map.find("model.diffusion_model.transformer_blocks.0.img_mlp.w1.weight") != tensor_storage_map.end()) {
            return VERSION_LENS;
        }
        if (tensor_storage.name.find("net.img_embedder.proj1.weight") != std::string::npos) {
            return VERSION_MINIT2I;
        }
        if (tensor_storage.name.find("language_model.model.layers.0.self_attn.q_proj_mot_gen.weight") != std::string::npos) {
            return VERSION_SENSENOVA_U1_5;
        }
        if (tensor_storage.name == "model.diffusion_model.txt_in.text_norm.weight") {
            return VERSION_QWEN_IMAGE_2_1;
        }
        if (tensor_storage.name.find("model.diffusion_model.transformer_blocks.0.img_mod.1.weight") != std::string::npos) {
            auto img_in = tensor_storage_map.find("model.diffusion_model.img_in.weight");
            if (img_in != tensor_storage_map.end() && img_in->second.logical_ne0() == 128) {
                return VERSION_MAGE_FLOW;
            }
            if (tensor_storage_map.find("model.diffusion_model.time_text_embed.addition_t_embedding.weight") != tensor_storage_map.end()) {
                return VERSION_QWEN_IMAGE_LAYERED;
            }
            return VERSION_QWEN_IMAGE;
        }
        if (tensor_storage.name.find("model.diffusion_model.txt_in.individual_token_refiner.blocks.0.adaLN_modulation.1.weight") != std::string::npos) {
            return VERSION_HUNYUAN_VIDEO;
        }
        if (tensor_storage.name.find("llm_adapter.blocks.0.cross_attn.q_proj.weight") != std::string::npos) {
            return VERSION_ANIMA;
        }
        if (tensor_storage.name.find("model.diffusion_model.double_stream_modulation_img.lin.weight") != std::string::npos) {
            is_flux2 = true;
        }
        if (tensor_storage.name.find("dual_time_embed.semantic_embedder.linear_1.weight") != std::string::npos) {
            return VERSION_SEFI_IMAGE;
        }
        if (tensor_storage.name.find("single_blocks.47.linear1.weight") != std::string::npos) {
            has_single_block_47 = true;
        }
        if (tensor_storage.name.find("model.diffusion_model.double_blocks.0.img_mlp.gate_proj.weight") != std::string::npos) {
            return VERSION_OVIS_IMAGE;
        }
        if (tensor_storage.name.find("model.diffusion_model.sigvq_embedder.1.weight") != std::string::npos) {
            return VERSION_LLADA_IMAGE;
        }
        if (tensor_storage.name.find("model.diffusion_model.cap_embedder.0.weight") != std::string::npos) {
            //kcpp do not rely on the text encoder for Ming-Image detection
            if (tensor_storage_map.find("model.diffusion_model.cap_pad_token") == tensor_storage_map.end()) {
                return VERSION_MING_IMAGE;
            }
            //kcpp
            if (tensor_storage_map.count("text_encoders.llm.connector.layers.0.self_attn.q_proj.weight") ||
                tensor_storage_map.count("text_encoders.connector.layers.0.self_attn.q_proj.weight")) {
                return VERSION_MING_IMAGE;
            }
            if (tensor_storage_map.find("model.diffusion_model.local_decoder.out_conv.weight") != tensor_storage_map.end()) {
                return VERSION_Z_IMAGE_L2P;
            }
            if (tensor_storage_map.find("model.diffusion_model.x_pad_token") == tensor_storage_map.end()) {
                // The pad tokens are part of the Z-Image architecture and always present in its
                // checkpoints; Ming-Image shares the Lumina2 shape without them.
                return VERSION_MING_IMAGE;
            }
            return VERSION_Z_IMAGE;
        }
        if (tensor_storage.name.find("double_stream_layers.0.img_instruct_attn.processor.img_to_q.weight") != std::string::npos) {
            return VERSION_BOOGU_IMAGE;
        }
        if (tensor_storage.name.find("model.diffusion_model.layers.0.adaLN_sa_ln.weight") != std::string::npos) {
            return VERSION_ERNIE_IMAGE;
        }
        if (tensor_storage.name.find("model.diffusion_model.t_block.1.weight") != std::string::npos &&
            tensor_storage_map.find("model.diffusion_model.x_embedder.proj.weight") != tensor_storage_map.end() &&
            tensor_storage_map.find("model.diffusion_model.audio_patchify_proj.weight") == tensor_storage_map.end()) {
            return VERSION_PIXART;
        }
        if (tensor_storage.name.find("model.diffusion_model.adaln_single.emb.timestep_embedder.linear_1.bias") != std::string::npos) {
            // PixArt shares this timestep embedding with LTX-AV.
            if (tensor_storage_map.find("model.diffusion_model.pos_embed.proj.weight") != tensor_storage_map.end() &&
                tensor_storage_map.find("model.diffusion_model.adaln_single.linear.weight") != tensor_storage_map.end() &&
                tensor_storage_map.find("model.diffusion_model.audio_patchify_proj.weight") == tensor_storage_map.end()) {
                return VERSION_PIXART;
            }
            return VERSION_LTXAV;
        }
        if (tensor_storage.name.find("model.diffusion_model.video_patch_proj.weight") != std::string::npos &&
            tensor_storage_map.find("model.diffusion_model.condition_proj.weight") != tensor_storage_map.end()) {
            if (tensor_storage_map.count("model.diffusion_model.audio_patch_proj.weight") == 0) {
                return VERSION_MINIMAX_H3_IMAGE;
            }
            // The connector is shared with H3 video; the single-frame VAE identifies P-H3.
            auto decoder = tensor_storage_map.find("first_stage_model.decoder.proj_out.weight");
            if (decoder == tensor_storage_map.end()) {
                decoder = tensor_storage_map.find("vae.decoder.proj_out.weight");
            }
            if (decoder != tensor_storage_map.end() && decoder->second.ne[1] == 768) {
                return VERSION_P_H3_IMAGE;
            }
            return VERSION_MINIMAX_H3;
        }
        if (name == "model.diffusion_model.y_embedder.layer_pool.weight" &&
            tensor_storage_map.count("model.diffusion_model.modulation_cores.adaln_img.weight")) {
            return VERSION_IRIS;
        }
        if (tensor_storage.name.find("model.diffusion_model.blocks.0.cross_attn.norm_k.weight") != std::string::npos) {
            is_wan = true;
        }
        if (tensor_storage.name.find("casual_audio_encoder.weights") != std::string::npos ||
            tensor_storage.name.find("audio_injector.injector.0.q.weight") != std::string::npos) {
            // S2V and T2V-14B share patch_embedding shapes.
            is_s2v = true;
        }
        if (tensor_storage.name.find("model.diffusion_model.patch_embedder.weight") != std::string::npos) {
            return VERSION_LINGBOT_VIDEO;
        }
        if (tensor_storage.name.find("model.diffusion_model.patch_embedding.weight") != std::string::npos) {
            patch_embedding_channels = tensor_storage.ne[3];
        }
        if (tensor_storage.name.find("model.diffusion_model.img_emb") != std::string::npos) {
            has_img_emb = true;
        }
        if (tensor_storage.name.find("model.diffusion_model.input_blocks.") != std::string::npos ||
            tensor_storage.name.find("model.diffusion_model.down_blocks.") != std::string::npos ||
            tensor_storage.name.find("unet.down_blocks.") != std::string::npos) {
            is_unet = true;
            if (has_multiple_encoders) {
                is_xl = true;
            }
        }
        if (tensor_storage.name.find("conditioner.embedders.1") != std::string::npos ||
            tensor_storage.name.find("cond_stage_model.1") != std::string::npos ||
            tensor_storage.name.find("te.1") != std::string::npos) {
            has_multiple_encoders = true;
            if (is_unet) {
                is_xl = true;
            }
        }
        // A standalone SDXL UNet (--diffusion-model) identifies the family by its added
        // text/time embedding; its clip_g never carries a checkpoint prefix.
        if (tensor_storage.name.find("model.diffusion_model.add_embedding.") != std::string::npos ||
            tensor_storage.name.find("model.diffusion_model.label_emb.0.0.") != std::string::npos) {
            has_sdxl_add_embedding = true;
        }
        if (tensor_storage.name.find("model.diffusion_model.input_blocks.8.0.time_mixer.mix_factor") != std::string::npos) {
            return VERSION_SVD;
        }
        if (tensor_storage.name.find("model.diffusion_model.middle_block.1.") != std::string::npos ||
            tensor_storage.name.find("model.diffusion_model.mid_block.resnets.1.") != std::string::npos ||
            tensor_storage.name.find("unet.mid_block.resnets.1.") != std::string::npos) {
            has_middle_block_1 = true;
        }
        if (tensor_storage.name.find("model.diffusion_model.output_blocks.3.1.transformer_blocks.1") != std::string::npos ||
            tensor_storage.name.find("model.diffusion_model.up_blocks.1.attentions.0.transformer_blocks.1") != std::string::npos ||
            tensor_storage.name.find("unet.up_blocks.1.attentions.0.transformer_blocks.1") != std::string::npos) {
            has_output_block_311 = true;
        }
        if (tensor_storage.name.find("model.diffusion_model.output_blocks.7.1") != std::string::npos ||
            tensor_storage.name.find("model.diffusion_model.up_blocks.2.attentions.1") != std::string::npos ||
            tensor_storage.name.find("unet.up_blocks.2.attentions.1") != std::string::npos) {
            has_output_block_71 = true;
            if (tensor_storage.name.find("model.diffusion_model.output_blocks.7.1.transformer_blocks.0.attn1.to_k.weight") != std::string::npos) {
                if (tensor_storage.logical_ne0() == 1024)
                    has_attn_1024 = true;
            }
        }
        if (tensor_storage.name == "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight" ||
            tensor_storage.name == "cond_stage_model.model.token_embedding.weight" ||
            tensor_storage.name == "text_model.embeddings.token_embedding.weight" ||
            tensor_storage.name == "te.text_model.embeddings.token_embedding.weight" ||
            tensor_storage.name == "conditioner.embedders.0.model.token_embedding.weight" ||
            tensor_storage.name == "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight") {
            token_embedding_weight = tensor_storage;
            // break;
        }
        if (tensor_storage.name == "model.diffusion_model.input_blocks.0.0.weight" ||
            tensor_storage.name == "model.diffusion_model.conv_in.weight" ||
            tensor_storage.name == "model.diffusion_model.img_in.weight" ||
            tensor_storage.name == "unet.conv_in.weight") {
            input_block_weight = tensor_storage;
        }
        if (tensor_storage.name == "model.diffusion_model.txt_in.weight" || tensor_storage.name == "model.diffusion_model.context_embedder.weight") {
            context_ebedding_weight = tensor_storage;
        }
    }
    if (is_wan) {
        LOG_DEBUG("patch_embedding_channels %d", patch_embedding_channels);
        if (is_s2v) {
            return VERSION_WAN2_2_S2V;
        }
        if (patch_embedding_channels == 184320 && !has_img_emb) {
            return VERSION_WAN2_2_I2V;
        }
        if (patch_embedding_channels == 147456 && !has_img_emb) {
            return VERSION_WAN2_2_TI2V;
        }
        return VERSION_WAN2;
    }
    for (const std::string prefix : {"", "model.diffusion_model.", "diffusion_model.", "transformer.", "unet."}) {
        const auto patch = tensor_storage_map.find(prefix + "patch_embedding.weight");
        if (patch != tensor_storage_map.end() && patch->second.ne[3] == 147456 &&
            tensor_storage_map.count(prefix + "blocks.0.attn1.norm_k.weight")) {
            return VERSION_WAN2_2_TI2V;
        }
    }
    bool is_inpaint = input_block_weight.ne[2] == 9;
    bool is_ip2p    = input_block_weight.ne[2] == 8;
    if (is_unet && has_sdxl_add_embedding) {
        is_xl = true;
    }
    if (is_xl) {
        if (is_inpaint) {
            return VERSION_SDXL_INPAINT;
        }
        if (is_ip2p) {
            return VERSION_SDXL_PIX2PIX;
        }
        if (!has_middle_block_1) {
            if (!has_output_block_311) {
                return VERSION_SDXL_VEGA;
            }
            return VERSION_SDXL_SSD1B;
        }
        return VERSION_SDXL;
    }

    if (is_flux && !is_flux2) {
        if (has_distilled_guidance) {
            return VERSION_CHROMA;
        }
        if (context_ebedding_weight.logical_ne0() == 3584) {
            return VERSION_LONGCAT;
        } else {
            if (input_block_weight.logical_ne0() == 384) {
                return VERSION_FLUX_FILL;
            }
            if (input_block_weight.logical_ne0() == 128) {
                return VERSION_FLUX_CONTROLS;
            }
            if (input_block_weight.logical_ne0() == 196) {
                return VERSION_FLEX_2;
            }
            return VERSION_FLUX;
        }
    }

    if (is_flux2) {
        if (has_single_block_47) {
            return VERSION_FLUX2;
        }
        return VERSION_FLUX2_KLEIN;
    }

    if (token_embedding_weight.ne[0] == 768) {
        if (is_inpaint) {
            return VERSION_SD1_INPAINT;
        }
        if (is_ip2p) {
            return VERSION_SD1_PIX2PIX;
        }
        if (!has_middle_block_1) {
            if (!has_output_block_71) {
                return VERSION_SDXS_512_DS;
            }
            return VERSION_SD1_TINY_UNET;
        }
        return VERSION_SD1;
    } else if (token_embedding_weight.ne[0] == 1024) {
        if (is_inpaint) {
            return VERSION_SD2_INPAINT;
        }
        if (!has_middle_block_1) {
            return has_attn_1024 ? VERSION_SDXS_09 : VERSION_SD2_TINY_UNET;
        }
        return VERSION_SD2;
    }
    return VERSION_COUNT;
}

std::map<ggml_type, uint32_t> ModelLoader::get_wtype_stat() const {
    std::map<ggml_type, uint32_t> wtype_stat;
    for (auto& [name, tensor_storage] : tensor_storage_map) {
        auto iter = wtype_stat.find(tensor_storage.type);
        if (iter != wtype_stat.end()) {
            iter->second++;
        } else {
            wtype_stat[tensor_storage.type] = 1;
        }
    }
    return wtype_stat;
}

std::map<ggml_type, uint32_t> ModelLoader::get_conditioner_wtype_stat() const {
    std::map<ggml_type, uint32_t> wtype_stat;
    for (auto& [name, tensor_storage] : tensor_storage_map) {
        if ((tensor_storage.name.find("text_encoders") == std::string::npos &&
             tensor_storage.name.find("cond_stage_model") == std::string::npos &&
             tensor_storage.name.find("te.text_model.") == std::string::npos &&
             tensor_storage.name.find("conditioner") == std::string::npos)) {
            continue;
        }

        auto iter = wtype_stat.find(tensor_storage.type);
        if (iter != wtype_stat.end()) {
            iter->second++;
        } else {
            wtype_stat[tensor_storage.type] = 1;
        }
    }
    return wtype_stat;
}

std::map<ggml_type, uint32_t> ModelLoader::get_diffusion_model_wtype_stat() const {
    std::map<ggml_type, uint32_t> wtype_stat;
    for (auto& [name, tensor_storage] : tensor_storage_map) {
        if (tensor_storage.name.find("model.diffusion_model.") == std::string::npos && tensor_storage.name.find("unet.") == std::string::npos) {
            continue;
        }

        auto iter = wtype_stat.find(tensor_storage.type);
        if (iter != wtype_stat.end()) {
            iter->second++;
        } else {
            wtype_stat[tensor_storage.type] = 1;
        }
    }
    return wtype_stat;
}

std::map<ggml_type, uint32_t> ModelLoader::get_vae_wtype_stat() const {
    std::map<ggml_type, uint32_t> wtype_stat;
    for (auto& [name, tensor_storage] : tensor_storage_map) {
        if (tensor_storage.name.find("vae.") == std::string::npos &&
            tensor_storage.name.find("first_stage_model") == std::string::npos) {
            continue;
        }

        auto iter = wtype_stat.find(tensor_storage.type);
        if (iter != wtype_stat.end()) {
            iter->second++;
        } else {
            wtype_stat[tensor_storage.type] = 1;
        }
    }
    return wtype_stat;
}

TensorTypeRules parse_tensor_type_rules(const std::string& tensor_type_rules) {
    TensorTypeRules result;
    for (const auto& item : split_string(tensor_type_rules, ',')) {
        if (item.size() == 0)
            continue;
        std::string::size_type pos = item.find('=');
        if (pos == std::string::npos) {
            LOG_WARN("ignoring invalid quant override \"%s\"", item.c_str());
            continue;
        }
        std::string tensor_pattern = item.substr(0, pos);
        std::string type_name      = item.substr(pos + 1);

        ggml_type tensor_type = GGML_TYPE_COUNT;

        if (type_name == "f32") {
            tensor_type = GGML_TYPE_F32;
        } else {
            for (size_t i = 0; i < GGML_TYPE_COUNT; i++) {
                auto trait = ggml_get_type_traits((ggml_type)i);
                if (trait->to_float && trait->type_size && type_name == trait->type_name) {
                    tensor_type = (ggml_type)i;
                }
            }
        }

        if (tensor_type != GGML_TYPE_COUNT) {
            result.emplace_back(tensor_pattern, tensor_type);
        } else {
            LOG_WARN("ignoring invalid quant override \"%s\"", item.c_str());
        }
    }
    return result;
}

void ModelLoader::set_wtype_override(ggml_type wtype, std::string tensor_type_rules) {
    wtype_override_    = wtype;
    tensor_type_rules_ = tensor_type_rules;
    auto map_rules     = parse_tensor_type_rules(tensor_type_rules);
    for (auto& [name, tensor_storage] : tensor_storage_map) {
        tensor_storage.expected_type = GGML_TYPE_COUNT;
        ggml_type dst_type           = wtype;
        for (const auto& tensor_type_rule : map_rules) {
            std::regex pattern(tensor_type_rule.first);
            if (std::regex_search(name, pattern)) {
                dst_type = tensor_type_rule.second;
                break;
            }
        }
        if (dst_type == GGML_TYPE_COUNT) {
            continue;
        }
        if (!tensor_should_be_converted(tensor_storage, dst_type)) {
            continue;
        }
        tensor_storage.expected_type = dst_type;
    }
    invalidate_file_data();
    ++revision_;
}

void ModelLoader::process_model_files(bool enable_mmap, bool writable_mmap) {
    if (model_files_processed) {
        return;
    }

    std::vector<TensorStorage> processed_tensor_storages;
    for (const auto& [name, tensor_storage] : tensor_storage_map) {
        processed_tensor_storages.push_back(tensor_storage);
    }

    for (size_t file_index = 0; file_index < file_paths_.size(); file_index++) {
        std::string file_path = file_paths_[file_index];

        std::vector<TensorStorage> file_tensors;
        for (const auto& ts : processed_tensor_storages) {
            if (ts.file_index == file_index) {
                file_tensors.push_back(ts);
            }
        }
        if (file_tensors.empty()) {
            continue;
        }

        bool is_zip = false;
        for (auto const& ts : file_tensors) {
            if (ts.index_in_zip >= 0) {
                is_zip = true;
                break;
            }
        }

        ModelFileData fdata = {};
        fdata.path          = file_path;
        fdata.is_zip        = is_zip;
        fdata.tensors       = std::move(file_tensors);

        if (enable_mmap && !is_zip) {
            sd::require_file_access(file_path, SD_DGL_FILE_READ_MODEL);
            LOG_VERBOSE("using mmap for I/O");
            auto mmapped = MmapWrapper::create(file_path, writable_mmap ? MmapWrapper::Mode::CopyOnWrite : MmapWrapper::Mode::ReadOnly);
            if (mmapped) {
                uint8_t* mmap_data             = static_cast<uint8_t*>(mmapped->writable_data());
                ggml_backend_buffer_t buf_mmap = ggml_backend_cpu_buffer_from_ptr(mmap_data, mmapped->size());
                if (buf_mmap) {
                    LOG_INFO("using mmap for '%s'", file_path.c_str());
                    fdata.mmbuffer = std::shared_ptr<struct ggml_backend_buffer>(buf_mmap, ggml_backend_buffer_free);
                } else {
                    LOG_WARN("mmap: failed to create backend buffer for file %s", fdata.path.c_str());
                }
                fdata.mmapped = std::shared_ptr<MmapWrapper>(std::move(mmapped));
            } else {
                LOG_WARN("failed to memory-map '%s' (falling back to read())", file_path.c_str());
            }
        }

        file_data.push_back(std::move(fdata));
    }

    model_files_processed = true;
}

// Alignment a tensor's file offset needs to be read in place from the mapping.
// A CPU buffer reads the element type, so its size is enough (4 for block types).
// A GPU device buffer over the mapping (Metal) is read by kernels that load F16 and BF16
// weights as half4/half4x4 and bfloat4/bfloat4x4 and F32 weights as float4/float4x4, which
// Metal wants aligned to 8 and 16 bytes (Metal Shading Language specification 4.1,
// tables 2.3 and 2.5).
static size_t mmap_required_alignment(ggml_type type, bool device_buffer) {
    if (device_buffer && (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16)) {
        return 8;
    }
    if (device_buffer && type == GGML_TYPE_F32) {
        return 16;
    }
    return ggml_is_quantized(type) ? 4 : ggml_type_size(type);
}

static const DeviceMmapRange* find_device_range(const ModelFileData& fdata, ggml_backend_dev_t device, size_t offset, size_t size) {
    auto ranges = fdata.device_mmap_ranges.find(device);
    if (ranges == fdata.device_mmap_ranges.end()) {
        return nullptr;
    }
    for (const auto& range : ranges->second) {
        if (offset >= range.first && offset + size <= range.last) {
            return &range;
        }
    }
    return nullptr;
}

// Wraps the parts of the file that hold these tensors in device buffers. A device buffer makes
// everything it covers resident on that device, so the tensors in between, which are copied or
// belong to another component, are left out. A device maps whole pages, so the ranges are
// page-aligned: the buffer size, which counts against --max-vram, is then what is mapped.
static void map_device_ranges(ModelFileData& fdata,
                              ggml_backend_dev_t device,
                              const std::vector<std::pair<const TensorStorage*, ggml_tensor*>>& tensors) {
    struct Range {
        size_t first;
        size_t last;
        size_t max_tensor_size;
    };
    const size_t page_size = MmapWrapper::page_size();
    const size_t file_size = fdata.mmapped->size();
    std::vector<Range> ranges;
    for (const auto& [tensor_storage, dst_tensor] : tensors) {
        const size_t offset = tensor_storage->offset;
        const size_t size   = tensor_storage->nbytes();
        if (find_device_range(fdata, device, offset, size) == nullptr) {
            const size_t first = offset / page_size * page_size;
            const size_t last  = (offset + size + page_size - 1) / page_size * page_size;
            ranges.push_back({first, std::min(last, file_size), size});
        }
    }
    if (ranges.empty()) {
        return;
    }
    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) { return a.first < b.first; });

    std::vector<Range> merged;
    for (const Range& range : ranges) {
        if (!merged.empty() && range.first <= merged.back().last) {
            merged.back().last            = std::max(merged.back().last, range.last);
            merged.back().max_tensor_size = std::max(merged.back().max_tensor_size, range.max_tensor_size);
        } else {
            merged.push_back(range);
        }
    }

    uint8_t* file_data  = static_cast<uint8_t*>(fdata.mmapped->writable_data());
    size_t mapped_bytes = 0;
    size_t mapped_count = 0;
    for (const Range& range : merged) {
        ggml_backend_buffer_t buf = sd_backend_dev_buffer_from_host_ptr(device,
                                                                        file_data + range.first,
                                                                        range.last - range.first,
                                                                        range.max_tensor_size);
        if (buf == nullptr) {
            LOG_WARN("mmap: %s cannot map %.2f MB of '%s', loading the rest instead",
                     ggml_backend_dev_name(device), (range.last - range.first) / (1024.0 * 1024.0), fdata.path.c_str());
            break;
        }
        fdata.device_mmap_ranges[device].push_back(
            {range.first, range.last, range.max_tensor_size, std::shared_ptr<struct ggml_backend_buffer>(buf, ggml_backend_buffer_free)});
        mapped_bytes += range.last - range.first;
        mapped_count++;
    }
    if (mapped_count > 0) {
        LOG_INFO("mmap: mapped %.2f of %.2f MB of '%s' in %zu range(s) for %s",
                 mapped_bytes / (1024.0 * 1024.0), fdata.mmapped->size() / (1024.0 * 1024.0),
                 fdata.path.c_str(), mapped_count, ggml_backend_dev_name(device));
    }
}

std::vector<MmapTensorStore> ModelLoader::mmap_tensors(std::map<std::string, ggml_tensor*>& tensors,
                                                       std::set<std::string> ignore_tensors,
                                                       bool writable_mmap,
                                                       ggml_backend_dev_t device) {
    std::set<std::string> names;
    for (const auto& entry : tensors) {
        names.insert(entry.first);
    }
    if (!validate_sources(&names)) {
        return {};
    }
    process_model_files(true, writable_mmap);

    std::vector<MmapTensorStore> result;
    uint64_t mapped_bytes = 0;
    size_t mapped_tensors = 0;
    size_t mapped_files   = 0;

    LOG_VERBOSE("memory-mapping tensors...");

    int64_t t_start = ggml_time_ms();

    for (auto& fdata : file_data) {
        if (!fdata.mmbuffer)
            continue;

        const std::vector<TensorStorage>& file_tensors = fdata.tensors;

        std::vector<std::pair<const TensorStorage*, ggml_tensor*>> mappable;
        size_t misaligned_tensors = 0;

        for (const auto& tensor_storage : file_tensors) {
            const std::string& name = tensor_storage.name;

            bool is_ignored = false;
            for (const auto& ignore_prefix : ignore_tensors) {
                if (starts_with(name, ignore_prefix)) {
                    is_ignored = true;
                    break;
                }
            }
            if (is_ignored)
                continue;

            auto it = tensors.find(name);
            if (it == tensors.end())
                continue;

            ggml_tensor* dst_tensor = it->second;
            if (dst_tensor == nullptr)
                continue;

            if (tensor_storage.is_f64 ||
                tensor_storage.is_i64 ||
#ifdef SD_USE_UPSTREAM_GGML
                tensor_storage.is_f8_e4m3 ||
                tensor_storage.is_f8_e5m2 ||
#endif
                tensor_storage.kcpp_ext ||
                tensor_storage.type != dst_tensor->type) {
                continue;
            }

            size_t tensor_size   = tensor_storage.nbytes();
            size_t tensor_offset = tensor_storage.offset;

            if (tensor_storage.ne[0] != dst_tensor->ne[0] ||
                tensor_storage.ne[1] != dst_tensor->ne[1] ||
                tensor_storage.ne[2] != dst_tensor->ne[2] ||
                tensor_storage.ne[3] != dst_tensor->ne[3] ||
                tensor_size != ggml_nbytes(dst_tensor)) {
                // let load_tensors worry about this
                continue;
            }

            // Safetensors only aligns the header to 8 bytes and sets no alignment per tensor.
            // A tensor below the alignment its readers need is left to load_tensors, which copies it.
            size_t required_align = mmap_required_alignment(tensor_storage.type, device != nullptr);
            if (required_align > 1 && tensor_offset % required_align != 0) {
                misaligned_tensors++;
                continue;
            }

            mappable.emplace_back(&tensor_storage, dst_tensor);
        }

        if (misaligned_tensors > 0) {
            LOG_WARN("mmap: %zu tensors of '%s' are not aligned for in-place reads, they are copied instead of mapped",
                     misaligned_tensors, fdata.path.c_str());
        }

        if (device != nullptr) {
            map_device_ranges(fdata, device, mappable);
        }

        std::set<ggml_backend_buffer_t> used_buffers;
        for (const auto& [tensor_storage, dst_tensor] : mappable) {
            const size_t tensor_size                           = tensor_storage->nbytes();
            std::shared_ptr<struct ggml_backend_buffer> buffer = fdata.mmbuffer;
            if (device != nullptr) {
                const DeviceMmapRange* range = find_device_range(fdata, device, tensor_storage->offset, tensor_size);
                if (range == nullptr || tensor_size > range->max_tensor_size) {
                    // let load_tensors copy it
                    continue;
                }
                buffer = range->buffer;
            }
            dst_tensor->buffer = buffer.get();
            dst_tensor->data   = static_cast<uint8_t*>(fdata.mmapped->writable_data()) + tensor_storage->offset;

            mapped_bytes += tensor_size;
            mapped_tensors++;
            if (used_buffers.insert(buffer.get()).second) {
                result.push_back({fdata.mmapped, buffer});
            }
        }
        if (!used_buffers.empty()) {
            mapped_files++;
        }
    }

    int64_t t_end       = ggml_time_ms();
    int64_t duration_ms = t_end - t_start;

    LOG_INFO("memory-mapped %zu tensors in %zu files (%.2f MB), taking %.2fs",
             mapped_tensors,
             mapped_files,
             mapped_bytes / (1024.0 * 1024.0),
             duration_ms / 1000.0);

    return result;
}

std::vector<ggml_backend_buffer_t> ModelLoader::get_device_mmap_buffers() const {
    std::vector<ggml_backend_buffer_t> buffers;
    for (const auto& fdata : file_data) {
        for (const auto& entry : fdata.device_mmap_ranges) {
            for (const auto& range : entry.second) {
                buffers.push_back(range.buffer.get());
            }
        }
    }
    return buffers;
}

static bool file_has_mmap_buffer(const ModelFileData& file, ggml_backend_buffer_t buffer) {
    return buffer && (buffer == file.mmbuffer.get() ||
                      std::any_of(file.device_mmap_ranges.begin(), file.device_mmap_ranges.end(),
                                  [buffer](const auto& entry) {
                                      return std::any_of(entry.second.begin(), entry.second.end(),
                                                         [buffer](const auto& range) { return range.buffer.get() == buffer; });
                                  }));
}

bool ModelLoader::is_mmap_buffer(ggml_backend_buffer_t buffer) const {
    return std::any_of(file_data.begin(), file_data.end(), [buffer](const ModelFileData& file) {
        return file_has_mmap_buffer(file, buffer);
    });
}

bool ModelLoader::load_tensors(on_new_tensor_cb_t on_new_tensor_cb,
                               bool enable_mmap,
                               const std::set<std::string>* target_tensor_names,
                               bool log_progress) {
    if (!validate_sources(target_tensor_names)) {
        return false;
    }
    process_model_files(enable_mmap, false);

    const bool compact_logs   = sd::compact_segment_logs();
    const auto transfer_stats = sd::segment_transfer_stats();
    const auto log_level      = compact_logs ? SD_LOG_DEBUG : SD_LOG_INFO;
    std::atomic<int64_t> read_time_ms(0);
    std::atomic<int64_t> memcpy_time_ms(0);
    std::atomic<int64_t> copy_to_backend_time_ms(0);
    std::atomic<int64_t> convert_time_ms(0);
    std::atomic<uint64_t> bytes_processed(0);

    int num_threads_to_use = n_threads_;

    int64_t start_time = ggml_time_ms();

    size_t total_tensors_to_process = 0;
    std::vector<size_t> file_tensors_to_process_counts;
    file_tensors_to_process_counts.reserve(file_data.size());
    for (const auto& fdata : file_data) {
        size_t file_tensors_to_process = 0;
        if (target_tensor_names == nullptr) {
            file_tensors_to_process = fdata.tensors.size();
        } else {
            for (const TensorStorage& tensor_storage : fdata.tensors) {
                if (target_tensor_names->find(tensor_storage.name) != target_tensor_names->end()) {
                    file_tensors_to_process++;
                }
            }
        }
        file_tensors_to_process_counts.push_back(file_tensors_to_process);
        total_tensors_to_process += file_tensors_to_process;
    }

    bool success                   = true;
    size_t total_tensors_processed = 0;
    const int64_t t_start          = start_time;
    int last_n_threads             = 1;
    SDVersion imatrix_version      = (version_ == VERSION_COUNT) ? get_sd_version() : version_;

    for (size_t file_index = 0; file_index < file_data.size(); ++file_index) {
        auto& fdata                  = file_data[file_index];
        const std::string& file_path = fdata.path;

        const std::vector<TensorStorage>& file_tensors = fdata.tensors;
        std::vector<const TensorStorage*> tensors_to_process;
        size_t file_tensors_to_process = file_tensors_to_process_counts[file_index];
        tensors_to_process.reserve(file_tensors_to_process);
        if (target_tensor_names == nullptr) {
            for (const TensorStorage& tensor_storage : file_tensors) {
                tensors_to_process.push_back(&tensor_storage);
            }
        } else {
            for (const TensorStorage& tensor_storage : file_tensors) {
                if (target_tensor_names->find(tensor_storage.name) != target_tensor_names->end()) {
                    tensors_to_process.push_back(&tensor_storage);
                }
            }
        }
        if (tensors_to_process.empty()) {
            continue;
        }
        sd::require_file_access(file_path, SD_DGL_FILE_READ_MODEL);
        if (log_progress) {
            log_printf(log_level, __FILE__, __LINE__, "loading %zu/%zu tensors from %s",
                       tensors_to_process.size(), file_tensors.size(), file_path.c_str());
        }

        bool is_zip = fdata.is_zip;

        std::shared_ptr<MmapWrapper> mmapped = fdata.mmapped;
        if (!mmapped && enable_mmap && target_tensor_names && !is_zip) {
            mmapped = MmapWrapper::create(file_path, MmapWrapper::Mode::OnDemand);
        }

        int n_threads = is_zip ? 1 : std::min(num_threads_to_use, (int)tensors_to_process.size());
        if (n_threads < 1) {
            n_threads = 1;
        }
        last_n_threads = n_threads;

        std::atomic<size_t> tensor_idx(0);
        std::atomic<bool> failed(false);
        std::vector<std::thread> workers;
        std::mutex backend_tensor_set_mutex;

        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([&, file_path, is_zip]() {
                std::ifstream file;
                zip_t* zip = nullptr;
                if (is_zip) {
                    zip = zip_open(file_path.c_str(), 0, 'r');
                    if (zip == nullptr) {
                        LOG_ERROR("failed to open zip '%s'", file_path.c_str());
                        failed = true;
                        return;
                    }
                } else if (!mmapped) {
                    file.open(std::filesystem::u8path(file_path), std::ios::binary);
                    if (!file.is_open()) {
                        LOG_ERROR("failed to open '%s'", file_path.c_str());
                        failed = true;
                        return;
                    }
                }

                std::vector<uint8_t> read_buffer;
                std::vector<uint8_t> convert_buffer;
                std::vector<uint8_t> zip_entry_buffer;
                std::vector<uint8_t> dequant_buffer;
                std::vector<uint8_t> scale_buffer;

                while (true) {
                    int64_t t0, t1;
                    size_t idx = tensor_idx.fetch_add(1);
                    if (idx >= tensors_to_process.size() || failed) {
                        break;
                    }

                    const TensorStorage& tensor_storage = *tensors_to_process[idx];
                    ggml_tensor* dst_tensor             = nullptr;

                    t0 = ggml_time_ms();

                    if (!on_new_tensor_cb(tensor_storage, &dst_tensor)) {
                        LOG_WARN("process tensor failed: '%s'", tensor_storage.name.c_str());
                        failed = true;
                        break;
                    }

                    if (dst_tensor == nullptr) {
                        t1 = ggml_time_ms();
                        read_time_ms.fetch_add(t1 - t0);
                        continue;
                    }

                    if (dst_tensor->data == nullptr) {
                        LOG_ERROR("process tensor data failed: '%s'", tensor_storage.name.c_str());
                        failed = true;
                        break;
                    }

                    if (file_has_mmap_buffer(fdata, dst_tensor->buffer)) {
                        continue;
                    }

                    size_t nbytes_to_read = tensor_storage.nbytes_to_read();

                    auto read_data_at = [&](char* buf, size_t n, uint64_t offset) -> bool {
                        if (zip != nullptr) {
                            if (zip_entry_openbyindex(zip, tensor_storage.index_in_zip) != 0) {
                                LOG_ERROR("failed to open zip entry for tensor '%s'", tensor_storage.name.c_str());
                                return false;
                            }
                            size_t entry_size = zip_entry_size(zip);
                            if (offset > entry_size) {
                                LOG_ERROR("tensor '%s' exceeds its zip storage entry", tensor_storage.name.c_str());
                                zip_entry_close(zip);
                                return false;
                            }
                            size_t tensor_offset = static_cast<size_t>(offset);
                            if (n > entry_size - tensor_offset) {
                                LOG_ERROR("tensor '%s' exceeds its zip storage entry", tensor_storage.name.c_str());
                                zip_entry_close(zip);
                                return false;
                            }

                            if (entry_size != n || offset != 0) {
                                int64_t t_memcpy_start;
                                zip_entry_buffer.resize(entry_size);
                                auto bytes_read = zip_entry_noallocread(zip, (void*)zip_entry_buffer.data(), entry_size);
                                if (bytes_read < 0 || static_cast<size_t>(bytes_read) != entry_size) {
                                    LOG_ERROR("failed to read zip entry for tensor '%s'", tensor_storage.name.c_str());
                                    zip_entry_close(zip);
                                    return false;
                                }
                                t_memcpy_start = ggml_time_ms();
                                memcpy((void*)buf, (void*)(zip_entry_buffer.data() + tensor_offset), n);
                                memcpy_time_ms.fetch_add(ggml_time_ms() - t_memcpy_start);
                            } else {
                                auto bytes_read = zip_entry_noallocread(zip, (void*)buf, n);
                                if (bytes_read < 0 || static_cast<size_t>(bytes_read) != n) {
                                    LOG_ERROR("failed to read zip entry for tensor '%s'", tensor_storage.name.c_str());
                                    zip_entry_close(zip);
                                    return false;
                                }
                            }
                            zip_entry_close(zip);
                        } else if (mmapped) {
                            if (!mmapped->copy_data(buf, n, offset)) {
                                LOG_ERROR("read tensor data failed: '%s'", file_path.c_str());
                                return false;
                            }
                        } else {
                            file.seekg(offset);
                            file.read(buf, n);
                            if (!file) {
                                LOG_ERROR("read tensor data failed: '%s'", file_path.c_str());
                                return false;
                            }
                        }
                        return true;
                    };
                    auto read_data = [&](char* buf, size_t n) -> bool {
                        return read_data_at(buf, n, tensor_storage.offset);
                    };

                    char* read_buf      = nullptr;
                    char* target_buf    = nullptr;
                    char* convert_buf   = nullptr;
                    const bool host     = dst_tensor->buffer == nullptr || ggml_backend_buffer_is_host(dst_tensor->buffer);
                    const bool in_place = host && model_io::can_convert_bf16_in_place(tensor_storage, dst_tensor->type);
                    if (host) {
                        if (tensor_storage.type == dst_tensor->type || in_place) {
                            GGML_ASSERT(ggml_nbytes(dst_tensor) == tensor_storage.nbytes());
                            if (tensor_storage.is_f64 || tensor_storage.is_i64 || tensor_storage.kcpp_ext) {
                                read_buffer.resize(tensor_storage.nbytes_to_read());
                                read_buf = (char*)read_buffer.data();
                            } else {
                                read_buf = (char*)dst_tensor->data;
                            }
                            target_buf = (char*)dst_tensor->data;
                        } else {
                            read_buffer.resize(std::max(tensor_storage.nbytes(), tensor_storage.nbytes_to_read()));
                            read_buf    = (char*)read_buffer.data();
                            target_buf  = read_buf;
                            convert_buf = (char*)dst_tensor->data;
                            if (tensor_storage.kcpp_ext) {
                                dequant_buffer.resize(tensor_storage.nbytes());
                                target_buf = (char*)dequant_buffer.data();
                            }
                        }
                    } else {
                        read_buffer.resize(std::max(tensor_storage.nbytes(), tensor_storage.nbytes_to_read()));
                        read_buf   = (char*)read_buffer.data();
                        target_buf = read_buf;
                        if (tensor_storage.kcpp_ext) {
                            dequant_buffer.resize(tensor_storage.nbytes());
                            target_buf = (char*)dequant_buffer.data();
                        }

                        if (tensor_storage.type != dst_tensor->type) {
                            convert_buffer.resize(ggml_nbytes(dst_tensor));
                            convert_buf = (char*)convert_buffer.data();
                        }
                    }

                    t0 = ggml_time_ms();
                    if (!read_data(read_buf, nbytes_to_read)) {
                        failed = true;
                        break;
                    }
                    t1 = ggml_time_ms();
                    read_time_ms.fetch_add(t1 - t0);

                    t0 = ggml_time_ms();
                    if (tensor_storage.kcpp_ext) {
                        uint64_t scale_nbytes = 0;
                        if (!kcpp_safetensors_quant::load_i8_tensorwise_to_f16(tensor_storage,
                                                                                read_buf,
                                                                                target_buf,
                                                                                scale_buffer,
                                                                                read_data_at,
                                                                                failed,
                                                                                scale_nbytes)) {
                            LOG_ERROR("int8 tensorwise dequantization failed: '%s'", tensor_storage.name.c_str());
                            failed = true;
                            return;
                        }
                        bytes_processed.fetch_add(scale_nbytes);
                    } else //kcpp
                    if (tensor_storage.is_f64) {
                        f64_to_f32_vec((double*)read_buf, (float*)target_buf, tensor_storage.nelements());
                    } else if (tensor_storage.is_i64) {
                        i64_to_i32_vec((int64_t*)read_buf, (int32_t*)target_buf, tensor_storage.nelements());
#ifdef SD_USE_UPSTREAM_GGML
                    } else if (tensor_storage.is_f8_e4m3) {
                        f8_e4m3_to_f16_vec((uint8_t*)read_buf, (uint16_t*)target_buf, tensor_storage.nelements());
                    } else if (tensor_storage.is_f8_e5m2) {
                        f8_e5m2_to_f16_vec((uint8_t*)read_buf, (uint16_t*)target_buf, tensor_storage.nelements());
#endif
                    }
                    if (in_place) {
                        model_io::convert_bf16_to_f16_in_place(target_buf, tensor_storage.nelements());
                    } else if (tensor_storage.type != dst_tensor->type) {
                        if (convert_buf == nullptr) {
                            LOG_ERROR("read tensor data failed: too less memory for conversion");
                            failed = true;
                            return;
                        }
                        std::string processed_name = convert_tensor_name(tensor_storage.name, imatrix_version);
                        std::vector<float> imatrix = get_imatrix_collector().get_values(processed_name);
                        try {
                            convert_tensor((void*)target_buf,
                                           tensor_storage.type,
                                           convert_buf,
                                           dst_tensor->type,
                                           tensor_storage.nelements() / tensor_storage.ne[0],
                                           tensor_storage.ne[0],
                                           std::move(imatrix));
                        } catch (const std::exception& e) {
                            LOG_ERROR("failed to convert tensor '%s': %s", tensor_storage.name.c_str(), e.what());
                            failed = true;
                            break;
                        }
                    } else {
                        convert_buf = target_buf;
                    }
                    t1 = ggml_time_ms();
                    convert_time_ms.fetch_add(t1 - t0);

                    if (!host) {
                        t0 = ggml_time_ms();

                        std::lock_guard<std::mutex> lock(backend_tensor_set_mutex);
                        ggml_backend_tensor_set(dst_tensor, convert_buf, 0, ggml_nbytes(dst_tensor));
                        if (transfer_stats)
                            transfer_stats->upload_bytes.fetch_add(ggml_nbytes(dst_tensor), std::memory_order_relaxed);

                        t1 = ggml_time_ms();
                        copy_to_backend_time_ms.fetch_add(t1 - t0);
                    }

                    bytes_processed.fetch_add((uint64_t)nbytes_to_read);
                }
                if (zip != nullptr) {
                    zip_close(zip);
                }
            });
        }

        while (log_progress) {
            size_t current_idx = tensor_idx.load();
            if (current_idx >= tensors_to_process.size() || failed) {
                break;
            }
            size_t curr_num       = total_tensors_processed + current_idx;
            float elapsed_seconds = (ggml_time_ms() - t_start) / 1000.0f;
            pretty_bytes_progress(static_cast<int>(curr_num),
                                  static_cast<int>(total_tensors_to_process),
                                  bytes_processed.load(),
                                  elapsed_seconds);
            std::this_thread::sleep_for(std::chrono::milliseconds(total_tensors_to_process <= 4 ? 10 : 200));
        }

        for (auto& w : workers) {
            w.join();
        }

        if (failed) {
            success = false;
            break;
        }
        total_tensors_processed += tensors_to_process.size();
        if (log_progress && total_tensors_to_process > 0) {
            pretty_bytes_progress(static_cast<int>(total_tensors_processed),
                                  static_cast<int>(total_tensors_to_process),
                                  bytes_processed.load(),
                                  (ggml_time_ms() - t_start) / 1000.0f);
        }
        if (log_progress && !compact_logs && total_tensors_processed < total_tensors_to_process && total_tensors_to_process > 0) {
            sd::console_progress_newline();
        }
    }

    int64_t end_time = ggml_time_ms();
    if (transfer_stats)
        transfer_stats->file_bytes.fetch_add(bytes_processed.load(), std::memory_order_relaxed);
    if (log_progress) {
        log_printf(log_level, __FILE__, __LINE__,
                   "loading tensors completed, taking %.2fs (read: %.2fs, memcpy: %.2fs, convert: %.2fs, copy_to_backend: %.2fs)",
                   (end_time - start_time) / 1000.f,
                   (read_time_ms.load() / (float)last_n_threads) / 1000.f,
                   (memcpy_time_ms.load() / (float)last_n_threads) / 1000.f,
                   (convert_time_ms.load() / (float)last_n_threads) / 1000.f,
                   (copy_to_backend_time_ms.load() / (float)last_n_threads) / 1000.f);
    }
    return success && validate_sources(target_tensor_names);
}

bool ModelLoader::load_tensor(const TensorStorage& tensor_storage, ggml_tensor* dst_tensor) {
    if (dst_tensor == nullptr || dst_tensor->data == nullptr) {
        LOG_ERROR("load tensor failed: null destination for '%s'", tensor_storage.name.c_str());
        return false;
    }

    bool loaded = false;
    std::set<std::string> target_tensor_names{tensor_storage.name};
    auto on_new_tensor_cb = [&](const TensorStorage& current_tensor_storage, ggml_tensor** out_tensor) -> bool {
        *out_tensor = nullptr;
        if (current_tensor_storage.name != tensor_storage.name) {
            return true;
        }

        if (current_tensor_storage.file_id != tensor_storage.file_id ||
            current_tensor_storage.file_revision != tensor_storage.file_revision ||
            current_tensor_storage.file_index != tensor_storage.file_index ||
            current_tensor_storage.offset != tensor_storage.offset ||
            current_tensor_storage.index_in_zip != tensor_storage.index_in_zip) {
            LOG_ERROR("load tensor failed: storage mismatch for '%s'", tensor_storage.name.c_str());
            return false;
        }

        if (current_tensor_storage.n_dims != tensor_storage.n_dims ||
            current_tensor_storage.nelements() != tensor_storage.nelements()) {
            LOG_ERROR("load tensor failed: metadata changed for '%s'", tensor_storage.name.c_str());
            return false;
        }

        for (int i = 0; i < current_tensor_storage.n_dims; i++) {
            if (current_tensor_storage.ne[i] != dst_tensor->ne[i]) {
                LOG_ERROR("load tensor failed: shape mismatch for '%s'", tensor_storage.name.c_str());
                return false;
            }
        }

        *out_tensor = dst_tensor;
        loaded      = true;
        return true;
    };

    if (!load_tensors(on_new_tensor_cb, false, &target_tensor_names, false)) {
        LOG_ERROR("load tensor failed: '%s'", tensor_storage.name.c_str());
        return false;
    }

    if (!loaded) {
        LOG_ERROR("load tensor failed: tensor '%s' not found", tensor_storage.name.c_str());
        return false;
    }

    return true;
}

bool ModelLoader::load_float_tensor(const std::string& name,
                                    std::vector<float>& data,
                                    int n_threads,
                                    bool use_mmap) {
    data.clear();

    auto tensor_storage_it = tensor_storage_map.find(name);
    if (tensor_storage_it == tensor_storage_map.end()) {
        return false;
    }

    const TensorStorage& tensor_storage = tensor_storage_it->second;
    int64_t n_elements                  = tensor_storage.nelements();
    if (n_elements <= 0) {
        LOG_ERROR("tensor '%s' has invalid element count: %" PRId64, name.c_str(), n_elements);
        return false;
    }
    if (tensor_storage.n_dims <= 0 || tensor_storage.n_dims > GGML_MAX_DIMS) {
        LOG_ERROR("tensor '%s' has unsupported dims: %d", name.c_str(), tensor_storage.n_dims);
        return false;
    }

    std::vector<float> loaded_data(static_cast<size_t>(n_elements));
    ggml_init_params params;
    params.mem_size   = ggml_tensor_overhead();
    params.mem_buffer = nullptr;
    params.no_alloc   = true;

    ggml_context* ctx = ggml_init(params);
    if (ctx == nullptr) {
        LOG_ERROR("failed to create context for tensor '%s'", name.c_str());
        return false;
    }

    ggml_tensor* tensor = ggml_new_tensor(ctx, GGML_TYPE_F32, tensor_storage.n_dims, tensor_storage.ne);
    ggml_set_name(tensor, name.c_str());
    tensor->data = loaded_data.data();

    bool loaded           = false;
    auto on_new_tensor_cb = [&](const TensorStorage& current_tensor_storage, ggml_tensor** dst_tensor) -> bool {
        *dst_tensor = nullptr;
        if (current_tensor_storage.name != name) {
            return true;
        }
        if (current_tensor_storage.nelements() != n_elements) {
            LOG_ERROR("tensor '%s' element count changed during load", name.c_str());
            return false;
        }
        *dst_tensor = tensor;
        loaded      = true;
        return true;
    };

    std::set<std::string> target_tensor_names{name};
    if (n_threads > 0) {
        set_n_threads(n_threads);
    }
    bool success = load_tensors(on_new_tensor_cb, use_mmap, &target_tensor_names);
    ggml_free(ctx);

    if (!success || !loaded) {
        data.clear();
        return false;
    }

    data = std::move(loaded_data);
    return true;
}

bool ModelLoader::load_tensors(std::map<std::string, ggml_tensor*>& tensors,
                               std::set<std::string> ignore_tensors,
                               bool enable_mmap) {
    std::set<std::string> tensor_names_in_file;
    std::mutex tensor_names_mutex;
    auto on_new_tensor_cb = [&](const TensorStorage& tensor_storage, ggml_tensor** dst_tensor) -> bool {
        const std::string& name = tensor_storage.name;
        // LOG_VERBOSE("%s", tensor_storage.to_string().c_str());
        {
            std::lock_guard<std::mutex> lock(tensor_names_mutex);
            tensor_names_in_file.insert(name);
        }

        ggml_tensor* real;
        if (tensors.find(name) != tensors.end()) {
            real = tensors[name];
        } else {
            for (auto& ignore_tensor : ignore_tensors) {
                if (starts_with(name, ignore_tensor)) {
                    return true;
                }
            }
            LOG_INFO("unknown tensor '%s' in model file", tensor_storage.to_string().c_str());
            return true;
        }

        if (
            real->ne[0] != tensor_storage.ne[0] ||
            real->ne[1] != tensor_storage.ne[1] ||
            real->ne[2] != tensor_storage.ne[2] ||
            real->ne[3] != tensor_storage.ne[3]) {
            LOG_ERROR(
                "tensor '%s' has wrong shape in model file: "
                "got [%d, %d, %d, %d], expected [%d, %d, %d, %d]",
                name.c_str(),
                (int)tensor_storage.ne[0], (int)tensor_storage.ne[1], (int)tensor_storage.ne[2], (int)tensor_storage.ne[3],
                (int)real->ne[0], (int)real->ne[1], (int)real->ne[2], (int)real->ne[3]);
            return false;
        }

        *dst_tensor = real;

        return true;
    };

    bool success = load_tensors(on_new_tensor_cb, enable_mmap);
    if (!success) {
        LOG_ERROR("load tensors from file failed");
        return false;
    }

    bool some_tensor_not_init = false;

    for (auto pair : tensors) {
        if (pair.first.find("cond_stage_model.transformer.text_model.encoder.layers.23") != std::string::npos) {
            continue;
        }

        if (pair.first.find("alphas_cumprod") != std::string::npos) {
            continue;
        }

        if (tensor_names_in_file.find(pair.first) == tensor_names_in_file.end()) {
            LOG_ERROR("tensor '%s' not in model file", pair.first.c_str());
            some_tensor_not_init = true;
        }
    }

    if (some_tensor_not_init) {
        return false;
    }
    return true;
}

bool ModelLoader::tensor_should_be_converted(const TensorStorage& tensor_storage, ggml_type type) const {
    const std::string& name = tensor_storage.name;
    if (tensor_storage.is_int8_tensorwise || tensor_storage.w4_convrot_kind != 0 ||
        ends_with(name, ".weight_codebook") || ends_with(name, ".weight_s_channel") || ends_with(name, ".weight_s_rel")) {
        return false;
    }
    if (type != GGML_TYPE_COUNT) {
        if (ggml_is_quantized(type) && tensor_storage.ne[0] % ggml_blck_size(type) != 0) {
            // Pass, do not convert
        } else if (ggml_is_quantized(type) && tensor_storage.nelements() == tensor_storage.ne[0]) {
            // Pass, do not convert. Single-row weights such as norm scales save almost no space when
            // quantized, and each value scales a whole channel, so rounding errors do not average out.
            // Checked by element count because GGUF loading drops trailing singleton dimensions.
        } else if (ends_with(name, ".bias")) {
            // Pass, do not convert
        } else if (ends_with(name, ".scale")) {
            // Pass, do not convert
        } else if (ends_with(name, ".weight_scale")) {
            // Pass, do not convert
        } else if (contains(name, "img_in.") ||
                   contains(name, "txt_in.") ||
                   contains(name, "time_in.") ||
                   contains(name, "vector_in.") ||
                   contains(name, "guidance_in.") ||
                   contains(name, "final_layer.")) {
            // Pass, do not convert. For FLUX
        } else if (contains(name, "x_embedder.") ||
                   contains(name, "t_embedder.") ||
                   contains(name, "y_embedder.") ||
                   contains(name, "pos_embed") ||
                   contains(name, "context_embedder.")) {
            // Pass, do not convert. For MMDiT
        } else if (contains(name, "time_embed.") || contains(name, "label_emb.")) {
            // Pass, do not convert. For Unet
        } else if (contains(name, "embedding")) {
            // Pass, do not convert embedding
        } else if (contains(name, "scale_shift_table")) {
            // Pass, do not convert. adaLN modulation tables (PixArt, LTXV) are sliced
            // element-wise, which is invalid on quantized block layouts.
        } else if (ends_with(name, "_pad_token")) {
            // Pass, do not convert. LLaDA-Image stores its pad tokens far outside the f16
            // range, so any format with an f16 scale or payload turns them into inf.
        } else {
            return true;
        }
    }
    return false;
}

int64_t ModelLoader::get_params_mem_size(ggml_backend_t backend, ggml_type type) const {
    size_t alignment = 128;
    if (backend != nullptr) {
        alignment = ggml_backend_get_alignment(backend);
    }
    int64_t mem_size = 0;
    std::vector<TensorStorage> processed_tensor_storages;
    for (auto [name, tensor_storage] : tensor_storage_map) {
        if (tensor_should_be_converted(tensor_storage, type)) {
            tensor_storage.type = type;
        }
        mem_size += tensor_storage.nbytes() + alignment;
    }

    return mem_size;
}

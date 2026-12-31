#ifndef SD_CONFIG_H
#define SD_CONFIG_H

#include "core/media.h"

#include "core/option_types.h"
#include "stable-diffusion.h"

namespace sd {
    struct TilingConfig {
        bool enabled;
        bool temporal_tiling;
        // Spatial tile dimensions in image pixels for both encode and decode; 0 uses 256.
        int tile_size_w;
        int tile_size_h;
        float target_overlap;
        // Positive values override tile_size: <= 1 is a dimension fraction, > 1 a target tile count.
        float rel_size_w;
        float rel_size_h;
        const char* extra_tiling_args;
    };

    struct GuidanceConfig {
        float txt_cfg;
        float img_cfg;
        float distilled_guidance;
    };

    struct SampleConfig {
        sd::GuidanceConfig guidance;
        enum scheduler_t scheduler;
        enum sample_method_t sample_method;
        int sample_steps;
        float eta;
        float* custom_sigmas;
        int custom_sigmas_count;
        float flow_shift;
        const char* extra_sample_args;

        SampleConfig();
    };

    struct CacheConfig {
        enum sd_cache_mode_t mode;
        float reuse_threshold;
        float start_percent;
        float end_percent;
        float error_decay_rate;
        bool use_relative_threshold;
        bool reset_error_on_compute;
        int Fn_compute_blocks;
        int Bn_compute_blocks;
        float residual_diff_threshold;
        int max_warmup_steps;
        int max_cached_steps;
        int max_continuous_cached_steps;
        int taylorseer_n_derivatives;
        int taylorseer_skip_interval;
        const char* scm_mask;
        bool scm_policy_dynamic;
        float spectrum_w;
        int spectrum_m;
        float spectrum_lam;
        int spectrum_window_size;
        float spectrum_flex_window;
        int spectrum_warmup_steps;
        float spectrum_stop_percent;

        CacheConfig();
    };

    struct ContextConfig {
        const char* model_path{};
        const char* clip_l_path{};
        const char* clip_g_path{};
        const char* clip_vision_path{};
        const char* t5xxl_path{};
        const char* llm_path{};
        const char* llm_vision_path{};
        const char* diffusion_model_path{};
        const char* high_noise_diffusion_model_path{};
        const char* uncond_diffusion_model_path{};
        const char* embeddings_connectors_path{};
        const char* vae_path{};
        const char* audio_vae_path{};
        const char* audio_encoder_path{};
        const char* taesd_path{};
        const char* control_net_path{};
        const sd_embedding_t* embeddings{};
        uint32_t embedding_count{};
        const char* tensor_type_rules{};
        int n_threads{};
        enum sd_type_t wtype {};
        enum rng_type_t rng_type {};
        enum rng_type_t sampler_rng_type {};
        enum prediction_t prediction {};
        enum lora_apply_mode_t lora_apply_mode {};
        bool enable_mmap{};
        bool flash_attn{};
        bool diffusion_flash_attn{};
        bool tae_preview_only{};
        bool diffusion_conv_direct{};
        bool vae_conv_direct{};
        bool force_sdxl_vae_conv_scale{};
        enum sd_vae_format_t vae_format {};
        const char* max_vram{};  // Optional per-device GiB budget for managed weights and runner buffers; 0 uses live free VRAM without an explicit budget
        const char* max_ram{};
        bool disable_prefetch{};  // Disable asynchronous weight prefetch
        bool eager_load{};        // Read params at model-load time into free residency capacity instead of on first use
        bool run_once{};          // Release each model after its last use in a generation run; read at context creation
        const char* backend{};
        const char* params_backend{};
        const char* split_mode{};  // weight distribution for multi-device modules: layer (default) or row, or per-module assignments e.g. "diffusion=row"
        bool auto_fit{};
        bool dry_run{};
        const char* rpc_servers{};
        const char* model_args{};
        enum sd_segmented_compute_t segmented_compute {};  // auto: memory-based selection; on: force segmented execution when supported; off: monolithic execution
        bool batched_cfg{};                                // Run the conditional and unconditional CFG branches in one batched UNet forward when supported
        float linear_scale{};                              // Override linear input scaling; 0 keeps the model default
        float attn_scale{};                                // Override flash-attention K/V scaling; 0 keeps the model default
        const char* tokenizer{};                           // tokenizer.json path or main=FILE,clip-l=FILE,clip-g=FILE assignments; required for PiD and Lens
        bool sage_attn{};
        const char* linear_type{};
        int conditioning_cache_size{};   // Maximum cached conditioning entries per context; 0 disables caching (default: 4)
        const char* flash_attn_mode{};   // on/off/auto or module assignments (e.g. "auto,te=off"); NULL/empty honors legacy flags.
        const char* attn_type{};         // auto/flash/sage/sage1/sage2/sage2++/sage3/int8/sol/spark/off or module assignments (e.g. "auto,diffusion=sol"); when set, flash_attn_mode, flash_attn, diffusion_flash_attn and sage_attn are ignored.
        const char* conv_direct_mode{};  // on/off/auto or diffusion/vae/controlnet assignments; NULL/empty honors legacy flags.

        ContextConfig();
    };

    struct HiresConfig {
        bool enabled         = false;
        const char* upscaler = "latent";
        const char* model_path{};
        float scale = 2.f;
        int target_width{};
        int target_height{};
        int steps{};
        float denoising_strength = 0.7f;
        int upscale_tile_size    = 128;
        float* custom_sigmas{};
        int custom_sigmas_count{};
    };

    struct ImageConfig {
        const sd_lora_t* loras{};
        uint32_t lora_count{};
        const char* prompt{};
        const char* negative_prompt{};
        int clip_skip{};
        sd::Image init_image{};
        sd::Image* ref_images{};
        int ref_images_count{};
        sd::Image mask_image{};
        int width{};
        int height{};
        sd::SampleConfig sample_params{};
        float strength{};
        int64_t seed{};
        int batch_count{};
        sd::Image control_image{};
        float control_strength{};
        sd::TilingConfig vae_tiling_params{};
        sd::CacheConfig cache{};
        HiresConfig hires{};
        int qwen_image_layers{};
        bool circular_x{};
        bool circular_y{};
        enum sd_control_type_t control_type {};

        ImageConfig();
    };

    struct VideoConfig {
        const sd_lora_t* loras{};
        uint32_t lora_count{};
        const char* prompt{};
        const char* negative_prompt{};
        int clip_skip{};
        sd::Image init_image{};
        sd::Image end_image{};
        sd::Image* ref_images{};
        int ref_images_count{};
        sd::ReferenceVideo* ref_videos{};
        int ref_videos_count{};
        sd::Audio* ref_audios{};
        int ref_audios_count{};
        sd::Image* control_frames{};
        int control_frames_size{};
        int width{};
        int height{};
        sd::SampleConfig sample_params{};
        float moe_boundary{};
        int high_noise_steps = -1;
        float strength{};
        int64_t seed{};
        int video_frames{};
        int fps{};
        float vace_strength{};
        sd::TilingConfig vae_tiling_params{};
        sd::CacheConfig cache{};
        HiresConfig hires{};
        bool circular_x{};
        bool circular_y{};

        VideoConfig();
    };

    struct PostprocessConfig {
        sd::Image image{};
        bool conv_direct = false;
        int tile_size    = 128;
        int repeats      = 1;
    };

    struct OptConfig {
        ContextConfig context;
        ImageConfig image;
        VideoConfig video;
        PostprocessConfig post;
    };

}  // namespace sd

#endif  // SD_CONFIG_H

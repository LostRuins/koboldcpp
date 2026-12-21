#include "model_adapter.h"
#include "otherarch/utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <cstdio>
#include <regex>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <cstring>
#include <mutex>
#include <cinttypes>
#include <filesystem>
#include <memory>

#include "engine/framework/io/json.h"
#include "engine/models/yue2/session.h"
#include "engine/models/ace_music/loader.h"
#include "engine/models/ace_step/loader.h"

#include "./request.cpp"
#include "./ace-qwen3.cpp"
#include "./dit-vae.cpp"

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

static int musicdebugmode = 0;
static bool music_is_quiet = false;
static bool musicgen_llm_loaded = false;
static bool musicgen_diffusion_loaded = false;
static std::string musicvulkandeviceenv;
static bool is_audiocpp_yue2 = false;
static bool is_ace_music = false;
static bool is_audiocpp_ace_step = false;

struct AudioCppMusicState {
    std::unique_ptr<engine::runtime::ILoadedVoiceModel> model;
    std::unique_ptr<engine::runtime::IVoiceTaskSession> session;

    void reset() {
        session.reset();
        model.reset();
    }
};

static AudioCppMusicState & audiocpp_music_state()
{
    // PreparedGraph destruction synchronizes the GPU. Release on reload, but
    // leave the final state to the OS since CUDA may shut down before DLL teardown.
    static auto * const state = new AudioCppMusicState;
    return *state;
}

static std::string music_output_json_str = "";
static std::string b64_music_output = "";

using music_clock = std::chrono::steady_clock;

static double music_elapsed_seconds(const music_clock::time_point & start)
{
    return std::chrono::duration<double>(music_clock::now() - start).count();
}

bool musictype_load_model(const music_load_model_inputs inputs)
{
    music_is_quiet = inputs.quiet;

    std::string musicllm_filename = inputs.musicllm_filename;
    std::string musicembedding_filename = inputs.musicembedding_filename;
    std::string musicdiffusion_filename = inputs.musicdiffusion_filename;
    std::string musicvae_filename = inputs.musicvae_filename;
    bool lowvram = inputs.lowvram;
    is_audiocpp_yue2 = false;
    is_ace_music = false;
    is_audiocpp_ace_step = false;
    auto & music = audiocpp_music_state();
    music.reset();
    musicgen_llm_loaded = false;
    musicgen_diffusion_loaded = false;

    const bool standalone = !musicllm_filename.empty() && musicvae_filename.empty() &&
        musicembedding_filename.empty() && musicdiffusion_filename.empty();
    const std::string family = standalone ? gguf_get_string(musicllm_filename, "audiocpp.model_spec.family") : "";
    if (family == "ace_music" || family == "ace_step") {
        try {
            engine::runtime::ModelLoadRequest request;
            request.model_path = std::filesystem::u8path(musicllm_filename);
            request.family_hint = family;
            auto loader = family == "ace_step" ? engine::models::ace_step::make_ace_step_loader()
                                                : engine::models::ace_music::make_ace_music_loader();
            auto model = loader->load(request);
            engine::runtime::SessionOptions options;
            options.backend.type = engine::core::BackendType::BestAvailable;
            options.backend.device = std::max(0, inputs.kcpp_main_gpu);
            options.backend.threads = 4;
            if (lowvram) options.options["mem_saver"] = "true";
            auto session = model->create_task_session(
                {engine::runtime::VoiceTaskKind::AudioGeneration, engine::runtime::RunMode::Offline}, options);
            session->prepare({});
            music.model = std::move(model);
            music.session = std::move(session);
            is_ace_music = family == "ace_music";
            is_audiocpp_ace_step = family == "ace_step";
            printf("\nAudio.cpp %s loaded.\n", is_ace_music ? "ACE Music V1 Flash" : "ACE-Step 1.5");
            return true;
        } catch (const std::exception & error) {
            printf("\nAudio.cpp %s load error: %s\n", family.c_str(), error.what());
            return false;
        }
    }

    // A two-file LLM+VAE configuration is YuE2. ACE-Step continues to use its
    // LLM plus embedding, diffusion, and VAE configuration below.
    const bool is_yue2_configuration =
        !musicllm_filename.empty() && !musicvae_filename.empty() &&
        musicembedding_filename.empty() && musicdiffusion_filename.empty();
    if (is_yue2_configuration) {
        auto loader = engine::models::yue2::make_yue2_loader();
        engine::runtime::ModelLoadRequest request;
        request.model_path = musicllm_filename;
        request.family_hint = "yue2";
        const auto tokenizer_path = std::filesystem::absolute(
            std::filesystem::u8path(inputs.executable_path != nullptr ? inputs.executable_path : "") /
            "embd_res" / "yue2_qwen_tiktoken.embd");
        request.options["yue2.tiktoken"] = tokenizer_path.u8string();
        try {
            printf("\nLoading Audio.cpp YuE2 Model: %s\n", musicllm_filename.c_str());
            printf("Loading Audio.cpp YuE2 VAE: %s\n", musicvae_filename.c_str());
            music.model = loader->load(request);
            engine::runtime::SessionOptions options;
            options.backend.type = engine::core::BackendType::BestAvailable;
            options.backend.device = std::max(0, inputs.kcpp_main_gpu);
            options.backend.threads = 4;
            options.options["yue2.model_gguf"] = std::filesystem::absolute(
                std::filesystem::u8path(musicllm_filename)).u8string();
            options.options["yue2.vae_gguf"] = std::filesystem::absolute(
                std::filesystem::u8path(musicvae_filename)).u8string();
            music.session = music.model->create_task_session(
                {engine::runtime::VoiceTaskKind::AudioGeneration, engine::runtime::RunMode::Offline},
                options);
            music.session->prepare({});
            is_audiocpp_yue2 = true;
            printf("\nAudio.cpp YuE2 Load Complete.\n");
            return true;
        } catch (const std::exception & error) {
            printf("\nAudio.cpp YuE2 Load Error: %s\n", error.what());
            music.reset();
            return false;
        }
    }

    if(lowvram)
    {
        printf("\nMusicGen LowVRAM mode, will swap models at runtime");
    }
    printf("\nLoading Music Gen LLM Model: %s\nLoading Music Gen Embed Model: %s\nLoading Music Gen Diffusion Model: %s\nLoading Music Gen VAE Model: %s\n",
    musicllm_filename.c_str(),musicembedding_filename.c_str(),musicdiffusion_filename.c_str(),musicvae_filename.c_str());
    musicdebugmode = inputs.debugmode;
    bool ok = false;
    if(musicllm_filename!="")
    {
        ok = load_acestep_lm(musicllm_filename,lowvram,musicdebugmode);
        if (!ok) {
            printf("\nFailed to load Music Gen LM Model!\n");
            return false;
        }
        if(lowvram)
        {
            unload_acestep_lm();
        }
        musicgen_llm_loaded = ok;
    }

    if(musicdiffusion_filename!="" && musicembedding_filename!="" && musicvae_filename!="")
    {
        ok = load_acestep_dit(musicembedding_filename,musicdiffusion_filename,lowvram);
        if (!ok) {
            printf("\nFailed to load Music Gen Diffusion, Embed or VAE Model!\n");
            return false;
        }
        if(lowvram)
        {
            unload_acestep_dit_core();
            unload_acestep_dit_others();
        }
        load_acestep_vae_enc(musicvae_filename,lowvram);
        if(lowvram)
        {
            unload_acestep_vae_enc();
        }
        load_acestep_vae_dec(musicvae_filename,lowvram);
        if(lowvram)
        {
            unload_acestep_vae_dec();
        }
        musicgen_diffusion_loaded = ok;
    }

    if(ok)
    {
        printf("\nMusic Gen Load Complete.\n");
    }
    return ok;
}

static std::string audiocpp_artifact_text(const engine::runtime::VoiceArtifact & artifact)
{
    return std::string(
        reinterpret_cast<const char *>(artifact.payload.data()),
        artifact.payload.size());
}

static music_generation_outputs musictype_generate_audiocpp(const music_generation_inputs inputs)
{
    music_generation_outputs output;
    auto * offline = dynamic_cast<engine::runtime::IOfflineVoiceTaskSession *>(audiocpp_music_state().session.get());
    if (offline == nullptr) {
        printf("\nWarning: Audio.cpp music is not initialized.\n");
        output.status = 0;
        output.music_output_json = "";
        output.data = "";
        return output;
    }

    const auto start_time = music_clock::now();
    try {
        const std::string input_json = inputs.input_json != nullptr && inputs.input_json[0] != '\0'
            ? inputs.input_json : "{}";
        const auto root = engine::io::json::parse(input_json);
        engine::io::json::Value::Object continuation = root.as_object();

        engine::runtime::TaskRequest request;
        engine::runtime::TaskResult result;
        if (is_audiocpp_ace_step) {
            // Only forward music parameters. Audio.cpp also accepts server-local file paths.
            const auto * caption = root.find("caption");
            if (!caption) caption = root.find("prompt");
            request.text_input = engine::runtime::Transcript{caption ? caption->as_string() : ""};
            auto & opts = request.options;
            for (const auto & [key, value] : root.as_object()) {
                std::string option = key;
                if (key == "duration") option = "duration_sec";
                if (key == "vocal_language") option = "language";
                if (key == "inference_steps" || key == "steps") option = "num_inference_steps";
                if (key == "lm_rep_pen") option = "lm_repetition_penalty";
                if (option != "lyrics" && option != "duration_sec" && option != "language" &&
                    option != "bpm" && option != "timesignature" && option != "keyscale" &&
                    option != "seed" && option != "audio_codes" && option != "num_inference_steps" &&
                    option != "lm_temperature" && option != "lm_top_k" && option != "lm_top_p" &&
                    option != "lm_cfg_scale" && option != "lm_repetition_penalty" &&
                    option != "guidance_scale" && option != "shift" && option != "audio_cover_strength") continue;
                if (value.is_string() && !value.as_string().empty()) opts[option] = value.as_string();
                else if (value.is_number()) opts[option] = engine::io::json::stringify_number(value.as_number());
            }
            if (!opts.count("seed") || opts.at("seed") == "-1")
                opts["seed"] = std::to_string(std::random_device{}());
            const bool cover = !inputs.is_planner_mode && inputs.music_reference_audio_data &&
                *inputs.music_reference_audio_data;
            if (cover && (!opts.count("audio_cover_strength") || std::stof(opts.at("audio_cover_strength")) > 0)) {
                std::string encoded = inputs.music_reference_audio_data;
                if (encoded.rfind("data:audio/", 0) == 0) {
                    const auto comma = encoded.find(',');
                    if (comma == std::string::npos) throw std::invalid_argument("Malformed ACE-Step audio URL");
                    encoded.erase(0, comma + 1);
                }
                auto bytes = kcpp_base64_decode(encoded);
                engine::runtime::AudioBuffer source{48000, 2, {}};
                int frames = 0;
                if (!kcpp_decode_audio_to_f32_stereo_48k(bytes.data(), bytes.size(), source.samples, frames) || frames <= 0)
                    throw std::invalid_argument("Could not decode ACE-Step source audio");
                if (frames > 420 * source.sample_rate)
                    throw std::invalid_argument("ACE-Step cover audio exceeds 420 seconds");
                request.audio_input = std::move(source);
                opts["route"] = "cover";
            }
            // Like acestep.cpp, generation consumes the supplied plan or runs DiT directly.
            opts["enable_thinking"] = inputs.is_planner_mode && inputs.gen_codes ? "true" : "false";
            if (inputs.is_planner_mode) {
                opts["stop_after"] = "plan";
                opts["use_cot_caption"] = inputs.rewrite_caption ? "true" : "false";
            } else {
                opts["use_cot_caption"] = opts["use_cot_metas"] = opts["use_cot_language"] = "false";
            }
            result = offline->run(request);
            if (inputs.is_planner_mode) {
                if (result.output_artifacts.empty()) throw std::runtime_error("ACE-Step returned no plan");
                const auto plan = engine::io::json::parse(audiocpp_artifact_text(result.output_artifacts.front()));
                for (const auto & [key, value] : plan.as_object()) {
                    if (key == "caption" && (!inputs.rewrite_caption || value.as_string().empty())) continue;
                    const auto name = key == "language" ? "vocal_language" : key == "duration_seconds" ? "duration" : key;
                    continuation[name] = value;
                }
                continuation["musicfamily"] = engine::io::json::Value::make_string("ace_step");
                continuation["seed"] = engine::io::json::Value::make_number(std::stoul(opts.at("seed")));
                music_output_json_str = engine::io::json::stringify(
                    engine::io::json::Value::make_object(std::move(continuation)));
                output.status = 1;
                output.music_output_json = music_output_json_str.c_str();
                output.data = "";
                return output;
            }
            music_output_json_str = input_json;
        } else if (is_ace_music) {
            request.options["stop_after"] = inputs.is_planner_mode ? "semantic" : "audio";
            request.options["duration_sec"] = "120"; // Match ACE-Step unless the request overrides it.
            if (const auto * plan = root.find("ace_music_plan"); plan && !inputs.is_planner_mode) {
                request.input_artifacts.push_back(engine::runtime::make_text_artifact(
                    engine::runtime::ArtifactKind::Custom, "ace_music_plan", engine::io::json::stringify(*plan)));
            }
            if (inputs.music_reference_audio_data && *inputs.music_reference_audio_data)
                throw std::invalid_argument("ACE Music does not accept reference audio");
            for (const auto & [key, value] : root.as_object()) {
                if (key == "caption" || key == "prompt") {
                    if (key == "caption" || !request.text_input)
                        request.text_input = engine::runtime::Transcript{value.as_string(), ""};
                    continue;
                }
                std::string option = key;
                if (key == "duration") option = "duration_sec";
                if (key == "steps" || key == "inference_steps") option = "num_inference_steps";
                if (key == "vocal_language") option = "language";
                if (option != "lyrics" && option != "duration_sec" && option != "num_inference_steps" &&
                    option != "language" && option != "generate_score" && option != "abc" && option != "seed" &&
                    option != "sampler_mode" && option != "loop_depth") continue;
                if (option != key && continuation.count(option)) continue;
                if (key == "steps" && continuation.count("inference_steps")) continue;
                if (value.is_number() && option == "seed" && value.as_number() == -1) {
                    request.options[option] = std::to_string(std::random_device{}());
                } else if (value.is_string()) request.options[option] = value.as_string();
                else if (value.is_number()) request.options[option] = engine::io::json::stringify_number(value.as_number());
                else if (value.is_bool()) request.options[option] = value.as_bool() ? "true" : "false";
            }
            result = offline->run(request);
            if (inputs.is_planner_mode) {
                if (result.output_artifacts.empty()) throw std::runtime_error("ACE Music returned no plan");
                continuation["ace_music_plan"] = engine::io::json::parse(
                    audiocpp_artifact_text(result.output_artifacts.front()));
                for (const auto & artifact : result.output_artifacts) {
                    if (artifact.id == "abc")
                        continuation["abc"] = engine::io::json::Value::make_string(audiocpp_artifact_text(artifact));
                }
                if (request.options.count("seed"))
                    continuation["seed"] = engine::io::json::Value::make_number(std::stoul(request.options.at("seed")));
                music_output_json_str = engine::io::json::stringify(
                    engine::io::json::Value::make_object(std::move(continuation)));
                output.status = 1;
                output.music_output_json = music_output_json_str.c_str();
                output.data = "";
                return output;
            }
            music_output_json_str = input_json;
        } else {
            std::string lyrics;
            for (const auto & [key, value] : root.as_object()) {
                std::string option_key = key == "caption" ? "style" : key;
                if (option_key == "lyrics") {
                    lyrics = value.as_string();
                    continue;
                }
                if (value.is_string()) {
                    request.options[option_key] = value.as_string();
                } else if (value.is_bool()) {
                    request.options[option_key] = value.as_bool() ? "true" : "false";
                } else if (value.is_number()) {
                    request.options[option_key] = engine::io::json::stringify_number(value.as_number());
                } else if (value.is_array()) {
                    request.options[option_key] = engine::io::json::stringify(value);
                }
            }
            if (!lyrics.empty()) {
                request.text_input = engine::runtime::Transcript{lyrics, ""};
            }

            // Match the existing music adapter's two-phase contract. Planner mode
            // returns a self-contained request containing score and semantic codes;
            // render mode consumes that request and runs through the VAE.
            request.options["stop_after"] = inputs.is_planner_mode ? "semantic" : "audio";
            request.options["export_semantic"] = "true";

            if (!music_is_quiet) {
                printf(inputs.is_planner_mode
                    ? "\nAudio.cpp YuE2 Generating Plan and Semantic Codes...\n"
                    : "\nAudio.cpp YuE2 Generating Audio...\n");
            }
            result = offline->run(request);

            continuation["stop_after"] = engine::io::json::Value::make_string("audio");
            continuation["export_semantic"] = engine::io::json::Value::make_bool(true);
            if (continuation.find("style") == continuation.end()) {
                const auto caption = continuation.find("caption");
                if (caption != continuation.end()) {
                    continuation["style"] = caption->second;
                }
            }
            for (const auto & artifact : result.output_artifacts) {
                const auto text = audiocpp_artifact_text(artifact);
                if (artifact.id == "score") {
                    continuation["abc"] = engine::io::json::Value::make_string(text);
                } else if (artifact.id == "semantic") {
                    continuation["semantic_prefix"] = engine::io::json::parse(text);
                }
            }
            music_output_json_str = engine::io::json::stringify(
                engine::io::json::Value::make_object(std::move(continuation)));

            if (inputs.is_planner_mode) {
                const double elapsed = music_elapsed_seconds(start_time);
                output.status = 1;
                output.music_output_json = music_output_json_str.c_str();
                output.data = "";
                printf("\nYuE2 Generated plan in %.2fs.\n", elapsed);
                return output;
            }

        }
        if (!result.audio_output.has_value() || result.audio_output->samples.empty()) {
            throw std::runtime_error("Audio.cpp produced no audio");
        }
        const auto & audio = *result.audio_output;
        if (audio.channels != 1 && audio.channels != 2) {
            throw std::runtime_error("Audio.cpp returned an unsupported channel count");
        }

        if (audio.channels == 2 && inputs.stereo) {
            const int frames = static_cast<int>(audio.samples.size() / 2);
            std::vector<float> planar(audio.samples.size());
            for (int frame = 0; frame < frames; ++frame) {
                planar[frame] = audio.samples[2 * frame];
                planar[frames + frame] = audio.samples[2 * frame + 1];
            }
            b64_music_output = inputs.use_mp3
                ? save_stereo_mp3_base64(planar, frames, audio.sample_rate)
                : save_stereo_wav16_base64(planar, frames, audio.sample_rate);
        } else {
            std::vector<float> mono;
            if (audio.channels == 1) {
                mono = audio.samples;
            } else {
                const size_t frames = audio.samples.size() / 2;
                mono.resize(frames);
                for (size_t frame = 0; frame < frames; ++frame) {
                    mono[frame] = 0.5F * (audio.samples[2 * frame] + audio.samples[2 * frame + 1]);
                }
            }
            b64_music_output = inputs.use_mp3
                ? save_mono_mp3_base64(mono, audio.sample_rate)
                : save_wav16_base64(mono, audio.sample_rate);
        }

        output.status = 1;
        output.music_output_json = music_output_json_str.c_str();
        output.data = b64_music_output.c_str();
        const double elapsed = music_elapsed_seconds(start_time);
        printf("\nAudio.cpp generated audio in %.2fs.\n", elapsed);
        return output;
    } catch (const std::exception & error) {
        printf("\nAudio.cpp Music Generation Error: %s\n", error.what());
        output.status = 0;
        output.music_output_json = "";
        output.data = "";
        return output;
    }
}

music_generation_outputs musictype_generate(const music_generation_inputs inputs)
{
    if (is_audiocpp_yue2 || is_ace_music || is_audiocpp_ace_step) {
        return musictype_generate_audiocpp(inputs);
    }

    music_generation_outputs output;

    if(!musicgen_llm_loaded && !musicgen_diffusion_loaded)
    {
        printf("\nWarning: KCPP music gen not initialized!\n");
        output.status = 0;
        output.music_output_json = "";
        output.data = "";
        return output;
    }

    const auto start_time = music_clock::now();
    if (inputs.is_planner_mode && musicgen_llm_loaded) {
        if (!music_is_quiet) {
            printf("\nMusic Gen Generating Codes...\n");
        }
        music_output_json_str = acestep_prepare_request(inputs);
        if(music_output_json_str=="")
        {
            printf("\nMusic codes generation failed!\n");
            output.status = 0;
            output.music_output_json = "";
            output.data = "";
            return output;
        }
        output.status = 1;
        output.data = "";
        output.music_output_json = music_output_json_str.c_str();
        const double elapsed = music_elapsed_seconds(start_time);
        if (!music_is_quiet) {
            printf("\nMusic Gen Codes Done:\n%s\n",music_output_json_str.c_str());
        }
        printf("\nACE-Step Generated plan in %.2fs.\n", elapsed);
    }
    else if (!inputs.is_planner_mode && musicgen_diffusion_loaded)
    {
        if (!music_is_quiet) {
            printf("\nMusic Gen Generating Audio...");
        }
        b64_music_output = acestep_generate_audio(inputs);
        if(b64_music_output=="")
        {
            printf("\nMusic audio generation failed!\n");
            output.status = 0;
            output.music_output_json = "";
            output.data = "";
            return output;
        }
        output.status = 1;
        output.data = b64_music_output.c_str();
        output.music_output_json = "";
        const double elapsed = music_elapsed_seconds(start_time);
        if (!music_is_quiet) {
            printf("\nMusic Gen Audio Done\n");
        }
        printf("\nACE-Step Generated audio in %.2fs.\n", elapsed);
    }
    else
    {
        printf("\nWarning: KCPP music gen missing requested model (Make sure it was loaded)!\n");
        output.status = 0;
        output.music_output_json = "";
        output.data = "";
        return output;
    }

    return output;
}

const char * musictype_get_family()
{
    if (is_audiocpp_ace_step) return "ace_step";
    if (is_ace_music) return "ace_music";
    if (is_audiocpp_yue2) {
        return "yue2";
    }
    if (musicgen_llm_loaded || musicgen_diffusion_loaded) {
        return "acestep";
    }
    return "none";
}

#include "engine/models/ace_music/loader.h"
#include "engine/models/ace_music/decoder.h"
#include "engine/models/ace_music/language_model.h"
#include "engine/models/ace_music/render.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/yaml.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/session_base.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/runtime/streaming_audio.h"
#include "engine/framework/sampling/hf_sampler.h"
#include "engine/framework/text/utf8.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>
#include <limits>
#include <random>
#include <regex>
#include <sstream>

namespace engine::models::ace_music {
namespace {

constexpr const char * kFamily = "ace_music";

// Match the initial SheetSage2 header. Later changes belong to the score itself.
void apply_score_header(const std::string & abc, std::string & plan, io::ConfigMap & metadata) {
    const auto set_field = [&](const std::string & name, const std::string & value) {
        metadata[name] = value;
        const std::regex field("(^|\\n)" + name + ":[^\\n]*");
        std::smatch match;
        if (std::regex_search(plan, match, field))
            plan.replace(match.position(), match.length(), match.str(1) + name + ": " + value);
    };
    std::istringstream lines(abc);
    std::string line;
    std::smatch match;
    const std::regex tempo(R"(^Q:\s*(?:1/4\s*=\s*)?([1-9]\d{0,2})\s*$)");
    const std::regex meter(R"(^M:\s*([1-9]\d?)/\d{1,2}\s*$)");
    const std::regex key(R"(^K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*$)");
    while (std::getline(lines, line)) {
        if (line.size() > 256) continue;
        if (std::regex_match(line, match, tempo))
            set_field("bpm", match.str(1));
        else if (std::regex_match(line, match, meter))
            set_field("timesignature", match.str(1));
        else if (line.rfind("K:", 0) == 0) {
            if (std::regex_match(line, match, key)) {
                const auto mode = match.str(3);
                const bool minor = mode == "m" || mode == "min" || mode == "minor";
                set_field("keyscale", match.str(1) + (match.str(2) == "#" ? "\u266f" : match.str(2) == "b" ? "\u266d" : "") +
                    (minor ? " minor" : " major"));
            }
            break;
        }
    }
}

class Session final : public runtime::RuntimeSessionBase, public runtime::IOfflineVoiceTaskSession {
    runtime::TaskSpec task_;
    std::shared_ptr<const Assets> assets_;
    std::shared_ptr<const model_spec::ModelContract> contract_;
    std::unique_ptr<core::ExecutionContext> encoder_execution_;
    std::unique_ptr<LanguageModel> lm_;
    std::unique_ptr<TextEncoders> encoders_;
    std::unique_ptr<Denoiser> dit_;
    std::unique_ptr<Decoder> decoder_;
    std::vector<float> silence_;
    sampling::TorchCudaSamplingPolicy sampling_policy_;
    sampling::HfSamplerScratch scratch_;
    int32_t music_first_ = 0, music_last_ = 0, think_end_ = 0, eos_ = 0, im_end_ = 0, text_limit_ = 0;

    int32_t token(const std::string & name) const {
        const auto id = assets_->lm_tokenizer->find_token_id(name);
        if (!id)
            throw std::runtime_error("ACE Music tokenizer is missing " + name);
        return *id;
    }

    std::vector<int32_t> sample_stage(const std::string & prefix, const std::string & stage,
                                     uint64_t seed, int64_t depth, int64_t maximum) {
        auto ids = assets_->lm_tokenizer->encode(prefix, true);
        if (static_cast<int64_t>(ids.size()) + maximum > 24576)
            throw std::invalid_argument("ACE Music prompt and generation exceed the 24576-token context");
        const auto offset = stage == "music" ? std::min({music_first_, eos_, im_end_}) : 0;
        const auto count = stage == "music" ? std::max({music_last_, eos_, im_end_}) - offset + 1 : 0;
        auto scores = lm_->prefill(ids, depth, static_cast<int64_t>(ids.size()) + maximum, offset, count);
        std::vector<int32_t> generated;
        std::mt19937 random(static_cast<uint32_t>(seed));
        sampling::HfSamplingOptions options;
        options.temperature = stage == "abc" ? .7F : 1.0F;
        options.top_k = stage == "music" ? 100 : 30;
        options.top_p = stage == "music" ? .95F : .9F;
        const auto penalty = stage == "music" ? 1.2F : stage == "abc" ? 1.005F : 1.0F;
        const size_t window = stage == "music" ? 50 : stage == "abc" ? 100 : 0;
        for (int64_t i = 0; i < maximum; ++i) {
            if (stage == "music") {
                for (size_t id = 0; id < scores.size(); ++id) {
                    const auto original_id = static_cast<int32_t>(id) + offset;
                    if ((original_id < music_first_ || original_id > music_last_) &&
                        original_id != eos_ && original_id != im_end_)
                        scores[id] = -std::numeric_limits<float>::infinity();
                }
            } else if (stage == "abc") {
                std::fill(scores.begin() + text_limit_, scores.end(), -std::numeric_limits<float>::infinity());
            }
            // ACE Music applies the penalty once per occurrence in its sliding
            // window, rather than HF's once-per-distinct-token convention.
            for (size_t j = generated.size() > window ? generated.size() - window : 0;
                 window && j < generated.size(); ++j) {
                auto & value = scores[static_cast<size_t>(generated[j] - offset)];
                value = value < 0 ? value * penalty : value / penalty;
            }
            sampling::HfTorchSamplingState state;
            state.policy = &sampling_policy_;
            state.seed = seed;
            state.call_index = static_cast<uint64_t>(i);
            state.population_size = assets_->language_model.vocab_size;
            state.token_index_offset = offset;
            const auto selected = sampling::HfSampler().sample(scores, {}, options, scratch_, random,
                sampling_policy_.cuda_fast_path ? &state : nullptr, "ACE Music " + stage) + offset;
            generated.push_back(selected);
            const bool finished = selected == eos_ || selected == im_end_ ||
                                  (stage == "plan" && selected == think_end_) || i + 1 == maximum;
            if (finished)
                break;
            if (stage == "abc" && assets_->lm_tokenizer->decode(generated).find("</abc>") != std::string::npos)
                break;
            if (i + 1 < maximum)
                scores = lm_->step(selected);
        }
        debug::trace_log_scalar("ace_music." + stage + ".tokens", generated.size());
        return generated;
    }

public:
    Session(runtime::TaskSpec task, const runtime::SessionOptions & options, std::shared_ptr<const Assets> assets,
            std::shared_ptr<const model_spec::ModelContract> contract)
        : RuntimeSessionBase(options), task_(task), assets_(std::move(assets)), contract_(std::move(contract)) {
        runtime::validate_spec_backed_session_options(options, *contract_, kFamily, "ACE Music");
        if (task.task != runtime::VoiceTaskKind::AudioGeneration)
            throw std::invalid_argument("ACE Music requires the gen task");
    }
    std::string family() const override { return "ace_music"; }
    runtime::VoiceTaskKind task_kind() const override { return task_.task; }
    runtime::RunMode run_mode() const override { return task_.mode; }

    void prepare(const runtime::SessionPreparationRequest &) override {
        if (!lm_) {
            auto & execution = execution_context();
            const auto storage = assets::parse_tensor_storage_type(
                runtime::find_option(options().options, {"weight_type"}).value_or("native"));
            const auto mem_saver = runtime::parse_bool_option(
                runtime::find_option(options().options, {"mem_saver"}).value_or("false"), "mem_saver");
            auto tile_frames = runtime::parse_int_option(options().options, {"decoder_tile_frames"})
                .value_or(assets_->decoder_chunk_frames);
            if (tile_frames <= assets_->decoder_chunk_overlap || tile_frames > assets_->decoder_chunk_frames)
                throw std::invalid_argument("ACE Music decoder_tile_frames must exceed the decoder overlap and not exceed its checkpoint chunk_frames");
            std::unique_ptr<core::ExecutionContext> encoder_execution;
            const auto encoder_backend = mem_saver ? core::BackendType::Cpu :
                execution.backend_type();
            if (encoder_backend == core::BackendType::Cpu && execution.backend_type() != core::BackendType::Cpu)
                encoder_execution = std::make_unique<core::ExecutionContext>(
                    core::BackendConfig{core::BackendType::Cpu, 0, execution.config().threads});
            if (mem_saver)
                tile_frames = std::min<int64_t>(tile_frames, 64);
            auto lm = std::make_unique<LanguageModel>(execution, assets_, storage);
            auto encoders = std::make_unique<TextEncoders>(encoder_execution ? *encoder_execution : execution, assets_, storage);
            auto dit = std::make_unique<Denoiser>(execution, assets_, storage);
            auto decoder = std::make_unique<Decoder>(execution, assets_, tile_frames);
            silence_ = assets_->dit->require_f32("silence_latents", {1, 10000, 128});
            sampling_policy_ = sampling::resolve_torch_cuda_sampling_policy(execution.backend_type(),
                execution.config().device, "ace_music.rng", "ACE Music",
                sampling::TorchCudaSamplingPolicyFailureMode::FallbackToDefault);
            music_first_ = token("<|00000|>");
            music_last_ = token("<|32767|>");
            if (music_last_ - music_first_ + 1 != 32768)
                throw std::runtime_error("ACE Music requires 32768 contiguous music token IDs");
            think_end_ = token("</think>");
            eos_ = text_limit_ = token("<|endoftext|>");
            im_end_ = token("<|im_end|>");
            lm_ = std::move(lm);
            encoder_execution_ = std::move(encoder_execution);
            encoders_ = std::move(encoders);
            dit_ = std::move(dit);
            decoder_ = std::move(decoder);
        }
        mark_prepared();
    }

    runtime::TaskResult run(const runtime::TaskRequest & request) override {
        if (task_.mode != runtime::RunMode::Offline)
            throw std::invalid_argument("ACE Music run requires an offline session");
        require_prepared("ACE Music generation");
        runtime::validate_spec_backed_request_options(request.options, request.option_arrays, *contract_, "ACE Music");
        if ((request.input_artifacts.empty() && (!request.text_input || request.text_input->text.empty())) || request.audio_input)
            throw std::invalid_argument("ACE Music requires a caption as text and does not accept audio input");
        const auto started = std::chrono::steady_clock::now();
        const auto seed = runtime::parse_u32_option(request.options, {"seed"}).value_or(42);
        const auto duration = runtime::parse_positive_finite_float_option(request.options, {"duration_sec"}).value_or(30);
        const auto depth = runtime::parse_int_option(request.options, {"loop_depth"}).value_or(assets_->default_loop_depth);
        const auto steps = runtime::parse_int_option(request.options, {"num_inference_steps"}).value_or(15);
        const auto solver = runtime::find_option(request.options, {"sampler_mode"}).value_or("ab3");
        auto abc = runtime::find_option(request.options, {"abc"}).value_or("");
        if (abc.find_first_not_of(" \t\r\n") == std::string::npos)
            abc.clear();
        if (abc.size() > 131072 || abc.find("<|") != std::string::npos ||
            abc.find("<abc>") != std::string::npos || abc.find("</abc>") != std::string::npos)
            throw std::invalid_argument("Supply plain ACE Music ABC notation up to 128 KiB without model tags");
        const bool score = !abc.empty() || runtime::parse_bool_option(
            runtime::find_option(request.options, {"generate_score"}).value_or("false"), "generate_score");
        if (duration > 600 || duration < .08F || steps < 1)
            throw std::invalid_argument("ACE Music duration_sec must be 0.08 to 600 and num_inference_steps must be positive");
        const bool plan_only = runtime::find_option(request.options, {"stop_after"}).value_or("audio") == "semantic";
        std::vector<int32_t> codes;
        std::string prompt, lyric;
        if (!request.input_artifacts.empty()) {
            const auto & artifact = request.input_artifacts.front();
            if (plan_only || artifact.id != "ace_music_plan" || artifact.payload.size() > 1024 * 1024)
                throw std::invalid_argument("Invalid ACE Music render plan");
            const auto saved = io::json::parse(std::string(
                reinterpret_cast<const char *>(artifact.payload.data()), artifact.payload.size()));
            prompt = saved.require("prompt").as_string();
            lyric = saved.require("lyric").as_string();
            const auto & frames = saved.require("codes").as_array();
            if (frames.size() < 2 || frames.size() > 15000 || prompt.size() > 65536 || lyric.size() > 65536)
                throw std::invalid_argument("Invalid ACE Music plan dimensions");
            for (const auto & frame : frames) {
                const double id = frame.as_number();
                if (!(id >= 0 && id < 32768 && std::floor(id) == id))
                    throw std::invalid_argument("Invalid ACE Music semantic code");
                codes.push_back(static_cast<int32_t>(id));
            }
        } else {
            auto lyrics = runtime::find_option(request.options, {"lyrics"}).value_or("");
            if (lyrics.empty())
                lyrics = "[Instrumental]";
            const std::string user = "# Caption\n" + request.text_input->text + "\n\n# Lyric\n" + lyrics + "\n";
            if (text::utf8_codepoint_count(user, "ACE Music prompt") > 16384)
                throw std::invalid_argument("ACE Music caption and lyrics must fit a 16384-character prompt");
            const auto chat = "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n"
                "<|im_start|>user\n" + user + "\n\n# Reference\nnone\nuse_abc: " + (score ? "true" : "false") +
                "<|im_end|>\n<|im_start|>assistant\n";
            std::string plan;
            io::ConfigMap metadata;
            const auto duration_text = io::json::stringify_number(duration);
            for (int attempt = 0; attempt < 5; ++attempt) {
                const auto tokens = sample_stage(chat + plan, "plan", seed, depth, 1024);
                plan += assets_->lm_tokenizer->decode(tokens);
                const auto end = plan.find("</think>");
                if (end == std::string::npos)
                    throw std::runtime_error("ACE Music language model did not close its plan");
                plan.resize(end + 8);
                const std::regex duration_line(R"((^|\n)duration:[^\n]*)");
                std::smatch match;
                if (!std::regex_search(plan, match, duration_line) ||
                    std::regex_replace(match.str(), std::regex(R"(^\s*duration:\s*)"), "") != duration_text) {
                    size_t cut = match.empty() ? plan.find("</think>") : static_cast<size_t>(match.position());
                    if (!match.empty() && plan[cut] == '\n')
                        ++cut;
                    plan = plan.substr(0, cut) + "duration: " + duration_text + "\n";
                    continue;
                }
                auto body = plan.substr(0, plan.size() - 8);
                if (body.rfind("<think>", 0) == 0)
                    body.erase(0, 7);
                metadata = io::yaml::parse_scalar_mapping(body);
                break;
            }
            if (metadata.empty())
                throw std::runtime_error("ACE Music failed to produce a complete duration-conditioned plan");
            if (!abc.empty()) {
                apply_score_header(abc, plan, metadata);
            }
            const auto field = [&](const std::string & key) {
                const auto found = metadata.find(key);
                return found == metadata.end() || found->second.empty() || found->second == "unknown" ? "N/A" : found->second;
            };
            const auto caption = field("caption") == "N/A" ? request.text_input->text : field("caption");
            auto language = runtime::find_option(request.options, {"language"}).value_or("auto");
            if (language == "auto")
                language = field("language");
            language = assets_->lyric_language->resolve(language, lyrics);
            prompt = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n" +
                caption + "\n\n# Metas\n- bpm: " + field("bpm") + "\n- timesignature: " + field("timesignature") +
                "\n- keyscale: " + field("keyscale") + "\n- duration: " +
                std::to_string(static_cast<int64_t>(std::ceil(duration))) + " seconds\n<|endoftext|>\n";
            lyric = "# Languages\n" + language + "\n\n# Lyric\n" + lyrics + "<|endoftext|>\n";
            auto prefix = chat + plan;
            const bool supplied = !abc.empty();
            if (score && !supplied) {
                const auto tokens = sample_stage(prefix + "\n<abc>\n", "abc", seed, depth, 8192);
                abc = assets_->lm_tokenizer->decode(tokens);
                const auto end = abc.find("</abc>");
                if (end == std::string::npos)
                    throw std::runtime_error("ACE Music language model did not close its ABC score");
                abc.resize(end);
            }
            if (score)
                prefix += "\n<abc>\n" + abc + (supplied && abc.back() != '\n' ? "\n" : "") + "</abc>";
            prefix += "\n\n";
            const auto maximum = static_cast<int64_t>(std::floor(duration * 25.0F));
            for (const auto id : sample_stage(prefix, "music", uint64_t(seed) + 1, depth, maximum)) {
                if (id >= music_first_ && id <= music_last_) codes.push_back(id - music_first_);
            }
            if (codes.size() < 2)
                throw std::runtime_error("ACE Music language model generated fewer than two music frames");
        }

        runtime::TaskResult result;
        if (plan_only) {
            io::json::Value::Array frames;
            frames.reserve(codes.size());
            for (const auto id : codes) frames.push_back(io::json::Value::make_number(id));
            auto saved = io::json::Value::make_object({
                {"prompt", io::json::Value::make_string(prompt)},
                {"lyric", io::json::Value::make_string(lyric)},
                {"codes", io::json::Value::make_array(std::move(frames))}});
            result.output_artifacts.push_back(runtime::make_text_artifact(
                runtime::ArtifactKind::Custom, "ace_music_plan", io::json::stringify(saved)));
            if (score)
                result.output_artifacts.push_back(runtime::make_text_artifact(
                    runtime::ArtifactKind::Custom, "abc", abc));
            return result;
        }
        const auto text = encoders_->encode(prompt, lyric);
        result.audio_output = runtime::AudioBuffer{48000, 2, {}};
        std::vector<float> retained, pending;
        int64_t committed = 0;
        bool first_audio = true;
        const auto publish = [&](std::vector<float> samples) {
            if (samples.empty())
                return;
            if (first_audio) {
                debug::timing_log_scalar("session.ttfa_ms", debug::elapsed_ms(started));
                first_audio = false;
            }
            runtime::AudioBuffer packet{48000, 2, std::move(samples)};
            runtime::append_audio_buffer(*result.audio_output, packet);
        };
        // Offline rendering shares the exact same windows for fresh and imported codes.
        const auto total = static_cast<int64_t>(codes.size());
        for (int64_t start = 0; start < total; start += 512) {
            const auto end = std::min<int64_t>(total, start + 768);
            const bool final = end == total;
            const int64_t overlap = start == 0 ? 0 : 256;
            RenderRequest window;
            window.music_tokens.assign(codes.begin() + start, codes.begin() + end);
            window.reference.assign(retained.begin() + start * 128, retained.end());
            window.redo = std::min<int64_t>(overlap, 16);
            window.seed = seed;
            window.steps = steps;
            window.solver = solver;
            const auto latent = render_latents(*dit_, text, silence_, window);
            const auto stable_end = final ? end : end - 256;
            const auto stable_samples = static_cast<size_t>((stable_end * 1920 - committed) * 2);
            const auto fade = pending.size() / 2;
            size_t offset = 0;
            std::vector<float> next_pending;
            decoder_->decode(latent, committed - start * 1920, [&](const std::vector<float> & piece) {
                auto pcm = piece;
                for (size_t i = 0; i < pcm.size() / 2 && offset / 2 + i < fade; ++i) {
                    const auto frame = offset / 2 + i;
                    const auto weight = fade == 1 ? 0.0F : static_cast<float>(frame) / static_cast<float>(fade - 1);
                    for (size_t channel = 0; channel < 2; ++channel)
                        pcm[2 * i + channel] = (1 - weight) * pending[2 * frame + channel] + weight * pcm[2 * i + channel];
                }
                const auto count = std::min(pcm.size(), offset < stable_samples ? stable_samples - offset : size_t{0});
                publish({pcm.begin(), pcm.begin() + count});
                next_pending.insert(next_pending.end(), pcm.begin() + count, pcm.end());
                offset += pcm.size();
            });
            pending = std::move(next_pending);
            committed = stable_end * 1920;
            retained.resize(static_cast<size_t>(start * 128));
            retained.insert(retained.end(), latent.begin(), latent.end());
            if (final) break;
        }
        debug::timing_log_scalar("session.wall_ms", debug::elapsed_ms(started));
        debug::trace_log_scalar("ace_music.audio.frames", codes.size());
        return result;
    }
};

} // namespace

std::shared_ptr<runtime::IVoiceModelLoader> make_ace_music_loader() {
    runtime::SpecBackedVoiceModelConfig<Assets> config;
    config.family = "ace_music";
    config.load_assets = load_assets;
    config.create_session = [](const runtime::TaskSpec & task, const runtime::SessionOptions & options,
                               std::shared_ptr<const Assets> assets,
                               std::shared_ptr<const model_spec::ModelContract> contract) {
        return std::make_unique<Session>(task, options, std::move(assets), std::move(contract));
    };
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

} // namespace engine::models::ace_music

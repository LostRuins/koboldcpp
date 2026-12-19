#include "model_adapter.h"
#include "otherarch/utils.h"
#include "otherarch/llmutils.h"

#include "common.h"
#include "chat.h"
#include "sampling.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <map>
#include <memory>
#include <regex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/llama-context.h"

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

#ifndef M_PI
#define M_PI		3.14159265358979323846
#endif

//imports required for tts.cpp to work
#include "ttscommon.h"
#include "ttscpp.cpp"
#include "ttstokenizer.cpp"
#include "ttssampler.cpp"
#include "parler_model.cpp"
#include "dac_model.cpp"
#include "ttsutil.cpp"
#include "ttst5_encoder_model.cpp"
#include "phonemizer.cpp"
#include "tts_model.cpp"
#include "kokoro_model.cpp"
#include "dia_model.cpp"
#include "orpheus_model.cpp"
#include "snac_model.cpp"
#include "general_neural_audio_codec.cpp"

//imports required for qwen3tts to work
#include "qwen3_tts.cpp"
#include "text_tokenizer.cpp"
#include "gguf_loader.cpp"
#include "tts_transformer.cpp"
#include "audio_tokenizer_decoder.cpp"
#include "audio_tokenizer_encoder.cpp"
#include "coreml_code_predictor_stub.cpp"

#include "engine/framework/io/json.h"
#include "engine/framework/runtime/options.h"

// Audio.cpp selective integration. The sync script generates this include
// list from the model slices present in the vendored tree; the adapter below
// remains family-agnostic as support expands.
#include "kcpp_tts_registry_headers.inc"

enum TTS_VER
{
    TTS_VER_2,
    TTS_VER_3
};

static void fill_hann_window(int length, bool periodic, float * output) {
    int offset = -1;
    if (periodic) {
        offset = 0;
    }
    for (int i = 0; i < length; i++) {
        output[i] = 0.5 * (1.0 - cosf((2.0 * M_PI * i) / (length + offset)));
    }
}

// very poor-man fft
static void twiddle(float * real, float * imag, int k, int N) {
    float angle = 2 * M_PI * k / N;
    *real = cos(angle);
    *imag = sin(angle);
}

static void irfft(int n, const float * inp_cplx, float * out_real) {
    int N = n / 2 + 1;

    std::vector<float> real_input(N);
    std::vector<float> imag_input(N);
    for (int i = 0; i < N; ++i) {
        real_input[i] = inp_cplx[2 * i];
        imag_input[i] = inp_cplx[2 * i + 1];
    }

    std::vector<float> real_output(n);
    std::vector<float> imag_output(n);

    for (int k = 0; k < n; ++k) {
        real_output[k] = 0.0f;
        imag_output[k] = 0.0f;
        for (int m = 0; m < N; ++m) {
            float twiddle_real;
            float twiddle_imag;

            twiddle(&twiddle_real, &twiddle_imag, k * m, n);

            real_output[k] += real_input[m] * twiddle_real - imag_input[m] * twiddle_imag;
            imag_output[k] += real_input[m] * twiddle_imag + imag_input[m] * twiddle_real;
        }
    }

    for (int i = 0; i < n; ++i) {
        out_real[i] = real_output[i] / N;
    }
}


static void fold(const std::vector<float> & data, int64_t n_out, int64_t n_win, int64_t n_hop, int64_t n_pad, std::vector<float> & output) {
    int64_t output_height = n_out;
    int64_t kernel_w = n_win;
    int64_t stride_w = n_hop;
    int64_t width    = n_out;

    output.resize(width, 0.0f);

    int64_t col_idx = 0;
    for (int64_t w_col = 0; w_col < width; ++w_col) {
        int64_t start = w_col * stride_w - n_pad;
        int64_t end   = start + kernel_w;

        for (int64_t w_im = start; w_im < end; ++w_im) {
            if (w_im >= 0 && w_im < output_height && col_idx < (int64_t) data.size()) {
                output[w_im] += data[col_idx];
            }
            col_idx++;
        }
    }

    output.resize(n_out - 2 * n_pad);
}

// TODO: not optimized at all
static std::vector<float> embd_to_audio(
        const float * embd,
        const int n_codes,
        const int n_embd,
        const int n_thread) {

    const int n_fft = 1280; //its 1280 at 320, or 2400 at 600
    const int n_hop = 320;
    const int n_win = 1280;
    const int n_pad = (n_win - n_hop)/2;
    const int n_out = (n_codes - 1)*n_hop + n_win;

    std::vector<float> hann(n_fft);

    fill_hann_window(hann.size(), true, hann.data());

    int n_spec = n_embd*n_codes;

    std::vector<float> E (n_spec);
    std::vector<float> S (n_spec);
    std::vector<float> ST(n_spec);

    for (int l = 0; l < n_codes; ++l) {
        for (int k = 0; k < n_embd; ++k) {
            E[k*n_codes + l] = embd[l*n_embd + k];
        }
    }

    for (int k = 0; k < n_embd/2; ++k) {
        for (int l = 0; l < n_codes; ++l) {
            float mag = E[(k           )*n_codes + l];
            float phi = E[(k + n_embd/2)*n_codes + l];

            mag = exp(mag);

            if (mag > 1e2) {
                mag = 1e2;
            }
            S[2*(k*n_codes + l) + 0] = mag*cosf(phi);
            S[2*(k*n_codes + l) + 1] = mag*sinf(phi);
        }
    }

    for (int l = 0; l < n_codes; ++l) {
        for (int k = 0; k < n_embd/2; ++k) {
            ST[l*n_embd + 2*k + 0] = S[2*(k*n_codes + l) + 0];
            ST[l*n_embd + 2*k + 1] = S[2*(k*n_codes + l) + 1];
        }
    }

    std::vector<float> res  (n_codes*n_fft);
    std::vector<float> hann2(n_codes*n_fft);

    std::vector<std::thread> workers(n_thread);
    for (int i = 0; i < n_thread; ++i) {
        workers[i] = std::thread([&, i]() {
            for (int l = i; l < n_codes; l += n_thread) {
                irfft(n_fft, ST.data() + l*n_embd, res.data() + l*n_fft);
                for (int j = 0; j < n_fft; ++j) {
                    res  [l*n_fft + j] *= hann[j];
                    hann2[l*n_fft + j]  = hann[j] * hann[j];
                }
            }
        });
    }
    for (int i = 0; i < n_thread; ++i) {
        workers[i].join();
    }

    std::vector<float> audio;
    std::vector<float> env;

    fold(res,   n_out, n_win, n_hop, n_pad, audio);
    fold(hann2, n_out, n_win, n_hop, n_pad, env); // TODO: can be done once

    for (size_t i = 0; i < audio.size(); ++i) {
        audio[i] /= env[i];
    }

    return audio;
}

static const std::map<int, std::string> ones = {
    {0, "zero"}, {1, "one"}, {2, "two"}, {3, "three"}, {4, "four"},
    {5, "five"}, {6, "six"}, {7, "seven"}, {8, "eight"}, {9, "nine"},
    {10, "ten"}, {11, "eleven"}, {12, "twelve"}, {13, "thirteen"}, {14, "fourteen"},
    {15, "fifteen"}, {16, "sixteen"}, {17, "seventeen"}, {18, "eighteen"}, {19, "nineteen"}
};

static const std::map<int, std::string> tens = {
    {2, "twenty"}, {3, "thirty"}, {4, "forty"}, {5, "fifty"},
    {6, "sixty"}, {7, "seventy"}, {8, "eighty"}, {9, "ninety"}
};

// Convert a number less than 1000 to words
static std::string convert_less_than_thousand(int num) {
    std::string result;

    if (num >= 100) {
        result += ones.at(num / 100) + " hundred ";
        num %= 100;
    }

    if (num >= 20) {
        result += tens.at(num / 10);
        if (num % 10 > 0) {
            result += "-" + ones.at(num % 10);
        }
    } else if (num > 0) {
        result += ones.at(num);
    }

    return result;
}

static std::string number_to_words(const std::string & number_str) {
    try {
        size_t decimal_pos = number_str.find('.');
        std::string integer_part = number_str.substr(0, decimal_pos);

        int int_number = std::stoi(integer_part);
        std::string result;

        if (int_number == 0) {
            result = "zero";
        } else {
            if (int_number >= 1000000000) {
                int billions = int_number / 1000000000;
                result += convert_less_than_thousand(billions) + " billion ";
                int_number %= 1000000000;
            }

            if (int_number >= 1000000) {
                int millions = int_number / 1000000;
                result += convert_less_than_thousand(millions) + " million ";
                int_number %= 1000000;
            }

            if (int_number >= 1000) {
                int thousands = int_number / 1000;
                result += convert_less_than_thousand(thousands) + " thousand ";
                int_number %= 1000;
            }

            if (int_number > 0) {
                result += convert_less_than_thousand(int_number);
            }
        }

        // Handle decimal part
        if (decimal_pos != std::string::npos) {
            result += " point";
            std::string decimal_part = number_str.substr(decimal_pos + 1);
            for (char digit : decimal_part) {
                result += " " + ones.at(digit - '0');
            }
        }

        return result;
    } catch (const std::exception& e) {
        // Skip if fails
        return " ";
    }
}

static std::string replace_numbers_with_words(const std::string & input_text) {
    std::regex number_pattern(R"(\d+(\.\d+)?)");
    std::string result;
    auto it = std::sregex_iterator(input_text.begin(), input_text.end(), number_pattern);
    auto end = std::sregex_iterator();

    size_t last_pos = 0;
    for (std::sregex_iterator i = it; i != end; ++i) {
        const std::smatch& match = *i;
        result.append(input_text, last_pos, match.position() - last_pos);
        result.append(number_to_words(match.str()));
        last_pos = match.position() + match.length();
    }
    result.append(input_text, last_pos);

    return result;
}

static std::string process_text(const std::string & text, TTS_VER ver) {

    std::string processed_text = replace_numbers_with_words(text);

    std::transform(processed_text.begin(), processed_text.end(),
                  processed_text.begin(), ::tolower);

    if(ver==TTS_VER_2)
    {
        // replace multiple punctuation with single
        processed_text = std::regex_replace(processed_text, std::regex(R"(([,.!?])\1+)"), "$1");
        //handle words connected by periods, add a space
        processed_text = std::regex_replace(processed_text, std::regex(R"(([.,?!])([^\s]))"), "$1 $2"); //add space after punctuation
        std::regex special_chars(R"([\(\)\[\]\{\}\:-_/,\.\\])");
        processed_text = std::regex_replace(processed_text, special_chars, " ");
        std::regex non_alpha(R"([^a-z\s])");
        processed_text = std::regex_replace(processed_text, non_alpha, "");
        std::regex multiple_spaces(R"(\s+)");
        processed_text = std::regex_replace(processed_text, multiple_spaces, " ");
        processed_text = std::regex_replace(processed_text, std::regex(R"(^\s+|\s+$)"), "");
        processed_text = std::regex_replace(processed_text, std::regex(R"(\s)"), "<|text_sep|>");
    } else {
        std::regex special_chars(R"([\(\)\[\]\{\}\:-_/\\])");
        processed_text = std::regex_replace(processed_text, special_chars, " ");
        std::regex non_alpha(R"([^a-z\s.,?!])");
        processed_text = std::regex_replace(processed_text, non_alpha, "");
        processed_text = std::regex_replace(processed_text, std::regex(R"(\s+)"), " "); // compress multiple spaces
        processed_text = std::regex_replace(processed_text, std::regex(R"(([,.!?])\1+)"), "$1"); // replace multiple punctuation with single
        processed_text = std::regex_replace(processed_text, std::regex(R"(\s+([.,!?]))"), "$1"); // Remove whitespace before punctuation
        processed_text = std::regex_replace(processed_text, std::regex(R"(([.,?!])([^\s]))"), "$1 $2"); //add space after punctuation
        processed_text = std::regex_replace(processed_text, std::regex(R"(\,)"), "<|comma|>");
        processed_text = std::regex_replace(processed_text, std::regex(R"(\.)"), "<|period|>");
        processed_text = std::regex_replace(processed_text, std::regex(R"(\?)"), "<|question_mark|>");
        processed_text = std::regex_replace(processed_text, std::regex(R"(\!)"), "<|exclamation_mark|>");
        processed_text = std::regex_replace(processed_text, std::regex(R"(\s+)"), " "); // compress multiple spaces
        processed_text = std::regex_replace(processed_text, std::regex(R"(^\s+|\s+$)"), "");
        processed_text = std::regex_replace(processed_text, std::regex(R"(\s)"), "<|space|>");
    }

    return processed_text;
}

static void prompt_add(llama_tokens & prompt, const llama_tokens & tokens) {
    prompt.insert(prompt.end(), tokens.begin(), tokens.end());
}
static void prompt_add(llama_tokens & prompt, const llama_vocab * vocab, const std::string & txt, bool add_special, bool parse_special) {
    auto tmp = common_tokenize(vocab, txt, add_special, parse_special);
    prompt_add(prompt, tmp);
}
static void prompt_init(llama_tokens & prompt, const llama_vocab * vocab) {
    prompt.clear();
    prompt_add(prompt, vocab, "<|im_start|>\n<|text_start|>", true, true);
}

static std::vector<llama_token> prepare_guide_tokens(const llama_vocab * vocab, const std::string& str, TTS_VER ver)
{
    std::string delimiter = "<|text_sep|>";
    if(ver==TTS_VER_3)
    {
        delimiter = "<|space|>";
    }

    std::vector<llama_token> result;
    size_t start = 0;
    size_t end = str.find(delimiter);

    while (end != std::string::npos) {
        std::string current_word = str.substr(start, end - start);
        auto tmp = common_tokenize(vocab, current_word, false, true);
        result.push_back(tmp[0]);
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }

    // Add the last part
    std::string current_word = str.substr(start);
    if(current_word!="")
    {
        auto tmp = common_tokenize(vocab, current_word, false, true);
        if(tmp.size()>0){
            result.push_back(tmp[0]);
        }
    }

    return result;
}

std::string format_audiotokens(const std::string& input, TTS_VER ver)
{
    if (ver == TTS_VER_2) {
        //already correct
        return input;
    } else {
        std::string clean = std::regex_replace(input, std::regex(R"(<\|code_start\|>)"), "");
        clean = std::regex_replace(clean, std::regex(R"(<\|code_end\|>)"), "<|space|>");
        return clean;
    }
}

std::string trim_words(const std::string& input, const std::string& separator, size_t maxWords) {
    // Split the input string by the separator
    std::vector<std::string> words;
    size_t start = 0, end;
    while ((end = input.find(separator, start)) != std::string::npos) {
        std::string last = input.substr(start, end - start);
        if (last != "") {
            words.push_back(last);
        }
        start = end + separator.length();
    }
    std::string last = input.substr(start);
    if(last!="")
    {
        words.push_back(last); // Add the last word
    }

    // Ensure no more than maxWords are kept
    if (words.size() > maxWords) {
        words.resize(maxWords);
    }

    // Reconstruct the string with the separator
    std::ostringstream result;
    for (size_t i = 0; i < words.size(); ++i) {
        if (i > 0) result << separator;
        result << words[i];
    }

    return result.str();
}

static std::string TruncateToFirstNumberWords(const std::string& input, int limit) {
    static const std::regex wordRegex(R"(\b[\w'-]+\b)");
    std::sregex_iterator words_begin(input.begin(), input.end(), wordRegex);
    std::sregex_iterator words_end;
    int count = 0;
    std::size_t cutoffPos = std::string::npos;
    if(limit<=0)
    {
        return "";
    }
    for (auto it = words_begin; it != words_end; ++it) {
        ++count;
        if (count >= limit) {
            // position AFTER the last matched word
            cutoffPos = it->position() + it->length();
            break;
        }
    }
    if (cutoffPos == std::string::npos) {
        // fewer than N words, return original
        return input;
    }
    // Preserve everything up to and including the Nth word
    return input.substr(0, cutoffPos);
}

static llama_context * ttc_ctx = nullptr; //text to codes ctx
static llama_context * cts_ctx = nullptr; //codes to speech

static TTS_VER ttsver = TTS_VER_2;
static int ttsdebugmode = 0;
static bool tts_is_quiet = false;
static std::string last_generated_audio = "";
static std::string last_generation_settings_prompt = ""; //for caching purposes to fix ST bug
static int last_generation_settings_speaker_seed;
static int last_generation_settings_audio_seed;
static std::vector<llama_token> last_speaker_codes; //will store cached speaker
static int last_speaker_seed = -999;
static std::string last_speaker_data = "";
static int cts_offset = 151672;
static int space_id = 151670;
static int code_terminate_id = 151670;
static int nthreads = 4;
static int tts_max_len = 8192;

static std::string save_tts_audio_base64(const std::vector<float> & audio, int sample_rate, bool use_mp3)
{
    if (!use_mp3) {
        return save_wav16_base64(audio, sample_rate);
    }

    return save_mono_mp3_base64(audio, sample_rate);
}

//ttscpp specific
static bool is_ttscpp_file = false;
static generation_configuration * ttscpp_config = nullptr;
static struct tts_runner * ttscpp_runner = nullptr;
static std::string detectedarch = "";

//qwen3tts specific
static bool is_qwen3tts_file = false;
static qwen3_tts::Qwen3TTS qwen3tts_runner;
extern bool qwen3tts_allowgpu;

// llama.cpp/libmtmd TTS. These models use a llama backbone plus a gen-audio
// projector (passed through KoboldCpp's historical --ttswavtokenizer slot).
static bool is_llamacpp_tts = false;
static llama_model * llamacpp_tts_model = nullptr;
static llama_context * llamacpp_tts_ctx = nullptr;
static mtmd::context_ptr llamacpp_tts_mctx;
static common_chat_templates_ptr llamacpp_tts_templates;
static std::unique_ptr<mtmd_helper::gen_audio> llamacpp_tts_generator;

// Audio.cpp selective TTS integration
struct audiocpp_tts_loader_entry {
    const char * family;
    std::shared_ptr<engine::runtime::IVoiceModelLoader> loader;
};

static const std::vector<audiocpp_tts_loader_entry> & audiocpp_tts_loaders()
{
    static const std::vector<audiocpp_tts_loader_entry> loaders = {
#include "kcpp_tts_registry_loaders.inc"
    };
    return loaders;
}

static const audiocpp_tts_loader_entry * audiocpp_find_tts_loader(const std::string & family)
{
    for (const auto & entry : audiocpp_tts_loaders()) {
        if (entry.family == family || entry.loader->family() == family) {
            return &entry;
        }
        const auto aliases = entry.loader->family_aliases();
        if (std::find(aliases.begin(), aliases.end(), family) != aliases.end()) {
            return &entry;
        }
    }
    return nullptr;
}

static const audiocpp_tts_loader_entry * audiocpp_probe_tts_loader(const std::string & model_path)
{
    engine::runtime::ModelLoadRequest request;
    request.model_path = model_path;
    for (const auto & entry : audiocpp_tts_loaders()) {
        if (entry.loader->can_load(request)) {
            return &entry;
        }
    }
    return nullptr;
}

static bool is_audiocpp_tts = false;
static std::string audiocpp_tts_family;
static std::shared_ptr<engine::runtime::IVoiceModelLoader> audiocpp_tts_loader;
static std::unique_ptr<engine::runtime::ILoadedVoiceModel> audiocpp_tts_model;
static std::unique_ptr<engine::runtime::IVoiceTaskSession> audiocpp_tts_session;

int total_tts_gens = 0;
static std::string tts_executable_path = "";

bool ttstype_load_model(const tts_load_model_inputs inputs)
{
    tts_is_quiet = inputs.quiet;
    tts_executable_path = inputs.executable_path;

    std::vector<ggml_backend_dev_t> devices_override;
    std::string dev_override_str = inputs.devices_override;
    if(dev_override_str!="")
    {
        devices_override = kcpp_parse_device_list(dev_override_str);
    }

    llama_backend_init();

    std::string modelfile_ttc = inputs.ttc_model_filename;
    std::string modelfile_cts = inputs.cts_model_filename;
    detectedarch = gguf_get_model_arch(modelfile_ttc);
    const std::string embedded_audiocpp_family = detectedarch == "audiocpp"
        ? gguf_get_string(modelfile_ttc, "audiocpp.model_spec.family")
        : "";

    // Release a previously loaded libmtmd pipeline even when the replacement
    // model uses one of the legacy TTS backends.
    llamacpp_tts_generator.reset();
    llamacpp_tts_templates.reset();
    llamacpp_tts_mctx.reset();
    if (llamacpp_tts_ctx != nullptr) {
        llama_free(llamacpp_tts_ctx);
        llamacpp_tts_ctx = nullptr;
    }
    if (llamacpp_tts_model != nullptr) {
        llama_model_free(llamacpp_tts_model);
        llamacpp_tts_model = nullptr;
    }

    is_ttscpp_file = false;
    is_qwen3tts_file = false;
    is_llamacpp_tts = false;
    is_audiocpp_tts = false;
    audiocpp_tts_family.clear();
    audiocpp_tts_loader.reset();
    audiocpp_tts_session.reset();
    audiocpp_tts_model.reset();

    // A gen-audio mmproj is an unambiguous marker for llama.cpp's TTS path.
    // In particular, both the old TTS.cpp and new llama.cpp Kokoro backbones
    // use general.architecture=kokoro, so the backbone metadata alone cannot
    // distinguish them.
    if (!modelfile_cts.empty()) {
        is_llamacpp_tts = gguf_get_bool(modelfile_cts, "clip.has_gen_audio_encoder");
    }

    const audiocpp_tts_loader_entry * selected_audiocpp_loader = nullptr;
    if (detectedarch == "audiocpp") {
        selected_audiocpp_loader = audiocpp_find_tts_loader(embedded_audiocpp_family);
    } else if (!detectedarch.empty()) {
        // Some early Audio.cpp GGUFs used the family directly as the GGUF
        // architecture rather than the generic audiocpp marker.
        selected_audiocpp_loader = audiocpp_find_tts_loader(detectedarch);
    } else if (!modelfile_ttc.empty()) {
        // Audio.cpp packages may be directories or safetensors bundles rather
        // than llama-style GGUFs, so architecture metadata is not sufficient.
        selected_audiocpp_loader = audiocpp_probe_tts_loader(modelfile_ttc);
    }
    if (selected_audiocpp_loader != nullptr) {
        is_audiocpp_tts = true;
        audiocpp_tts_family = selected_audiocpp_loader->family;
        audiocpp_tts_loader = selected_audiocpp_loader->loader;
    }

    if (is_llamacpp_tts) {
        printf("\nLoading llama.cpp TTS Model: %s\nAudio Projector: %s\n",
            modelfile_ttc.c_str(), modelfile_cts.c_str());
    }
    else if (is_audiocpp_tts) {
        printf("\nLoading Audio.cpp %s Model: %s\n", audiocpp_tts_family.c_str(), modelfile_ttc.c_str());
    }
    else if (detectedarch=="qwen3-tts")
    {
        is_qwen3tts_file = true;
        printf("\nLoading Qwen3-TTS Model: %s, Arch: %s \n",modelfile_ttc.c_str(), detectedarch.c_str());
    }
    else if (detectedarch!="" && TTSCPP_SUPPORTED_ARCHITECTURES.find(detectedarch) != TTSCPP_SUPPORTED_ARCHITECTURES.end()) {
        is_ttscpp_file = true;
        printf("\nLoading TTS.CPP Model: %s, Arch: %s \n",modelfile_ttc.c_str(), detectedarch.c_str());
        if(detectedarch=="kokoro")
        {
            //setup kokoro IPA
            populate_kokoro_ipa_map(tts_executable_path);
        }
    } else if (detectedarch == "audiocpp") {
        printf("\nUnsupported Audio.cpp TTS family: %s\n",
            embedded_audiocpp_family.empty() ? "<missing>" : embedded_audiocpp_family.c_str());
        return false;
    }else{
        printf("\nLoading OuteTTS Model, OuteTTS: %s \nWavTokenizer: %s \n",modelfile_ttc.c_str(),modelfile_cts.c_str());
        if(modelfile_ttc=="" || modelfile_cts=="")
        {
            printf("\nWarning: KCPP OuteTTS missing a file! Make sure both TTS and WavTokenizer models are loaded.\n");
            return false;
        }
    }

    ttsdebugmode = inputs.debugmode;
    tts_max_len = inputs.ttsmaxlen;

    // tts init
    if (is_llamacpp_tts) {
        llama_model_params model_params = llama_model_default_params();
        llama_context_params ctx_params = llama_context_default_params();
        model_params.load_mode = LLAMA_LOAD_MODE_NONE;
        model_params.n_gpu_layers = inputs.gpulayers;
        model_params.split_mode = llama_split_mode::LLAMA_SPLIT_MODE_LAYER;
        model_params.main_gpu = std::max(0, inputs.kcpp_main_gpu);
        if (!devices_override.empty()) {
            model_params.devices = devices_override.data();
        }

        ctx_params.n_ctx = 0; // use the backbone's trained context size
        ctx_params.n_batch = 8192;
        ctx_params.n_ubatch = 512;
        ctx_params.n_threads = std::max(1, inputs.threads);
        ctx_params.n_threads_batch = std::max(1, inputs.threads);
        ctx_params.embeddings = true;
        ctx_params.offload_kqv = inputs.gpulayers > 0;
        ctx_params.flash_attn_type = inputs.flash_attention
            ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;

        llamacpp_tts_model = llama_model_load_from_file(modelfile_ttc.c_str(), model_params);
        if (llamacpp_tts_model == nullptr) {
            printf("\nllama.cpp TTS Load Error: failed to load the backbone model.\n");
            return false;
        }
        llamacpp_tts_ctx = llama_init_from_model(llamacpp_tts_model, ctx_params);
        if (llamacpp_tts_ctx == nullptr) {
            printf("\nllama.cpp TTS Load Error: failed to initialize the backbone context.\n");
            llama_model_free(llamacpp_tts_model);
            llamacpp_tts_model = nullptr;
            return false;
        }

        mtmd_context_params mtmd_params = mtmd_context_params_default();
        mtmd_params.use_gpu = inputs.gpulayers > 0;
        mtmd_params.n_threads = std::max(1, inputs.threads);
        mtmd_params.flash_attn_type = ctx_params.flash_attn_type;
        llamacpp_tts_mctx.reset(mtmd_init_from_file(
            modelfile_cts.c_str(), llamacpp_tts_model, mtmd_params));
        if (!llamacpp_tts_mctx ||
            mtmd_gen_audio_get_info(llamacpp_tts_mctx.get()).type == MTMD_GEN_AUDIO_TYPE_NONE) {
            printf("\nllama.cpp TTS Load Error: the auxiliary model does not support audio generation.\n");
            llamacpp_tts_mctx.reset();
            llama_free(llamacpp_tts_ctx);
            llamacpp_tts_ctx = nullptr;
            llama_model_free(llamacpp_tts_model);
            llamacpp_tts_model = nullptr;
            return false;
        }

        llamacpp_tts_templates = common_chat_templates_init(llamacpp_tts_model, "");
        llamacpp_tts_generator = std::make_unique<mtmd_helper::gen_audio>();
        llamacpp_tts_generator->init(llamacpp_tts_ctx, llamacpp_tts_mctx.get());
        if (!llamacpp_tts_generator->valid()) {
            printf("\nllama.cpp TTS Load Error: no compatible audio generation pipeline.\n");
            llamacpp_tts_generator.reset();
            llamacpp_tts_templates.reset();
            llamacpp_tts_mctx.reset();
            llama_free(llamacpp_tts_ctx);
            llamacpp_tts_ctx = nullptr;
            llama_model_free(llamacpp_tts_model);
            llamacpp_tts_model = nullptr;
            return false;
        }
    }
    else if (is_audiocpp_tts) {
        try {
            engine::runtime::ModelLoadRequest request;
            request.model_path = modelfile_ttc;
            request.family_hint = audiocpp_tts_family;
            if (audiocpp_tts_family == "pocket_tts") {
                // Audio.cpp's PocketTTS checkpoints are language-specific, but
                // KoboldCpp's load ABI has no separate model-language field.
                // Official packages carry the language in the GGUF/path name.
                std::string normalized_path = modelfile_ttc;
                std::transform(normalized_path.begin(), normalized_path.end(), normalized_path.begin(),
                    [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                static const std::vector<std::string> pocket_languages = {
                    "english", "french", "german", "italian", "portuguese", "spanish"};
                const auto language = std::find_if(
                    pocket_languages.begin(), pocket_languages.end(), [&](const std::string & candidate) {
                        return normalized_path.find(candidate) != std::string::npos;
                    });
                request.options["pocket_tts.language"] = language != pocket_languages.end()
                    ? *language : "english";
            }
            audiocpp_tts_model = audiocpp_tts_loader->load(request);
            engine::runtime::SessionOptions options;
            options.backend.type = inputs.gpulayers > 0
                ? engine::core::BackendType::BestAvailable
                : engine::core::BackendType::Cpu;
            if (audiocpp_tts_family == "tiny_voca") {
                options.backend.type = engine::core::BackendType::Cpu;
            }
            if (audiocpp_tts_family == "vibevoice" &&
                options.backend.type == engine::core::BackendType::BestAvailable) {
                // VibeVoice validates the requested backend before Audio.cpp's
                // BestAvailable path gets a chance to resolve it. Convert the
                // loaded ggml registry name to the concrete backend it expects.
                options.backend.type = engine::core::BackendType::Cpu;
                const auto devices = engine::core::list_backend_devices();
                for (const auto & device : devices) {
                    if (device.backend == "CUDA") {
                        options.backend.type = engine::core::BackendType::Cuda;
                        break;
                    }
                    if (device.backend == "ROCm") {
                        options.backend.type = engine::core::BackendType::Hip;
                        break;
                    }
                    if (device.backend == "Vulkan") {
                        options.backend.type = engine::core::BackendType::Vulkan;
                        break;
                    }
                    if (device.backend == "MTL") {
                        options.backend.type = engine::core::BackendType::Metal;
                        break;
                    }
                }
            }
            if (audiocpp_tts_family == "kitten_tts2" && inputs.gpulayers > 0) {
                const auto devices = engine::core::list_backend_devices();
                const bool has_vulkan = std::any_of(devices.begin(), devices.end(), [](const auto & device) {
                    return device.backend == "Vulkan";
                });
                if (has_vulkan) {
                    // kcpp: Kitten TTS 2's hybrid-Q4 language model produces
                    // non-finite logits with ggml-vulkan. Keep this fallback at
                    // the session boundary so every Kitten component runs on
                    // the known-good CPU path; CUDA and CPU builds are unchanged.
                    options.backend.type = engine::core::BackendType::Cpu;
                    printf("Audio.cpp kitten_tts2: Vulkan is not supported; using CPU instead.\n");
                }
            }
            options.backend.device = std::max(0, inputs.kcpp_main_gpu);
            options.backend.threads = std::max(1, inputs.threads);
            if (audiocpp_tts_family == "qwen3_tts" && inputs.flash_attention) {
                options.options["qwen3_tts.perf_mode"] = "flash_attention";
            }
            audiocpp_tts_session = audiocpp_tts_model->create_task_session(
                {engine::runtime::VoiceTaskKind::Tts, engine::runtime::RunMode::Offline},
                options);
        } catch (const std::exception & error) {
            printf("\nAudio.cpp %s Load Error: %s\n", audiocpp_tts_family.c_str(), error.what());
            audiocpp_tts_session.reset();
            audiocpp_tts_model.reset();
            audiocpp_tts_loader.reset();
            return false;
        }
    }
    else if (is_ttscpp_file) {
        ttscpp_config = new generation_configuration("am_echo", 25, 1.0, 1.0, true, "", 1600, 1.0);
        ttscpp_runner = runner_from_file(modelfile_ttc, inputs.threads, ttscpp_config, true);
        if (ttscpp_runner == nullptr) {
            printf("\nTTS Load Error: Failed to initialize TTSCPP!\n");
            return false;
        }
    }
    else if(is_qwen3tts_file)
    {
        qwen3tts_allowgpu = (inputs.gpulayers>0?true:false);
        if (!qwen3tts_runner.load_models(modelfile_ttc,modelfile_cts)) {
            printf("\nQwen3TTS Load Error: %s\n", qwen3tts_runner.get_error().c_str());
            return false;
        }
    }
    else  //outetts only
    {
        llama_model_params tts_model_params = llama_model_default_params();
        llama_context_params tts_ctx_params = llama_context_default_params();

        nthreads = inputs.threads;

        tts_model_params.load_mode = LLAMA_LOAD_MODE_NONE;
        tts_model_params.n_gpu_layers = inputs.gpulayers; //offload if possible
        tts_model_params.split_mode = llama_split_mode::LLAMA_SPLIT_MODE_LAYER;
        int kcpp_parseinfo_maindevice = inputs.kcpp_main_gpu<=0?0:inputs.kcpp_main_gpu;
        tts_model_params.main_gpu = kcpp_parseinfo_maindevice;
        tts_ctx_params.n_ctx = 8192;
        tts_ctx_params.offload_kqv = true;
        tts_ctx_params.n_batch = 8192;
        tts_ctx_params.n_ubatch = 512;
        tts_ctx_params.n_threads = nthreads;
        tts_ctx_params.n_threads_batch = nthreads;
        tts_ctx_params.flash_attn_type = (inputs.flash_attention?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED);
        tts_ctx_params.kv_unified = true;

        if(devices_override.size()>0)
        {
            printf("\nOverriding with %zu devices...\n",devices_override.size()-1);
            tts_model_params.devices = devices_override.data();
        }

        llama_model * ttcmodel = llama_model_load_from_file(modelfile_ttc.c_str(), tts_model_params);
        ttc_ctx = llama_init_from_model(ttcmodel, tts_ctx_params);

        if (ttc_ctx == nullptr) {
            printf("\nTTS Load Error: Failed to initialize ttc context!\n");
            return false;
        }

        llama_model * ctsmodel = llama_model_load_from_file(modelfile_cts.c_str(), tts_model_params);

        tts_ctx_params.embeddings = true; //this requires embeddings instead
        tts_ctx_params.n_ubatch = tts_ctx_params.n_batch;
        cts_ctx = llama_init_from_model(ctsmodel, tts_ctx_params);

        if (cts_ctx == nullptr) {
            printf("\nTTS Load Error: Failed to initialize cts context!\n");
            return false;
        }

        std::vector<int> tmp = {1, 2, 3, 4};
        llama_memory_clear(llama_get_memory(ttc_ctx),true);
        auto er = llama_decode(ttc_ctx, llama_batch_get_one(tmp.data(), tmp.size()));
        if(er!=0)
        {
            printf("\nTTS Eval returned nonzero: %d\n",er);
            return false;
        }

        const llama_vocab * ttcvocab = llama_model_get_vocab(ttcmodel);
        llama_tokens testoks = common_tokenize(ttcvocab,"<|space|>",false,true);
        if (testoks.size() == 1) {
            ttsver = TTS_VER_3;
            printf("\nUsing v0.3 mode");
            //note that the final word does NOT have a space at the end.
            space_id = testoks[0];
            testoks = common_tokenize(ttcvocab,"<|audio_end|>",false,true);
            if (testoks.size() == 1) {
                code_terminate_id = testoks[0];
            }
        } else {
            ttsver = TTS_VER_2;
            printf("\nUsing v0.2 mode");
        }

        //determine offset of <|0|>
        testoks = common_tokenize(ttcvocab,"<|0|>",false,true);
        if (testoks.size() == 1) {
            cts_offset = testoks[0];
        }
    }

    printf("\nTTS Load Complete.\n");
    return true;
}

static tts_generation_outputs ttstype_generate_ttscpp(const tts_generation_inputs inputs)
{
    tts_generation_outputs output;
    if(ttscpp_runner==nullptr || ttscpp_config==nullptr)
    {
        printf("\nWarning: KCPP TTSCPP not initialized! Make sure TTS model is loaded successfully.\n");
        output.data = "";
        output.status = 0;
        return output;
    }
    int speaker_seed = inputs.speaker_seed;
    std::string voiceused = "am_echo";
    std::string prompt = inputs.prompt;
    double ttstime = 0;
    timer_start();

    std::vector<std::string> vmapper = {};
    std::vector<std::string> vpermitted = {};

    if(detectedarch=="kokoro")
    {
        vmapper = {"am_echo","af_heart","af_nicole","bm_fable","bf_isabella"};
        vpermitted = {"af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck", "am_santa", "bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable", "bm_george", "bm_lewis"};
    }
    else if(detectedarch=="dia")
    {
        vmapper = {"zac", "zoe", "jess", "leo", "mia"};
        vpermitted = {"zoe", "zac","jess", "leo", "mia", "julia", "leah"};
    }

    if(speaker_seed>=1 && speaker_seed<=5 && vmapper.size()>=5)
    {
        voiceused = vmapper[speaker_seed-1];
    }
    else if(vpermitted.size()>0)
    {
        //if we can match the voice, use it
        const std::string cspeaker = inputs.custom_speaker_voice;
        if (std::find(vpermitted.begin(), vpermitted.end(), cspeaker) != vpermitted.end()) {
            voiceused = cspeaker;
        }
    }

    if(tts_max_len>0)
    {
        prompt = TruncateToFirstNumberWords(prompt,tts_max_len);
    }

    if(ttsdebugmode==1 && !tts_is_quiet)
    {
        printf("\nUsing Speaker ID: %d, Voice: %s", speaker_seed, voiceused.c_str());
        printf("\nInput: %s\n", prompt.c_str());
    }
    ttscpp_config->voice = voiceused;

    if(!tts_is_quiet)
    {
        printf("\nTTS Generating...");
    }
    tts_response response_data;
    int errorres = generate(ttscpp_runner, prompt, &response_data, ttscpp_config);
    if(errorres==0)
    {
        ttstime = timer_check();
        printf("\nTTS Generated audio in %.2fs.\n",ttstime);
        std::vector<float> wavdat = std::vector(response_data.data, response_data.data + response_data.n_outputs);
        //audio_post_clean(wavdat);
        last_generated_audio = save_tts_audio_base64(wavdat, ttscpp_runner->sampling_rate, inputs.use_mp3);
        printf("TTS Request complete.\n");
        output.data = last_generated_audio.c_str();
        output.status = 1;
        last_generation_settings_audio_seed = 0;
        last_generation_settings_speaker_seed = speaker_seed;
        last_generation_settings_prompt = std::string(prompt);
        total_tts_gens += 1;
        return output;
    }
    else
    {
        printf("\nError: TTSCPP generation failed\n");
        output.data = "";
        output.status = 0;
        return output;
    }
}

static tts_generation_outputs ttstype_generate_outetts(const tts_generation_inputs inputs)
{
    tts_generation_outputs output;

    if(ttc_ctx==nullptr || cts_ctx==nullptr)
    {
        printf("\nWarning: KCPP TTS not initialized! Make sure both TTS and WavTokenizer models are loaded.\n");
        output.data = "";
        output.status = 0;
        return output;
    }

    std::vector<llama_token> codes;
    std::vector<llama_token> guide_tokens;
    const llama_model * model_ttc = llama_get_model(ttc_ctx);
    const llama_vocab * ttcvocab = llama_model_get_vocab(model_ttc);
    const llama_model * model_cts = llama_get_model(cts_ctx);
    const llama_vocab * ctsvocab = llama_model_get_vocab(model_cts);
    const int ttc_n_vocab = llama_vocab_n_tokens(ttcvocab);
    std::string prompt = inputs.prompt;
    std::string custom_speaker_text = inputs.custom_speaker_text;
    std::string custom_speaker_data = inputs.custom_speaker_data;
    const std::string sampletext = (custom_speaker_text=="")?process_text("but that is what it is",ttsver):process_text(custom_speaker_text,ttsver);

    // process prompt and generate voice codes
    llama_memory_clear(llama_get_memory(ttc_ctx),true);
    llama_memory_clear(llama_get_memory(cts_ctx),true);
    std::vector<llama_token> prompt_inp;
    prompt_init(prompt_inp, ttcvocab);

    int speaker_seed = inputs.speaker_seed;
    int audio_seed = inputs.audio_seed;
    if (speaker_seed <= 0 || speaker_seed==0xFFFFFFFF)
    {
        speaker_seed = (((uint32_t)time(NULL)) % 1000000u);
    }
    if (audio_seed <= 0 || audio_seed==0xFFFFFFFF)
    {
        audio_seed = (((uint32_t)time(NULL)) % 1000000u);
    }
    if(ttsdebugmode==1 && !tts_is_quiet)
    {
        printf("\nUsing Speaker Seed: %d", speaker_seed);
        printf("\nUsing Audio Seed: %d", audio_seed);
    }

    std::mt19937 tts_rng(audio_seed);
    std::mt19937 speaker_rng(speaker_seed);


    int n_decode = 0;
    int n_predict = 2048; //will be updated later
    bool next_token_uses_guide_token = true;

    // convert the input text into the necessary format expected by OuteTTS
    std::string prompt_clean = process_text(prompt,ttsver);
    bool empty_check = (process_text(prompt,TTS_VER_2).size()==0); //if there is no audio, will crash, so prevent that

    //further clean it by keeping only the last 300 words
    prompt_clean = trim_words(prompt_clean,(ttsver==TTS_VER_3?"<|space|>":"<|text_sep|>"),300);

    if(empty_check)
    {
        //no input
         if(!tts_is_quiet)
        {
            printf("\nTTS sent empty input.\n");
            last_generated_audio = "";
            output.data = last_generated_audio.c_str();
            output.status = 1;
            return output;
        }
    }

    double ttstime = 0;
    timer_start();


    if(!tts_is_quiet && ttsdebugmode==1)
    {
        printf("\nInput: %s\n", prompt_clean.c_str());
    }

    llama_token newlineid = common_tokenize(ttcvocab,"\n",false,true)[0];

    //2 passes. first pass, we generate the speaker voice if required, then cache it for reuse
    //second pass, we use the speaker snipper to align output voice to match the desired speaker
    if(speaker_seed>0) //first pass
    {
        //if we have a cached speaker, reuse it
        if(last_speaker_seed==speaker_seed && !last_speaker_codes.empty() && custom_speaker_data==last_speaker_data)
        {
            //able to proceed, do nothing
            if(!tts_is_quiet && ttsdebugmode==1)
            {
                printf("\nReuse speaker ID=%d (%zu tokens)...", last_speaker_seed, last_speaker_codes.size());
            }
        } else if (custom_speaker_data!="" && custom_speaker_text!="") { //custom speaker json
            std::string speaker = format_audiotokens(custom_speaker_data,ttsver);
            last_speaker_codes = common_tokenize(ttcvocab, speaker, false, true);
            last_speaker_seed = speaker_seed;
            if(!tts_is_quiet && ttsdebugmode==1)
            {
                printf("\nCustom Speaker JSON seed=%d (%zu tokens)...", last_speaker_seed, last_speaker_codes.size());
            }
        } else if (speaker_seed>=1 && speaker_seed<=5){ //special seeds
            std::string speaker = "";
            switch(speaker_seed)
            {
                case 1:
                speaker = format_audiotokens("but<|t_0.31|><|code_start|><|1023|><|1474|><|17|><|121|><|1362|><|744|><|438|><|1319|><|744|><|1419|><|1246|><|923|><|1338|><|406|><|939|><|975|><|1491|><|965|><|1212|><|248|><|794|><|464|><|830|><|code_end|>\nthat<|t_0.13|><|code_start|><|1578|><|1773|><|660|><|1074|><|221|><|1803|><|142|><|914|><|798|><|485|><|code_end|>\nis<|t_0.11|><|code_start|><|737|><|794|><|1288|><|182|><|895|><|1653|><|448|><|471|><|code_end|>\nwhat<|t_0.12|><|code_start|><|1734|><|1306|><|779|><|490|><|525|><|1028|><|37|><|1633|><|1353|><|code_end|>\nit<|t_0.09|><|code_start|><|1343|><|898|><|270|><|1035|><|94|><|1409|><|388|><|code_end|>\nis<|t_0.23|><|code_start|><|694|><|695|><|577|><|692|><|1047|><|388|><|28|><|905|><|1155|><|50|><|1629|><|1775|><|1711|><|1729|><|404|><|1027|><|344|><|code_end|>",ttsver);
                break;
                case 2:
                speaker = format_audiotokens("but<|t_0.45|><|code_start|><|920|><|1824|><|1138|><|1387|><|1096|><|1712|><|1642|><|810|><|1685|><|620|><|954|><|584|><|23|><|1467|><|509|><|659|><|1598|><|465|><|567|><|1440|><|3|><|476|><|740|><|288|><|419|><|1440|><|1477|><|254|><|25|><|811|><|882|><|476|><|246|><|246|><|code_end|>\nthat<|t_0.17|><|code_start|><|419|><|1690|><|208|><|1044|><|300|><|1100|><|375|><|1222|><|371|><|1045|><|637|><|1719|><|314|><|code_end|>\nis<|t_0.12|><|code_start|><|319|><|1131|><|794|><|1103|><|1296|><|1615|><|1587|><|233|><|863|><|code_end|>\nwhat<|t_0.16|><|code_start|><|793|><|902|><|391|><|946|><|437|><|95|><|1133|><|110|><|58|><|853|><|1283|><|449|><|code_end|>\nit<|t_0.12|><|code_start|><|774|><|239|><|974|><|213|><|1095|><|1612|><|101|><|1569|><|882|><|code_end|>\nis<|t_0.32|><|code_start|><|1131|><|529|><|1144|><|774|><|1114|><|483|><|693|><|648|><|1112|><|1470|><|1112|><|319|><|1294|><|1417|><|1660|><|729|><|1789|><|1413|><|1728|><|554|><|273|><|736|><|640|><|1549|><|code_end|>",ttsver);
                break;
                case 3:
                speaker = format_audiotokens("but<|t_0.21|><|code_start|><|348|><|1776|><|1620|><|1262|><|118|><|288|><|258|><|1407|><|1331|><|1102|><|664|><|1300|><|1647|><|1536|><|71|><|23|><|code_end|>\nthat<|t_0.19|><|code_start|><|3|><|1740|><|1253|><|1122|><|549|><|715|><|718|><|657|><|1136|><|1247|><|517|><|1333|><|815|><|634|><|code_end|>\nis<|t_0.12|><|code_start|><|1330|><|839|><|753|><|1826|><|1602|><|50|><|1441|><|889|><|948|><|code_end|>\nwhat<|t_0.16|><|code_start|><|899|><|869|><|250|><|894|><|876|><|1471|><|1308|><|1436|><|1328|><|1700|><|1425|><|1330|><|code_end|>\nit<|t_0.12|><|code_start|><|1027|><|1162|><|1344|><|1170|><|86|><|1562|><|1575|><|176|><|1186|><|code_end|>\nis<|t_0.25|><|code_start|><|361|><|1533|><|1697|><|903|><|333|><|1232|><|1337|><|1611|><|1196|><|0|><|1328|><|1245|><|1718|><|1635|><|1616|><|1599|><|1363|><|962|><|328|><|code_end|>",ttsver);
                break;
                case 4:
                speaker = format_audiotokens("but<|t_0.20|><|code_start|><|686|><|1288|><|1251|><|1428|><|481|><|702|><|1812|><|829|><|81|><|756|><|76|><|104|><|952|><|1723|><|1632|><|code_end|>\nthat<|t_0.20|><|code_start|><|1006|><|1067|><|1614|><|1810|><|887|><|43|><|1192|><|106|><|400|><|43|><|730|><|660|><|186|><|87|><|467|><|code_end|>\nis<|t_0.27|><|code_start|><|648|><|1625|><|9|><|685|><|243|><|106|><|996|><|990|><|228|><|809|><|1009|><|2|><|806|><|1325|><|1332|><|1766|><|202|><|725|><|416|><|822|><|code_end|>\nwhat<|t_0.36|><|code_start|><|1287|><|328|><|1241|><|1661|><|1651|><|1708|><|1740|><|1685|><|1715|><|1787|><|1381|><|197|><|1769|><|525|><|1000|><|234|><|364|><|115|><|212|><|632|><|1153|><|228|><|73|><|1002|><|1800|><|1277|><|1117|><|code_end|>\nit<|t_0.40|><|code_start|><|1830|><|1199|><|1282|><|1163|><|1195|><|1752|><|1092|><|1481|><|1003|><|513|><|1639|><|1805|><|1485|><|1645|><|195|><|1464|><|181|><|195|><|123|><|87|><|433|><|878|><|170|><|1265|><|375|><|1708|><|1739|><|1519|><|1185|><|1099|><|code_end|>\nis<|t_0.76|><|code_start|><|1748|><|1422|><|276|><|1337|><|1322|><|1519|><|1779|><|1067|><|1724|><|891|><|1205|><|1419|><|1144|><|1667|><|591|><|1003|><|1543|><|566|><|1390|><|426|><|1824|><|182|><|1138|><|52|><|129|><|1056|><|155|><|1056|><|1298|><|919|><|155|><|125|><|500|><|1022|><|571|><|315|><|400|><|100|><|617|><|295|><|757|><|324|><|592|><|1298|><|1310|><|57|><|876|><|1175|><|1353|><|1770|><|1649|><|1828|><|1637|><|362|><|1744|><|884|><|1027|><|code_end|>",ttsver);
                break;
                case 5:
                speaker = format_audiotokens("but<|t_0.68|><|code_start|><|1761|><|1164|><|1543|><|1677|><|1120|><|1634|><|1496|><|1639|><|1717|><|1306|><|1016|><|1713|><|976|><|1474|><|1817|><|976|><|1595|><|1255|><|584|><|1440|><|1121|><|287|><|91|><|44|><|246|><|160|><|1233|><|247|><|776|><|44|><|246|><|12|><|1352|><|866|><|168|><|71|><|246|><|246|><|804|><|933|><|168|><|193|><|44|><|1663|><|1097|><|411|><|1393|><|1326|><|21|><|342|><|118|><|code_end|>\nthat<|t_0.17|><|code_start|><|220|><|1750|><|1160|><|260|><|1738|><|300|><|291|><|989|><|147|><|1150|><|947|><|803|><|930|><|code_end|>\nis<|t_0.15|><|code_start|><|798|><|1632|><|412|><|1084|><|1166|><|1014|><|416|><|1637|><|415|><|1|><|1660|><|code_end|>\nwhat<|t_0.21|><|code_start|><|1412|><|707|><|572|><|1092|><|898|><|673|><|770|><|1787|><|994|><|983|><|1096|><|221|><|924|><|1323|><|1726|><|387|><|code_end|>\nit<|t_0.12|><|code_start|><|798|><|665|><|513|><|695|><|1410|><|337|><|237|><|1717|><|1353|><|code_end|>\nis<|t_0.24|><|code_start|><|1355|><|1084|><|65|><|1422|><|674|><|1280|><|940|><|1752|><|396|><|1431|><|1761|><|957|><|1440|><|634|><|333|><|1627|><|821|><|788|><|code_end|>",ttsver);
                break;
            }
            last_speaker_codes = common_tokenize(ttcvocab, speaker, false, true);
            last_speaker_seed = speaker_seed;
            if(!tts_is_quiet && ttsdebugmode==1)
            {
                printf("\nSpecial ID=%d (%zu tokens)...", last_speaker_seed, last_speaker_codes.size());
            }
        } else {
            //generate the voice texture of our new speaker
            last_speaker_codes.clear();
            guide_tokens = prepare_guide_tokens(ttcvocab,sampletext,ttsver);
            if(!tts_is_quiet && ttsdebugmode==1)
            {
                printf("\nGuide Tokens (%zu tokens):\n", guide_tokens.size());
                const std::string inp_txt = common_detokenize(ttc_ctx, guide_tokens, true);
                printf("%s,", inp_txt.c_str());
                printf("\n");
            }
            prompt_add(prompt_inp, ttcvocab, sampletext, false, true);
            prompt_add(prompt_inp, ttcvocab, "<|text_end|>\n<|audio_start|>\n", false, true);
            if(!tts_is_quiet && ttsdebugmode==1)
            {
                printf("\nPrepare new speaker (%zu input tokens)...\n", prompt_inp.size());
                print_tok_vec(prompt_inp);
            }
            kcpp_embd_batch tts_batch = kcpp_embd_batch(prompt_inp, 0, false, false);
            auto evalok = (llama_decode(ttc_ctx, tts_batch.batch)==0);
            if (!evalok) {
                printf("\nError: TTS prompt batch processing failed\n");
                output.data = "";
                output.status = 0;
                return output;
            }

            while (n_decode <= n_predict)
            {
                float * logits = llama_get_logits(ttc_ctx);

                //use creative settings to generate speakers
                const int topk = 20;
                const float top_p = 1.0f;
                const float temp = 1.2f;
                llama_token new_token_id = kcpp_quick_sample(logits,ttc_n_vocab,std::vector<int32_t>(),1.0,top_p,topk,temp,speaker_rng);

                //guide tokens help prevent hallucinations by forcing the TTS to use the correct word
                if(next_token_uses_guide_token && !llama_vocab_is_control(ttcvocab, new_token_id) && !llama_vocab_is_eog(ttcvocab, new_token_id))
                {
                    if(!guide_tokens.empty())
                    {
                        llama_token guide_token = guide_tokens[0];
                        guide_tokens.erase(guide_tokens.begin());
                        new_token_id = guide_token; //ensure correct word fragment is used
                    } else {
                        n_decode = n_predict; //stop generation
                    }
                }

                //this is the token id that always precedes a new word
                next_token_uses_guide_token = (new_token_id == newlineid);
                last_speaker_codes.push_back(new_token_id);

                // is it an end of generation? -> mark the stream as finished
                if (llama_vocab_is_eog(ttcvocab, new_token_id) || n_decode >= n_predict) {
                    break;
                }

                n_decode += 1;
                std::vector<llama_token> next = {new_token_id};
                llama_batch batch = llama_batch_get_one(next.data(), next.size());

                // evaluate the current batch with the transformer model
                if (llama_decode(ttc_ctx, batch)) {
                    printf("\nError: TTS code generation failed!\n");
                    output.data = "";
                    output.status = 0;
                    return output;
                }
            }

            //trim everything after final <|code_end|> for v2, or <|audio_end|> offset-1 replaced with <|space|> for v3
            auto it = std::find(last_speaker_codes.rbegin(), last_speaker_codes.rend(), code_terminate_id);
            if (it != last_speaker_codes.rend()) {
                // Erase elements after the found token (inclusive)
                last_speaker_codes.erase(it.base(), last_speaker_codes.end());
                if(ttsver==TTS_VER_3 && last_speaker_codes.size()>2)
                {
                    last_speaker_codes.pop_back();
                    last_speaker_codes.pop_back();
                    last_speaker_codes.push_back(space_id);
                }
            }
            last_speaker_seed = speaker_seed;
            if(!tts_is_quiet && ttsdebugmode==1)
            {
                printf("\nNew speaker ID=%d created (%zu tokens)...", last_speaker_seed, last_speaker_codes.size());
                const std::string inp_txt = common_detokenize(ttc_ctx, last_speaker_codes, true);
                printf("\n%s\n", inp_txt.c_str());
            }
        }
        guide_tokens.clear();
        llama_memory_clear(llama_get_memory(ttc_ctx),true);
        prompt_init(prompt_inp, ttcvocab);
        next_token_uses_guide_token = true;
    }
    last_speaker_data = custom_speaker_data;

    //second pass: add the speaker before the actual prompt
    guide_tokens = prepare_guide_tokens(ttcvocab,prompt_clean,ttsver);
    if(!tts_is_quiet && ttsdebugmode==1)
    {
        printf("\nGuide Tokens (%zu tokens):\n", guide_tokens.size());
        const std::string inp_txt = common_detokenize(ttc_ctx, guide_tokens, true);
        printf("%s", inp_txt.c_str());
        printf("\n");
    }
    if(speaker_seed > 0)
    {
        prompt_clean = sampletext + (ttsver==TTS_VER_3?"<|space|>":"<|text_sep|>") + prompt_clean;
    }
    prompt_add(prompt_inp, ttcvocab, prompt_clean, false, true);

    if(!tts_is_quiet)
    {
        printf("\nTTS Processing (%zu input tokens)...\n", prompt_inp.size());
    }

    prompt_add(prompt_inp, ttcvocab, "<|text_end|>\n<|audio_start|>\n", false, true);

    if(!last_speaker_codes.empty() && speaker_seed > 0) //apply speaker voice output
    {
        prompt_add(prompt_inp, last_speaker_codes);
        prompt_add(prompt_inp, ttcvocab, "\n", false, true);
    }

    if(!tts_is_quiet && ttsdebugmode==1)
    {
        printf("\nDUMP TTS PROMPT (%zu tokens):\n", prompt_inp.size());
        print_tok_vec(prompt_inp);
        const std::string inp_txt = common_detokenize(ttc_ctx, prompt_inp, true);
        printf("\n%s\n", inp_txt.c_str());
    }

    //create batch with tokens for decoding prompt processing
    kcpp_embd_batch tts_batch = kcpp_embd_batch(prompt_inp, 0, false, false);

    auto evalok = (llama_decode(ttc_ctx, tts_batch.batch)==0);
    if (!evalok) {
        printf("\nError: TTS prompt batch processing failed\n");
        output.data = "";
        output.status = 0;
        return output;
    }

    // main loop
    n_decode = 0;
    n_predict = 4096; //max 4096 tokens

    while (n_decode <= n_predict)
    {
        float * logits = llama_get_logits(ttc_ctx);

        //use predictable settings to generate voice
        const int topk = 4;
        const float temp = 0.75f;
        const float top_p = 1.0f;
        llama_token new_token_id = kcpp_quick_sample(logits,ttc_n_vocab,std::vector<int32_t>(),1.0,top_p,topk,temp,speaker_rng);

        //guide tokens help prevent hallucinations by forcing the TTS to use the correct word
        if(next_token_uses_guide_token && !llama_vocab_is_control(ttcvocab, new_token_id) && !llama_vocab_is_eog(ttcvocab, new_token_id))
        {
            if(!guide_tokens.empty())
            {
                llama_token guide_token = guide_tokens[0];
                guide_tokens.erase(guide_tokens.begin());
                new_token_id = guide_token; //ensure correct word fragment is used
            } else {
                n_decode = n_predict; //end generation
            }
        }

        //this is the token id that always precedes a new word
        next_token_uses_guide_token = (new_token_id == newlineid);
        codes.push_back(new_token_id);

        // is it an end of generation? -> mark the stream as finished
        if (llama_vocab_is_eog(ttcvocab, new_token_id) || n_decode >= n_predict) {
            break;
        }

        n_decode += 1;
        std::vector<llama_token> next = {new_token_id};
        llama_batch batch = llama_batch_get_one(next.data(), next.size());

        // evaluate the current batch with the transformer model
        if (llama_decode(ttc_ctx, batch)) {
            printf("\nError: TTS code generation failed!\n");
            output.data = "";
            output.status = 0;
            return output;
        }
        if(!tts_is_quiet)
        {
            printf("\rTTS Generating (%d outputs)", n_decode);
        }
    }

    if(!tts_is_quiet && ttsdebugmode==1)
    {
        const std::string inp_txt = common_detokenize(ttc_ctx, codes, true);
        printf("\nGenerated %zu Codes: '%s'\n",codes.size(), inp_txt.c_str());
    }

    // remove all non-audio tokens (i.e. < 151672 || > 155772)
    codes.erase(std::remove_if(codes.begin(), codes.end(), [](llama_token t) { return t < cts_offset || t > (cts_offset+4100); }), codes.end());

    for (auto & token : codes) {
        token -= cts_offset;
    }

    const int n_codes = codes.size();
    if(n_codes<=1)
    {
        printf("\nWarning: No Audio Tokens Produced!\n");
        last_generated_audio = "";
        output.data = last_generated_audio.c_str();
        output.status = 1;
        return output;
    }
    kcpp_embd_batch codebatch = kcpp_embd_batch(codes,0,false,true);
    printf("\nRunning Vocoder (%zu AudioTokens)", codes.size());

    if (llama_encode(cts_ctx, codebatch.batch) != 0) {
        printf("\nError: TTS vocoder generation failed!\n");
        output.data = "";
        output.status = 0;
        return output;
    }
    else
    {
        // spectral operations
        const int n_embd = llama_model_n_embd_out(model_cts);
        const float * embd = llama_get_embeddings(cts_ctx);
        std::vector<float> audio = embd_to_audio(embd, n_codes, n_embd, nthreads);

        const int n_sr = 24000; // original sampling rate
        const int t_sr = 24000; //final target sampling rate

        // zero out first x seconds depending on whether its seeded
        const int cutout = t_sr/4;

        //audio = resample_wav(audio,n_sr,t_sr); //resample to 16k

        if(audio.size()>cutout+16)
        {
            for (int i = 0; i < cutout; ++i) {
                audio[i] = 0.0f;
            }
            //add some silence at the end
            for (int i = 0; i < cutout*2; ++i) {
                audio.push_back(0.0f);
            }
        }
        else
        {
            printf("\nWarning: TTS vocoder generated nothing!\n");
            last_generated_audio = "";
            output.data = last_generated_audio.c_str();
            output.status = 1;
            return output;
        }

        ttstime = timer_check();
        printf("\nTTS Generated %d audio tokens in %.2fs.\n",(int) codes.size(),ttstime);
        last_generated_audio = save_tts_audio_base64(audio, t_sr, inputs.use_mp3);
        printf("TTS Request complete.\n");

        output.data = last_generated_audio.c_str();
        output.status = 1;

        last_generation_settings_audio_seed = inputs.audio_seed;
        last_generation_settings_speaker_seed = inputs.speaker_seed;
        last_generation_settings_prompt = std::string(prompt);
        total_tts_gens += 1;

        return output;
    }
}

static tts_generation_outputs ttstype_generate_llamacpp(const tts_generation_inputs inputs)
{
    tts_generation_outputs output;
    output.data = "";
    output.status = 0;
    if (!llamacpp_tts_model || !llamacpp_tts_ctx || !llamacpp_tts_mctx ||
        !llamacpp_tts_generator || !llamacpp_tts_generator->valid()) {
        printf("\nWarning: llama.cpp TTS is not initialized.\n");
        return output;
    }

    try {
        std::string text = inputs.prompt != nullptr ? inputs.prompt : "";
        if (tts_max_len > 0) {
            text = TruncateToFirstNumberWords(text, tts_max_len);
        }
        std::string language = inputs.language != nullptr ? inputs.language : "";
        std::string requested_voice = inputs.custom_speaker_voice != nullptr
            ? inputs.custom_speaker_voice : "";
        const auto info = mtmd_gen_audio_get_info(llamacpp_tts_mctx.get());
        if (info.type == MTMD_GEN_AUDIO_TYPE_KOKORO &&
            (language == "en" || language == "auto")) {
            // Kokoro distinguishes en-us/en-gb and otherwise infers English
            // from the selected voice. KoboldCpp's API default is plain "en".
            language.clear();
        }

        mtmd::bitmap_ptr speaker;
        const bool supports_reference_audio =
            info.type == MTMD_GEN_AUDIO_TYPE_QWEN3TTS ||
            info.type == MTMD_GEN_AUDIO_TYPE_POCKETTTS ||
            info.type == MTMD_GEN_AUDIO_TYPE_CHATTERBOX ||
            info.type == MTMD_GEN_AUDIO_TYPE_DRAMA3 ||
            info.type == MTMD_GEN_AUDIO_TYPE_ZONOS3 ||
            info.type == MTMD_GEN_AUDIO_TYPE_FISH_S2 ||
            info.type == MTMD_GEN_AUDIO_TYPE_VOXCPM2;
        const std::string encoded_reference = inputs.reference_audio != nullptr
            ? inputs.reference_audio : "";
        if (!encoded_reference.empty() && supports_reference_audio) {
            const auto media = kcpp_base64_decode(encoded_reference);
            const auto wrapper = mtmd_helper_bitmap_init_from_buf(
                llamacpp_tts_mctx.get(), media.data(), media.size(), false,
                mtmd_helper_init_opt_default());
            if (wrapper.video_ctx != nullptr) {
                mtmd_helper_video_free(wrapper.video_ctx);
            }
            if (wrapper.bitmap == nullptr || !mtmd_bitmap_is_audio(wrapper.bitmap)) {
                if (wrapper.bitmap != nullptr) {
                    mtmd_bitmap_free(wrapper.bitmap);
                }
                throw std::runtime_error("could not decode the reference audio");
            }
            speaker.reset(wrapper.bitmap);
        }

        std::string selected_voice;
        if (info.n_voices > 0 && !speaker) {
            for (int32_t i = 0; i < info.n_voices; ++i) {
                const char * name = mtmd_gen_audio_voice_name(llamacpp_tts_mctx.get(), i);
                if (name != nullptr && requested_voice == name) {
                    selected_voice = name;
                    break;
                }
            }
            if (selected_voice.empty() && !requested_voice.empty()) {
                const std::string suffix = "_" + requested_voice;
                for (int32_t i = 0; i < info.n_voices; ++i) {
                    const char * name = mtmd_gen_audio_voice_name(llamacpp_tts_mctx.get(), i);
                    const std::string candidate = name != nullptr ? name : "";
                    if (candidate.size() > suffix.size() &&
                        candidate.compare(candidate.size() - suffix.size(), suffix.size(), suffix) == 0) {
                        selected_voice = candidate;
                        break;
                    }
                }
            }
            if (selected_voice.empty() && info.type == MTMD_GEN_AUDIO_TYPE_KOKORO &&
                inputs.speaker_seed >= 1 && inputs.speaker_seed <= 5) {
                static const std::vector<std::string> legacy_kokoro_voices = {
                    "am_echo", "af_heart", "af_nicole", "bm_fable", "bf_isabella"};
                const std::string & legacy_voice = legacy_kokoro_voices[inputs.speaker_seed - 1];
                for (int32_t i = 0; i < info.n_voices; ++i) {
                    const char * name = mtmd_gen_audio_voice_name(llamacpp_tts_mctx.get(), i);
                    if (name != nullptr && legacy_voice == name) {
                        selected_voice = name;
                        break;
                    }
                }
            }
            if (selected_voice.empty()) {
                const int64_t seed = std::max(1, inputs.speaker_seed);
                const int32_t index = static_cast<int32_t>((seed - 1) % info.n_voices);
                const char * name = mtmd_gen_audio_voice_name(llamacpp_tts_mctx.get(), index);
                if (name != nullptr) {
                    selected_voice = name;
                }
            }
            speaker.reset(mtmd_gen_audio_get_voice(
                llamacpp_tts_mctx.get(), selected_voice.c_str()));
            if (!speaker) {
                throw std::runtime_error("could not select a model voice");
            }
        }

        std::string prompt = common_chat_get_tts_prompt(
            llamacpp_tts_templates.get(), text, language, selected_voice,
            [&](const std::string & word) {
                char buf[512];
                return mtmd_gen_audio_g2p(llamacpp_tts_mctx.get(), word.c_str(), buf, sizeof(buf)) > 0
                    ? std::string(buf) : std::string();
            });
        if (prompt.empty()) {
            prompt = text;
        }

        int audio_seed = inputs.audio_seed;
        if (audio_seed <= 0 || static_cast<uint32_t>(audio_seed) == UINT32_MAX) {
            audio_seed = static_cast<int>(static_cast<uint32_t>(time(nullptr)) % 1000000U);
        }
        common_params_sampling sampling;
        sampling.seed = static_cast<uint32_t>(audio_seed);
        common_sampler_ptr sampler(common_sampler_init(llamacpp_tts_model, sampling));
        if (!sampler) {
            throw std::runtime_error("could not initialize the sampler");
        }

        mtmd_helper::gen_audio::inp inp;
        inp.set_prompt(std::move(prompt));
        inp.set_lang(language);
        inp.set_speaker_ref(std::move(speaker));
        std::string reference_text = inputs.reference_text != nullptr ? inputs.reference_text : "";
        if (reference_text.empty() && inputs.custom_speaker_text != nullptr) {
            reference_text = inputs.custom_speaker_text;
        }
        inp.set_speaker_ref_text(std::move(reference_text));
        inp.data.seq_id = 0;
        inp.data.seed = static_cast<uint32_t>(audio_seed);
        inp.data.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;

        if (!tts_is_quiet) {
            printf("\nTTS Generating with llama.cpp%s%s...",
                selected_voice.empty() ? "" : " voice ", selected_voice.c_str());
        }
        timer_start();
        // KoboldCpp keeps the TTS context alive across requests. Upstream's
        // llama-tts CLI is single-shot, and some libmtmd pipelines (notably
        // Qwen3-TTS) therefore expect their caller to provide a fresh sequence
        // rather than clearing sequence 0 in set_input().
        llama_memory_clear(llama_get_memory(llamacpp_tts_ctx), true);
        llama_synchronize(llamacpp_tts_ctx);
        if (llamacpp_tts_generator->set_input(inp.get()) != 0) {
            throw std::runtime_error("set_input failed");
        }
        for (;;) {
            const int32_t remaining = llamacpp_tts_generator->step_prompt(
                static_cast<int32_t>(llama_n_batch(llamacpp_tts_ctx)));
            if (remaining < 0) {
                throw std::runtime_error("prompt processing failed");
            }
            if (remaining == 0) {
                break;
            }
        }

        llama_token sampled = common_sampler_sample(sampler.get(), llamacpp_tts_ctx, -1);
        common_sampler_accept(sampler.get(), sampled, true);
        const float * h_state = llama_get_embeddings_ith(llamacpp_tts_ctx, -1);
        bool stop = false;
        int n_frames = 0;
        const int max_frames = llamacpp_tts_generator->max_frames(0);
        while (!stop && n_frames < max_frames) {
            const float * h_next = nullptr;
            if (llamacpp_tts_generator->step_gen(sampled, h_state, &h_next, &stop) != 0) {
                throw std::runtime_error("audio frame generation failed");
            }
            if (h_next == nullptr) {
                break;
            }
            ++n_frames;
            h_state = h_next;
            sampled = common_sampler_sample(sampler.get(), llamacpp_tts_ctx, -1);
            common_sampler_accept(sampler.get(), sampled, true);
        }

        int32_t sample_rate = 0;
        const char * data = nullptr;
        size_t data_len = 0;
        if (llamacpp_tts_generator->get_output(&sample_rate, &data, &data_len) != 0 ||
            data == nullptr || data_len == 0 || data_len % sizeof(float) != 0) {
            throw std::runtime_error("audio output failed");
        }
        const float * pcm = reinterpret_cast<const float *>(data);
        std::vector<float> audio(pcm, pcm + data_len / sizeof(float));
        last_generated_audio = save_tts_audio_base64(audio, sample_rate, inputs.use_mp3);
        printf("\nTTS Generated audio in %.2fs.\nTTS Request complete.\n", timer_check());
        output.data = last_generated_audio.c_str();
        output.status = 1;
        last_generation_settings_audio_seed = audio_seed;
        last_generation_settings_speaker_seed = inputs.speaker_seed;
        last_generation_settings_prompt = text;
        total_tts_gens += 1;
        return output;
    } catch (const std::exception & error) {
        printf("\nllama.cpp TTS Generation Error: %s\n", error.what());
        return output;
    }
}

static tts_generation_outputs ttstype_generate_qwen3tts(const tts_generation_inputs inputs)
{
    tts_generation_outputs output;

    if(!qwen3tts_runner.is_loaded())
    {
        printf("\nWarning: KCPP TTS not initialized! Make sure both TTS and WavTokenizer models are loaded.\n");
        output.data = "";
        output.status = 0;
        return output;
    }
    else
    {
        double ttstime = 0;
        timer_start();

        qwen3_tts::tts_result result;
        std::string prompt = inputs.prompt;
        qwen3_tts::tts_params qwen3tts_params;
        std::string custom_reference_audio_str = inputs.reference_audio;
        std::vector<float> custom_reference_audio_pcmf32;
        std::string speaker_instruction = inputs.speaker_instruction;
        std::string ttslanguage = inputs.language;

        int speakerID = inputs.speaker_seed;
        //{"aiden":2861, "dylan":2878, "eric":2875, "ono_anna":2873,"ryan":3061, "serena":3066, "sohee":2864, "uncle_fu":3010, "vivian":3065}
        int speakermap[] = {2861,3066,2873,3061,2864,2875,2878,3065,3010};

        if (speakerID > 0 && speakerID <= 9) {
            speakerID = speakermap[speakerID-1];
        } else {
            speakerID = -1;
        }

        int audio_seed = inputs.audio_seed;
        if (audio_seed <= 0 || audio_seed==0xFFFFFFFF)
        {
            audio_seed = (((uint32_t)time(NULL)) % 1000000u);
        }

        if(ttsdebugmode==1 && !tts_is_quiet)
        {
            printf("\nUsing Audio Seed: %d, SpeakerID: %d", audio_seed, speakerID);
        }
        qwen3tts_runner.set_seed(audio_seed);
        qwen3tts_runner.set_language(ttslanguage);

        if(custom_reference_audio_str!="")
        {
            std::vector<uint8_t> media_data_buffer = kcpp_base64_decode(custom_reference_audio_str);

            //qwen3tts uses 24khz
            bool ok = kcpp_decode_audio_from_buf(media_data_buffer.data(), media_data_buffer.size(), 24000, custom_reference_audio_pcmf32);
            if (!ok) {
                printf("\nError: Cannot read input audio file.\n");
                output.data = "";
                output.status = 0;
                return output;
            }
        }

        if(!tts_is_quiet)
        {
            printf("\nTTS Generating...");
        }
        if(ttsdebugmode==1 && !tts_is_quiet)
        {
            qwen3tts_params.print_progress = true;
        }

        bool has_speaker_enc = qwen3tts_runner.load_speaker_enc();

        if (speaker_instruction!="" || custom_reference_audio_pcmf32.empty() || !has_speaker_enc) {
            if (speaker_instruction != "" && !tts_is_quiet) {
                printf("\nApply VoiceDesign Instruction: %s", speaker_instruction.c_str());
            }
            result = qwen3tts_runner.synthesize(prompt, speaker_instruction, speakerID, qwen3tts_params);
        } else {
            std::size_t reuse_hash_value = std::hash<std::string>{}(custom_reference_audio_str);

            std::string msg = "\nUsing reference voice...\n";
            printf("%s",msg.c_str());
            result = qwen3tts_runner.synthesize_with_voice(prompt, custom_reference_audio_pcmf32.data(),custom_reference_audio_pcmf32.size(), qwen3tts_params, reuse_hash_value);
        }

        if (!result.success) {
            printf("\nError: TTS vocoder generation failed : %s\n", result.error_msg.c_str());
            output.data = "";
            output.status = 0;
            return output;
        }

        ttstime = timer_check();
        printf("\nTTS Generated audio in %.2fs.\n",ttstime);
        last_generated_audio = save_tts_audio_base64(result.audio, result.sample_rate, inputs.use_mp3);
        printf("TTS Request complete.\n");
        output.data = last_generated_audio.c_str();
        output.status = 1;
        last_generation_settings_audio_seed = inputs.audio_seed;
        last_generation_settings_speaker_seed = 0;
        last_generation_settings_prompt = std::string(prompt);
        total_tts_gens += 1;
        return output;

    }
}

static const std::map<std::string, std::string> & kitten_tts_voice_aliases()
{
    static const std::map<std::string, std::string> aliases = {
        {"kobo", "Frank"},
        {"cheery", "Rosie"},
        {"sleepy", "Willow"},
        {"shouty", "Otis"},
        {"chatty", "Iris"},
    };
    return aliases;
}

static void parse_audiocpp_request_options(
    const tts_generation_inputs & inputs,
    std::unordered_map<std::string, std::string> & options,
    std::string * requested_voice = nullptr)
{
    const std::string json = inputs.audiocpp_extra_params_json != nullptr
        ? inputs.audiocpp_extra_params_json : "";
    if (json.empty()) {
        return;
    }
    const auto parsed = engine::io::json::parse(json);
    if (!parsed.is_object()) {
        throw std::runtime_error("Audio.cpp request options must be a JSON object");
    }
    for (const auto & [key, value] : parsed.as_object()) {
        if (key == "__kcpp_voice") {
            if (requested_voice != nullptr && value.is_string()) {
                *requested_voice = value.as_string();
            }
        } else if (audiocpp_tts_family != "tiny_voca" &&
                   (key == "speed" || key == "semitone_shift" || key == "pitch_shift" || key == "pitch_range")) {
            // Other model contracts may reject these speech options.
            continue;
        } else if (value.is_string()) {
            options[key] = value.as_string();
        } else if (value.is_number()) {
            options[key] = engine::io::json::stringify_number(value.as_number());
        } else if (value.is_bool()) {
            options[key] = value.as_bool() ? "true" : "false";
        }
    }
}

static bool audiocpp_requires_reference_text(const tts_generation_inputs & inputs)
{
    if (!is_audiocpp_tts || inputs.reference_audio == nullptr || inputs.reference_audio[0] == '\0' ||
        (inputs.reference_text != nullptr && inputs.reference_text[0] != '\0') ||
        (inputs.custom_speaker_text != nullptr && inputs.custom_speaker_text[0] != '\0')) {
        return false;
    }

    std::unordered_map<std::string, std::string> options;
    std::string requested_voice;
    parse_audiocpp_request_options(inputs, options, &requested_voice);

    if (audiocpp_tts_family == "kitten_tts2") {
        std::transform(requested_voice.begin(), requested_voice.end(), requested_voice.begin(),
            [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        if (kitten_tts_voice_aliases().find(requested_voice) != kitten_tts_voice_aliases().end()) {
            return false;
        }
    }
    if (audiocpp_tts_family == "breeze_tts" || audiocpp_tts_family == "fish_audio" ||
        audiocpp_tts_family == "kitten_tts2" || audiocpp_tts_family == "omnivoice") {
        return true;
    }
    if (audiocpp_tts_family == "cosyvoice3") {
        const auto mode = options.find("template_name");
        return mode != options.end() && mode->second == "zero_shot";
    }
    if (audiocpp_tts_family == "qwen3_tts") {
        const auto mode = options.find("x_vector_only_mode");
        return mode != options.end() &&
            !engine::runtime::parse_bool_option(mode->second, "x_vector_only_mode");
    }
    return false;
}

bool ttstype_requires_reference_text(const tts_generation_inputs inputs)
{
    try {
        return audiocpp_requires_reference_text(inputs);
    } catch (...) {
        return false;
    }
}

static tts_generation_outputs ttstype_generate_audiocpp(const tts_generation_inputs inputs)
{
    tts_generation_outputs output;
    auto * offline = audiocpp_tts_session
        ? dynamic_cast<engine::runtime::IOfflineVoiceTaskSession *>(audiocpp_tts_session.get())
        : nullptr;
    if (offline == nullptr) {
        printf("\nWarning: Audio.cpp %s is not initialized.\n", audiocpp_tts_family.c_str());
        output.data = "";
        output.status = 0;
        return output;
    }

    try {
        std::string prompt = inputs.prompt != nullptr ? inputs.prompt : "";
        if (tts_max_len > 0) {
            prompt = TruncateToFirstNumberWords(prompt, tts_max_len);
        }

        engine::runtime::TaskRequest request;
        engine::runtime::Transcript transcript;
        transcript.text = std::move(prompt);
        transcript.language = inputs.language != nullptr ? inputs.language : "";
        request.text_input = std::move(transcript);

        if (audiocpp_tts_family == "vibevoice") {
            // VibeVoice requires speaker-labelled lines even for one speaker.
            // Preserve explicitly labelled podcast/dialogue prompts verbatim.
            static const std::regex speaker_line(
                R"((^|[\r\n])Speaker\s+[0-9]+\s*:)", std::regex::icase);
            if (!std::regex_search(request.text_input->text, speaker_line)) {
                request.text_input->text.insert(0, "Speaker 1: ");
            }
        }

        std::string audiocpp_requested_voice;
        bool audiocpp_named_voice_alias = false;
        std::string audiocpp_applied_instruction;
        parse_audiocpp_request_options(inputs, request.options, &audiocpp_requested_voice);

        if (audiocpp_tts_family == "fish_audio") {
            std::string instruction = inputs.speaker_instruction != nullptr
                ? inputs.speaker_instruction : "";
            const auto first = std::find_if_not(instruction.begin(), instruction.end(),
                [](unsigned char ch) { return std::isspace(ch); });
            const auto last = std::find_if_not(instruction.rbegin(), instruction.rend(),
                [](unsigned char ch) { return std::isspace(ch); }).base();
            instruction = first < last ? std::string(first, last) : "";
            if (!instruction.empty()) {
                // Fish S2 Pro consumes free-form delivery instructions as
                // leading bracket tags in the transcript itself.
                if (instruction.front() != '[' || instruction.back() != ']') {
                    instruction = "[" + instruction + "]";
                }
                audiocpp_applied_instruction = instruction;
                request.text_input->text.insert(0, instruction + " ");
            }
        } else if (audiocpp_tts_family == "voxcpm2") {
            std::string instruction = inputs.speaker_instruction != nullptr
                ? inputs.speaker_instruction : "";
            const auto first = std::find_if_not(instruction.begin(), instruction.end(),
                [](unsigned char ch) { return std::isspace(ch); });
            const auto last = std::find_if_not(instruction.rbegin(), instruction.rend(),
                [](unsigned char ch) { return std::isspace(ch); }).base();
            instruction = first < last ? std::string(first, last) : "";
            if (!instruction.empty()) {
                // VoxCPM2's native voice-design convention is a parenthesized
                // style description directly before the spoken transcript.
                if (instruction.front() != '(' || instruction.back() != ')') {
                    instruction = "(" + instruction + ")";
                }
                audiocpp_applied_instruction = instruction;
                request.text_input->text.insert(0, instruction);
            }
        } else if (audiocpp_tts_family == "supertonic") {
            std::string voice = inputs.custom_speaker_voice != nullptr
                ? inputs.custom_speaker_voice : "";
            std::transform(voice.begin(), voice.end(), voice.begin(), [](unsigned char ch) {
                return static_cast<char>(std::toupper(ch));
            });
            const bool named_preset = voice.size() == 2 &&
                (voice[0] == 'M' || voice[0] == 'F') && voice[1] >= '1' && voice[1] <= '5';
            if (!named_preset) {
                // The shared API also passes aliases such as "alloy" here.
                // Supertonic itself only accepts its ten built-in ids.
                voice.clear();
            }
            if (voice.empty() && inputs.speaker_seed >= 1 && inputs.speaker_seed <= 10) {
                static const char * preset_voices[] = {
                    "M1", "F2", "F3", "M5", "F5",
                    "M2", "M3", "M4", "F1", "F4",
                };
                voice = preset_voices[inputs.speaker_seed - 1];
            }
            engine::runtime::VoiceReference reference;
            if (!voice.empty()) {
                reference.cached_voice_id = std::move(voice);
                engine::runtime::VoiceCondition condition;
                condition.speaker = std::move(reference);
                request.voice = std::move(condition);
            }
        } else if (audiocpp_tts_family == "maya1") {
            std::string instruction = inputs.speaker_instruction != nullptr
                ? inputs.speaker_instruction : "";
            const bool supplied_instruction = !instruction.empty();
            if (instruction.empty()) {
                instruction = "A clear, natural, expressive voice.";
            } else {
                // Maya1's description and utterance share one token stream.
                // Unterminated descriptions can leak into the spoken content,
                // especially for short utterances. Keep the XML-like wrapper
                // intact and give the description an explicit sentence end.
                while (!instruction.empty() && std::isspace(
                        static_cast<unsigned char>(instruction.back()))) {
                    instruction.pop_back();
                }
                std::replace(instruction.begin(), instruction.end(), '"', '\'');
                if (!instruction.empty() && instruction.back() != '.' &&
                    instruction.back() != '!' && instruction.back() != '?') {
                    instruction.push_back('.');
                }
            }
            if (supplied_instruction) {
                audiocpp_applied_instruction = instruction;
            }
            request.options["instruct"] = std::move(instruction);
        } else if (audiocpp_tts_family == "cosyvoice3") {
            std::string instruction = inputs.speaker_instruction != nullptr
                ? inputs.speaker_instruction : "";
            if (!instruction.empty()) {
                audiocpp_applied_instruction = instruction;
                request.options["instruct"] = std::move(instruction);
            }
            // Natural-language instructions select the matching upstream
            // prompt automatically unless the caller explicitly chose a
            // zero-shot or cross-lingual template. This also covers callers
            // that supplied `instruct` directly in the Audio.cpp options.
            if (request.options.find("instruct") != request.options.end() &&
                request.options.find("template_name") == request.options.end()) {
                request.options["template_name"] = "instruct";
            }
        } else if (audiocpp_tts_family == "breeze_tts") {
            std::string instruction = inputs.speaker_instruction != nullptr
                ? inputs.speaker_instruction : "";
            if (!instruction.empty()) {
                audiocpp_applied_instruction = instruction;
                request.options["instruct"] = std::move(instruction);
            }
        } else if (audiocpp_tts_family == "ming3_tts") {
            std::string instruction = inputs.speaker_instruction != nullptr
                ? inputs.speaker_instruction : "";
            if (!instruction.empty()) {
                audiocpp_applied_instruction = instruction;
                request.options["instruct"] = std::move(instruction);
                // The shared instruction field means unrestricted delivery
                // control for Ming. Preserve an explicit template override so
                // callers can still select voice_design or structured modes.
                if (request.options.find("template_name") == request.options.end()) {
                    request.options["template_name"] = "freeform";
                }
            }
        } else if (audiocpp_tts_family == "omnivoice") {
            std::string instruction = inputs.speaker_instruction != nullptr
                ? inputs.speaker_instruction : "";
            if (!instruction.empty()) {
                audiocpp_applied_instruction = instruction;
                request.options["instruct"] = std::move(instruction);
            }
        } else if (audiocpp_tts_family == "qwen3_tts") {
            std::string instruction = inputs.speaker_instruction != nullptr
                ? inputs.speaker_instruction : "";
            if (!instruction.empty()) {
                audiocpp_applied_instruction = instruction;
                request.options["instruct"] = std::move(instruction);
            }

            // CustomVoice checkpoints use one of nine packaged speakers. Base
            // and VoiceDesign checkpoints safely ignore this option, so the
            // embedded model variant remains the sole mode selector.
            if (request.options.find("voice_id") == request.options.end()) {
                std::string voice = std::move(audiocpp_requested_voice);
                std::transform(voice.begin(), voice.end(), voice.begin(),
                    [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                if (voice.size() > 4 && voice.substr(voice.size() - 4) == ".wav") {
                    voice.resize(voice.size() - 4);
                }
                static const std::vector<std::string> qwen3_custom_voices = {
                    "aiden", "serena", "ono_anna", "ryan", "sohee",
                    "eric", "dylan", "vivian", "uncle_fu",
                };
                const auto named_voice = std::find(
                    qwen3_custom_voices.begin(), qwen3_custom_voices.end(), voice);
                if (named_voice != qwen3_custom_voices.end()) {
                    request.options["voice_id"] = *named_voice;
                } else if (inputs.speaker_seed >= 1 &&
                           inputs.speaker_seed <= static_cast<int>(qwen3_custom_voices.size())) {
                    request.options["voice_id"] = qwen3_custom_voices[inputs.speaker_seed - 1];
                }
            }
        } else if (audiocpp_tts_family == "tiny_voca") {
            auto & voice = request.options.try_emplace("voice_id", audiocpp_requested_voice).first->second;
            std::transform(voice.begin(), voice.end(), voice.begin(),
                [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
            if (voice == "CHEERY" || voice == "SLEEPY" || voice == "CHATTY" ||
                voice == "ONYX" || voice == "ECHO" || voice == "SHIMMER") {
                voice = "F2";
            } else if (voice.empty() || voice == "KOBO" || voice == "SHOUTY" || voice == "ALLOY" || voice == "NOVA") {
                voice = "M2";
            }
        } else if (audiocpp_tts_family == "neutts") {
            std::string voice = std::move(audiocpp_requested_voice);
            std::transform(voice.begin(), voice.end(), voice.begin(),
                [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            static const std::map<std::string, std::string> kcpp_voice_aliases = {
                {"kobo", "paul"},
                {"cheery", "emily"},
                {"sleepy", "sophie"},
                {"shouty", "steven"},
                {"chatty", "jo"},
            };
            static const std::vector<std::string> built_in_voices = {
                "dave", "emily", "greta", "jo", "juliette",
                "mateo", "paul", "sophie", "steven",
            };
            if (const auto alias = kcpp_voice_aliases.find(voice);
                alias != kcpp_voice_aliases.end()) {
                voice = alias->second;
            }
            if (std::find(built_in_voices.begin(), built_in_voices.end(), voice) !=
                built_in_voices.end()) {
                request.options["voice_id"] = std::move(voice);
            }
        } else if (audiocpp_tts_family == "kitten_tts2") {
            std::string voice = std::move(audiocpp_requested_voice);
            static const std::vector<std::string> generic_voice_aliases = {
                "", "alloy", "onyx", "echo", "nova", "shimmer", "random", "instruct",
            };
            std::string normalized_voice = voice;
            std::transform(normalized_voice.begin(), normalized_voice.end(), normalized_voice.begin(),
                [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            const auto & aliases = kitten_tts_voice_aliases();
            if (const auto alias = aliases.find(normalized_voice); alias != aliases.end()) {
                voice = alias->second;
                // These names also exist in KoboldCpp's embedded Qwen voice
                // bank. For Kitten they select prepared voices, not the
                // embedded reference clips used by cloning models.
                audiocpp_named_voice_alias = true;
            }
            if (std::find(generic_voice_aliases.begin(), generic_voice_aliases.end(), normalized_voice) ==
                generic_voice_aliases.end()) {
                request.options["voice_id"] = std::move(voice);
            }
        }

        if (!audiocpp_applied_instruction.empty() && !tts_is_quiet) {
            printf("\nApply VoiceDesign Instruction: %s",
                audiocpp_applied_instruction.c_str());
        }

        const bool accepts_reference_audio = audiocpp_tts_family == "fish_audio" ||
            audiocpp_tts_family == "chatterbox" || audiocpp_tts_family == "kitten_tts2" ||
            audiocpp_tts_family == "cosyvoice3" || audiocpp_tts_family == "pocket_tts" ||
            audiocpp_tts_family == "vibevoice" || audiocpp_tts_family == "voxcpm2" ||
            audiocpp_tts_family == "voxcpm1" || audiocpp_tts_family == "omnivoice" ||
            audiocpp_tts_family == "breeze_tts" || audiocpp_tts_family == "ming3_tts" ||
            audiocpp_tts_family == "qwen3_tts";
        if (accepts_reference_audio) {
            std::string encoded_audio = inputs.reference_audio != nullptr
                ? inputs.reference_audio : "";
            if (audiocpp_tts_family == "kitten_tts2" && audiocpp_named_voice_alias) {
                encoded_audio.clear();
            }
            if (!encoded_audio.empty()) {
                const auto media = kcpp_base64_decode(encoded_audio);
                std::vector<float> samples;
                const int reference_sample_rate =
                    (audiocpp_tts_family == "fish_audio" || audiocpp_tts_family == "ming3_tts") ? 44100 :
                    (audiocpp_tts_family == "voxcpm2" || audiocpp_tts_family == "voxcpm1"
                        ? 16000 : 24000);
                if (media.empty() || !kcpp_decode_audio_from_buf(
                        media.data(), media.size(), reference_sample_rate, samples) || samples.empty()) {
                    throw std::runtime_error(audiocpp_tts_family + " could not decode the reference audio");
                }
                std::string reference_text = inputs.reference_text != nullptr
                    ? inputs.reference_text : "";
                if (reference_text.empty() && inputs.custom_speaker_text != nullptr) {
                    reference_text = inputs.custom_speaker_text;
                }
                if (reference_text.empty() && audiocpp_requires_reference_text(inputs)) {
                    throw std::runtime_error(
                        audiocpp_tts_family + " voice cloning requires reference_text");
                }
                if (audiocpp_tts_family == "cosyvoice3") {
                    const auto template_option = request.options.find("template_name");
                    if (template_option == request.options.end()) {
                        // CosyVoice3's upstream default is zero-shot, but an
                        // empty prompt transcript makes its AR model terminate
                        // immediately or emit unusable tokens. Transcript-free
                        // voice selections use the supported cross-lingual
                        // cloning template instead.
                        request.options["template_name"] = reference_text.empty()
                            ? "cross_lingual" : "zero_shot";
                    }
                }
                if (audiocpp_tts_family == "qwen3_tts" && reference_text.empty() &&
                    request.options.find("x_vector_only_mode") == request.options.end()) {
                    // Base checkpoints normally use ICL audio codes plus the
                    // exact transcript. Audio.cpp's supported speaker-vector
                    // path is the intended transcript-free fallback.
                    request.options["x_vector_only_mode"] = "true";
                }
                engine::runtime::VoiceReference reference;
                reference.audio = engine::runtime::AudioBuffer{
                    reference_sample_rate, 1, std::move(samples)};
                engine::runtime::VoiceCondition condition;
                condition.speaker = std::move(reference);
                request.voice = std::move(condition);
                if (!tts_is_quiet) {
                    printf("\nUsing reference voice%s...",
                        reference_text.empty() ? "" : " with transcript");
                }
                if (!reference_text.empty() && audiocpp_tts_family != "pocket_tts" &&
                    audiocpp_tts_family != "vibevoice") {
                    request.options["reference_text"] = std::move(reference_text);
                }
            }
        }
        int audio_seed = inputs.audio_seed;
        if (audio_seed <= 0 || static_cast<uint32_t>(audio_seed) == UINT32_MAX) {
            audio_seed = static_cast<int>(static_cast<uint32_t>(time(nullptr)) % 1000000U);
        }
        request.options["seed"] = std::to_string(static_cast<uint32_t>(audio_seed));

        if (!tts_is_quiet) {
            printf("\nTTS Generating with Audio.cpp %s...", audiocpp_tts_family.c_str());
        }
        timer_start();
        audiocpp_tts_session->prepare(engine::runtime::build_preparation_request(request));
        auto result = offline->run(request);
        if (!result.audio_output.has_value() || result.audio_output->samples.empty()) {
            throw std::runtime_error(audiocpp_tts_family + " produced no audio");
        }
        if (result.audio_output->channels != 1) {
            throw std::runtime_error(audiocpp_tts_family + " returned non-mono audio");
        }

        const double elapsed = timer_check();
        printf("\nTTS Generated audio in %.2fs.\n", elapsed);
        last_generated_audio = save_tts_audio_base64(
            result.audio_output->samples,
            result.audio_output->sample_rate,
            inputs.use_mp3);
        printf("TTS Request complete.\n");
        output.data = last_generated_audio.c_str();
        output.status = 1;
        last_generation_settings_audio_seed = audio_seed;
        last_generation_settings_speaker_seed = inputs.speaker_seed;
        last_generation_settings_prompt = request.text_input->text;
        total_tts_gens += 1;
        return output;
    } catch (const std::exception & error) {
        printf("\nAudio.cpp %s Generation Error: %s\n", audiocpp_tts_family.c_str(), error.what());
        output.data = "";
        output.status = 0;
        return output;
    }
}

tts_generation_outputs ttstype_generate(const tts_generation_inputs inputs)
{
    if (is_llamacpp_tts)
    {
        return ttstype_generate_llamacpp(inputs);
    }
    else if (is_audiocpp_tts)
    {
        return ttstype_generate_audiocpp(inputs);
    }
    else if (is_ttscpp_file)
    {
        return ttstype_generate_ttscpp(inputs);
    }
    else if(is_qwen3tts_file)
    {
        return ttstype_generate_qwen3tts(inputs);
    }
    else
    {
        return ttstype_generate_outetts(inputs);
    }
}

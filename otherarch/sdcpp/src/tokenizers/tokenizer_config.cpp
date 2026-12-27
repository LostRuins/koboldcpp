#include "tokenizer_config.h"

#include <stdexcept>

#include "core/file_access.h"
#include "core/util.h"
#include "hf_tokenizer.h"

TokenizerConfig::TokenizerConfig(const char* config) {
    if (!config || !*config) {
        return;
    }
    const std::string value = config;
    const bool assignments  = value.find('=') != std::string::npos;
    size_t begin            = 0;
    for (;;) {
        const auto end   = assignments ? value.find(',', begin) : std::string::npos;
        const auto entry = value.substr(begin, end == std::string::npos ? end : end - begin);
        const auto equal = entry.find('=');
        if (assignments && equal == std::string::npos) {
            throw std::runtime_error("invalid tokenizer entry '" + entry + "'; expected main=FILE,clip-l=FILE,clip-g=FILE");
        }
        const auto key  = assignments ? entry.substr(0, equal) : "main";
        const auto path = assignments ? entry.substr(equal + 1) : entry;
        Slot slot       = MAIN;
        if (key == "clip-l") {
            slot = CLIP_L;
        } else if (key == "clip-g") {
            slot = CLIP_G;
        } else if (key != "main") {
            throw std::runtime_error("unknown tokenizer slot '" + key + "'; expected main, clip-l or clip-g");
        }
        if (path.empty()) {
            throw std::runtime_error("tokenizer slot '" + key + "' requires a nonempty path");
        }
        if (!paths_[slot].empty()) {
            throw std::runtime_error("tokenizer slot '" + key + "' is specified more than once");
        }
        paths_[slot] = path;
        if (end == std::string::npos) {
            break;
        }
        begin = end + 1;
    }
}

bool TokenizerConfig::has(Slot slot) const {
    return !paths_[slot].empty() || !embedded_[slot].empty();
}

std::shared_ptr<Tokenizer> TokenizerConfig::create(Slot slot, int64_t embedding_rows, int padding_id, bool pad_left, bool clip) const {
    if (!has(slot)) {
        return nullptr;
    }
    const bool embedded = !embedded_[slot].empty();
    const std::string& source = embedded ? embedded_[slot] : paths_[slot];
    try {
        auto tokenizer = embedded ? HFTokenizer::from_json(source) : HFTokenizer::from_file(source);
        tokenizer->set_padding(padding_id, pad_left);
        tokenizer->validate_vocab_size(embedding_rows);
        if (clip && (tokenizer->BOS_TOKEN_ID < 0 || tokenizer->EOS_TOKEN_ID < 0)) {
            throw std::runtime_error("CLIP requires a single BOS + A + EOS template");
        }
        used_[slot]         = true;
        const char* names[] = {"main", "clip-l", "clip-g"};
        if (embedded) {
            LOG_INFO("using embedded tokenizer (%s)", names[slot]);
        } else {
            LOG_INFO("using external tokenizer (%s): %s", names[slot], source.c_str());
        }
        return tokenizer;
    } catch (const std::exception& error) {
        if (embedded) {
            throw std::runtime_error(std::string("failed to load embedded tokenizer: ") + error.what());
        }
        throw std::runtime_error("failed to load tokenizer '" + source + "': " + error.what());
    }
}

void TokenizerConfig::validate_usage() const {
    const char* names[] = {"main", "clip-l", "clip-g"};
    for (size_t i = 0; i < paths_.size(); ++i) {
        if (!paths_[i].empty() && !used_[i]) {
            throw std::runtime_error(std::string("tokenizer slot '") + names[i] + "' does not target an active, supported text encoder; SD3 uses the clip-l and clip-g slots");
        }
    }
}

void TokenizerConfig::add_gguf(const std::string& path, GGUFTokenizer::Profile profile) {
    if (!paths_[MAIN].empty() || !embedded_[MAIN].empty()) {
        return;
    }
    GGUFTokenizer::Data data;
    std::string error;
    if (!GGUFTokenizer::extract(path, data, error, profile)) {
        LOG_WARN("failed to extract tokenizer from '%s': %s", path.c_str(), error.c_str());
        return;
    }
    if (!data.hf_json.empty()) {
        embedded_[MAIN] = std::move(data.hf_json);
    }
    if (!data.unigram_json.empty()) {
        t5_json_ = std::move(data.unigram_json);
    }
    if (!data.vocab_json.empty()) {
        gemma_vocab_json_ = std::move(data.vocab_json);
        gemma_merges_     = std::move(data.merges);
    }
}

#ifndef __SD_TOKENIZERS_TOKENIZER_CONFIG_H__
#define __SD_TOKENIZERS_TOKENIZER_CONFIG_H__

#include <array>
#include <memory>
#include <string>
#include <utility>

#include "gguf_tokenizer.h"
#include "tokenizer.h"

class TokenizerConfig {
public:
    enum Slot { MAIN,
                CLIP_L,
                CLIP_G };

private:
    std::array<std::string, 3> paths_;
    mutable std::array<bool, 3> used_{};
    // Tokenizer sources reconstructed from GGUF text-encoder metadata, by
    // slot for MAIN (see add_gguf), plus the auxiliary T5/Gemma resources.
    std::array<std::string, 3> embedded_;
    std::string t5_json_;
    std::string gemma_vocab_json_;
    std::string gemma_merges_;

public:
    TokenizerConfig() = default;
    explicit TokenizerConfig(const char* config);
    explicit TokenizerConfig(std::array<std::string, 3> paths)
        : paths_(std::move(paths)) {}
    const std::array<std::string, 3>& paths() const { return paths_; }
    bool has(Slot slot) const;
    // Registers a text-encoder GGUF's embedded tokenizer metadata. Explicit
    // per-slot paths keep priority; only one GGUF is ever registered.
    void add_gguf(const std::string& path, GGUFTokenizer::Profile profile = GGUFTokenizer::Profile::DEFAULT);
    const std::string& t5_json() const { return t5_json_; }
    bool has_gemma() const { return !gemma_vocab_json_.empty(); }
    const std::string& gemma_vocab_json() const { return gemma_vocab_json_; }
    const std::string& gemma_merges() const { return gemma_merges_; }
    std::shared_ptr<Tokenizer> create(Slot slot, int64_t embedding_rows, int padding_id, bool pad_left = false, bool clip = false) const;
    void validate_usage() const;
};

#endif  // __SD_TOKENIZERS_TOKENIZER_CONFIG_H__

#ifndef __SD_TOKENIZERS_GGUF_TOKENIZER_H__
#define __SD_TOKENIZERS_GGUF_TOKENIZER_H__

#include <string>

// Reconstructs tokenizer sources from the metadata embedded in a text-encoder
// GGUF, entirely in memory, so no intermediate file is needed.
class GGUFTokenizer {
public:
    enum class Profile {
        DEFAULT,
        // Checkpoint-specific surgery on the Qwen3.5 vocabulary for MOSS-Image.
        MOSS_IMAGE,
    };

    struct Data {
        std::string hf_json;      // Hugging Face tokenizer.json document (main slot).
        std::string unigram_json; // T5 unigram subset (T5 tokenizer).
        std::string vocab_json;   // Gemma-style vocab id map.
        std::string merges;       // Gemma-style newline-separated merges.
    };

    // Fills in the fields the GGUF's metadata supports; returns false and sets
    // error when the file carries no usable tokenizer metadata or is malformed.
    static bool extract(const std::string& gguf_path, Data& data, std::string& error, Profile profile = Profile::DEFAULT);
};

#endif  // __SD_TOKENIZERS_GGUF_TOKENIZER_H__
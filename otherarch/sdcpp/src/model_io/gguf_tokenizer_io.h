#ifndef __SD_MODEL_IO_GGUF_TOKENIZER_IO_H__
#define __SD_MODEL_IO_GGUF_TOKENIZER_IO_H__

#include <cstdint>
#include <string>
#include <vector>

struct gguf_context;

// The tokenizer metadata embedded in a text-encoder GGUF, read straight from
// the file's key/value store. Serialization into tokenizer documents lives in
// src/tokenizers/gguf_tokenizer.cpp.
struct gguf_tokenizer_metadata {
    std::string model;
    std::string pre;
    std::vector<std::string> tokens;
    std::vector<int32_t> token_types;
    std::vector<std::string> merges;
    std::vector<float> scores;  // Reserved for SentencePiece/Unigram support.
    int bos_id = -1;
    int eos_id = -1;
    int unk_id = -1;
    bool add_bos = false;
    bool add_eos = false;
    bool add_space_prefix = false;
    bool normalizer_nfc = false;
    bool normalizer_lowercase = false;
    bool normalizer_strip_accents = false;
};

// Reads the tokenizer metadata out of an open GGUF context. Throws
// std::runtime_error on missing required keys or malformed values.
gguf_tokenizer_metadata read_gguf_tokenizer_metadata(const gguf_context* context);

#endif  // __SD_MODEL_IO_GGUF_TOKENIZER_IO_H__
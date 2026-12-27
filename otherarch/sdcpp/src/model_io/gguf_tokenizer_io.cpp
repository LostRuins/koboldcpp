#include "gguf_tokenizer_io.h"

#include <climits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.h"

namespace {

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("GGUF tokenizer metadata: " + message);
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        fail(message);
    }
}

int64_t find_key(const gguf_context* context, const char* key, bool required = true) {
    const int64_t index = gguf_find_key(context, key);
    if (required && index < 0) {
        fail(std::string("missing '") + key + "'");
    }
    return index;
}

bool read_bool(const gguf_context* context, const char* key, bool fallback = false) {
    const int64_t index = find_key(context, key, false);
    if (index < 0) {
        return fallback;
    }
    require(gguf_get_kv_type(context, index) == GGUF_TYPE_BOOL, std::string("'") + key + "' must be a boolean");
    return gguf_get_val_bool(context, index);
}

int read_id(const gguf_context* context, const char* key) {
    const int64_t index = find_key(context, key, false);
    if (index < 0) {
        return -1;
    }
    int64_t value = -1;
    switch (gguf_get_kv_type(context, index)) {
        case GGUF_TYPE_UINT32:
            value = gguf_get_val_u32(context, index);
            break;
        case GGUF_TYPE_INT32:
            value = gguf_get_val_i32(context, index);
            break;
        case GGUF_TYPE_UINT64:
            value = static_cast<int64_t>(gguf_get_val_u64(context, index));
            break;
        case GGUF_TYPE_INT64:
            value = gguf_get_val_i64(context, index);
            break;
        default:
            fail(std::string("'") + key + "' must be an integer");
    }
    require(value >= 0 && value <= INT_MAX, std::string("'") + key + "' is outside int32 range");
    return static_cast<int>(value);
}

std::string read_string(const gguf_context* context, const char* key, bool required = true) {
    const int64_t index = find_key(context, key, required);
    if (index < 0) {
        return {};
    }
    require(gguf_get_kv_type(context, index) == GGUF_TYPE_STRING, std::string("'") + key + "' must be a string");
    return gguf_get_val_str(context, index);
}

std::vector<std::string> read_string_array(const gguf_context* context, const char* key, bool required = true) {
    const int64_t index = find_key(context, key, required);
    if (index < 0) {
        return {};
    }
    require(gguf_get_kv_type(context, index) == GGUF_TYPE_ARRAY &&
                gguf_get_arr_type(context, index) == GGUF_TYPE_STRING,
            std::string("'") + key + "' must be a string array");
    const size_t count = gguf_get_arr_n(context, index);
    std::vector<std::string> result;
    result.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        result.emplace_back(gguf_get_arr_str(context, index, i));
    }
    return result;
}

std::vector<int32_t> read_token_types(const gguf_context* context, size_t token_count) {
    const int64_t index = find_key(context, "tokenizer.ggml.token_type", false);
    if (index < 0) {
        return std::vector<int32_t>(token_count, 1);  // NORMAL
    }
    require(gguf_get_kv_type(context, index) == GGUF_TYPE_ARRAY &&
                gguf_get_arr_type(context, index) == GGUF_TYPE_INT32,
            "'tokenizer.ggml.token_type' must be an int32 array");
    require(gguf_get_arr_n(context, index) == token_count, "token and token-type arrays have different lengths");
    const auto* values = static_cast<const int32_t*>(gguf_get_arr_data(context, index));
    return std::vector<int32_t>(values, values + token_count);
}

std::vector<float> read_scores(const gguf_context* context, size_t token_count) {
    const int64_t index = find_key(context, "tokenizer.ggml.scores", false);
    if (index < 0) {
        return {};
    }
    require(gguf_get_kv_type(context, index) == GGUF_TYPE_ARRAY,
            "'tokenizer.ggml.scores' must be an array");
    const gguf_type type = gguf_get_arr_type(context, index);
    require(type == GGUF_TYPE_FLOAT32 || type == GGUF_TYPE_INT32,
            "'tokenizer.ggml.scores' must be a float32 or int32 array");
    require(gguf_get_arr_n(context, index) == token_count, "token and score arrays have different lengths");
    std::vector<float> result(token_count);
    if (type == GGUF_TYPE_FLOAT32) {
        const auto* values = static_cast<const float*>(gguf_get_arr_data(context, index));
        result.assign(values, values + token_count);
    } else {
        const auto* values = static_cast<const int32_t*>(gguf_get_arr_data(context, index));
        for (size_t i = 0; i < token_count; ++i) {
            result[i] = static_cast<float>(values[i]);
        }
    }
    return result;
}

}  // namespace

gguf_tokenizer_metadata read_gguf_tokenizer_metadata(const gguf_context* context) {
    gguf_tokenizer_metadata data;
    data.model = read_string(context, "tokenizer.ggml.model");
    data.pre = read_string(context, "tokenizer.ggml.pre", false);
    data.tokens = read_string_array(context, "tokenizer.ggml.tokens");
    data.token_types = read_token_types(context, data.tokens.size());
    data.merges = read_string_array(context, "tokenizer.ggml.merges", false);
    data.scores = read_scores(context, data.tokens.size());
    data.bos_id = read_id(context, "tokenizer.ggml.bos_token_id");
    data.eos_id = read_id(context, "tokenizer.ggml.eos_token_id");
    data.unk_id = read_id(context, "tokenizer.ggml.unknown_token_id");
    data.add_bos = read_bool(context, "tokenizer.ggml.add_bos_token");
    data.add_eos = read_bool(context, "tokenizer.ggml.add_eos_token");
    data.add_space_prefix = read_bool(context, "tokenizer.ggml.add_space_prefix");
    data.normalizer_nfc = read_bool(context, "tokenizer.ggml.normalizer.nfc");
    data.normalizer_lowercase = read_bool(context, "tokenizer.ggml.normalizer.lowercase");
    data.normalizer_strip_accents = read_bool(context, "tokenizer.ggml.normalizer.strip_accents");
    return data;
}
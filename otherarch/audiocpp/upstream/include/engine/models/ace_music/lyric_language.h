#pragma once

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/io/json.h"

namespace engine::models::ace_music {

// The fixed byte-ngram classifier upstream uses when its plan omits language.
// Immutable model data; classification scratch belongs to each invocation.
class LyricLanguage {
public:
    LyricLanguage(const assets::TensorSource & source, const io::json::Value & config);
    std::string resolve(const std::string & planned, const std::string & lyrics) const;

private:
    std::string classify(const std::string & lyrics) const;
    std::vector<int32_t> transitions_, offsets_, features_;
    std::vector<float> weights_, prior_;
    std::vector<std::string> languages_;
    size_t feature_count_ = 0;
};

} // namespace engine::models::ace_music

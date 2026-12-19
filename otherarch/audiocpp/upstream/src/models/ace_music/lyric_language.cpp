// Byte-ngram feature extraction and Naive Bayes classification follow
// py3langid (BSD-3-Clause), a dependency of the official ACE Music frontend.
#include "engine/models/ace_music/lyric_language.h"

#include <algorithm>
#include <cstring>
#include <regex>
#include <stdexcept>

namespace engine::models::ace_music {

LyricLanguage::LyricLanguage(const assets::TensorSource & source, const io::json::Value & config) {
    for (const auto & language : config.require("languages").as_array())
        languages_.push_back(language.as_string());
    if (languages_.empty())
        throw std::runtime_error("ACE Music lyric language classifier has no languages");
    const auto integers = [&](const std::string & name) {
        const auto data = source.require_tensor_data(name);
        if (assets::ggml_type_for_tensor_dtype(data.metadata.dtype) != GGML_TYPE_I32 ||
            data.bytes.size() % sizeof(int32_t))
            throw std::runtime_error("ACE Music lyric language classifier requires I32 " + name);
        std::vector<int32_t> values(data.bytes.size() / sizeof(int32_t));
        std::memcpy(values.data(), data.bytes.data(), data.bytes.size());
        return values;
    };
    transitions_ = integers("transitions");
    offsets_ = integers("offsets");
    features_ = integers("features");
    const auto shape = source.require_metadata("weights").shape;
    if (shape.size() != 2 || shape[0] <= 0 || shape[1] != static_cast<int64_t>(languages_.size()))
        throw std::runtime_error("ACE Music lyric language classifier weight dimensions differ");
    feature_count_ = static_cast<size_t>(shape[0]);
    weights_ = source.require_f32("weights", shape);
    prior_ = source.require_f32("prior", {static_cast<int64_t>(languages_.size())});
    const auto states = transitions_.size() / 256;
    if (states == 0 || transitions_.size() % 256 || offsets_.size() != states + 1 || offsets_.front() != 0 ||
        offsets_.back() != static_cast<int64_t>(features_.size()) || !std::is_sorted(offsets_.begin(), offsets_.end()) ||
        !std::all_of(transitions_.begin(), transitions_.end(), [states](int32_t v) { return v >= 0 && static_cast<size_t>(v) < states; }) ||
        !std::all_of(features_.begin(), features_.end(), [&](int32_t v) { return v >= 0 && static_cast<size_t>(v) < feature_count_; }))
        throw std::runtime_error("ACE Music lyric language classifier contains invalid automaton tables");
}

std::string LyricLanguage::classify(const std::string & lyrics) const {
    std::vector<uint32_t> counts(feature_count_, 0);
    int32_t state = 0;
    for (const unsigned char byte : lyrics) {
        state = transitions_[static_cast<size_t>(state) * 256 + byte];
        for (auto i = offsets_[state]; i < offsets_[state + 1]; ++i)
            ++counts[static_cast<size_t>(features_[i])];
    }
    std::vector<double> scores(prior_.begin(), prior_.end());
    for (size_t feature = 0; feature < counts.size(); ++feature)
        if (counts[feature])
            for (size_t language = 0; language < scores.size(); ++language)
                scores[language] += double(counts[feature]) * weights_[feature * scores.size() + language];
    return languages_[static_cast<size_t>(std::max_element(scores.begin(), scores.end()) - scores.begin())];
}

std::string LyricLanguage::resolve(const std::string & planned, const std::string & lyrics) const {
    static const std::regex tags(R"(\[[^\]]*\])");
    static const std::regex outer_space(R"(^\s+|\s+$)");
    const auto words = std::regex_replace(std::regex_replace(lyrics, tags, " "), outer_space, "");
    if (words.empty())
        return "zxx";
    const auto first = std::regex_replace(planned.substr(0, planned.find(',')), outer_space, "");
    if (!first.empty() && first != "unknown" && first != "und" && first != "zxx" && first != "None" &&
        first != "none" && first != "null" && first != "N/A")
        return first;
    return classify(words);
}

} // namespace engine::models::ace_music

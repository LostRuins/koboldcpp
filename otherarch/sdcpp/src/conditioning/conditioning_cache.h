#ifndef __SD_CONDITIONING_CONDITIONING_CACHE_H__
#define __SD_CONDITIONING_CONDITIONING_CACHE_H__

#include <algorithm>
#include <list>
#include <tuple>

#include "conditioning/conditioner.h"
#include "conditioning/textual_inversion.h"
#include "core/dry_run.h"
#include "core/util.h"

class ConditioningCache {
    struct Entry {
        ConditionerParams params;
        std::vector<sd::Tensor<float>> ref_images;
        sd::PromptInput prompt_input;
        std::vector<MiniMaxH3PresentationItem> references;
        SDCondition condition;

        Entry(const ConditionerParams& input, const SDCondition& output)
            : params(input), condition(output) {
            if (input.prompt_input != nullptr) {
                prompt_input        = *input.prompt_input;
                params.prompt_input = &prompt_input;
            }
            // Request-owned reference pointers must not outlive the request.
            if (input.ref_images != nullptr) {
                ref_images        = *input.ref_images;
                params.ref_images = &ref_images;
            }
            if (input.minimax_h3_references != nullptr) {
                references                   = *input.minimax_h3_references;
                params.minimax_h3_references = &references;
            }
        }

        Entry(const Entry&)            = delete;
        Entry& operator=(const Entry&) = delete;
    };

    size_t capacity_ = 4;
    std::list<Entry> entries_;

    static bool same_images(const std::vector<sd::Tensor<float>>& a,
                            const std::vector<sd::Tensor<float>>& b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                          [](const sd::Tensor<float>& x, const sd::Tensor<float>& y) {
                              return x.shape() == y.shape() && x.values() == y.values();
                          });
    }

    static bool same_textual_inversion(const std::shared_ptr<sd::TextualInversion>& a,
                                       const std::shared_ptr<sd::TextualInversion>& b) {
        if (!a || !b)
            return a == b;
        return std::equal(a->sources.begin(), a->sources.end(), b->sources.begin(), b->sources.end(),
                          [](const ModelLoader::FileStamp& x, const ModelLoader::FileStamp& y) {
                              return std::tie(x.path, x.size, x.modified, x.exists) == std::tie(y.path, y.size, y.modified, y.exists);
                          });
    }

    static bool same_params(const ConditionerParams& a, const ConditionerParams& b) {
        const auto fields = [](const ConditionerParams& p) {
            return std::tie(p.text, p.system_prompt, p.raw, p.clip_skip, p.width, p.height, p.zero_out_masked);
        };
        if (fields(a) != fields(b) ||
            !same_textual_inversion(a.textual_inversion, b.textual_inversion) ||
            (a.prompt_input == nullptr) != (b.prompt_input == nullptr) ||
            (a.ref_images == nullptr) != (b.ref_images == nullptr) ||
            (a.minimax_h3_references == nullptr) != (b.minimax_h3_references == nullptr)) {
            return false;
        }
        if (a.prompt_input != nullptr &&
            !std::equal(a.prompt_input->begin(), a.prompt_input->end(),
                        b.prompt_input->begin(), b.prompt_input->end(),
                        [](const sd::PromptPart& x, const sd::PromptPart& y) {
                            return x.type == y.type && x.content == y.content && x.weight == y.weight &&
                                   (x.image == y.image ||
                                    (x.image && y.image && x.image->shape() == y.image->shape() && x.image->values() == y.image->values()));
                        })) {
            return false;
        }
        if (a.ref_images != nullptr && !same_images(*a.ref_images, *b.ref_images)) {
            return false;
        }
        if (a.minimax_h3_references != nullptr &&
            !std::equal(a.minimax_h3_references->begin(), a.minimax_h3_references->end(),
                        b.minimax_h3_references->begin(), b.minimax_h3_references->end(),
                        [](const MiniMaxH3PresentationItem& x, const MiniMaxH3PresentationItem& y) {
                            return x.kind == y.kind && x.timestamps == y.timestamps && same_images(x.frames, y.frames);
                        })) {
            return false;
        }
        return true;
    }

public:
    void set_capacity(size_t capacity) {
        capacity_ = capacity;
        while (entries_.size() > capacity_) {
            entries_.pop_back();
        }
    }

    void clear() {
        entries_.clear();
    }

    SDCondition get(Conditioner& conditioner, int n_threads, const ConditionerParams& params) {
        // Dry-run conditions are zeros and must not be served to a real run.
        if (capacity_ == 0 || sd::DryRun::active() != nullptr) {
            return conditioner.get_learned_condition(n_threads, params);
        }
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (same_params(it->params, params)) {
                if (it->params.textual_inversion) {
                    bool changed = false;
                    if (!ModelLoader::dependencies_changed(it->params.textual_inversion->dependencies, changed) || changed)
                        continue;
                }
                entries_.splice(entries_.begin(), entries_, it);
                LOG_INFO("conditioning cache hit");
                return entries_.front().condition;
            }
        }
        auto condition = conditioner.get_learned_condition(n_threads, params);
        if (!condition.empty()) {
            if (entries_.size() == capacity_) {
                entries_.pop_back();
            }
            entries_.emplace_front(params, condition);
            LOG_VERBOSE("conditioning cache stored (%zu/%zu)", entries_.size(), capacity_);
        }
        return condition;
    }
};

#endif  // __SD_CONDITIONING_CONDITIONING_CACHE_H__

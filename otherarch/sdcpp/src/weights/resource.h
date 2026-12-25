#ifndef __SD_WEIGHTS_RESOURCE_H__
#define __SD_WEIGHTS_RESOURCE_H__

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "ggml-backend.h"
#include "model_loader.h"

namespace sd::weights {
    // What residency reads from the model resource that registered a weight: its model files, the
    // LoRA version its weights should hold, and the weights it shares with other resources.
    struct Resource {
        // 0 is the manager's default resource.
        uint64_t id = 0;
        ModelLoader model_loader_;
        std::map<ModelLoader::FileId, ModelLoader> model_sources_;
        std::map<ggml_backend_buffer_type_t, std::vector<std::pair<ggml_backend_t, size_t>>> split_buffer_limits_;
        std::set<std::string> lora_targets_;
        std::string shared_weights_key_;
        bool has_loras_ = false;
        // Nested preparation inside the merge graph does not merge this resource again.
        bool applying_loras_         = false;
        uint64_t current_lora_epoch_ = 0;
        int n_threads_               = 0;
        bool enable_mmap_            = false;
        bool writable_mmap_          = false;

        const ModelLoader& loader_for(ModelLoader::FileId file) const {
            auto found = model_sources_.find(file);
            return found == model_sources_.end() ? model_loader_ : found->second;
        }
    };
}

#endif  // __SD_WEIGHTS_RESOURCE_H__

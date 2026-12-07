#ifndef __SD_WEIGHTS_WEIGHT_READER_H__
#define __SD_WEIGHTS_WEIGHT_READER_H__

#include <map>
#include <string>
#include <vector>

#include "model_loader.h"

namespace sd::weights {
    // One weight to read into a destination tensor. The caller owns the destination
    // allocation and decides where it lives; the reader only delivers data.
    struct ReadTarget {
        ModelLoader* loader = nullptr;
        // 0 reads the loader's main files; other ids read an auxiliary file.
        ModelLoader::FileId file = 0;
        SDVersion version        = VERSION_COUNT;
        bool use_mmap            = false;
        // Name of a single-source weight in the file.
        std::string name;
        // Parts concatenated in order when the weight has several sources.
        const std::vector<TensorStorage>* sources = nullptr;
        ggml_tensor* destination                  = nullptr;
    };

    // Reads all targets, batching reads per file. Destinations with the same source receive the
    // same data from one read.
    bool read_weights(const std::vector<ReadTarget>& targets, bool log_progress = true);

    // Maps file-backed tensors in place; returns the mappings that keep them valid.
    std::vector<MmapTensorStore> map_weights(ModelLoader& loader,
                                             std::map<std::string, ggml_tensor*>& tensors,
                                             bool writable,
                                             ggml_backend_dev_t device);
}

#endif  // __SD_WEIGHTS_WEIGHT_READER_H__

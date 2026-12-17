#ifndef __SD_WEIGHTS_SOURCES_H__
#define __SD_WEIGHTS_SOURCES_H__

#include <string>
#include <vector>

#include "model_loader.h"

namespace sd::weights {
    // Rules for where a weight's data comes from. They decide which weights share a copy and which
    // copies a file change invalidates; buffers and bindings stay with the residency store.

    // The parts of a weight in its files: the tensor itself, or ".1", ".2", ... when the registered
    // shape is larger than the first part. Adapter weights are always a single tensor.
    std::vector<TensorStorage> find_sources(const std::string& name,
                                            const int64_t* registered_ne,
                                            bool single_tensor,
                                            const String2TensorStorage& sources);

    // Same bytes in the file and the same decoding.
    bool same_encoding(const TensorStorage& a, const TensorStorage& b);
    // Same file revision, position and encoding: a copy of one serves the other.
    bool same_source(const TensorStorage& a, const TensorStorage& b);
    bool same_sources(const std::vector<TensorStorage>& a, const std::vector<TensorStorage>& b);
    // Two weights read the same data, possibly through different loaders of the same file.
    bool same_weight(const ModelLoader& a_loader,
                     const std::vector<TensorStorage>& a,
                     const ModelLoader& b_loader,
                     const std::vector<TensorStorage>& b);
}

#endif  // __SD_WEIGHTS_SOURCES_H__

#include "weights/sources.h"

#include <algorithm>

namespace sd::weights {
    std::vector<TensorStorage> find_sources(const std::string& name,
                                            const int64_t* registered_ne,
                                            bool single_tensor,
                                            const String2TensorStorage& sources) {
        auto first = sources.find(name);
        if (first == sources.end())
            return {};
        std::vector<TensorStorage> result{first->second};
        if (single_tensor || std::equal(first->second.ne, first->second.ne + GGML_MAX_DIMS, registered_ne))
            return result;
        for (size_t i = 1;; ++i) {
            auto part = sources.find(name + "." + std::to_string(i));
            if (part == sources.end())
                break;
            result.push_back(part->second);
        }
        return result;
    }

    bool same_encoding(const TensorStorage& a, const TensorStorage& b) {
        return a.offset == b.offset && a.index_in_zip == b.index_in_zip && a.storage_key == b.storage_key && a.type == b.type &&
               a.expected_type == b.expected_type && a.n_dims == b.n_dims && std::equal(a.ne, a.ne + SD_MAX_DIMS, b.ne) &&
               a.is_f8_e4m3 == b.is_f8_e4m3 && a.is_f8_e5m2 == b.is_f8_e5m2 && a.is_f64 == b.is_f64 && a.is_i64 == b.is_i64 &&
               a.is_int8_tensorwise == b.is_int8_tensorwise && a.w4_convrot_kind == b.w4_convrot_kind &&
               a.int8_convrot == b.int8_convrot && a.int8_convrot_group_size == b.int8_convrot_group_size;
    }

    bool same_source(const TensorStorage& a, const TensorStorage& b) {
        return a.file_id == b.file_id && a.file_revision == b.file_revision && a.file_index == b.file_index && same_encoding(a, b);
    }

    bool same_sources(const std::vector<TensorStorage>& a, const std::vector<TensorStorage>& b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end(), same_source);
    }

    bool same_weight(const ModelLoader& a_loader,
                     const std::vector<TensorStorage>& a,
                     const ModelLoader& b_loader,
                     const std::vector<TensorStorage>& b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end(), [&](const TensorStorage& x, const TensorStorage& y) {
            return same_encoding(x, y) && a_loader.same_weight_file(x.file_id, x.file_index, b_loader, y.file_id, y.file_index);
        });
    }
}

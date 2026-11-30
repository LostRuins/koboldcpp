#include "model/common/ggml_block.hpp"

int64_t GGMLBlock::weight_scale_elements(const TensorStorage& storage, int64_t features, const std::string& name) {
    const auto elements = storage.nelements();
    if (elements != 1 && elements != features) {
        throw std::runtime_error("unsupported weight scale for '" + name + "': [" +
                                 std::to_string(storage.ne[0]) + ", " + std::to_string(storage.ne[1]) + ", " +
                                 std::to_string(storage.ne[2]) + ", " + std::to_string(storage.ne[3]) +
                                 "], expected a scalar or " + std::to_string(features) + " output scales");
    }
    return elements;
}

ggml_type GGMLBlock::get_type(const std::string& name, const String2TensorStorage& tensor_storage_map, ggml_type default_type) {
    ggml_type wtype = default_type;
    auto iter       = tensor_storage_map.find(name);
    if (iter != tensor_storage_map.end()) {
        const TensorStorage& tensor_storage = iter->second;
        if (tensor_storage.expected_type != GGML_TYPE_COUNT) {
            wtype = tensor_storage.expected_type;
        } else {
            wtype = tensor_storage.type;
        }
    }
    return wtype;
}

void GGMLBlock::init_blocks(ggml_context* ctx, const String2TensorStorage& tensor_storage_map, const std::string prefix) {
    for (auto& pair : blocks) {
        auto& block = pair.second;
        block->init(ctx, tensor_storage_map, prefix + pair.first);
    }
}

void GGMLBlock::init(ggml_context* ctx, const String2TensorStorage& tensor_storage_map, std::string prefix) {
    if (prefix.size() > 0) {
        prefix = prefix + ".";
    }
    init_params(ctx, tensor_storage_map, prefix);
    init_blocks(ctx, tensor_storage_map, prefix);
}

size_t GGMLBlock::get_params_num() {
    size_t num_tensors = params.size();
    for (auto& pair : blocks) {
        auto& block = pair.second;

        num_tensors += block->get_params_num();
    }
    return num_tensors;
}

size_t GGMLBlock::get_params_mem_size() {
    size_t mem_size = 0;
    for (auto& pair : blocks) {
        auto& block = pair.second;

        mem_size += block->get_params_mem_size();
    }

    for (auto& pair : params) {
        mem_size += ggml_nbytes(pair.second);
    }

    return mem_size;
}

void GGMLBlock::get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, std::string prefix) {
    if (prefix.size() > 0) {
        prefix = prefix + ".";
    }
    for (auto& pair : blocks) {
        auto& block = pair.second;
        block->get_param_tensors(tensors, prefix + pair.first);
    }

    for (auto& pair : params) {
        ggml_tensor* param           = pair.second;
        tensors[prefix + pair.first] = pair.second;
        ggml_set_name(param, (prefix + pair.first).c_str());
    }
}

void GGMLBlock::get_param_tensor_ops(std::map<ggml_tensor*, enum ggml_op>& tensor_ops) {
    for (auto& pair : blocks) {
        pair.second->get_param_tensor_ops(tensor_ops);
    }
    for (auto& pair : params) {
        enum ggml_op op = param_usage_op(pair.first);
        if (op != GGML_OP_NONE) {
            tensor_ops[pair.second] = op;
        }
    }
}

void GGMLBlock::get_all_blocks(std::vector<GGMLBlock*>& result) {
    result.push_back(this);
    for (auto& block_iter : blocks) {
        if (block_iter.second) {
            block_iter.second->get_all_blocks(result);
        }
    }
}

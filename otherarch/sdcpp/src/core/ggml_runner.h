#ifndef __SD_CORE_GGML_RUNNER_H__
#define __SD_CORE_GGML_RUNNER_H__

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/execution_engine.h"
#include "core/ggml_extend.h"
#include "core/tensor_ggml.hpp"
#include "core/util.h"
#include "weights/device_residency_manager.h"

/* SDXL with LoRA requires more space */
#define MAX_PARAMS_TENSOR_NUM 32768
#define MAX_GRAPH_SIZE 327680

struct GGMLRunnerContext;

struct AttentionProcessor {
    virtual ~AttentionProcessor()                                                                                                              = default;
    virtual ggml_tensor* apply(GGMLRunnerContext& ctx, const std::string& layer, ggml_tensor* query, ggml_tensor* output, int64_t heads) const = 0;
};

struct WeightAdapter {
    struct ForwardParams {
        enum class op_type_t {
            OP_LINEAR,
            OP_CONV2D,
        } op_type;
        struct {
            bool force_prec_f32 = false;
            float scale         = 1.f;
        } linear;
        struct conv2d_params_t {
            int s0          = 1;
            int s1          = 1;
            int p0          = 0;
            int p1          = 0;
            int d0          = 1;
            int d1          = 1;
            bool direct     = false;
            bool circular_x = false;
            bool circular_y = false;
            float scale     = 1.f;
        } conv2d;
    };

    virtual ggml_tensor* patch_weight(GGMLRunnerContext* runner_ctx,
                                      ggml_tensor* weight,
                                      const std::string& weight_name) = 0;

    virtual ggml_tensor* forward_with_lora(GGMLRunnerContext* runner_ctx,
                                           ggml_tensor* x,
                                           ggml_tensor* w,
                                           ggml_tensor* b,
                                           const std::string& prefix,
                                           ForwardParams forward_params) = 0;

    virtual ggml_tensor* add_lora_to_output(GGMLRunnerContext* runner_ctx,
                                            ggml_tensor* x,
                                            ggml_tensor* w,
                                            ggml_tensor* output,
                                            const std::string& prefix,
                                            ForwardParams forward_params) = 0;

    virtual size_t get_extra_graph_size() = 0;
};

struct GGMLRunnerContext {
    ggml_backend_t backend                                           = nullptr;
    ggml_context* ggml_ctx                                           = nullptr;
    ggml_cgraph* graph                                               = nullptr;
    SDAttentionType attn_type                                        = SDAttentionType::DEFAULT;
    bool requantize_to_i8                                            = false;
    float linear_scale                                               = 0.f;
    float conv_scale                                                 = 0.f;
    float attn_scale                                                 = 0.f;
    bool conv2d_direct_enabled                                       = false;
    bool conv3d_direct_enabled                                       = false;
    bool circular_x_enabled                                          = false;
    bool circular_y_enabled                                          = false;
    ggml_tensor* ip_context                                          = nullptr;
    float ip_scale                                                   = 1.0f;
    const AttentionProcessor* attn2_processor                        = nullptr;
    std::shared_ptr<WeightAdapter> weight_adapter                    = nullptr;
    std::vector<std::pair<ggml_tensor*, std::string>>* debug_tensors = nullptr;
    std::function<ggml_tensor*(const std::string&)> get_cache_tensor;
    std::function<void(const std::string&, ggml_tensor*)> cache_tensor;
    std::function<void(ggml_tensor*, const void*)> set_backend_tensor_data;
    std::map<std::pair<ggml_tensor*, int>, ggml_tensor*> int8_convrot_cache;
    ggml_tensor* last_i8_ffn               = nullptr;
    ggml_tensor* last_f16_projection_input = nullptr;
    // Attention mask -> its F16 copy and block classes for the quantized attention kernels.
    std::map<std::pair<ggml_tensor*, int>, std::pair<ggml_tensor*, ggml_tensor*>> sage_mask_cache;

    void capture_tensor(const std::string& name, ggml_tensor* tensor) {
        if (debug_tensors == nullptr || tensor == nullptr) {
            return;
        }
        ggml_tensor* snapshot = ggml_cont(ggml_ctx, tensor);
        ggml_tensor* dst      = ggml_dup_tensor(ggml_ctx, snapshot);
        snapshot              = ggml_cpy(ggml_ctx, snapshot, dst);
        ggml_set_output(snapshot);
        debug_tensors->push_back({snapshot, name});
    }

    ggml_tensor* load_cache_tensor(const std::string& name) const {
        if (!get_cache_tensor) {
            return nullptr;
        }
        return get_cache_tensor(name);
    }

    void expand_graph(ggml_tensor* tensor) const {
        if (graph != nullptr && tensor != nullptr) {
            ggml_build_forward_expand(graph, tensor);
        }
    }

    void persist_cache_tensor(const std::string& name, ggml_tensor* tensor) const {
        if (!cache_tensor || tensor == nullptr) {
            return;
        }
        cache_tensor(name, tensor);
    }

    void bind_backend_tensor_data(ggml_tensor* tensor, const void* data) const {
        if (!set_backend_tensor_data || tensor == nullptr || data == nullptr) {
            return;
        }
        set_backend_tensor_data(tensor, data);
    }
};

struct GGMLRunner {
private:
    std::shared_ptr<sd::ExecutionEngine> execution_engine_;
    sd::ExecutionSession& execution_session_;
    ggml_status last_compute_status_ = GGML_STATUS_SUCCESS;
    std::string device_memory_error_;
    sd::AllocStatus last_compute_failure_ = sd::AllocStatus::Failed;

    struct TokenTileHint {
        std::vector<int64_t> shape_key;
        size_t budget = 0;
        int64_t rows  = 0;
    };
    std::optional<TokenTileHint> token_tile_hint_;

protected:
    typedef std::function<ggml_cgraph*()> get_graph_cb_t;

    ggml_backend_t runtime_backend = nullptr;

    ggml_context* params_ctx = nullptr;

    ggml_context* compute_ctx = nullptr;
    std::unique_ptr<std::max_align_t[]> compute_ctx_buffer_;
    bool graph_active_ = false;

    std::shared_ptr<WeightAdapter> weight_adapter = nullptr;
    std::weak_ptr<DeviceResidencyManager> residency_manager;
    bool params_tensor_set_dirty_ = true;

    std::vector<float> one_vec = {1.f};
    ggml_tensor* one_tensor    = nullptr;

    std::vector<int> zero_int_vec = {0};
    ggml_tensor* zero_int_tensor  = nullptr;

    std::map<ggml_tensor*, const void*> backend_tensor_data_map;
    std::vector<std::pair<ggml_tensor*, std::string>> debug_tensors;
    const std::string final_result_name = "ggml_runner_final_result_tensor";

    SDAttentionType attn_type = SDAttentionType::DEFAULT;
    // The caller retries capacity failures with less work, so they are not logged as errors.
    bool capacity_failure_recoverable = false;
    bool requantize_to_i8             = false;
    float linear_scale                = 0.f;
    float conv_scale                  = 0.f;
    float attn_scale                  = 0.f;
    bool conv2d_direct_enabled        = false;
    bool conv3d_direct_enabled        = false;
    bool circular_x_enabled           = false;
    bool circular_y_enabled           = false;

    std::unordered_set<const ggml_tensor*> params_tensor_set_;

    template <typename T>
    static sd::Tensor<T> take_or_empty(std::optional<sd::Tensor<T>> tensor) {
        if (!tensor.has_value()) {
            return {};
        }
        return std::move(*tensor);
    }

    template <typename T>
    static sd::Tensor<T> restore_trailing_singleton_dims(std::optional<sd::Tensor<T>> tensor,
                                                         size_t expected_dim) {
        return restore_trailing_singleton_dims(take_or_empty(std::move(tensor)), expected_dim);
    }

    template <typename T>
    static sd::Tensor<T> restore_trailing_singleton_dims(sd::Tensor<T> tensor,
                                                         size_t expected_dim) {
        if (tensor.empty()) {
            return tensor;
        }
        while (static_cast<size_t>(tensor.dim()) < expected_dim) {
            tensor.unsqueeze_(tensor.dim());
        }
        return tensor;
    }

    void alloc_params_ctx();

    void free_params_ctx();

    void alloc_compute_ctx();

    void free_compute_ctx();

    void rebuild_params_tensor_set();

    ggml_tensor* canonical_param_tensor(ggml_tensor* tensor);

    std::vector<ggml_tensor*> collect_used_param_tensors(ggml_cgraph* gf);

    void prepare_build_in_tensor_before();

    void prepare_build_in_tensor_after(ggml_cgraph* gf);

    ggml_cgraph* new_graph_custom(size_t graph_size);

    ggml_cgraph* get_compute_graph(get_graph_cb_t get_graph);

    bool prepare_compute_graph(get_graph_cb_t get_graph,
                               ggml_cgraph** gf_out);

    std::optional<sd::Tensor<float>> dry_run_compute(sd::DryRun& dry_run,
                                                     get_graph_cb_t get_graph,
                                                     bool no_return,
                                                     const std::function<bool()>& read_outputs);

    bool can_segment_graph() const {
        return execution_session_.can_segment_graph();
    }

    // A zero tile size builds the ordinary graph. Builders must be replayable from the
    // original inputs after a failed allocation, including after earlier cuts ran.
    std::optional<sd::Tensor<float>> compute_with_token_tiles(
        const std::function<ggml_cgraph*(int64_t)>& build_graph,
        const std::function<bool(int64_t)>& supports_tile,
        const std::vector<int64_t>& shape_key,
        int64_t largest_tile,
        int64_t smallest_tile,
        int n_threads);

    size_t reusable_compute_buffer_bytes() const {
        return execution_session_.compute_bytes();
    }

    bool has_cache_tensors() const {
        return !execution_session_.cache().empty();
    }

public:
    bool runner_start();

    bool runner_started() const { return execution_session_.started(); }

    void runner_end();

public:
    virtual std::string get_desc() = 0;

    GGMLRunner(ggml_backend_t backend,
               std::shared_ptr<DeviceResidencyManager> manager = nullptr);

    virtual ~GGMLRunner();

    // Binding a graph schedules cache outputs at registration instead of graph end.
    virtual GGMLRunnerContext get_context(ggml_cgraph* graph = nullptr);

    void reset_compute_ctx();

public:
    void free_cache_ctx_and_buffer();

    // do copy after alloc graph
    void set_backend_tensor_data(ggml_tensor* tensor, const void* data);

    template <typename T>
    ggml_tensor* make_input(const sd::Tensor<T>& tensor) {
        ggml_tensor* input = sd::make_ggml_tensor(compute_ctx, tensor, false);
        set_backend_tensor_data(input, tensor.data());
        return input;
    }

    template <typename T>
    ggml_tensor* make_optional_input(const sd::Tensor<T>& tensor) {
        if (tensor.empty()) {
            return nullptr;
        }
        return make_input(tensor);
    }

    template <typename T>
    ggml_tensor* make_optional_input(const sd::Tensor<T>* tensor) {
        if (tensor == nullptr) {
            return nullptr;
        }
        return make_input(*tensor);
    }

    ggml_tensor* to_backend(ggml_tensor* tensor);

    void cache(const std::string name, ggml_tensor* tensor, ggml_cgraph* graph = nullptr);

    ggml_tensor* get_cache_tensor_by_name(const std::string& name) {
        return execution_session_.cache().get(name);
    }

    std::optional<sd::Tensor<float>> compute(get_graph_cb_t get_graph,
                                             int n_threads,
                                             bool auto_runner_end                      = true,
                                             bool no_return                            = false,
                                             const std::function<bool()>& read_outputs = {});

    ggml_status last_compute_status() const { return last_compute_status_; }
    bool device_capacity_failure() const { return last_compute_failure_ == sd::AllocStatus::DeviceAllocFailed; }
    const std::string& device_memory_error() const { return device_memory_error_; }
    void clear_device_memory_error() { device_memory_error_.clear(); }

    void set_capacity_failure_recoverable(bool recoverable) {
        capacity_failure_recoverable = recoverable;
    }

    SDAttentionType attention_type() const {
        return attn_type;
    }

    void set_attention_type(SDAttentionType type) {
        if (attn_type != type) {
            free_cache_ctx_and_buffer();
            execution_session_.clear_plan_cache();
            attn_type = type;
        }
    }

    void set_linear_i8_enabled(bool enabled) {
        requantize_to_i8 = enabled;
    }

    void set_scale_overrides(float linear_scale, float attn_scale, float conv_scale = 0.f) {
        this->linear_scale = linear_scale;
        this->attn_scale   = attn_scale;
        this->conv_scale   = conv_scale;
    }

    void set_conv2d_direct_enabled(bool enabled) {
        conv2d_direct_enabled = enabled;
    }

    void set_conv3d_direct_enabled(bool enabled) {
        conv3d_direct_enabled = enabled;
    }

    void set_circular_axes(bool circular_x, bool circular_y) {
        circular_x_enabled = circular_x;
        circular_y_enabled = circular_y;
    }

    void set_weight_adapter(const std::shared_ptr<WeightAdapter>& adapter) {
        weight_adapter = adapter;
    }

    void set_max_graph_vram_bytes(size_t max_vram_bytes) {
        execution_session_.set_max_backend_bytes(max_vram_bytes);
    }

    void set_graph_cut_layer_split_enabled(bool enabled);

    void set_graph_cut_layer_split_backend_vram_limits(const std::vector<size_t>& limits);

    void set_runtime_backends(const std::vector<ggml_backend_t>& backends);
};

#endif  // __SD_CORE_GGML_RUNNER_H__

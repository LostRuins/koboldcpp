#ifndef __SD_CORE_GGML_EXTEND_BACKEND_H__
#define __SD_CORE_GGML_EXTEND_BACKEND_H__

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "stable-diffusion.h"

enum class SDBackendModule {
    DIFFUSION,
    TE,
    CLIP_VISION,
    VAE,
    CONTROL_NET,
    PHOTOMAKER,
    UPSCALER,
    DETECTOR,
    AUDIO_ENCODER,
};

struct SDBackendAssignment {
    std::string default_name;
    std::unordered_map<SDBackendModule, std::string> module_names;

    bool empty() const;
    std::string get(SDBackendModule module) const;
    void set_default(const std::string& name);
    void set_module(SDBackendModule module, const std::string& name);
};

struct SDBackendHandleDeleter {
    void operator()(ggml_backend_t backend) const;
};

using SDBackendHandle = std::unique_ptr<struct ggml_backend, SDBackendHandleDeleter>;
using SDBackendPool   = std::unordered_map<std::string, SDBackendHandle>;

enum class SDSplitMode {
    LAYER,
    ROW,
};

class SDBackendManager {
private:
    SDBackendAssignment runtime_assignment_;
    SDBackendAssignment params_assignment_;
    SDBackendAssignment split_mode_assignment_;
    SDBackendPool backends_;
    std::shared_ptr<SDBackendPool> shared_backends_;

public:
    SDBackendManager() = default;
    explicit SDBackendManager(std::shared_ptr<SDBackendPool> backends)
        : shared_backends_(std::move(backends)) {}
    ~SDBackendManager();

    SDBackendManager(const SDBackendManager&)            = delete;
    SDBackendManager& operator=(const SDBackendManager&) = delete;

    bool init(const char* backend_spec,
              const char* params_backend_spec,
              const char* split_mode_spec,
              std::string* error);
    void reset();

    ggml_backend_t runtime_backend(SDBackendModule module);
    ggml_backend_t params_backend(SDBackendModule module);

    std::vector<ggml_backend_t> runtime_backends(SDBackendModule module);
    ggml_backend_t existing_backend(ggml_backend_dev_t device) const;

    SDSplitMode split_mode(SDBackendModule module) const;
    ggml_backend_buffer_type_t split_buffer_type(ggml_backend_t backend,
                                                 const std::vector<float>& tensor_split);

    bool runtime_backend_is_cpu(SDBackendModule module);
    bool params_backend_is_cpu(SDBackendModule module);
    bool params_backend_is_disk(SDBackendModule module) const;
    bool params_backend_follows_runtime(SDBackendModule module) const;
    bool runtime_backend_supports_host_buffer(SDBackendModule module);

private:
    bool validate(std::string* error) const;
    ggml_backend_t init_cached_backend(const std::string& name);
};

bool sd_backend_is(ggml_backend_t backend, const std::string& name);
bool sd_backend_is_amd_vulkan(ggml_backend_dev_t device);
ggml_backend_buffer_type_t sd_backend_dev_host_buffer_type(ggml_backend_dev_t device);
bool sd_backend_is_cpu(ggml_backend_t backend);
bool sd_backend_is_cuda_family(ggml_backend_t backend);
bool sd_backend_uses_host_registration(ggml_backend_t backend);

class SDHostRegistration {
    void* address_            = nullptr;
    void* cuda_context_       = nullptr;
    int cuda_device_          = -1;
    ggml_backend_reg_t owner_ = nullptr;

public:
    enum class Result { Success,
                        OutOfMemory,
                        Unavailable };
    SDHostRegistration()                                     = default;
    SDHostRegistration(const SDHostRegistration&)            = delete;
    SDHostRegistration& operator=(const SDHostRegistration&) = delete;
    ~SDHostRegistration() { release(); }

    Result acquire(ggml_backend_t backend, ggml_backend_buffer_t buffer);
    bool release();
    bool registered_for(ggml_backend_t backend) const {
        return owner_ && owner_ == ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    }
};

bool sd_backend_supports_cuda_mma(ggml_backend_t backend);
bool sd_backend_supports_hip_mma(ggml_backend_t backend);
bool sd_backend_supports_conv_implicit_gemm(ggml_backend_t backend, bool conv3d);
ggml_backend_buffer_t sd_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device,
                                                          void* ptr,
                                                          size_t size,
                                                          size_t max_tensor_size);
ggml_backend_t sd_backend_cpu_init();
bool sd_backend_cpu_set_n_threads(ggml_backend_t backend_cpu, int n_threads);
void sd_backend_set_buffer_cache_enabled(ggml_backend_t backend, bool enabled);
void sd_backend_clear_buffer_cache(ggml_backend_t backend);
bool sd_backend_get_buffer_cache_memory(ggml_backend_dev_t device, size_t& free_bytes, size_t& total_bytes, size_t& cached_bytes);
void sd_backend_set_buffer_cache_limit(ggml_backend_dev_t device, size_t bytes);
ggml_backend_buffer_t sd_backend_try_alloc_buffer_from_cache(ggml_backend_buffer_type_t buft, size_t bytes);

std::string sd_backend_resolve_name(const std::string& name);
bool sd_parse_backend_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error);
bool sd_parse_flash_attention_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error);
bool sd_parse_conv_direct_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error);
bool sd_parse_linear_type_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error);
bool sd_is_sage_attention(const std::string& type);
// auto|flash|sage|sage1|sage2|sage2++|sage3|int8|sol|spark|off (i8 is normalized to int8) with module assignments such as
// "auto,diffusion=int8,te=off". A later default replaces an earlier default and a later
// module assignment replaces an earlier one for that module, but a module assignment wins
// over the default regardless of order ("diffusion=int8,off" keeps int8 for diffusion).
// all sage modes, int8, sol, and spark are diffusion-only: a bare default applies them to the diffusion model only.
bool sd_parse_attn_type_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error);
std::string sd_attn_type_for_module(const SDBackendAssignment& assignment, SDBackendModule module);
const char* sd_backend_module_name(SDBackendModule module);
void ggml_ext_im_set_f32_1d(const struct ggml_tensor* tensor, int i, float value);
bool add_rpc_devices(const std::string& servers);
void ggml_ext_backend_tensor_get_and_sync(ggml_backend_t backend, const ggml_tensor* tensor, void* data, size_t offset, size_t size);
float ggml_ext_backend_tensor_get_f32(ggml_tensor* tensor);
#endif  // __SD_CORE_GGML_EXTEND_BACKEND_H__

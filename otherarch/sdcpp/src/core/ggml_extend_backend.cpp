#include "core/ggml_extend_backend.h"

#include "core/alloc_status.h"
#include "core/ggml_extensions.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef SD_USE_CUDA
#include <cuda.h>
#endif

#ifdef SD_USE_HIP
#include <hip/hip_runtime_api.h>
#endif

#include "core/ggml_compat.h"
#include "core/util.h"
#include "stable-diffusion.h"

static std::string trim_copy(const std::string& value) {
    size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin]))) {
        ++begin;
    }
    size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }
    return value.substr(begin, end - begin);
}

static std::string lower_copy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

static std::vector<std::string> split_copy(const std::string& value, char delimiter) {
    std::vector<std::string> parts;
    std::string part;
    std::istringstream stream(value);
    while (std::getline(stream, part, delimiter)) {
        parts.push_back(part);
    }
    return parts;
}

static bool is_default_backend_token(const std::string& name) {
    const std::string lower = lower_copy(trim_copy(name));
    return lower.empty() || lower == "default" || lower == "auto";
}

static bool is_disk_backend_token(const std::string& name) {
    return lower_copy(trim_copy(name)) == "disk";
}

static bool parse_backend_module(const std::string& raw_name, SDBackendModule* module) {
    std::string name = lower_copy(trim_copy(raw_name));
    name.erase(std::remove(name.begin(), name.end(), '-'), name.end());
    name.erase(std::remove(name.begin(), name.end(), '_'), name.end());

    if (name == "diffusion" || name == "model" || name == "unet" || name == "dit") {
        *module = SDBackendModule::DIFFUSION;
        return true;
    }
    if (name == "te" || name == "clip" || name == "text" || name == "textencoder" || name == "textencoders" || name == "conditioner" || name == "cond" || name == "llm" || name == "t5" || name == "t5xxl") {
        *module = SDBackendModule::TE;
        return true;
    }
    if (name == "clipvision" || name == "vision") {
        *module = SDBackendModule::CLIP_VISION;
        return true;
    }
    if (name == "vae" || name == "firststage" || name == "autoencoder" || name == "tae") {
        *module = SDBackendModule::VAE;
        return true;
    }
    if (name == "controlnet" || name == "control") {
        *module = SDBackendModule::CONTROL_NET;
        return true;
    }
    if (name == "photomaker" || name == "photomakerid" || name == "pmid" || name == "photo") {
        *module = SDBackendModule::PHOTOMAKER;
        return true;
    }
    if (name == "upscaler" || name == "esrgan" || name == "hires") {
        *module = SDBackendModule::UPSCALER;
        return true;
    }
    if (name == "detector" || name == "adetailer" || name == "yolo") {
        *module = SDBackendModule::DETECTOR;
        return true;
    }
    if (name == "audioencoder" || name == "audio") {
        *module = SDBackendModule::AUDIO_ENCODER;
        return true;
    }
    return false;
}

static std::string module_assignment_name(const SDBackendAssignment& assignment, SDBackendModule module) {
    auto it = assignment.module_names.find(module);
    if (it != assignment.module_names.end()) {
        return it->second;
    }
    return assignment.default_name;
}

static std::string backend_cache_key(ggml_backend_t backend) {
    if (backend == nullptr) {
        return "";
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (dev != nullptr) {
        return lower_copy(ggml_backend_dev_name(dev));
    }
    const char* backend_name = ggml_backend_name(backend);
    return backend_name != nullptr ? lower_copy(backend_name) : "";
}

static std::string resolve_first_device_by_type(enum ggml_backend_dev_type type) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(type);
    if (dev == nullptr) {
        return "";
    }
    const char* dev_name = ggml_backend_dev_name(dev);
    if (dev_name != nullptr && dev_name[0] != '\0') {
        return dev_name;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char* reg_name   = reg != nullptr ? ggml_backend_reg_name(reg) : nullptr;
    return reg_name != nullptr ? reg_name : "";
}

static ggml_backend_dev_t resolve_first_device_by_registry_name(const std::string& name) {
    std::string lower = lower_copy(trim_copy(name));
    if (lower == "metal") {
        lower = "mtl";
    }
    if (lower.empty()) {
        return nullptr;
    }

    const size_t device_count = ggml_backend_dev_count();
    for (size_t i = 0; i < device_count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg == nullptr) {
            continue;
        }
        const char* reg_name = ggml_backend_reg_name(reg);
        if (reg_name != nullptr && lower_copy(reg_name) == lower) {
            return dev;
        }
    }
    return nullptr;
}

static ggml_backend_dev_t resolve_device_by_name(const std::string& name) {
    const std::string lower = lower_copy(trim_copy(name));
    if (lower.empty()) {
        return nullptr;
    }

    const size_t device_count = ggml_backend_dev_count();
    for (size_t i = 0; i < device_count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char* dev_name   = ggml_backend_dev_name(dev);
        if (dev_name != nullptr && lower_copy(dev_name) == lower) {
            return dev;
        }
    }
    return nullptr;
}

static std::string backend_device_name(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return "";
    }
    const char* name = ggml_backend_dev_name(dev);
    if (name != nullptr && name[0] != '\0') {
        return name;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char* reg_name   = reg != nullptr ? ggml_backend_reg_name(reg) : nullptr;
    return reg_name != nullptr ? reg_name : "";
}

static ggml_backend_buffer_t ggml_backend_tensor_buffer(const struct ggml_tensor* tensor) {
    if (tensor == nullptr) {
        return nullptr;
    }

    return tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
}

static bool ggml_backend_tensor_is_host_accessible(const struct ggml_tensor* tensor) {
    if (tensor == nullptr || tensor->data == nullptr) {
        return false;
    }

    ggml_backend_buffer_t buffer = ggml_backend_tensor_buffer(tensor);
    return buffer == nullptr || ggml_backend_buffer_is_host(buffer);
}

static size_t ggml_backend_tensor_offset(const struct ggml_tensor* tensor, int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    return static_cast<size_t>(i0 * tensor->nb[0] + i1 * tensor->nb[1] + i2 * tensor->nb[2] + i3 * tensor->nb[3]);
}

template <typename T>
static void ggml_backend_tensor_write_scalar(const struct ggml_tensor* tensor, int64_t i0, int64_t i1, int64_t i2, int64_t i3, T value) {
    const size_t offset = ggml_backend_tensor_offset(tensor, i0, i1, i2, i3);

    if (ggml_backend_tensor_is_host_accessible(tensor)) {
        auto* dst = reinterpret_cast<T*>(reinterpret_cast<char*>(tensor->data) + offset);
        *dst      = value;
        return;
    }

    ggml_backend_tensor_set(const_cast<struct ggml_tensor*>(tensor), &value, offset, sizeof(T));
}

static void ggml_set_f32_nd(const struct ggml_tensor* tensor, int64_t i0, int64_t i1, int64_t i2, int64_t i3, float value) {
    switch (tensor->type) {
        case GGML_TYPE_I8:
            ggml_backend_tensor_write_scalar(tensor, i0, i1, i2, i3, static_cast<int8_t>(value));
            break;
        case GGML_TYPE_I16:
            ggml_backend_tensor_write_scalar(tensor, i0, i1, i2, i3, static_cast<int16_t>(value));
            break;
        case GGML_TYPE_I32:
            ggml_backend_tensor_write_scalar(tensor, i0, i1, i2, i3, static_cast<int32_t>(value));
            break;
        case GGML_TYPE_F16:
            ggml_backend_tensor_write_scalar(tensor, i0, i1, i2, i3, ggml_fp32_to_fp16(value));
            break;
        case GGML_TYPE_BF16:
            ggml_backend_tensor_write_scalar(tensor, i0, i1, i2, i3, ggml_fp32_to_bf16(value));
            break;
        case GGML_TYPE_F32:
            ggml_backend_tensor_write_scalar(tensor, i0, i1, i2, i3, value);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_ext_im_set_f32_1d(const struct ggml_tensor* tensor, int i, float value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = {0, 0, 0, 0};
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_f32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }

    switch (tensor->type) {
        case GGML_TYPE_I8:
            ggml_backend_tensor_write_scalar(tensor, i, 0, 0, 0, static_cast<int8_t>(value));
            break;
        case GGML_TYPE_I16:
            ggml_backend_tensor_write_scalar(tensor, i, 0, 0, 0, static_cast<int16_t>(value));
            break;
        case GGML_TYPE_I32:
            ggml_backend_tensor_write_scalar(tensor, i, 0, 0, 0, static_cast<int32_t>(value));
            break;
        case GGML_TYPE_F16:
            ggml_backend_tensor_write_scalar(tensor, i, 0, 0, 0, ggml_fp32_to_fp16(value));
            break;
        case GGML_TYPE_BF16:
            ggml_backend_tensor_write_scalar(tensor, i, 0, 0, 0, ggml_fp32_to_bf16(value));
            break;
        case GGML_TYPE_F32:
            ggml_backend_tensor_write_scalar(tensor, i, 0, 0, 0, value);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

bool add_rpc_devices(const std::string& servers) {
    const std::string in = trim_copy(servers);
    if (in.empty()) {
        return true;
    }
    auto rpc_servers = split_copy(in, ',');
    if (rpc_servers.empty()) {
        LOG_ERROR("invalid RPC servers specification: '%s'", servers.c_str());
        return false;
    }
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (!rpc_reg) {
        ggml_backend_load_all();
        rpc_reg = ggml_backend_reg_by_name("RPC");
    }
    if (!rpc_reg) {
        LOG_ERROR("RPC backend not found, cannot add RPC servers");
        return false;
    }
    typedef ggml_backend_reg_t (*ggml_backend_rpc_add_server_t)(const char* endpoint);
    ggml_backend_rpc_add_server_t ggml_backend_rpc_add_server_fn = (ggml_backend_rpc_add_server_t)ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (!ggml_backend_rpc_add_server_fn) {
        LOG_ERROR("RPC backend does not have ggml_backend_rpc_add_server function, cannot add RPC servers");
        return false;
    }
    for (const auto& server : rpc_servers) {
        LOG_INFO("Adding RPC server: %s", server.c_str());
        auto reg = ggml_backend_rpc_add_server_fn(server.c_str());
        if (!reg) {
            LOG_ERROR("failed to add RPC server: %s", server.c_str());
            return false;
        }
        ggml_backend_register(reg);
    }
    return true;
}

bool sd_add_rpc_servers(const char* servers) {
    return add_rpc_devices(servers ? servers : "");
}

static void ggml_backend_load_all_once() {
    // If the registry already has devices and the CPU backend is present,
    // assume either static registration or explicit host-side preloading has
    // completed and avoid rescanning the default paths.
    if (ggml_backend_dev_count() > 0 && ggml_backend_reg_by_name("CPU") != nullptr) {
        return;
    }
    // In dynamic-backend mode the backend modules are discovered at runtime,
    // so we must load them before asking for the CPU backend or its proc table.
    // If the host preloaded only a subset of backends, allow one default-path
    // scan so missing modules can still be discovered.
    static std::once_flag once;
    std::call_once(once, []() {
        if (ggml_backend_dev_count() > 0 && ggml_backend_reg_by_name("CPU") != nullptr) {
            return;
        }
        ggml_backend_load_all();
    });
}

bool sd_backend_is(ggml_backend_t backend, const std::string& name) {
    if (!backend) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev) {
        return false;
    }
    std::string dev_name = ggml_backend_dev_name(dev);
    return lower_copy(dev_name).find(lower_copy(name)) != std::string::npos;
}

bool sd_backend_is_amd_vulkan(ggml_backend_dev_t device) {
    if (device == nullptr)
        return false;
    const auto reg = ggml_backend_dev_backend_reg(device);
    if (reg == nullptr || std::strcmp(ggml_backend_reg_name(reg), "Vulkan") != 0)
        return false;
    const char* description = ggml_backend_dev_description(device);
    if (description == nullptr)
        return false;
    const auto name = lower_copy(description);
    return name.find("amd") != std::string::npos ||
           name.find("radeon") != std::string::npos ||
           name.find("radv") != std::string::npos;
}

ggml_backend_buffer_type_t sd_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    if (device == nullptr)
        return nullptr;
    auto type = ggml_backend_dev_host_buffer_type(device);
    if (type != nullptr) {
        const auto owner = ggml_backend_buft_get_device(type);
        // Older external ggml builds return device 0's host buffers even when AMD cannot import them.
        if (owner != device && (sd_backend_is_amd_vulkan(owner) || sd_backend_is_amd_vulkan(device)))
            return nullptr;
    }
    return type;
}

bool sd_backend_is_cuda_family(ggml_backend_t backend) {
    const auto dev = backend != nullptr ? ggml_backend_get_device(backend) : nullptr;
    const auto reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return false;
    }
    const char* name = ggml_backend_reg_name(reg);
    return std::strcmp(name, "CUDA") == 0 || std::strcmp(name, "ROCm") == 0 || std::strcmp(name, "MUSA") == 0;
}

bool sd_backend_uses_host_registration(ggml_backend_t backend) {
    if (!backend)
        return false;
    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    if (!reg)
        return false;
#ifdef SD_USE_CUDA
    if (std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0)
        return true;
#endif
#ifdef SD_USE_HIP
    if (std::strcmp(ggml_backend_reg_name(reg), "ROCm") == 0)
        return true;
#endif
    return false;
}

SDHostRegistration::Result SDHostRegistration::acquire(ggml_backend_t backend, ggml_backend_buffer_t buffer) {
    if (address_ || !sd_backend_uses_host_registration(backend) || !buffer ||
        ggml_backend_buffer_get_type(buffer) != ggml_backend_cpu_buffer_type())
        return Result::Unavailable;
    const auto dev   = ggml_backend_get_device(backend);
    const auto reg   = ggml_backend_dev_backend_reg(dev);
    void* ptr        = ggml_backend_buffer_get_base(buffer);
    const auto bytes = ggml_backend_buffer_get_size(buffer);
    if (!ptr || !bytes)
        return Result::Unavailable;
#ifdef SD_USE_CUDA
    if (std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0) {
        // A cached block can outlive the runner and be released on another thread.
        CUcontext previous = nullptr;
        if (cuCtxGetCurrent(&previous) != CUDA_SUCCESS)
            return Result::Unavailable;
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        cuCtxSetCurrent(previous);
        CUdevice device;
        CUcontext context;
        if (!props.caps.host_buffer || !props.device_id || cuDeviceGetByPCIBusId(&device, props.device_id) != CUDA_SUCCESS ||
            cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS)
            return Result::Unavailable;
        auto status = cuCtxPushCurrent(context);
        if (status == CUDA_SUCCESS) {
            status = cuMemHostRegister(ptr, bytes, CU_MEMHOSTREGISTER_PORTABLE);
            cuCtxPopCurrent(&context);
        }
        if (status != CUDA_SUCCESS) {
            cuDevicePrimaryCtxRelease(device);
            return status == CUDA_ERROR_OUT_OF_MEMORY ? Result::OutOfMemory : Result::Unavailable;
        }
        cuda_context_ = context;
        cuda_device_  = device;
    }
#endif
#ifdef SD_USE_HIP
    if (std::strcmp(ggml_backend_reg_name(reg), "ROCm") == 0) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.host_buffer)
            return Result::Unavailable;
        const auto status = hipHostRegister(ptr, bytes, hipHostRegisterPortable);
        if (status != hipSuccess) {
            (void)hipGetLastError();
            return status == hipErrorOutOfMemory ? Result::OutOfMemory : Result::Unavailable;
        }
    }
#endif
    address_ = ptr;
    owner_   = reg;
    return Result::Success;
}

bool SDHostRegistration::release() {
    if (!address_)
        return false;
#ifdef SD_USE_CUDA
    if (cuda_context_) {
        CUcontext context = static_cast<CUcontext>(cuda_context_);
        if (cuCtxPushCurrent(context) != CUDA_SUCCESS)
            return false;
        const auto status = cuMemHostUnregister(address_);
        cuCtxPopCurrent(&context);
        if (status != CUDA_SUCCESS)
            return false;
        cuDevicePrimaryCtxRelease(cuda_device_);
        cuda_context_ = nullptr;
    }
#endif
#ifdef SD_USE_HIP
    if (cuda_device_ == -1 && hipHostUnregister(address_) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
#endif
    address_     = nullptr;
    owner_       = nullptr;
    cuda_device_ = -1;
    return true;
}

static std::string get_default_backend_name() {
    ggml_backend_load_all_once();
    // should pick the same backend preference as ggml_backend_init_best
    std::string name = resolve_first_device_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!name.empty()) {
        return name;
    }
    name = resolve_first_device_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (!name.empty()) {
        return name;
    }
    return resolve_first_device_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
}

std::string sd_backend_resolve_name(const std::string& name) {
    ggml_backend_load_all_once();
    std::string requested = trim_copy(name);
    std::string lower     = lower_copy(requested);

    if (is_default_backend_token(lower)) {
        return get_default_backend_name();
    }
    if (lower == "gpu") {
        std::string result = resolve_first_device_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!result.empty()) {
            return result;
        }
        return resolve_first_device_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }

    if (ggml_backend_dev_t dev = resolve_first_device_by_registry_name(requested)) {
        return backend_device_name(dev);
    }

    const size_t device_count = ggml_backend_dev_count();
    for (size_t i = 0; i < device_count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        std::string dev_name   = ggml_backend_dev_name(dev);
        if (lower_copy(dev_name) == lower) {
            return dev_name;
        }
    }

    for (size_t i = 0; i < device_count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        std::string dev_name   = ggml_backend_dev_name(dev);
        std::string dev_lower  = lower_copy(dev_name);
        if (dev_lower.rfind(lower, 0) == 0) {
            return dev_name;
        }
    }

    return "";
}

static bool backend_name_exists(const std::string& name) {
    return !sd_backend_resolve_name(name).empty();
}

static ggml_backend_t init_named_backend(const std::string& name) {
    ggml_backend_load_all_once();
    LOG_VERBOSE("Initializing backend: %s", name.c_str());
    if (trim_copy(name).empty()) {
        return ggml_backend_init_best();
    }

    if (ggml_backend_dev_t dev = resolve_device_by_name(name)) {
        return ggml_backend_dev_init(dev, nullptr);
    }
    if (ggml_backend_dev_t dev = resolve_first_device_by_registry_name(name)) {
        return ggml_backend_dev_init(dev, nullptr);
    }

    std::string resolved = sd_backend_resolve_name(name);
    if (ggml_backend_dev_t dev = resolve_device_by_name(resolved)) {
        return ggml_backend_dev_init(dev, nullptr);
    }
    if (ggml_backend_dev_t dev = resolve_first_device_by_registry_name(resolved)) {
        return ggml_backend_dev_init(dev, nullptr);
    }
    if (resolved.empty()) {
        return nullptr;
    }
    return ggml_backend_init_by_name(resolved.c_str(), nullptr);
}

bool sd_device_memory(const char* device, size_t* free_bytes, size_t* total_bytes) {
    if (device == nullptr || free_bytes == nullptr || total_bytes == nullptr) {
        return false;
    }
#ifdef SD_USE_CUDA
    // ggml's device discovery and memory query can leave another GPU selected
    // on the calling thread.
    CUcontext previous = nullptr;
    if (cuCtxGetCurrent(&previous) != CUDA_SUCCESS) {
        previous = nullptr;
    }
#endif
    if (ggml_backend_dev_count() == 0) {
        ggml_backend_load_all();
    }
    ggml_backend_dev_t dev = resolve_device_by_name(device);
    if (dev != nullptr) {
        *free_bytes  = 0;
        *total_bytes = 0;
        ggml_backend_dev_memory(dev, free_bytes, total_bytes);
    }
#ifdef SD_USE_CUDA
    CUcontext current = nullptr;
    if (cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != previous) {
        cuCtxSetCurrent(previous);
    }
#endif
    return dev != nullptr;
}

bool sd_backend_is_cpu(ggml_backend_t backend) {
    if (backend == nullptr) {
        return false;
    }
    auto dev = ggml_backend_get_device(backend);
    if (dev == nullptr) {
        return false;
    }
    // ggml_backend_dev_type() can query the driver on every call (CUDA reads all device
    // properties), and this check runs inside per-tensor residency loops.
    static std::mutex mutex;
    static std::unordered_map<ggml_backend_dev_t, bool> is_cpu_by_device;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = is_cpu_by_device.find(dev);
    if (it == is_cpu_by_device.end()) {
        it = is_cpu_by_device.emplace(dev, ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU).first;
    }
    return it->second;
}

sd::AllocStatus sd::backend_alloc_failure(ggml_backend_t backend) {
    if (backend == nullptr) {
        return AllocStatus::Failed;
    }
    return sd_backend_is_cpu(backend) ? AllocStatus::AllocFailed : AllocStatus::DeviceAllocFailed;
}

static int cuda_compiled_arch(ggml_backend_t backend) {
#ifdef SD_USE_CUDA
    if (!sd_backend_is(backend, "CUDA")) {
        return 0;
    }
    auto dev = ggml_backend_get_device(backend);
    if (dev == nullptr) {
        return 0;
    }
    static std::mutex mutex;
    static std::unordered_map<ggml_backend_dev_t, int> cache;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(dev);
    if (it != cache.end()) {
        return it->second;
    }
    const int arch = [&]() {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        CUdevice device;
        int major = 0, minor = 0;
        if (props.device_id == nullptr || cuInit(0) != CUDA_SUCCESS ||
            cuDeviceGetByPCIBusId(&device, props.device_id) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS) {
            return 0;
        }
        auto reg          = ggml_backend_dev_backend_reg(dev);
        auto get_features = reinterpret_cast<ggml_backend_get_features_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features"));
        if (get_features == nullptr) {
            return 0;
        }
        // Match ggml's highest compiled architecture for this device, including PTX fallback.
        const int cc      = 100 * major + 10 * minor;
        int compiled_arch = 0;
        for (auto feature = get_features(reg); feature != nullptr && feature->name != nullptr; ++feature) {
            if (std::strcmp(feature->name, "ARCHS") != 0 || feature->value == nullptr) {
                continue;
            }
            const char* arch = feature->value;
            while (*arch != '\0') {
                char* end        = nullptr;
                const long value = std::strtol(arch, &end, 10);
                if (end == arch) {
                    ++arch;
                    continue;
                }
                if (value <= cc && value > compiled_arch) {
                    compiled_arch = static_cast<int>(value);
                }
                arch = end;
            }
        }
        return compiled_arch;
    }();
    cache.emplace(dev, arch);
    return arch;
#else
    (void)backend;
    return 0;
#endif
}

bool sd_backend_supports_cuda_mma(ggml_backend_t backend) {
    const int arch = cuda_compiled_arch(backend);
    return arch == 700 || arch >= 750;
}

bool sd_backend_supports_hip_mma(ggml_backend_t backend) {
#ifdef SD_USE_HIP
    if (!sd_backend_is(backend, "ROCm")) {
        return false;
    }
    auto dev = ggml_backend_get_device(backend);
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);
    int device = 0;
    hipDeviceProp_t hip_props{};
    if (props.device_id == nullptr ||
        hipDeviceGetByPCIBusId(&device, props.device_id) != hipSuccess ||
        hipGetDeviceProperties(&hip_props, device) != hipSuccess) {
        return false;
    }
    const char* arch = hip_props.gcnArchName;
    if (std::strncmp(arch, "gfx", 3) != 0) {
        return false;
    }
    char* end        = nullptr;
    const long value = std::strtol(arch + 3, &end, 16);
    if (end == arch + 3 || (*end != '\0' && *end != ':')) {
        return false;
    }
    // Match the HIP FA kernels; keep unknown architecture families on the probe path.
    if (value >= 0x1100 && value < 0x1300) {
        return true;
    }
#ifdef SD_HIP_MFMA
    return value == 0x908 || value == 0x90a ||
           value == 0x940 || value == 0x941 || value == 0x942 || value == 0x950;
#else
    return false;
#endif
#else
    (void)backend;
    return false;
#endif
}

bool sd_backend_supports_conv_implicit_gemm(ggml_backend_t backend, bool conv3d) {
    if (backend == nullptr) {
        return false;
    }
    if (sd_backend_is(backend, "Vulkan") || sd_backend_is(backend, "MUSA")) {
        return true;
    }
    // CUDA/HIP Conv3d also implements SIMT implicit GEMM; Conv2d requires MMA.
    if (conv3d) {
        return sd_backend_is(backend, "CUDA") || sd_backend_is(backend, "ROCm");
    }
    return cuda_compiled_arch(backend) >= 750 || sd_backend_supports_hip_mma(backend);
}

ggml_backend_t sd_backend_cpu_init() {
    ggml_backend_load_all_once();
    auto backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    sd_ggml_register_extensions(backend);
    return backend;
}

bool sd_backend_cpu_set_n_threads(ggml_backend_t backend, int n_threads) {
    if (backend == nullptr) {
        return false;
    }
    auto dev = ggml_backend_get_device(backend);
    if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        auto reg                           = ggml_backend_dev_backend_reg(dev);
        auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (ggml_backend_set_n_threads_fn != nullptr) {
            ggml_backend_set_n_threads_fn(backend, n_threads);
            return true;
        }
    }
    return false;
}

void sd_backend_set_buffer_cache_enabled(ggml_backend_t backend, bool enabled) {
    auto dev = backend != nullptr ? ggml_backend_get_device(backend) : nullptr;
    if (dev == nullptr) {
        return;
    }
    auto reg                    = ggml_backend_dev_backend_reg(dev);
    using SetBufferCacheEnabled = void (*)(ggml_backend_t, bool);
    auto fn                     = reinterpret_cast<SetBufferCacheEnabled>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_buffer_cache_enabled"));
    if (fn != nullptr) {
        fn(backend, enabled);
    }
}

void sd_backend_clear_buffer_cache(ggml_backend_t backend) {
    auto dev = backend != nullptr ? ggml_backend_get_device(backend) : nullptr;
    if (dev == nullptr) {
        return;
    }
    auto reg               = ggml_backend_dev_backend_reg(dev);
    using ClearBufferCache = void (*)(ggml_backend_t);
    auto fn                = reinterpret_cast<ClearBufferCache>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_clear_buffer_cache"));
    if (fn != nullptr) {
        fn(backend);
    }
}

bool sd_backend_get_buffer_cache_memory(ggml_backend_dev_t device, size_t& free_bytes, size_t& total_bytes, size_t& cached_bytes) {
    auto reg                   = ggml_backend_dev_backend_reg(device);
    using GetBufferCacheMemory = void (*)(ggml_backend_dev_t, size_t*, size_t*, size_t*);
    auto fn                    = reinterpret_cast<GetBufferCacheMemory>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_buffer_cache_memory"));
    if (fn == nullptr) {
        ggml_backend_dev_memory(device, &free_bytes, &total_bytes);
        cached_bytes = 0;
        return false;
    }
    fn(device, &free_bytes, &total_bytes, &cached_bytes);
    return true;
}

void sd_backend_set_buffer_cache_limit(ggml_backend_dev_t device, size_t bytes) {
    auto reg                  = ggml_backend_dev_backend_reg(device);
    using SetBufferCacheLimit = void (*)(ggml_backend_dev_t, size_t);
    auto fn                   = reinterpret_cast<SetBufferCacheLimit>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_buffer_cache_limit"));
    if (fn != nullptr) {
        fn(device, bytes);
    }
}

ggml_backend_buffer_t sd_backend_try_alloc_buffer_from_cache(ggml_backend_buffer_type_t buft, size_t bytes) {
    auto device = ggml_backend_buft_get_device(buft);
    if (device == nullptr) {
        return nullptr;
    }
    auto reg                      = ggml_backend_dev_backend_reg(device);
    using TryAllocBufferFromCache = ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, size_t);
    auto fn                       = reinterpret_cast<TryAllocBufferFromCache>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_try_alloc_buffer_from_cache"));
    return fn != nullptr ? fn(buft, bytes) : nullptr;
}

const char* sd_get_system_info() {
    static std::string cache_info = []() -> std::string {
        ggml_backend_load_all_once();
        std::stringstream ss;
        ss << "System Info: \n";
        auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (dev != nullptr) {
            auto reg                          = ggml_backend_dev_backend_reg(dev);
            auto ggml_backend_get_features_fn = (ggml_backend_get_features_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
            if (ggml_backend_get_features_fn != nullptr) {
                ggml_backend_feature* feat = ggml_backend_get_features_fn(reg);
                while (feat->name && feat->value) {
                    ss << "   " << feat->name << " = " << feat->value << " | ";
                    feat++;
                }
            } else {
                LOG_WARN("unable to get CPU features");
            }
        } else {
            LOG_WARN("unable to get CPU features");
        }
        return ss.str();
    }();
    return cache_info.c_str();
}

static ggml_backend_t sd_get_default_backend() {
    ggml_backend_load_all_once();
    static std::once_flag once;
    std::call_once(once, []() {
        size_t dev_count = ggml_backend_dev_count();
        if (dev_count == 0) {
            LOG_ERROR("No devices found!");
        } else {
            LOG_VERBOSE("Found %zu backend devices:", dev_count);
            for (size_t i = 0; i < dev_count; ++i) {
                auto dev = ggml_backend_dev_get(i);
                LOG_VERBOSE("#%zu: %s", i, ggml_backend_dev_name(dev));
            }
        }
    });

    ggml_backend_t backend   = nullptr;
    const char* SD_VK_DEVICE = getenv("SD_VK_DEVICE");
    if (SD_VK_DEVICE != nullptr) {
        std::string sd_vk_device_str = SD_VK_DEVICE;
        try {
            unsigned long long device  = std::stoull(sd_vk_device_str);
            std::string vk_device_name = "Vulkan" + std::to_string(device);
            if (backend_name_exists(vk_device_name)) {
                LOG_INFO("Selecting %s as main device by env var SD_VK_DEVICE", vk_device_name.c_str());
                backend = init_named_backend(vk_device_name);
                if (!backend) {
                    LOG_WARN("Device %s requested by SD_VK_DEVICE failed to init. Falling back to the default device.", vk_device_name.c_str());
                }
            } else {
                LOG_WARN("Device %s requested by SD_VK_DEVICE was not found. Falling back to the default device.", vk_device_name.c_str());
            }
        } catch (const std::invalid_argument&) {
            LOG_WARN("SD_VK_DEVICE environment variable is not a valid integer (%s). Falling back to the default device.", SD_VK_DEVICE);
        } catch (const std::out_of_range&) {
            LOG_WARN("SD_VK_DEVICE environment variable value is out of range for `unsigned long long` type (%s). Falling back to the default device.", SD_VK_DEVICE);
        }
    }

    if (!backend) {
        std::string dev_name = get_default_backend_name();
        backend              = init_named_backend(dev_name);
        if (!backend && !dev_name.empty()) {
            LOG_WARN("device %s failed to init", dev_name.c_str());
        }
    }

    if (!backend) {
        LOG_WARN("loading CPU backend");
        backend = sd_backend_cpu_init();
    }

    if (sd_backend_is_cpu(backend)) {
        LOG_VERBOSE("Using CPU backend");
    }

    return backend;
}

bool sd_parse_backend_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error) {
    if (assignment == nullptr) {
        return false;
    }

    *assignment          = {};
    const std::string in = trim_copy(spec);
    if (in.empty()) {
        return true;
    }

    for (const std::string& raw_part : split_copy(in, ',')) {
        const std::string part = trim_copy(raw_part);
        if (part.empty()) {
            continue;
        }

        const size_t eq = part.find('=');
        if (eq == std::string::npos) {
            assignment->set_default(part);
            continue;
        }

        const std::string key   = trim_copy(part.substr(0, eq));
        const std::string value = trim_copy(part.substr(eq + 1));
        if (key.empty() || value.empty()) {
            if (error != nullptr) {
                *error = "invalid backend assignment '" + part + "'";
            }
            return false;
        }

        const std::string key_lower = lower_copy(key);
        if (key_lower == "all" || key_lower == "default" || key_lower == "*") {
            assignment->set_default(value);
            continue;
        }

        SDBackendModule module = SDBackendModule::DIFFUSION;
        if (!parse_backend_module(key, &module)) {
            if (error != nullptr) {
                *error = "unknown backend module '" + key + "'";
            }
            return false;
        }
        assignment->set_module(module, value);
    }
    return true;
}

static bool parse_operation_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error, bool convolution) {
    const std::string operation = convolution ? "direct convolution" : "flash attention";
    if (assignment == nullptr) {
        return false;
    }
    SDBackendAssignment result;
    result.set_default("auto");
    std::istringstream stream(spec);
    std::string part;
    while (std::getline(stream, part, ',')) {
        SDBackendAssignment entry;
        if (!sd_parse_backend_assignment(part, &entry, error)) {
            return false;
        }
        auto valid_mode = [&](const std::string& mode) {
            if (mode == "on" || mode == "off" || mode == "auto") {
                return true;
            }
            if (error != nullptr) {
                *error = "invalid " + operation + " mode '" + mode + "': expected on, off, or auto";
            }
            return false;
        };
        if (!entry.default_name.empty()) {
            if (!valid_mode(entry.default_name)) {
                return false;
            }
            result.set_default(entry.default_name);
        }
        for (const auto& setting : entry.module_names) {
            switch (setting.first) {
                case SDBackendModule::DIFFUSION:
                case SDBackendModule::VAE:
                case SDBackendModule::CONTROL_NET:
                    break;
                case SDBackendModule::TE:
                case SDBackendModule::CLIP_VISION:
                case SDBackendModule::AUDIO_ENCODER:
                    if (!convolution) {
                        break;
                    }
                    [[fallthrough]];
                default:
                    if (error != nullptr) {
                        *error = operation + " is not configurable for module '" + sd_backend_module_name(setting.first) + "'";
                    }
                    return false;
            }
            if (!valid_mode(setting.second)) {
                return false;
            }
            result.set_module(setting.first, setting.second);
        }
    }
    *assignment = std::move(result);
    return true;
}

bool sd_parse_flash_attention_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error) {
    return parse_operation_assignment(spec, assignment, error, false);
}

bool sd_parse_conv_direct_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error) {
    return parse_operation_assignment(spec, assignment, error, true);
}

bool sd_is_sage_attention(const std::string& type) {
    return type == "sage" || type == "sage1" || type == "sage2" || type == "sage2++" || type == "sage3";
}

bool sd_parse_attn_type_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error) {
    if (assignment == nullptr) {
        return false;
    }
    auto normalize = [&](std::string type, std::string* out) {
        type = lower_copy(trim_copy(type));
        if (type == "i8") {
            type = "int8";
        }
        if (type != "auto" && type != "flash" && !sd_is_sage_attention(type) && type != "int8" && type != "sol" && type != "spark" && type != "off") {
            if (error != nullptr) {
                *error = "invalid attention type '" + type + "': expected auto, flash, sage, sage1, sage2, sage2++, sage3, int8 (i8), sol, spark, or off";
            }
            return false;
        }
        *out = type;
        return true;
    };
    SDBackendAssignment result;
    result.set_default("auto");
    for (const std::string& part : split_copy(spec, ',')) {
        SDBackendAssignment entry;
        if (!sd_parse_backend_assignment(part, &entry, error)) {
            return false;
        }
        std::string type;
        if (!entry.default_name.empty()) {
            if (!normalize(entry.default_name, &type)) {
                return false;
            }
            result.set_default(type);
        }
        for (const auto& setting : entry.module_names) {
            switch (setting.first) {
                case SDBackendModule::DIFFUSION:
                case SDBackendModule::VAE:
                case SDBackendModule::CONTROL_NET:
                case SDBackendModule::TE:
                case SDBackendModule::CLIP_VISION:
                case SDBackendModule::AUDIO_ENCODER:
                    break;
                default:
                    if (error != nullptr) {
                        *error = std::string("attention type is not configurable for module '") + sd_backend_module_name(setting.first) + "'";
                    }
                    return false;
            }
            if (!normalize(setting.second, &type)) {
                return false;
            }
            if (setting.first != SDBackendModule::DIFFUSION && (sd_is_sage_attention(type) || type == "int8" || type == "sol" || type == "spark")) {
                if (error != nullptr) {
                    *error = "attention type '" + type + "' is only implemented for the diffusion model, not '" + sd_backend_module_name(setting.first) + "'";
                }
                return false;
            }
            result.set_module(setting.first, type);
        }
    }
    *assignment = std::move(result);
    return true;
}

std::string sd_attn_type_for_module(const SDBackendAssignment& assignment, SDBackendModule module) {
    const std::string type = assignment.get(module);
    if (module != SDBackendModule::DIFFUSION && (sd_is_sage_attention(type) || type == "int8" || type == "sol" || type == "spark")) {
        return "auto";
    }
    return type.empty() ? "auto" : type;
}

bool sd_parse_linear_type_assignment(const std::string& spec, SDBackendAssignment* assignment, std::string* error) {
    if (!sd_parse_backend_assignment(spec, assignment, error)) {
        return false;
    }
    const auto valid_mode = [](const std::string& mode) {
        return mode == "auto" || mode == "i8" || mode == "raw";
    };
    if (assignment->empty() ||
        (!assignment->default_name.empty() && !valid_mode(assignment->default_name)) ||
        !std::all_of(assignment->module_names.begin(), assignment->module_names.end(),
                     [&](const auto& entry) { return valid_mode(entry.second); })) {
        if (error) {
            *error = "linear_type expects auto, i8, raw, or module assignments such as dit=i8";
        }
        return false;
    }
    return true;
}

bool SDBackendAssignment::empty() const {
    return default_name.empty() && module_names.empty();
}

std::string SDBackendAssignment::get(SDBackendModule module) const {
    return module_assignment_name(*this, module);
}

void SDBackendAssignment::set_default(const std::string& name) {
    default_name = trim_copy(name);
}

void SDBackendAssignment::set_module(SDBackendModule module, const std::string& name) {
    module_names[module] = trim_copy(name);
}

void SDBackendHandleDeleter::operator()(ggml_backend_t backend) const {
    try {
        ggml_backend_free(backend);
    } catch (const std::exception& error) {
        LOG_ERROR("backend cleanup failed: %s", error.what());
    } catch (...) {
        LOG_ERROR("backend cleanup failed: unknown exception");
    }
}

SDBackendManager::~SDBackendManager() {
    reset();
}

void SDBackendManager::reset() {
    backends_.clear();
    runtime_assignment_    = {};
    params_assignment_     = {};
    split_mode_assignment_ = {};
}

static std::vector<std::string> split_device_list(const std::string& value) {
    std::vector<std::string> names;
    for (const std::string& raw : split_copy(value, '&')) {
        const std::string name = trim_copy(raw);
        if (!name.empty()) {
            names.push_back(name);
        }
    }
    return names;
}

static std::string primary_device_name(const std::string& value) {
    std::vector<std::string> names = split_device_list(value);
    return names.empty() ? std::string() : names.front();
}

ggml_backend_t SDBackendManager::runtime_backend(SDBackendModule module) {
    return init_cached_backend(primary_device_name(runtime_assignment_.get(module)));
}

ggml_backend_t SDBackendManager::existing_backend(ggml_backend_dev_t device) const {
    const auto& backends = shared_backends_ ? *shared_backends_ : backends_;
    for (const auto& entry : backends) {
        if (ggml_backend_get_device(entry.second.get()) == device)
            return entry.second.get();
    }
    return nullptr;
}

std::vector<ggml_backend_t> SDBackendManager::runtime_backends(SDBackendModule module) {
    std::vector<ggml_backend_t> backends;
    for (const std::string& name : split_device_list(runtime_assignment_.get(module))) {
        ggml_backend_t backend = init_cached_backend(name);
        if (backend == nullptr) {
            LOG_ERROR("failed to initialize backend '%s' for module %s",
                      name.c_str(),
                      sd_backend_module_name(module));
            continue;
        }
        if (std::find(backends.begin(), backends.end(), backend) == backends.end()) {
            backends.push_back(backend);
        }
    }
    if (backends.empty()) {
        ggml_backend_t backend = runtime_backend(module);
        if (backend != nullptr) {
            backends.push_back(backend);
        }
    }
    return backends;
}

ggml_backend_t SDBackendManager::params_backend(SDBackendModule module) {
    std::string name = params_assignment_.get(module);
    if (name.empty()) {
        return runtime_backend(module);
    }
    if (is_disk_backend_token(name)) {
        return runtime_backend(module);
    }
    return init_cached_backend(name);
}

bool SDBackendManager::runtime_backend_is_cpu(SDBackendModule module) {
    return sd_backend_is_cpu(runtime_backend(module));
}

bool SDBackendManager::params_backend_is_cpu(SDBackendModule module) {
    return sd_backend_is_cpu(params_backend(module));
}

bool SDBackendManager::params_backend_is_disk(SDBackendModule module) const {
    return is_disk_backend_token(params_assignment_.get(module));
}

bool SDBackendManager::params_backend_follows_runtime(SDBackendModule module) const {
    return params_assignment_.get(module).empty();
}

bool SDBackendManager::runtime_backend_supports_host_buffer(SDBackendModule module) {
    ggml_backend_t backend = runtime_backend(module);
    if (backend == nullptr) {
        return false;
    }
    if (sd_backend_is_cpu(backend)) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    return props.caps.buffer_from_host_ptr;
}

bool SDBackendManager::init(const char* backend_spec,
                            const char* params_backend_spec,
                            const char* split_mode_spec,
                            std::string* error) {
    reset();

    if (!sd_parse_backend_assignment(SAFE_STR(backend_spec), &runtime_assignment_, error)) {
        return false;
    }
    if (!sd_parse_backend_assignment(SAFE_STR(params_backend_spec), &params_assignment_, error)) {
        return false;
    }
    if (!sd_parse_backend_assignment(SAFE_STR(split_mode_spec), &split_mode_assignment_, error)) {
        return false;
    }

    return validate(error);
}

SDSplitMode SDBackendManager::split_mode(SDBackendModule module) const {
    return lower_copy(trim_copy(split_mode_assignment_.get(module))) == "row" ? SDSplitMode::ROW
                                                                              : SDSplitMode::LAYER;
}

ggml_backend_buffer_type_t SDBackendManager::split_buffer_type(ggml_backend_t backend,
                                                               const std::vector<float>& tensor_split) {
    if (backend == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (dev == nullptr) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return nullptr;
    }
    auto fn = (ggml_backend_split_buffer_type_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type");
    if (fn == nullptr) {
        return nullptr;
    }
    int main_device        = -1;
    const size_t dev_count = ggml_backend_reg_dev_count(reg);
    for (size_t i = 0; i < dev_count; ++i) {
        if (ggml_backend_reg_dev_get(reg, i) == dev) {
            main_device = (int)i;
            break;
        }
    }
    if (main_device < 0) {
        return nullptr;
    }
    std::vector<float> padded_split(std::max<size_t>(tensor_split.size(), 64), 0.0f);
    std::copy(tensor_split.begin(), tensor_split.end(), padded_split.begin());
    return fn(main_device, padded_split.data());
}

bool SDBackendManager::validate(std::string* error) const {
    auto validate_single_runtime_name = [&](const std::string& name) -> bool {
        if (is_default_backend_token(name)) {
            return true;
        }
        if (is_disk_backend_token(name)) {
            if (error != nullptr) {
                *error = "backend 'disk' is only supported by params_backend";
            }
            return false;
        }
        if (!sd_backend_resolve_name(name).empty() || resolve_first_device_by_registry_name(name) != nullptr) {
            return true;
        }
        if (error != nullptr) {
            *error = "backend '" + name + "' was not found";
        }
        return false;
    };
    auto validate_runtime_name = [&](const std::string& name) -> bool {
        if (name.find('&') == std::string::npos) {
            return validate_single_runtime_name(name);
        }
        std::vector<std::string> names = split_device_list(name);
        if (names.empty()) {
            if (error != nullptr) {
                *error = "invalid backend device list '" + name + "'";
            }
            return false;
        }
        for (const std::string& entry : names) {
            if (is_default_backend_token(entry)) {
                if (error != nullptr) {
                    *error = "default backend token is not allowed in a device list '" + name + "'";
                }
                return false;
            }
            if (!validate_single_runtime_name(entry)) {
                return false;
            }
        }
        return true;
    };
    auto validate_params_name = [&](const std::string& name) -> bool {
        if (is_disk_backend_token(name)) {
            return true;
        }
        if (name.find('&') != std::string::npos) {
            if (error != nullptr) {
                *error = "params_backend does not accept device lists ('" + name + "')";
            }
            return false;
        }
        return validate_single_runtime_name(name);
    };
    auto validate_split_mode_name = [&](const std::string& name) -> bool {
        const std::string lower = lower_copy(trim_copy(name));
        if (lower.empty() || lower == "layer" || lower == "row") {
            return true;
        }
        if (error != nullptr) {
            *error = "invalid split mode '" + name + "' (expected layer or row)";
        }
        return false;
    };

    if (!validate_runtime_name(runtime_assignment_.default_name) ||
        !validate_params_name(params_assignment_.default_name) ||
        !validate_split_mode_name(split_mode_assignment_.default_name)) {
        return false;
    }
    for (const auto& kv : runtime_assignment_.module_names) {
        if (!validate_runtime_name(kv.second)) {
            return false;
        }
    }
    for (const auto& kv : params_assignment_.module_names) {
        if (!validate_params_name(kv.second)) {
            return false;
        }
    }
    for (const auto& kv : split_mode_assignment_.module_names) {
        if (!validate_split_mode_name(kv.second)) {
            return false;
        }
    }
    return true;
}

ggml_backend_t SDBackendManager::init_cached_backend(const std::string& name) {
    auto& backends         = shared_backends_ ? *shared_backends_ : backends_;
    std::string resolved   = sd_backend_resolve_name(name);
    std::string key        = lower_copy(resolved);
    ggml_backend_t backend = nullptr;

    if (!key.empty()) {
        auto it = backends.find(key);
        if (it != backends.end()) {
            return it->second.get();
        }
    } else if (!is_default_backend_token(name)) {
        LOG_ERROR("backend '%s' was not found", name.c_str());
        return nullptr;
    }

    backend = is_default_backend_token(name) ? sd_get_default_backend() : init_named_backend(resolved);
    if (backend == nullptr) {
        LOG_ERROR("failed to initialize backend '%s'", name.c_str());
        return nullptr;
    }

    std::string actual_key = backend_cache_key(backend);
    if (actual_key.empty()) {
        actual_key = !key.empty() ? key : lower_copy(trim_copy(name));
    }

    auto it = backends.find(actual_key);
    if (it != backends.end()) {
        ggml_backend_free(backend);
        return it->second.get();
    }

    SDBackendHandle handle(backend);
    sd_ggml_register_extensions(backend);
    backends.emplace(actual_key, std::move(handle));
    return backend;
}

const char* sd_backend_module_name(SDBackendModule module) {
    switch (module) {
        case SDBackendModule::DIFFUSION:
            return "diffusion";
        case SDBackendModule::TE:
            return "te";
        case SDBackendModule::CLIP_VISION:
            return "clip_vision";
        case SDBackendModule::VAE:
            return "vae";
        case SDBackendModule::CONTROL_NET:
            return "controlnet";
        case SDBackendModule::PHOTOMAKER:
            return "photomaker";
        case SDBackendModule::UPSCALER:
            return "upscaler";
        case SDBackendModule::DETECTOR:
            return "detector";
        case SDBackendModule::AUDIO_ENCODER:
            return "audio_encoder";
    }
    return "unknown";
}

void ggml_ext_backend_tensor_get_and_sync(ggml_backend_t backend, const ggml_tensor* tensor, void* data, size_t offset, size_t size) {
    if ((sd_backend_is(backend, "ROCm") || sd_backend_is(backend, "CUDA") || sd_backend_is(backend, "SYCL")) &&
        !sd_backend_is_cpu(backend)) {
        ggml_backend_tensor_get_async(backend, tensor, data, offset, size);
        ggml_backend_synchronize(backend);
        return;
    }

    ggml_backend_tensor_get(tensor, data, offset, size);
}

float ggml_ext_backend_tensor_get_f32(ggml_tensor* tensor) {
    GGML_ASSERT(tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_I32 || tensor->type == GGML_TYPE_BF16);
    float value;
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, &value, 0, sizeof(value));
    } else if (tensor->type == GGML_TYPE_BF16) {
        ggml_bf16_t bf16_value;
        ggml_backend_tensor_get(tensor, &bf16_value, 0, sizeof(bf16_value));
        value = ggml_bf16_to_fp32(bf16_value);
    } else if (tensor->type == GGML_TYPE_F16) {
        ggml_fp16_t f16_value;
        ggml_backend_tensor_get(tensor, &f16_value, 0, sizeof(f16_value));
        value = ggml_fp16_to_fp32(f16_value);
    } else {  // GGML_TYPE_I32
        int int32_value;
        ggml_backend_tensor_get(tensor, &int32_value, 0, sizeof(int32_value));
        value = (float)int32_value;
    }
    return value;
}

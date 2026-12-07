#include "backend_fit.h"
#include "config.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#endif

#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "ggml-backend.h"

namespace sd::backend_fit {

    static constexpr int64_t MiB = 1024ll * 1024;

    struct Device {
        ggml_backend_dev_t device = nullptr;
        std::string name;
        int64_t budget_bytes            = 0;
        enum ggml_backend_dev_type type = GGML_BACKEND_DEVICE_TYPE_GPU;
    };

    static bool uses_backend(ggml_backend_dev_t device, const char* name) {
        const auto reg = ggml_backend_dev_backend_reg(device);
        return reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), name) == 0;
    }

    static std::string budget_key(std::string name) {
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        return name;
    }

    static std::vector<Device> enumerate_gpu_devices(const sd::ggml_graph_cut::MaxVramAssignment& budgets,
                                                     const AvailableVRAM& available_vram) {
        std::vector<Device> out;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const auto type        = ggml_backend_dev_type(dev);
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                continue;
            }
            Device device;
            device.device     = dev;
            device.name       = ggml_backend_dev_name(dev);
            device.type       = type;
            size_t free_bytes = 0, total_bytes = 0;
            ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
            if (available_vram)
                free_bytes = available_vram(dev, free_bytes, total_bytes);
            const auto available_bytes = (int64_t)free_bytes;

            float gib = budgets.default_gib;
            auto it   = budgets.backend_gib.find(budget_key(device.name));
            if (it != budgets.backend_gib.end()) {
                gib = it->second;
            }
            if (gib > 0.f) {
                device.budget_bytes = (int64_t)std::min(gib * 1024.0 * MiB, (double)available_bytes);
            } else if (gib < 0.f) {
                device.budget_bytes = (int64_t)std::max<double>(available_bytes + gib * 1024.0 * MiB, 0);
            } else {
                device.budget_bytes = std::max<int64_t>(available_bytes - 512 * MiB, 0);
            }
            out.push_back(std::move(device));
        }
        return out;
    }

    int64_t available_ram_bytes() {
#if defined(_WIN32)
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (GlobalMemoryStatusEx(&status)) {
            // Commit exhaustion can reject allocations while physical RAM is still available.
            return (int64_t)std::min(status.ullAvailPhys, status.ullAvailPageFile);
        }
#elif defined(__linux__)
        std::ifstream meminfo("/proc/meminfo");
        std::string key, unit;
        int64_t kib = 0;
        while (meminfo >> key >> kib >> unit) {
            if (key == "MemAvailable:" && unit == "kB" && kib >= 0) {
                return kib * 1024;
            }
        }
#elif defined(__APPLE__)
        const mach_port_t host = mach_host_self();
        vm_size_t page_size    = 0;
        vm_statistics64_data_t stats{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        const bool ok                = host_page_size(host, &page_size) == KERN_SUCCESS &&
                                       host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&stats, &count) == KERN_SUCCESS;
        mach_port_deallocate(mach_task_self(), host);
        if (ok) {
            return ((int64_t)stats.free_count + stats.inactive_count) * page_size;
        }
#endif
        return -1;
    }

    int64_t available_commit_bytes() {
#ifdef _WIN32
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (GlobalMemoryStatusEx(&status))
            return static_cast<int64_t>(status.ullAvailPageFile);
#endif
        return -1;
    }

    static size_t select_main_device(const std::vector<Device>& devices) {
        // Shared system memory must not make an integrated GPU outrank a discrete GPU.
        for (bool discrete : {true, false}) {
            size_t main_device = SIZE_MAX;
            for (size_t di = 0; di < devices.size(); ++di) {
                if ((devices[di].type == GGML_BACKEND_DEVICE_TYPE_GPU) != discrete) {
                    continue;
                }
                if (devices[di].budget_bytes > 0 &&
                    (main_device == SIZE_MAX || devices[di].budget_bytes > devices[main_device].budget_bytes)) {
                    main_device = di;
                }
            }
            if (main_device != SIZE_MAX) {
                return main_device;
            }
        }
        return SIZE_MAX;
    }

    static std::vector<Device> physical_budgets(const sd::ggml_graph_cut::MaxVramAssignment& budgets, const AvailableVRAM& available_vram) {
        std::vector<Device> devices;
        std::map<std::string, size_t> indices;
        for (auto& device : enumerate_gpu_devices(budgets, available_vram)) {
            const auto [it, inserted] = indices.emplace(physical_device_key(device.device), devices.size());
            if (inserted) {
                devices.push_back(std::move(device));
                continue;
            }
            auto& current = devices[it->second];
            // Backends of one card share its memory, including any --max-vram cap.
            const auto budget = std::min(current.budget_bytes, device.budget_bytes);
            if (device.type != current.type ? device.type == GGML_BACKEND_DEVICE_TYPE_GPU
                                            : uses_backend(device.device, "CUDA") && !uses_backend(current.device, "CUDA")) {
                current = std::move(device);
            }
            current.budget_bytes = budget;
        }
        return devices;
    }

    std::string select_default_backend(const sd::ggml_graph_cut::MaxVramAssignment& budgets, const AvailableVRAM& available_vram) {
        const auto fallback = sd_backend_resolve_name("");
        const auto devices  = physical_budgets(budgets, available_vram);
        const auto selected = select_main_device(devices);
        return selected == SIZE_MAX ? fallback : devices[selected].name;
    }

    static ggml_backend_dev_t find_cuda_alias(ggml_backend_dev_t device, const char* description) {
        ggml_backend_dev_t cuda = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            const auto other = ggml_backend_dev_get(i);
            if (other == device)
                continue;
            const bool is_cuda = uses_backend(other, "CUDA");
            if ((!is_cuda && !uses_backend(other, "Vulkan")) ||
                std::strcmp(ggml_backend_dev_description(other), description) != 0)
                continue;
            if (!is_cuda || cuda != nullptr)
                return nullptr;
            cuda = other;
        }
        return cuda;
    }

    std::string physical_device_key(ggml_backend_dev_t device) {
        if (device == nullptr)
            return {};
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(device, &props);
        if (props.device_id != nullptr && props.device_id[0])
            return std::string("pci:") + props.device_id;
        // Vulkan can lack a PCI ID. Only use the model name when it is unique in both backends.
        if (props.description != nullptr && props.description[0] && uses_backend(device, "Vulkan")) {
            if (const auto cuda = find_cuda_alias(device, props.description))
                return physical_device_key(cuda);
        }
        return std::string("dev:") + ggml_backend_dev_name(device);
    }

    std::vector<DeviceBudget> gpu_device_budgets(const sd::ggml_graph_cut::MaxVramAssignment& budgets, const AvailableVRAM& available_vram) {
        std::vector<DeviceBudget> result;
        for (auto& device : physical_budgets(budgets, available_vram))
            result.push_back({device.device, std::move(device.name), static_cast<size_t>(std::max<int64_t>(device.budget_bytes, 0))});
        return result;
    }

    bool prepare_vae_decode_retry_tiling(sd::TilingConfig& tiling_params,
                                         bool prefer_temporal_tiling,
                                         ggml_status status,
                                         int latent_tile_size_w,
                                         int latent_tile_size_h,
                                         int scale_factor) {
        // Execution failures can leave the device unusable; tiling only helps with allocation failures.
        if (status != GGML_STATUS_ALLOC_FAILED) {
            return false;
        }
        const char* retry_mode = nullptr;
        if (prefer_temporal_tiling && !tiling_params.temporal_tiling) {
            tiling_params.temporal_tiling = true;
            retry_mode                    = tiling_params.enabled ? "spatial+temporal" : "temporal";
        } else {
            if (latent_tile_size_w <= 0 || latent_tile_size_h <= 0 || scale_factor <= 0) {
                return false;
            }
            auto smaller_tile = [&](int size) {
                return std::min(size, std::max(4, size / 2));
            };
            const int tile_size_w = smaller_tile(latent_tile_size_w);
            const int tile_size_h = smaller_tile(latent_tile_size_h);
            if (tile_size_w == latent_tile_size_w && tile_size_h == latent_tile_size_h) {
                return false;
            }
            tiling_params.enabled     = true;
            tiling_params.rel_size_w  = 0.0f;
            tiling_params.rel_size_h  = 0.0f;
            tiling_params.tile_size_w = tile_size_w * scale_factor;
            tiling_params.tile_size_h = tile_size_h * scale_factor;
            retry_mode                = tiling_params.temporal_tiling ? "spatial+temporal" : "spatial";
            LOG_WARN("Reducing VAE decode tiles from %dx%d to %dx%d image pixels",
                     latent_tile_size_w * scale_factor, latent_tile_size_h * scale_factor,
                     tiling_params.tile_size_w, tiling_params.tile_size_h);
        }

        LOG_WARN("VAE decode ran out of memory; retrying with %s tiling",
                 retry_mode);
        return true;
    }

}  // namespace sd::backend_fit

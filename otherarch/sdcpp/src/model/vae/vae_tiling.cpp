#include "model/vae/vae.hpp"
#include "model_definition.h"

#include <climits>

#if defined(SD_USE_CUDA) || defined(SD_USE_HIP) || defined(SD_USE_MUSA) || defined(SD_USE_VULKAN)
#define SD_VAE_GPU_TILING
#include "core/vae_tile.h"
#include "ggml-alloc.h"
#include "weights/residency.h"
#endif

#ifdef SD_VAE_GPU_TILING
static const sd::VAETileOps* tile_ops(ggml_backend_t backend) {
    const auto reg         = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    const std::string name = ggml_backend_reg_name(reg);
#ifdef SD_USE_CUDA
    if (name == "CUDA")
        return &sd_cuda::vae_tile_ops;
#endif
#ifdef SD_USE_HIP
    if (name == "ROCm")
        return &sd_hip::vae_tile_ops;
#endif
#ifdef SD_USE_MUSA
    if (name == "MUSA")
        return &sd_musa::vae_tile_ops;
#endif
#ifdef SD_USE_VULKAN
    if (name == "Vulkan")
        return &sd_vulkan_vae::vae_tile_ops;
#endif
    return nullptr;
}

static std::vector<float> temporal_weights_for(const VAETemporalTilePlan& chunks, int total, int time_scale) {
    std::vector<float> weights;
    std::vector<float> sums(total);
    const int fade = chunks.overlap > 0 ? 1 + (chunks.overlap - 1) * time_scale : 0;
    for (const auto& chunk : chunks.tiles) {
        const int length = static_cast<int>(1 + (chunk.end - chunk.start - 1) * time_scale);
        for (int t = 0; t < length; ++t) {
            const float weight = vae_temporal_weight(chunk, t, length, fade);
            float& sum         = sums[chunk.start * time_scale + t];
            sum += weight;
            weights.push_back(weight);
            // Divide only on the last contribution to match host temporal blending.
            weights.push_back(chunk.last || t < chunks.stride * time_scale ? sum : 1.f);
        }
    }
    return weights;
}

static bool valid_output(ggml_backend_t backend, const ggml_tensor* output, const sd::VAETileLayout& l, bool image) {
    return output && output->buffer && ggml_backend_buffer_get_type(output->buffer) == ggml_backend_get_default_buffer_type(backend) &&
           output->type == GGML_TYPE_F32 && ggml_is_contiguous(output) && output->ne[0] == l.tile_w * l.scale &&
           output->ne[1] == l.tile_h * l.scale && output->ne[image ? 2 : 3] == l.colors && (!image || output->ne[3] == 1);
}

#endif

VAE::TileDecodeStatus VAE::decode_tiled_gpu(int n_threads,
                                            const sd::Tensor<float>& input,
                                            const sd::TilingConfig& tiling,
                                            bool circular_x,
                                            bool circular_y,
                                            bool silent,
                                            sd::Tensor<float>& result,
                                            sd::Tensor<uint8_t>* packed,
                                            const DecodeWindows* windows) {
#ifndef SD_VAE_GPU_TILING
    return TileDecodeStatus::Fallback;
#else
    const auto* ops        = runtime_backend ? tile_ops(runtime_backend) : nullptr;
    const auto& shape      = input.shape();
    const int scale        = get_scale_factor();
    const bool video       = input.dim() == 5;
    const auto* definition = find_model_definition(version);
    if (!ops || !definition || input.empty() || (input.dim() != 4 && !video) || shape.back() != 1 ||
        shape[0] * shape[1] > (INT_MAX - 255) / (scale * scale) || shape[2] > INT_MAX ||
        (video && shape[3] > INT_MAX) || (video && tile_decoder == TileDecoder::Image))
        return TileDecodeStatus::Fallback;

    const bool direct = !windows && !tiling.enabled;
    int tw = static_cast<int>(shape[0]), th = static_cast<int>(shape[1]);
    float factor = 0.f;
    if (!direct && !get_tile_sizes(tw, th, factor, tiling, shape[0], shape[1]))
        return TileDecodeStatus::Fallback;
    const int w            = static_cast<int>(shape[0]);
    const int h            = static_cast<int>(shape[1]);
    const int frames       = video ? static_cast<int>(shape[2]) : 1;
    const int channels     = static_cast<int>(shape[video ? 3 : 2]);
    const int colors       = definition->geometry.image_channels;
    const int time_scale   = get_temporal_tile_output_scale(VAETemporalDirection::DECODE);
    const int64_t expected = windows ? windows->frames : 1 + int64_t(frames - 1) * time_scale;
    if (expected <= 0 || expected > INT_MAX || (colors != 3 && colors != 4))
        return TileDecodeStatus::Fallback;
    const int total   = static_cast<int>(expected);
    const int stride  = windows ? windows->stride : total;
    const int overlap = windows ? windows->overlap : 0;
    const int padding = windows ? windows->padding : 0;
    const int decoded = stride + overlap + padding * (overlap ? 2 : 1);
    // Cache-dependent decoders finish all chunks of one spatial tile before moving on.
    // H3 instead finishes all spatial tiles of one independent window and reuses its canvas.
    const bool temporal  = !windows && frames > 1 && tiling.temporal_tiling && can_temporal_tile_decode();
    const bool streaming = temporal && tile_decoder == TileDecoder::Streaming;
    const bool blend     = temporal && !streaming;
    VAETemporalTilingConfig config;
    VAETemporalTilePlan chunks;
    if (temporal) {
        config = resolve_vae_temporal_tiling_config(tiling, get_default_temporal_tile_frames(VAETemporalDirection::DECODE),
                                                    get_default_temporal_tile_overlap(VAETemporalDirection::DECODE));
        chunks = make_decode_plan(frames, config);
    } else {
        const int length = windows ? windows->plan.tile_frames : frames;
        chunks           = make_vae_temporal_tile_plan(length, {length, 0});
    }
    const int tokens = std::min(chunks.tile_frames, frames);
    if (tokens <= 0 || channels <= 0 || tokens > 65535 / channels || stride + overlap > 65535 / colors)
        return TileDecodeStatus::Fallback;

    const auto weights           = blend ? temporal_weights_for(chunks, total, time_scale) : std::vector<float>{};
    const auto xs                = sd_tiling_plan_axis(w, tw, factor, circular_x || circular_x_enabled);
    const auto ys                = sd_tiling_plan_axis(h, th, factor, circular_y || circular_y_enabled);
    const size_t plane           = size_t(w) * h * scale * scale;
    const int64_t buffer_frames  = direct ? std::min(expected, int64_t(tokens) * time_scale) : stride + overlap;
    const size_t window_elements = plane * colors * buffer_frames;
    if (direct && (xs.size() != 1 || ys.size() != 1 || plane % 4 != 0))
        return TileDecodeStatus::Fallback;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors(ggml_init({7 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!tensors)
        return TileDecodeStatus::Fallback;
    auto* ctx               = tensors.get();
    const bool image_layout = tile_decoder == TileDecoder::Image;
    auto* tile              = image_layout ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tw, th, channels, 1)
                                           : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tw, th, tokens, channels);
    sd::VAETileLayout layout{{w, h, frames, tw, th, tokens, scale, decoded, padding, stride, overlap,
                              channels, colors, scale_input, stride + overlap, 0, 0},
                             tile,
                             ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w, h, frames, channels),
                             direct ? nullptr : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w * scale, h * scale, stride + overlap, colors),
                             overlap ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w * scale, h * scale, overlap, colors) : nullptr,
                             packed ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, window_elements / 4) : nullptr,
                             nullptr};
    auto* temporal_tile    = blend ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tw * scale, th * scale, total, colors) : nullptr;
    auto* temporal_weights = blend ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, weights.size()) : nullptr;
    const size_t bytes     = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, ggml_backend_get_default_buffer_type(runtime_backend));
    if (!bytes)
        return TileDecodeStatus::Fallback;
    auto tile_graph = [&](ggml_tensor* value, const VAETemporalTile& chunk) {
        return streaming ? build_temporal_tile_graph(value, chunk, config.decode_frames) : build_graph(value, true);
    };
    auto resize_output = [&](sd::Tensor<float>& fp32, sd::Tensor<uint8_t>* rgb) {
        if (rgb) {
            rgb->resize({colors, w * scale, h * scale, total});
            if (!video)
                rgb->squeeze_(3);
        } else {
            fp32.resize({w * scale, h * scale, total, colors, 1});
            if (!video)
                fp32.squeeze_(2);
        }
    };
    auto measure_tiles = [&](sd::DryRun* recorder) {
        struct DryTileScope {
            VAE& runner;
            sd::DryRun& recorder;
            sd::DryRun::ExternalInput previous;
            bool x, y;
            ~DryTileScope() {
                recorder.external_input = previous;
                runner.runner_end();
                runner.set_circular_axes(x, y);
            }
        } scope{*this, *recorder, recorder->external_input, circular_x_enabled, circular_y_enabled};
        set_circular_axes((circular_x || scope.x) && tw >= w, (circular_y || scope.y) && th >= h);
        if (streaming)
            free_cache_ctx_and_buffer();
        // Spatial tiles share a layout. Temporal chunks can differ in length and live caches.
        sd::DryRun::Fallback host_tiling;
        for (const auto& chunk : chunks.tiles) {
            auto get_graph = [&]() {
                const auto length        = chunk.end - chunk.start;
                auto* value              = length == tokens ? tile : ggml_new_tensor_4d(compute_ctx, GGML_TYPE_F32, tw, th, length, channels);
                recorder->external_input = {value, bytes};
                return tile_graph(value, chunk);
            };
            if (!GGMLRunner::compute(get_graph, n_threads, false, true).has_value())
                return false;
            if (recorder->plan_workspace && !chunk.first)
                break;
        }
        return true;
    };
    if (auto* recorder = sd::DryRun::active()) {
        if (!measure_tiles(recorder))
            return TileDecodeStatus::Fallback;
        resize_output(result, packed);
        return TileDecodeStatus::Success;
    }
    sd::Tensor<float> fp32;
    sd::Tensor<uint8_t> rgb;
    auto manager = residency_manager.lock();
    // The rolling window outlives individual graphs and must count against every graph's VRAM budget.
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(nullptr, ggml_backend_buffer_free);
    const auto owner = reinterpret_cast<uintptr_t>(&buffer);
    if (manager) {
        DeviceMemoryRequest request{runtime_backend, owner, bytes, 0, manager->context_vram_limit(runtime_backend)};
        request.quiet = true;
        if (manager->residency().reserve_compute_backend_capacity(request, {}, {}, {}, nullptr) != sd::AllocStatus::Success) {
            LOG_VERBOSE("VAE GPU tile buffers do not fit, using host tiling");
            return TileDecodeStatus::Fallback;
        }
    }
    buffer.reset(ggml_backend_alloc_ctx_tensors(ctx, runtime_backend));
    if (!buffer)
        return TileDecodeStatus::Fallback;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> packed_buffer(nullptr, ggml_backend_buffer_free);
    std::unique_ptr<sd::VAETileCache> cache;
    // One tile discovers reusable weights, the second packs them and later tiles reuse them.
    if (ops->cache && manager && !weight_adapter && !temporal && xs.size() * ys.size() >= 3)
        cache = ops->cache(runtime_backend, params_ctx);
    struct TileScope {
        VAE& runner;
        DeviceResidencyManager* manager;
        uintptr_t owner;
        bool x, y;
        ~TileScope() {
            ggml_backend_synchronize(runner.runtime_backend);
            runner.runner_end();
            runner.set_circular_axes(x, y);
            if (manager)
                manager->residency().remove_runtime_owner(owner);
        }
    } scope{*this, manager.get(), owner, circular_x_enabled, circular_y_enabled};
    if (manager) {
        manager->residency().register_runtime_owner(owner);
        manager->residency().update_runtime_residency(owner, runtime_backend, ggml_backend_buffer_get_size(buffer.get()));
    }
    set_circular_axes((circular_x || scope.x) && tw >= w, (circular_y || scope.y) && th >= h);
    ggml_backend_tensor_set(layout.latent, input.data(), 0, ggml_nbytes(layout.latent));

    if (blend)
        ggml_backend_tensor_set(temporal_weights, weights.data(), 0, ggml_nbytes(temporal_weights));
    resize_output(fp32, packed ? &rgb : nullptr);

    // The first chunk has no history. Size the shared workspace for the next chunk
    // before the first allocation can become stranded in the device buffer pool.
    if (streaming && chunks.tiles.size() > 1 && !runner_started() && !weight_adapter) {
        if (!runner_start())
            return TileDecodeStatus::Fallback;
        sd::DryRun probe;
        probe.plan_workspace = true;
        measure_tiles(&probe);
    }
    if (streaming)
        free_cache_ctx_and_buffer();

    auto bind_cache = [&]() {
        if (!cache->bytes || cache->bytes > ggml_backend_get_max_size(runtime_backend))
            return false;
        const size_t live = ggml_backend_buffer_get_size(buffer.get());
        DeviceMemoryRequest request{runtime_backend, owner, cache->bytes, live, manager->context_vram_limit(runtime_backend)};
        // Optional packing must never evict weights to make room for a second copy.
        if (!manager->residency().fits_compute_backend_capacity(request, {}, DeviceMemoryCheck::Inspect))
            return false;
        packed_buffer.reset(ggml_backend_alloc_buffer(runtime_backend, cache->bytes));
        if (!packed_buffer)
            return false;
        manager->residency().update_runtime_residency(owner, runtime_backend, live + ggml_backend_buffer_get_size(packed_buffer.get()));
        cache->bind(ggml_backend_buffer_get_base(packed_buffer.get()));
        LOG_VERBOSE("VAE tile packed weights %.2f MiB", cache->bytes / 1048576.);
        return true;
    };

    auto decode_tile = [&](TileSpan x, TileSpan y, int start) -> TileDecodeStatus {
        if (blend) {
            ggml_backend_synchronize(runtime_backend);
            ggml_backend_tensor_memset(temporal_tile, 0, 0, ggml_nbytes(temporal_tile));
        }
        int offset        = 0;
        int weight_offset = 0;
        for (const auto& chunk : chunks.tiles) {
            auto part        = layout;
            part.tile_frames = static_cast<int>(chunk.end - chunk.start);
            if (!ops->split(runtime_backend, part, x.offset, y.offset, start + static_cast<int>(chunk.start)))
                return TileDecodeStatus::Fallback;
            ggml_tensor* output = nullptr;
            auto get_graph      = [&]() -> ggml_cgraph* {
                auto* value = tile;
                if (part.tile_frames != tokens) {
                    value = ggml_new_tensor_4d(compute_ctx, GGML_TYPE_F32, tw, th, part.tile_frames, channels);
                    if (ggml_backend_tensor_alloc(tile->buffer, value, tile->data) != GGML_STATUS_SUCCESS)
                        return nullptr;
                }
                auto* graph = tile_graph(value, chunk);
                if (graph)
                    output = ggml_graph_node(graph, -1);
                return graph;
            };
            bool merged = false;
            auto merge  = [&]() {
                if (!valid_output(runtime_backend, output, part, image_layout))
                    return true;
                const auto n = image_layout ? 1 : output->ne[2];
                if (!temporal && n != decoded)
                    return true;
                if (temporal) {
                    if (blend) {
                        if (n != 1 + (part.tile_frames - 1) * time_scale)
                            return true;
                        offset             = static_cast<int>(chunk.start * time_scale);
                        part.canvas        = temporal_tile;
                        part.weights       = temporal_weights;
                        part.weight_offset = weight_offset;
                    }
                    if (n <= 0 || n > total - offset)
                        return true;
                    part.frame_offset   = offset;
                    part.decoded_frames = part.merge_frames = static_cast<int>(n);
                    offset += part.merge_frames;
                    weight_offset += part.merge_frames;
                }
                if (direct) {
                    // Streaming chunks already exclude overlap. Read each channel into
                    // its final frame range before the graph releases the output.
                    const size_t start = part.frame_offset;
                    if (n > buffer_frames)
                        return true;
                    if (packed) {
                        part.canvas = output;
                        part.stride = static_cast<int>(n);
                        if (!ops->finish(runtime_backend, part, part.stride, true, true))
                            return true;
                        ggml_backend_tensor_get_async(runtime_backend, part.packed, rgb.data() + start * plane * colors, 0, n * plane * colors);
                    } else {
                        for (int c = 0; c < colors; ++c) {
                            auto* dst = fp32.data() + (size_t(c) * total + start) * plane;
                            ggml_backend_tensor_get_async(runtime_backend, output, dst, c * output->nb[3], n * plane * sizeof(float));
                        }
                    }
                    ggml_backend_synchronize(runtime_backend);
                    merged = true;
                    return true;
                }
                merged = ops->merge(runtime_backend, part, x, y, output);
                return true;
            };
            if (!GGMLRunner::compute(get_graph, n_threads, false, true, merge).has_value())
                return last_compute_status() == GGML_STATUS_ALLOC_FAILED ? TileDecodeStatus::Fallback : TileDecodeStatus::Failed;
            if (cache && !packed_buffer && !bind_cache())
                cache.reset();
            if (!merged)
                return TileDecodeStatus::Fallback;
        }
        if (streaming)
            free_cache_ctx_and_buffer();
        if (temporal && offset != total)
            return TileDecodeStatus::Fallback;
        if (blend && !ops->merge(runtime_backend, layout, x, y, temporal_tile))
            return TileDecodeStatus::Fallback;
        return TileDecodeStatus::Success;
    };

    const int count = static_cast<int>(xs.size() * ys.size());
    if (direct) {
        const auto status = decode_tile(xs.front(), ys.front(), 0);
        if (status != TileDecodeStatus::Success)
            return status;
        if (packed) {
            *packed = std::move(rgb);
        } else {
            if (scale_input)
                scale_tensor_to_0_1(&fp32);
            result = std::move(fp32);
        }
        return TileDecodeStatus::Success;
    }
    if (!silent) {
        LOG_VERBOSE("VAE decode tile size: %dx%d pixels (%dx%d latent)", tw * scale, th * scale, tw, th);
        LOG_VERBOSE("%s %s tiling: %d tiles per window, chunks per tile %zu, %.2f MiB workspace, %s output",
                    get_desc().c_str(), ggml_backend_name(runtime_backend), count, chunks.tiles.size(), bytes / 1048576., packed ? "u8" : "f32");
    }
    const size_t window_count = windows ? windows->plan.tiles.size() : 1;
    for (size_t index = 0; index < window_count; ++index) {
        const int input_start = windows ? static_cast<int>(windows->plan.tiles[index].start) : 0;
        ggml_backend_tensor_memset(layout.canvas, 0, 0, ggml_nbytes(layout.canvas));
        int done = 0;
        if (!silent)
            report_tile_progress(0, count, 0.f);
        for (const auto& y : ys) {
            for (const auto& x : xs) {
                const auto begin  = ggml_time_ms();
                const auto status = decode_tile(x, y, input_start);
                if (status != TileDecodeStatus::Success) {
                    if (status == TileDecodeStatus::Fallback)
                        LOG_VERBOSE("VAE GPU tile decode unavailable, retrying with host tiling");
                    return status;
                }
                if (!silent)
                    report_tile_progress(++done, count, (ggml_time_ms() - begin) / 1000.f);
            }
        }
        const bool last        = index + 1 == window_count;
        const int start        = static_cast<int>(index) * stride;
        const int count_frames = last ? total - start : stride;
        if (!ops->finish(runtime_backend, layout, count_frames, start == 0, last))
            return TileDecodeStatus::Fallback;
        if (packed) {
            ggml_backend_tensor_get_async(runtime_backend, layout.packed, rgb.data() + plane * start * colors, 0, plane * count_frames * colors);
        } else {
            for (int c = 0; c < colors; ++c) {
                auto* dst = fp32.data() + (size_t(c) * total + start) * plane;
                ggml_backend_tensor_get_async(runtime_backend, layout.canvas, dst, c * layout.canvas->nb[3], plane * count_frames * sizeof(float));
            }
        }
        ggml_backend_synchronize(runtime_backend);
    }
    if (packed)
        *packed = std::move(rgb);
    else
        result = std::move(fp32);
    return TileDecodeStatus::Success;
#endif
}

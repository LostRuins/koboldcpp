## Use Flash Attention to save memory and improve speed.

DGL versions of the generation examples are linked below. Edit each script's
`var` block and follow the [DGL run instructions](../dgl/README.md).


Enabling flash attention for the diffusion model reduces memory usage by varying amounts of MB.
eg.:
 - flux 768x768 ~600mb
 - SD2 768x768 ~1400mb

`--attn-type auto|flash|off` controls flash attention. Its effect on speed depends
on GPU architecture, backend, driver, model, and tensor shapes. Automatic
selection uses backend rules and, for some paths, small probes; it does not
guarantee the fastest end-to-end generation. Compare `flash` and `off` with the
same model and generation settings over repeated runs, separating startup/probe
time from steady-state generation time. See [backend selection](backend.md)
for automatic selection rules and per-module overrides. You can also try
[quantized or sparse attention](#quantized-and-sparse-attention).

Watch for:
```
[INFO ] stable-diffusion.cpp:312  - Using flash attention in the diffusion model
```
and the compute buffer shrink in the debug log:
```
[DEBUG] ggml_runner.cpp:280 - flux compute buffer size: 650.00 MB(VRAM) on CUDA0 (peak across 1 segment)
```
This reports the actual peak compute workspace capacity per backend, including
CPU fallback. It excludes weights and cache buffers. Within a runner lifecycle,
the summary is printed only on the first graph or when backend capacities or the
segment count change.

## Quantized and sparse attention

Start with `--attn-type flash` as a baseline. Select one of the following
modes explicitly to compare it with flash attention. The default `auto` mode
never selects these kernels.

These modes require patched GGML and kernels compiled for your GPU. CUDA
requires Toolkit 12 or newer. HIP supports `sage` and `int8` on RDNA3, RDNA3.5
and RDNA4 for unmasked attention with head dimensions up to 128. See the
[HIP support table](sage_attention.md#hip) for version requirements.
[Vulkan](sage_attention.md#vulkan) supports `sage`, `sage1`, `sage2`, `sage2++` and `int8` for the
same layer shapes on devices with compatible INT8 and FP16 cooperative matrices.
`sage2` and `sage2++` additionally require native FP8 matrix operations.

| CLI option | Minimum CUDA GPU | When to try it |
| --- | --- | --- |
| `--attn-type sage` or `--sage-attn` | SM80 | Unmasked attention with head dimensions up to 128. Selects the highest supported [SageAttention version](sage_attention.md). |
| `--attn-type int8` or `--attn-type i8` | SM75 | Head dimensions up to 256, including layers with supported additive masks |
| `--attn-type spark` | SM80 | Long video sequences in Wan 2.1/2.2, LTX-2 and MiniMax H3 |

These options apply to the diffusion model, including the high-noise model
when present. Other modules keep their automatic settings. In DGL, set
`attn_type` on each `load_dit` call you want to change, for example
`load_dit(model_path, family = "wan2", attn_type = "spark")`.

Unsupported layers fall back to flash attention when available. If the build
or diffusion device lacks the requested SageAttention or `int8` kernel, loading the
diffusion model fails. With `spark`, an unsupported device also uses the
fallback path.

### SageAttention and INT8 attention

Attention quantization is independent of weight quantization. Use `sage1`,
`sage2`, `sage2++` or `sage3` to force a version. SageAttention3 uses NVFP4
for both matrix products on supported CUDA Blackwell GPUs. Earlier versions use
INT8 queries and keys with FP16 or FP8 probabilities and values.
INT8 attention uses 8-bit probabilities and values with INT32 accumulation.
On CUDA it can skip fully masked blocks of 64 keys. See the
[SageAttention guide](sage_attention.md) for kernel selection, mask layouts
and build instructions.

### Spark-Attn

Spark-Attn applies to video self-attention in Wan (including VACE) and LTX-2,
and to the main MiniMax H3 transformer. It requires at least 8,192 video tokens
and at most 131,072 total tokens. The layer must have unmasked F32 queries,
keys and values, equal query and key lengths, equal head counts and a head
dimension of 128.

For each query block, Spark-Attn computes token-level attention for the
highest-scoring 20% of video key blocks and uses weighted summaries for the
rest. Wan reference frames packed into the video sequence follow the same
rule. MiniMax H3 keeps blocks overlapping its conditioning prefix at token
level. That prefix counts only toward the total token limit. H3 can retry
with tiled flash attention if the full graph exceeds the device memory
budget during segmented execution.

### Compare speed and quality

Keep the seed, resolution, frame count and sampling settings fixed. Compare
output quality as well as time per step after warmup. Quantization and sparse
attention can change the result, and their preprocessing costs can outweigh
the savings on short sequences. Measure model loading and the first step
separately.

## Tune direct convolution.

`--conv-direct on|off|auto` selects direct convolution or the im2col-based
path. Performance depends on GPU architecture, backend, driver, model, and
tensor shapes, so enabling direct convolution can either improve or reduce speed.

Automatic selection uses small benchmarks on Vulkan and implicit GEMM checks
on other backends. It does not guarantee the fastest end-to-end generation.
Compare `on` and `off` with the same model and generation settings over
repeated runs, keeping flash attention unchanged and separating startup/probe
time from steady-state generation time. See [backend selection](backend.md)
for automatic selection rules and per-module overrides.

## Run conditional and unconditional CFG in one batched UNet forward.

For UNet models, the conditional and unconditional guidance branches are
concatenated into a single batch of two and run through one UNet forward per
step instead of two separate forwards. This is enabled by default whenever the
run qualifies for it.

Use `--batched-cfg off` to force separate conditional and unconditional
forwards. SYCL automatically uses separate forwards in builds configured with
`SD_USE_UPSTREAM_GGML=ON`.

In DGL mode the flag sets `batched_cfg` on the execution context. Compatible
`cfg(positive, negative, ...)` branches use batching automatically; combinations
that require separate forwards retain their original execution. See
[DGL context execution settings](../dgl.md#context-execution-settings).

## Use VAE tiling to reduce encode and decode memory usage.

`--vae-tiling` enables spatial tiling for both VAE encoding and decoding. The
default tile size is 256x256 **image pixels**, independent of the VAE scale factor:

```shell
--vae-tiling --vae-tile-size 256x256 --vae-tile-overlap 0.5
```

`--vae-tile-size` accepts one size or `WIDTHxHEIGHT`. A zero dimension uses the
256-pixel default. Sizes are rounded down to a multiple of the VAE scale factor
and capped at the current input dimensions. Explicit sizes below four latent
pixels per axis (or the full axis when it is smaller) are rejected. Encoding and
decoding use the same spatial sizes, without an additional encoding multiplier.
Inputs that fit within a tile are processed as one tile.

For a 512x512 image with the default 50% overlap, both encoding and decoding use
3x3 tiles. A 256-pixel tile corresponds to 32 latent pixels for an 8x VAE, 16 for
a 16x VAE, and 8 for a 32x VAE. Smaller tiles reduce each graph's memory demand,
but overlapping work can increase processing time and tiling can affect image
quality, especially during encoding. Use larger tiles when more context is needed.

`--vae-relative-tile-size` overrides the absolute size on each axis with a positive
value. Values up to and including 1 specify a fraction of the current input size;
values greater than 1 specify a target number of tiles per axis, accounting for
overlap. For example, `0.5x0.5` uses half the width and height in both encode and
decode. The target overlap is clamped to 0 through 0.5 and the actual overlap is
adjusted to fit the image. Size and overlap options require `--vae-tiling`.

**Migration:** `--vae-tile-size` and the C/JSON fields `tile_size_w` and
`tile_size_h` now use image pixels instead of latent units. The C/JSON fields
`tile_size_x/y` have been renamed to `tile_size_w/h`, and `rel_size_x/y` to
`rel_size_w/h`. The command-line option names are unchanged. For example, an old
decode tile size of 32 corresponds to 256 pixels for an 8x VAE or 512 pixels for a
16x VAE. Encoding no longer enlarges explicit or relative tile sizes.

The main VAE decode path retries allocation failures with smaller tiles, even
without `--vae-tiling`. Supported video VAEs first try temporal tiling; spatial
retries use at most 256-pixel tiles initially and then halve the effective tile
dimensions down to the minimum size. Each spatial retry must reduce the effective
tile size. These runtime adjustments do not change the caller's parameters.
Execution failures are not retried.

The VAE encode path retries allocation failures the same way. It starts from the
tile size the encoder's tiling resolver actually produces -- for VAEs that force
tiling, 256 pixels even with `--vae-tiling` off -- and then halves the effective
tile dimensions down to the minimum size. So for a 1024x1024 input with
`--vae-tiling` off, the first retry goes straight to 128x128. Each spatial retry
must reduce the effective tile size. Execution failures are not retried.

`--temporal-tiling` remains independent of spatial tiling. The original MiniMax-H3
video VAE uses spatial tiling (256x256 pixels and 25% overlap by default) and its own
temporal windows. With `--vae-tiling`, its overlap follows `--vae-tile-overlap` and
explicit spatial sizes are honored.

With the bundled ggml, CUDA, HIP, MUSA and Vulkan can split and blend spatial
tiles on the GPU during VAE decoding. This applies to AutoEncoderKL (including
SD, SDXL and FLUX), TAESD, TAEHV for Wan and Qwen Image, Mage, Wan (including
Qwen Image), LTX, Hunyuan Video and the original H3 video and image decoders.
The same path runs when a memory retry enables spatial tiling. The decoder
processes one spatial tile at a time and copies the result to the host in the
requested output format.

The GPU workspace includes the latent and an FP32 output buffer. For video,
the original H3 decoder only needs a rolling window. Other video decoders
reserve space for the full output and process temporal chunks in order within
each spatial tile. If the workspace does not fit, the decoder falls back to
host-side tiling with the same tile settings. SeedVR2, Sol-H3, the tiny H3
decoder and VAE encoding still use host-side tiling, as do other backends and
upstream ggml builds.

[Sol-H3-VAE](../models/minimax_h3.md#sol-h3-vae-decoding)
decodes the whole clip by default and supports opt-in spatial and block-aligned
temporal tiling. Tiling may affect output quality.

## Use params backend to reduce VRAM or RAM usage.

`--params-backend` controls where model parameters are kept. If it is not set, parameters are kept on the `--backend` device, and weights that do not fit move to RAM, then disk. See [weight residency](backend.md#weight-residency).

Use CPU params to reduce VRAM usage:

```shell
--backend cuda0 --params-backend cpu
```

This keeps model weights in system RAM and moves them to the runtime backend when needed. In the example CLI/server, `--offload-to-cpu` is a compatibility shortcut that prepends `*=cpu` to `--params-backend` before creating the context, so explicit module assignments can still override it:

```shell
--offload-to-cpu --params-backend te=disk
```

Use disk params to reduce both VRAM and RAM usage:

```shell
--backend cuda0 --params-backend disk
```

This reloads parameters from the model file on demand, retains unpinned compute copies while space permits, and releases them under pressure or at module-run completion. It has the lowest source-memory residency, but can be slower because evicted weights must be read again. `disk` is never selected implicitly; set it explicitly when RAM usage matters more than reload cost.

Per-module assignments can target only the largest modules:

```shell
--backend cuda0 --params-backend diffusion=disk,te=cpu,vae=cpu
```

See [backend selection](./backend.md) for full syntax.

## Run models that don't fit in VRAM (automatic segmented execution).

No flag is required. By default, auto-fit keeps the weights that fit on the GPU and stores the rest in RAM, and automatic graph-cut execution loads each segment's weights as needed. See [weight residency](backend.md#weight-residency).

`--offload-to-cpu` (or `--params-backend cpu`) instead keeps all source parameters in system RAM and creates compute-side GPU replicas on demand. Unpinned replicas remain resident for reuse, but automatic graph-cut execution evicts them from the last segment backward when the next weight or compute allocation needs space. Disk-backed parameters follow the same policy without retaining a RAM source copy.

On CUDA and HIP, the runner registers CPU weight buffers for asynchronous
transfer when it needs them. If registration runs out of memory, the runner
unregisters idle weights from lower-priority components and retries. Their
data stays in RAM for reuse. There is no fixed percentage of RAM reserved for
registration. `--max-ram` counts registered and pageable weights alike.

On AMD Vulkan devices, CPU-offloaded weights use pageable system RAM. Other
Vulkan devices try to store offloaded weight blocks in `Vulkan_Host` and fall
back to pageable RAM if pinned memory is unavailable.

Backends with pinned host buffers can upload pageable weights through two
reusable staging slots of up to 64 MiB each per transfer queue. This adds a CPU
copy. The runner queues the current segment's computation before filling the
slots for the next segment. If it cannot allocate staging memory, uploads
from pageable RAM may block.

When a graph has cut markers and its missing weights plus incremental compute workspace exceed the available device headroom — or when `--segmented-compute on` is set — it runs its fixed segment list in order. An existing monolithic workspace can be reused without a new allocation. An explicit `--max-vram` budget includes resident managed weights, compute and cache buffers registered by runners sharing the device, and ggml's idle buffer pool. The current segment's weights are pinned during compute. On devices that support asynchronous transfer, the runner can upload weights for the next segment with parameters while the current segment computes. No opt-in streaming flag is required.

During segmented execution, `Weights ready` shows how far the graph can run
in order with weights already prepared or available for compute. Each graph
starts by counting consecutive ready segments from the beginning. A pending
upload or a read into RAM alone does not count as GPU readiness. `Compute done`
counts segments that have finished executing in this graph.

For disk-backed weights, the runner can read ahead for several segments while
the current segment runs. Reads for later segments stay in RAM until their
segment is next. With pinned host memory and available VRAM, the runner
can overlap that upload with further reads and the current computation.
CPU-offloaded weights can use the same pipeline on first use. The runner can
keep the prefetched host buffer as the RAM copy for later iterations.

Backends with asynchronous transfers, events and pinned host buffers can
also keep an upload as the device copy when the weights use the compute
backend's default device memory. This includes eligible CUDA, HIP, MUSA,
Vulkan and SYCL devices. Actual overlap depends on the transfer queue and
available memory. Weights outside the read budget load on demand.

On a single device, the runner can use spare RAM to prefetch the next
model's weights while the current model runs. This can reduce the wait
between stages. Use `--max-ram` to limit RAM used for weights or
`--disable-prefetch` to turn off all weight prefetching.

When planning a new monolithic workspace allocation, the runner requires an
additional 128 MiB in both available device memory and any explicit managed
budget. New device allocations also leave 512 MiB free for backend scratch
buffers and allocations still in use. Windows CUDA leaves 1 GiB free.
On Linux, Vulkan also leaves 1 GiB free on discrete AMD GPUs with at least
6 GiB of total VRAM. A graph that reuses its resident
weights and workspace still checks the managed budget.

- `--max-vram <GiB>` optionally lowers the live-memory limit. A positive value is a managed per-device budget, `0` uses the device's current free memory without an explicit budget, and a negative value snapshots free memory at startup while reserving that many GiB (`--max-vram -1` reserves about 1 GiB). Driver contexts and unrelated external allocations remain outside the managed budget.
- `--max-ram <GiB>` caps host memory used by managed weight buffers in `sd-cli` and `sd-server`, including DGL runs. Use a nonnegative value. `0` disables the explicit cap. Temporary compute buffers are outside this budget.
- `--disable-prefetch` disables asynchronous weight prefetch while retaining synchronous loading, eviction, and segmented execution.
- `--segmented-compute auto|on|off` (default `auto`) controls segmented execution: `auto` preserves the memory-based selection, `on` runs graphs with cut markers segment by segment even when the whole graph fits in memory, and `off` forces monolithic graph execution for diagnostics or compatibility. Each segment is a separate GPU submission, which may help long-running jobs (for example multi-megapixel diffusion steps on AMD Vulkan) stay under driver watchdog timeouts, but does not guarantee it — an individual segment may still exceed the timeout, and raising the driver timeout remains an alternative; `on` can be slower than monolithic execution. `on` selects a segmented plan only when a valid multi-segment cut plan exists, execution is on a device rather than CPU, and the session uses a single backend; otherwise execution remains monolithic.

Single-device monolithic execution also reclaims unpinned weight replicas before
loading weights or allocating compute workspace, including graphs without cut
markers and runs with `--segmented-compute off`. It still respects the managed
device budget and fails if the graph cannot fit after reclamation.

Segment completion releases active workspace use while retaining the runner's
allocator/scheduler capacity. Compatible gallocr reservations are reused across
graphs; idle workspaces can be reclaimed under pressure and are freed at runner
completion. Cross-graph caches survive individual graphs, but cut buffers do not.

CUDA, HIP, and discrete Vulkan can reuse released device buffers of the same
size. The pool retains up to 4 GiB per device for CUDA and HIP and up to 1 GiB
for Vulkan, subject to the remaining device budget. Under pressure, the runner
trims idle buffers. A prefetch can also reuse an evicted weight buffer
directly when its size and buffer type match. Set
`GGML_CUDA_REUSE_BUFFERS=0` for CUDA or HIP, or `GGML_VK_REUSE_BUFFERS=0` for
Vulkan, to disable the pool. Vulkan also disables the pool when it prefers host
memory. Unified-memory mode disables the pool.

Discrete NVIDIA and non-GCN AMD Vulkan devices use a separate transfer queue by
default when available and graphics queue use is disabled, so weight prefetch can overlap compute. Set
`GGML_VK_ASYNC_USE_TRANSFER_QUEUE=0` to disable it.

On discrete NVIDIA devices, allocation chunks can grow up to 4 GiB, bounded by the device's buffer and allocation
limits, to reduce fragmentation within large graph workspaces. Other devices
retain the 1 GiB default. `GGML_VK_SUBALLOCATION_BLOCK_SIZE` overrides this limit
in bytes on any vendor; for example, `1073741824` selects 1 GiB and `4294967296`
selects 4 GiB, subject to device limits. This is a soft chunk limit, not a reservation
or a change to `--max-vram`: a single oversized tensor or exhausting the allocator's
chunk count can require a larger allocation, which may fail.

A model larger than VRAM runs with the default settings:

```shell
sd-cli --diffusion-model flux1-dev.safetensors ...
```

Optional overrides:

- `--max-vram -1`: reserve about 1 GiB from the startup free-memory snapshot, for example to leave room for other applications; live free memory can still lower the effective limit for every graph.
- `--offload-to-cpu`: keep all parameters in RAM from the start and stage them to the GPU as needed.

Use `--params-backend diffusion=disk` instead when reducing system RAM residency is more important than avoiding repeated model-file reads.

## Use quantization to reduce memory usage.

[quantization](./quantization_and_gguf.md)

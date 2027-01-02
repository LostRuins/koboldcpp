# Backend selection

DGL versions of the generation examples are linked below. Edit each script's
`var` block and follow the [DGL run instructions](../dgl/README.md).


`stable-diffusion.cpp` has two backend assignments:

- `--backend` selects the runtime backend used to execute model graphs.
- `--params-backend` selects where model parameters are kept.

If `--params-backend` is not set, parameters are kept on their module runtime
backend and move to RAM or disk when it runs out of memory. Auto-fit can move
components to another GPU.

## Syntax

A backend assignment can be a single backend name:

```shell
sd-cli -m model.safetensors -p "a cat" --backend cpu
```


This applies to every module that does not have a more specific assignment.

Assignments can also target individual modules:

```shell
sd-cli -m model.safetensors -p "a cat" --backend te=cpu,vae=cuda0,diffusion=vulkan0
```


The same syntax is used for parameter placement:

```shell
sd-cli -m model.safetensors -p "a cat" --backend cuda0 --params-backend te=cpu,vae=cpu
```


`--params-backend` also accepts the special value `disk`:

```shell
sd-cli -m model.safetensors -p "a cat" --backend cuda0 --params-backend disk
```


`--max-vram` can target resolved backend/device names:

```shell
sd-cli -m model.safetensors -p "a cat" --backend diffusion=cuda0,vae=vulkan0 --max-vram cuda0=6,vulkan0=2
```


The value is a shared per-device budget for managed weights, registered runner
compute and cache buffers, and idle buffers retained for reuse by ggml. The
runner trims the idle pool to make room for allocations. If a prefetch already
requires weight eviction, it can reuse a matching weight buffer directly.
Live free memory and a safety reserve also constrain allocations. Device-wide
VRAM usage can include driver contexts, unregistered backend scratch allocations,
and other processes.

Module names are case-insensitive. Hyphens and underscores in module names are ignored, so `clip_vision`, `clip-vision`, and `clipvision` are equivalent.

`all=`, `default=`, and `*=` can be used to set the default backend inside a mixed assignment:

```shell
sd-cli -m model.safetensors -p "a cat" --backend all=cuda0,te=cpu
```


## Multiple devices per module (layer split)

A `--backend` module assignment can list several devices separated by `&`:

```shell
sd-cli -m model.safetensors -p "a cat" --backend "diffusion=cuda0&cuda1"
```


The module's transformer blocks are then distributed across the listed devices
in contiguous ranges sized proportionally to each device's free memory (minus a
compute-buffer headroom of about 2 GiB per device), and the
module's graphs are executed with a `ggml_backend_sched` that runs each block
on the device holding its weights, copying the residual stream at the range
boundaries. The first device in the list is the module's main device: it also
holds the non-block tensors (embeddings, final norms, small sub-runners such as
CLIP models or projectors) and the graph inputs/outputs.

Layer split is supported for the `diffusion` and `te` modules. For `te` it
applies to the dominant text encoder (`t5xxl` or the LLM); other modules accept
only a single device. If the module has no recognizable transformer blocks, the
assignment falls back to the first listed device.

`--params-backend` accepts no device lists. Each block range's parameters load
directly to its own device. A params assignment such as `te=cpu` or
`diffusion=disk` sets where the ranges move when device memory is needed, as
described in [weight residency](#weight-residency).

Layer split uses the fixed graph-cut plan to assign blocks across devices, but
single-device segmented execution and weight prefetch are disabled for
the split module. `--max-vram` can still provide the per-device limits used by
layer split and auto-fit.

Use `--list-devices` to see the device names available on the system.

### Row split (`--split-mode row`)

Use `--split-mode layer` (the default) for CUDA. Both the bundled GGML and
current upstream GGML lack CUDA row split support. If you request `row` on
CUDA with either build, sd.cpp logs a warning and uses layer split, including
its weight loading and LoRA settings.

Row split requires all devices to belong to the same GGML backend registry
and the backend to provide a compatible split buffer. For example, with two
SYCL devices you can choose one mode or assign modes per module.

```shell
sd-cli -m model.safetensors -p "a cat" --backend "diffusion=sycl0&sycl1" --split-mode row
sd-cli -m model.safetensors -p "a cat" --backend "diffusion=sycl0&sycl1,te=sycl0&sycl1" --split-mode diffusion=row,te=layer
```


In row mode the module keeps executing on its main (first listed) device, but
its transformer-block matmul weights are allocated in the backend's row-split
buffer type, which slices each weight's rows across the listed devices in
proportion to free memory and runs those matmuls on all devices in parallel.
The devices exchange data for each split matmul, so performance depends on
the interconnect. If the devices are incompatible or no weights are eligible,
the module falls back to layer split.
Embeddings, normalization weights, biases and other non-block tensors stay in
regular buffers on the main device.

Row-split execution can use graph segments, but split weights are loaded
synchronously instead of using the normal single-device prefetch path. Because
GGML does not expose exact shard allocation sizes, the managed budget currently
counts a split buffer's full size on each participating device. This is a
conservative bound and can reject otherwise feasible layouts.

LoRA mode `merge` cannot patch row-split tensors. When row split is active,
`--lora-apply-mode auto` selects `forward`.

## Automatic placement (`--auto-fit on|off`)

`--auto-fit` requires `on` or `off` and defaults to `on` when omitted.
Explicit `--params-backend` assignments disable auto-fit,
regardless of argument order, even with `--auto-fit on`.

Auto-fit preserves explicit `--backend` assignments, including per-module
assignments and device lists. For modules without a runtime assignment, it chooses
the discrete GPU with the largest positive memory budget (the first device on a
tie), falling back to integrated GPUs when no discrete GPU has a positive budget.
An integrated GPU's shared system memory does not give it priority over a discrete
GPU. Explicit assignments such as `--backend Vulkan1` still select that device.
It then checks whether the weights fit the remaining memory budgets and can
move components to other discrete GPUs. The plan is printed with `-v`.

When streaming weights from RAM, the bundled Vulkan backend can allocate
pinned host buffers on the selected AMD GPU even when other GPUs are
visible. Use the index from `sd-cli --list-devices`, for example
`--backend vulkan2`. With older external ggml builds that allocate host
buffers only on the first GPU, you can still set `GGML_VK_VISIBLE_DEVICES`
to the AMD GPU's physical index and select `--backend vulkan0`.

```shell
sd-cli -m model.safetensors -p "a cat" --auto-fit on
sd-cli -m model.safetensors -p "a cat" --auto-fit on --max-vram cuda0=8,cuda1=14
sd-cli -m model.safetensors -p "a cat" --backend cuda0
sd-cli -m model.safetensors -p "a cat" --backend diffusion=cuda0,te=cpu,vae=cuda1
sd-cli -m model.safetensors -p "a cat" --auto-fit off
```


Budgets reuse `--max-vram`: a positive per-device value caps what auto-fit
plans with on that device, a negative value means "free memory minus that many
GiB", and with no budget set each device's free memory minus a 512 MiB margin
is used. These resolved GPU budgets, including the safety margin, also drive
the runner's graph-cut capacity checks.

Runtime capacity estimates reserve 512 MiB of free device memory for backend
scratch buffers and pipelines, or 1 GiB on Windows with CUDA.
They cap free-memory reports by the device's total memory minus tracked
resident allocations. A Vulkan report exceeding total memory yields a zero
estimate on discrete GPUs because its heap-budget subtraction can underflow. On integrated
GPUs, a wrapped report triggers reclamation before the tracked estimate can be
accepted, subject to the byte checks and configured budgets. Other backends use
the cap instead of treating such reports as zero free memory. These estimates
can trigger segmentation, buffer reclamation, or a switch to synchronous loading.
Multi-GPU layer splitting can plan using the devices' total capacities when
their current free memory does not leave room for the layout. If the estimate
still falls short after reclamation, LoRA merging retries with fewer targets
per graph or fewer weights held on the device. For ordinary weight loads and
the final attempt to merge a single target and its optional scale, the runtime
logs a warning and tries the allocation if it fits the configured VRAM limit.
With `--mmap`, device-backed mappings count toward these budgets at their full
mapped-file size, once per device buffer even when multiple parameter blocks
share it. Mappings retained in the loader cache continue to count.

Auto-fit first dry-runs the graph when at least one component can move to
another discrete GPU with a positive budget. Each model call builds and
measures its compute graph without allocating compute buffers or writing
outputs. The plan counts the weights the component reads and reserves its
peak compute memory, including live caches, plus 128 MiB. When the weights
and that peak exceed the GPU's budget, the reserve uses the largest graph
segment, including its live caches. GPU tiled VAE decoding includes the rolling
window in the estimate and falls back to host tiling if it does not fit.
For layer splits, the plan reports compute memory per backend and reserves
the largest per-device peak plus headroom on each participating GPU.
When neither the whole graph nor its segments
fit, calls with a fallback, such as VAE tiling, take it as execution would; other
calls keep their full measurement. LoRA variants count toward their base component.
Components the dry run does not reach keep their whole weight size and a
reserve of 2 GiB for `diffusion` and `te` and 1 GiB for other components.
The placement plan includes cached models first loaded inside an iteration
during measurement. If automatic measurement stops early, the defaults also
serve as minimum reserves for partially measured components. An explicit
`--dry-run` reports an error if it cannot obtain a graph estimate after
trying available fallbacks. With `-v`, the plan prints the measured sizes
and how long the dry run took. Components keep
their runtime backend as their params backend; weights that do not fit move to
RAM, then disk, as described in [weight residency](#weight-residency). When the
main GPU and the RAM available for weights cannot hold all weights, components
other than `diffusion` can move to another discrete GPU, starting from the lowest
priority in `diffusion`, `te`, `vae` order. Auto-fit skips integrated GPUs for
these moves because they share system RAM. The target GPU must have enough
remaining budget for all of the component's weights and compute reserve.
The component then runs there and keeps its weights there.
Components with an explicit `--backend` assignment are
not moved. A GPU exposed by several backends, such as CUDA and Vulkan, counts
once. Auto-fit prefers CUDA when both CUDA and Vulkan expose the same GPU.

Hires model upscaling shares the runtime budget and can reclaim idle weight
copies from other components. Weights used by active computation or pending
transfers stay protected.

Auto-fit does not select multi-GPU layer/row computation itself. Explicit device
lists and `--split-mode` still control that computation. Before the runners have
built their split plans, auto-fit conservatively counts the full component size
on each listed GPU when checking whether weights fit. This can move other
components to another GPU even when a split layout would fit; use
`--auto-fit off` to keep every component on its selected backend.

For example, a diffusion model whose full weights exceed the main GPU's budget
keeps the weights that fit on the GPU and stores the rest in RAM. Automatic graph
segmentation then loads the required weights for each segment.
`--segmented-compute off` disables segmentation, while
`--segmented-compute on` selects the segmented plan even when the whole
graph fits in device memory. `on` has no effect — execution remains
monolithic — when the graph has no valid multi-segment cut plan, on CPU, or
in a multi-backend session. Actual segment weights,
compute buffers and caches must fit in device memory and within any configured
VRAM limit. Auto-fit does not change a component to CPU computation solely because
its full weights exceed VRAM.
If a VAE decode fails, decoding retries with spatial tiling even when `--auto-fit`
is off; supported video decoders try temporal tiling first and can then add
spatial tiling. Spatial retries use half-size tiles along each latent dimension.

## Direct convolution (`--conv-direct on|off|auto`)

`--conv-direct` defaults to `auto` and accepts module assignments for
`diffusion`, `vae` (including preview VAE), and `controlnet`, using the same
aliases and precedence rules as `--attn-type`:

```shell
sd-cli -m model.safetensors -p "a cat" --conv-direct auto,vae=off
sd-cli -m model.safetensors -p "a cat" --conv-direct off,diffusion=on
```


- `on` requests direct 2D and 3D convolution.
- `off` prefers the im2col-based convolution paths.
- `auto` first checks support for a representative F16-weight/F32-input direct
  convolution graph. Vulkan then benchmarks direct convolution against im2col
  using two small shapes per dimension and an additional 32×32×4 volume with
  128 channels for 3D. Each shape gets a warmup, output validation, and five
  interleaved measurements. Direct convolution must improve the sum of
  median times by at least 5%. A failed probe defaults to `off`.
  Other backends retain their implicit GEMM checks without benchmarking:
  CUDA 2D requires a compiled Turing-or-newer MMA architecture; HIP 2D requires
  the supported CDNA MFMA or RDNA WMMA architectures described below for flash
  attention. MUSA 2D has a SIMT implementation. CUDA, HIP, and MUSA 3D also have
  a SIMT implementation, so they do not require MMA. Other backends default to
  `off`. Results and decision logs are cached per compute backend and dimension
  in the context, as with flash attention. Each dimension is selected independently,
  and all compute devices in a module must qualify. Parameter-storage devices do
  not affect this choice.

These are backend-level defaults. GGML still chooses the actual kernel based on
weight type, shape, and hardware; enabling direct convolution does not guarantee
that every operation uses implicit GEMM. The CUDA-family implicit GEMM paths
require F16 weights and can use ordinary direct kernels for other cases.
For standard 2D and 3D convolutions, the runner checks the full im2col graph,
including the matrix multiplication, against the backend's limits. If the graph
is unsupported, it tries a supported direct kernel even with `off` or a failed
`auto` probe. A 3D im2col path requiring F32 accumulation skips this switch.

If the full convolution is still unsupported, the runner tries smaller strips
of output rows. Each strip includes the input rows needed by its kernel. This
keeps normalization and attention on the full feature map. Joining the strips
can still run on the CPU if the full output exceeds a backend limit. If a strip
cannot run even at one output row, ggml schedules the original convolution.
This option does not change the separately created image upscaler context.

Repeating `--conv-direct` replaces the previous assignment string. Existing
`--diffusion-conv-direct` (diffusion and ControlNet) and `--vae-conv-direct`
flags are deprecated and emit a warning, but remain supported when
`--conv-direct` is omitted. Use `--conv-direct auto,diffusion=on,controlnet=on`
and `--conv-direct auto,vae=on`, respectively. An explicit
`--conv-direct` takes precedence over both legacy flags regardless of order.
Library callers can set the `conv_direct_mode` context-option key with
`sd_opt_set_string()` to the same string; unset or empty selects `auto` while honoring legacy true
flags. The context copies the string.

## Attention type (`--attn-type`)

`--attn-type` selects the attention implementation for each module and defaults
to `auto`:

| Value | Meaning |
| --- | --- |
| `auto` | Flash attention when the backend supports it (see probing below), otherwise ordinary attention. Never selects quantized attention. |
| `flash` | Request flash attention. Unsupported attention operations still fall back to ordinary attention. |
| `sage` | Automatically select the highest natively accelerated [SageAttention](sage_attention.md) version per CUDA, HIP or Vulkan diffusion device. |
| `sage1`, `sage2`, `sage2++`, `sage3` | Require a specific [SageAttention version](sage_attention.md) on every diffusion device. |
| `int8` (alias `i8`) | CUDA, HIP or Vulkan [INT8 attention](sage_attention.md#int8-attention) in the diffusion model. |
| `sol` | CUDA Sol-Attn for compatible diffusion attention layers, with flash attention fallback. |
| `spark` | CUDA [Spark-Attn](performance.md#spark-attn) for long video sequences. |
| `off` | Ordinary attention. |

The option accepts module assignments with the same module aliases as
`--backend`:

```shell
sd-cli -m model.safetensors -p "a cat" --attn-type auto,te=off,vae=flash
sd-cli -m model.safetensors -p "a cat" --attn-type int8
sd-cli -m model.safetensors -p "a cat" --attn-type auto,diffusion=sage,te=off
```

Supported modules are `diffusion`, `te`, `clip_vision`, `vae`, `controlnet`, and
`audio_encoder`. Modules without an assignment use the default (`auto` if no
default is supplied). A bare value or `all=`, `default=`, or `*=` sets the default;
module-specific settings take precedence regardless of their position, and the
last setting for the same module or default wins. All SageAttention modes, `int8`, `sol`, and `spark` are
diffusion-only settings. A bare default applies to the diffusion model,
including the high-noise model, and other modules use `auto`. Assignments such
as `te=sol` are rejected. Layers that SageAttention or `int8` cannot handle use flash
attention. Both require a supported CUDA, HIP or Vulkan device. The local window attention of the RelayVSR
diffusion model keeps its dedicated CUDA window kernel under all SageAttention modes and `int8`,
because it is faster than quantized attention over gathered, masked tiles. Context creation does not load models, so it
succeeds even if the selected quantized attention is unavailable on the device
or build; loading the diffusion model, normally in the first generation call,
then fails.

`sol` is selected per layer. It uses BF16 block summaries for routing and
approximation, and the same QK and PV quantization as `int8` for the selected
blocks. The current kernel requires unmasked, noncausal
attention with F32 Q/K/V, equal sequence lengths and head counts, and head
dimension 128. This includes video self-attention in Wan 2.1 and LTX 2.3,
joint attention in FLUX.1, and the main MiniMax H3 transformer. It runs on
NVIDIA SM80 or newer with CUDA 12 or newer and a matching compiled target.
Other layers and devices use flash attention where available. For
[MiniMax H3](../models/minimax_h3.md#sol-attn), sd.cpp can retry
with tiled flash attention if the full Sol-Attn graph exceeds the device memory
budget.

Repeated `--attn-type` options and the aliases below are merged in command-line
order: each one is appended to the previous assignments, so later defaults and
later module assignments override earlier ones, while a module assignment is not
reset by a later bare default.

| Alias | Equivalent |
| --- | --- |
| `--flash-attn X` | `--attn-type X` with `on` mapped to `flash`, including module assignments (`--flash-attn auto,te=off,vae=on` becomes `auto,te=off,vae=flash`) |
| `--sage-attn` | `--attn-type diffusion=sage` |
| `--fa` (deprecated, warns) | `--attn-type flash` |
| `--diffusion-fa` (deprecated, warns) | `--attn-type off,diffusion=flash` |

Two behaviors differ from the former independent flags. Repeating
`--flash-attn` used to replace the whole previous string and now merges with it.
`--sage-attn` and `--flash-attn` used to be independent; now the later option
wins for the diffusion model when both set it. For example,
`--sage-attn --flash-attn off` keeps SageAttention for the diffusion model
(the bare `off` does not reset the `diffusion=sage` assignment) and uses flash
attention for unsupported layers, while
`--sage-attn --flash-attn off,diffusion=off` disables both.

Selection happens when a module is loaded, before its first inference, and is
cached once per compute backend in that context. Parameter-storage backends are
not benchmarked. Only modules that resolve to `auto`, a SageAttention mode, or `int8` need
backend probing. An explicit `flash` or `off` for one module does not change
another module's decision, even when they share a backend. Modules without
configurable attention are rejected instead of silently ignoring their settings.

`auto` enables CPU and supported CUDA MMA configurations without timing a
benchmark. CUDA uses both the device's capability and the compiled GGML
architectures. HIP also skips timing on known CDNA MFMA architectures
(`gfx908`, `gfx90a`, `gfx940`/`gfx941`/`gfx942`, `gfx950`) and RDNA 3/3.5/4
WMMA architectures (`gfx11xx`/`gfx12xx`). The CDNA shortcut requires
`GGML_HIP_MMQ_MFMA` to be enabled at build time. All shortcuts still check
support for the FA probe graph. On Vulkan, devices recognized from their
driver descriptions as NVIDIA RTX or AMD RDNA 3/3.5/4 skip timing. Other supported
Vulkan devices, including AMD RDNA 2 and devices with unrecognized names, run
the benchmark below. Use `--attn-type off` to disable flash attention, or
`--attn-type diffusion=off` to disable it only for the diffusion model.
Metal devices skip timing as well: only Apple GPUs support the FA probe graph
there, and on them the two timed graphs are too small to separate the paths
reliably, while at image sizes flash attention is faster and uses less memory.
Like the other shortcuts, this skips the benchmark's output check too; the
checks described below apply only to benchmarked configurations.
Unsupported graphs are disabled. Other configurations, including older or
unknown HIP architectures, are benchmarked.

The probe compares ordinary and flash attention through the same attention
builder used by models, including layout conversion and F16 conversion. It uses
two small self-attention graphs (512 tokens with head size 64, and 1024 tokens
with head size 128, both with four heads), checks their outputs, warms up each
path, then alternates five synchronized measurements. Flash attention is enabled
when the sum of its median times is at least 5% lower. These representative
shapes are a startup heuristic, not a guarantee for every model or resolution.
Allocation/execution failures and inconclusive probes select `off`. Timing stops
starting new measurement pairs after one second of measured computation;
backend initialization, warmup and an in-flight pair can take longer.

Different modules can select different results. A multi-device model enables
flash attention only if all of its compute devices select it, preserving the
model's existing single boolean setting. This conservative rule also covers
row-split configurations, which can fall back to layer split during initialization.

On AMD Vulkan devices with Wave32 and compatible KHR cooperative matrices,
sd.cpp runs a small matrix multiplication once per device to check how the
driver distributes matrix elements across lanes. The optimized kernel handles
head sizes 40, 52, 64, 72, 80, 96, 120, 128, 160, 256 and 320 with contiguous
F32 queries and F16 keys and values, at least 512 query and key tokens, and
a batch dimension of one. An optional contiguous F16 additive mask has ggml
dimensions `[keys, queries, mask_heads, 1]`. The query dimension may include
padding, and the mask head count must divide the query head count. A fully
masked query returns zeros. Attention sinks, ALiBi, soft capping, unsupported
shapes and unrecognized layouts use the normal backend path. Use
`-v` to see the detected layout. Set `SD_VULKAN_DISABLE_CM1_ATTN=1` before
startup to skip this kernel and its layout check while keeping flash attention
available.

Library callers set the `attn_type` context-option key with `sd_opt_set_string()`
to the same string, for example `"int8"` or `"auto,diffusion=sage,te=off"`; the
context copies the string. The former keys remain supported when `attn_type` is
unset or empty: `flash_attn_mode` (`on|off|auto` with module assignments),
the legacy `flash_attn` and `diffusion_flash_attn` booleans, and `sage_attn`
(diffusion SageAttention). When `attn_type` is set, those keys are ignored and
context creation logs a warning.

## Modules

| Module | Purpose | Accepted names |
| --- | --- | --- |
| `diffusion` | UNet, DiT, MMDiT, Flux, Wan, Qwen Image, and other diffusion models | `diffusion`, `model`, `unet`, `dit` |
| `te` | Text encoders and conditioners | `te`, `clip`, `text`, `textencoder`, `textencoders`, `conditioner`, `cond`, `llm`, `t5`, `t5xxl` |
| `clip_vision` | CLIP vision encoder | `clip_vision`, `clipvision`, `clip-vision`, `vision` |
| `vae` | VAE and TAE | `vae`, `firststage`, `autoencoder`, `tae` |
| `controlnet` | ControlNet | `controlnet`, `control` |
| `photomaker` | PhotoMaker ID encoder and PhotoMaker LoRA | `photomaker`, `photomakerid`, `pmid`, `photo` |
| `upscaler` | ESRGAN upscaler | `upscaler`, `esrgan`, `hires` |
| `detector` | ADetailer YOLOv8 detector | `detector`, `adetailer`, `yolo` |

`te` is the preferred module name for text encoders. `clip` is kept as an accepted alias because many existing commands and model names use CLIP terminology.

## Backend names

Backend names are resolved against the GGML backend device list. Matching is case-insensitive and accepts exact names or unique prefixes, so common values include names such as:

- `cpu`
- `cuda0`
- `vulkan0`
- `metal`

The special values `auto`, `default`, and an empty backend name select the default backend. The default preference is GPU, then integrated GPU, then CPU.

The special value `gpu` selects the first GPU backend, falling back to the first integrated GPU backend.

The special value `disk` is accepted only by `--params-backend`. `--backend disk` is invalid because `disk` is a parameter residency mode, not a runtime compute backend.

## Runtime backend vs. parameter backend

The runtime backend controls where graph execution runs. The parameter backend controls where model weights are allocated or whether they are reloaded from disk on demand.

For example:

```shell
sd-cli -m model.safetensors -p "a cat" --backend cuda0 --params-backend cpu
```


This runs all modules on `cuda0` and keeps parameters in CPU RAM. Each module copies the parameters it needs to `cuda0` while it runs.

For example:

```shell
sd-cli -m model.safetensors -p "a cat" --backend cuda0 --params-backend disk
```


This runs all modules on `cuda0` and reloads parameters from the model file instead of keeping them in RAM.

`disk` is never selected implicitly. If `--params-backend` is not set, parameters are kept on the runtime backend.

## Weight residency

Weights load into their params backend on first use. When a location runs out
of memory, weights move down a residency chain:

| `--params-backend` | Residency chain |
| --- | --- |
| Not set, or the runtime backend | runtime device, RAM, disk |
| Another GPU | that GPU, RAM, disk |
| `cpu` | RAM, disk |
| `disk` | disk |

With `--mmap`, weights read from the mapped model file skip RAM because
reloads come from the page cache. Weights used by an operation that the compute
device cannot run, such as INT8 tensorwise embeddings, are stored in RAM.

A first load preserves resident weights unless they belong to another
component that is needed no sooner. New weights that do not fit start at
the next location on the chain.

With CPU params and GPU compute, the runner first tries to free duplicate
RAM blocks when space runs short. A block can yield if every weight in it
already has a device copy and none is in use or reserved for prefetch.
This leaves room for later segments in RAM while earlier segments stay on
the GPU. Weights that still do not fit can load directly from the model file
into their compute buffers. Weights that need host storage still require RAM.

When a weight leaves a location, it is released if the next location already
holds a copy, and copied there otherwise. If the next location lacks capacity,
weights there with a lower priority are released to make room; they are not
copied further. If room still cannot be made, the weight moves on to the
following location. Reaching disk releases the weight without writing to the
model file. Weights needed sooner by the current plan, then more recently used
weights, have priority.

On discrete Vulkan and ROCm GPUs with asynchronous uploads and a configured
`--max-ram` limit, the runner keeps room for the next upload when moving
weights from VRAM to RAM. It can release unshared, unmodified weights
directly to the model file when the move would leave less than 1 GiB or
half the RAM budget, whichever is smaller. This avoids a GPU-to-host
copy at the cost of potentially reading the weights again from disk.

Weights stored away from the compute device are copied to it while a component
runs. These copies are released when the component finishes, so `cpu`,
another GPU, or `disk` keeps device memory free between components. Copies of
weights whose params backend is the compute device, made after those weights
moved to RAM or disk, stay until device memory is needed. When device memory is
needed, GPU originals of weights with a separate merged LoRA copy move first,
then copies that can be dropped, then resident weights that must be copied to
the next location, then idle compute buffers. Among equally urgent staged
copies, the runner first drops blocks it can restore without reading the
model file. It then favors buffers that the next upload can reuse directly.
The capacity check that decides whether a graph needs segmentation counts
the same actions.

`--eager-load` reads weights when a model loads instead of on first use. Each
weight takes the highest location on its chain with free capacity, leaving a
2 GiB compute reserve on GPUs, without releasing resident weights. Weights that
do not fit load on first use. With a [command-line model](../../examples/server/README.md#models-loaded-at-startup),
`sd-server --eager-load` also loads the configured components before listening.

Weights with a merged LoRA follow the same chain. Releasing a
merged weight to disk discards the merge, and the next use merges again. When
LoRA merging stages a separate compute copy of shared weights,
the unmerged originals also follow the chain; if no location can hold them,
compute copies load from the model file. Later LoRA variants reuse cached
originals when available. When merged copies are released from the GPU,
available RAM can cache them for later use unless the weights prefer disk.
During a batched LoRA merge, disk-resident weights can use temporary RAM
to retain their merged values until the graph's weights are ready.

Per-module assignments can be mixed:

```shell
sd-cli -m model.safetensors -p "a cat" --backend diffusion=cuda0,te=cpu,vae=cpu --params-backend diffusion=cuda0,te=cpu,vae=cpu
```


This keeps text encoding and VAE execution on CPU while the diffusion model runs on GPU.

## Backend sharing and lifetime

Backends are managed by `SDBackendManager`.

Within one manager, backend instances are cached by resolved backend device name. If multiple modules request the same backend, they share the same `ggml_backend_t`.

For example:

```shell
--backend te=cpu,vae=cpu
```

uses one shared CPU backend for both `te` and `vae` runtime execution.

Runtime and parameter assignments also share the same backend cache. If `--backend diffusion=cuda0` and `--params-backend diffusion=cuda0` resolve to the same device, both use the same backend instance.

`--params-backend disk` does not create a separate backend instance. Parameters are loaded on use with the module runtime backend.

`SDBackendManager` owns the backend instances and frees them when the context or upscaler is destroyed. Model runners receive non-owning runtime and parameter backend pointers and do not free them.

## Compatibility flags

The example CLI/server still accepts these older CPU placement flags as compatibility aliases:

- `--clip-on-cpu`
- `--vae-on-cpu`
- `--control-net-cpu`
- `--offload-to-cpu`

`--clip-on-cpu`, `--vae-on-cpu`, and `--control-net-cpu` are deprecated. The example argument layer prepends `te=cpu`, `vae=cpu`, and `controlnet=cpu` to `--backend` before creating the context.

`--offload-to-cpu` prepends a CPU default to the parameter assignment in the caller before creating the context:

```shell
--params-backend '*=cpu'
```

Because this default is inserted first, later explicit `--params-backend` entries can still override it, for example `--offload-to-cpu --params-backend te=disk` makes non-TE parameters prefer CPU RAM and TE parameters prefer disk.

Library callers should set `backend` and `params_backend` directly. `sd_ctx_params_init()`
enables `auto_fit` by default; a nonempty `params_backend` assignment disables it.
The `backend` assignment constrains auto-fit's compute placement.
The old CPU/offload fields are no longer part of the C API. Explicit `--backend` and
`--params-backend` assignments are preferred for new commands.

# ggml operator extensions

The patched ggml exposes `ggml-ext.h` for application-owned operators, kernel
overrides, and graph fusion rules. Registrations are in-process and scoped to a
backend device. Register them before capability queries or graph allocation;
callback code and user data must remain alive until all dependent graphs and
backends have been destroyed. Registration names are unique, and duplicate
registrations fail rather than replacing live implementations.

## Operator definitions

`ggml_ext_register_op` registers a versioned name, attribute size, and an output
metadata inference callback. `ggml_ext_op_create` creates an ordinary ggml tensor
with explicit input dependencies. The initial interface supports one contiguous,
out-of-place output with an existing `ggml_type`.

Attributes are copied into the unused portion of `op_params`. They are small,
plain values; use `memcpy` when reading attributes that need stricter alignment.
Auxiliary tensors must appear in `src`, not in an attribute pointer or user data.
Registered operators use `GGML_OP_CUSTOM` internally, with an identifiable
callback marker. Unsupported devices do not mistake them for CPU callbacks.
These process-local descriptors are not a graph serialization format.

## Kernel selection

`ggml_ext_register_kernel(device, &desc)` associates a kernel with a built-in
`ggml_op`, or with a registered custom operator. `supports` describes correctness
constraints; `preferred` optionally decides whether to override an available
native implementation. Higher priorities are considered first. When native
execution is unsupported, a supported extension can run regardless of its
preference callback.

Capability queries include registered single-node implementations, so the
scheduler can select a device even when its native implementation rejects the
operator. Callbacks inspect metadata only and must not recursively call the
public capability query for the same device and operator. A fusion-only
registration does not claim single-node support.

`ggml_ext_dev_supports_native_op` queries the original device implementation
without extension dispatch. Fusion policies can use it to select a supported
extension even when their performance preference normally favors native kernels.

`prepare` creates optional host-side plan state and reports workspace bytes.
It can run during memory measurement, before tensor addresses are assigned, and
must not launch work or allocate device buffers. Workspace is allocated by ggml
before execution and included in scheduler memory estimates and buffer-size
reports. `execute` receives the backend, temporary storage, and current tensor
addresses. `destroy` releases prepared state. A preparation or execution error
is propagated; execution never retries a native implementation after launch.

By default, sequential extension steps share a plan buffer sized to the largest
request. Kernels registered with `GGML_EXT_KERNEL_GRAPH_SCRATCH` can instead
borrow storage from the graph allocator. The scheduler keeps that storage live
from the first through the last node of the step and excludes the request from
the plan buffer size. The CUDA and HIP GLU projection kernels use this option.

When `context->scratch` is present, use its tensor data address, including its
offset within the graph buffer. In that case `context->workspace` is null.
Otherwise use the ordinary workspace buffer for nonzero requests. This fallback
covers direct execution, non-default buffer types, evaluation callbacks and
multiple pipeline copies. Both fields are null for a zero-byte request.

Contents are not preserved between calls. Queue work in backend execution order
and finish private-stream use before subsequent work can access the workspace.
Persistent state belongs in `prepare`/`destroy` state or explicit tensor inputs.

Overriding a built-in operator preserves its numerical and aliasing contract,
including allocator reuse of input storage. Explicit views/in-place nodes are
not intercepted by this first interface. Rebuild the scheduler allocation after
changing graph metadata, selection policy, or registrations.

## Fusion

A `match` callback returns the number of consecutive nodes it can replace.
The scheduler freezes this selection before allocating tensors. ggml checks
compute flags, external uses, output flags, and views; the initial implementation
accepts a conservative set of pure operators with only the final node exposed
as the fused output. The rule remains responsible for mathematical equivalence,
dtype, shape, layout, and hardware constraints. Internal views are accepted when
their storage belongs to the fused subgraph. In-place intermediates are accepted
only when their storage owner is an earlier node in the same match. External
consumers and output flags still prevent eliminating those results. The final
output must own storage, use a terminal `CPY`, or write back to an earlier owning
node within the match. Internal writeback must cover exactly the owner's full
shape, type, strides and storage offset, without external consumers of that
owner. Output flags propagated to that owner are retained. Terminal `CPY` keeps
its original destination and write semantics. The extension must handle input/output storage overlap, including
allocator reuse, with scratch space when necessary. Other in-place writes are
not eligible for extension fusion when they target storage outside the match.

An optional `optimize` callback runs before matching and allocation. Use
`ggml_ext_graph_delay` to move a producer range after independent nodes. The
helper rejects dependencies, unknown side effects, and writes that alias moved
inputs or outputs. It can cross independent copies and known in-place operators
when their storage does not alias the moved inputs or outputs. Owning dtype
conversions can also be moved or crossed.
Reordering must preserve edges and tensor metadata. Fusion legality is checked
again after reordering.

External inputs stay allocated through the final node. Native graph optimization
and execution operate on the remaining contiguous ranges, so native fusion cannot
consume nodes selected by an extension. Fused intermediates are excluded from
allocation through the backend's `skip_alloc` callback and
`ggml_gallocr_set_skipped_tensors`. Their metadata and graph edges remain available,
but execution must not access their data or buffers. Storage backing the final
output is retained, including an internal owner used by an in-place final write.
The skipped set is replaced for each allocation graph; changing which tensors are skipped
invalidates cached allocation assignments even when tensor shapes are unchanged.

Automatic extension fusion is enabled in scheduler execution with one pipeline
copy and without evaluation callbacks. Multiple pipeline copies and evaluation
callbacks retain individual operations. Direct backend graph computation supports
single-node extensions; it does not fuse an already allocated graph. Direct calls
use temporary plans and synchronize before releasing them; scheduler plans and
workspaces are reused across executions.

Use the backend graph APIs or the scheduler. The legacy CPU `ggml_graph_compute`
and backend `graph_plan_*` interfaces do not dispatch these extensions.

## Backend services

ComfyUI W4A4 linear layers use `sd.linear_w4_convrot.v1`. W4A8 uses the same
`sd.linear_i8.v1` node as W8A8 with packed weights, a codebook, and FP8 relative
scales. The backend decodes that projection's weights into scheduler workspace
before running the shared INT8 GEMM with its channel scales. Both formats consume the explicit output of
`sd.quantize_i8_convrot.v1`. Logical output dimensions are stored in the linear
operator attributes so backend copies of the packed activation can be used
directly.

Services are discovered through `ggml_backend_reg_get_proc_address`:

| Service | Purpose |
| --- | --- |
| `ggml_ext_cpu_parallel_v1` | Run an application callback on the CPU backend's configured thread pool, with its abort callback. |
| `ggml_ext_cuda_context_v1` | Borrow the current CUDA device and stream, ordered with native work. |
| `ggml_ext_cuda_device_v1` | Get the physical CUDA ordinal for capability checks before backend creation, including virtual ggml devices. |
| `ggml_ext_cuda_blas_v1` | Borrow the current stream's cuBLAS handle during execution, with host scalar pointers. |
| `ggml_ext_gpu_device_v1` | Query CUDA/HIP/MUSA runtime kind, physical ordinal, shared-memory limit, warp size, and INT8 BLAS capability. |
| `ggml_ext_gpu_context_v1` | Borrow the matching runtime's device and execution stream. |
| `ggml_ext_gpu_blas_v1` | Borrow the matching cuBLAS, hipBLAS, or muBLAS handle on that stream. |
| `ggml_ext_metal_device_v1` | Borrow the Metal device for application pipeline compilation. |
| `ggml_ext_metal_buffer_v1` | Resolve a backend buffer range to its Metal buffer and offset, including private storage and split allocations. |
| `ggml_ext_metal_submit_v1` | Encode application commands on a backend-owned command buffer, ordered with native Metal work and tracked by backend synchronization. |

The borrowed cuBLAS handle remains owned by the backend. Extensions must not retain
or destroy it, or change its stream, pointer mode, math mode, or workspace. This
CUDA-specific BLAS service is retained for existing callers; the runtime-aware
services support CUDA, HIP, and MUSA with the same ownership rules. Extensions
call vendor runtime and BLAS APIs directly. These services do not execute GEMM,
quantization, or model fusion on the application's behalf.

Workspace is a backend buffer. Its base is a CUDA device pointer on CUDA; callers
must use the representation appropriate to their backend. Vulkan extensions use
the command recording services described below.

CUDA INT8 Linear, RoPE, ConvRot, RMS affine and INT8 gated residual kernels omit output
scratch when allocation guarantees that a fresh owning output cannot overlap
live inputs. Existing outputs and views retain overlap protection. Internal
GEMM and quantization workspace is still reserved when required; kernels also
handle a null workspace when the entire step needs no scratch.

Compute workspace measurement preserves the storage identities and offsets of
external tensors, including views. Separate allocations must not share a synthetic
buffer identity: that can invent overlap, overestimate scratch, and repeatedly
rebuild a workspace whose actual allocation is smaller than the estimate.

## sd.cpp integration

`src/core/ggml_extensions.cpp` and `.h` contain the shared operator schemas,
validation, and backend registration entry point. Graph construction helpers live
in `src/core/ggml_extend.cpp` and `.h`; they take `GGMLRunnerContext*` so backend
selection, compatibility workarounds, and shared ConvRot nodes use the same
context as the calling model. Per-call precision, scaling, attention, and padding
options remain explicit. Model blocks retain weight loading and adapter
orchestration, while the shared helpers own FP8 fallback, embedding lookup,
full/partial RoPE, grouped convolution, and backend-dependent repeat handling.
LoRA/LoKr construction, n-mode products, and Kronecker products stay in
`src/model/adapter/lora_ops.cpp` and `.h`, with the same runner-context interface.
CPU kernels and fusion rules live in `src/core/cpu/`, with registration collected
in `cpu/registration.cpp`. CUDA-style and Vulkan implementations live in their
respective backend directories.

`sd.audio_activation1d.v1` fuses BigVGAN's 2x upsampling, SnakeBeta, and
2x downsampling on CUDA, HIP, and MUSA. The kernel processes contiguous
F32 audio in ggml `[time, channels]` order with one alpha and beta per channel.
Both filters have 12 taps. The upsampling filter uses F32 and the downsampling
filter accepts F16 or F32. The fused path keeps intermediate samples in F32,
so results can differ from the separate convolutions that use F16 im2col.
Unsupported inputs, other backends, and upstream ggml builds use the
original graph.

`sd.i8_lora_merge.v1` takes an INT8 weight, its F32 scale tensor, and an F32 LoRA
delta. It rotates the delta when the checkpoint uses convrot, adds it in the
stored weight's basis, and packs a status word, the new scales, and the INT8
weight into one tensor. Graph copy nodes use integer views to write both
ranges into the cached weight buffers and retain only the status word for
finalization. The views use I32 for aligned ranges and I8 for byte copies.
Layouts without native copy support write back during graph finalization.

`src/core/metal/int8.mm` registers Metal INT8 linear and ConvRot kernels. Their
Metal source is embedded at build time and compiled for the selected device
during registration. The public `ggml-ext-metal.h` services expose borrowed
objects without private backend headers. The submit callback only encodes work;
GGML owns submission, cancellation checks, command-buffer lifetime, and
asynchronous error tracking. Rotation scratch and any overlapping output use
the scheduler workspace. No full floating-point weight copy is allocated.
When runtime compilation supports Metal 4 TensorOps, INT8 multiplication uses
`matmul2d` with INT32 cooperative results and fused scale/bias restoration.
The SIMD-group implementation remains the fallback for older systems and
devices where the TensorOps pipeline is unavailable.
TensorOps multiplies at most 1024 pairs per partial result and combines those
results with wrapping integer addition. This preserves exact INT32 semantics
even when TensorOps uses floating-point arithmetic internally.

`ggml_ext_modulate(ctx, x, shift, scale)` emits `sd.modulate.v1` for F32 inputs
when the runner context uses CPU, CUDA/HIP/MUSA, or Vulkan.
Its explicit inputs are `x`, `scale`, and optional `shift`; it computes
`(x + x * scale) + shift` with separate FP32 multiply/add rounding. The output
is contiguous and out of place. Inputs may be strided and use ggml's
dimension-wise repetition rules. Callers prepare token, batch, or frame layouts
before constructing the operation; normalization and residual gates remain
separate operations. CPU, CUDA/HIP/MUSA, and Vulkan have standalone kernels.
Other backends (including Metal, SYCL, and OpenCL), upstream ggml builds, and
other input types retain the original MUL/ADD graph.

ConvRot fusion matches the Modulate node directly, including scale-only
modulation, instead of recognizing its former MUL/ADD/ADD decomposition.
CUDA accepts contiguous per-channel parameters for `Modulate -> ConvRot` and
`RMSNorm -> Mul(weight) -> Modulate -> ConvRot`. Vulkan processes complete
256-element groups when a row fits the kernel and shared memory. The kernel
needs one float per column and two floats per thread. Including RMSNorm
also requires the 512-thread reduction and full subgroups of 32 or 64 lanes
with arithmetic support. Both per-channel and indexed modulation can use
this reduction. The separate LayerNorm `NORM -> Mul -> ConvRot` fusion
is limited to pairs of full workgroup passes. Tests with partial or odd
passes found rounding differences in the quantized output.
Other layouts execute the standalone operation followed by ConvRot. The
gated-residual MUL/ADD fusion remains available for residual branches.

`src/core/cpu/rope.cpp` registers the CPU implementation of
`sd.rope_apply.v1` and a
`RMSNorm -> Mul -> RoPE` fusion. The fusion accepts a one-dimensional weight
vector. Both interleaved and split-half RoPE, partial rotation, and strided input
rows are supported. Model construction uses the custom operator on CPU, CUDA,
HIP, MUSA, and Vulkan. Other backends can use the scheduler's CPU fallback.
The former `ggml_rope_apply` API, builtin opcode, and CPU implementation have
been removed from ggml.

`src/core/cuda/rope.cu` supplies standalone CUDA RoPE,
`RMSNorm -> RoPE` fusion for non-affine normalization, and
`RMSNorm -> Mul -> RoPE [-> Scale -> FP16 Copy]` fusion. CuTe attention shares
its RMSNorm/RoPE kernel. Partial rotation and arbitrary float-aligned input and
position-encoding strides are supported by the standalone kernel; RMSNorm fusion
requires contiguous position encoding and, when present, weights. The non-affine
fusion uses 64-channel F32 inputs and split-half RoPE. Copy fusion uses workspace
when the destination overlaps an input. These registrations do not require
CUTLASS. The old CUDA/HIP/MUSA RoPE dispatch is removed.

The CUDA and HIP `sd.qkv_rms_rope.v1` kernels read contiguous F32 projections shaped
`[3*D, heads, tokens]` and write three contiguous `[D*heads, tokens]` planes.
Each half warp loads 16 four-channel groups for Q or K, so this layout requires
`D = 64` and a 16-byte aligned projection. The two halves reduce independently
using four-channel partial sums. HIP preserves the separate graph's native
RMSNorm reduction for Q and fused RMSNorm/RoPE reduction for K. A single warp
applies split-half RoPE to both and copies V. Unsupported layouts and
`GGML_CUDA_DISABLE_FUSION=1` use the regular graph with the same projection.

Shared CUDA-style kernels live in `src/core/cuda/` and are compiled separately
for each enabled runtime. `SD_CUDA_NAMESPACE` expands to `sd_cuda`, `sd_hip`, or
`sd_musa`, so implementations can coexist. `runtime.h` handles the small runtime
differences, including logical 32-lane shuffles on HIP. The application defines
and launches its kernels directly; it includes only public ggml headers.
CMake generates the registration table from enabled backend options. The shared
entry point uses one `SD_BACKEND_EXTENSIONS` macro; backend registrars verify the
device kind, and disabled backends add no symbol references.

`SD_USE_UPSTREAM_GGML` excludes these registrations. The stable-diffusion public C
API is unchanged. INT8 ConvRot retains its existing packed activation layout and
separate weight scale tensor.

`src/core/cuda/cute_attention.cu` supplies CuTe Flash Attention on CUDA when
CUTLASS headers are configured. It registers an override of `FLASH_ATTN_EXT`,
with the existing sequence-length preference and native fallback. It also
registers Q preparation (`RMSNorm -> Mul -> RoPE`), output scaling, and packed
ConvRot output fusion. These kernels use only the public extension API, borrowed
CUDA stream, and scheduler-owned workspace; they do not use ggml's CUDA pool or
private conversion helpers. The existing CUDA fusion and CuTe disable environment
variables are honored.
Aligned contiguous FP16 K/V inputs are read directly without reserving conversion
buffers. Fresh F32 outputs are written by the attention epilogue, retaining the
original FP16 rounding before output scaling. Packed ConvRot and preallocated or
view outputs retain the intermediate half buffer.

For 128-channel heads, CuTe remains preferred when both sequences have at
least 2048 tokens. With directly readable K and V, the minimum drops to
512 tokens if the launch has at least one query block per SM. Each block
covers 64 queries from one head and batch. On an RTX 4090, shorter rows
with few heads did not consistently offset the cost of Q conversion.

`src/core/cuda/i8_projection.cu` supplies the INT8 GEMM projection epilogues:
`GEMM -> Reshape -> RMSNorm -> Mul -> RoPE`, optional scaling and FP16 copy,
and K/V prefix concatenation with FP16 output. CuTe can consume a directly
produced FP16 Q without materializing the FP32 GEMM or RoPE intermediates.
Independent affine operands, including broadcasted constants, are computed before
their normalization/projection
chain when graph dependencies allow it. The attention optimizer can then move
the complete five-node projection when safe.
These rules accept custom RoPE nodes. They preserve the original
large-matrix selection thresholds, full interleaved head dimension 128, packed
activation layout, and separate weight scales. External consumers prevent fusion;
aliasing terminal copies use scheduler workspace. The CUDA projection kernels
and matchers now live in sd.cpp. `GGML_CUDA_FORCE_CUBLAS` disables these epilogues.

`src/core/ggml_extensions.cpp` defines `sd.linear_i8.v1` and
`sd.quantize_i8_convrot.v1`. `src/core/cpu/int8.cpp` supplies their CPU
implementations. The CPU kernels use the
configured thread pool and scheduler workspace; the old CPU INT8 GEMM and ConvRot
implementations have been removed from ggml.
Model code keeps calling `ggml_ext_linear_i8_tensorwise`,
`ggml_ext_mul_mat_i8_tensorwise`, and `ggml_ext_quantize_i8_convrot`. The latter two
constructors are declared and implemented in sd.cpp and create custom nodes.
Their former ggml declarations, implementations, ConvRot opcode, and native
backend paths have been removed. CPU, CUDA/HIP/MUSA, and Vulkan register kernels
and fusion rules through the extension interfaces.

For already quantized activations, `ggml_ext_mul_mat_i8_tensorwise` accepts ordinary
I8 weight and activation tensors. Its optional `input_scale` parameter is a
separate F32 tensor with one value per activation row. Weight scales have one
value per output channel; weight scales and bias can be null. Existing calls
omit `input_scale` and retain their original argument order. It computes `float(int32_dot(W, X)) * X_scale * W_scale + bias`, in that
order. All scales are explicit graph dependencies; there is no quantized-tensor
wrapper. Shapes use ggml's low-to-high dimension order. Call
`sd_ggml_register_extensions` before scheduling these custom nodes.

`ggml_ext_mul_mat_i8_tensorwise` also accepts F32 activations (quantized into temporary
workspace) or the output of `ggml_ext_quantize_i8_convrot`. ConvRot keeps the existing
packed I8 activation rows, padded to a multiple of four rows, followed by F32 row
scales. Weight scales remain separate. CPU ConvRot groups are 1, 4, 16, 64, or 256.
Unsupported layouts and malformed scale shapes are rejected. Separate CPU quantize
and GEMM phases propagate cancellation, and overlapping outputs use workspace.

`src/core/cuda/int8.cu` implements the same custom schemas on CUDA. It uses the
borrowed cuBLAS handle for I8-by-I8-to-I32 GEMM and application-owned quantization,
ConvRot, and rescaling kernels. F32 inputs are quantized into workspace; ordinary
I8 inputs retain separate scale tensors and use a padded temporary only when
needed by cuBLAS. Packed ConvRot inputs are consumed directly. Large ConvRot rows
use multiple kernels when they exceed shared memory. Aliasing outputs use scratch.
CUDA GEMM requires Turing or newer, contiguous tensors, K/N divisible by four,
float-aligned inputs, and row counts that fit a padded signed 32-bit dimension;
CUDA ConvRot uses groups of 256.
Unsupported custom nodes can fall back to CPU through the scheduler.

When CUTLASS is configured, `src/core/cuda/i8_gemm.cu` supplies dense and SwiGLU
INT8 GEMM kernels on Ampere or newer. It preserves the native tile selection,
small-row policy, Stream-K scheduling, Ada column bands, and separate scaling
order. The same extension matches `GEMM -> SwiGLU [-> ConvRot]` and row
concatenation for custom GEMM nodes. Weight scales remain explicit
inputs, including the gate/up scale permutation recorded on every SwiGLU launch.
For biased packed SwiGLU, the scale permutation kernel also pairs bias values
in a second array. The epilogue adds each bias after rescaling and before
activation. This fusion honors `GGML_CUDA_DISABLE_FUSION`.
Bias-free plans keep the original epilogue and scale-only packing.

Two independent INT8 GEMMs sharing a quantized input can also fuse with split
SwiGLU. A paired-column iterator reads the separate gate/up weight allocations,
and the GEMM epilogue writes only the activated output. Both intermediate
activations are omitted through the generic fusion allocation interface; weights
are neither copied nor concatenated. This path requires bias-free branches,
compatible layouts and alignments, and no external intermediate consumers.
Only interleaved weight scales and any Stream-K workspace remain temporary.
Plans reserve bounded Stream-K workspace, cache occupancy on first execution,
and initialize barriers on every launch, so CUDA Graph replay observes updated
inputs and scales. External consumers retain ordinary execution; overlapping
outputs use workspace. For fresh outputs, the CUTLASS SwiGLU epilogue writes
an allocator-managed tensor that the subsequent ConvRot launch consumes. This
keeps the same GPU launches while allowing its storage to be reused by other
operations. The combined SwiGLU/ConvRot path retains its workspace intermediate
for other cases. Shapes or alignments unsuitable for CUTLASS use cuBLAS.
Custom I8 nodes also retain cuBLAS when the reduction could overflow I32, to
preserve their previous accumulation behavior. Fusion disable and force-cuBLAS
settings are honored. No CUTLASS headers are needed for the cuBLAS path.

The native CUDA/HIP INT8 GEMM, standalone ConvRot, and associated fusion paths
have been removed from ggml. The shared application implementation calls cuBLAS
or hipBLAS directly. HIP retains the existing architecture eligibility policy;
MUSA does not advertise INT8 BLAS support and uses scheduler fallback for GEMM.
Standalone ConvRot kernels are compiled for all three runtimes. CUTLASS
implementations remain CUDA-specific.

`src/core/cuda/hip_wmma_i8.cu` handles packed INT8 projections with optional FP32 bias
on wave32 devices with RDNA3, RDNA3.5 or RDNA4 integer WMMA. It packs 64-row
panels of activations and weights into scheduler workspace. Each wave keeps
INT32 sums in registers and applies both scales before adding bias. The
biased kernels round the scale products separately to match HIP dequantization.
Bias-free projections can also apply an indexed residual. Both forms can pair
gate and up columns for SwiGLU followed by H256 ConvRot. In that case the
tensor allocator stores the activated half and the next launch uses the
same rotation order as the fused HIP path.

The Wave32 kernel computes a 64-by-64 tile. On gfx11, both halves of a
wave read the same 16-byte K fragment. The packer interleaves weight rows
so the even and odd accumulator rows map to consecutive output columns in
each lane. On gfx12, each half reads eight bytes from each of two K fragments.

When the device image supports gfx12 Wave64 INT8 WMMA, the backend selects
`hip_wmma_i8_wave64.cu` at registration. Each wave reuses its activation
panel across two adjacent weight panels to compute a 64-by-128 tile.
Each lane reads four bytes from each of four K fragments. For SwiGLU the
two panels hold corresponding gate and up columns. Both kernels cover
128-by-128 output blocks and use the same workspace size and epilogues.

Wave64 keeps the activation and weight panel addresses uniform across a
wave. Each lane supplies its own offset within the panel. Both pointers
advance by a whole panel until the last iteration, where the prefetch
stays on the final valid panel.

Wave64 unrolls the K loop twice. On gfx1200, this reduced the combined
time of the four INT8 projection kernels by about 4% without increasing
register use. Four iterations gave similar throughput with a larger loop
body. This is a compiler hint and does not require an even panel count.

The fast path requires a multiple of 64 input channels and 128 output
channels. It pads incomplete row tiles internally. Standalone projections
keep their panels within the original INT32 accumulator budget.

For a Wave64 INT8 projection followed by SwiGLU, H256 ConvRot and an
INT8 down projection, the graph can hold both packed weights as explicit
tensors. Consecutive chunks that use the same weight tensors share these
panels. Each graph execution repacks from its current inputs. Scheduler
scratch holds the FP32 SwiGLU output and reuses the activation buffer
for the down projection. ConvRot reduces each row and writes quantized
values directly in Wave64 panel order. This preserves the row scale's
FP32 rounding and avoids a separate activation transpose.

HIP batches the rows of a combined FFN inside the execution plan.
Preparation and execution use the same batch size, targeting scratch
space up to the larger of the output size and the combined packed
weight size. Each batch uses whole 128-row blocks except for the tail.
The launches reuse one workspace and write directly to successive rows
of the output. Input scales follow the entire padded input matrix.

For SOL decoding, the graph builder first checks whether the initial
slice uses the combined plan. If the full shape also qualifies and no
weight adapter is active, it submits one FFN for the whole layer.
Otherwise it keeps the original per-frame slices and row updates.

The combined plan is used only when the down projection panels exceed
its standalone accumulator budget. Otherwise the hidden matrix stays
in graph storage so the allocator can reuse it between steps.
The combined plan requires a full hidden row and reduction scratch to
fit in shared memory. The packed weights and scratch together must fit
within the up projection's INT32 accumulator and SwiGLU output budget.
Views of weights, computed weights, unsupported devices or layouts, and
possible accumulator overflow retain the separate operations.

On Wave64, a biased projection, a bias-free projection followed by a
zero-offset scalar scale, or a combined FFN with or without a down bias
can apply a per-channel multiplier and add a matching FP32 residual
before writing the result. The scalar scale rounds separately after
dequantization. The multiplier and residual must be aligned and
contiguous. The matcher requires adjacent multiply and add nodes,
and the graph must permit fusion of all intermediate results. For a
preallocated output, the matcher rejects input views and buffers that
could overlap the output and corrupt later batches. The kernel
preserves the separate FP32 rounding of the multiply and add.
The biased path visits adjacent column tiles together to improve locality
when streaming the residual. The scaled residual path groups two row
blocks per column for weights up to 20 MiB. It and the plain bias-free
projection otherwise use four blocks up to 40 MiB and eight above that.
These are scheduling choices measured on gfx1200. Larger weights benefit
from more reuse per column. Include packing and the separate dequantization,
scale, multiply and add in timing comparisons.

`src/core/cuda/i8_gated_residual.cu` implements
`INT8 GEMM -> [Scale] -> Mul(gate) -> Add(residual) -> [Concat]` as a registered
CUDA fusion, for packed ConvRot inputs and ordinary I8 nodes with separate activation
scales. The corresponding native CUDA fusion rules and CUTLASS residual epilogue
have been removed from ggml. Its optimizer moves independent gate producers ahead
of GEMM and optional scaling through `ggml_ext_graph_delay`, before fusion matching.
The former native INT8 affine reorder rule has also moved into this extension.
It preserves the original tile selection, small-row
threshold, Stream-K scheduling, Ada column bands, and separate FP32 rounding of
gate multiplication and residual addition. The plan bounds Stream-K workspace
over possible occupancy values using host metadata; execution verifies the
actual requirement against that bound. Device occupancy is cached on first
execution; each launch rebuilds parameters for the current tensor addresses and
initializes its Stream-K barriers. Overlapping outputs use scratch, except
for an exact in-place residual without concatenation. External consumers and
unsupported layouts retain ordinary operator execution. Fusion and force-cuBLAS
disable settings are honored.

`src/core/cuda/convrot.cu` registers CUDA fusion for `Scale -> ConvRot`,
`Norm -> Mul -> ConvRot`, `Modulate -> ConvRot`,
`RMSNorm -> Mul(weight) -> Modulate -> ConvRot`, `SwiGLU -> ConvRot`, and
`SiLU/Sigmoid -> Mul -> ConvRot`.
ConvRot outputs are custom nodes. SwiGLU accepts packed,
swapped, or separate gate/up inputs. Independent modulation and up-branch
producers are moved ahead of their consumers through the safe graph-delay API.
Reordering keeps an owning producer together with in-place consumers, such as
Krea2's RMSNorm weight multiplication, so the alias checks can preserve their
storage relationship.
The application kernel preserves the original reduction order, thread selection,
ConvRot row padding, and separate scale tail. Prepared plans cache operation
metadata, use the borrowed CUDA stream, and reserve scheduler workspace for
overlapping outputs. Long rows or external intermediate consumers retain
ordinary execution. These fusions do not require CUTLASS and honor
`GGML_CUDA_DISABLE_FUSION`.

The corresponding scale, normalization, and unary-activation fusion rules have
been removed from ggml for CUDA and HIP. GEMM/SwiGLU/ConvRot chains are selected by the
application INT8 extension before the standalone activation fusion.

`src/core/cuda/affine.cu` registers FP32 `Mul(gate) -> Add(residual)`,
`Concat -> [Permute] -> FP16 Copy`, and `Contiguous -> Scale -> Permute -> FP16
Copy` fusions. Gate multiplication and residual addition retain separate FP32
rounding. Copy layouts and alignment requirements match the original CUDA
kernels; unsupported layouts, external intermediate consumers, self-residual
Add inputs, and fusion disabling retain ordinary operators. Internal in-place
Add outputs are accepted when they overwrite the complete fused Mul allocation. Exact in-place residual
or input addresses are safe for the pointwise kernel; partial overlap, broadcast
gate overlap, and FP16 copy overlap use scheduler workspace. These registrations
require no CUTLASS, compile for CUDA/HIP/MUSA, and support reusable CUDA Graph
replay. Their former native fusion implementations have been removed from ggml.

`src/core/cuda/lora.cu` registers CUDA fusion for the scale and residual add of
a linear LoRA in `forward` mode. On SM 80 or newer, supported up projections can
also fuse the matrix multiplication, omitting both full-width intermediates.
With default precision, FP16 weights keep the native up projection. BF16
weights use WMMA through rank 128 or a CUTLASS epilogue for larger ranks
through 256. Both paths round the scale and add separately in FP32.

For explicit `GGML_PREC_F32` accumulation, cuBLASLt reads the FP32 down
projection and residual, and writes the result directly to the ADD output.
It follows the backend cuBLAS handle's TF32 math mode. FP16 and BF16 up
weights are expanded to FP32 in scheduler workspace. FP32 weights are used
directly. The GEMM epilogue can round scaling and addition together. This
path requires a single matrix with at least 512 rows and total scratch
smaller than the up projection, including 4 MiB of cuBLASLt workspace.
If cuBLASLt reports an unsupported operation, SGEMM accumulates into the
output after copying the residual there when needed.
Unsupported layouts or an explicit `GGML_CUDA_CUBLAS_COMPUTE_TYPE` keep the
native GEMM. `GGML_CUDA_DISABLE_FUSION` disables both LoRA fusions.

CUDA kernels can opt into device replay with `ggml_ext_register_kernel_ex` and
`GGML_EXT_KERNEL_CAPTURE_SAFE`. The original registration function retains its
per-execution callback behavior, and the descriptor ABI is unchanged. Opting in
means the callback enqueues replayable device work: it has no required
per-execution host side effects or decisions based on tensor contents, and any
private streams rejoin the borrowed stream. Lazy setup must complete during the
first ordinary execution. Tensor metadata, attributes, and host plan parameters
remain frozen until scheduler reallocation; tensor contents may change normally.

When every selected extension opts in, the CUDA backend can capture the whole
scheduled plan, including its native fragments, into one CUDA Graph. The first
execution warms up kernels and library state while retaining native fragment
caches. The next stable execution captures
and launches the graph; later calls replay it. Changing a tensor address or the
execution stream invalidates the capture and repeats warmup, even when the graph
UID is unchanged. Capture failures propagate without retrying partially executed
work. An enclosing stream capture records the plan directly instead of starting
a nested capture.

`GGML_EXT_KERNEL_REPLAY_REUSABLE` additionally permits reuse across scheduler
plan rebuilds and requires `CAPTURE_SAFE`. Recorded work must depend only on
complete tensor metadata, addresses, the device and immutable registration data.
Captured resources must belong to the backend or the supplied workspace, never
per-plan host state. Workspace contents must be initialized by recorded device
work on each execution. Prepare/destroy still run for every rebuilt host plan.
The backend cache retains only the executor and separate plan buffer. It compares
graph structure, tensor metadata/addresses, selected kernels, workspace sizes
and graph scratch addresses without dereferencing old graph objects. Reuse
requires an exact match. A new metadata arena can reuse
an equivalent capture. Each backend retains at most 16 retired plans and 256 MiB
of their workspaces, evicting the oldest entries first. Larger workspaces retain
plan-local capture only. Backend destruction synchronizes and releases the cache.
This allows sd.cpp's per-step scheduler rebuilds to retain device replay.

Mixed plans containing an extension without the flag retain ordinary dispatch.
Evaluation callbacks, multiple pipeline copies, and direct backend graph calls
also retain their previous behavior. `GGML_CUDA_DISABLE_GRAPHS` disables whole-plan
capture as well as native CUDA Graph caching. Native operations that cannot be
captured retain the existing fragment execution path. Whole-plan replay requires
CUDA VMM so native scratch addresses remain valid for the backend lifetime;
legacy scratch pools retain the existing fragment path. HIP and MUSA do not yet
provide this plan executor. sd.cpp's CUDA registrations opt in to reusable replay.

## Video VAE convolution and normalization

The direct Conv3D extension handles contiguous FP16 filters and FP32 input
and output on CUDA SM80+ and HIP wave32 devices with FP16 WMMA. It requires
a 3×3×3 filter, unit stride and dilation, an input channel count divisible
by 16 and an even output width. Each pair of horizontal outputs shares four
input samples. The kernel masks the last position and output channel tiles.
Small grids that would use native split-K stay on the native path to keep
the same reduction order.

The extension packs the input into FP16 graph scratch. It can read the
temporal padding directly from the edge frames and apply channel bias
when storing the convolution output. For streaming graphs the left edge
can also come from a single cached FP32 frame from the preceding tile.
HIP also packs the filters in 64-channel panels in scratch. Both halves of an
RDNA3 wave read the same 16 K values and produce even and odd output rows.
RDNA4 splits K between the two halves and produces contiguous rows.

When the output volume per channel is divisible by eight, RDNA4 can
use vector stores and a tile spanning 128 positions. Four waves share
input fragments through LDS, preserve tap order and accumulate in FP32.
For output channel counts divisible by 128, each wave consumes a full
64-channel filter panel. Otherwise two waves split a panel and mask
the channel tail. Other volumes keep the 64-by-64 kernel.

CUDA computes 64 positions per block. When the output channel count
is a multiple of 128, each pair of warps processes 64 channels and
the block reuses its input tile across 128 channels. Other channel
counts keep 64-channel blocks with masked tails. The even width allows
each lane to write adjacent pairs of FP32 results.

CUDA and HIP pack replicated inputs one row per block when the width
is a multiple of four. Both can add a contiguous FP32 residual of the
same shape after applying the bias. The planner keeps separate operations
for broadcast adds, in-place adds, self-adds and convolution results
with other consumers.

Streaming video decoders can use the GPU tile output path without
spatial tiling. Disjoint chunks go directly to their final host frame
ranges. FP32 results retain the channel layout and host normalization.
For byte output, the backend normalizes and interleaves pixels before
readback, with a packing buffer sized for one chunk. The host path
remains available when the backend or memory budget cannot support it.

PixelNorm fusion recognizes a pair of transposes around RMSNorm. The
kernel reads adjacent spatial positions and preserves the backend's
reduction order. CUDA, HIP and Vulkan can combine normalization with a
following SiLU. Vulkan can also fuse temporal edge replication.
On Vulkan a separate Conv3D bias addition can fold into
the normalization or the following residual addition. The graph planner
checks that the intermediate values have no other consumers.

On CUDA and HIP, PixelNorm followed by SiLU can write the padded FP16
input for replicated Conv3D directly. The graph owns this buffer so it
can release the FP32 input before allocating the convolution output.
The kernel uses groups of four channels per lane and at most eight
groups of 32 lanes. The convolution still checks its own channel and
layout constraints. For a temporal cache slice, a separate fusion
computes just the requested frames in FP32. A shared activation keeps
its original consumers, and the cached frame never passes through FP16.

Vulkan can combine the two temporal concatenations in one pass when
the preceding activation cannot absorb them. On AMD and NVIDIA devices
with 32-lane subgroups and FP16 16×16×16 cooperative matrices, a replicated
3×3×3 convolution can instead add the temporal edges while packing
the input. This path uses graph scratch for the padded input and
reordered weights. It preserves the native halo kernel's FP16 reduction
order and adds the bias in FP32 before storing the output. The AMD
shader unrolls the filter rows for throughput. The NVIDIA shader loops
over them to reduce pipeline compilation time.

When PixelNorm and SiLU feed this convolution, Vulkan can normalize
eight positions per workgroup and write the activation directly into
the interleaved FP16 input. The shader uses 64 lanes per position and
the native RMSNorm reduction order for up to 1024 channels. Above
512 channels, each reduction lane sums two squared values before the
subgroup reduction. The standalone normalization halves the number of
positions per workgroup to bound shared memory use. The packer copies
a preceding tile's cached frame without applying normalization again.
When only a temporal slice needs the original activation, a separate
FP32 pass computes that slice. Shared activations retain their other
consumers. When only a same-shape residual addition uses the convolution
result, the shader can add the residual in FP32 after the bias, before
writing the output. Broadcast and in-place additions stay separate.

This kernel needs one batch, unit stride and dilation, input and output
channel counts divisible by 16, a frame area divisible by 16 and a total
volume divisible by 64. When the width is a multiple of 16, the packer
adds one column of zeros on each side. Otherwise it stores the three
horizontal taps in separate planes so a 16-position matrix load can
cross rows without reading padding. This layout uses three times the
original width in scratch. For widths divisible by eight, the fused
packer can scatter each normalized activation to all three planes.
Other widths keep normalization separate.

Each wave computes 64 positions and uses the largest of 128, 64, 48,
32 or 16 output channels that divides the channel count. Waves process
channel tiles in pairs to reuse the input while keeping the active set
of filters small. Large spatial grids use the third dispatch dimension
when the first dimension exceeds the device limit. The weight transpose
uses 6,912 bytes of shared memory
per workgroup for eight filters of 16 channels and 27 FP16 values per
channel. Grids that may use split-K reduction keep the native convolution
to preserve rounding.

CUDA, HIP and Vulkan can also collapse three consecutive permutations and
contiguous copies in depth-to-space into one pass. The kernel supports
two or four horizontal subpixels, with either horizontal or vertical
subpixels varying fastest in the input channel. It derives the spatial
and temporal factors from the reshapes. Other permutations, shared
intermediates and non-FP32 tensors retain the original operations.

## HIP WMMA attention

For unmasked flash attention with unit K/V scale, contiguous FP32 token
rows can stay in token order. The graph casts K and V before creating
strided head views and keeps the batch dimension separate. The query data,
query strides and FP16 head stride must be 16-byte aligned. If the backend
rejects the layout, the graph falls back to the usual contiguous head copies.

The WMMA path requires at least 512 queries and a nonempty K/V sequence.
Short cross-attention sequences use the V-only transpose. The kernel
masks the unused keys in the last tile before softmax, so the key count
need not be a multiple of the tile size. When the key count fills an
exact number of tiles, the Wave32 V-only path skips key bounds checks
and score masking. It still checks the final query tile.

For a window gathered from a contiguous FP32 matrix, HIP can gather
and convert K or V directly to FP16. A window spanning two matrices can
also concatenate their rows within each batch. This requires contiguous
I32 indices and aligned four-float loads. The query remains FP32.
Disabling fusion retains the individual gather, concatenation and cast.

Wave32 on gfx11 and gfx12 can pack K/V for 64- and 128-channel heads
when both sequence lengths reach 1536. This threshold was measured on
gfx12 and has not been tuned on gfx11. Each 16x16 tile is stored once.
On gfx11, both half-waves read the two halves of each row. Wave32 packs
FP16 probabilities before exchanging them between half-waves. Both the
V-only transpose and the K/V packer interleave V channels so each lane
can write contiguous output channels without changing the softmax key
order. Wave64 DirectK keeps V in natural channel order and remaps rows
when loading them. Both architectures can fold the FP32 V
conversion and scaling into packing, apply the output scale and write
the input panels for a compatible fused projection.

The 256- and 320-channel Wave32 kernels schedule QK and PV in groups of
two fragments to limit register pressure. When the query and accumulator
fragments would exceed 192 VGPRs per lane, the block stages Q in shared
memory on gfx11, or half of Q on gfx12. The first K barrier also makes
these Q rows visible. Each output still sees the original reduction order.

On gfx11 and gfx12, `hip_attention_wave64.cu` processes longer sequences.
Each wave shares K and V loads across 16-row query tiles. DirectK uses
two tiles on gfx11. Packed K/V uses three on gfx12, where each operand
fragment occupies fewer registers.
The two halves exchange the running softmax subtotal to keep the wave32
addition order. Only the upper half has the final sum, so it must broadcast
that sum before any tail queries exit.

On gfx11, the kernel reads K directly and folds V conversion and scaling
into the transpose, so only V needs scratch space. It stages Q in 16 KiB
of shared memory per workgroup, permutes K and V rows for interleaved
accumulators and restores token order when replicating the probabilities.
On gfx12 it reads packed K/V and keeps Q in registers.

This kernel uses eight 16-channel fragments and four 16-key fragments.
Both sequence lengths must reach 8192, a crossover measured on gfx12.
Shorter sequences, other head widths, fused output projections and devices
without the compiled wave64 instruction keep the existing path.

## HIP WMMA projections

On gfx11 and gfx12, FP16 and BF16 projections share graph matching, panel
storage, K traversal and FP32 accumulation. The weight type selects the
input conversion and WMMA instruction. Both projections of a fused SwiGLU
must use the same type. Explicit precision settings and unsupported layouts
retain the native path.

On gfx11, the weight packer interleaves rows for the even/odd accumulator
layout. Both half-waves read each complete operand without duplicating
panels in memory. Only gfx12 prefetches the next panel, since the wider
gfx11 fragments increase register pressure. On gfx11 the epilogue rounds
each projection to the weight type before widening it to FP32, matching
ggml's GEMM output precision. When a down projection cannot consume packed
input, hipBLAS writes the FP16 or BF16 result into the retired input panel
on gfx11. A separate kernel widens it to FP32. On gfx12 hipBLAS writes
FP32 directly.

`hip_wmma.cu` handles wide projections, including indexed modulation and
residuals. A fused attention output packs directly into the input format
of its projection. K/V and projection weights share scratch space in
sequence. The packed input must start beyond the larger of the two.

`hip_wmma_bias.cu` handles projections with bias, including RMSNorm,
paired gate/up columns and scaled residuals. The FP16 biased SwiGLU uses
the same fast SiLU arithmetic as the original FP16 fusion. Other paths
round the product to FP32 before narrowing it. These projections can reuse
[packed weights during tiled decoding](weights.md) and do not capture
temporary cache addresses in reusable graphs.

### HIP projections using hipBLAS

On gfx11 and gfx12, `bf16.cu` also matches FP16 weights for the
`RMSNorm -> Mul -> Mul -> Add -> MatMul` and two-input
`SwiGLU -> [Scale] -> MatMul` fusions. The normalization can feed both
gate and up projections when they share the same input. All projections
in a match must use the same weight type. Standalone gate and up tensors
remain FP32. On gfx11 the fused FP16 projections return half precision,
so SwiGLU widens those results before computing the activation.

`swiglu_f16.cu` handles both FP16 and BF16 weights for
`MatMul -> Bias -> SwiGLU -> MatMul` on these devices. It reuses the
activation buffer for the packed hidden state. When the final output
overlaps its weight, the first projection buffer holds the result until
the down projection finishes. Compatible WMMA bias fusions take priority.

## Vulkan execution services

`ggml-ext-vulkan.h` exposes `ggml_ext_vulkan_v1` through the Vulkan backend
registry. The versioned function table reports device limits and subgroup
capabilities, resolves tensor/workspace byte ranges, dispatches application
SPIR-V, and copies nonoverlapping buffer ranges. Extensions do not include
private ggml Vulkan headers or own backend command buffers and descriptors.

Shaders use the `main` entry point, consecutive storage-buffer bindings starting
at zero, and consecutive 32-bit specialization constants. Dispatch accepts actual
workgroup counts. The backend validates ranges and dispatch limits, caches the
complete shader/configuration per device, and releases pipelines with that
device. Push constants and specialization values are copied; the backend does
not retain application execution state. Pipeline creation occurs on execution,
never during host-only plan preparation.

Bindings identify either a tensor or a backend buffer, with a byte offset and
optional byte count. `buffer_info` returns an opaque storage identity and byte
range for alias checks. Vulkan descriptor offsets are rounded down to the
device's required alignment; shaders must add the returned `shader_offset`.
Workspace bindings follow the same rules. Invalid or foreign-device ranges are
rejected before recording commands. Kernel bounds and shader capability
requirements remain the extension's responsibility.

Dispatch and copy use the backend's existing compute command context, descriptor
pool, transfer waits, and memory barriers. They preserve ordering with native
fragments and invalidate cached converted operands after writes. Normal backend
synchronization completes queued work before host access or resource release.
Vulkan copy ranges must be equal in size, nonoverlapping, and aligned to four
bytes. There is no per-dispatch host wait or extension-owned queue.

Scheduled Vulkan plans share submission counters and FLOP thresholds across
native fragments and extension callbacks. Native scratch is initialized once
per plan invocation, with its offsets retained across fragments. Fragment
boundaries do not force a
queue submission, and the final pending commands are submitted when the plan
returns. Extension dispatches and copies count toward the device's node limit.
Every callback still executes on every invocation; this batching neither
captures device replay nor retains plan state across scheduler rebuilds.
Callback errors propagate without retry. Evaluation callbacks, direct backend
calls, synchronous devices, serialized diagnostics, and timestamp profiling
retain fragment execution.

`src/core/vulkan/rope.cpp` registers the custom RoPE implementation,
plus `RMSNorm -> Mul -> RoPE` and `RMSNorm -> Mul -> RoPE -> Scale -> FP16 Copy`
fusion. These kernels retain the original strides, partial-rotation behavior,
128-channel subgroup reduction, and separate arithmetic rounding. Their SPIR-V
is generated from application shaders with the native RoPE compilation policy;
SPIR-V optimization is disabled because it changes the reduction results.
Safe graph-delay rules bring independent producers ahead of fusion candidates.
External intermediate consumers retain ordinary operators, and overlapping
outputs use plan workspace. `GGML_VK_DISABLE_FUSION` is honored.

The corresponding Vulkan shader sources and native fusion rules have been
removed from ggml. Unsupported custom nodes retain scheduler fallback to
another supported backend.

RoPE Apply, INT8/ConvRot, CuTe attention, SageAttention, and Sol-Attn use
application-owned implementations. This interface does not add dynamic dtypes.

`src/core/vulkan/int8.cpp` owns Vulkan INT8 GEMM, ConvRot, and their fusion rules.
The Vulkan compute metadata service exposes shared-memory limits, subgroup
arithmetic, and cooperative-matrix properties; shape selection stays in sd.cpp.
Shader variants preserve the former tiling and compilation policy, including
SwiGLU, residual, row-concatenation, and modulation paths. Kernels use public
Vulkan dispatch, buffer, copy, and workspace services without private backend
headers. Vulkan handles packed group-256 activations with separate weight
scales. The AMD INT8 kernel also accepts unpadded INT8 activations
with a separate FP32 scale per row for supported tiles and K values that
cannot overflow the INT32 accumulator. Unsupported custom nodes fall back to CPU.

The Vulkan host code and shaders share the layout definitions in
`src/core/vulkan/shaders/wmma_layout.h` and `convrot_layout.h`. The WMMA
matrix dimensions and subgroup width determine the fragment size. The
number of fragments per wave and waves per workgroup determine the tile
shape. Check the matrix properties, subgroup support and shared memory
on the device before selecting a tile. For INT8 with signed byte inputs,
the worst product is 16384, so K must fit in `INT32_MAX / 16384`.

The Wave32 ConvRot shader fuses rotation and INT8 quantization with SwiGLU,
SiTU, GELU, scale with bias, SiLU times a second input, or sigmoid times a
second input. SwiGLU and SiTU accept two inputs or a packed input with
either gate order. Rowwise quantization skips the rotation. Both paths
require complete 256-element groups for fusion. Eight subgroups process
eight groups per pass. The single-pass variant retains up to 64 values per
lane and skips unused groups in the final pass. Wider rows use two passes.

ConvRot can also follow RMSNorm with or without a weight vector and
modulation. The fused kernel stores one FP32 row and two FP32 reduction
values per thread in shared memory. The device limit determines the
maximum row width. Fused LayerNorm requires a whole number of pairs of
512-column passes. On RADV the LayerNorm, multiply and ConvRot fusion
adds epsilon in the fused multiply-add for the second moment before
subtracting the squared mean. This matches the rounding of the native
Vulkan reduction. Other AMD drivers keep LayerNorm separate. AMD can
still fuse the following multiply or modulation with ConvRot and
quantization when LayerNorm runs separately.

When the INT8 projection itself can apply SwiGLU, it writes only the
activated half of the channels. A separate dispatch performs ConvRot and
quantization, since the scale depends on all projection tiles in the row.

AMD CM1 supports indexed residuals for FP16, BF16 and bias-free INT8 projections.
NV cooperative matrix 2 supports them for bias-free INT8 projections. The gate
comes from the token's row in the strided modulation table. The product
rounds before the residual addition, matching the standalone operator.

AMD CM1 attention accepts batched Q, K and V with a contiguous channel
dimension. Token, head and batch strides are in scalar elements. The
strides must preserve four-element Q loads and, for unpacked K, the
four- or eight-element loads used by its staging path. The packer reads
individual elements of V and tiled K. Each batch uses separate packed
planes. A contiguous mask can repeat over heads and batches.

The AMD CM1 attention kernels can pack K and transposed V into contiguous
16×16 fragments, avoiding repeated staging of K in shared memory. A startup
probe verifies the ordering of both input fragments and the accumulator.
The unmasked packer writes whole 32-channel tiles. Direct loads are enabled
through 256 channels because shared staging was faster at 320 channels.
The combined workspace must fit the device buffer range and preferred
allocation size, with an aligned offset for K. Other configurations retain
V-only packing. The tiled kernel can also apply a following scalar
multiplication when writing its output.

The probe also recognizes replicated inputs with interleaved accumulators
on RDNA3 and RDNA3.5. These layouts read K directly and pack only transposed V.
Both paths can convert a strided FP32 V while packing and apply the output
scale while storing. Drivers exposing eight logical input elements with
interleaved accumulators use cooperative loads from packed K/V on Wave32.
The Wave32 packer interleaves V rows for these accumulators so each lane
can store consecutive output channels. If the estimated fragment storage
exceeds 256 vector registers per lane, the kernel stages all replicated Q
fragments or half of the packed Q fragments in shared memory. The query
tile shrinks by whole waves as needed to fit alongside K. For an even
number of staged-path channel tiles, the Wave32 shader processes pairs of
fragments per key tile while preserving the order of each accumulation.

For a single-use FP32 V scale and permutation, the packer can read the
original strides and apply the scale before converting to FP16. This can
also eliminate a preceding contiguous copy. When an output scale, view,
reshape and biased FP16 or BF16 projection follow attention, the kernel
rounds directly into the projection input in workspace. Its range must be
aligned and fit alongside the packed V and any packed K.

On devices that also pass the corresponding Wave64 fragment probe, attention
normally processes two 16-row query tiles per subgroup. For packed Wave64
with 96 or 128 channels and Q and K lengths of at least 12,288, the kernel
can process three tiles per subgroup (192 rows per workgroup). It requires
enough query rows across all heads and batches to fill 1,024 workgroups.
This reuses K and V fragments without extra workspace. On the RX 9060 XT,
three tiles gave mixed results at length 8,192 and reduced throughput on
small grids. Four tiles slowed down the 128-channel kernel.
Each lane holds four accumulator elements per matrix fragment. To preserve
the Wave32 summation order, the two halves pass a running softmax sum
back and forth after every four additions. The upper half holds the final
denominator and broadcasts it once per row before normalization.
For replicated inputs, the workgroup stages 128 FP16 query rows in shared
memory. A permutation of K rows keeps even and odd keys in Wave32 summation
order. The probability exchange restores token order before multiplication
by V. Masked inputs and devices without the required Wave64 layout or
shared memory keep the Wave32 kernel.

The AMD INT8 CM1 kernel uses 128×128 projection tiles by default.
Devices supporting Wave32 can use a 64×64 tile with two waves for
fewer than 128 rows or widths divisible by 64 but not by 128. The shared shader uses the subgroup
width for panel loads and tail stores.
For wide matrices with a projection width divisible by 256, the
four-vector kernel can use 256×256 tiles. The dispatcher requires
512 workgroup invocations and a shared memory budget of 48 KiB
(56 KiB for INT8 SwiGLU). By default, eight Wave64 subgroups each
compute 128×64 values. Four adjacent row tiles reuse the same weights.
The kernels mask partial token rows.

Bias-free expanding projections can use the large tile at 2048 rows.
SwiGLU and contracting residual projections can also qualify at 1024 rows
with a 2 KiB aligned INT8 row stride. Residuals need complete groups
of four large row tiles and an input width at least twice the output
width. Large SwiGLU and residual tiles interleave 32 rows during panel
loads. Other large tiles interleave 16. With four row tiles and at least
a wave of interleaved rows, adjacent workgroups start two K panels apart
and wrap around. The host bounds K to keep all partial sums in INT32.

On RADV, wide projections unroll eight 64-element K panels when
K is divisible by 512. The loop reuses the same shared memory for each
panel. Other widths keep the single-panel loop. Unrolled 256×256
SwiGLU and residual projections store consecutive rows together for
each K vector in shared memory, with one padding vector between groups.

On RADV devices supporting Wave32, unrolled large tiles can use sixteen
waves that each compute 64×64 values and store directly. SwiGLU requires
complete row tiles to avoid allocating two accumulator scratch arrays.
Plain projections without bias or residuals use Wave32 when the output
width is at least K and the row count covers pairs of complete 256-row
tiles. This also makes square projections eligible for large tiles.
The minimum is 2048 rows, or 1024 rows for a 2 KiB aligned input stride.
An odd number of large row tiles falls back to the existing Wave64
selection for plain projections.

For a broadcast gate, complete residual fragments load the gate and skip
through integer views and write the scaled FP32 result directly with a
cooperative store. Indexed gates and partial fragments still use shared
memory for the elementwise operations.

`src/core/vulkan/bf16.cpp` registers a preferred `MUL_MAT` kernel on AMD
devices that support Wave64 and 16×16×16 KHR cooperative matrices. The
extension packs contiguous FP32 activations into the weight type in plan
workspace. BF16 uses FP32 accumulation. FP16 uses FP16 accumulation by
default and selects the FP32 accumulator variant for an explicit FP32
accumulation request. Each combination requires matching device matrix
properties. Both FP32 accumulator variants use the same panel sizes and
epilogues. The standard tiles have 128 rows and 128 or 256 projection
columns. The two-wave 64×64 tile handles narrower widths and short rows.
The reduction dimension must be divisible by 32 and the output width by 64.
Fused projections with at least one 16-row fragment can use smaller grids
below the native split-K threshold of 2048. The kernels consume the original
weight buffers and pack only activations.
Other small matrices, batched operations, requests for FP32 activation precision,
and devices without the required features keep the native ggml path.

When a packed SwiGLU consumes the projection exclusively, each wave pairs
the gate and up columns and applies SiLU to the gate in FP32 registers.
The workgroup stores a half-width tile directly, skipping the full projection
buffer. If a down projection with matching weight and accumulator types
is the sole consumer of SwiGLU, the kernel rounds the FP32 result directly
into workspace for that projection. An optional scale without bias is
applied before rounding.

Two adjacent bias-free projections of the same input can also feed
SwiGLU. Each must have a single consumer, the same shape, weight type
and accumulator type. The kernel reads separate weight buffers and
shares the activation panel. If the two projections cannot be paired,
the down projection can still combine two contiguous FP32 inputs
during packing. Swapped gates retain the separate path.

RMSNorm and weight multiplication can pack the projection input directly.
The packer also handles a following modulation, indexed modulation or
per-channel multiplication followed by a full-size residual addition.
The normalized input can feed both projections of a paired SwiGLU.
The plain RMSNorm packer retains at most 32 values per thread, covering
up to 16384 columns.

Vulkan fuses RMSNorm, weight multiplication and modulation when the native
reduction uses 512 threads (more than 256 columns). The shader uses
12, 16 or 32 iterations and a runtime loop for wider rows. The host and
shaders share these bounds in `shaders/rms_limits.h`.
Full subgroups of 32 or 64 lanes with arithmetic support use a subgroup
reduction. Other devices use a shared-memory tree reduction. A separate
Vulkan fusion combines a per-channel gate and residual addition for contiguous
FP32 matrices. It rounds the product before adding the residual.

LayerNorm uses ordinary `NORM → MUL → ADD` nodes. The sd.cpp Vulkan
extension fuses these operations for FP32 inputs with contiguous rows,
per-channel weights and bias, and a contiguous output. It matches ggml's
512-thread reduction order and rounds the product before addition. The
scheduler can omit both intermediate allocations. The same graph also
enables ggml's CUDA LayerNorm fusion, whose reduction order can differ
from separate operations.

For packed FP32 projections, Vulkan can combine a broadcast bias addition
with swapped GEGLU. The second half of each row supplies the GELU gate.
The shader preserves the native Vulkan approximation and FP32 bias rounding.
The standard Linear path uses an ordinary bias addition so the scheduler
can eliminate its output. These fusions honor `GGML_VK_DISABLE_FUSION` and keep
intermediate outputs when another consumer needs them.

On Vulkan devices with flexible workgroup cooperative matrices for FP16
inputs and FP32 accumulation, unmasked batched Flash Attention can read
the original query rows directly. K and V are transposed during the FP16
cast when supported. Keeping batch and head dimensions separate lets ggml
write the result in token order without a final copy. The original layout
remains available for unsupported operations.

For untiled MiniMax H3 blocks, the model probes both indexed
operators with the current sequence length and table layout. Each token
selects one row of a compact, strided modulation table. RMSNorm can fuse
the scale and shift lookup, and the gated residual reads its gate from
the same layout. This keeps the sequence together through the projections
without expanding the tables to one row per token. Unsupported layouts
and tiled attention keep the per-span path.

When the backend supports fusing a projection with packed SwiGLU, MiniMax H3
can process a full feed-forward sequence whose activated output fits
the preferred allocation size. The projection still has to fit the
device's buffer range. Otherwise the model retains the original token
tiles.

## SageAttention

The `ggml_ext_sage_attn` entry point is declared and implemented in sd.cpp's
graph construction helpers. It constructs `sd.sage_attn.v3` with explicit Q/K/V
inputs, scale/mode/V-scale attributes, and, in INT8 mode only, an optional
additive F16 mask. ggml has no Sage-specific opcode, allocation rule, or
backend dispatch branch.

Q/K/V are F32 or F16 `[head_dim, tokens, heads, batch]` views with contiguous
rows and arbitrary higher strides, so the model's token-major projections are
passed without permute, cast, or copy. Head-dimension padding, the V scale, and
the output crop happen inside the kernels; the output is F32
`[head_dim, heads, tokens, batch]`. A mask comes with a block classification
from `sd.sage_mask_class.v1`, which marks each 64-key block of each row group
as skipped, unmasked, or partially masked. The F16 mask and its classification
are cached per graph, so layers that share a mask classify it once.

`src/core/cuda/sage_attention.cu` adapts the ggml node to the ggml-independent
launchers in `src/core/cuda/sage_kernels.cuh`; the `sageattention/` device headers
hold the attention kernels, including the INT8 P·V kernel in `attn_int8.cuh`. Quantization and temporary attention output use scheduler
workspace, rather than an oversized output tensor. The implementation obtains
the backend stream through the public GPU service and converts the final FP16
output with a local CUDA kernel. It retains the SM80 compatibility path and the
SageAttention2/2++ toolkit and architecture requirements; the INT8 mode needs
SM75. Capability checks use
the application's compiled CUDA target as well as the physical device.

The Vulkan adapter in `src/core/vulkan/attention.cpp` probes the INT32 and
FP32 accumulator layouts before registering SageAttention and INT8 attention.
`sage_pack.comp` packs strided inputs into scheduler workspace. The K/V
statistics pass unrolls four loads at a time within each of eight strided
reductions per channel. It retains the FP32 addition order and carries the
token index across split inputs so quantization sees the same statistics.
When a contiguous query view follows a fusible RMSNorm, multiply and RoPE chain,
the RoPE shader writes INT8 queries and their scales directly into that
workspace. On AMD, a second probe checks the Wave32 probability operand
independently for INT8 attention and SageAttention1. Matching fragments
pass probabilities in registers. With interleaved accumulators, the same
shuffle as Flash Attention builds either eight consecutive values or a
replicated group of sixteen. Other layouts use shared memory. For interleaved
accumulators the packer groups even and odd key scales separately and the
kernel permutes V rows in shared memory for consecutive output channels.

On matching AMD layouts a single-use RMSNorm, multiply, RoPE and view
chain can also pack K independently or together with Q. The first pass
reduces rotated keys into eight partial sums per channel using the future
V buffer. The second pass repeats the rotation, subtracts the mean and
writes quantized rows. The existing fused RoPE layout covers 128 channels.
Other graphs keep the separate input packs. `sage_cm1.comp`
computes online softmax over 64 keys at a time. For INT8 PV it quantizes
probabilities relative to each tile's maximum and subtracts 128 to use signed
cooperative matrices. Adding 128 times the tile's quantized V column sums
restores the unsigned product before rescaling and accumulating in FP32.

SageAttention2 and 2++ use E4M3 PV with FP32 and FP16 partial sums respectively.
The ggml Vulkan backend exposes E4M3 matrices through `matrix_properties`
only when both shader float8 and float8 cooperative matrices are enabled.
A second probe checks the lane layouts of FP8 probabilities, INT8 keys
and FP8 values. Matching 16×16×16 matrices can reuse the accumulator
order for probabilities. For SageAttention2 the packers combine two
eight-byte K or V fragments per lane into one 16-byte load. The kernel
reads K directly and shares V across subgroups while computing QK.
When every lane retains its running maximum, the subgroup adds the
partial result without rescaling. Unrecognized layouts use standard
cooperative loads through shared memory.

Matching 16×16×32 matrices need a permutation within each 16-key tile
to pass probabilities in registers. Other layouts stage probabilities
through shared memory. For SageAttention2 and 2++, the probe also checks
the INT8 and FP8 B operands. With matching layouts and at least 8,192 tokens
in each sequence, the packers arrange K and V in lane order for direct
register loads. Eight independent subgroups process 16 queries each and
prefetch V before masking the final key tile. A subgroup with no queries
can exit early because this path has no workgroup barriers.
The threshold comes from operator timings on an RTX 4090. Shorter
sequences keep the shared-memory path. Both paths use the same workspace.

The HIP adapter in `src/core/cuda/hip_sage_attention.cu` registers the same
operator for wave32 RDNA3, RDNA3.5 and RDNA4 devices. It checks the compiled
device image for WMMA support at registration. `hip_sage_kernels.cuh` packs
strided Q/K/V into scheduler workspace, runs online softmax and writes F32
output directly on the backend stream. The launch sequence is graph capture
safe. HIP accepts unmasked layers up to head dimension 128 in SageAttention1,
SageAttention2 (RDNA4 only) and INT8 modes.

The Wave32 kernel normalizes and stores each complete eight-channel output
fragment as a vector. V statistics are padded to the kernel width, so the
same calculation also covers a partial fragment. Only the final stores
in that fragment need per-channel bounds checks.

When the device image provides Wave64 INT8 and FP8 WMMA, SageAttention2
can reuse each K/V tile across three 16-row query tiles per wave. A fourth
tile caused register spills on gfx1200. Dispatch selects the Q/K layout
before quantization. Both the ordinary and fused RoPE packers use 16×64
tiles for Wave64 so each lane can load four INT8 fragments in one 128-bit
read. Applying the same channel permutation to Q and K preserves their
integer dot products. Wave32 keeps its 16×16 tiles. Both kernels use the
same V layout, workspace size and softmax summation order.

Wave64's full-width output stores require an actual head dimension of 128.
Based on gfx1200 measurements, dispatch requires at least 12,288 keys and
8 × 2³⁰ query-key pairs across all query heads and batches for grouped-query
attention. With one K/V head per query head, the threshold is 10 × 2³⁰
pairs and the query count used for this estimate is capped at the key count.

For INT8 and SageAttention1 on RDNA3, RDNA3.5 and RDNA4, and for SageAttention2 on RDNA4,
the HIP scheduler can fuse two single-use
`RMSNorm -> Mul -> split-half RoPE -> View` chains with the attention node.
This path handles 128-channel F32 heads. It packs Q directly and recomputes
rotated K after reducing its channel means, avoiding both rotated F32 buffers.
INT8 and SageAttention1 can fuse K alone when a reshape breaks the Q chain.
INT8 V statistics share the existing K workspace and 512-token reduction chunks.
The ordinary path remains available for unsupported layouts, shared intermediates
or when `GGML_CUDA_DISABLE_FUSION` is set to 1.

The HIP INT8 attention kernel keeps the same 64-key quantization group on
all three architectures. On gfx11 both INT8 and SageAttention1 exchange packed
probabilities between half-waves and interleave V channels during transposition so the
even and odd WMMA accumulators can write contiguous output channels.
Both ordinary and fused rotary quantization store the even K scales
followed by the odd scales in each 16-key tile on gfx11. Each half-wave
can then load eight adjacent scales. Q scales and the key mask still
use the original token order.

The FP8 value packer reduces, transposes and quantizes F32 V in one pass for
eligible grids. For strided sequences above 8192 and up to 16384 padded
tokens, it processes eight channels per block when there are at least 2048
channels across all KV heads and batches.

Model-level capability checks use flash attention for unsupported layers.
A custom Sage node itself does not silently change algorithms.

## Sol-Attn

The `ggml_ext_sol_attn` entry point lives in the common sd.cpp graph construction
files and constructs `sd.sol_attn.v1`. It accepts F32 Q/K/V tensors of identical
shape `[128, tokens, heads, batch]` with contiguous rows and strided higher
dimensions, a positive finite scale, and finite tau. The F32 output is
`[128, heads, tokens, batch]`. The shared attention builder passes Q/K/V as
views and falls back to flash attention when the layer or backend is unsupported.
MiniMax H3 sets the exact key prefix to the start of the target video tokens.
A key block intersecting this prefix always uses exact attention, including a
partial block.

`src/core/cuda/sol_attention.cu` computes the block summaries, threshold, and
routing mask. Unselected blocks contribute BF16 summaries. Selected blocks use
the shared INT8 attention preprocessing and CUDA kernel for token-level QK and
PV. The INT8 kernel merges both branches by their softmax normalization weights.
The kernels use the public backend stream service and scheduler workspace.
Registration requires CUDA 12 or newer, an SM80-or-newer device, and an application
kernel compiled for SM80 or newer. CPU, HIP, MUSA, and Vulkan do not advertise
support. ggml no longer contains a Sol-Attn opcode, constructor, allocation rule,
or backend kernel.

## Spark-Attn

`sd.spark_attn.v1` uses the same F32 views and output layout as Sol-Attn.
The H3 transformer passes the target-video offset as the exact KV prefix.
Blocks touching this prefix retain their order and use token-level attention.
Wan and LTX-2 video self-attention pass zero because their text conditioning
uses separate cross-attention. The default prefix of `-1` disables Spark-Attn
even if the query and key lengths happen to match.

The CUDA extension builds a per-head permutation from sampled Q projections of
K and sorts balanced partitions into 64-token blocks. Quantization reads the
input through that permutation and the output stores directly to its original
rows. Top-K routing and weighted KV summaries feed the shared Sol/Sage kernels.
The compressed branch uses a per-block log-mass bias and shares the routed
INT8 branch's log-normalizer convention. Scheduler workspace holds the
permutation, routing, and sort scratch. The kernel regenerates them from the
current inputs for every execution, including CUDA Graph replay.

## Public graph access

`ggml-graph.h` exposes leaf enumeration, append-only leaf construction, recorded
use counts, mapped inference-graph copying, use-count copying for segments, and
backend execution of a node range. Mapped copies retain node order and consumer
counts from the original graph, including consumers outside a graph view. The
caller owns tensor copies and remaps their storage and edges; invalid mappings
leave the destination graph unchanged. Range execution uses already allocated
tensors and retains the original graph's consumer counts.

Workspace measurement, graph cuts, and evaluation callbacks use these APIs.
Normal sd.cpp builds require only ggml's public headers. Compatibility with an
upstream ggml lacking this header is isolated in `src/core/ggml_compat.cpp`; that
optional build still requires matching upstream private headers. The compatibility
layer also retains the workaround for old Metal backends wrapping failed host
mappings. The patched Metal backend returns null directly when mapping fails.

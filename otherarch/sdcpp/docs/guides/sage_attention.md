# SageAttention

DGL versions of the generation examples are linked below. Edit each script's
`var` block and follow the [DGL run instructions](../dgl/README.md).


`--attn-type sage` (alias `--sage-attn`) enables native CUDA, HIP or Vulkan SageAttention in the
diffusion model, including the high-noise diffusion model when present.
`--attn-type int8` (alias `i8`) enables the [INT8 attention](#int8-attention)
kernel instead. Python, PyTorch, and Triton are not
required at build time or runtime.

With `--attn-type sage`, each diffusion device selects its highest natively accelerated
version. Specify a version to force that kernel, for example `--attn-type sage2`
or `--attn-type diffusion=sage3`.
An unavailable forced version fails at diffusion model load time. Unsupported
layers on a supported device still fall back to flash attention.

## Vulkan

Use a [Vulkan build](../build.md#build-with-vulkan) with patched GGML and a
`glslc` that supports `GL_KHR_cooperative_matrix`. The driver must support
32-lane subgroups, signed INT8 cooperative matrices with INT32 accumulation
(16×16×16 or 16×16×32) and FP16 matrices with FP32 accumulation (16×16×16).
The backend checks the matrix element layout on the device at startup.

`sage` selects `sage2++` with native FP8 and FP16 accumulation, then `sage2`
with native FP8 and FP32 accumulation, otherwise `sage1`. Use `-v` to check
which FP8 accumulation modes the device supports.

| Mode | Query × key | Probability × value |
| --- | --- | --- |
| `sage1` | INT8 per token | FP16 with FP32 accumulation |
| `sage2` | INT8 per token | E4M3 FP8 with FP32 accumulation |
| `sage2++` | INT8 per token | E4M3 FP8 with FP16 accumulation into an FP32 buffer |
| `int8` | INT8 per token | Unsigned 8-bit probabilities and signed INT8 values with INT32 accumulation |

Forced `sage2` and `sage2++` require the corresponding native FP8 matrix
operation. Vulkan has no SageAttention3 kernel. For example, a device with
FP8 matrices supporting only FP32 accumulation selects `sage2` in `sage`
mode. Forcing `sage2++` or `sage3` on that device fails at model load.

All modes support unmasked attention with head dimensions 1 through 128,
including grouped queries and unequal sequence lengths. They center K
and pad head dimensions to a multiple of 32 for subgroup packing.
Masked layers and larger heads use the usual flash attention fallback.

## HIP

Use a [HIP build](../build.md#build-with-hipblas) with patched GGML and a
matching wave32 GPU target. The compiler must support the corresponding WMMA
instructions. SageAttention2 also requires FP8 conversion and FP8 WMMA support.

| Option | RDNA3 and RDNA3.5 | RDNA4 (gfx1200, gfx1201) |
| --- | --- | --- |
| `sage` | SageAttention1 | SageAttention2 when compiled with FP8 support, otherwise SageAttention1 |
| `sage1` | INT8 QK, FP16 PV | INT8 QK, FP16 PV |
| `sage2` | Unavailable | INT8 QK, FP8 PV |
| `int8` | INT8 QK, INT8 PV | INT8 QK, INT8 PV |
| `sage2++`, `sage3` | Unavailable | Unavailable |

All HIP modes support unmasked layers with head dimensions 1 through 128.
They smooth K and quantize Q and K per token. SageAttention2 and INT8
attention quantize V per channel. INT8 attention also centers V.
The default `--attn-type auto` keeps the usual flash attention selection.

## CUDA

| Version | GPU and build requirements | Implementation |
| --- | --- | --- |
| `sage3` | SM120a with CUDA 12.8+ or SM121a with CUDA 12.9+ | [SageAttention3](https://github.com/thu-ml/SageAttention/tree/main/sageattention3_blackwell) with NVFP4 Q/K and probability/value products, FP32 accumulation |
| `sage2++` | SM89 or newer except SM90, CUDA 12.8+ | Per-thread INT8 Q/K, FP8 PV, FP16 instruction accumulation with an FP32 buffer |
| `sage2` | SM89 or newer, CUDA 12.4+ | Per-thread INT8 Q/K, FP8 PV, two-level FP32 accumulation |
| `sage1` | SM80 or newer, CUDA 12.0+ | Per-warp INT8 Q/K, FP16 PV compatibility path |

SageAttention3 uses a scale per 16 values. It centers K per head and Q per
128 queries, and adds the query-mean correction before softmax. On compatible
Blackwell builds, `sage` and `--sage-attn` can therefore produce different results
than older builds. Use `sage2++` to keep the previous Blackwell kernel.
The default `--attn-type auto` does not enable SageAttention.

The FP8 paths smooth K, quantize V per channel, and pad and permute V for FP8
Tensor Cores. The 2++ path uses the upstream V scale limit of 2.25 to avoid
overflow in its FP16 instruction accumulator. The public output remains FP32.
The FP8 paths use the upstream **INT8** SageAttention2/2++ variants; the paper's INT4
variant and Hopper-specific WGMMA kernel are not implemented here.

## Build

For CUDA, use the bundled patched GGML, CUDA Toolkit 12.0 or newer, and an NVIDIA GPU with
compute capability 8.0 or newer. Compile kernels for the GPU being used.

```sh
cmake -S . -B build -DSD_CUDA=ON -DSD_USE_UPSTREAM_GGML=OFF
cmake --build build --config Release
```

No separate SageAttention build option is needed. Upstream GGML builds do not
support it. A system GGML must include the matching patched API and GPU
backend. Requesting a SageAttention version or `int8` with an unavailable build or diffusion
device reports an error when the diffusion model loads. Building with CUDA 12.4 selects SageAttention2 on an RTX 4090;
rebuild with CUDA 12.8 or newer to use SageAttention2++.
For an RTX 50 series GPU, use `-DCMAKE_CUDA_ARCHITECTURES=120a-real` when
cross-compiling. Generic PTX from an older GPU cannot enable SageAttention3.

## Use

Add `--attn-type sage` to enable SageAttention or `--attn-type int8` for INT8
attention. Other modules use automatic flash attention selection; module
assignments such as `--attn-type int8,te=off` still apply. See
[Backend selection](backend.md#attention-type---attn-type) for the merge rules.
For example, from the build directory:

```powershell
.\bin\Release\sd-cli.exe -M vid_gen --diffusion-model  ..\models\diffusion_models\Wan2.2-T2V-A14B-LowNoise-Q8_0.gguf --high-noise-diffusion-model  ..\models\diffusion_models\Wan2.2-T2V-A14B-HighNoise-Q8_0.gguf --vae ..\models\vae\wan_2.1_vae.safetensors --t5xxl ..\models\text_encoders\umt5-xxl-encoder-Q8_0.gguf  -p "a lovely cat" --cfg-scale 3.5 --sampling-method euler --steps 10 --high-noise-steps 8 -v -n "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，
形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走" -W 832 -H 480 --offload-to-cpu --video-frames 33 --attn-type sage
```


SageAttention currently handles unmasked attention with head dimensions from
1 through 128, including grouped-query attention, different query/key lengths,
and multiple batches. CUDA and HIP round the head dimension up to a multiple
of 64. Vulkan rounds it up to a multiple of 32. The original softmax scale is preserved,
and the output is cropped back to the original dimension. Other attention
operations in the diffusion model use FlashAttention.
SageAttention takes precedence over FlashAttention in diffusion. Existing attention scaling overrides remain effective.

Attention quantization changes numerical results. Compare image quality and
end-to-end generation time using the same seed, dimensions, and sampling
settings. Compare sampling steps after the first step for warmed-up inference
speed, and report model loading and first-step initialization separately.
Quantization, smoothing, and format conversion costs are included in generation
time, so short sequences may not benefit.

Library callers set `attn_type` with
`sd_opt_set_string(ctx_opt, "attn_type", "sage")` before `sd_ctx_create()`.
The same option accepts a specific version such as `"sage3"` or `"int8"`. Context creation loads no models, so an unavailable feature
is reported by the generation call that loads the diffusion model. Create options with `sd_ctx_opt_create()`. The former
`sd_opt_set_bool(ctx_opt, "sage_attn", true)` still works when `attn_type` is
unset.

## INT8 attention

`--attn-type int8` uses signed INT8 queries and keys, then multiplies unsigned
8-bit probabilities by signed INT8 values with INT32 accumulation. Select it
explicitly. `sage` never chooses it automatically. See [HIP](#hip) and
[Vulkan](#vulkan) for their respective limits. The following requirements and features apply to CUDA.

| Property | INT8 attention |
| --- | --- |
| GPU | SM75 (Turing) or newer, CUDA 12.0 or newer. SM75 splits each `m16n8k32` INT8 MMA into four `m8n8k16` instructions and uses synchronous shared-memory loads. |
| Head dimension | 1 through 256; padded to 64, 128, or 256 |
| Masks | Additive masks broadcastable as `[Lk, 1 or Lq, planes, 1]`. Fully masked 64-key blocks are skipped. |
| V quantization | Per-channel mean subtraction and symmetric INT8 scale; the mean is added back to the output |
| Q/K preprocessing | K smoothing and a fixed randomized Hadamard rotation of Q and K, which spreads channel outliers before quantization and leaves `QK^T` unchanged |

Rows whose keys are all masked output zero, as CPU flash attention does; ordinary
attention produces NaN for them.

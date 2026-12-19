# KoboldCpp compatibility patches

Files under `upstream` are synchronized from Audio.cpp, then receive the small
patches listed here. Recheck these after every run of `sync-audiocpp.ps1`.

1. `src/framework/io/config.cpp`: compile without libyaml. JSON and simple
   key/value configs remain supported; YAML produces an explicit error.
2. `src/framework/modules/activation_modules.cpp`: replace Audio.cpp's
   unofficial `ggml_round_bf16` operation with a standard F32 -> BF16 -> F32
   cast sequence. Inputs are first widened to F32 because KoboldCpp's Vulkan
   backend intentionally has no direct F16 -> BF16 copy kernel.
3. `src/framework/modules/conv_modules.cpp`: use standard cast, multiply, and
   add graphs instead of Audio.cpp's private BF16-round, fused matmul-accumulate,
   and cuDNN annotation helpers. These are correctness-preserving fallbacks;
   backend-specific performance can be recovered later without forking GGML.
4. `src/framework/modules/linear_module.cpp`: lower Audio.cpp's private
   F16-output matmul to a normal matmul plus cast, and omit backend-specific
   lowering hints. First-wave models do not request those hints.
5. `src/framework/modules/norm_modules.cpp`: lower private CUDA F16/fused
   affine hints and BF16 rounding to standard normalization, affine, and cast
   graph operations.
6. `src/framework/modules/primitive_modules.cpp`: expand the private fused
   RoPE interleaved-pairs operation into multiply/add/subtract/concat nodes.
7. `src/framework/modules/structural_modules.cpp`: omit Audio.cpp's private
   CUDA concat-lowering hint and retain the ordinary concat graph.
8. `src/framework/assets/resource_bundle.cpp` and `tensor_source.cpp`: reject
   YAML resources and PyTorch pickle/bin tensors. Selected runtime packages use
   JSON with safetensors or GGUF; the omitted formats mainly serve converters.
9. `src/framework/modules/attention/scaled_dot_product_attention.cpp`: lower
   Audio.cpp's CUDA-only head-40 flash kernel to standard flash attention plus
   an output cast.
10. YuE2 decoder/positional sources: replace all remaining private BF16-round
    calls with F32 -> BF16 -> F32 casts.
11. `src/framework/runtime/graph_optimizer.cpp`: disable optional graph
    rewriting because Audio.cpp mutates GGML's private graph node count.
12. The build reuses KoboldCpp's newer `src/unicode.cpp` implementation for the
    imported llama BPE core. Audio.cpp's duplicate unicode translation units
    are deliberately neither synchronized nor compiled.
13. YuE2 asset/session loading accepts explicit absolute component paths and a
    tokenizer override. Its fixed 3B and VAE configurations fall back to the
    compiled defaults, allowing KoboldCpp to use `--musicllm`, `--musicvae`,
    and the bundled tokenizer without upstream package sidecars.
14. `src/framework/codecs/fish_dac_codec_runtime.cpp`: provide the same
    portable F32 -> BF16 -> F32 compatibility lowering for Fish Audio S2's
    remaining private `ggml_round_bf16` calls.
15. Framework filesystem/package sources route path normalization through
    `engine::io::normalize_path`. On Windows this avoids MinGW's broken
    `weakly_canonical` traversal for otherwise accessible special-folder paths;
    other platforms retain upstream canonicalization.
16. `src/framework/debug/trace.cpp`: use a locale-independent stream formatter
    for scalar doubles because older Linux libstdc++ versions do not provide
    the floating-point `std::to_chars` overload.
17. `src/framework/modules/attention/attention_internal.h`: lower the optional
    CUDA packed-four projection to the ordinary linear path because
    `ggml_mul_mat_pack4` is private to Audio.cpp's GGML fork.
18. `src/framework/modules/transformers/causal_decoder_runtime.cpp`: replace
    Audio.cpp's private BF16-round operation with portable F32 -> BF16 -> F32
    casts. BreezeTTS uses this path to match its reference BF16 activations.
19. SentencePiece's bundled protobuf-lite logger writes to standard error on
    every platform. This avoids an otherwise unnecessary Android `liblog`
    dependency while preserving protobuf diagnostics in Termux.

20. `include/engine/framework/runtime/cache_slots.h` includes the five-line
    `for_each_value` helper from Audio.cpp f79c8806 for tiny-voca graph cache
    accounting. Preserve it during a shared framework refresh.

21. `ace_music.patch` is replayed automatically for the separately pinned
    ACE Music slice. It adapts Gated DeltaNet state views, FP16 cache writes,
    timestep conditioning, tiled convolutions and the offline planner/render
    contract. Both text towers reuse the model-local Qwen3.5 hybrid stack.
    Windows uses one inverse FFT thread to avoid a worker-pool deadlock
    during DLL teardown. The graph owner lives under `compat/`.

Do not add KCPP adapter behavior to upstream-owned files. Put it in the parent
directory so upstream refreshes remain reviewable.

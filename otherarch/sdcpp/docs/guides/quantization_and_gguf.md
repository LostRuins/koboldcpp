# Quantization and GGUF conversion

## Quantization

`--type` sets the weight type. Weights are converted while loading, so the
conversion repeats on every run. Names are case-sensitive ggml type names, for
example `f32`, `f16`, `bf16`, `q8_0`, `q6_K`, `q5_K`, `q4_K`, `q4_0`, `q3_K`,
and `iq4_xs`. Without `--type`, weights keep the type stored in the file
unless a `--tensor-type-rules` rule matches them.
Builds with `SD_USE_UPSTREAM_GGML=ON` are an exception: they always load F8
safetensors weights as F16, which doubles their memory use, and reject F8 GGUF
files.

`--tensor-type-rules` sets the type per tensor with comma-separated
`regex=type` pairs, for example `"^text_encoders\.=q8_0,^model\.=q4_K"`.
Each regex is searched in the full tensor name, and the first matching rule
wins over `--type`. Loaded tensor names carry their component prefix, such as
`model.diffusion_model.` or `text_encoders.`.

Some tensors are never converted, not even by a matching rule: biases, scale
tensors, embedders, and other small layers that are sensitive to precision.
Quantized types also skip tensors whose first dimension is not a multiple of
the block size (32 for `q8_0`, 256 for K-quants).

For quantization guided by an importance matrix, see [imatrix](imatrix.md).

## Convert to GGUF

`-M convert` writes converted weights to a file, so they do not need to be
quantized on every load. It reads `ckpt`, `safetensors`, diffusers, and GGUF
files. The output (`-o`, default `output.gguf`) is GGUF, or safetensors when
its name ends in `.safetensors`; safetensors output supports only `f32`, `f16`,
and `bf16` weights. `--type` and `--tensor-type-rules` work as described above.

```sh
./bin/sd-cli -M convert \
  -m ../models/checkpoints/v1-5-pruned-emaonly.safetensors \
  -o ../models/checkpoints/v1-5-pruned-emaonly.q8_0.gguf \
  --type q8_0 -v
```

### Components

Pass a full checkpoint, or any single file, with `-m`: tensor names are kept as
they are. Load the result with the option the original file used, for example
`--llm`, `--vae`, `--clip_l`, `--clip_g`, or `--t5xxl`.

The component options `--diffusion-model`, `--vae`, `--clip_l`, `--clip_g`, and
`--t5xxl` add the component prefix to the tensor names. Use them to merge
components into one checkpoint that loads with `-m`. A diffusion model converted
alone with `--diffusion-model` keeps the `model.diffusion_model.` prefix and
loads again with `--diffusion-model`.

For example, this converts an Anima diffusion model to Q5_K while keeping its
LLM adapter in BF16 and its adaLN modulation in Q6_K:

```sh
./bin/sd-cli -M convert \
  --diffusion-model ../models/diffusion_models/anima-turbo.safetensors \
  -o ../models/diffusion_models/anima-turbo-q5_K.gguf \
  --type q5_K \
  --tensor-type-rules "llm_adapter\.=bf16,adaln_modulation=q6_K"
```

### LoRAs

LoRAs given as `<lora:name:multiplier>` in `-p` are merged into the converted
weights. Names resolve against `--lora-model-dir`, with or without the file
extension. Merging loads the whole model into memory.

```sh
./bin/sd-cli -M convert \
  -m ../models/checkpoints/v1-5-pruned-emaonly.safetensors \
  -o ../models/checkpoints/v1-5-style.q8_0.gguf \
  --type q8_0 \
  --lora-model-dir ../models/loras \
  -p "<lora:style:0.8>"
```

### Other options

- `-t` sets the number of conversion threads.
- `--convert-name` renames tensors to sd.cpp's internal names instead of keeping
  the source names.
- `--imat-in` applies an importance matrix while quantizing, as it does at load
  time.

# LoRA

LoRA weights adapt a compatible base model. Select a LoRA by name and strength
using `<lora:NAME:STRENGTH>` in the prompt.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| Base model | [Compatible model checkpoint](README.md) | `-m` / model component options | Required |
| LoRA weights | `marblesh.safetensors` or `marblesh.ckpt` for the example | `--lora-model-dir` and `<lora:NAME:STRENGTH>` in the prompt | Match the base model family |

## Usage

### Web UI

Load a compatible base model with its recipe, then select the LoRA for generation.
See [Web UI guide](../../examples/server/README.md#web-ui) for the shared workflow.

### DGL

Generation scripts in [`dgl-templates`](../dgl/README.md) have empty
`lora_paths` and `lora_strengths` lists. Add a path and a strength to each
list to apply a LoRA. SD 1.x, SD 2.x and SDXL scripts apply the LoRAs to the
UNet and text encoder, skipping a LoRA that has no text encoder weights;
other scripts apply them to the diffusion model. Wan 2.2
A14B scripts have separate `high_lora_paths` and `high_lora_strengths` lists
for the high-noise expert.

#### Run a script

Edit the lists in the script's `var` block:

```text
lora_paths = ["models/loras/marblesh.safetensors"]
lora_strengths = [1.0]
```

Then run from the repository root. Paths inside the script resolve from the
working directory.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\sd\sd1-5-txt2img.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/sd/sd1-5-txt2img.dgl
```

Add `--check` to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths
and the server's file-access rules.

### Legacy CLI

CLI examples use the [shared path and shell conventions](README.md#example-conventions).

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -m ..\models\checkpoints\v1-5-pruned-emaonly.safetensors `
  --lora-model-dir ..\models\loras `
  -p "a lovely cat<lora:marblesh:1>"
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -m ../models/checkpoints/v1-5-pruned-emaonly.safetensors \
  --lora-model-dir ../models/loras \
  -p "a lovely cat<lora:marblesh:1>"
```

The example loads `../models/loras/marblesh.safetensors` or
`../models/loras/marblesh.ckpt` (use backslashes on Windows).

## Options

### LoRA apply mode

Set `--lora-apply-mode` to `auto` (default), `merge`, or `forward`.
`merge` combines LoRA with the affected model weights on first use and caches
the merged weights. `forward` keeps the adapter separate and applies it in the
forward graph. For scripts, see [DGL LoRA combinations](../dgl.md#lora-combinations).

The deprecated names `immediately` (use `merge`) and `at_runtime` (use
`forward`) are still accepted and will be removed in a future release.

`auto` chooses `merge` for unquantized and INT8 tensorwise weights on the
compute backend or in CPU RAM (including `--offload-to-cpu`). It chooses
`forward` for row splitting, disk offload, weights stored on a different GPU,
or other quantized formats.

`merge` usually speeds up inference and can reduce memory usage. Its precision
and compatibility depend on the weight format and backend.
For INT8 tensorwise and convrot weights, `merge` requantizes the affected
weights with seeded stochastic rounding. This preserves the effect
of updates smaller than one INT8 step on average. See the
[INT8 convrot guide](../guides/int8_convrot.md).
When the weights fill the `--max-vram` budget, `merge` can process a few
weights at a time. Merged weights that have to leave VRAM use temporary RAM,
including with `--params-backend disk`. If the merge cannot fit, increasing the
memory budget or choosing `forward` can help.
`forward` supports more weight formats and can preserve more precision.
It can also increase inference time and memory usage.

## Notes and limitations

Choose LoRA weights trained for the base model. See the
[WebUI-style LoRA syntax](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features#lora).

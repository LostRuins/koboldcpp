# Stable Diffusion 1.x, 2.x, and SDXL

Stable Diffusion 1.x, 2.x, and SDXL support text-to-image and image-to-image
generation from single-file checkpoints.

See [Textual Inversion Embeddings](../embeddings.md) for `--embd-dir` and `<embedding:...>` usage with SD 1.x/2.x/SDXL.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| SD 1.4 checkpoint | [CompVis SD 1.4](https://huggingface.co/CompVis/stable-diffusion-v-1-4-original) | `-m` / `--model` | Choose a matching SD checkpoint |
| SD 1.5 checkpoint | [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | `-m` / `--model` | Choose a matching SD checkpoint |
| SD 2.1 checkpoint | [Stable Diffusion 2.1](https://huggingface.co/Manojb/stable-diffusion-2-1-base) | `-m` / `--model` | Choose a matching SD checkpoint |
| SDXL checkpoint | `sd_xl_base_1.0.safetensors` from [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | `-m` / `--model` | For SDXL examples |
| SDXL VAE | [`sdxl_vae-fp16-fix.safetensors`](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) | `--vae` | Use an override when required by the checkpoint |

## Usage

### Web UI

Follow the [Web UI guide](../../examples/server/README.md#web-ui) to start the
server, then select the recipe matching your weights. Fill the component slots
below and click **Load models**.
Use the files and compatibility requirements in [Model files](#model-files).

| Recipe | Component slots |
| --- | --- |
| SD 1.x (`sd1-checkpoint`) | `model`, `vae`, `tae` |
| SD 2.1 512 (`sd2-512-checkpoint`) | `model`, `vae`, `tae` |
| SD 2.1 768 (`sd2-768-checkpoint`) | `model`, `vae`, `tae` |
| SDXL (`sdxl-checkpoint`) | `model`, `vae`, `tae` |
| SD Turbo (`sd-turbo`) | `model`, `vae`, `tae` |
| SDXL Turbo (`sdxl-turbo`) | `model`, `vae`, `tae` |

Slot IDs correspond to CLI component options: `diffusion_model` uses
`--diffusion-model`, `llm` uses `--llm`, and `model` uses `-m` / `--model`.
Select optional components when required by your checkpoint or task.

### DGL

| Example | Description |
| --- | --- |
| [SD 1.4](../../dgl-templates/sd/sd1-4-txt2img.dgl) | Text-to-image generation. |
| [SD 1.5](../../dgl-templates/sd/sd1-5-txt2img.dgl) | Text-to-image generation. |
| [SDXL](../../dgl-templates/sd/sdxl-txt2img.dgl) | Text-to-image generation. |
| [SD 1.4 image to image](../../dgl-templates/sd/sd1-4-img2img.dgl) | Start from an existing image. |
| [SD 1.5 ControlNet](../../dgl-templates/sd/sd1-5-controlnet.dgl) | Use a pose control image. |
| [SD 1.5 inpainting](../../dgl-templates/sd/sd1-5-inpainting.dgl) | Use an inpainting checkpoint and mask. |
| [NitroSD Realism / NitroFusion](../../dgl-templates/sd/nitrosd-realism-nitrofusion.dgl) | Explicit noise schedule and custom prediction transform. |

#### Run a script

Edit paths, prompts and settings in the script's `var` block, then run from
the repository root. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\sd\sd1-4-txt2img.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/sd/sd1-4-txt2img.dgl
```

Choose another script from the table to run a different task. Add `--check`
to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths
and the server's file-access rules.

### Legacy CLI

CLI examples use the [shared path and shell conventions](README.md#example-conventions).

#### SD 1.4

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe -m ..\models\checkpoints\sd-v1-4.ckpt -p "a lovely cat"
```

**Linux/macOS**

```sh
./bin/sd-cli -m ../models/checkpoints/sd-v1-4.ckpt -p "a lovely cat"
```

#### SD 1.5

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe -m ..\models\checkpoints\v1-5-pruned-emaonly.safetensors -p "a lovely cat"
```

**Linux/macOS**

```sh
./bin/sd-cli -m ../models/checkpoints/v1-5-pruned-emaonly.safetensors -p "a lovely cat"
```

#### SDXL

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -m ..\models\checkpoints\sd_xl_base_1.0.safetensors `
  --vae ..\models\vae\sdxl_vae-fp16-fix.safetensors `
  -p "a lovely cat" `
  -H 1024 `
  -W 1024 `
  -v
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -m ../models/checkpoints/sd_xl_base_1.0.safetensors \
  --vae ../models/vae/sdxl_vae-fp16-fix.safetensors \
  -p "a lovely cat" \
  -H 1024 \
  -W 1024 \
  -v
```

#### img2img example

Use the image generated above as `./output.png`.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -m ..\models\checkpoints\sd-v1-4.ckpt `
  -p "cat with blue eyes" `
  -i .\output.png `
  --strength 0.4 `
  -o .\img2img_output.png
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -m ../models/checkpoints/sd-v1-4.ckpt \
  -p "cat with blue eyes" \
  -i ./output.png \
  --strength 0.4 \
  -o ./img2img_output.png
```

<p align="center">
  <img src="../../assets/img2img_output.png" width="256x">
</p>

#### Precision comparison

Using formats of different precisions will yield results of varying quality.

| f32  | f16  |q8_0  |q5_0  |q5_1  |q4_0  |q4_1  |
| ----  |----  |----  |----  |----  |----  |----  |
| ![](../../assets/f32.png) |![](../../assets/f16.png) |![](../../assets/q8_0.png) |![](../../assets/q5_0.png) |![](../../assets/q5_1.png) |![](../../assets/q4_0.png) |![](../../assets/q4_1.png) |

## Notes and limitations

See [SD3 / SD3.5](sd3.md) for Stable Diffusion 3, and [FLUX.1](flux.md) for FLUX.
The [SD3 model repository](https://huggingface.co/stabilityai/stable-diffusion-3-medium) uses a different component setup.
For distilled and tiny variants, see [distilled SD models](distilled_sd.md).

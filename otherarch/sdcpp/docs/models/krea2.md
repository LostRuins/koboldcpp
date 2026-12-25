# Krea2

Krea2 uses a Krea2 diffusion transformer, the Wan2.1 VAE, and Qwen3-VL 4B as the LLM text encoder.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| Krea2 Raw | [Safetensors](https://huggingface.co/krea/Krea-2-Raw/tree/main)<br>[GGUF](https://huggingface.co/realrebelai/KREA-2_GGUFs/tree/main/BASE) | `--diffusion-model` | Choose matching variant |
| Krea2 Turbo | [Safetensors](https://huggingface.co/krea/Krea-2-Turbo/tree/main)<br>[GGUF](https://huggingface.co/realrebelai/KREA-2_GGUFs/tree/main/TURBO) | `--diffusion-model` | Choose matching variant |
| vae | [Safetensors](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/blob/main/split_files/vae/wan_2.1_vae.safetensors) | `--vae` | Use matching VAE |
| Qwen3-VL 4B | [Safetensors](https://huggingface.co/Comfy-Org/Krea-2/tree/main/text_encoders)<br>[GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/main) | `--llm` | Use matching text encoder |
| Qwen3-VL 4B vision projector | [GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/main) | `--llm_vision` | Required for editing when the text encoder omits vision weights |
| Ostris Style Reference LoRA | [Safetensors](https://huggingface.co/ostris/krea2_turbo_style_reference) | `--lora-model-dir` | Default LoRA for the Turbo Style Reference template |
| Identity Edit v1.1 LoRA | [Safetensors](https://huggingface.co/conradlocke/krea2-identity-edit/blob/main/krea2_identity_edit_v1_1.safetensors) | DGL `lora_paths` | Use `krea2_identity_edit_v1_1.safetensors` with the Turbo Identity Edit template |

## Usage

### Web UI

Follow the [Web UI guide](../../examples/server/README.md#web-ui) to start the
server, then select the recipe matching your weights. Fill the component slots
below and click **Load models**.
Use the files and compatibility requirements in [Model files](#model-files).

| Recipe | Component slots |
| --- | --- |
| Krea 2 Raw (`krea2-raw`) | `diffusion_model`, `llm`, `vae`, `tae` |
| Krea 2 Turbo (`krea2-turbo`) | `diffusion_model`, `llm`, `vae`, `tae` |
| Krea 2 Raw Edit (`krea2-raw-edit`) | `diffusion_model`, `llm`, `llm_vision`, `vae`, `tae` |
| Krea 2 Turbo Edit (`krea2-turbo-edit`) | `diffusion_model`, `llm`, `llm_vision`, `vae`, `tae` |

Slot IDs correspond to CLI component options: `diffusion_model` uses
`--diffusion-model`, `llm` uses `--llm`, and `model` uses `-m` / `--model`.
Select optional components when required by your checkpoint or task.

The Edit recipes require a matching Ostris-compatible community editing LoRA,
selected separately, and reference images. Each reference goes through both
the vision encoder and VAE. Select a vision projector in `llm_vision` when it
is not bundled in the text encoder. The recipe does not load the LoRA
automatically.

### DGL

| Example | Description |
| --- | --- |
| [Text to image](../../dgl-templates/krea2/krea2-raw-txt2img.dgl) | Krea2 Raw. |
| [Turbo text to image](../../dgl-templates/krea2/krea2-turbo-txt2img.dgl) | Krea2 Turbo with INT8 convrot weights, 8 steps without CFG. |
| [Turbo Style Reference](../../dgl-templates/krea2/krea2-turbo-style-reference.dgl) | Generate in the style of one or two reference images with the Ostris Style Reference LoRA. |
| [Turbo Identity Edit](../../dgl-templates/krea2/krea2-turbo-identity-edit.dgl) | Place a person in a new setting with Identity Edit v1.1. Optionally supply a scene image. |

Both reference templates look for LoRAs in `models/loras/krea2/`. Set
`vision_path` to the matching Qwen3-VL projector or an empty string if the
text encoder includes vision weights.

**Turbo Style Reference** uses the same conditioning as CLI `--ref-image`.
Set `reference_paths` to one or two images and describe the desired subject
in `prompt`. The encoder adds the numbered picture labels and sizes each
image for a 384 × 384 pixel budget. The template uses a separate 1024 × 1024
pixel budget for the VAE and keeps reference tokens at timestep zero.

**Turbo Identity Edit** uses the current denoising timestep for the clean
reference tokens. Keep the image markers at the start of `prompt` so Qwen3-VL
sees the images in the same order as the VAE.

| `reference_paths` order | Example `prompt` |
| --- | --- |
| Subject | `<image:subject>Show this person reading on a park bench.` |
| Scene, then subject | `<image:scene><image:subject>Place the person from the second photo in the first scene.` |

`grounding_px` defaults to 768 pixels on the longest side for Qwen3-VL.
The VAE input is center-cropped to the output aspect ratio and resized to
the target resolution. Choose a matching aspect ratio to keep the full
subject in frame.

#### Run a script

Edit paths, prompts and settings in the script's `var` block, then run from
the repository root. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\krea2\krea2-raw-txt2img.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/krea2/krea2-raw-txt2img.dgl
```

Choose another script from the table to run a different task. Add `--check`
to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths
and the server's file-access rules.

### Legacy CLI

CLI examples use the [shared path and shell conventions](README.md#example-conventions).

#### Krea2

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --diffusion-model ..\models\diffusion_models\Krea-2-Raw-Q8_0.gguf `
  --llm ..\models\text_encoders\Qwen3-VL-4B-Instruct-Q4_K_M.gguf `
  --vae ..\models\vae\wan_2.1_vae.safetensors `
  -p "a lovely cat holding a sign says 'krea2.cpp'" `
  --offload-to-cpu `
  -v
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --diffusion-model ../models/diffusion_models/Krea-2-Raw-Q8_0.gguf \
  --llm ../models/text_encoders/Qwen3-VL-4B-Instruct-Q4_K_M.gguf \
  --vae ../models/vae/wan_2.1_vae.safetensors \
  -p "a lovely cat holding a sign says 'krea2.cpp'" \
  --offload-to-cpu \
  -v
```

<img width="256" alt="Krea2 Raw example" src="../../assets/krea2/example.png" />

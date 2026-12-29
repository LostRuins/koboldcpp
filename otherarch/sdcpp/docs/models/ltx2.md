# LTX-2

LTX-2.3 and LTX-2.5 support text-to-video and image-to-video generation.
LTX-2.3 uses Gemma 3 with separate embedding connectors. LTX-2.5 requires its
LTX-specific Gemma 4 encoder with the text projection included and the conv video VAE.

## Model files

### LTX-2.3

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| LTX-2.3 transformer | [Safetensors](https://huggingface.co/Kijai/LTX2.3_comfy/tree/main/diffusion_models)<br>[GGUF](https://huggingface.co/unsloth/LTX-2.3-GGUF/tree/main) | `--diffusion-model` | Required |
| Gemma 3 12B text encoder | [GGUF](https://huggingface.co/unsloth/gemma-3-12b-it-GGUF/tree/main) | `--llm` | Required for 2.3 |
| LTX-2.3 connectors | [Safetensors](https://huggingface.co/unsloth/LTX-2.3-GGUF/tree/main/text_encoders) | `--embeddings-connectors` | Required for 2.3 |
| LTX-2.3 video VAE | [Safetensors](https://huggingface.co/unsloth/LTX-2.3-GGUF/tree/main/vae) | `--vae` | Required for these examples |
| LTX-2.3 audio VAE | [Safetensors](https://huggingface.co/unsloth/LTX-2.3-GGUF/tree/main/vae) | `--audio-vae` | For audio output |
| LTX-2.3 spatial upscaler | [Safetensors](https://huggingface.co/Lightricks/LTX-2.3/resolve/main/ltx-2.3-spatial-upscaler-x2-1.1.safetensors) | `--hires-upscalers-dir` | For latent spatial upscaling |

### LTX-2.5

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| LTX-2.5 transformer | [Safetensors](https://huggingface.co/Lightricks/LTX-2.5/tree/main/diffusion_models)<br>[GGUF](https://huggingface.co/vantagewithai/LTX-2.5-GGUF/tree/main) | `--diffusion-model` | Required |
| LTX Gemma 4 12B with projection | projection bundled in, so no separate `--embeddings-connectors` file is needed. Google's<br>stock Gemma 4 is not a substitute.<br>[Safetensors](https://huggingface.co/Lightricks/LTX-2.5/blob/main/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors) | `--llm` | Required; stock Gemma 4 is incompatible |
| LTX-2.5 conv video VAE | The default `ltx-2.5-video-vae-bf16.safetensors` is a diffusion decoder, which is not<br>implemented here.<br>[Safetensors](https://huggingface.co/Lightricks/LTX-2.5/blob/main/vae/ltx-2.5-video-vae-conv-bf16.safetensors) | `--vae` | Use the conv variant |
| LTX-2.5 audio VAE | [Safetensors](https://huggingface.co/Lightricks/LTX-2.5/blob/main/vae/ltx-2.5-audio-vae-bf16.safetensors) | `--audio-vae` | For audio output |
| LTX-2.5 spatial upscaler | [Safetensors](https://huggingface.co/Lightricks/LTX-2.5/blob/main/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors) | `--hires-upscalers-dir` | For latent spatial upscaling |

### Optional conversion

Run executable conversion examples from the build directory using the
[shared path and shell conventions](README.md#example-conventions).

#### Quantize the LTX-2.5 text encoder

To run the text encoder quantized, convert it once with sd-cli:

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -M convert `
  -m ..\models\text_encoders\gemma4-12b-with-proj-ltx-2.5-bf16.safetensors `
  --type q8_0 `
  -o ..\models\text_encoders\gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -M convert \
  -m ../models/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
  --type q8_0 \
  -o ../models/text_encoders/gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf
```

## Usage

### Web UI

Follow the [Web UI guide](../../examples/server/README.md#web-ui) to start the
server, then select the recipe matching your weights. Fill the component slots
below and click **Load models**.
Use the files and compatibility requirements in [Model files](#model-files).

| Recipe | Component slots |
| --- | --- |
| LTX 2.3 dev (`ltx23-dev`) | `diffusion_model`, `llm`, `embeddings_connectors`, `vae`, `tae`, `audio_vae` |
| LTX 2.3 Distilled 1.1 (`ltx23-distilled`) | `diffusion_model`, `llm`, `embeddings_connectors`, `vae`, `tae`, `audio_vae` |
| LTX 2.5 dev (`ltx25-dev`) | `diffusion_model`, `llm`, `vae`, `tae`, `audio_vae` |

Slot IDs correspond to CLI component options: `diffusion_model` uses
`--diffusion-model`, `llm` uses `--llm`, and `model` uses `-m` / `--model`.
Select optional components when required by your checkpoint or task.

### DGL

| Workflow | LTX-2.3 | LTX-2.5 |
| --- | --- | --- |
| Dev single-stage video | [2.3 Dev](../../dgl-templates/ltx2/ltx-2-3-dev-1-stage.dgl) | [2.5 Dev](../../dgl-templates/ltx2/ltx-2-5-dev-1-stage.dgl) |
| Distilled two-stage video | [2.3 Distilled](../../dgl-templates/ltx2/ltx-2-3-distilled-2-stage.dgl) | [2.5 Distilled](../../dgl-templates/ltx2/ltx-2-5-distilled-2-stage.dgl) |

Dev generates video and audio at the final resolution with a negative prompt
and adjustable CFG. Choose width and height in multiples of 32. Distilled
uses an 8-step draft, a 2× spatial upscaler and a 3-step refinement of both
the video and the draft audio. Set the final width and height in multiples
of 64. The default 1280 × 704 output starts with a 640 × 352 draft.

#### First and last frames

All four templates support text to video, image to video and first/last-frame
conditioning (FLF2V). For text to video, leave `first_frame_paths` and `last_frame_paths` empty.
Supply one image in either list to guide the start or end of the clip, or
set both for a transition between two images. For example, set
`first_frame_paths = ["input/start.png"]` and `last_frame_paths = ["input/end.png"]`.
Each pass encodes the original images at its own resolution. Adjust
`first_frame_strength` and `last_frame_strength` independently from `0` (ignore)
to `1` (full strength). Both strengths default to `0.75` for Dev and `1` for Distilled.

Use `first_frame_mode` to choose how the first image guides generation.
The last image always acts as a guide. A guide steers generation at its
frame position without replacing the generated frame.

| First frame mode | First image only | Both images |
| --- | --- | --- |
| `0` Auto (default) | Replace the first latent frame | Guide both endpoints |
| `1` Replace | Replace the first latent frame | Replace the first latent frame and guide the last |
| `2` Guide | Guide the first frame | Guide both endpoints |

Auto treats an image with zero strength as absent. If the first image is
absent, the mode has no effect.

#### Distilled sampling

Both passes use the same distilled checkpoint and the matching version's
spatial upscaler. No distillation LoRA or negative prompt is required.
The templates follow the [Lightricks sampler selection](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-pipelines/src/ltx_pipelines/distilled.py)
and [sigma schedules](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-pipelines/src/ltx_pipelines/utils/constants.py).

- LTX-2.3 uses `ltx-2.3-22b-distilled-1.1-UD-Q4_K_M.gguf` and Euler.
  Its refinement starts at sigma `0.909375`. The [LTX-2.3 ComfyUI two-stage workflow](https://github.com/Lightricks/ComfyUI-LTXVideo/blob/master/example_workflows/2.3/LTX-2.3_T2V_I2V_Two_Stage_Distilled.json)
  starts refinement at `0.85`.
- LTX-2.5 uses [`ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors`](https://huggingface.co/Lightricks/LTX-2.5/tree/main/diffusion_models)
  and Euler ancestral with separate noise seeds for each pass.

#### Run a script

Edit paths, prompts and settings in the script's `var` block, then run from
the repository root. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\ltx2\ltx-2-3-dev-1-stage.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/ltx2/ltx-2-3-dev-1-stage.dgl
```

Choose another script from the table to run a different task. Add `--check`
to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths
and the server's file-access rules.

To continue a clip from existing frames and sound in a custom script, pack the
video and audio masks in the same layout as the latents. Give all features of
each audio token the same mask value. Pass the clean reference as `base` and
use `denoise_mask` with `mask_input = true` in one `sample` call. Use `0` for
the region to preserve and `1` for the region to generate.

#### Latent upscaling

`load_latent_upscaler` loads the spatial or temporal checkpoint as an
independent resource. Convert the video part of the draft diffusion latent
with `dit_to_vae_latents`, run `upscale_latent`, then convert back
with `vae_to_dit_latents` before the refine pass. The checkpoint
determines the scale and which axis to upscale. Repack the audio in the
script when the refine pass uses both video and audio latents.
See the [Video Hires example](../../dgl-templates/ltx2/ltx-2-3-distilled-2-stage.dgl).
The CLI/C API render the same stages for `--hires`. LTX-2.3 temporal
upscaling also adjusts the output frame count and audio latent duration;
spatial or temporal refinement re-encodes supplied keyframes at the output size.
LTX workflows center-crop supplied keyframes to the target aspect ratio and
apply antialiased Lanczos filtering when shrinking them before encoding.

### Legacy CLI

CLI examples use the [shared path and shell conventions](README.md#example-conventions).

#### LTX-2.3 dev T2V

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -M vid_gen `
  --diffusion-model ..\models\diffusion_models\ltx-2.3-22b-dev-UD-Q4_K_M.gguf `
  --vae ..\models\vae\ltx-2.3-22b-dev_video_vae.safetensors `
  --audio-vae ..\models\vae\ltx-2.3-22b-dev_audio_vae.safetensors `
  --llm ..\models\text_encoders\gemma-3-12b-it-qat-UD-Q4_K_XL.gguf `
  --embeddings-connectors ..\models\text_encoders\ltx-2.3-22b-dev_embeddings_connectors.safetensors `
  -p "a lovely cat" `
  -n "worst quality, low quality, blurry, distorted, artifacts" `
  --cfg-scale 6.0 `
  --sampling-method euler `
  -W 1280 `
  -H 720 `
  --video-frames 33 `
  --fps 24 `
  --offload-to-cpu `
  -v `
  -o t2v.webm
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -M vid_gen \
  --diffusion-model ../models/diffusion_models/ltx-2.3-22b-dev-UD-Q4_K_M.gguf \
  --vae ../models/vae/ltx-2.3-22b-dev_video_vae.safetensors \
  --audio-vae ../models/vae/ltx-2.3-22b-dev_audio_vae.safetensors \
  --llm ../models/text_encoders/gemma-3-12b-it-qat-UD-Q4_K_XL.gguf \
  --embeddings-connectors ../models/text_encoders/ltx-2.3-22b-dev_embeddings_connectors.safetensors \
  -p "a lovely cat" \
  -n "worst quality, low quality, blurry, distorted, artifacts" \
  --cfg-scale 6.0 \
  --sampling-method euler \
  -W 1280 \
  -H 720 \
  --video-frames 33 \
  --fps 24 \
  --offload-to-cpu \
  -v \
  -o t2v.webm
```

<video
  src="../../assets/ltx2/t2v.webm"
  controls
  muted
  style="max-width: 100%; height: auto;"></video>

#### LTX-2.3 dev I2V

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -M vid_gen `
  --diffusion-model ..\models\diffusion_models\ltx-2.3-22b-dev-UD-Q4_K_M.gguf `
  --vae ..\models\vae\ltx-2.3-22b-dev_video_vae.safetensors `
  --audio-vae ..\models\vae\ltx-2.3-22b-dev_audio_vae.safetensors `
  --llm ..\models\text_encoders\gemma-3-12b-it-qat-UD-Q4_K_XL.gguf `
  --embeddings-connectors ..\models\text_encoders\ltx-2.3-22b-dev_embeddings_connectors.safetensors `
  -p "a lovely cat" `
  -i ..\inputs\ernie_image\turbo_example.png `
  --cfg-scale 6.0 `
  --sampling-method euler `
  -W 1280 `
  -H 720 `
  --video-frames 33 `
  --offload-to-cpu `
  -v `
  -o i2v.webm
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -M vid_gen \
  --diffusion-model ../models/diffusion_models/ltx-2.3-22b-dev-UD-Q4_K_M.gguf \
  --vae ../models/vae/ltx-2.3-22b-dev_video_vae.safetensors \
  --audio-vae ../models/vae/ltx-2.3-22b-dev_audio_vae.safetensors \
  --llm ../models/text_encoders/gemma-3-12b-it-qat-UD-Q4_K_XL.gguf \
  --embeddings-connectors ../models/text_encoders/ltx-2.3-22b-dev_embeddings_connectors.safetensors \
  -p "a lovely cat" \
  -i ../inputs/ernie_image/turbo_example.png \
  --cfg-scale 6.0 \
  --sampling-method euler \
  -W 1280 \
  -H 720 \
  --video-frames 33 \
  --offload-to-cpu \
  -v \
  -o i2v.webm
```

<video
  src="../../assets/ltx2/i2v.webm"
  controls
  muted
  style="max-width: 100%; height: auto;"></video>

#### LTX-2.3 dev FLF2V

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -M vid_gen `
  --diffusion-model ..\models\diffusion_models\ltx-2.3-22b-dev-UD-Q4_K_M.gguf `
  --vae ..\models\vae\ltx-2.3-22b-dev_video_vae.safetensors `
  --audio-vae ..\models\vae\ltx-2.3-22b-dev_audio_vae.safetensors `
  --llm ..\models\text_encoders\gemma-3-12b-it-qat-UD-Q4_K_XL.gguf `
  --embeddings-connectors ..\models\text_encoders\ltx-2.3-22b-dev_embeddings_connectors.safetensors `
  -p "glass flower blossom" `
  --init-img ..\inputs\start_image.png `
  --end-img ..\inputs\end_image.png `
  --cfg-scale 6.0 `
  --sampling-method euler `
  -W 1280 `
  -H 720 `
  --video-frames 33 `
  --offload-to-cpu `
  -v `
  -o flf2v.webm
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -M vid_gen \
  --diffusion-model ../models/diffusion_models/ltx-2.3-22b-dev-UD-Q4_K_M.gguf \
  --vae ../models/vae/ltx-2.3-22b-dev_video_vae.safetensors \
  --audio-vae ../models/vae/ltx-2.3-22b-dev_audio_vae.safetensors \
  --llm ../models/text_encoders/gemma-3-12b-it-qat-UD-Q4_K_XL.gguf \
  --embeddings-connectors ../models/text_encoders/ltx-2.3-22b-dev_embeddings_connectors.safetensors \
  -p "glass flower blossom" \
  --init-img ../inputs/start_image.png \
  --end-img ../inputs/end_image.png \
  --cfg-scale 6.0 \
  --sampling-method euler \
  -W 1280 \
  -H 720 \
  --video-frames 33 \
  --offload-to-cpu \
  -v \
  -o flf2v.webm
```

<video
  src="../../assets/ltx2/flf2v.webm"
  controls
  muted
  style="max-width: 100%; height: auto;"></video>

#### LTX-2.3 spatial latent upscale

LTX spatial latent upscale runs a model-backed x2 latent upsampler between the low-resolution video pass and the high-resolution refine pass. `-W` and `-H` are the pre-upscale generation size; the spatial upsampler produces x2 latent dimensions.

Put `ltx-2.3-spatial-upscaler-x2-1.1.safetensors` under the directory passed to `--hires-upscalers-dir`, then use the model name without path or extension in `--hires-upscaler`.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -M vid_gen `
  --diffusion-model ..\models\diffusion_models\ltx-2.3-22b-dev-UD-Q4_K_M.gguf `
  --vae ..\models\vae\ltx-2.3-22b-dev_video_vae.safetensors `
  --audio-vae ..\models\vae\ltx-2.3-22b-dev_audio_vae.safetensors `
  --llm ..\models\text_encoders\gemma-3-12b-it-qat-UD-Q4_K_XL.gguf `
  --embeddings-connectors ..\models\text_encoders\ltx-2.3-22b-dev_embeddings_connectors.safetensors `
  --hires-upscalers-dir ..\models\latent_upscale_models `
  -p "a lovely cat" `
  -i ..\inputs\ernie_image\turbo_example.png `
  --cfg-scale 6.0 `
  --sampling-method euler `
  -W 640 `
  -H 360 `
  --video-frames 33 `
  --hires-upscaler ltx-2.3-spatial-upscaler-x2-1.1 `
  --hires `
  --hires-steps 4 `
  --offload-to-cpu `
  -v `
  -o hires_i2v.webm
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -M vid_gen \
  --diffusion-model ../models/diffusion_models/ltx-2.3-22b-dev-UD-Q4_K_M.gguf \
  --vae ../models/vae/ltx-2.3-22b-dev_video_vae.safetensors \
  --audio-vae ../models/vae/ltx-2.3-22b-dev_audio_vae.safetensors \
  --llm ../models/text_encoders/gemma-3-12b-it-qat-UD-Q4_K_XL.gguf \
  --embeddings-connectors ../models/text_encoders/ltx-2.3-22b-dev_embeddings_connectors.safetensors \
  --hires-upscalers-dir ../models/latent_upscale_models \
  -p "a lovely cat" \
  -i ../inputs/ernie_image/turbo_example.png \
  --cfg-scale 6.0 \
  --sampling-method euler \
  -W 640 \
  -H 360 \
  --video-frames 33 \
  --hires-upscaler ltx-2.3-spatial-upscaler-x2-1.1 \
  --hires \
  --hires-steps 4 \
  --offload-to-cpu \
  -v \
  -o hires_i2v.webm
```

By default, the hires refine pass uses the main sampler and scheduler, then trims the second-pass sigma schedule by `--hires-denoising-strength` (`0.7` by default). To reproduce a ComfyUI-style explicit refine schedule, pass custom hires sigmas:

**Windows (PowerShell) arguments**

```text
--hires-sigmas "0.85,0.725,0.421875,0.0"
```

**Linux/macOS arguments**

```text
--hires-sigmas 0.85,0.725,0.421875,0.0
```

<video
  src="../../assets/ltx2/hires_i2v.webm"
  controls
  muted
  style="max-width: 100%; height: auto;"></video>

#### LTX-2.5 dev T2V

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -M vid_gen `
  --diffusion-model ..\models\diffusion_models\ltx-2.5-22b-dev-transformer-Q8_0.gguf `
  --vae ..\models\vae\ltx-2.5-video-vae-conv-bf16.safetensors `
  --audio-vae ..\models\vae\ltx-2.5-audio-vae-bf16.safetensors `
  --llm ..\models\text_encoders\gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf `
  -p "A wide aerial shot of a red vintage convertible driving along a coastal cliff road at sunset, waves crashing below" `
  -n "worst quality, low quality, blurry, distorted, artifacts" `
  --cfg-scale 3.0 `
  --sampling-method euler `
  -W 1280 `
  -H 720 `
  --video-frames 121 `
  --fps 24 `
  --offload-to-cpu `
  -v `
  -o t2v.webm
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -M vid_gen \
  --diffusion-model ../models/diffusion_models/ltx-2.5-22b-dev-transformer-Q8_0.gguf \
  --vae ../models/vae/ltx-2.5-video-vae-conv-bf16.safetensors \
  --audio-vae ../models/vae/ltx-2.5-audio-vae-bf16.safetensors \
  --llm ../models/text_encoders/gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf \
  -p "A wide aerial shot of a red vintage convertible driving along a coastal cliff road at sunset, waves crashing below" \
  -n "worst quality, low quality, blurry, distorted, artifacts" \
  --cfg-scale 3.0 \
  --sampling-method euler \
  -W 1280 \
  -H 720 \
  --video-frames 121 \
  --fps 24 \
  --offload-to-cpu \
  -v \
  -o t2v.webm
```

#### LTX-2.5 dev I2V

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -M vid_gen `
  --diffusion-model ..\models\diffusion_models\ltx-2.5-22b-dev-transformer-Q8_0.gguf `
  --vae ..\models\vae\ltx-2.5-video-vae-conv-bf16.safetensors `
  --audio-vae ..\models\vae\ltx-2.5-audio-vae-bf16.safetensors `
  --llm ..\models\text_encoders\gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf `
  -p "a lovely cat blinking slowly, gentle camera push in" `
  -i ..\inputs\ernie_image\turbo_example.png `
  --cfg-scale 3.0 `
  --sampling-method euler `
  -W 1280 `
  -H 720 `
  --video-frames 121 `
  --offload-to-cpu `
  -v `
  -o i2v.webm
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -M vid_gen \
  --diffusion-model ../models/diffusion_models/ltx-2.5-22b-dev-transformer-Q8_0.gguf \
  --vae ../models/vae/ltx-2.5-video-vae-conv-bf16.safetensors \
  --audio-vae ../models/vae/ltx-2.5-audio-vae-bf16.safetensors \
  --llm ../models/text_encoders/gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf \
  -p "a lovely cat blinking slowly, gentle camera push in" \
  -i ../inputs/ernie_image/turbo_example.png \
  --cfg-scale 3.0 \
  --sampling-method euler \
  -W 1280 \
  -H 720 \
  --video-frames 121 \
  --offload-to-cpu \
  -v \
  -o i2v.webm
```

#### LTX-2.5 spatial latent upscale

Works like the LTX-2.3 upscaler described above; put
`ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` under `--hires-upscalers-dir` and
pass its name without path or extension to `--hires-upscaler`.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -M vid_gen `
  --diffusion-model ..\models\diffusion_models\ltx-2.5-22b-dev-transformer-Q8_0.gguf `
  --vae ..\models\vae\ltx-2.5-video-vae-conv-bf16.safetensors `
  --audio-vae ..\models\vae\ltx-2.5-audio-vae-bf16.safetensors `
  --llm ..\models\text_encoders\gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf `
  --hires-upscalers-dir ..\models\latent_upscale_models `
  -p "a lovely cat" `
  --cfg-scale 3.0 `
  --sampling-method euler `
  -W 640 `
  -H 360 `
  --video-frames 121 `
  --hires-upscaler ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0 `
  --hires `
  --hires-steps 6 `
  --offload-to-cpu `
  -v `
  -o hires_t2v.webm
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -M vid_gen \
  --diffusion-model ../models/diffusion_models/ltx-2.5-22b-dev-transformer-Q8_0.gguf \
  --vae ../models/vae/ltx-2.5-video-vae-conv-bf16.safetensors \
  --audio-vae ../models/vae/ltx-2.5-audio-vae-bf16.safetensors \
  --llm ../models/text_encoders/gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf \
  --hires-upscalers-dir ../models/latent_upscale_models \
  -p "a lovely cat" \
  --cfg-scale 3.0 \
  --sampling-method euler \
  -W 640 \
  -H 360 \
  --video-frames 121 \
  --hires-upscaler ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0 \
  --hires \
  --hires-steps 6 \
  --offload-to-cpu \
  -v \
  -o hires_t2v.webm
```

## Notes and limitations

For DGL, pass the separate LTX-2.3 connector file to `load_text_encoder` with
`connectors_path`. Set `projection_path` to the diffusion checkpoint when it
contains additional static conditioning weights, including LTX-2.5 connectors.
The CLI/C API and DGL share this text conditioner. Connector computation
runs during prompt encoding. The text encoder caches the final video and audio conditions;
`load_dit` only loads the diffusion network. See the
[LTX DGL example](../../dgl-templates/ltx2/ltx-2-3-dev-1-stage.dgl).

Not implemented:

- The diffusion video decoder (`ltx-2.5-video-vae-bf16.safetensors`). Use the conv VAE.
- The duration head (`--auto-duration`); pass
  `--video-frames` explicitly.

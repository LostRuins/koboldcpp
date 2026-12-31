# TAESD and related tiny autoencoders

Tiny autoencoders provide an alternative to full VAE encoding, decoding, or
previews. Choose the file matching the base model.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| TAESD | [Safetensors weights](https://huggingface.co/madebyollin/taesd/blob/main/diffusion_pytorch_model.safetensors) | `--taesd` / `--tae` | For compatible SD 1.x models |
| TAEHV for Wan 2.1 | [taew2_1.safetensors](https://github.com/madebyollin/taehv/blob/main/safetensors/taew2_1.safetensors) | `--taesd` / `--tae` | Qwen Image, Anima, Wan 2.1, and Wan 2.2 A14B |
| TAEHV for Wan 2.2 5B | [taew2_2.safetensors](https://github.com/madebyollin/taehv/blob/main/safetensors/taew2_2.safetensors) | `--taesd` / `--tae` | Wan 2.2 TI2V 5B only |
| TAEQI2.1 | [taeqi2_1.safetensors](https://huggingface.co/madebyollin/taeqi2_1/blob/main/taeqi2_1.safetensors) | `--taesd` / `--tae` | Qwen Image 2.1, including RGBA |
| TAEF2 | [taef2.safetensors](https://huggingface.co/madebyollin/taef2/blob/main/taef2.safetensors) | `--taesd` / `--tae` | Models using the FLUX.2 VAE (e.g. FLUX.2, FLUX.3) |
| Tiny Klein 3 (fine-tuned TAEF2) | [tiny_klein3_v2.safetensors](https://huggingface.co/Patil/tiny-flux-klien-3-vae/blob/main/tiny_klein3_v2.safetensors) (recommended) or [tiny_klein3_ft.safetensors](https://huggingface.co/Patil/tiny-flux-klien-3-vae/blob/main/tiny_klein3_ft.safetensors) | `--taesd` / `--tae` | Models using the FLUX.2 VAE (e.g. FLUX.2, FLUX.3); decoder fine-tuned for FLUX.3 Klein latents |

### TAEHV (Qwen Image, Anima, and Wan)

[TAEHV](https://github.com/madebyollin/taehv) provides tiny autoencoders for the
model families in the table. Replace `--vae PATH` with `--taesd PATH` using the
matching file. A tiny autoencoder can reduce VAE memory requirements, with a
possible quality tradeoff.

### Qwen Image 2.1 (TAEQI2.1)

[TAEQI2.1](https://github.com/madebyollin/taesd) supports Qwen Image 2.1 RGBA
images. Download the official file directly; conversion is unnecessary. Replace
`--vae PATH` with `--taesd taeqi2_1.safetensors` in the
[Qwen Image 2.1 examples](qwen_image_2.1.md).

### FLUX.2 / FLUX.3 (TAEF2 and tiny Klein 3)

[TAEF2](https://huggingface.co/madebyollin/taef2) is a tiny autoencoder for
the 32-channel FLUX.2 VAE latent space shared by FLUX.2 and FLUX.3 models.
[tiny Klein 3](https://huggingface.co/Patil/tiny-flux-klien-3-vae) fine-tunes
the TAEF2 decoder (the encoder is unchanged) for FLUX.3 Klein latents, at
2.68M parameters versus roughly 84M for the full VAE. Its raw TAESD-format
tensor names are accepted directly; no conversion is needed. Replace
`--vae PATH` with `--taesd ../models/vae/tiny_klein3_v2.safetensors` on
Linux/macOS, or `--taesd ..\models\vae\tiny_klein3_v2.safetensors` on Windows
PowerShell, in the
[FLUX.2 examples](flux2.md) or
[FLUX.3 examples](flux3.md). Any model that uses the FLUX.2 VAE latent space
can load these files; model loading and synthetic CPU encode/decode
round-trips have been checked, but generation quality was not evaluated. In
DGL, pass the diffusion model's family (for example `flux2_klein` or
`flux3_klein`):

```dgl
vae = load_tae("models/vae/tiny_klein3_v2.safetensors", family = "flux2_klein")
```

A tiny autoencoder can reduce VAE memory requirements and decode much
faster, with a possible quality tradeoff.

### Download commands

Save the files under the repository's `models/vae/` directory. From the build
directory, create it if needed:

**Windows (PowerShell)**

```powershell
New-Item -ItemType Directory -Force ..\models\vae | Out-Null
```

**Linux/macOS**

```sh
mkdir -p ../models/vae
```

**Windows (PowerShell)**

```powershell
curl.exe -L -o ..\models\vae\diffusion_pytorch_model.safetensors https://huggingface.co/madebyollin/taesd/resolve/main/diffusion_pytorch_model.safetensors
```

**Linux/macOS**

```sh
curl -L -o ../models/vae/diffusion_pytorch_model.safetensors https://huggingface.co/madebyollin/taesd/resolve/main/diffusion_pytorch_model.safetensors
```

**Windows (PowerShell)**

```powershell
curl.exe -L -o ..\models\vae\taew2_1.safetensors https://github.com/madebyollin/taehv/raw/refs/heads/main/safetensors/taew2_1.safetensors
```

**Linux/macOS**

```sh
curl -L -o ../models/vae/taew2_1.safetensors https://github.com/madebyollin/taehv/raw/refs/heads/main/safetensors/taew2_1.safetensors
```

**Windows (PowerShell)**

```powershell
curl.exe -L -o ..\models\vae\taew2_2.safetensors https://github.com/madebyollin/taehv/raw/refs/heads/main/safetensors/taew2_2.safetensors
```

**Linux/macOS**

```sh
curl -L -o ../models/vae/taew2_2.safetensors https://github.com/madebyollin/taehv/raw/refs/heads/main/safetensors/taew2_2.safetensors
```

**Windows (PowerShell)**

```powershell
curl.exe -L -o ..\models\vae\taeqi2_1.safetensors https://huggingface.co/madebyollin/taeqi2_1/resolve/main/taeqi2_1.safetensors
```

**Linux/macOS**

```sh
curl -L -o ../models/vae/taeqi2_1.safetensors https://huggingface.co/madebyollin/taeqi2_1/resolve/main/taeqi2_1.safetensors
```

**Windows (PowerShell)**

```powershell
curl.exe -L -o ..\models\vae\taef2.safetensors https://huggingface.co/madebyollin/taef2/resolve/main/taef2.safetensors
```

**Linux/macOS**

```sh
curl -L -o ../models/vae/taef2.safetensors https://huggingface.co/madebyollin/taef2/resolve/main/taef2.safetensors
```

**Windows (PowerShell)**

```powershell
curl.exe -L -o ..\models\vae\tiny_klein3_v2.safetensors https://huggingface.co/Patil/tiny-flux-klien-3-vae/resolve/main/tiny_klein3_v2.safetensors
```

**Linux/macOS**

```sh
curl -L -o ../models/vae/tiny_klein3_v2.safetensors https://huggingface.co/Patil/tiny-flux-klien-3-vae/resolve/main/tiny_klein3_v2.safetensors
```

## Usage

### Web UI

Use a compatible base model recipe that offers the `tae` slot, and select the
tiny autoencoder matching that model. See [Web UI guide](../../examples/server/README.md#web-ui).

### DGL

Load the tiny autoencoder with `load_tae` in place of `load_vae`. To show
intermediate images while sampling, pass it to `preview` as the `observer` of
`sample`. For example, in
[SD 1.5 text to image](../../dgl-templates/sd/sd1-5-txt2img.dgl):

```dgl
vae = load_tae("models/vae/diffusion_pytorch_model.safetensors", family = "sd1")
latent = sample(start, sigmas, predict = guided, method = method, rng = rng, observer = preview(decoder = vae))
```

Running the script with `sd-cli -M dgl` writes the final PNG. Add
`--preview on` for intermediate images. Applications can receive them by
registering a DGL progress callback with preview mode `"tae"`.
See [progress and previews](../dgl.md#progress-preview-and-cancellation).

After editing the script, run it from the repository root:

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\sd\sd1-5-txt2img.dgl --preview on
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/sd/sd1-5-txt2img.dgl --preview on
```

### Legacy CLI

CLI examples use the [shared path and shell conventions](README.md#example-conventions).

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -m ..\models\checkpoints\v1-5-pruned-emaonly.safetensors `
  --taesd ..\models\vae\diffusion_pytorch_model.safetensors `
  -p "a lovely cat"
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -m ../models/checkpoints/v1-5-pruned-emaonly.safetensors \
  --taesd ../models/vae/diffusion_pytorch_model.safetensors \
  -p "a lovely cat"
```

## Options

For previews only, keep the full `--vae PATH` and add
`--taesd PATH --taesd-preview-only --preview tae`.

`sd-server` accepts `--taesd` and `--taesd-preview-only` at startup; choose the
preview method in each request. For device placement and convolution settings,
see [backend selection](../guides/backend.md).

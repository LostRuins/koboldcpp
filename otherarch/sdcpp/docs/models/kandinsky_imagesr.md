# Kandinsky ImageSR 2.0

Kandinsky ImageSR upscales an RGB image by 2× or 4× through DGL. Both scales use the same transformer and FLUX VAE.

## Model files

| Component | Weights and downloads | DGL parameter | Requirement |
| --- | --- | --- | --- |
| Kandinsky ImageSR transformer | [transformer/diffusion_pytorch_model.safetensors](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/8c24b59ae1c5a1e7f7f211cbc184e2a3aa6ebd50/transformer/diffusion_pytorch_model.safetensors) | `dit_path` passed to `load_dit` | Baked transformer, shared by both scales |
| FLUX VAE | [vae/diffusion_pytorch_model.safetensors](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/8c24b59ae1c5a1e7f7f211cbc184e2a3aa6ebd50/vae/diffusion_pytorch_model.safetensors) | `vae_path` passed to `load_vae` | Matching FLUX VAE |

The files share a name. Keep them in separate `transformer/` and `vae/` directories.

## Usage

### DGL

| Example | Description |
| --- | --- |
| [Upscale an image](../../dgl-templates/kandinsky_imagesr/upscale.dgl) | Set `upscale_4x = false` for 2× (default) or `true` for 4×. |

Set the model paths, `input_path` and `output_path` in the script's `var` block. Run from the repository root. Relative paths resolve from that directory.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\kandinsky_imagesr\upscale.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/kandinsky_imagesr/upscale.dgl
```

The script enlarges each source tile to 1024×1024, takes the VAE posterior mode and applies one Euler step at the checkpoint's calibrated timestep (0.15 for 2× or 0.244 for 4×). It blends overlapping tiles and crops edge padding to give exactly the requested output dimensions. The full-resolution RGB accumulator must fit the DGL limit of 1 GiB per tensor.

# Kandinsky ImageSR 2.0

Kandinsky ImageSR 2.0 and Flash enhance RGB images at their original resolution (1×) or upscale them by 2× or 4×. Both variants support creativity levels 0–8 and share the FLUX.1-schnell VAE.

## Model files

| Component | Weights and downloads | DGL parameter | Requirement |
| --- | --- | --- | --- |
| ImageSR 4B transformer | [Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot/resolve/5e70a96166b13154cad9f773d1fc3d66a27f3946/Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors) or [BF16](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/8c24b59ae1c5a1e7f7f211cbc184e2a3aa6ebd50/transformer/diffusion_pytorch_model.safetensors) | `dit_path` passed to `load_dit` | Use with `upscale.dgl`. |
| ImageSR Flash 2B transformer | [Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot/resolve/b20680de1a5f756a0fa0c4f25683c656460263e2/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors) | `dit_path` passed to `load_dit` | Use with `flash-upscale.dgl`. |
| FLUX.1 VAE | [ae.safetensors](https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/ae.safetensors) or [Kandinsky's bundled VAE](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/8c24b59ae1c5a1e7f7f211cbc184e2a3aa6ebd50/vae/diffusion_pytorch_model.safetensors) | `vae_path` passed to `load_vae` | Reuse your existing FLUX.1 VAE or download either file. |

Append [`--autodl on`](../../examples/cli/README.md#automatic-dgl-model-downloads) to download the template's default [INT8 ConvRot](../guides/int8_convrot.md) transformer and VAE if missing. Both templates use the same [public mirror of FLUX.1-schnell's VAE](https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/6fc90a3b1b653e935a0d175e260736de25b84df5/split_files/vae/ae.safetensors).

For manual setup, place the selected INT8 transformer in `models/diffusion_models/` with its original filename. If you use custom paths or BF16 weights, edit the paths in the template and omit `--autodl on` to avoid downloading the defaults.

The default VAE path is `models/vae/ae.sft`, the same as in the [FLUX.1 templates](flux.md#dgl).
If you kept the original filename, set `vae_path` to `models/vae/ae.safetensors`.
For the bundled VAE, use `models/Kandinsky-ImageSR-2.0/vae/diffusion_pytorch_model.safetensors`.

## Usage

### DGL

| Example | Description |
| --- | --- |
| [ImageSR 4B](../../dgl-templates/kandinsky_imagesr/upscale.dgl) | Processes overlapping 1024×1024 output tiles independently and blends them. |
| [ImageSR Flash 2B](../../dgl-templates/kandinsky_imagesr/flash-upscale.dgl) | Tiles the VAE, runs local attention on a shared latent, and restores low-frequency color from the input. |

Run either command from the repository root. Both templates default to the [Ernie Image Turbo example](../../assets/ernie_image/turbo_example.png) at 2× with creativity 4. Set `input_path` in the script's `var` block to use your own image.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\kandinsky_imagesr\upscale.dgl
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\kandinsky_imagesr\flash-upscale.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/kandinsky_imagesr/upscale.dgl
./build/bin/sd-cli -M dgl --script dgl-templates/kandinsky_imagesr/flash-upscale.dgl
```

## Options

| DGL variable | Default | Values |
| --- | --- | --- |
| `upscale_factor` | `2` | `1` keeps the input dimensions. `2` or `4` multiplies both width and height. |
| `creativity` | `4` | Integer from `0` to `8`. Lower values preserve fine details such as text. Higher values allow more changes to textures and details. |

For example, append `--dgl-arg upscale_factor=1 --dgl-arg creativity=2` to enhance an image at its original size. The 4B template also accepts the legacy `upscale_4x=true` override.

## Notes and limitations

Both templates use one Euler step with the [official creativity presets](https://github.com/kandinskylab/kandinsky-image-sr/blob/main/src/kandinsky_image_sr/pipeline.py). At level 4, the timestep is 0.05 for 1×, 0.15 for 2× and 0.244 for 4×.

Flash pads each output dimension to a multiple of 16 and at least 496 pixels, then crops back to the requested size. Its transformer memory usage grows with the full output area. If a large image exceeds available memory, try the 4B template with the 4B transformer. Both templates are subject to the DGL limit of 1 GiB per tensor.

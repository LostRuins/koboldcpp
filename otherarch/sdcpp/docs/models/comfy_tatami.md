# Comfy Tatami

[Comfy Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami) estimates PBR
material maps (base color, roughness, ambient occlusion, height and normal) from
one top-down texture. It is a set of five LoRAs for Qwen Image Edit 2509, based
on [Marigold V2](https://huggingface.co/huawei-bayerlab/marigold-v2-0).

**Currently supported only through DGL.**

## Model files

| Component | Weights and downloads | DGL usage | Requirement |
| --- | --- | --- | --- |
| Qwen Image Edit 2509 | [GGUF](https://huggingface.co/QuantStack/Qwen-Image-Edit-2509-GGUF/tree/main)<br>[Safetensors](https://huggingface.co/Comfy-Org/Comfy-Tatami/tree/main/diffusion_models) | `load_dit` | Required |
| LoRAs | [One per map](https://huggingface.co/Comfy-Org/Comfy-Tatami/tree/main/loras) | `load_lora` | Required |
| VAEs | [Albedo, depth and normals](https://huggingface.co/Comfy-Org/Comfy-Tatami/tree/main/vae) | `load_vae` | Use the VAE of each map below; the ordinary Qwen Image VAE does not match |
| Conditioning | [Albedo, depth and normals](https://huggingface.co/Comfy-Org/Comfy-Tatami/tree/main/embeddings) | `tensor::load` | Required; replaces the text encoder |

| Map | LoRA | VAE | Conditioning |
| --- | --- | --- | --- |
| Base color | `comfy_tatami_basecolor` | `marigold_v2_albedo_vae` | `marigold_v2_albedo_conditioning` |
| Roughness | `comfy_tatami_roughness` | `marigold_v2_albedo_vae` | `marigold_v2_albedo_conditioning` |
| Ambient occlusion | `comfy_tatami_ao` | `marigold_v2_depth_log_stage2_vae` | `marigold_v2_depth_conditioning` |
| Height | `comfy_tatami_height` | `marigold_v2_depth_log_stage2_vae` | `marigold_v2_depth_conditioning` |
| Normal | `comfy_tatami_normal` | `marigold_v2_normals_vae` | `marigold_v2_normals_conditioning` |

## Usage

### DGL

| Example | Description |
| --- | --- |
| [Estimate PBR maps](../../dgl-templates/comfy_tatami/comfy-tatami-pbr-maps.dgl) | Write all five maps for one texture. |

#### Run a script

Edit paths and settings in the script's `var` block, then run from
the repository root. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\comfy_tatami\comfy-tatami-pbr-maps.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/comfy_tatami/comfy-tatami-pbr-maps.dgl
```

Add `--check` to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths
and the server's file-access rules.

## Options

- `wrap` surrounds the texture with that many pixels from its opposite edges and
  crops them from the result, so the maps of a tileable texture tile too. Use a
  multiple of 16 that is smaller than the texture.

## Notes and limitations

- Use a flat, top-down texture whose width and height are multiples of 16.
  Comfy Tatami was trained on 1024×1024 crops.
- Normal maps are OpenGL style (green points up). Invert the green channel for
  engines that expect DirectX normals, such as Unreal Engine.
- Height is relative: it is stretched to the full range of each texture, so a
  nearly flat surface also gets strong relief. The PNG has 8 bits per channel;
  `height_npy_path` keeps the same values as 32-bit floats.
- The base color is converted to sRGB. The other maps are linear data.
- Height can still show a small step at the tile border.
- On CUDA, a 1024×1024 texture used about 16 GiB of VRAM with the Q4_K_M weights.
  `--max-vram` lowers this with little effect on speed; `--max-vram 6` used
  about 7.5 GiB.

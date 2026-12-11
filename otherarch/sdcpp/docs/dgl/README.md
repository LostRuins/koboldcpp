# DGL examples

Choose a runnable script for [image generation and editing](#image-generation-and-editing),
[video and audio generation](#video-and-audio-generation), or
[adapters, refinement and upscaling](#adapters-refinement-and-upscaling).
Each model name links to its guide for weights and setup.

## Run an example

Run from the repository root. The examples read weights from `models/`, use
`input/` for local media, and write to `output/`. Each run writes a new
numbered file named after the example, such as
`output/sd1-5-txt2img_00000.png`, and logs the saved path. Edit the script's
`var` block to match your files and settings.

**Windows (PowerShell, Visual Studio Release)**

```powershell
New-Item -ItemType Directory -Force output | Out-Null
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\sd\sd1-5-txt2img.dgl --check
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\sd\sd1-5-txt2img.dgl
```

**Linux/macOS**

```sh
mkdir -p output
./build/bin/sd-cli -M dgl --script dgl-templates/sd/sd1-5-txt2img.dgl --check
./build/bin/sd-cli -M dgl --script dgl-templates/sd/sd1-5-txt2img.dgl
```

`--check` validates the script without loading weights. The final command runs
it and writes to the output path in the script. Set context options such as
`--max-vram` and `--auto-fit` on the command line. For the Web UI, start the
server from the repository root and choose a script under **DGL → Templates**.
See the [server guide](../../examples/server/README.md#dgl-editor).

For a large video input, set `max_frames` on `video::load` to limit how many
frames it decodes. See [video input formats and limits](../dgl.md#reading-video)
and [NumPy tensor files](../dgl.md#tensor-files).

## Model examples

### Image generation and editing

| Model guide | Scripts |
| --- | --- |
| [Anima](../models/anima.md) | [Anima Preview text to image](../../dgl-templates/anima/anima-preview-txt2img.dgl) |
| [Boogu Image](../models/boogu_image.md) | [Text to image](../../dgl-templates/boogu_image/boogu-image-base-txt2img.dgl) · [Image editing](../../dgl-templates/boogu_image/boogu-image-edit.dgl) |
| [Chroma](../models/chroma.md) | [Unlocked v40 text to image](../../dgl-templates/chroma/chroma-unlocked-v40-txt2img.dgl) |
| [Chroma1-Radiance](../models/chroma_radiance.md) | [Text to image](../../dgl-templates/chroma_radiance/chroma1-radiance-v0-4-txt2img.dgl) |
| [Distilled Stable Diffusion models](../models/distilled_sd.md) | [SSD1B](../../dgl-templates/distilled_sd/ssd1b-txt2img.dgl) · [SDXS-512-DreamShaper](../../dgl-templates/distilled_sd/sdxs-512-dreamshaper-txt2img.dgl) |
| [ERNIE-Image](../models/ernie_image.md) | [ERNIE-Image Turbo](../../dgl-templates/ernie_image/ernie-image-turbo-txt2img.dgl) · [ERNIE-Image](../../dgl-templates/ernie_image/ernie-image-txt2img.dgl) |
| [Fibo 2.0](../models/fibo2.md) | [Dev: text to image](../../dgl-templates/fibo2/fibo2-dev-txt2img.dgl) · [Dev: image editing](../../dgl-templates/fibo2/fibo2-dev-edit.dgl) · [Edit Turbo](../../dgl-templates/fibo2/fibo2-edit-turbo.dgl) |
| [FLUX.1](../models/flux.md) | [FLUX.1 dev](../../dgl-templates/flux/flux1-dev-txt2img.dgl) · [FLUX.1 schnell](../../dgl-templates/flux/flux1-schnell-txt2img.dgl) · [FLUX.1 dev with LoRA](../../dgl-templates/flux/flux1-dev-lora.dgl) |
| [FLUX.2 dev](../models/flux2.md) | [Image editing](../../dgl-templates/flux2/flux2-dev-edit.dgl) |
| [FLUX.2 Klein 4B](../models/flux2.md) | [Text to image](../../dgl-templates/flux2/flux2-klein-4b-txt2img.dgl) · [Image editing](../../dgl-templates/flux2/flux2-klein-4b-edit.dgl) · [Base text to image](../../dgl-templates/flux2/flux2-klein-base-4b-txt2img.dgl) |
| [FLUX.2 Klein 9B](../models/flux2.md) | [Text to image](../../dgl-templates/flux2/flux2-klein-9b-txt2img.dgl) · [Image editing](../../dgl-templates/flux2/flux2-klein-9b-edit.dgl) · [Base text to image](../../dgl-templates/flux2/flux2-klein-base-9b-txt2img.dgl) |
| [FLUX.3 Image](../models/flux3.md) | [Klein: text to image](../../dgl-templates/flux3/flux3-image-klein-txt2img.dgl) · [Klein: image editing](../../dgl-templates/flux3/flux3-image-klein-edit.dgl) · [Klein Base: text to image](../../dgl-templates/flux3/flux3-image-klein-base-txt2img.dgl) |
| [HiDream-O1-Image](../models/hidream_o1_image.md) | [Text to image](../../dgl-templates/hidream_o1_image/hidream-o1-image-dev-txt2img.dgl) |
| [Ideogram 4 and 4.6](../models/ideogram4.md) | [4 text to image](../../dgl-templates/ideogram4/ideogram4-txt2img.dgl), [4.6 text to image](../../dgl-templates/ideogram4/ideogram4-6-txt2img.dgl), [4.6 reference editing](../../dgl-templates/ideogram4/ideogram4-6-edit.dgl) |
| [Iris-3B](../models/iris.md) | [Text to image](../../dgl-templates/iris/iris-3b-txt2img.dgl) |
| [FLUX.1 Kontext](../models/kontext.md) | [Edit with FLUX.1 Kontext dev](../../dgl-templates/kontext/flux1-kontext-dev-edit.dgl) |
| [Krea2](../models/krea2.md) | [Raw text to image](../../dgl-templates/krea2/krea2-raw-txt2img.dgl) |
| [Lens](../models/lens.md) | [Lens](../../dgl-templates/lens/lens-txt2img.dgl) · [Lens Turbo](../../dgl-templates/lens/lens-turbo-txt2img.dgl) |
| [LLaDA-Image](../models/llada_image.md) | [Text to image](../../dgl-templates/llada_image/llada-image-turbo-txt2img.dgl) · [Image editing](../../dgl-templates/llada_image/llada-image-turbo-edit.dgl) |
| [LongCat Image](../models/longcat_image.md) | [Text to image](../../dgl-templates/longcat_image/longcat-image-txt2img.dgl) |
| [Mage-Flow](../models/mage_flow.md) | [Text to image](../../dgl-templates/mage_flow/mage-flow-turbo-txt2img.dgl) · [Image editing](../../dgl-templates/mage_flow/mage-flow-edit.dgl) |
| [Ming-Image](../models/ming_image.md) | [0.1 Design text to image](../../dgl-templates/ming_image/ming-image-0-1-design-txt2img.dgl) |
| [MiniMax-H3-Image](../models/minimax_h3_image.md) | [Text to image](../../dgl-templates/minimax_h3_image/minimax-h3-image-txt2img.dgl) · [Image editing](../../dgl-templates/minimax_h3_image/minimax-h3-image-edit.dgl) |
| [MiniT2I](../models/minit2i.md) | [CUDA](../../dgl-templates/minit2i/minit2i-cuda-txt2img.dgl) · [Metal](../../dgl-templates/minit2i/minit2i-metal-txt2img.dgl) (`--threads 8`) |
| [MOSS-Image](../models/moss_image.md) | [Base: text to image](../../dgl-templates/moss_image/moss-image-base-txt2img.dgl) · [SFT: text to image](../../dgl-templates/moss_image/moss-image-sft-txt2img.dgl) · [Inline images](../../dgl-templates/moss_image/moss-image-sft-inline-images.dgl) · [Image editing (HQ)](../../dgl-templates/moss_image/moss-image-edit.dgl) · [Image editing (chinoll)](../../dgl-templates/moss_image/moss-image-edit-chinoll.dgl) |
| [Nucleus-Image](../models/nucleus_image.md) | [Text to image](../../dgl-templates/nucleus_image/nucleus-image-txt2img.dgl) |
| [Ovis-Image](../models/ovis_image.md) | [Text to image](../../dgl-templates/ovis_image/ovis-image-txt2img.dgl) |
| [P-H3-Image](../models/p_h3_image.md) | [Text to image](../../dgl-templates/p_h3_image/p-h3-image-txt2img.dgl) · [Image editing](../../dgl-templates/p_h3_image/p-h3-image-edit.dgl) |
| [PiD](../models/pid.md) | [512 to 2048 pixels](../../dgl-templates/pid/pid-flux1-512-to-2048-txt2img.dgl) |
| [PixArt](../models/pixart.md) | [Sigma XL2 at 1024 pixels](../../dgl-templates/pixart/pixart-sigma-xl2-1024-ms-txt2img.dgl) |
| [Qwen Image](../models/qwen_image.md) | [Text to image](../../dgl-templates/qwen_image/qwen-image-txt2img.dgl) |
| [Qwen Image 2.1](../models/qwen_image_2.1.md) | [Text to image](../../dgl-templates/qwen_image_2.1/qwen-image-2-1-txt2img.dgl) · [Image editing](../../dgl-templates/qwen_image_2.1/qwen-image-2-1-edit.dgl) |
| [Qwen Image Edit](../models/qwen_image_edit.md) | [Qwen Image Edit](../../dgl-templates/qwen_image_edit/qwen-image-edit.dgl) · [Qwen Image Edit 2509](../../dgl-templates/qwen_image_edit/qwen-image-edit-2509.dgl) · [Qwen Image Edit 2511](../../dgl-templates/qwen_image_edit/qwen-image-edit-2511.dgl) |
| [Stable Diffusion – generation](../models/sd.md) | [SD 1.4](../../dgl-templates/sd/sd1-4-txt2img.dgl) · [SD 1.5](../../dgl-templates/sd/sd1-5-txt2img.dgl) · [SDXL](../../dgl-templates/sd/sdxl-txt2img.dgl) · [NitroFusion](../../dgl-templates/sd/nitrosd-realism-nitrofusion.dgl) |
| [Stable Diffusion – image conditioning](../models/sd.md) | [SD 1.4 image to image](../../dgl-templates/sd/sd1-4-img2img.dgl) · [SD 1.5 ControlNet](../../dgl-templates/sd/sd1-5-controlnet.dgl) · [SD 1.5 inpainting](../../dgl-templates/sd/sd1-5-inpainting.dgl) |
| [Stable Diffusion 3](../models/sd3.md) | [SD 3.5 Large text to image](../../dgl-templates/sd3/sd3-5-large-txt2img.dgl) |
| [SeFi-Image](../models/sefi_image.md) | [1B Turbo](../../dgl-templates/sefi_image/sefi-1b-turbo-txt2img.dgl) · [1B Base](../../dgl-templates/sefi_image/sefi-1b-base-txt2img.dgl) · [5B Turbo](../../dgl-templates/sefi_image/sefi-5b-turbo-txt2img.dgl) (`--max-vram 8`) · [5B RL](../../dgl-templates/sefi_image/sefi-image-5b-rl.dgl) |
| [SenseNova U1.5](../models/sensenova_u1.md) | [Text to image on CUDA](../../dgl-templates/sensenova_u1/sensenova-u1-cuda-txt2img.dgl) |
| [Z-Image](../models/z_image.md) | [Turbo: text to image](../../dgl-templates/z_image/z-image-turbo-txt2img.dgl) · [Base: text to image](../../dgl-templates/z_image/z-image-base-txt2img.dgl) · [Turbo with ControlNet](../../dgl-templates/z_image/z-image-turbo-controlnet.dgl) |
| [Z-Image L2P](../models/z_image_l2p.md) | [Text to image](../../dgl-templates/z_image_l2p/z-image-l2p-txt2img.dgl) |

### Video and audio generation

| Model guide | Scripts |
| --- | --- |
| [AnimateDiff – text to video](../models/animatediff.md) | [Text to video with CPU offload](../../dgl-templates/animatediff/animatediff-realisticvision-v6-txt2video-cpu-offload.dgl) · [Text to video, 16 frames](../../dgl-templates/animatediff/animatediff-realisticvision-v6-txt2video-16-frames.dgl) · [Text to video with a VRAM budget](../../dgl-templates/animatediff/animatediff-realisticvision-v6-txt2video-vram-budget.dgl) (`--max-vram 2.0`) · [Domain Adapter LoRA](../../dgl-templates/animatediff/animatediff-realisticvision-v6-domain-lora.dgl) |
| [AnimateDiff – image to video](../models/animatediff.md) | [Generate the initial image](../../dgl-templates/animatediff/realisticvision-v6-txt2img.dgl) · [Image to video](../../dgl-templates/animatediff/animatediff-realisticvision-v6-img2video.dgl) |
| [FastWan 2.2 TI2V 5B sampling preset](../models/wan.md#fastwan22-ti2v-5b-three-step-preset) | [Text to video](../../dgl-templates/wan/wan2-2-ti2v-5b-fastwan-txt2video.dgl) · [Image to video](../../dgl-templates/wan/wan2-2-ti2v-5b-fastwan-img2video.dgl) |
| [HunyuanVideo 1.5](../models/hunyuan_video.md) | [720p text to video](../../dgl-templates/hunyuan_video/hunyuanvideo1-5-720p-txt2video.dgl) |
| [LingBot-Video](../models/lingbot_video.md) | [Dens 1.3B text to video](../../dgl-templates/lingbot_video/lingbot-video-dens-1-3b-txt2video.dgl) |
| [LTX-2.3](../models/ltx2.md) | [2.3 text to video](../../dgl-templates/ltx2/ltx-2-3-dev-txt2video.dgl) · [2.3 image to video](../../dgl-templates/ltx2/ltx-2-3-dev-img2video.dgl) · [2.3 first/last frames](../../dgl-templates/ltx2/ltx-2-3-dev-first-last-frame.dgl) · [2.3 spatial latent upscale](../../dgl-templates/ltx2/ltx-2-3-spatial-upscale.dgl) |
| [LTX-2.5](../models/ltx2.md) | [2.5 text to video](../../dgl-templates/ltx2/ltx-2-5-dev-txt2video.dgl) · [2.5 image to video](../../dgl-templates/ltx2/ltx-2-5-dev-img2video.dgl) · [2.5 spatial latent upscale](../../dgl-templates/ltx2/ltx-2-5-spatial-upscale.dgl) |
| [MiniMax-H3](../models/minimax_h3.md) | [Text to audio/video](../../dgl-templates/minimax_h3/minimax-h3-text-to-av.dgl) · [pi-H3 four-step text to audio/video](../../dgl-templates/minimax_h3/pi-h3-text-to-av.dgl) · [First/last-frame conditioning](../../dgl-templates/minimax_h3/minimax-h3-first-last-frame.dgl) · [Reference to audio/video](../../dgl-templates/minimax_h3/minimax-h3-reference-to-av.dgl) · [Reference with frame-indexed guides](../../dgl-templates/minimax_h3/minimax-h3-reference-guides.dgl) · [Interpolated latent hires](../../dgl-templates/minimax_h3/minimax-h3-latent-hires.dgl) · [Learned latent hires](../../dgl-templates/minimax_h3/minimax-h3-learned-hires.dgl) · [Audio/video continuation](../../dgl-templates/minimax_h3/minimax-h3-av-continuation.dgl) |
| [Wan 2.1](../models/wan.md) | [Text to video, 1.3B](../../dgl-templates/wan/wan2-1-t2v-1-3b.dgl) · [Text to video, 14B](../../dgl-templates/wan/wan2-1-t2v-14b.dgl) · [Image to video, 14B](../../dgl-templates/wan/wan2-1-i2v-14b.dgl) · [First/last frames, 14B](../../dgl-templates/wan/wan2-1-first-last-frame-14b.dgl) |
| [Wan 2.1 VACE 1.3B](../models/wan.md) | [Text to video](../../dgl-templates/wan/wan2-1-vace-1-3b-txt2video.dgl) · [Reference to video](../../dgl-templates/wan/wan2-1-vace-1-3b-ref2video.dgl) · [Video to video](../../dgl-templates/wan/wan2-1-vace-1-3b-video2video.dgl) |
| [Wan 2.1 VACE 14B](../models/wan.md) | [Text to video](../../dgl-templates/wan/wan2-1-vace-14b-txt2video.dgl) · [Reference to video](../../dgl-templates/wan/wan2-1-vace-14b-ref2video.dgl) · [Video to video](../../dgl-templates/wan/wan2-1-vace-14b-video2video.dgl) |
| [Wan 2.2 A14B](../models/wan.md) | [Text to video](../../dgl-templates/wan/wan2-2-t2v-a14b.dgl) · [Image to video](../../dgl-templates/wan/wan2-2-i2v-a14b.dgl) · [Single image](../../dgl-templates/wan/wan2-2-t2v-a14b-image.dgl) · [Text to video with LoRA](../../dgl-templates/wan/wan2-2-t2v-a14b-lora.dgl) · [First/last frames](../../dgl-templates/wan/wan2-2-first-last-frame-a14b.dgl) |
| [Wan 2.2 TI2V 5B](../models/wan.md) | [Text to video](../../dgl-templates/wan/wan2-2-ti2v-5b-txt2video.dgl) · [Image to video](../../dgl-templates/wan/wan2-2-ti2v-5b-img2video.dgl) |
| [Wan 2.2 S2V](../models/wan.md) | [Speech to video, 14B](../../dgl-templates/wan/wan2-2-s2v-14b.dgl) |
| [Wan 2.2 VACE Fun A14B](../models/wan.md) | [Reference to video](../../dgl-templates/wan/wan2-2-vace-fun-a14b-ref2video.dgl) |

### Adapters, refinement and upscaling

| Model guide | Scripts |
| --- | --- |
| [ADetailer](../models/adetailer.md) | [Refine an existing image](../../dgl-templates/adetailer/adetailer-existing-image.dgl) · [Generate and refine](../../dgl-templates/adetailer/adetailer-generated-image.dgl) |
| [ESRGAN and MoSR](../models/esrgan.md) | [Generate and upscale](../../dgl-templates/esrgan/sd1-5-txt2img-esrgan.dgl) · [Upscale an image](../../dgl-templates/esrgan/realesrgan-x4plus-anime-6b-upscale.dgl) |
| [IP-Adapter](../models/ip_adapter.md) | [SD 1.5 Classic](../../dgl-templates/ip_adapter/ip-adapter-sd1-5.dgl) · [SDXL Classic](../../dgl-templates/ip_adapter/ip-adapter-sdxl.dgl) · [SD 1.5 Plus](../../dgl-templates/ip_adapter/ip-adapter-plus-sd1-5.dgl) · [SDXL with ControlNet](../../dgl-templates/ip_adapter/ip-adapter-sdxl-controlnet.dgl) |
| [Kandinsky ImageSR 2.0](../models/kandinsky_imagesr.md) | [Upscale an image at 2× or 4×](../../dgl-templates/kandinsky_imagesr/upscale.dgl) |
| [LCM and LCM-LoRA](../models/lcm.md) | [LCM-LoRA with SD 1.5](../../dgl-templates/lcm/lcm-lora-sd1-5.dgl) |
| [LoRA](../models/lora.md) | [SD 1.5 UNet and text encoder](../../dgl-templates/lora/sd1-5-lora.dgl) |
| [PhotoMaker](../models/photo_maker.md) | [PhotoMaker v1](../../dgl-templates/photo_maker/photomaker-v1-sdxl.dgl) · [PhotoMaker v2](../../dgl-templates/photo_maker/photomaker-v2-sdxl.dgl) |
| [PuLID-Flux](../models/pulid.md) | [Identity-guided generation](../../dgl-templates/pulid/pulid-flux1-schnell.dgl) |
| [RelayVSR](../models/relay_vsr.md) | [Upscale a video](../../dgl-templates/relay_vsr/relayvsr-x2-video-upscale.dgl) · [Upscale an image](../../dgl-templates/relay_vsr/relayvsr-x2-image-upscale.dgl) |
| [SeedVR2](../models/seedvr2.md) | [Upscale an image](../../dgl-templates/seedvr2/seedvr2-3b-image-upscale.dgl) · [Upscale a video](../../dgl-templates/seedvr2/seedvr2-3b-video-upscale.dgl) |
| [TAESD](../models/taesd.md) | [SD 1.5 decoding with TAESD](../../dgl-templates/taesd/sd1-5-taesd-preview.dgl). The CLI writes the final PNG. For intermediate previews, pass `--preview on` or register a [progress callback](../dgl.md#progress-preview-and-cancellation) with preview mode `tae`. |

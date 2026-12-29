# stable-diffusion.cpp Server APIs

This document describes the server-facing APIs exposed by `examples/server`.

The server currently exposes three API families:

- `OpenAI API` under `/v1/...`
- `Stable Diffusion WebUI API` under `/sdapi/v1/...`
- `sdcpp API` under `/sdcpp/v1/...`

The `sdcpp API` is the native API surface.
Its request schema is the same schema used by `sd_cpp_extra_args`.

Image and video requests can include interleaved images in `prompt` or
`negative_prompt` using `<image:ID>`. The native `sdcpp API` accepts a
`prompt_images` object mapping each ID to a base64 image or image data URI.
For `OpenAI API` and `sdapi`, pass `prompt_images` through `sd_cpp_extra_args`
embedded inside `prompt`. IDs are resolved against that request's images.
See [images in prompts](../../docs/guides/prompt_images.md) for examples and supported
LLM encoders.

Global LoRA rule:

- Server APIs do not parse LoRA tags embedded inside `prompt`.
- `<lora:...>` prompt syntax is intentionally unsupported in `OpenAI API`, `sdapi`, and `sdcpp API`.
- LoRA must be passed through structured API fields when the API supports it.

## Overview

### OpenAI API

Compatibility API shaped like OpenAI image endpoints.

Current generation-related endpoints include:

- `POST /v1/images/generations`
- `POST /v1/images/edits`
- `GET /v1/models`

### Stable Diffusion WebUI API

Compatibility API shaped like the AUTOMATIC1111 / WebUI endpoints.

Current generation-related endpoints include:

- `POST /sdapi/v1/txt2img`
- `POST /sdapi/v1/img2img`
- `GET /sdapi/v1/progress`
- `GET /sdapi/v1/loras`
- `GET /sdapi/v1/upscalers`
- `GET /sdapi/v1/latent-upscale-modes`
- `GET /sdapi/v1/samplers`
- `GET /sdapi/v1/schedulers`
- `GET /sdapi/v1/sd-models`
- `GET /sdapi/v1/options`

### sdcpp API

Native async API for `stable-diffusion.cpp`.

Current endpoints include:

- `GET /sdcpp/v1/capabilities`
- `POST /sdcpp/v1/img_gen`
- `GET /sdcpp/v1/jobs/{id}`
- `POST /sdcpp/v1/jobs/{id}/cancel`
- `POST /sdcpp/v1/vid_gen`

## Model management

All three API families share the server's execution context and its component
cache. The command-line model supplies the initial configuration. When `--model`
or `--diffusion-model` is set, the server probes the model family before
listening and exits with an error if the probe fails. By default, model
components load on demand. With `--eager-load`, the server loads the startup
components before listening and exits if loading fails. Models selected by
later requests still load when the worker processes the request.

Native image and video jobs can select a recipe and component files in the
request. Video requests with an explicit recipe require that recipe to declare
`defaults.video_frames`. The worker probes the selected model family and checks
that it supports the requested mode before applying the selection. A probe or
mode check failure is reported on the job and preserves the current model.
An applied selection remains the
current model for later requests that omit `model`, including A1111 and OpenAI
requests. Each native job reports loading and generation progress through the job API.

Recipe defaults apply when a generation request omits the corresponding
parameters. Image editing endpoints retain their existing input-image size
inference when dimensions are omitted.

Requests that use the current model return HTTP 503 with
`{"error":"No current model is configured","code":"model_not_loaded"}` until
the server has a model configuration. `/v1/models` lists `sd-cpp-local` when a
model is configured. An accepted native job that omits `model` uses the current
model and its defaults when the job starts.

| Method | Endpoint | Response / behavior |
| --- | --- | --- |
| GET | `/sdcpp/v1/recipes` | `{recipes: [...], errors: [...]}` |
| GET | `/sdcpp/v1/model-files` | `{files: [{id, name, category, root, relative_path, path}], errors: [...]}` |
| POST | `/sdcpp/v1/models/refresh` | Rescan recipes and files; return `{errors: [...]}` |
| GET | `/sdcpp/v1/models/status` | Current model configuration (`configured` or `empty`), recipe, components and revision |

Example `POST /sdcpp/v1/img_gen` request with a model selection.

```json
{
  "prompt": "a photograph of a cat",
  "model": {
    "recipe": "flux1-dev",
    "models": {
      "diffusion_model": "diffusion_models/flux1-dev.gguf",
      "clip_l": "text_encoders/clip_l.safetensors",
      "t5xxl": "text_encoders/t5xxl.safetensors",
      "vae": "vae/ae.safetensors"
    }
  }
}
```

File IDs are opaque strings returned by `model-files`. The first model root
retains the existing relative IDs, such as `checkpoints/nested/model.gguf`.
Additional roots use `@<root-id>/<relative-path>` so identical paths in different
roots remain selectable. Root qualifiers derive from the canonical root path;
adding unrelated roots or refreshing the catalog does not change them. Moving
a root changes its qualifier. Use the returned IDs to select files in generation
requests.

The display `name` omits the physical category directory (including aliases such
as `Stable-diffusion`). Duplicate display paths use the full absolute file path,
with the source directories before the filename and no hash suffix.
`root` is an opaque source identifier, and
`relative_path` is the file path beneath that root. `path` joins the
`--model-dir` value as configured with `relative_path`, so DGL scripts can load
the file with it. Duplicate canonical files
appear only once, using the first root that discovers them. Categories depend
on directories, never on filename suffixes such as `.vae.safetensors`.

Repeated `--model-dir` arguments merge roots in order; absent arguments default
to `./models`. User recipes override built-ins; the earliest root containing a
valid user recipe wins across roots. Duplicate recipe IDs within one root are
rejected. Directory aliases do not change recipe slot categories.

LoRA lists retain relative `path` IDs for `loras/` in the first model root and
for an explicit `--lora-model-dir`, and qualify other directories. The additive `display_path` field provides a readable
relative path, or the full absolute file path when needed to distinguish duplicates.
Continue sending `path` in structured LoRA requests. `--lora-model-dir` overrides
automatic discovery across all model roots.
Absolute paths, unknown files, wrong categories and
paths escaping the configured root are rejected. An invalid selection returns
HTTP 400 with `code: "invalid_model_config"`. A component that fails to load
after submission reports its error in the job result. Catalog refreshes apply
to later submissions.

The initial command-line selection has `origin: command_line`. Once a catalog
recipe is selected, status reports its ID and component files. The read-only
`runtime_recipe` with ID `@current` represents whichever model is configured at
the time of the query. Omit `model` from the request to use the current model.
Capabilities include the same model information in `runtime` and advertise
`generation_model_selection: true`.

### Recipe feature declarations

Recipes may declare `features` and `disabled_features` arrays. The server starts
with shared defaults, enables features declared by component slots and `features`,
then applies `disabled_features` last. A disabled feature always wins. Unknown
names, non-array values and duplicate names within an array are rejected.
Both fields are optional; existing recipes remain valid.

```json
{
  "features": ["flow_shift", "distilled_guidance"],
  "disabled_features": ["clip_skip", "lora"]
}
```

Default-enabled features are `img2img`, `mask_image`, `lora`, `vae_tiling`,
`cache`, `cache_dit` and `preview`. All other features below default to false:

| Feature | Controls |
| --- | --- |
| `flow_shift` | Flow shift, where used by the selected scheduler |
| `distilled_guidance` | Distilled guidance embedding |
| `shifted_timestep` | SDXL timestep shifting |
| `img_cfg` | Image CFG |
| `slg` | Skip-layer guidance fields |
| `clip_skip` | CLIP Skip |
| `img2img`, `mask_image` | Image initialization/strength and masks |
| `ref_images` | Reference image inputs |
| `ref_videos` | Reference videos as frame arrays or video files |
| `ref_audios` | Standalone reference audio; runtime requires an Audio VAE or Audio Encoder |
| `ref_video_audios` | Soundtracks paired with reference videos; runtime requires an Audio VAE |
| `controlnet` | Control image and ControlNet strength |
| `control_image` | Control image without a separate ControlNet (FLUX Canny/Depth) |
| `ip_adapter` | IP-Adapter image and strength |
| `init_image`, `end_image` | Video start/end frames |
| `control_frames`, `vace` | Video control frames or `control_video`, and VACE strength |
| `high_noise` | High-noise pass, MoE boundary and high-noise LoRAs |
| `lora`, `vae_tiling` | LoRA overrides and VAE tiling |
| `cache`, `cache_unet`, `cache_dit` | Cache panel and architecture-specific algorithms |
| `preview`, `preview_tae` | Preview panel and TAE preview option |

A `control_net` slot enables `controlnet`, `ip_adapter` enables `ip_adapter`,
`high_noise_diffusion_model` enables `high_noise`, and `tae`/`taesd` enables `preview_tae`, unless explicitly disabled.
ControlNet, IP-Adapter, high-noise, TAE preview and audio reference controls
also depend on the selected component files.
PuLID disables SLG while selected.
Image-only and video-only inputs are filtered by the active generation mode.
Eta depends on the selected sampler; SCM fields only apply to DBCache,
TaylorSeer and Cache-DIT. Empty panels and advanced sections are hidden.

`GET /sdcpp/v1/recipes` adds a resolved boolean `effective_features` object to
each recipe. This is response-only metadata, like `source` and slot `categories`;
omit it when writing a user recipe file. The defaults are maintained by the
server, not duplicated by the frontend.

`GET /sdcpp/v1/capabilities` reports `generation_features` for the current model,
along with its generation mode and defaults. With no configured model, those
features are false.
The UI uses the selected catalog recipe's `effective_features` and component
selection for requests that specify `model`.
High-noise steps and `moe_boundary` apply only when a high-noise stage is loaded.
The shared scheduler and flow-shift aliases still apply to single-stage models.
`vace_strength` applies only to VACE models.
Actual control-frame inputs still require VACE.

These declarations govern the Web UI and advertised capabilities, not API
request validation. Existing generation APIs continue accepting their existing
fields. The Web UI omits unsupported/hidden fields and ignores hidden image
inputs when building requests, so switching recipes cannot submit stale options.

### User recipe format

Contributions to the built-in catalog must follow the
[built-in recipe policy](recipes/README.md). Personal user recipes may define
workflow-specific presets without adding them to the built-in catalog.

Each UTF-8 JSON file in `<model-dir>/recipes/` defines one complete recipe.
The maximum recipe file size is 1 MiB. Unknown fields, invalid types and
duplicate slots are errors. Built-ins in `examples/server/recipes/*.json` use
the same one-recipe-per-file schema:

```json
{
  "schema_version": 1,
  "id": "my-flux",
  "name": "My FLUX",
  "description": "FLUX.1 dev",
  "size_multiple": 16,
  "model_url": "https://huggingface.co/black-forest-labs/FLUX.1-dev",
  "slots": [
    {"id": "diffusion_model", "required": true},
    {"id": "clip_l", "required": true},
    {"id": "t5xxl", "required": true},
    {"id": "vae", "required": false},
    {"id": "tae", "required": false}
  ],
  "required_any": [["vae", "tae"]],
  "defaults": {"width": 1024, "height": 1024, "cfg_scale": 1.0, "distilled_guidance": 3.5, "sampling_method": "euler", "steps": 20}
}
```

IDs contain 1–128 ASCII letters, digits, dots, underscores or hyphens.
`name`, `schema_version: 1` and `slots` are required; `description` and
`model_url`, `required_any`, `defaults`, `context`, `features`, `disabled_features`
and `size_multiple`, `video_constraints` are optional. Each slot requires only `id` and boolean `required`.
The server supplies the default label and search directories for each slot.
An optional nonempty `label` overrides the display name, for example
`{"id": "diffusion_model", "label": "Low-noise diffusion model", "required": true}`.
Legacy `category` fields remain accepted, but must match one of the slot's
supported directories; they cannot redefine or restrict its search directories.
At least one required `model` or `diffusion_model` slot is necessary.

An optional top-level `models` object maps slot IDs to file IDs, providing
recipe-local defaults for component selection. Omitting `model.models` uses
the recipe's defaults. Explicit selections override recipe defaults slot by
slot. An empty string disables the default for an optional slot.

`size_multiple` is a positive integer from 1 to 4096 that declares the width and
height increment used by the web UI. It defaults to `8` when omitted; the UI also
uses `8` before a recipe is selected. For example, `"size_multiple": 16` makes
generated size presets multiples of 16. Exact dimensions that do not match the
increment require correction before submission. This is recipe metadata, not a
generation parameter, and does not change the core model's alignment behavior.

`video_constraints` is optional metadata for the web UI's Frames / Duration
controls. It does not override the runtime's model-specific rules. For example:

```json
"video_constraints": {
  "frame_step": 4,
  "frame_offset": 1,
  "frame_rounding": "floor",
  "min_frames": 1
}
```

Legal frame counts are `frame_step * n + frame_offset`, with integer `n >= 0`,
within the inclusive `min_frames` / `max_frames` range. All fields are optional:

| Field | Default | Accepted values |
| --- | --- | --- |
| `frame_step` | `1` | Integer 1–4096 |
| `frame_offset` | `0` | Integer 0 to `frame_step - 1` |
| `frame_rounding` | `"floor"` | `"floor"` or `"ceil"` |
| `min_frames` | `1` | Integer 1–4096 |
| `max_frames` | `4096` | Integer 1–4096, at least `min_frames` |
| `fixed_fps` | Unset | Integer 1–240; locks the FPS control |

The range must contain at least one legal frame count. Unknown keys are rejected.
Omitting the object adds no frame alignment in the UI. `defaults.fps` only sets
the initial FPS; it does not lock it. The UI multiplies requested duration by FPS,
aligns using the declared rounding direction, then clamps to the legal range.
Duration stays in the UI; generation requests still send only `video_frames` and
`fps`. Switching input modes preserves the aligned length. Changing FPS keeps
frames in Frames mode, and keeps the requested seconds in Duration mode.

`model_url` is an optional HTTPS Hugging Face model repository link, shown beside
the recipe description. Built-ins link to the model's author/publisher, not repacks.
`required_any` contains groups of declared slot IDs. At least one model in each
group must be selected. For example, `"required_any": [["vae", "tae"]]` with both
slots marked `required: false` allows either the full VAE or a compatible TAE.
Selecting both is allowed; the current server uses TAE for encoding/decoding when
TAE is selected. Checkpoint recipes with a bundled VAE do not need this group.
Use complete, model-compatible TAE weights; decoder-only preview weights cannot
replace a full VAE. Pixel-space models and unsupported latent formats have no
TAE slot.

| Slot IDs | Search directories |
| --- | --- |
| `model` | `checkpoints` |
| `diffusion_model`, `high_noise_diffusion_model`, `uncond_diffusion_model` | `diffusion_models` |
| `clip_l`, `clip_g`, `t5xxl`, `llm`, `audio_encoder`, `embeddings_connectors` | `text_encoders` |
| `clip_vision` | `clip_vision` |
| `llm_vision` | `text_encoders` or `clip_vision` |
| `vae`, `audio_vae` | `vae` |
| `tae` (legacy alias: `taesd`) | `vae` or `vae_approx` |
| `tokenizer` | `tokenizers` |
| `control_net` | `controlnet` |
| `ip_adapter` | `ipadapter` |
| `motion_module` | `motion_modules` |
| `photo_maker` | `photomaker` |
| `pulid_weights` | `pulid` |

Built-in recipes use `tae` for the Tiny AutoEncoder slot. TAE selections can use files from either `vae/` or the legacy
`vae_approx/` directory. Existing recipes and load requests using `taesd`
remain supported. Do not specify both `tae` and `taesd` in the same recipe
or load request.

Model files can use `.gguf`, `.safetensors`, `.sft`, `.ckpt`, `.pt`, `.pth`
or `.bin` extensions. The tokenizer category lists `.json` files only.
Custom recipes compose components supported by the backend; they do not add
new model architectures.

Optional `context` settings apply to each model load and override the matching
startup setting. Supported fields are `vae_format` (`auto`, `flux`, `sd3`,
`flux2`, or `wan`), `model_args` (a string in the same format as
`--model-args`; replaces the startup string), and `backend` / `params_backend`
(strings in the same format as `--backend` / `--params-backend`; replace the
startup assignments for that load, so a recipe can place components on
specific devices, e.g. keep a large text encoder on CPU while another recipe
uses the GPU). Other startup settings remain unchanged. Switching to a
recipe that omits these fields restores the startup values. For example, PiD
uses `{"vae_format": "flux"}` and Qwen Image Edit 2511 uses
`{"model_args": "qwen_image_zero_cond_t=true"}`.

Supported defaults:

- Integer `width`/`height` (64–16384), `steps` (1–1000), `video_frames`
  (1–4096), `fps` (1–240), `shifted_timestep` (0–1000), and
  `high_noise_steps` (1–1000 or -1 for automatic).
- Numeric `cfg_scale`, `img_cfg_scale`, `distilled_guidance`, `flow_shift`,
  `high_noise_cfg_scale`, and `high_noise_flow_shift` (0–1000).
- Numeric `strength` (0–1), used for image-to-image denoising, and
  `moe_boundary` (0–1), used for automatic Wan MoE expert switching.
- `custom_sigmas`: an empty array or 2–1001 finite, nonnegative numbers.
  A nonempty array overrides the generated schedule; the sigma count minus one
  determines the actual step count. Include the final zero. An empty array uses
  the generated schedule. Loaded recipe sigmas apply to generation requests
  unless `sample_params.custom_sigmas` overrides them; switching recipes restores
  that recipe's schedule or the startup default.
- Supported `sampling_method`/`scheduler` and
  `high_noise_sampling_method`/`high_noise_scheduler` names.

Other generation parameters continue to use startup defaults unless explicitly
supplied by the generation request. Built-in Wan recipes provide video defaults;
use `/sdcpp/v1/vid_gen` with a video model.
LoRAs are merged from `loras/` and `Lora/` in every model root unless
`--lora-model-dir` is supplied.

Recipe responses fill in each slot's `label`, `category` (the legacy value,
if supplied, or the first search directory), and `categories` (the complete
server-defined list of search directories). Clients should filter model files
using `categories`; `category` remains available for older clients.
For example, `{"id": "tae", "required": false}` expands to
`{"id": "tae", "required": false, "label": "TAE", "category": "vae", "categories": ["vae", "vae_approx"]}`.

Recipe responses also add `source: builtin | user` and, for user recipes, `file`.
Do not include `source`, `file`, or slot `categories` in a recipe file. A valid user recipe
replaces a built-in with the same ID in full; inheritance/partial merging is
not supported. Invalid recipes are skipped. Multiple valid user files sharing
an ID are all skipped, preserving any built-in with that ID. Catalog errors
are returned as `{file, message}` entries.

## `sd_cpp_extra_args`

`sd_cpp_extra_args` is an extension mechanism for the compatibility APIs.

Rules:

- Its JSON schema is the same schema used by the native `sdcpp API`.
- `OpenAI API` and `sdapi` can embed it inside `prompt`.
- `sdcpp API` does not need it, because the request body already uses the native schema directly.

Embedding format:

```text
normal prompt text <sd_cpp_extra_args>{"sample_params":{"sample_steps":28}}</sd_cpp_extra_args>
```

Behavior:

- The server extracts the JSON block.
- The JSON block is parsed using the same field rules as the `sdcpp API`.
- The block is removed from the final prompt before generation.

Supported use:

- extend `OpenAI API` requests with native `stable-diffusion.cpp` controls
- extend `sdapi` requests with native `stable-diffusion.cpp` controls

Unsupported use:

- do not use `sd_cpp_extra_args` with `/sdcpp/v1/*`

## OpenAI API

### Purpose

This family exists for client compatibility.

Use it when you want OpenAI-style request and response shapes.

### Native Extension

`OpenAI API` supports `sd_cpp_extra_args` embedded inside `prompt`.

The embedded JSON follows the `sdcpp API` request schema.

### Supported Fields

#### `POST /v1/images/generations`

Currently supported top-level request fields:

| Field | Type | Notes |
| --- | --- | --- |
| `prompt` | `string` | Required |
| `n` | `integer` | Number of images |
| `size` | `string` | Format `WIDTHxHEIGHT` |
| `output_format` | `string` | `png`, `jpeg`, or `webp` |
| `output_compression` | `integer` | Range is clamped to `0..100`; `webp` at 100 is lossless |

Native extension fields:

- any `sdcpp API` fields embedded through `sd_cpp_extra_args` inside `prompt`

Response fields:

| Field | Type | Notes |
| --- | --- | --- |
| `created` | `integer` | Unix timestamp |
| `output_format` | `string` | Final encoded image format |
| `data` | `array<object>` | Generated image list |
| `data[].b64_json` | `string` | Base64-encoded image bytes |

#### `POST /v1/images/edits`

Currently supported multipart form fields:

| Field | Type | Notes |
| --- | --- | --- |
| `prompt` | `string` | Required |
| `image[]` | `file[]` | Preferred image upload field |
| `image` | `file` | Legacy single-image upload field |
| `mask` | `file` | Optional mask image |
| `n` | `integer` | Number of images |
| `size` | `string` | Format `WIDTHxHEIGHT` |
| `output_format` | `string` | `png` or `jpeg` |
| `output_compression` | `integer` | Range is clamped to `0..100` |

Native extension fields:

- any `sdcpp API` fields embedded through `sd_cpp_extra_args` inside `prompt`

Uploaded images are decoded at their original dimensions. The first decoded
image establishes the generation dimensions if `size` is omitted. Input
geometry follows the selected model's default input rules.

Uploads are reference images by default. With a multipart `mask` or a
`mask_image` in `sd_cpp_extra_args`, the first successfully decoded upload
also serves as the `init_image` for inpainting. An explicit `init_image`
takes precedence. Overriding `ref_images` changes only the references.

Reference encoding follows the model defaults. Custom resizing, cropping and
reference conditioning require a DGL program.

Response fields:

| Field | Type | Notes |
| --- | --- | --- |
| `created` | `integer` | Unix timestamp |
| `output_format` | `string` | Final encoded image format |
| `data` | `array<object>` | Generated image list |
| `data[].b64_json` | `string` | Base64-encoded image bytes |

#### `GET /v1/models`

Response fields:

| Field | Type | Notes |
| --- | --- | --- |
| `data` | `array<object>` | Available local models |
| `data[].id` | `string` | Currently fixed to `sd-cpp-local` |
| `data[].object` | `string` | Currently fixed to `model` |
| `data[].owned_by` | `string` | Currently fixed to `local` |

### Output Options

`OpenAI API` supports response serialization controls such as:

- `output_format`
- `output_compression`

### Notes

- `OpenAI API` is synchronous from the HTTP client's perspective.
- Native async job polling is not exposed through this family.
- Prompt-embedded `<lora:...>` tags are intentionally unsupported.

## Stable Diffusion WebUI API

### Purpose

This family exists for client compatibility with WebUI-style tools.

Use it when you want `txt2img` / `img2img`-style endpoints and response shapes.

### Native Extension

`sdapi` supports `sd_cpp_extra_args` embedded inside `prompt`.

The embedded JSON follows the `sdcpp API` request schema.

This allows `sdapi` clients to use native `stable-diffusion.cpp` controls without changing the outer request format.

### Supported Fields

#### `POST /sdapi/v1/txt2img`

Currently supported request fields:

| Field | Type | Notes |
| --- | --- | --- |
| `prompt` | `string` | Required |
| `negative_prompt` | `string` | Optional |
| `width` | `integer` | Positive image width |
| `height` | `integer` | Positive image height |
| `steps` | `integer` | Sampling steps |
| `cfg_scale` | `number` | Text CFG scale |
| `seed` | `integer` | `-1` means random |
| `batch_size` | `integer` | Number of images |
| `clip_skip` | `integer` | Optional |
| `sampler_name` | `string` | WebUI sampler name |
| `scheduler` | `string` | Scheduler name |
| `lora` | `array<object>` | Structured LoRA list |
| `extra_images` | `array<string>` | Base64 or data URL images |
| `enable_hr` | `boolean` | Enable highres fix for `txt2img` |
| `hr_upscaler` | `string` | `Lanczos`, `Nearest`, a latent mode such as `Latent (nearest-exact)`, or an upscaler model name from `/sdapi/v1/upscalers` |
| `hr_scale` | `number` | Highres scale when resize target is not set |
| `hr_resize_x` | `integer` | Highres target width, `0` to use scale |
| `hr_resize_y` | `integer` | Highres target height, `0` to use scale |
| `hr_steps` | `integer` | Highres second-pass sample steps, `0` to reuse `steps` |
| `denoising_strength` | `number` | Highres denoising strength for `txt2img` |

Native extension fields:

- any `sdcpp API` fields embedded through `sd_cpp_extra_args` inside `prompt`

Response fields:

| Field | Type | Notes |
| --- | --- | --- |
| `images` | `array<string>` | Base64-encoded PNG images |
| `parameters` | `object` | Echo of the parsed outer request body |
| `info` | `string` | Currently empty string |

#### `POST /sdapi/v1/img2img`

Currently supported request fields:

| Field | Type | Notes |
| --- | --- | --- |
| all currently supported `txt2img` fields | same as above | Reused |
| `init_images` | `array<string>` | Base64 or data URL images |
| `mask` | `string` | Base64 or data URL image |
| `inpainting_mask_invert` | `integer` or `boolean` | Treated as invert flag |
| `denoising_strength` | `number` | Clamped to `0.0..1.0` |

Highres fix fields are currently handled for `txt2img`; `img2img` uses `denoising_strength` as image-to-image strength.

Native extension fields:

- any `sdcpp API` fields embedded through `sd_cpp_extra_args` inside `prompt`

Response fields:

| Field | Type | Notes |
| --- | --- | --- |
| `images` | `array<string>` | Base64-encoded PNG images |
| `parameters` | `object` | Echo of the parsed outer request body |
| `info` | `string` | Currently empty string |

#### `GET /sdapi/v1/progress`

Poll this endpoint while a synchronous SDAPI generation request is running.
An optional `id_task` query parameter selects the task with the same `id_task`
provided in the generation request (default: `"sdapi"`). Set
`skip_current_image=true` or `1` to omit the preview image.

`current_image` contains the latest base64 JPEG latent projection, or `null`
when unavailable. `state.sampling_step` is the positive logical step and
`state.sampling_steps` is the actual step count for the current sampling pass,
including schedule and img2img strength adjustments. `state.job_no` is the
zero-based pass index; `state.job_count` includes one pass per batch image and
an additional pass per image when highres fix is enabled. `progress` weights
these passes equally. Sampling progress can reach `1` before final decoding
finishes; `eta_relative` is currently always `0`.

When no SDAPI task is active, or `id_task` does not match, the endpoint returns
`progress=0`, `state.job=""`, zero job/step counts, and `current_image=null`.
Completed and failed requests do not retain an active preview.

#### Discovery / Compatibility Endpoints

Currently exposed:

- `GET /sdapi/v1/loras`
- `GET /sdapi/v1/upscalers`
- `GET /sdapi/v1/latent-upscale-modes`
- `GET /sdapi/v1/samplers`
- `GET /sdapi/v1/schedulers`
- `GET /sdapi/v1/sd-models`
- `GET /sdapi/v1/options`

Response fields:

`GET /sdapi/v1/loras`

| Field | Type | Notes |
| --- | --- | --- |
| `[].name` | `string` | Display name derived from file stem |
| `[].path` | `string` | Relative path under the configured LoRA directory |

`GET /sdapi/v1/upscalers`

| Field | Type | Notes |
| --- | --- | --- |
| `[].name` | `string` | Built-in name or model stem |
| `[].model_name` | `string \| null` | Model family label for model-backed upscalers |
| `[].model_path` | `string \| null` | Absolute model path for model-backed upscalers |
| `[].model_url` | `string \| null` | Currently always null |
| `[].scale` | `integer` | Currently `4` |

Built-in entries include `None`, `Lanczos`, and `Nearest`. Model-backed entries are scanned from the top level of `--hires-upscalers-dir`; subdirectories are not scanned.

`GET /sdapi/v1/latent-upscale-modes`

| Field | Type | Notes |
| --- | --- | --- |
| `[].name` | `string` | WebUI-compatible latent upscale mode name |

Built-in latent modes include `Latent`, `Latent (nearest)`, `Latent (nearest-exact)`, `Latent (antialiased)`, `Latent (bicubic)`, and `Latent (bicubic antialiased)`.

`GET /sdapi/v1/samplers`

| Field | Type | Notes |
| --- | --- | --- |
| `[].name` | `string` | Sampler name |
| `[].aliases` | `array<string>` | Currently contains the same single sampler name |
| `[].options` | `object` | Currently empty object |

`GET /sdapi/v1/schedulers`

| Field | Type | Notes |
| --- | --- | --- |
| `[].name` | `string` | Scheduler name |
| `[].label` | `string` | Same value as `name` |

`GET /sdapi/v1/sd-models`

| Field | Type | Notes |
| --- | --- | --- |
| `[].title` | `string` | Model stem |
| `[].model_name` | `string` | Same value as `title` |
| `[].filename` | `string` | Model filename |
| `[].hash` | `string` | Placeholder compatibility value |
| `[].sha256` | `string` | Placeholder compatibility value |
| `[].config` | `null` | Currently always null |

`GET /sdapi/v1/options`

| Field | Type | Notes |
| --- | --- | --- |
| `samples_format` | `string` | Currently fixed to `png` |
| `sd_model_checkpoint` | `string` | Model stem |

### Notes

- `sdapi` is synchronous from the HTTP client's perspective.
- Prompt-embedded `<lora:...>` tags are intentionally unsupported.

## sdcpp API

### Purpose

This is the native `stable-diffusion.cpp` API.

Use it when you want:

- async job submission
- explicit native parameter control
- frontend-oriented capability discovery

### Job Model

All async generation requests create a job.

Job states:

- `queued`
- `generating`
- `completed`
- `failed`
- `cancelled`

Common job shape:

```json
{
  "id": "job_01HTXYZABC",
  "kind": "img_gen",
  "status": "queued",
  "created": 1775401200000,
  "started": null,
  "completed": null,
  "queue_position": 2,
  "result": null,
  "error": null
}
```

Field types:

| Field | Type |
| --- | --- |
| `id` | `string` |
| `kind` | `string` |
| `status` | `string` |
| `created` | `integer` |
| `started` | `integer \| null` |
| `completed` | `integer \| null` |
| `queue_position` | `integer` |
| `result` | `object \| null` |
| `error` | `object \| null` |
| `progress` | `object` |
| `preview` | `object \| null` |

`created`, `started`, and `completed` are integer Unix timestamps in
**milliseconds**. Subtract `started` from `completed` and divide by 1000 to get
the elapsed generation time in seconds, including output encoding and excluding
queue time.

`progress` is available independently of the preview setting for image, video,
and local DGL jobs. Continue polling until `status` is terminal: a sampling pass
can finish before decoding, ADetailer, or output encoding finishes.

| Field | Type | Notes |
| --- | --- | --- |
| `progress.stage` | `string` | Current execution stage; see below |
| `progress.detail` | `string` | Stage detail, or an empty string |
| `progress.pass` | `integer` | Sampling pass number within the job; zero before sampling |
| `progress.completed` | `integer \| null` | Completed units in the current stage/pass |
| `progress.total` | `integer \| null` | Actual total units, or null when unknown |
| `progress.unit` | `string \| null` | `steps` for sampling, `images` for image output encoding, `bytes` for model downloads; null when uncounted |
| `progress.rate` | `number \| null` | Smoothed download speed in bytes per second while `unit` is `bytes`. It excludes bytes reused from checkpoints and is null before the first measurement, when no data has arrived for 3 seconds, and for other stages. |
| `progress.stage_elapsed_ms` | `integer` | Elapsed time in the current stage/detail/pass |
| `progress.elapsed_ms` | `integer` | Job execution time, excluding queue time; zero before execution |

Stages include `queued`, `waiting` (waiting for the execution lock), `preparing`,
`conditioning`, `sampling`, `vae_encode`, `vae_decode`, `audio_decode`,
`upscaling`, `adetailer`, and `encoding`. Stages may repeat or be skipped.
Details include `positive_prompt` / `negative_prompt` / `image_condition` for
conditioning, `high_noise` / `low_noise` for two-stage sampling, and `image` /
`video` for output encoding. During ADetailer, `detail` identifies the inner
stage, such as `conditioning` or `sampling`. Clients should tolerate unknown
stage, detail, and unit values.

Sampling counts completed logical steps using the actual schedule, including
strength adjustments. Each new sampling pass increments `pass` and starts at
zero, including batch items, highres passes, high/low-noise passes, and ADetailer
passes. The ratio is **current-pass progress**, not overall job completion.
The progress snapshot is published atomically. Preview metadata still describes
the preview frame, which may be older than the current progress.

Unknown totals are represented by null counts, not an estimated percentage.
For example, prompt encoding can report:

```json
"progress": {
  "stage": "conditioning",
  "detail": "positive_prompt",
  "pass": 0,
  "completed": null,
  "total": null,
  "unit": null,
  "stage_elapsed_ms": 3200,
  "elapsed_ms": 4100
}
```

Elapsed times freeze when a job completes, fails, or is cancelled; the last
stage is retained for inspection. Use `status` to determine the final outcome.
Elapsed time alone does not indicate that computation is advancing.

`preview` sub-fields:

| Field | Type | Notes |
| --- | --- | --- |
| `preview.pass` | `integer` | Sampling pass number, starting at 1 within the job |
| `preview.step` | `integer` | Positive logical sample step within this pass |
| `preview.total_steps` | `integer` | Actual sample steps in this pass, after schedule and strength adjustments |
| `preview.b64_json` | `string` | Base64-encoded PNG of the current preview frame |

The preview is updated in place as sampling progresses; poll `GET /sdcpp/v1/jobs/{id}` to retrieve the latest frame. Only the most recent preview is retained.

`step / total_steps` describes the current sampling pass, not overall job completion. A new batch item, high/low-noise stage, or highres pass increments `pass` and restarts `step`. Samplers with multiple denoiser evaluations per logical step may update a preview more than once at the same step. The frame and its pass/step metadata are published together.

### Endpoints

#### `GET /sdcpp/v1/capabilities`

Returns frontend-friendly capability metadata. HTTP 200 means the server can
answer requests, even if no model is configured. With a command-line model
and `--eager-load`, this endpoint becomes reachable after startup loading
finishes. It does not report weight residency or guarantee a warm first inference.

The mode-aware fields are the primary interface. The top-level compatibility fields are deprecated mirrors kept for older clients.

Top-level fields:

| Field | Type | Notes |
| --- | --- | --- |
| `model` | `object` | Loaded model metadata |
| `current_mode` | `string` | The native generation mode mirrored by top-level compatibility fields |
| `supported_modes` | `array<string>` | Supported native modes such as `img_gen` or `vid_gen` |
| `defaults` | `object` | Deprecated compatibility mirror of `defaults_by_mode[current_mode]` |
| `output_formats` | `array<string>` | Deprecated compatibility mirror of `output_formats_by_mode[current_mode]` |
| `features` | `object` | Deprecated compatibility mirror of `features_by_mode[current_mode]` |
| `defaults_by_mode` | `object` | Explicit defaults for each supported mode |
| `output_formats_by_mode` | `object` | Explicit output formats for each supported mode |
| `features_by_mode` | `object` | Explicit feature flags for each supported mode |
| `samplers` | `array<string>` | Available sampling methods |
| `schedulers` | `array<string>` | Available schedulers |
| `loras` | `array<object>` | Available LoRA entries |
| `upscalers` | `array<object>` | Available highres upscalers, built-in and model-backed |
| `preview_modes` | `array<string>` | Available preview modes, e.g. `["none", "proj", "tae", "vae"]` |
| `media_view` | `boolean` | Whether the media view endpoint is enabled |
| `media_output` | `object`, optional | Configured output directory spellings in `paths` for matching DGL paths in the editor. `case_insensitive` is `true` on Windows. Omitted for the default directory or when media view is disabled. |
| `limits` | `object` | Shared queue and size limits |

`model`

| Field | Type |
| --- | --- |
| `model.name` | `string` |
| `model.stem` | `string` |
| `model.path` | `string` |

Compatibility rules:

- `defaults`, `output_formats`, and `features` are deprecated compatibility mirrors
- those three top-level fields always mirror `current_mode`
- `supported_modes`, `defaults_by_mode`, `output_formats_by_mode`, and `features_by_mode` are the mode-aware fields

Mode-aware objects:

| Field | Type |
| --- | --- |
| `defaults_by_mode.img_gen` | `object` |
| `defaults_by_mode.vid_gen` | `object` |
| `output_formats_by_mode.img_gen` | `array<string>` |
| `output_formats_by_mode.vid_gen` | `array<string>` |
| `features_by_mode.img_gen` | `object` |
| `features_by_mode.vid_gen` | `object` |

Shared nested fields:

`loras`

| Field | Type |
| --- | --- |
| `loras[].name` | `string` |
| `loras[].path` | `string` |
| `loras[].display_path` | `string` (display only) |

`upscalers`

| Field | Type | Notes |
| --- | --- | --- |
| `upscalers[].name` | `string` | Built-in name or model stem; use this value in `hires.upscaler` |
| `upscalers[].model` | `boolean` | True for a model-backed upscaler, false for a built-in scaling filter |

Built-in entries include `None`, `Lanczos`, `Nearest`, `Latent`, `Latent (nearest)`, `Latent (nearest-exact)`, `Latent (antialiased)`, `Latent (bicubic)`, and `Latent (bicubic antialiased)`. Model-backed entries are scanned from the top level of `--hires-upscalers-dir`; subdirectories are not scanned.

`limits`

`limits.max_generation_pixels` reports the server's `--max-generation-pixels`
setting (4096–67108864, default 33554432). The server checks width × height
per image or video frame, independently of batch size and frame count.
Each side must also fit `limits.max_width` and `limits.max_height` (both 16384).
For example, 8192 × 4096 fits the default budget exactly.

The server checks the base request and the hires target separately. For
scale-based hires, it rounds each scaled dimension to the nearest pixel
before multiplying. These checks use requested dimensions. Model alignment
and learned upscalers can change the final output size.

| Field | Type |
| --- | --- |
| `limits.min_width` | `integer` |
| `limits.max_width` | `integer` |
| `limits.min_height` | `integer` |
| `limits.max_height` | `integer` |
| `limits.max_generation_pixels` | `integer` |
| `limits.max_batch_count` | `integer` |
| `limits.max_queue_size` | `integer` |

Shared default fields used by both `img_gen` and `vid_gen`:

| Field | Type |
| --- | --- |
| `prompt` | `string` |
| `negative_prompt` | `string` |
| `clip_skip` | `integer` |
| `width` | `integer` |
| `height` | `integer` |
| `strength` | `number` |
| `seed` | `integer` |
| `sample_params` | `object` |
| `sample_params.scheduler` | `string` |
| `sample_params.sample_method` | `string` |
| `sample_params.sample_steps` | `integer` |
| `sample_params.eta` | `number \| null` |
| `sample_params.shifted_timestep` | `integer` |
| `sample_params.flow_shift` | `number \| null` |
| `sample_params.guidance.txt_cfg` | `number` |
| `sample_params.guidance.img_cfg` | `number \| null` |
| `sample_params.guidance.distilled_guidance` | `number` |
| `sample_params.guidance.slg.layers` | `array<integer>` |
| `sample_params.guidance.slg.layer_start` | `number` |
| `sample_params.guidance.slg.layer_end` | `number` |
| `sample_params.guidance.slg.scale` | `number` |
| `vae_tiling_params` | `object` |
| `vae_tiling_params.enabled` | `boolean` |
| `vae_tiling_params.temporal_tiling` | `boolean` |
| `vae_tiling_params.tile_size_w` | `integer` |
| `vae_tiling_params.tile_size_h` | `integer` |
| `vae_tiling_params.target_overlap` | `number` |
| `vae_tiling_params.rel_size_w` | `number` |
| `vae_tiling_params.rel_size_h` | `number` |
| `vae_tiling_params.extra_tiling_args` | `string` |
| `cache_mode` | `string` |
| `cache_option` | `string` |
| `scm_mask` | `string` |
| `scm_policy_dynamic` | `boolean` |
| `output_format` | `string` |
| `output_compression` | `integer` |

`vae_tiling_params.tile_size_w` and `tile_size_h` are in **image pixels**, with `0` selecting the 256-pixel default. Both encode and decode use these sizes without an encoding multiplier. Positive `rel_size_w`/`rel_size_h` values override the corresponding absolute size: values up to 1 are dimension fractions, and values greater than 1 are target tile counts. Set `enabled` to use spatial tiling. Sizes are aligned down to the VAE scale factor and capped at the input dimensions; explicit sizes below the minimum supported tile size are rejected. These fields previously used latent units; see [VAE tiling](../../docs/guides/performance.md#use-vae-tiling-to-reduce-encode-and-decode-memory-usage) for migration and OOM retry behavior.

`vae_tiling_params.extra_tiling_args` accepts a key=value list. Supported video VAEs accept `temporal_tile_frames` (alias `temporal_tile_size`, default `4`) and `temporal_tile_overlap` (default `1`). Wan2.2 TI2V 5B uses `temporal_decode_frames` (default `1`) to decode multiple latent frames per forward pass, trading additional memory for throughput; other model versions ignore this option.
LTX and Wan preserve causal state between temporal tiles. Hunyuan Video and TAEHV use overlap blending. MiniMax H3 keeps its model-specific fixed temporal windows because its latent-to-frame mapping is non-linear.

`img_gen`-specific default fields:

| Field | Type |
| --- | --- |
| `batch_count` | `integer` |
| `control_strength` | `number` |
| `control_type` | `string` |
| `ip_adapter_strength` | `number` |
| `hires` | `object` |
| `hires.enabled` | `boolean` |
| `hires.upscaler` | `string` |
| `hires.scale` | `number` |
| `hires.target_width` | `integer` |
| `hires.target_height` | `integer` |
| `hires.steps` | `integer` |
| `hires.denoising_strength` | `number` |
| `hires.custom_sigmas` | `array<number>` |
| `hires.upscale_tile_size` | `integer` |

`vid_gen`-specific default fields:

High-noise defaults are included when the configured model has a high-noise stage.

| Field | Type |
| --- | --- |
| `video_frames` | `integer` |
| `fps` | `integer` |
| `moe_boundary` | `number` |
| `vace_strength` | `number` |
| `high_noise_sample_params` | `object` |
| `high_noise_sample_params.scheduler` | `string \| null` |
| `high_noise_sample_params.sample_steps` | `integer \| null` |
| `high_noise_sample_params.flow_shift` | `number \| null` |

Fields returned in `features_by_mode.img_gen`:

- `init_image`
- `mask_image`
- `control_image`
- `ip_adapter_image`
- `ref_images`
- `lora`
- `vae_tiling`
- `hires`
- `cache`
- `cancel_queued`
- `cancel_generating`
- `preview`

Fields returned in `features_by_mode.vid_gen`:

- `init_image`
- `end_image`
- `control_frames`
- `high_noise_sample_params`
- `lora`
- `vae_tiling`
- `cache`
- `cancel_queued`
- `cancel_generating`
- `preview`

#### `POST /sdcpp/v1/img_gen`

Submits an async image generation job.

Successful submission returns `202 Accepted`.

Example response:

```json
{
  "id": "job_01HTXYZABC",
  "kind": "img_gen",
  "status": "queued",
  "created": 1775401200000,
  "poll_url": "/sdcpp/v1/jobs/job_01HTXYZABC"
}
```

Response fields:

| Field | Type |
| --- | --- |
| `id` | `string` |
| `kind` | `string` |
| `status` | `string` |
| `created` | `integer` |
| `poll_url` | `string` |

#### `GET /sdcpp/v1/jobs/{id}`

Returns current job status.

Typical status codes:

- `200 OK`
- `404 Not Found`
- `410 Gone`

#### `POST /sdcpp/v1/jobs/{id}/cancel`

Cancels a queued image, video, or DGL job immediately, or requests interruption
if it is already running. No request body is required. A running job returns
`200 OK` with `cancel_requested: true` and remains `generating` until it reaches
a cancellation checkpoint. Poll `GET /sdcpp/v1/jobs/{id}` for the final status.
Cancelled jobs have no result. Repeated cancellation requests are safe and
return the current status of terminal jobs.

Typical status codes:

- `200 OK`
- `404 Not Found`
- `409 Conflict`
- `410 Gone`

### Request Body

Example:

```json
{
  "prompt": "a cat sitting on a chair",
  "negative_prompt": "",
  "clip_skip": -1,
  "width": 1024,
  "height": 1024,
  "strength": 0.75,
  "seed": -1,
  "batch_count": 1,
  "control_strength": 0.9,
  "control_type": "",
  "ip_adapter_strength": 1.0,
  "embed_image_metadata": true,

  "init_image": null,
  "ref_images": [],
  "mask_image": null,
  "control_image": null,
  "ip_adapter_image": null,

  "sample_params": {
    "scheduler": "discrete",
    "sample_method": "euler_a",
    "sample_steps": 28,
    "eta": 1.0,
    "shifted_timestep": 0,
    "custom_sigmas": [],
    "flow_shift": 0.0,
    "guidance": {
      "txt_cfg": 7.0,
      "img_cfg": 7.0,
      "distilled_guidance": 3.5,
      "slg": {
        "layers": [7, 8, 9],
        "layer_start": 0.01,
        "layer_end": 0.2,
        "scale": 0.0
      }
    }
  },

  "lora": [],
  "hires": {
    "enabled": false,
    "upscaler": "Latent",
    "scale": 2.0,
    "target_width": 0,
    "target_height": 0,
    "steps": 0,
    "denoising_strength": 0.7,
    "custom_sigmas": [],
    "upscale_tile_size": 128
  },

  "vae_tiling_params": {
    "enabled": false,
    "temporal_tiling": false,
    "tile_size_w": 0,
    "tile_size_h": 0,
    "target_overlap": 0.5,
    "rel_size_w": 0.0,
    "rel_size_h": 0.0,
    "extra_tiling_args": ""
  },

  "cache_mode": "disabled",
  "cache_option": "",
  "scm_mask": "",
  "scm_policy_dynamic": true,

  "preview": "none",
  "preview_interval": 1,

  "output_format": "png",
  "output_compression": 100
}
```

### LoRA Rules

- The server only accepts explicit LoRA entries from the `lora` field.
- Prompt-embedded `<lora:...>` tags are intentionally unsupported.
- Clients should resolve LoRA usage through the structured `lora` array.

### Image Encoding Rules

Native generation follows model defaults. Custom input geometry and reference
conditioning use DGL tensor operations. See
[Image preprocessing](../../docs/guides/image_preprocessing.md) and
[Image editing](../../docs/guides/edit.md).

The former `image_preprocess` rule field is rejected. Use the DGL execution
endpoint for custom preprocessing.

Any image field accepts:

- a raw base64 string, or
- a data URL such as `data:image/png;base64,...`

Channel expectations:

- `init_image`: native channels (3 or 4); alpha is preserved and applied per model
- `ref_images[]`: native channels (3 or 4); alpha is preserved and applied per model
- `control_image`: 3 channels
- `ip_adapter_image`: 3 channels
- `mask_image`: 1 channel

Models that support RGBA (e.g. Qwen-Image 2.1) use the alpha channel of `init_image`
and `ref_images[]`. RGB-only models drop it, so sending RGBA is safe for every model.

If omitted or null:

- single-image fields clear the corresponding image tensor
- array fields map to an empty C-style array, represented as `pointer = nullptr` and `count = 0`

### Field Mapping Summary

Top-level scalar fields:

| Field | Type |
| --- | --- |
| `prompt` | `string` |
| `negative_prompt` | `string` |
| `clip_skip` | `integer` |
| `width` | `integer` |
| `height` | `integer` |
| `strength` | `number` |
| `seed` | `integer` |
| `batch_count` | `integer` |
| `control_strength` | `number` |
| `control_type` | `string` |
| `ip_adapter_strength` | `number` |
| `embed_image_metadata` | `boolean` |
| `preview` | `string` |
| `preview_interval` | `integer` |

Image fields:

| Field | Type |
| --- | --- |
| `init_image` | `string \| null` |
| `ref_images` | `array<string>` |
| `mask_image` | `string \| null` |
| `control_image` | `string \| null` |
| `ip_adapter_image` | `string \| null` |

LoRA fields:

| Field | Type |
| --- | --- |
| `lora[].path` | `string` |
| `lora[].multiplier` | `number` |
| `lora[].is_high_noise` | `boolean` |

Sampling fields:

| Field | Type |
| --- | --- |
| `sample_params.scheduler` | `string` |
| `sample_params.sample_method` | `string` |
| `sample_params.sample_steps` | `integer \| null` |
| `sample_params.eta` | `number` |
| `sample_params.shifted_timestep` | `integer` |
| `sample_params.custom_sigmas` | `array<number>` |
| `sample_params.flow_shift` | `number` |
| `sample_params.guidance.txt_cfg` | `number` |
| `sample_params.guidance.img_cfg` | `number` |
| `sample_params.guidance.distilled_guidance` | `number` |
| `sample_params.guidance.slg.layers` | `array<integer>` |
| `sample_params.guidance.slg.layer_start` | `number` |
| `sample_params.guidance.slg.layer_end` | `number` |
| `sample_params.guidance.slg.scale` | `number` |

An explicit `null` for `sample_params.sample_steps` clears the inherited step
setting. When custom sigmas are active, their count minus one sets the number of
steps in the schedule.

Other native fields:

| Field | Type |
| --- | --- |
| `hires` | `object` |
| `hires.enabled` | `boolean` |
| `hires.upscaler` | `string` |
| `hires.scale` | `number` |
| `hires.target_width` | `integer` |
| `hires.target_height` | `integer` |
| `hires.steps` | `integer` |
| `hires.denoising_strength` | `number` |
| `hires.custom_sigmas` | `array<number>` |
| `hires.upscale_tile_size` | `integer` |
| `vae_tiling_params` | `object` |
| `vae_tiling_params.enabled` | `boolean` |
| `vae_tiling_params.temporal_tiling` | `boolean` |
| `vae_tiling_params.tile_size_w` | `integer` |
| `vae_tiling_params.tile_size_h` | `integer` |
| `vae_tiling_params.target_overlap` | `number` |
| `vae_tiling_params.rel_size_w` | `number` |
| `vae_tiling_params.rel_size_h` | `number` |
| `vae_tiling_params.extra_tiling_args` | `string` |
| `cache_mode` | `string` |
| `cache_option` | `string` |
| `scm_mask` | `string` |
| `scm_policy_dynamic` | `boolean` |

For `hires.upscaler`, use `Lanczos`, `Nearest`, `Latent`, `Latent (nearest)`, `Latent (nearest-exact)`, `Latent (antialiased)`, `Latent (bicubic)`, `Latent (bicubic antialiased)`, or an `upscalers[].name` value from `GET /sdcpp/v1/capabilities`. Model-backed upscalers are resolved as `--hires-upscalers-dir / (name + ext)` and must live directly in that directory. `hires.custom_sigmas`, when present, overrides the generated second-pass hires sigma schedule; otherwise the hires schedule is trimmed by `hires.denoising_strength`.

HTTP-only output fields:

| Field | Type |
| --- | --- |
| `output_format` | `string` |
| `output_compression` | `integer` |

`webp` at `output_compression` 100, the default, is encoded losslessly; lower values give lossy WebP. `png` is always lossless and `jpeg` always lossy.

### Optional Field Handling

Optional sampling fields may be omitted.

When omitted, backend defaults apply to these fields:

- `sample_params.scheduler`
- `sample_params.sample_method`
- `sample_params.eta`
- `sample_params.flow_shift`
- `sample_params.guidance.img_cfg`

### Preview Interval Semantics

`preview_interval` controls the period (in sample steps) at which preview frames are generated. The default is `1` (every step). Any non-positive values will be clamped to `1`. Note that if `preview` is set to `"none"`, no previews are produced regardless of the interval.

### Completion Result

Example completed job:

```json
{
  "id": "job_01HTXYZABC",
  "kind": "img_gen",
  "status": "completed",
  "created": 1775401200000,
  "started": 1775401203000,
  "completed": 1775401215237,
  "queue_position": 0,
  "result": {
    "output_format": "png",
    "images": [
      {
        "index": 0,
        "b64_json": "iVBORw0KGgoAAA..."
      }
    ]
  },
  "error": null
}
```

### Failure Result

Example failed job:

```json
{
  "id": "job_01HTXYZABC",
  "kind": "img_gen",
  "status": "failed",
  "created": 1775401200000,
  "started": 1775401203000,
  "completed": 1775401204000,
  "queue_position": 0,
  "result": null,
  "error": {
    "code": "generation_failed",
    "message": "generate_image returned empty results"
  }
}
```

### Cancelled Result

Example cancelled job:

```json
{
  "id": "job_01HTXYZABC",
  "kind": "img_gen",
  "status": "cancelled",
  "created": 1775401200000,
  "started": null,
  "completed": 1775401202000,
  "queue_position": 0,
  "result": null,
  "error": {
    "code": "cancelled",
    "message": "job cancelled by client"
  }
}
```

### Submission Errors

`POST /sdcpp/v1/img_gen` may return:

- `202 Accepted` when the job is created
- `400 Bad Request` for an invalid model selection, an unsupported current model mode, or invalid request parameters
- `503 Service Unavailable` when the request uses the current model and the server has none configured
- `429 Too Many Requests` when the job queue is full
- `500 Internal Server Error` for unexpected server exceptions during submission

### `vid_gen`

The following section documents the native async contract for video generation.

#### `POST /sdcpp/v1/vid_gen`

Submits an async video generation job.

Successful submission returns `202 Accepted`.

Example response:

```json
{
  "id": "job_01HTXYZVID",
  "kind": "vid_gen",
  "status": "queued",
  "created": 1775401200000,
  "poll_url": "/sdcpp/v1/jobs/job_01HTXYZVID"
}
```

Response fields:

| Field | Type |
| --- | --- |
| `id` | `string` |
| `kind` | `string` |
| `status` | `string` |
| `created` | `integer` |
| `poll_url` | `string` |

### Request Body

Compared with `img_gen`, the `vid_gen` request body:

- `vid_gen` is a single video sequence job, so `batch_count` is not part of the request schema
- `mask_image`, `control_image`, `control_strength`, `ip_adapter_image`, `ip_adapter_strength`, and `embed_image_metadata` are not part of the request schema
- `ref_images` is accepted for MiniMax-H3 Ref2VA conditioning; other video model families currently ignore it
- `vid_gen` adds `end_image`, `control_frames`, `control_video`, `high_noise_sample_params`, `video_frames`, `fps`, `moe_boundary`, and `vace_strength`

Example:

```json
{
  "prompt": "a cat walking through a rainy alley",
  "negative_prompt": "",
  "clip_skip": -1,
  "width": 832,
  "height": 480,
  "strength": 0.75,
  "seed": -1,
  "video_frames": 33,
  "fps": 16,
  "moe_boundary": 0.875,
  "vace_strength": 1.0,

  "init_image": null,
  "end_image": null,
  "ref_images": [],
  "control_frames": [],

  "sample_params": {
    "scheduler": "discrete",
    "sample_method": "euler",
    "sample_steps": 28,
    "eta": 1.0,
    "custom_sigmas": [],
    "flow_shift": 0.0,
    "guidance": {
      "txt_cfg": 7.0,
      "img_cfg": 7.0,
      "distilled_guidance": 3.5
    }
  },

  "high_noise_sample_params": {
    "sample_steps": -1
  },

  "lora": [],

  "vae_tiling_params": {
    "enabled": false,
    "temporal_tiling": false,
    "tile_size_w": 0,
    "tile_size_h": 0,
    "target_overlap": 0.5,
    "rel_size_w": 0.0,
    "rel_size_h": 0.0,
    "extra_tiling_args": ""
  },

  "cache_mode": "disabled",
  "cache_option": "",
  "scm_mask": "",
  "scm_policy_dynamic": true,

  "preview": "none",
  "preview_interval": 1,

  "output_format": "webm",
  "output_compression": 100
}
```

### Reference Image Rules

- `ref_images` contains reference images for MiniMax-H3 Ref2VA conditioning.
- Images retain request order and correspond to `<Picture 1>`, `<Picture 2>`, and so on in the prompt.
- For MiniMax-H3, non-empty `ref_images` cannot be combined with `init_image` or `end_image`. A conflicting API request fails during generation; the WebUI checks this before submission.
- MiniMax-H3 does not support `control_frames`; leave that array empty.
- Other video model families currently ignore `ref_images`.
- `features_by_mode.vid_gen` does not currently advertise `ref_images`; its absence is not an indication that MiniMax-H3 reference images are unsupported.

See [MiniMax-H3 reference conditioning](../../docs/models/minimax_h3.md#reference-to-audio-video-conditioning) for model requirements and prompt examples.

### LoRA Rules

- The server only accepts explicit LoRA entries from the `lora` field.
- Prompt-embedded `<lora:...>` tags are intentionally unsupported.
- `lora[].is_high_noise` controls whether a LoRA applies only to the high-noise stage.

### Image and Frame Encoding Rules

Any image field accepts:

- a raw base64 string, or
- a data URL such as `data:image/png;base64,...`

Channel expectations:

- `init_image`: 3 channels
- `end_image`: 3 channels
- `ref_images[]`: decoded with native channels, then converted to RGB by MiniMax-H3
- `control_frames[]`: 3 channels

Frame ordering rules:

- `control_frames[]` order is the conditioning frame order
- `control_frames[]` is preserved in request order

### Video File Inputs

`control_video` and each item of `ref_videos` can be a video file instead of
frames: a raw base64 string or a data URL such as `data:video/webm;base64,...`.
The server reads the same formats as `video::load`: AVI with RGB or MJPEG
frames, animated WebP, and WebM whose VP8 frames are all keyframes, plus formats
such as H.264 MP4 through the
[FFmpeg fallback](../../docs/dgl.md#ffmpeg-fallback) when it is available.

- `control_video` is sampled at `fps` (default 16) and keeps at most the
  frame count the model generates for `video_frames` (default 6) after its
  alignment; Wan, for example, aligns 6 to 9. It replaces `control_frames`,
  which is then not read.
- A `ref_videos` file is sampled at 24 fps. Its soundtrack is used when
  `ref_video_audios` has no entry at the same index. A soundtrack the built-in
  readers do not support, such as MP3 in an AVI, needs FFmpeg and otherwise
  fails the request. A WAV in `ref_video_audios` at that index is used instead,
  and the file's soundtrack is not decoded.
- A file that cannot be decoded fails the request.

If omitted or null:

- single-image fields clear the corresponding image tensor
- array fields map to an empty C-style array, represented as `pointer = nullptr` and `count = 0`

### Field Mapping Summary

Top-level scalar fields:

| Field | Type |
| --- | --- |
| `prompt` | `string` |
| `negative_prompt` | `string` |
| `clip_skip` | `integer` |
| `width` | `integer` |
| `height` | `integer` |
| `strength` | `number` |
| `seed` | `integer` |
| `video_frames` | `integer` |
| `fps` | `integer` |
| `moe_boundary` | `number` |
| `vace_strength` | `number` |
| `preview` | `string` |
| `preview_interval` | `integer` |

Image and frame fields:

| Field | Type |
| --- | --- |
| `init_image` | `string \| null` |
| `end_image` | `string \| null` |
| `ref_images` | `array<string>` |
| `control_frames` | `array<string>` |
| `control_video` | `string \| null` |
| `ref_videos` | `array<array<string> \| string>` |

LoRA fields:

| Field | Type |
| --- | --- |
| `lora[].path` | `string` |
| `lora[].multiplier` | `number` |
| `lora[].is_high_noise` | `boolean` |

Sampling fields:

| Field | Type |
| --- | --- |
| `sample_params.scheduler` | `string` |
| `sample_params.sample_method` | `string` |
| `sample_params.sample_steps` | `integer` |
| `sample_params.eta` | `number` |
| `sample_params.custom_sigmas` | `array<number>` |
| `sample_params.flow_shift` | `number` |
| `sample_params.guidance.txt_cfg` | `number` |
| `sample_params.guidance.img_cfg` | `number` |
| `sample_params.guidance.distilled_guidance` | `number` |

High-noise sampling fields:

The two native video stages share the scheduler, flow shift, sampler, eta and
guidance. `high_noise_sample_params.scheduler` and `.flow_shift` are accepted
as aliases for the shared settings. A corresponding `sample_params` field takes
precedence. Request aliases override inherited startup and recipe values, and
`null` clears the inherited shared setting.

The server accepts legacy `high_noise_sample_params.sample_method`, `.eta` and
`.guidance` fields for compatibility. Set these shared values in `sample_params`.
Independent stage settings and timestep shifting require an explicit DGL workflow.

| Field | Type |
| --- | --- |
| `high_noise_sample_params.scheduler` | `string` |
| `high_noise_sample_params.sample_steps` | `integer` |
| `high_noise_sample_params.flow_shift` | `number` |

Other native fields:

| Field | Type |
| --- | --- |
| `vae_tiling_params` | `object` |
| `vae_tiling_params.enabled` | `boolean` |
| `vae_tiling_params.temporal_tiling` | `boolean` |
| `vae_tiling_params.tile_size_w` | `integer` |
| `vae_tiling_params.tile_size_h` | `integer` |
| `vae_tiling_params.target_overlap` | `number` |
| `vae_tiling_params.rel_size_w` | `number` |
| `vae_tiling_params.rel_size_h` | `number` |
| `vae_tiling_params.extra_tiling_args` | `string` |
| `cache_mode` | `string` |
| `cache_option` | `string` |
| `scm_mask` | `string` |
| `scm_policy_dynamic` | `boolean` |

HTTP-only output fields:

| Field | Type |
| --- | --- |
| `output_format` | `string` |
| `output_compression` | `integer` |

For `vid_gen`, `output_format` and `output_compression` control container encoding.
`fps` is request metadata for the generated sequence and is echoed in the completed job result.

Allowed `output_format` values:

- `webm`
- `webp`
- `avi`
- `mp4` with FFmpeg

Output format behavior:

- `output_format` defaults to the first available video format
- `webp` means animated WebP
- `avi` means MJPG AVI
- `webm` uses built-in WebM support when available and otherwise requires FFmpeg; audio also needs a build with Opus support or FFmpeg
- `mp4` uses FFmpeg and returns fragmented H.264/AAC MP4

### Result Payload

Completed jobs return one encoded container payload, not a list of per-frame images.

Result fields:

- `result.b64_json` contains the whole encoded container file as base64
- `result.mime_type` identifies the media type
- `result.output_format` echoes the selected container format
- `result.fps` echoes the effective playback FPS
- `result.frame_count` reports the actual decoded frame count used to build the container

Expected MIME types:

| `output_format` | `mime_type` |
| --- | --- |
| `webm` | `video/webm` |
| `webp` | `image/webp` |
| `avi` | `video/x-msvideo` |
| `mp4` | `video/mp4` |

### Optional Field Handling

Optional sampling fields may be omitted.

When omitted, backend defaults apply to these fields:

- `sample_params.scheduler`
- `sample_params.sample_method`
- `sample_params.eta`
- `sample_params.flow_shift`
- `sample_params.guidance.img_cfg`
- `high_noise_sample_params.scheduler`
- `high_noise_sample_params.flow_shift`

`high_noise_sample_params` may also be omitted entirely.

### Frame Count Semantics

`video_frames` is the requested target length. The core normalizes it according
to the loaded model:

| Model family | Frame alignment | Fixed FPS |
| --- | --- | --- |
| Wan, HunyuanVideo, LingBot | `4n + 1`, round up | Wan 2.2 S2V: 16 |
| LTX | `8n + 1`, round up | None |
| MiniMax-H3 | `17n + 5`, round up, minimum 5 | 24 |

AnimateDiff requires an explicit DGL workflow rather than the native video
generation API.

Wan examples:

- `video_frames = 33` stays `33`
- `video_frames = 34` becomes `37`
- `video_frames = 32` becomes `33`

At 16 FPS, a 5-second target requests 80 frames and aligns to 81 frames for Wan,
or approximately 5.063 seconds. Audio-driven generation and temporal upscaling
can change the final length. Use the completed job's actual decoded `frame_count`
and `fps` for the final playback duration.

### Completion Result

Example completed job:

```json
{
  "id": "job_01HTXYZVID",
  "kind": "vid_gen",
  "status": "completed",
  "created": 1775401200000,
  "started": 1775401203000,
  "completed": 1775401215237,
  "queue_position": 0,
  "result": {
    "output_format": "webm",
    "mime_type": "video/webm",
    "fps": 16,
    "frame_count": 33,
    "b64_json": "GkXfo59ChoEBQveBAULygQRC84EIQo..."
  },
  "error": null
}
```

The response returns the encoded `.webm`, animated `.webp`, or `.avi` container payload directly.

### Failure Result

Example failed job:

```json
{
  "id": "job_01HTXYZVID",
  "kind": "vid_gen",
  "status": "failed",
  "created": 1775401200000,
  "started": 1775401203000,
  "completed": 1775401204000,
  "queue_position": 0,
  "result": null,
  "error": {
    "code": "generation_failed",
    "message": "generate_video returned no results"
  }
}
```

### Cancelled Result

Example cancelled job:

```json
{
  "id": "job_01HTXYZVID",
  "kind": "vid_gen",
  "status": "cancelled",
  "created": 1775401200000,
  "started": null,
  "completed": 1775401202000,
  "queue_position": 0,
  "result": null,
  "error": {
    "code": "cancelled",
    "message": "job cancelled by client"
  }
}
```

### Submission Errors

`POST /sdcpp/v1/vid_gen` may return:

- `202 Accepted` when the job is created
- `400 Bad Request` for an invalid model selection, an unsupported current model mode, invalid request parameters, or an unsupported output format
- `503 Service Unavailable` when the request uses the current model and the server has none configured
- `429 Too Many Requests` when the job queue is full
- `500 Internal Server Error` for unexpected server exceptions during submission

## Media view

`GET /sdcpp/v1/view?root=assets&path=reference.png` serves an image or video
over the configured listener. `root` selects `input` or `assets` in the
server's working directory, or `output` for the directory selected by
`--output-dir` (`output/` in the working directory by default). `path` is a
slash-separated relative path within the selected directory. Supported formats
are PNG, JPEG, GIF, WebP, WebM, MP4, AVI, WAV, MP3, FLAC, and Ogg. The endpoint supports HTTP byte
ranges and sends `Cache-Control: no-store`.

The server returns `403` when access is denied or the server was started with
`--no-media-view`. Unavailable paths, links, and unsupported files return
`404`.

`GET /sdcpp/v1/media-files` lists media files under `input/` and `assets/` in
the server's working directory, up to 10,000 files. Links are skipped. Each
entry in `files` has `root` (`input` or `assets`), a slash-separated `path`, and
`kind` (`image`, `video`, or `audio`). The endpoint returns `403` when media
view is disabled.

### Upload media to the input directory

`POST /sdcpp/v1/media/upload?name=photo.png` stores a raw image, video, or
audio file sent with `Content-Type: application/octet-stream` in
`input/web-uploads/` in the server's working directory. `name` must end in a
supported media extension, and the file header must match that format, using
the same check as `/sdcpp/v1/view`. Only the header is checked, so an upload
that passes is not guaranteed to decode. Uploads are limited to 256 MiB. The
server refuses to write through links: it returns `500` if `input` or
`input/web-uploads` is a link.

The stored name is the sanitized original name followed by a hash of the
content. Uploading the same bytes again reuses the stored file after comparing
its content. The response is `201` for
a new file and `200` for an existing one, with `root` (`input`), `path` (for
example `web-uploads/photo-3f2a9c01b7d4.png`), and `kind` (`image`, `video`,
or `audio`). `root/path` can be used directly as a DGL media path. The
endpoint returns `403` when media view is disabled, `413` for files over the
limit, and `415` when the file header does not match the extension.

### Read a DGL source from media

`POST /sdcpp/v1/media/metadata` accepts a raw image or video with
`Content-Type: application/octet-stream`.
`GET /sdcpp/v1/media/metadata?root=output&path=result.png` applies the same
inspection to a file accessible through media view. Both are limited to
256 MiB.

Both requests read the embedded script without parsing or running it. A
detected script returns `{ "status": "found", "source": "..." }`. The other
statuses are `missing`, `unsupported`, and `invalid`. Malformed media
containers return HTTP 422.

## DGL editor API

These endpoints follow the server's access rules and `--listen-ip`. The server
stores personal scripts in `./dgl` in the working directory unless `--dgl-dir`
is set. Built-in templates are embedded in the server and available through the
read endpoints below.

| Method and path | Request or response |
| --- | --- |
| GET /sdcpp/v1/dgl/scripts | Returns `directory` and `scripts`, an array of relative paths to scripts in the workspace and its subdirectories. |
| GET /sdcpp/v1/dgl/script?name=wan%2Fexample.dgl | Returns the script as `source`. |
| POST /sdcpp/v1/dgl/script | Saves UTF-8 `source` at the relative path `name`, creating missing directories. Pass `previous_source` to update an existing script. A conflict returns HTTP 409. |
| GET /sdcpp/v1/dgl/templates | Returns `templates`, an array of IDs such as `sd/sd1-5-txt2img.dgl`. |
| GET /sdcpp/v1/dgl/template?id=sd%2Fsd1-5-txt2img.dgl | Returns the template as `source`. An unknown ID returns HTTP 404. |
| POST /sdcpp/v1/dgl/jobs | Queues the source with optional named inputs and preview settings. Returns a job ID and `poll_url` with HTTP 202. |
| POST /sdcpp/v1/dgl/models/check | Reports each `# model-source:` declaration in `source` without network access. See [Model file downloads](#model-file-downloads). |
| POST /sdcpp/v1/dgl/downloads | Queues a download of missing declared model files. Returns a `dgl_download` job ID and `poll_url` with HTTP 202. |
| GET /sdcpp/v1/jobs/{id} | Returns job status and progress, plus any error or result with tensor descriptions and inline encoded media |
| POST /sdcpp/v1/jobs/{id}/cancel | Cancels a queued job or requests cancellation of a running job |

Script paths use `/` between folders and end in `.dgl`. The server lists and
opens files within `--dgl-dir` and skips symbolic links and junctions inside it.

To queue a job, send an `application/json` body with the `source` string and an
optional `inputs` object. Supply one entry for each parameter in `fn main(...)`
and use the parameter name as the key. Each entry is an object with `type` and `value`.
For a script without parameters, omit `inputs` or pass an empty object.

- For `"type": "string"`, `value` is a JSON string. It can be empty and
  must not contain NUL.
- For `"type": "bytes"`, `value` is a standard Base64 string with padding
  where required. The script can decode uploaded media with `image::decode`,
  `audio::decode`, or `video::decode`.

This request decodes an uploaded PNG and uses a string input to select the
output format.

```json
{
  "source": "fn main(ref, format) { return image::encode(image::decode(ref), format = format) }",
  "inputs": {
    "ref": {
      "type": "bytes",
      "value": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    },
    "format": {"type": "string", "value": "png"}
  }
}
```

Set the optional `preview` field to `proj`, `tae` or `vae` to receive
intermediate images in the job's `preview` object while the script samples. The
default is `none`. `preview_interval` follows the
[preview interval semantics](#preview-interval-semantics). The `tae` and `vae`
modes use the decoder that the script supplies with
[`preview(decoder=...)`](../../docs/dgl.md#sampling-previews), and fall back to
`proj` without one.

Invalid source, missing or unknown input names, invalid input objects,
incompatible input types, malformed Base64, and invalid preview settings return
HTTP 400 before the job is queued. Errors while running the script, such as
invalid image data inside a valid Base64 input, appear in the job status.

Failed jobs report `error.code` and `error.message`. When execution reports
`out_of_memory`, the message includes the memory failure details available
from the runtime.

Scripts share the component cache and execution settings used for generation.
With `--autodl on`, API-key-authenticated DGL jobs and loopback jobs with a
same-origin `Origin` header can download missing declared models. Files
download one at a time. The job reports `progress.stage = "downloading"` with
byte progress for the current file, including bytes reused from checkpoints.
Its detail shows the file name, prefixed with the file's position, such as
`2/3: name`, when several files are pending. A job whose declared file another
pending download expects with a different `sha256` is rejected with HTTP 409.
Model reads are restricted to the configured model directories. Script writes
are restricted to `--output-dir`, which defaults to `output/` in the server's
working directory.

### Model file downloads

The Web UI uses these endpoints to offer a download button for missing model
files declared by [`# model-source:`](../../docs/dgl.md#model-sources). They
work without `--autodl`, which only controls downloads at the start of a DGL job.

`POST /sdcpp/v1/dgl/models/check` takes an `application/json` body with the
`source` string. It does not access the network:

```json
{
  "download_allowed": true,
  "models": [
    {
      "path": "models/vae/minimax_h3_audio_vae_fp32.safetensors",
      "url": "https://huggingface.co/...",
      "line": 5,
      "state": "missing"
    }
  ]
}
```

| `state` | Meaning |
| --- | --- |
| `present` | The file exists. |
| `missing` | The file is absent and can be downloaded. |
| `no_digest` | The file is absent, and the declaration has no `sha256`, so the server will not download it. |
| `blocked` | The file cannot be downloaded: it is outside the server's model directories, or its host or target directory is not allowed. `reason` explains why. Existence is not reported for paths outside the model directories. |

`download_allowed` is `true` for requests authenticated with a server API key
and for loopback requests that send a same-origin `Origin` header, on a server
built with [OpenSSL support](../../docs/build.md#openssl-support). Otherwise
`download_reason` explains why. A malformed declaration returns HTTP 400.

`POST /sdcpp/v1/dgl/downloads` takes `source` and an optional non-empty `paths`
array of declared paths. Without `paths`, it downloads every `missing` file. The server
downloads only declared files and applies the host, digest and directory checks
from [DGL model downloads](README.md#dgl-model-downloads). Downloads run on their
own queue and do not wait for generation jobs. A request that matches a queued or
running download returns that job instead of queuing another one, including
after the job has finished some of its files. Downloads and
DGL jobs with automatic downloads transfer one file at a time, and each file
uses up to `--download-threads` connections, so that limit applies to the whole
server. Queued requests can include several files, which download in order. A
request waits while another one transfers, and it skips files that the other
request finished. The server reserves each selected file and its `sha256` when it
queues the request. Until the request ends, a download or an automatic-download
DGL job that expects a different `sha256` for the same file is rejected with
HTTP 409. After a download, the server refreshes the model file catalog.

| Status | Meaning |
| --- | --- |
| `202 Accepted` | The response is the download job. Poll `poll_url` and cancel it with the job cancellation endpoint. |
| `400 Bad Request` | The source is invalid, `paths` is empty, or a requested path is undeclared, `no_digest` or `blocked`. |
| `403 Forbidden` | The request is not allowed to download. |
| `501 Not Implemented` | The server was built without HTTPS download support. |
| `409 Conflict` | No selected file is missing, or a pending download expects a different `sha256` for a selected file. |
| `429 Too Many Requests` | The job queue is full. |

The job reports `progress.stage = "downloading"` with byte progress for the
current file and `progress.rate`. The detail has the same format as in DGL
jobs. On success,
`result.paths` lists the requested paths. A failed download reports
`error.code = "download_failed"`.

Cancellation returns the current job status with HTTP 200. A queued job
becomes `cancelled` immediately. A running job sets the `cancel_requested`
flag. Poll the status endpoint until it reports `cancelled`. Execution stops
at a DGL cancellation check, so an operation currently running may have to
finish first. A terminal job returns its current status.

### Encoded DGL results

The existing job result has `type`, `outputs` and `media`. `outputs` retains
the flat tensor descriptions. `media` recognizes a root `{data, mime_type}`
dict or such dicts in the root's named fields. `data` must be DGL `bytes`, and
the supported MIME types are `image/png`, `image/jpeg`, `image/webp`,
`video/webm`, `video/x-msvideo`, `video/mp4`, `audio/wav`, `audio/flac`,
`audio/mpeg` and `audio/mp4`.
Bare bytes, U8 tensors and more deeply nested dicts are not inferred as media.
The name of a root media dict is `result`.

```json
{
  "type": "dict",
  "outputs": [],
  "media": [
    {"name": "cover", "mime_type": "image/png", "b64_json": "..."},
    {"name": "clip", "mime_type": "video/webm", "b64_json": "..."}
  ]
}
```

The script encodes media once. After execution releases the generation lock,
the server converts returned bytes to Base64 once, before publishing
`completed`. Polling returns the stored metadata and inline Base64 media.
An image or video with embedded DGL source also includes
`dgl: { source }` on its media item.

Inline media share a 64 MiB raw-byte budget per job. An item that exceeds the
remaining budget has no `b64_json`; it instead contains
`error: {code: "inline_too_large", message: "..."}`. Other media and tensor
outputs remain available, and any file already written by `media::save`
remains intact. Encoder failures fail the script through the ordinary DGL
execution error path. AVI supports PCM16 audio. FFmpeg supports H.264/AAC
MP4 and VP9/Opus WebM. See [DGL media input and output](../../docs/dgl.md#media-input-and-output).

## Actual generation parameters

Generation responses expose the executed DGL source as `generation_info`,
independently of `embed_image_metadata`. Native async image result items and
OpenAI image items contain each image's source with its resolved seed. Native
video results contain the sequence-wide source. SD API `info.generation_info` is an array
aligned with `info.infotexts` and `info.all_seeds`; the outer `parameters` field
remains the request echo. See [generation metadata](../../docs/guides/generation_metadata.md)
for source semantics and container storage.

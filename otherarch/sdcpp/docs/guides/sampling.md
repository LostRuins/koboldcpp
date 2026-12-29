# Sampling methods and schedulers

DGL versions of the generation examples are linked below. Edit each script's
`var` block and follow the [DGL run instructions](../dgl/README.md).


The sampling method controls how each denoising step updates the image or video
latent. The scheduler chooses the noise levels (sigmas) used across those steps.
Choose both according to the [model guide](../models/README.md) for your checkpoint.

## Usage

For example, using the Stable Diffusion 1.5 checkpoint from the
[quick start](../../README.md#quick-start):

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  -m ..\models\checkpoints\v1-5-pruned-emaonly.safetensors `
  --sampling-method euler_a `
  --scheduler discrete `
  --steps 20 `
  -p "a lovely cat"
```

**Linux/macOS**

```sh
./bin/sd-cli \
  -m ../models/checkpoints/v1-5-pruned-emaonly.safetensors \
  --sampling-method euler_a \
  --scheduler discrete \
  --steps 20 \
  -p "a lovely cat"
```


Run the example from the build directory. See the
[shared command conventions](../models/README.md#example-conventions) for build
layouts and platform-specific syntax.

| CLI option | Purpose |
| --- | --- |
| `--sampling-method NAME` | Select the sampling method. |
| `--scheduler NAME` | Select the sigma scheduler. |
| `--steps N` | Set the number of sampling steps. |
| `--high-noise-steps N` | Set the high-noise stage length for two-stage video models. |
| `--sigmas VALUES_OR_PRESET` | Supply a custom schedule instead of generating one with the scheduler. |
| `--hires-sigmas VALUES_OR_PRESET` | Supply a custom schedule for the highres fix second pass. |

The names below are the exact, case-sensitive CLI values. Run `.\bin\Release\sd-cli.exe --help` on Windows or `./bin/sd-cli --help` on
Linux/macOS to check the options supported by your installed build.

For native server requests, use `sample_params.sample_method` and
`sample_params.scheduler`. See the [server API reference](../../examples/server/api.md)
for request fields and capability discovery.

Native two-stage video generation shares sampling and guidance settings between
the high- and low-noise stages. Use a DGL workflow to give each stage a different
sampler or guidance configuration.

## Sampling methods

| Method | CLI value |
| --- | --- |
| Euler | `euler` |
| Euler ancestral | `euler_a` |
| Heun | `heun` |
| DPM2 | `dpm2` |
| DPM++ 2S ancestral | `dpm++2s_a` |
| DPM++ 2M | `dpm++2m` |
| DPM++ 2M v2 (modified) | `dpm++2mv2` |
| iPNDM | `ipndm` |
| iPNDM V | `ipndm_v` |
| LCM | `lcm` |
| DDIM trailing | `ddim_trailing` |
| TCD | `tcd` |
| RES Multistep | `res_multistep` |
| RES 2S | `res_2s` |
| ER-SDE | `er_sde` |
| Euler CFG++ | `euler_cfg_pp` |
| Euler ancestral CFG++ | `euler_a_cfg_pp` |
| Euler GE (gradient estimation) | `euler_ge` |
| DPM++ 2M SDE | `dpm++2m_sde` |
| DPM++ 2M SDE with Brownian tree noise | `dpm++2m_sde_bt` |
| LMS | `lms` |

## Schedulers

| Scheduler | CLI value |
| --- | --- |
| Discrete | `discrete` |
| Karras | `karras` |
| Exponential | `exponential` |
| AYS | `ays` |
| GITS | `gits` |
| SGM Uniform | `sgm_uniform` |
| Simple | `simple` |
| SmoothStep | `smoothstep` |
| KL Optimal | `kl_optimal` |
| LCM | `lcm` |
| Bong Tangent | `bong_tangent` |
| LTX-2 | `ltx2` |
| Logit Normal | `logit_normal` |
| FLUX.2 | `flux2` |
| FLUX | `flux` |
| Beta | `beta` |
| LLaDA-Image | `llada_image` |

`normal` is accepted as an alias for `discrete`.

## Defaults and model compatibility

Omitting `--sampling-method` and `--scheduler` uses defaults selected for the
model and sampler. A Web UI recipe can supply its own defaults.

- For EDM v-prediction checkpoints, the automatic scheduler is `exponential`.
  Otherwise, the `lcm` and `tcd` samplers default to the `lcm` scheduler, and
  `ddim_trailing` defaults to `simple`. Other samplers use the model's default
  scheduler.
- AYS has reference schedules for SD 1.x, SDXL, and SVD. It is not designed for
  SD 2.x or other model families.
- Model-specific schedules should follow the matching guide, such as
  [FLUX.2](../models/flux2.md), [LTX-2](../models/ltx2.md),
  [Ideogram4](../models/ideogram4.md), or [LLaDA-Image](../models/llada_image.md).
- Some models use specialized sampling paths or schedules, such as
  [SeFi-Image](../models/sefi_image.md). Changing a generic sampler or scheduler
  option may not change that model's behavior.
- For few-step checkpoints or adapters, keep the sampler, step count, guidance,
  and schedule specified in the model guide. See [LCM/LCM-LoRA](../models/lcm.md)
  for an example.

## Image-to-image strength

By default `--strength` is a share of the steps: image-to-image runs the last
`min(floor(steps * strength) + 1, steps)` steps of the schedule, so it keeps one
more sigma than that. On a shifted flow schedule the first of those sigmas can
sit far above the strength, for example at 0.845 for strength 0.3 on the fixed
8-step Qwen Image 2.1 Turbo schedule.

Two keys of `--extra-sample-args` read the strength as a noise level instead.
Both are off by default and apply to flow and diffusion models, including custom
`--sigmas` schedules.

| Key | Effect |
| --- | --- |
| `strength_as_noise_level=true` | Start at the first sigma of the schedule at or below the target sigma of the strength. For flow models the target sigma is the strength, for diffusion models it is `strength / (1 - strength)`. MiniT2I and SenseNova U1.5 start from pure noise and use a fixed target sigma of 1, so they run the whole schedule. A schedule that ends above the target sigma, such as the SeFi-Image schedule at 0.001, runs its last step. Strength 1 runs the whole schedule. |
| `force_first_sigma=true` | With `strength_as_noise_level`, replace that first sigma with the target sigma if it lies above the next sigma of the schedule. Otherwise, for example at strength 0 or below the end of the schedule, the sigma of the schedule stays. |

The strength is checked when the DGL program runs, so these rules also hold when
`--dgl-arg strength=...` changes it in a saved program. For example, add
`--strength 0.5 --extra-sample-args strength_as_noise_level=true,force_first_sigma=true`
to an image-to-image command.

## Custom sigma schedules

`--sigmas` accepts comma-separated noise levels or one of the presets below.
Supply descending values ending in zero when specifying your own schedule, for
example `--sigmas "14.61,7.8,3.5,0.0"`. The values replace the generated schedule;
the number of sampling steps becomes the number of values minus one.

| Preset | Steps | Model guide |
| --- | --- | --- |
| `qwen-image-2.1-turbo` | 8 | [Qwen Image 2.1 Turbo](../models/qwen_image_2.1.md#turbo) |
| `p-h3-image` | 8 | [P-H3-Image](../models/p_h3_image.md) |
| `minimax-h3-image` | 6 | [MiniMax-H3-Image](../models/minimax_h3_image.md) |
| `hyperflow-h3-flash-4` | 4 | [HyperFlow H3 Flash](../models/minimax_h3.md#hyperflow-h3-flash) |
| `hyperflow-h3-flash-6` | 6 | [HyperFlow H3 Flash](../models/minimax_h3.md#hyperflow-h3-flash) |
| `hyperflow-h3-flash-8` | 8 | [HyperFlow H3 Flash](../models/minimax_h3.md#hyperflow-h3-flash) |

`--hires-sigmas` accepts the same format and presets for the highres fix second
pass. Use each preset with the checkpoint and settings in its model guide.

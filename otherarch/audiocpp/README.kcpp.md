# Audio.cpp selective integration

This directory vendors a deliberately small source slice from
[Audio.cpp](https://github.com/0xShug0/audio.cpp). It is not a nested copy of
Audio.cpp and must not import Audio.cpp's GGML, CLI/server, model manager,
converters, tests, or unrelated model implementations.

## Sync boundary

Run the repository script against an Audio.cpp checkout or source snapshot:

```powershell
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component supertonic
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component yue2
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component sheetsage2
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component qwen3_asr
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component audio8_asr
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component sense_asr
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component mms_forced_aligner
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component fish_audio
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component maya1
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component chatterbox
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component chatterbox_turbo
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component kitten_tts2
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component soprano_tts
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component cosyvoice3
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component voxcpm2
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component voxcpm1
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component omnivoice
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component breeze_tts
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component ming3_tts
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component neutts
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component qwen3_tts
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component yue2 -ModelSourcesOnly
```

Sync `ace_music` separately from an Audio.cpp Git checkout with history.
The script exports revision `453520877bd85f59703336fb9ca33ce11ecc8291`
and applies `patches/ace_music.patch` in a temporary directory. It leaves the
source checkout untouched. Use `-GitExecutable` if Git is outside PATH.

```powershell
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio.cpp -Component ace_music -ModelSourcesOnly
```

Sync `tiny_voca` separately from Audio.cpp commit
`f79c88068a37319eaee105108a1941e471dea8a7` in a separate checkout.
This revision includes the optimized waveform head and standalone Dizione
phonemizer. Later revisions depend on a newer shared Unicode framework.
The `all` selection skips this separately pinned model.

```powershell
./tools/sync-audiocpp.ps1 -SourceRoot C:\path\to\audio-f79c8806 -Component tiny_voca -ModelSourcesOnly
```

The script is intentionally additive: it overwrites files in its explicit
manifest but does not delete anything. This makes an upstream refresh safe to
review in Git and prevents a malformed source path from deleting local adapter
or patch files. It also regenerates the small built-in model-spec catalog used
by the selected models; model specs are metadata, not weights.

`-ModelSourcesOnly` skips the full shared-foundation refresh and copies only
the requested model plus the explicit dependency closure in that component's
manifest. Some of those dependencies are shared framework files and may carry
KoboldCpp compatibility patches, so always review and reapply the patches
listed below after a component refresh.

The `upstream` subtree retains Audio.cpp's Apache-2.0 license. KoboldCpp-owned
adapters and compatibility code live outside that subtree. The imported local
snapshot reports `AUDIOCPP_VERSION=dev` and contains no `.git` metadata, so an
exact upstream commit cannot be recorded until a real checkout is supplied.

## Selected scope

- `supertonic`: offline generation through `otherarch/tts_adapter.cpp`, with
  GGUF and safetensors-package discovery, all ten built-in voices, language,
  seed, and the existing WAV/MP3 output path.
- `ace_music` supports ACE Music V1 Flash offline generation with captions,
  optional lyrics, an optional ABC planning stage, and 48 kHz stereo audio.
  One self-contained GGUF supplies all components. Reference audio, streaming
  and batching are unsupported.
- `yue2`: generation through `otherarch/acestep/music_adapter.cpp`. The
  existing planner call stops after ABC/semantic generation and returns a
  self-contained continuation JSON; the render call consumes it and runs NAR
  plus the Oobleck VAE to WAV or MP3. This covers text-to-music and
  score/semantic-prefix continuation, which are the edit controls exposed by
  upstream YuE2. YuE2 does not accept an input waveform.
- `fish_audio`: Fish Audio S2 Pro offline TTS and voice cloning through the
  generic Audio.cpp path in `otherarch/tts_adapter.cpp`. Text, language, seed,
  inline Fish prosody tags, reference audio, and an optional reference
  transcript are supported.
- `maya1`: Maya1 offline TTS/voice design through the same generic adapter.
  KoboldCpp's `instruction` field supplies Maya1's required natural-language
  voice description.
- `chatterbox`: multilingual Chatterbox TTS and zero-shot voice cloning. A
  selected voice-directory WAV/MP3 supplies the mandatory speaker reference;
  exaggeration, guidance, and sampling controls are forwarded to Audio.cpp.
- `chatterbox_turbo`: fast English TTS using its built-in voice and distilled
  two-step S3Gen decoder. Upstream Turbo does not support custom voice cloning.
- `kitten_tts2`: multilingual Kitten TTS 2 with prepared built-in voices and
  optional reference-audio cloning. Cloning requires `reference_text`.
- `soprano_tts`: ultra-lightweight, English-only offline TTS with a fixed
  model voice. It has no voice cloning or instruction-following interface.
- `cosyvoice3`: multilingual zero-shot, cross-lingual, and
  instruction-conditioned TTS. Every request uses a reference recording;
  zero-shot mode additionally uses its transcript.
- `voxcpm2`: multilingual offline TTS, short-reference voice cloning, and
  voice design. KoboldCpp maps its instruction field to VoxCPM2's native
  parenthesized text prefix and supports reference transcripts for ultimate
  cloning.
- `voxcpm1`: the legacy 0.5B multilingual VoxCPM runtime, with offline TTS
  and short-reference cloning. It remains a separate community family because
  its GGUF tensor layout and 16 kHz output differ from VoxCPM2.
- `omnivoice`: massively multilingual offline TTS, optional short-reference
  voice cloning, and instruction-driven voice design. Reference transcripts
  are optional, and VoiceTut-TTS packages use the same runtime.
- `breeze_tts`: English and Chinese BreezeTTS 2 offline generation, free-form
  delivery instructions, voice design, and reference-audio cloning. Cloning
  requires the exact reference transcript. Upstream streaming code remains in
  the synchronized model but is not exposed through KoboldCpp's offline API.
- `ming3_tts`: Ming 3.0 TTS 0.5B multilingual offline generation, free-form
  delivery instructions, voice design, and reference-audio cloning. A
  reference without a transcript uses CAMPPlus speaker-only conditioning;
  adding the exact transcript also enables the acoustic latent prompt.
- `tiny_voca` is an English-only offline CPU model with two built-in voices,
  24 kHz mono output and no external phonemizer or voice cloning.
- `neutts`: NeuTTS 2E English offline generation with nine built-in voices
  and seven fixed emotion tokens. It does not support reference-audio cloning
  or free-form delivery instructions. Upstream streaming remains synchronized
  but is not exposed through KoboldCpp's offline API.
- `qwen3_tts`: Audio.cpp's single-GGUF Qwen3-TTS runtime alongside the legacy
  split-file implementation. The embedded checkpoint selects Base voice
  cloning, CustomVoice packaged speakers, or VoiceDesign instructions. Base
  cloning automatically uses speaker-embedding-only mode when no reference
  transcript is supplied.
- `mms_forced_aligner`: Meta MMS-300M CTC forced alignment for supplied audio
  and transcripts. The native Audio.cpp normalizer supports English and Dutch;
  other languages require caller-provided ASCII romanization.
- Later candidates should be added only when their framework closure is small
  and measurable. Existing KoboldCpp MiniMax H3, ACE-Step, Kokoro, OuteTTS,
  Parler, Dia, and Orpheus implementations are not imported.

The MinGW default and Vulkan DLL targets compile and link with all selected
models. Runtime output for newly imported families still needs validation
with real packages; weights are intentionally not vendored here.

## Adapter contract

Pass a Supertonic GGUF file, or the root of its safetensors package, as the
normal TTS model path. `custom_speaker_voice` accepts `M1` through `M5` and `F1`
through `F5`; speaker seeds 1 through 10 map to the same presets when no custom
voice is supplied.

Pass an [ACE Music V1 Flash GGUF](https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF)
as `--musicllm` alone. The model is identified by its embedded family,
`ace_music`. See the [model license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)
for the terms covering these weights. The GGUF is not distributed with KoboldCpp.

Send a request to `/api/extra/music/generate` for direct audio output.
Leave lyrics empty for instrumental music.

```json
{"caption":"Acoustic piano and brushed drums","duration_sec":15,"seed":42}
```

To reuse a plan, send the same request to `/api/extra/music/prepare` and
pass the returned JSON to `/api/extra/music/generate`. Its `ace_music_plan`
contains the formatted text conditions and 25 Hz semantic codes. Replan
after changing the caption, lyrics, ABC, language, duration or loop depth.
Supply plain ABC in `abc` or set `generate_score=true` to compose a score
when blank. Prepare returns the score as `abc`. Remove `ace_music_plan` before
rendering an edited score, since a saved plan skips semantic generation. You
can change `num_inference_steps` (default 15), `sampler_mode` (`ab3` or
`euler`), `stereo` and `use_mp3` without replanning. `--musiclowvram` runs
the text encoders on CPU and caps decoder tiles at 64 frames. The language
model, diffusion and decoder weights remain resident.

Pass the YuE2 model GGUF as `musicllm_filename` (`--musicllm`) and its VAE GGUF
as `musicvae_filename` (`--musicvae`). KoboldCpp supplies the Qwen tokenizer
from `embd_res/yue2_qwen_tiktoken.embd`; no model-directory sidecars are
required. Music request JSON
accepts `style` (or KoboldCpp's `caption` alias), `lyrics`, `cot`, `abc`,
`semantic_prefix`, `seed`, `guidance_scale`, `num_inference_steps`, and the
`abc_*` / `semantic_*` sampling controls. Arrays such as `semantic_prefix` may
be supplied directly as JSON arrays.

Pass `fish-audio-s2-pro-q8_0.gguf` as the normal TTS model. Plain TTS requires
no other file. For cloning, select a WAV or MP3 from KoboldCpp's voice
directory. Send `reference_text` containing its transcript when available;
otherwise KoboldCpp supplies the adapter's neutral fallback transcript. The
shared `instruction` field is prepended using Fish S2 Pro's native free-form
bracket syntax, so `professional broadcast tone` becomes
`[professional broadcast tone]` before the text.

Pass `maya1-q8_0.gguf` (or `maya1-orig.gguf`) as the normal TTS model. Supply a
voice description with the existing `instruction` request field; when omitted,
KoboldCpp uses a neutral expressive-voice description. KoboldCpp terminates
unpunctuated Maya descriptions with a period because the model can otherwise
leak the description into spoken output, particularly for short utterances.

Pass `chatterbox-q8_0.gguf` as the normal TTS model and start KoboldCpp with a
voice directory. Every Chatterbox TTS request must select a WAV/MP3 reference
using the `voice` field. The model supports `language`, `exaggeration`,
`guidance_scale`, `temperature`, `top_p`, `min_p`, `repetition_penalty`, and
the common seed/output controls.

Pass `chatterbox-turbo-q8_0.gguf` as the normal TTS model. Turbo uses its
built-in English voice, so no voice directory or reference transcript is
needed. Its sampling controls include `temperature`, `top_p`, `top_k`,
`repetition_penalty`, `max_tokens`, and `seed`.

Pass `kitten-tts2-20261021-q8_0.gguf` as the normal TTS model. `voice` selects
a case-sensitive prepared voice such as `Bruno`, `Bella`, or a language voice.
KoboldCpp's standard aliases map `kobo`, `cheery`, `sleepy`, `shouty`, and
`chatty` to Kitten voices `Frank`, `Rosie`, `Willow`, `Otis`, and `Iris`,
respectively.
Alternatively select a WAV/MP3 from the voice directory and provide its exact
transcript in `reference_text` for zero-shot cloning.

Pass `soprano-1.1-80m-q8_0.gguf` (or the BF16 variant) as the normal TTS
model. The GGUF package is self-contained. Soprano produces English speech in
one fixed voice at 32 kHz and accepts `temperature`, `top_p`,
`repetition_penalty`, `eos_bias`, `max_tokens`, and `seed`. Voice selection,
reference audio, language selection, and instructions do not alter its voice.

Pass `cosyvoice3-q8_0.gguf` (or `cosyvoice3-f32.gguf`) as the normal TTS model
and select a WAV/MP3 reference through KoboldCpp's `voice` field. No separate
RKNN files or runtime are needed. `template_name` selects `zero_shot`,
`cross_lingual`, or `instruct`. KoboldCpp selects `zero_shot` when
`reference_text` is present and `cross_lingual` when it is absent. Explicit
zero-shot requests require the exact reference transcript; cross-lingual mode
infers the language from the target text. KoboldCpp's existing `instruction`
field selects `instruct` unless an explicit template was provided. Sampling
controls include `top_k`,
`min_tokens`, `max_tokens`, `num_inference_steps`, and `seed`. Supported target
languages are Chinese, English, Japanese, Korean, German, Spanish, French,
Italian, Russian, and Cantonese.

Pass a VoxCPM2 GGUF such as `voxcpm2-q8_0.gguf` as the normal TTS model.
Plain TTS needs no reference. The existing `instruction` field enables voice
design and is wrapped in VoxCPM2's native parenthesized prefix. Selecting a
WAV/MP3 enables voice cloning; supplying its exact `reference_text` enables
the model's transcript-conditioned ultimate-clone path. Common generation and
memory controls can be sent through `audiocpp_extra_params_json`.

Pass `voxcpm-0.5b-q8_0-audiovae-f16.gguf` for VoxCPM1. It supports plain
offline TTS and reference-audio cloning; provide `reference_text` when
available. VoxCPM1 produces 16 kHz mono output and does not support VoxCPM2
voice-design instructions.

Pass an OmniVoice GGUF package as the normal TTS model. Plain synthesis needs
no reference. Selecting a WAV/MP3 enables 24 kHz voice cloning, with an
optional exact transcript in `reference_text`. KoboldCpp maps its existing
`instruction` field to OmniVoice's native `instruct` voice-design option.
Language selection and advanced diffusion, duration, chunking, and sampling
controls remain available through `audiocpp_extra_params_json`.
Streaming is intentionally not exposed because upstream implements it as
text-chunked event delivery rather than a distinct streaming model runtime.

Load [tiny-voca-orig.gguf](https://huggingface.co/n4ze3m/tiny-voca/blob/main/gguf/tiny-voca-orig.gguf)
with `--ttsmodel`. Use `voice` or `voice_id` to select `M2` (default) or `F2`,
case-insensitively. An explicit `voice_id` takes precedence. Kobo and Shouty
select M2. Cheery, Sleepy and Chatty select F2. The model runs on CPU even
with `--ttsgpu`. Both TTS endpoints accept `speed` (0.25 to 4),
`semitone_shift` (integer from -24 to 24), `pitch_shift` (-1.4 to 1.4 in
log-frequency units), `pitch_range` (0 to 3) and the usual `seed`.

```json
{"input":"Good morning!","voice":"F2","speed":1.1,"seed":42}
```

Pass `neutts-2e-orig.gguf` as the normal TTS model. `voice` or `voice_id`
selects `dave`, `emily`, `greta`, `jo`, `juliette`, `mateo`, `paul`, `sophie`,
or `steven`; the default is `emily`. The `emotion` request option accepts
`angry`, `disgusted`, `sad`, `happy`, `fearful`, `neutral`, or `surprised`.
KoboldCpp aliases `kobo`, `cheery`, `sleepy`, `shouty`, and `chatty` to `paul`,
`emily`, `sophie`, `steven`, and `jo`, respectively. Emotion remains an
independent request option. NeuTTS is English-only and does not consume
reference audio or instructions.

Pass an Audio.cpp Qwen3-TTS GGUF as the normal TTS model. Base checkpoints use
a selected WAV/MP3 reference and its optional exact `reference_text`; when the
transcript is absent KoboldCpp enables Audio.cpp's `x_vector_only_mode` speaker
embedding path. CustomVoice checkpoints accept `aiden`, `serena`, `ono_anna`,
`ryan`, `sohee`, `eric`, `dylan`, `vivian`, or `uncle_fu` through `voice` or
`voice_id`, plus the existing instruction field for style control. VoiceDesign
checkpoints consume that instruction without a reference. All variants produce
24 kHz mono audio and retain Audio.cpp's sampling controls. The legacy
`qwen3-tts` architecture and split-file loader remain available unchanged.

Pass a BreezeTTS 2 GGUF package such as `breeze-tts-2-q8_0.gguf` as the
normal TTS model. KoboldCpp maps its existing `instruction` field to Breeze's
free-form `instruct` option. Selecting a WAV/MP3 enables cloning and requires
its exact transcript in `reference_text`. Plain instruction-conditioned voice
design needs no reference. Breeze produces 24 kHz mono English or Chinese
audio; sampling and memory controls remain available through
`audiocpp_extra_params_json`.

Pass a Ming 3.0 TTS 0.5B GGUF package such as
`ming-3.0-tts-0.5b-q8_0.gguf` as the normal TTS model. Selecting a WAV/MP3
without `reference_text` uses its transcript-free CAMPPlus speaker embedding;
adding the exact transcript also supplies Ming's acoustic latent prefix.
KoboldCpp maps its existing `instruction` field to Ming's `freeform` template
unless `template_name` is supplied explicitly. Ming produces 44.1 kHz mono
audio in Chinese, English, Japanese, Korean, German, French, or Spanish.

Pass `sheetsage2-orig.gguf` through the existing `--transcribemodel` slot to use
music-to-ABC transcription instead of Whisper speech-to-text. Both
`/api/extra/transcribe` and `/v1/audio/transcriptions` return the generated ABC
in their normal `text` field. The convenience `/api/extra/music/transcribe`
alias returns the same score as both `text` and `abc`. That ABC can be passed unchanged to
`/api/extra/music/prepare` for ACE Music or YuE2. For YuE2, `cot=full` retains SheetSage's melody and
harmonic conditioning, while `cot=melody` requests the melody-only path.
SheetSage2 decodes input at 24 kHz and defaults to 1024-row attention tiling to
avoid the model's multi-gigabyte untiled attention allocation. This compatibility
bridge occupies the transcription slot, so Whisper and SheetSage2 cannot both be
resident there at once.

Qwen3-ASR, Audio8-ASR, and SenseVoice GGUF packages use that same
`--transcribemodel` slot and the existing `/api/extra/transcribe` and
`/v1/audio/transcriptions` endpoints. Qwen's existing `prompt` field is passed
as transcription context, while `langcode`/`language` selects a language for
Qwen3-ASR and SenseVoice; omit it or use `auto` for detection. Requests default
to fixed-duration text-only chunking, so no separate Silero VAD or Qwen forced
aligner weights are needed. The JSON endpoints also pass through `max_tokens`,
`audio_chunk_mode`, `audio_chunk_duration_sec`, `keep_tags`, `enable_itn`,
`target_language`, `punc`, and `preserve_punctuation` when a model supports
them. In particular, `keep_tags=true` retains SenseVoice's language, emotion,
and audio-event tags. Only one Whisper, SheetSage2, or Audio.cpp ASR model can
occupy the transcription slot at a time.

Qwen3-ASR word timestamps require a separate Qwen3 Forced Aligner package. Pass
its GGUF with `--transcribealigner`; the recommended upstream package is
`qwen3-forced-aligner-0.6b-q8_0.gguf`. Set `return_timestamps=true` on the
KoboldCpp transcription endpoint to add an OpenAI-compatible `words` array to
its normal JSON response. Each entry contains `word`, `start`, and `end` in
seconds. Timestamp requests default to clamped word spans and
punctuation-preserving transcript text. The aligner does not provide diarization.
The supported alignment languages are English, Chinese, Cantonese, French,
German, Italian, Japanese, Korean, Portuguese, Russian, and Spanish.
Supplying `transcript` together with an explicit `language` aligns that known
text directly against the uploaded audio and bypasses the ASR generation pass.

Alternatively, pass an Audio.cpp MMS-300M Forced Aligner GGUF with
`--transcribealigner`. MMS runs as a separate CTC alignment session: a supplied
`transcript` bypasses ASR, while a timestamp-only request first transcribes with
Qwen3-ASR and then aligns that text against the original audio. Native text
normalization accepts English (`en`/`eng`) and Dutch (`nl`/`nld`). Other
languages require ASCII romanized input with `text_normalization` set to
`pre_romanized`.

## Intentional compatibility changes

- `otherarch/tts_adapter.cpp`: Kitten TTS 2 sessions fall back to CPU when the
  selected KoboldCpp build exposes Vulkan. Its hybrid-Q4 language model produces
  non-finite logits with ggml-vulkan. CUDA remains enabled, and explicit CPU
  operation is unchanged.
- `src/framework/modules/attention/attention_internal.h`: KoboldCpp lowers
  Audio.cpp's optional private CUDA `ggml_mul_mat_pack4` projection to the
  standard portable linear operation. This keeps upstream GGML unchanged.
- `src/models/qwen3_asr/session.cpp`: KoboldCpp accepts an
  `alignment_transcript` request option and routes it directly through the
  already-loaded forced aligner session.

CosyVoice3's RKNN source files are present only because its loader references
the optional execution-plan plumbing. `ENGINE_HAVE_RKNN` is not defined and
KoboldCpp neither includes nor links Rockchip libraries; normal CPU, Vulkan,
and CUDA operation uses the GGML flow implementation.

KoboldCpp owns GGML. Audio.cpp's bundled GGML is never synchronized.

Local changes are marked `// kcpp:` and are summarized in `patches/README.md`.
The integration disables YAML configuration in favor of JSON model packages.
YuE2's unofficial operations are expressed with standard GGML graph operations;
no Audio.cpp GGML patch is carried in KoboldCpp.

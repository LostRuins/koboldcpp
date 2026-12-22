    {"ace_music", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "ace_music",
  "display_name": "ACE Music V1 Flash",
  "description": "Text-conditioned music and singing with a looped hybrid language model, flow-matching DiT and stereo spectral decoder.",
  "category": "audio_generation",
  "status": "experimental",
  "tasks": [
    "music"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "auto"
  ],
  "options": {
    "request": [
      {
        "name": "stop_after",
        "type": "enum",
        "description": "Return a render plan or complete the song.",
        "values": ["semantic", "audio"],
        "default": "audio",
        "required": false
      },
      {
        "name": "lyrics",
        "type": "string",
        "description": "Lyrics with optional section labels; empty selects instrumental music.",
        "required": false
      },
      {
        "name": "duration_sec",
        "type": "float",
        "description": "Requested music duration in seconds.",
        "min": 0.08,
        "max": 600,
        "default": 30,
        "required": false
      },
      {
        "name": "language",
        "type": "string",
        "description": "Lyric language code; auto uses the model's plan, with zxx for instrumental music.",
        "default": "auto",
        "required": false
      },
      {
        "name": "abc",
        "type": "string",
        "description": "ABC score to follow instead of composing one.",
        "required": false
      },
      {
        "name": "generate_score",
        "type": "bool",
        "description": "Generate an ABC score before the music-token stage.",
        "default": false,
        "required": false
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Generation seed.",
        "min": 0,
        "max": 4294967295,
        "default": 42,
        "required": false
      },
      {
        "name": "num_inference_steps",
        "type": "int",
        "description": "Flow solver intervals.",
        "min": 1,
        "default": 15,
        "required": false
      },
      {
        "name": "sampler_mode",
        "type": "enum",
        "description": "Flow integration method.",
        "values": [
          "euler",
          "ab3"
        ],
        "default": "ab3",
        "required": false
      },
      {
        "name": "loop_depth",
        "type": "int",
        "description": "Number of visits to the shared language-model core, each with independent cache state.",
        "min": 1,
        "max": 3,
        "default": 2,
        "required": false
      }
    ],
    "session": [
      {
        "name": "mem_saver",
        "type": "bool",
        "description": "Shortcut for CPU text encoding and waveform decoder tiles capped at 64 latent frames.",
        "default": false,
        "required": false
      },
      {
        "name": "decoder_tile_frames",
        "type": "int",
        "description": "Waveform decoder tile length in latent frames, including its 32-frame context overlap. Smaller tiles reduce activation memory. mem_saver caps this value at 64.",
        "min": 33,
        "max": 128,
        "default": 128,
        "required": false
      },
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Weight storage; native retains package precision.",
        "preset": "weight_type_full",
        "default": "native",
        "required": false
      }
    ],
    "load": []
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/ACE-Music-V1-Flash-GGUF",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "ace_music_v1_flash_q8_0",
      "display_name": "ACE Music V1 Flash Q8_0",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "ACE-Music-V1-Flash-GGUF",
      "files": [
        "ace-music-v1-flash-q8_0.gguf"
      ],
      "default": true
    },
    {
      "id": "ace_music_v1_flash_q4_0",
      "display_name": "ACE Music V1 Flash Q4_0",
      "format": "gguf",
      "precision": "q4_0",
      "target_directory": "ACE-Music-V1-Flash-GGUF",
      "files": [
        "ace-music-v1-flash-q4_0.gguf"
      ]
    },
    {
      "id": "ace_music_v1_flash_f16",
      "display_name": "ACE Music V1 Flash F16",
      "format": "gguf",
      "precision": "f16",
      "target_directory": "ACE-Music-V1-Flash-GGUF",
      "files": [
        "ace-music-v1-flash-f16.gguf"
      ]
    }
  ],
  "dependencies": [],
  "capabilities": {
    "music": [
      "instrumental",
      "lyrics"
    ]
  },
  "ui": {
    "recommended_package": "ace_music_v1_flash_q8_0",
    "tags": [
      "Music",
      "GGUF"
    ],
    "docs": [
      "docs/models/ace_music.md"
    ]
  },
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "language_config": "model:lyric_language.json",
        "lm_config": "model:lm/config.json",
        "lm_tokenizer": "model:lm/tokenizer.json",
        "lm_tokenizer_config": "model:lm/tokenizer_config.json",
        "loop_config": "model:lm/loop/config.json",
        "dit_config": "model:dit/config.json",
        "dit_tokenizer": "model:dit/tokenizer/tokenizer.json",
        "dit_tokenizer_config": "model:dit/tokenizer/tokenizer_config.json",
        "decoder_config": "model:decoder/config.json"
      },
      "tensors": {
        "lm": {
          "source": "weights:",
          "prefix": "lm"
        },
        "loop": {
          "source": "weights:",
          "prefix": "loop"
        },
        "dit": {
          "source": "weights:",
          "prefix": "dit"
        },
        "decoder": {
          "source": "weights:",
          "prefix": "decoder"
        },
        "language": {
          "source": "weights:",
          "prefix": "language"
        }
      }
    }
  ],
  "runtime": {
    "tags": [
      "gguf"
    ]
  }
}
)AUDIOCPP_SPEC"},
    {"ace_step", R"AUDIOCPP_SPEC({
  "family": "ace_step",
  "display_name": "ACE-Step",
  "description": "Open-source ACE-Step 1.5 music generation model for text-to-music and lyrics-to-song workflows across 50+ languages, with editing routes such as cover generation, repainting, continuation, stem extraction, and vocal-to-BGM conversion.",
  "category": "audio_generation",
  "status": "supported",
  "tasks": [
    "music",
    "edit"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "50+ languages"
  ],
  "capabilities": {
    "music": [
      "lyrics"
    ],
    "edit": [
      "prompt_editing"
    ]
  },
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "options": {
    "request": [
      {"name": "route", "type": "enum", "values": ["text2music", "complete", "lego", "extract", "cover", "cover-nofsq", "repaint"], "description": "Generation or editing route.", "required": false, "default": "text2music"},
      {"name": "reference_audio", "type": "string", "description": "WAV path for timbre/style conditioning, independent of source audio. Server paths refer to the server filesystem.", "required": false},
      {"name": "lyrics", "type": "string", "description": "Vocal lyrics.", "required": false},
      {"name": "language", "type": "string", "description": "Vocal language; falls back to text input language, then en.", "required": false},
      {"name": "duration_sec", "type": "float", "description": "Target seconds; non-positive lets the planner choose. Source-locked routes use source duration.", "required": false, "default": -1.0},
      {"name": "seed", "type": "int", "description": "Unsigned 32-bit generation seed; random when omitted.", "required": false},
      {"name": "negative_prompt", "type": "string", "description": "Negative prompt.", "required": false, "default": "NO USER INPUT"},
      {"name": "bpm", "type": "int", "description": "Override planner BPM metadata.", "required": false},
      {"name": "keyscale", "type": "string", "description": "Override planner musical key metadata.", "required": false},
      {"name": "timesignature", "type": "string", "description": "Override planner time signature metadata.", "required": false},
      {"name": "num_inference_steps", "type": "int", "description": "Denoising steps; turbo checkpoints cap this at 8.", "required": false, "default": 8},
      {"name": "guidance_scale", "type": "float", "description": "Diffusion CFG; default 1, or 7 for extract. Ignored by turbo checkpoints.", "required": false},
      {"name": "sampler_mode", "type": "enum", "values": ["euler", "heun"], "description": "Diffusion sampler.", "required": false, "default": "euler"},
      {"name": "shift", "type": "float", "description": "Diffusion schedule shift; default 1, or 3 for extract.", "required": false},
      {"name": "enable_thinking", "type": "bool", "description": "Enable planner thinking where the route and checkpoint support it.", "required": false, "default": true},
      {"name": "lm_temperature", "type": "float", "description": "Planner sampling temperature.", "required": false, "default": 0.85},
      {"name": "lm_guidance_scale", "type": "float", "description": "Planner CFG, independent of diffusion guidance.", "required": false, "default": 2.0},
      {"name": "lm_top_k", "type": "int", "description": "Planner top-k; 0 disables it.", "required": false, "default": 0},
      {"name": "lm_top_p", "type": "float", "description": "Planner nucleus sampling threshold.", "required": false, "default": 0.9},
      {"name": "lm_repetition_penalty", "type": "float", "description": "Planner repetition penalty.", "required": false, "default": 1.0},
      {"name": "track_name", "type": "string", "description": "Target track for lego or extract.", "required": false},
      {"name": "complete_track_classes", "type": "string", "description": "Track class or JSON array of classes for complete.", "required": false},
      {"name": "repainting_start", "type": "float", "description": "Repaint start in seconds; required by repaint route.", "required": false},
      {"name": "repainting_end", "type": "float", "description": "Repaint end in seconds; required by repaint route.", "required": false},
      {"name": "repaint_mode", "type": "enum", "values": ["balanced", "conservative", "aggressive"], "description": "Repaint blend preset; balanced when only strength is supplied.", "required": false},
      {"name": "repaint_strength", "type": "float", "description": "Balanced repaint strength, clamped to 0..1; default 0.5 when a preset is supplied.", "required": false},
      {"name": "audio_cover_strength", "type": "float", "description": "Cover conditioning strength.", "required": false, "default": 1.0},
      {"name": "cover_noise_strength", "type": "float", "description": "Cover conditioning noise strength.", "required": false, "default": 0.0},
      {"name": "retake_seed", "type": "int", "description": "Optional retake seed; -1 clears it.", "required": false},
      {"name": "retake_variance", "type": "float", "description": "Retake noise mixing strength.", "required": false, "default": 0.0},
      {"name": "audio_codes", "type": "string", "description": "ACE semantic code text to bypass planner generation.", "required": false}
    ],
    "session": [
      {"name": "lora", "type": "string", "description": "DiT decoder LoRA/LoKr adapter file or PEFT directory, merged during weight loading.", "required": false},
      {"name": "lora_scale", "type": "float", "description": "Adapter strength multiplied by its metadata scale; zero disables the adapter.", "required": false, "default": 1.0},
      {"name": "weight_type", "type": "enum", "preset": "weight_type_full", "description": "Shared weight storage type.", "required": false, "default": "native"},
      {"name": "dit_weight_type", "type": "enum", "preset": "weight_type_full", "description": "DiT override of weight_type; f16 is promoted to bf16.", "required": false},
      {"name": "dit_attention", "type": "enum", "values": ["auto", "eager", "flash"], "description": "DiT attention; auto selects flash on supported GPUs and eager on CPU.", "required": false, "default": "auto"},
      {"name": "planner_weight_type", "type": "enum", "preset": "weight_type_full", "description": "Planner override of weight_type.", "required": false},
      {"name": "planner_prefix_bucketing", "type": "bool", "description": "Bucket planner CFG attention to the valid prefix; false uses full cache capacity.", "required": false, "default": true},
      {"name": "planner_fused_projections", "type": "bool", "description": "CUDA packed QKV and gate/up projections with fused SwiGLU; may change generated codes. Off unless enabled by cuda_perf; explicit values override the preset.", "required": false},
      {"name": "planner_f16_decode", "type": "bool", "description": "CUDA F16 KV and bucketed decoding for metadata and CFG-off codes. CFG-on code decoding already uses F16 KV. May change generated codes. Off unless enabled by cuda_perf; explicit values override the preset.", "required": false},
      {"name": "planner_independent_cfg_prefill", "type": "bool", "description": "CUDA CFG prefill at each branch's actual prompt length instead of shared left padding; may change generated codes. Off unless enabled by cuda_perf; explicit values override the preset.", "required": false},
      {"name": "text_encoder_weight_type", "type": "enum", "preset": "weight_type_full", "description": "Text encoder override of weight_type.", "required": false},
      {"name": "vae_weight_type", "type": "enum", "preset": "weight_type_full", "description": "VAE override of weight_type.", "required": false},
      {"name": "perf_mode", "type": "enum", "values": ["off", "cuda_perf"], "description": "Performance preset; cuda_perf enables CUDA planner fused projections, F16 decode and independent CFG prefill, and VAE tiles of 1024 frames with 64-frame overlap per side. Can change generated codes and VRAM; does not change weight precision. Explicit options override the preset.", "required": false, "default": "off"},
      {"name": "vae_tile_frames", "type": "int", "description": "VAE tile capacity in latent frames. Unset keeps backend defaults; 1024 with cuda_perf. Explicit values override the preset.", "required": false, "min": 1},
      {"name": "vae_tile_overlap_frames", "type": "int", "description": "VAE overlap per side in latent frames; must be non-negative and less than half the tile capacity. Unset uses backend defaults; 64 with cuda_perf. Explicit values override the preset.", "required": false, "min": 0},
      {"name": "mem_saver", "type": "bool", "description": "Release staged graphs and caches between phases; later requests may rebuild them.", "required": false, "default": false}
    ],
    "load": [
      {"name": "dit_model_path", "type": "enum", "values": ["acestep-v15-turbo", "acestep-v15-base", "acestep-v15-xl-turbo", "acestep-v15-xl-sft"], "description": "DiT variant in the package; must be installed. Omitted selects from the model filename, falling back to acestep-v15-turbo.", "required": false, "default": "acestep-v15-turbo"}
    ]
  },
)AUDIOCPP_SPEC" R"AUDIOCPP_SPEC(  "ui": {
    "recommended_package": "ace_step_turbo_bf16",
    "tags": [
      "Music",
      "Edit",
      "GGUF"
    ],
    "docs": [
      "docs/models/ace_step.md",
      "docs/music_generation.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "ace_step_turbo_q8_0",
      "display_name": "ACE-Step 1.5 Turbo Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "ACE-Step1.5-GGUF",
      "files": [
        "ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-q8_0.gguf"
      ],
      "strip_prefix": "ACE-Step1.5-GGUF"
    },
    {
      "id": "ace_step_turbo_bf16",
      "display_name": "ACE-Step 1.5 Turbo BF16 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "ACE-Step1.5-GGUF",
      "files": [
        "ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-bf16.gguf"
      ],
      "strip_prefix": "ACE-Step1.5-GGUF"
    },
    {
      "id": "ace_step_base_q8_0",
      "display_name": "ACE-Step 1.5 Base Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "ACE-Step1.5-GGUF",
      "files": [
        "ACE-Step1.5-GGUF/base/ace-step-1.5-base-q8_0.gguf"
      ],
      "strip_prefix": "ACE-Step1.5-GGUF"
    },
    {
      "id": "ace_step_base_bf16",
      "display_name": "ACE-Step 1.5 Base BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "ACE-Step1.5-GGUF",
      "files": [
        "ACE-Step1.5-GGUF/base/ace-step-1.5-base-bf16.gguf"
      ],
      "strip_prefix": "ACE-Step1.5-GGUF"
    },
    {
      "id": "ace_step_xl_turbo_bf16",
      "display_name": "ACE-Step 1.5 XL Turbo BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "ACE-Step1.5-GGUF",
      "files": [
        "ACE-Step1.5-GGUF/xl-turbo/ace-step-1.5-xl-turbo-bf16.gguf"
      ],
      "strip_prefix": "ACE-Step1.5-GGUF",
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "CaptainArni/audio.cpp-gguf"
      }
    },
    {
      "id": "ace_step_xl_sft_bf16",
      "display_name": "ACE-Step 1.5 XL SFT BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "ACE-Step1.5-GGUF",
      "files": [
        "ACE-Step1.5-GGUF/xl-sft/ace-step-1.5-xl-sft-bf16.gguf"
      ],
      "strip_prefix": "ACE-Step1.5-GGUF",
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "CaptainArni/audio.cpp-gguf"
      }
    },
    {
      "id": "ace_step_xl_turbo_q8dit",
      "display_name": "ACE-Step 1.5 XL Turbo Q8_0 DiT GGUF (BF16 planner)",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "ACE-Step1.5-GGUF",
      "files": [
        "ACE-Step1.5-GGUF/xl-turbo-q8dit/ace-step-1.5-xl-turbo-q8dit.gguf"
      ],
      "strip_prefix": "ACE-Step1.5-GGUF",
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "CaptainArni/audio.cpp-gguf"
      }
    },
    {
      "id": "ace_step_xl_sft_q8dit",
      "display_name": "ACE-Step 1.5 XL SFT Q8_0 DiT GGUF (BF16 planner)",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "ACE-Step1.5-GGUF",
      "files": [
        "ACE-Step1.5-GGUF/xl-sft-q8dit/ace-step-1.5-xl-sft-q8dit.gguf"
      ],
      "strip_prefix": "ACE-Step1.5-GGUF",
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "CaptainArni/audio.cpp-gguf"
      }
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "dit_turbo_config": "model:acestep-v15-turbo/config.json",
        "dit_base_config": "model:acestep-v15-base/config.json",
        "lm_config": "model:acestep-5Hz-lm-1.7B/config.json",
        "lm_tokenizer_config": "model:acestep-5Hz-lm-1.7B/tokenizer_config.json",
        "lm_vocab": "model:acestep-5Hz-lm-1.7B/vocab.json",
        "lm_merges": "model:acestep-5Hz-lm-1.7B/merges.txt",
        "lm_tokenizer_json": "model:acestep-5Hz-lm-1.7B/tokenizer.json",
        "lm_chat_template": "model:acestep-5Hz-lm-1.7B/chat_template.jinja",
        "text_encoder_config": "model:Qwen3-Embedding-0.6B/config.json",
        "text_encoder_tokenizer_config": "model:Qwen3-Embedding-0.6B/tokenizer_config.json",
        "text_encoder_vocab": "model:Qwen3-Embedding-0.6B/vocab.json",
        "text_encoder_merges": "model:Qwen3-Embedding-0.6B/merges.txt",
        "text_encoder_tokenizer_json": "model:Qwen3-Embedding-0.6B/tokenizer.json",
        "text_encoder_chat_template": "model:Qwen3-Embedding-0.6B/chat_template.jinja",
        "vae_config": "model:vae/config.json"
      },
      "optional_files": {
        "dit_xl_turbo_config": "model:acestep-v15-xl-turbo/config.json",
        "dit_xl_sft_config": "model:acestep-v15-xl-sft/config.json"
      },
      "optional_tensors": {
        "dit_xl_turbo_weights": {
          "source": "weights:",
          "prefix": "dit_xl_turbo_weights"
        },
        "dit_xl_turbo_silence_latent": {
          "source": "weights:",
          "prefix": "dit_xl_turbo_silence_latent"
        },
        "dit_xl_sft_weights": {
          "source": "weights:",
          "prefix": "dit_xl_sft_weights"
        },
        "dit_xl_sft_silence_latent": {
          "source": "weights:",
          "prefix": "dit_xl_sft_silence_latent"
        }
      },
      "tensors": {
        "dit_turbo_weights": {
          "source": "weights:",
          "prefix": "dit_turbo_weights"
        },
        "dit_turbo_silence_latent": {
          "source": "weights:",
          "prefix": "dit_turbo_silence_latent"
        },
        "dit_base_weights": {
          "source": "weights:",
          "prefix": "dit_base_weights"
        },
        "dit_base_silence_latent": {
          "source": "weights:",
          "prefix": "dit_base_silence_latent"
        },
        "lm_weights": {
          "source": "weights:",
          "prefix": "lm_weights"
        },
        "text_encoder_weights": {
          "source": "weights:",
          "prefix": "text_encoder_weights"
        },
        "vae_weights": {
          "source": "weights:",
          "prefix": "vae_weights"
        }
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "dit_turbo_config": "model:acestep-v15-turbo/config.json",
        "dit_base_config": "model:acestep-v15-base/config.json",
        "lm_config": "model:acestep-5Hz-lm-1.7B/config.json",
        "lm_tokenizer_config": "model:acestep-5Hz-lm-1.7B/tokenizer_config.json",
        "lm_vocab": "model:acestep-5Hz-lm-1.7B/vocab.json",
        "lm_merges": "model:acestep-5Hz-lm-1.7B/merges.txt",
        "lm_tokenizer_json": "model:acestep-5Hz-lm-1.7B/tokenizer.json",
        "lm_chat_template": "model:acestep-5Hz-lm-1.7B/chat_template.jinja",
        "text_encoder_config": "model:Qwen3-Embedding-0.6B/config.json",
        "text_encoder_tokenizer_config": "model:Qwen3-Embedding-0.6B/tokenizer_config.json",
        "text_encoder_vocab": "model:Qwen3-Embedding-0.6B/vocab.json",
        "text_encoder_merges": "model:Qwen3-Embedding-0.6B/merges.txt",
        "text_encoder_tokenizer_json": "model:Qwen3-Embedding-0.6B/tokenizer.json",
        "text_encoder_chat_template": "model:Qwen3-Embedding-0.6B/chat_template.jinja",
        "vae_config": "model:vae/config.json"
      },
      "optional_files": {
        "dit_xl_turbo_config": "model:acestep-v15-xl-turbo/config.json",
        "dit_xl_sft_config": "model:acestep-v15-xl-sft/config.json"
      },
      "optional_tensors": {
        "dit_xl_turbo_weights": "model:acestep-v15-xl-turbo/model.safetensors.index.json",
        "dit_xl_turbo_silence_latent": "model:acestep-v15-xl-turbo/silence_latent.safetensors",
        "dit_xl_sft_weights": "model:acestep-v15-xl-sft/model.safetensors.index.json",
        "dit_xl_sft_silence_latent": "model:acestep-v15-xl-sft/silence_latent.safetensors"
      },
      "tensors": {
        "dit_turbo_weights": "model:acestep-v15-turbo/model.safetensors",
        "dit_turbo_silence_latent": "model:acestep-v15-turbo/silence_latent.safetensors",
        "dit_base_weights": "model:acestep-v15-base/model.safetensors",
        "dit_base_silence_latent": "model:acestep-v15-base/silence_latent.safetensors",
        "lm_weights": "model:acestep-5Hz-lm-1.7B/model.safetensors",
        "text_encoder_weights": "model:Qwen3-Embedding-0.6B/model.safetensors",
        "vae_weights": "model:vae/diffusion_pytorch_model.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"audio8_asr", R"AUDIOCPP_SPEC({
  "family": "audio8_asr",
  "display_name": "Audio8-ASR-0.1B",
  "description": "Audio8-ASR-0.1B compact multilingual ASR (en/zh/yue/ja/ko/fr/de): Qwen3-ASR audio encoder with an MLP-tower adapter and an 8-layer Qwen2-style decoder. 30-second offline transcription windows. Checkpoint license: CC-BY-NC-4.0; GGUF conversion is local-only, no public redistribution is approved.",
  "category": "asr",
  "status": "community",
  "tasks": [
    "asr"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "en",
    "zh",
    "yue",
    "ja",
    "ko",
    "fr",
    "de"
  ],
  "capabilities": {
    "asr": []
  },
  "options": {
    "request": [],
    "session": [
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Decoder and adapter weight storage type.",
        "preset": "weight_type_full",
        "required": false,
        "default": "native"
      },
      {
        "name": "audio_encoder_weight_type",
        "type": "enum",
        "description": "Audio encoder weight storage type (quantized storage is rejected for the encoder; already-quantized GGUF tensors load as native).",
        "values": [
          "native",
          "f32",
          "f16"
        ],
        "required": false,
        "default": "native"
      },
      {
        "name": "encoder_graph_arena_mb",
        "type": "int",
        "description": "Audio encoder graph arena size in MB. Must be positive; sufficient capacity depends on the graph.",
        "required": false,
        "min": 1,
        "default": 128
      },
      {
        "name": "projector_graph_arena_mb",
        "type": "int",
        "description": "Adapter (MLP tower + pooling + projector) graph arena size in MB. Must be positive; sufficient capacity depends on the graph.",
        "required": false,
        "min": 1,
        "default": 256
      },
      {
        "name": "prefill_graph_arena_mb",
        "type": "int",
        "description": "Decoder prefill graph arena size in MB. Must be positive; sufficient capacity depends on the graph.",
        "required": false,
        "min": 1,
        "default": 256
      },
      {
        "name": "decode_graph_arena_mb",
        "type": "int",
        "description": "Decoder step decode graph arena size in MB. Must be positive; sufficient capacity depends on the graph.",
        "required": false,
        "min": 1,
        "default": 256
      }
    ],
    "load": []
  },
  "runtime": {
    "tags": [
      "gguf",
      "server",
      "cuda",
      "metal",
      "cpu"
    ]
  },
  "ui": {
    "recommended_package": "audio8_asr_0_1b_q8_0",
    "tags": [
      "ASR",
      "GGUF"
    ],
    "docs": [
      "docs/asr.md",
      "docs/models/audio8_asr.md"
    ],
    "summary": "Audio8-ASR-0.1B compact multilingual offline transcription."
  },
  "package_defaults": {
    "download": {
      "kind": "unsupported",
      "reason": "CC-BY-NC-4.0 checkpoint: convert locally with audiocpp_gguf; no public audio.cpp GGUF distribution is approved."
    }
  },
  "packages": [
    {
      "id": "audio8_asr_0_1b_q8_0",
      "display_name": "Audio8-ASR-0.1B Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Audio8-ASR-0.1B-GGUF",
      "files": [
        "Audio8-ASR-0.1B-GGUF/audio8-asr-0.1b-q8_0.gguf"
      ],
      "strip_prefix": "Audio8-ASR-0.1B-GGUF"
    },
    {
      "id": "audio8_asr_0_1b_f16",
      "display_name": "Audio8-ASR-0.1B F16 GGUF",
      "format": "gguf",
      "precision": "f16",
      "target_directory": "Audio8-ASR-0.1B-GGUF",
      "files": [
        "Audio8-ASR-0.1B-GGUF/audio8-asr-0.1b-f16.gguf"
      ],
      "strip_prefix": "Audio8-ASR-0.1B-GGUF"
    },
    {
      "id": "audio8_asr_0_1b_safetensors",
      "display_name": "Audio8-ASR-0.1B HF Safetensors",
      "format": "safetensors",
      "precision": "bfloat16",
      "target_directory": "Audio8-ASR-0.1B-hf",
      "files": [
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "model.safetensors"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "Audio8/Audio8-ASR-0.1B",
        "revision": "main",
        "gated": false
      }
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "preprocessor_config": "model:preprocessor_config.json"
      },
      "optional_files": {
        "vocab": "model:vocab.json",
        "merges": "model:merges.txt",
        "tokenizer_json": "model:tokenizer.json"
      },
      "tensors": {
        "weights": "weights:"
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "preprocessor_config": "model:preprocessor_config.json"
      },
      "optional_files": {
        "vocab": "model:vocab.json",
        "merges": "model:merges.txt",
        "tokenizer_json": "model:tokenizer.json"
      },
      "tensors": {
        "weights": "model:model.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"breeze_tts", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "breeze_tts",
  "display_name": "BreezeTTS 2",
  "description": "BreezeTTS 2 native GGUF package for instruction-conditioned text-to-speech and prompt-audio voice cloning with T5Gemma text conditioning, Qwen-style acoustic code generation, depth codebook decoding, and Mimi waveform decoding.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts",
    "clone",
    "design"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "zh",
    "en"
  ],
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "dependencies": [],
  "capabilities": {
    "design": [
      "voice_design"
    ],
    "tts": [
      "style_control"
    ],
    "clone": [
      "speaker_reference"
    ]
  },
  "options": {
    "request": [
      {
        "name": "instruct",
        "type": "string",
        "description": "BreezeTTS generation instruction.",
        "required": false,
        "default": "Speak clearly and naturally."
      },
      {
        "name": "reference_text",
        "type": "string",
        "description": "Transcript for prompt/reference audio; required when reference audio codes are used, for either tts or clon.",
        "required": false
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Maximum Unicode codepoints per long-form text chunk; default 600.",
        "required": false,
        "min": 1,
        "default": 600
      },
      {
        "name": "text_chunk_mode",
        "type": "enum",
        "description": "Framework text chunking mode.",
        "values": [
          "default",
          "tag_aware",
          "japanese",
          "endline"
        ],
        "required": false,
        "default": "default"
      },
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum generated BreezeTTS acoustic frames.",
        "required": false,
        "min": 1,
        "default": 1500
      },
      {
        "name": "guidance_scale",
        "type": "float",
        "description": "Classifier-free guidance scale.",
        "required": false,
        "min": 0.0,
        "default": 1.0
      },
      {
        "name": "temperature",
        "type": "float",
        "description": "Backbone first-codebook sampling temperature. Must be > 0.",
        "required": false,
        "min": 0.0,
        "default": 0.9
      },
      {
        "name": "depth_temperature",
        "type": "float",
        "description": "Depth decoder codebook sampling temperature. Must be > 0.",
        "required": false,
        "min": 0.0,
        "default": 0.9
      },
      {
        "name": "top_k",
        "type": "int",
        "description": "Top-k sampling limit; 0 disables top-k filtering. Nonpositive values disable top-k filtering.",
        "required": false,
        "default": 50
      },
      {
        "name": "top_p",
        "type": "float",
        "description": "Positive nucleus sampling cutoff; values >=1 disable nucleus filtering.",
        "required": false,
        "min": 0,
        "default": 1
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Generation seed.",
        "required": false,
        "min": 0,
        "default": 0
      },
      {
        "name": "stream_frames_per_event",
        "type": "int",
        "description": "Maximum generated codec frames per streaming audio event; fixed size with stream_chunk_policy=fixed.",
        "required": false,
        "min": 1,
        "default": 16
      },
      {
        "name": "stream_lookahead_margin",
        "type": "int",
        "description": "Additional trailing codec frames buffered before streaming emission. The decoder is causal; zero minimizes latency.",
        "required": false,
        "min": 0,
        "default": 0
      },
      {
        "name": "stream_chunk_policy",
        "type": "enum",
        "description": "Streaming chunk schedule: grow emits 1, 2, 4, ... frames up to stream_frames_per_event; fixed uses that size from the first event.",
        "values": ["grow", "fixed"],
        "required": false,
        "default": "grow"
      }
    ],
    "session": [
      {
        "name": "weight_type",
        "type": "enum",
        "description": "BreezeTTS matmul weight storage type; default native.",
        "required": false,
        "default": "native",
        "values": [
          "native",
          "f32",
          "f16",
          "bf16",
          "q8_0",
          "q4_0",
          "q4_k"
        ]
      },
      {
        "name": "graph_arena_mb",
        "type": "int",
        "description": "Reusable runtime graph arena size in MiB; default 32.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "weight_context_mb",
        "type": "int",
        "description": "Weight loading context size in MiB; default 4.",
        "required": false,
        "min": 1,
        "default": 4
      },
      {
        "name": "reference_cache_slots",
        "type": "int",
        "description": "Prepared reference-audio cache slots; set 0 to disable reuse.",
        "required": false,
        "min": 0,
        "default": 1
      },
      {
        "name": "attention",
        "type": "enum",
        "description": "Attention lowering; auto probes the backend and falls back to eager on GPUs without a flash kernel (e.g. sm70); default auto.",
        "required": false,
        "values": ["auto", "flash", "eager"],
        "default": "auto"
      },
      {
        "name": "bf16_activations",
        "type": "enum",
        "description": "Reference bf16 activation rounding as the official BreezeTTS 2 inference does it. auto = on for CUDA/HIP/Vulkan and off on Metal, where the cast cost is visible even with the fused round-to-bf16 op (~20% slower AR loop); on/off force it either way. On Metal, on also switches the KV cache to bf16 to match the reference implementation.",
        "required": false,
        "values": ["auto", "on", "off"],
        "default": "auto"
      }
    ],
    "load": []
  },
  "packages": [
    {
      "id": "breeze_tts_2_q4_0",
      "display_name": "BreezeTTS 2 Q4_0 GGUF",
      "default": false,
      "format": "gguf",
      "precision": "q4_0",
      "target_directory": "Breeze-TTS-2-GGUF",
      "files": [
        "Breeze-TTS-2-GGUF/breeze-tts-2-q4_0.gguf"
      ],
      "strip_prefix": "Breeze-TTS-2-GGUF",
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "audio-cpp/audio.cpp-gguf",
        "revision": "main",
        "gated": false
      }
    },
    {
      "id": "breeze_tts_2_q8_0",
      "display_name": "BreezeTTS 2 Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Breeze-TTS-2-GGUF",
      "files": [
        "Breeze-TTS-2-GGUF/breeze-tts-2-q8_0.gguf"
      ],
      "strip_prefix": "Breeze-TTS-2-GGUF",
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "audio-cpp/audio.cpp-gguf",
        "revision": "main",
        "gated": false
      }
    },
    {
      "id": "breeze_tts_2_bf16",
      "display_name": "BreezeTTS 2 BF16 GGUF",
      "default": false,
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "Breeze-TTS-2-GGUF",
      "files": [
        "Breeze-TTS-2-GGUF/breeze-tts-2-bf16.gguf"
      ],
      "strip_prefix": "Breeze-TTS-2-GGUF",
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "audio-cpp/audio.cpp-gguf",
        "revision": "main",
        "gated": false
      }
    }
  ],
  "ui": {
    "recommended_package": "breeze_tts_2_q8_0",
    "tags": [
      "TTS",
      "Clone",
      "Design",
      "GGUF"
    ],
    "docs": [
      "docs/tts.md",
      "docs/gguf.md"
    ]
  },
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config_json": "model:config.json",
        "audio_tokenizer_config_json": "model:audio_tokenizer/config.json",
        "tokenizer_config_json": "model:tokenizer_config.json",
        "tokenizer_json": "model:tokenizer.json"
      },
      "tensors": {
        "model_weights": {
          "source": "weights:",
          "prefix": "model"
        }
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"chatterbox", R"AUDIOCPP_SPEC({
  "family": "chatterbox",
  "display_name": "Chatterbox",
  "description": "Open-source Chatterbox family for expressive TTS and voice conversion, with emotion exaggeration control, fast generation, zero-shot voice cloning, and an integrated multilingual TTS path.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts",
    "clone",
    "vc"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "ar",
    "da",
    "de",
    "el",
    "en",
    "es",
    "fi",
    "fr",
    "hi",
    "it",
    "ko",
    "ms",
    "nl",
    "no",
    "pl",
    "pt",
    "sv",
    "sw",
    "tr"
  ],
  "options": {
    "request": [
      {
        "name": "exaggeration",
        "type": "float",
        "description": "Emotion exaggeration. Captured during clone preparation; changing it on the same prepared session is rejected.",
        "required": false,
        "default": 0.5
      },
      {
        "name": "guidance_scale",
        "type": "float",
        "description": "T3 classifier-free guidance scale. Captured during clone preparation; changing it on the same prepared session is rejected.",
        "required": false,
        "default": 0.5
      },
      {
        "name": "temperature",
        "type": "float",
        "description": "T3 sampling temperature. Captured during clone preparation; changing it on the same prepared session is rejected.",
        "required": false,
        "default": 0.8
      },
      {
        "name": "repetition_penalty",
        "type": "float",
        "description": "T3 repetition penalty. Captured during clone preparation; changing it on the same prepared session is rejected.",
        "required": false,
        "default": 1.2
      },
      {
        "name": "min_p",
        "type": "float",
        "description": "Minimum sampling probability. Captured during clone preparation; changing it on the same prepared session is rejected.",
        "required": false,
        "default": 0.05
      },
      {
        "name": "top_p",
        "type": "float",
        "description": "Nucleus sampling probability. Captured during clone preparation; changing it on the same prepared session is rejected.",
        "required": false,
        "default": 1
      },
      {
        "name": "flow_guidance_scale",
        "type": "float",
        "description": "S3Gen flow guidance scale. Captured during clone preparation; changing it on the same prepared session is rejected.",
        "required": false,
        "default": 0.7
      },
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum generated speech tokens. Captured during clone preparation; changing it on the same prepared session is rejected.",
        "required": false,
        "min": 1,
        "default": 384
      },
      {
        "name": "do_sample",
        "type": "bool",
        "description": "Enable sampling. Captured during clone preparation; changing it on the same prepared session is rejected.",
        "required": false,
        "default": true
      },
      {
        "name": "stop_on_eos",
        "type": "bool",
        "description": "Stop token generation on EOS. Captured during clone preparation; changing it on the same prepared session is rejected.",
        "required": false,
        "default": true
      },
      {
        "name": "num_inference_steps",
        "type": "int",
        "description": "Voice conversion flow steps; max_steps is also accepted.",
        "required": false,
        "min": 1,
        "default": 10
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Sampling seed; omitted chooses a random seed. Captured during clone preparation; changing it on the same prepared session is rejected.",
        "required": false,
        "min": 0,
        "max": 4294967295
      },
      {
        "name": "source_audio",
        "type": "audio_path",
        "description": "Voice conversion source WAV path; overrides audio_input.",
        "required": false
      },
      {
        "name": "target_voice",
        "type": "audio_path",
        "description": "Voice conversion target WAV path; overrides the speaker reference.",
        "required": false
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Framework long-form text chunk size.",
        "required": false,
        "default": 128
      }
    ],
    "session": [
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Weight storage type; defaults to native.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "t3_weight_type",
        "type": "enum",
        "description": "T3 weight storage; inherits weight_type.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "multilingual_t3",
        "type": "enum",
        "description": "Multilingual T3 checkpoint selection.",
        "required": false,
        "values": [
          "v2",
          "v3"
        ],
        "default": "v2"
      },
      {
        "name": "conditionals_cache_slots",
        "type": "int",
        "description": "Cached speaker conditionals; zero disables reuse.",
        "required": false,
        "min": 0,
        "default": 1
      },
      {
        "name": "mem_saver",
        "type": "bool",
        "description": "Release staged runtime components.",
        "required": false,
        "default": false
      },
      {
        "name": "encoder_condition_samples",
        "type": "int",
        "description": "Maximum reference samples for the T3 tokenizer; the voice encoder still consumes the full 16 kHz reference.",
        "required": false,
        "default": 96000
      },
      {
        "name": "decoder_condition_samples",
        "type": "int",
        "description": "S3Gen reference sample limit at 24 kHz.",
        "required": false,
        "default": 240000
      },
      {
        "name": "t3_speech_cond_prompt_len",
        "type": "int",
        "description": "T3 reference speech prompt token limit.",
        "required": false,
        "default": 150
      }
    ],
    "load": []
  },
  "capabilities": {
    "clone": [
      "speaker_reference"
    ],
    "vc": [
      "speaker_reference"
    ]
  },
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "ui": {
    "recommended_package": "chatterbox_q8_0",
    "tags": [
      "TTS",
      "Clone",
      "VC",
      "GGUF"
    ],
    "docs": [
      "docs/tts.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "chatterbox_q8_0",
      "display_name": "Chatterbox Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Chatterbox-GGUF",
      "files": [
        "Chatterbox-GGUF/chatterbox-q8_0.gguf"
      ],
      "strip_prefix": "Chatterbox-GGUF"
    },
    {
      "id": "chatterbox_f16",
      "display_name": "Chatterbox F16 GGUF",
      "format": "gguf",
      "precision": "f16",
      "target_directory": "Chatterbox-GGUF",
      "files": [
        "Chatterbox-GGUF/chatterbox-f16.gguf"
      ],
      "strip_prefix": "Chatterbox-GGUF"
    },
    {
      "id": "chatterbox_safetensors",
      "display_name": "Chatterbox Safetensors",
      "format": "safetensors",
      "precision": "native",
      "target_directory": "chatterbox",
      "files": [
        "ve.safetensors",
        "t3_cfg.safetensors",
        "s3gen.safetensors",
        "tokenizer.json",
        "grapheme_mtl_merged_expanded_v1.json",
        "Cangjie5_TC.json",
        "conds.pt",
        "t3_mtl23ls_v2.safetensors",
        "t3_mtl23ls_v3.safetensors"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "ResembleAI/chatterbox"
      }
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "english_tokenizer": "model:tokenizer.json",
        "multilingual_tokenizer": "model:grapheme_mtl_merged_expanded_v1.json",
        "cangjie_mapping": "model:Cangjie5_TC.json",
        "builtin_conditionals": "model:conds.pt"
      },
      "tensors": {
        "voice_encoder_weights": {
          "source": "weights:",
          "prefix": "voice_encoder"
        },
        "s3gen_weights": {
          "source": "weights:",
          "prefix": "s3gen"
        },
        "t3_english_weights": {
          "source": "weights:",
          "prefix": "t3_english"
        },
        "t3_multilingual_v2_weights": {
          "source": "weights:",
          "prefix": "t3_multilingual_v2"
        },
        "t3_multilingual_v3_weights": {
          "source": "weights:",
          "prefix": "t3_multilingual_v3"
        }
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "english_tokenizer": "model:tokenizer.json",
        "multilingual_tokenizer": "model:grapheme_mtl_merged_expanded_v1.json",
        "cangjie_mapping": "model:Cangjie5_TC.json",
        "builtin_conditionals": "model:conds.pt"
      },
      "tensors": {
        "voice_encoder_weights": "model:ve.safetensors",
        "s3gen_weights": "model:s3gen.safetensors",
        "t3_english_weights": "model:t3_cfg.safetensors",
        "t3_multilingual_v2_weights": "model:t3_mtl23ls_v2.safetensors",
        "t3_multilingual_v3_weights": "model:t3_mtl23ls_v3.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"chatterbox_turbo", R"AUDIOCPP_SPEC({
  "family": "chatterbox_turbo",
  "display_name": "Chatterbox Turbo",
  "description": "Resemble AI's distilled 350M Chatterbox Turbo: GPT2 T3 backbone, GPT2 BPE tokenizer, and a 2-step meanflow S3Gen decoder for fast English TTS with a built-in voice.",
  "category": "tts",
  "status": "testing",
  "tasks": [
    "tts"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "en"
  ],
  "capabilities": {},
  "options": {
    "request": [
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum generated tokens; legacy max_new_tokens remains accepted.",
        "required": false,
        "min": 0,
        "default": 1000
      },
      {
        "name": "temperature",
        "type": "float",
        "description": "T3 sampling temperature.",
        "required": false,
        "default": 0.8
      },
      {
        "name": "top_p",
        "type": "float",
        "description": "T3 nucleus sampling cutoff.",
        "required": false,
        "default": 0.95
      },
      {
        "name": "top_k",
        "type": "int",
        "description": "T3 top-k sampling limit.",
        "required": false,
        "min": 0,
        "default": 1000
      },
      {
        "name": "repetition_penalty",
        "type": "float",
        "description": "T3 token repetition penalty.",
        "required": false,
        "default": 1.2
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Generation seed.",
        "required": false,
        "min": 0,
        "max": 4294967295,
        "default": 0
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Maximum characters per text chunk; must be positive.",
        "required": false,
        "min": 1,
        "default": 128
      }
    ],
    "session": [],
    "load": []
  },
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "ui": {
    "recommended_package": "chatterbox_turbo_q8_0",
    "tags": [
      "TTS",
      "GGUF"
    ],
    "docs": [
      "docs/models/chatterbox_turbo.md",
      "docs/tts.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "chatterbox_turbo_q8_0",
      "display_name": "Chatterbox Turbo Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Chatterbox-Turbo-GGUF",
      "files": [
        "Chatterbox-Turbo-GGUF/chatterbox-turbo-q8_0.gguf"
      ],
      "strip_prefix": "Chatterbox-Turbo-GGUF"
    },
    {
      "id": "chatterbox_turbo_f16",
      "display_name": "Chatterbox Turbo F16 GGUF",
      "format": "gguf",
      "precision": "f16",
      "target_directory": "Chatterbox-Turbo-GGUF",
      "files": [
        "Chatterbox-Turbo-GGUF/chatterbox-turbo-f16.gguf"
      ],
      "strip_prefix": "Chatterbox-Turbo-GGUF"
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "tokenizer_vocab": "model:chatterbox_turbo_vocab.json",
        "tokenizer_merges": "model:chatterbox_turbo_merges.txt",
        "tokenizer_special_tokens": "model:chatterbox_turbo_special_tokens.json"
      },
      "tensors": {
        "t3_turbo_weights": {
          "source": "weights:",
          "prefix": "t3"
        },
        "builtin_conditionals_turbo": {
          "source": "weights:",
          "prefix": "conds"
        },
        "s3gen_weights": {
          "source": "weights:",
          "prefix": "s3gen"
        }
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"cosyvoice3", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "cosyvoice3",
  "display_name": "CosyVoice3",
  "description": "Fun-CosyVoice3 native GGUF package for zero-shot, cross-lingual, and instruction-conditioned text-to-speech using CosyVoice3 speech-token AR generation, causal masked flow mel decoding, CAM++ speaker conditioning, and causal HiFT waveform decoding.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts",
    "clone"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "zh",
    "en",
    "ja",
    "ko",
    "de",
    "es",
    "fr",
    "it",
    "ru",
    "yue"
  ],
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "dependencies": [],
  "capabilities": {
    "tts": [
      "speaker_reference",
      "style_control"
    ],
    "clone": [
      "speaker_reference"
    ]
  },
  "options": {
    "request": [
      {
        "name": "template_name",
        "type": "enum",
        "description": "CosyVoice3 request template.",
        "required": false,
        "values": [
          "zero_shot",
          "cross_lingual",
          "instruct"
        ],
        "default": "zero_shot"
      },
      {
        "name": "reference_text",
        "type": "string",
        "description": "Transcript for the prompt audio.",
        "required": false
      },
      {
        "name": "instruct",
        "type": "string",
        "description": "Instruction text for instruct mode.",
        "required": false
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Maximum Unicode codepoints per long-form text chunk; default 600.",
        "required": false,
        "min": 1,
        "default": 600
      },
      {
        "name": "text_chunk_mode",
        "type": "enum",
        "description": "Framework text chunking mode.",
        "values": [
          "default",
          "tag_aware",
          "japanese",
          "endline"
        ],
        "required": false,
        "default": "default"
      },
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum generated speech tokens; -1 (default) selects 20 times the target text token count. Explicit limits must be positive.",
        "required": false,
        "min": -1,
        "default": -1
      },
      {
        "name": "min_tokens",
        "type": "int",
        "description": "Minimum generated speech tokens before stop is accepted; -1 (default) selects twice the target text token count. Must not exceed the resolved maximum.",
        "required": false,
        "min": -1,
        "default": -1
      },
      {
        "name": "top_k",
        "type": "int",
        "description": "AR speech-token top-k sampling limit; default 25.",
        "required": false,
        "min": 1,
        "default": 25
      },
      {
        "name": "num_inference_steps",
        "type": "int",
        "description": "Flow decoder Euler steps; default 10.",
        "required": false,
        "min": 1,
        "default": 10
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Generation seed.",
        "required": false,
        "min": 0,
        "default": 1986
      }
    ],
    "session": [
      {
        "name": "lora",
        "type": "path",
        "description": "PEFT adapter with adapter_config.json, or native lora_weights with config.json and speech_embedding/llm_decoder sidecars. Checkpoints may use safetensors or PyTorch containers.",
        "required": false
      },
      {
        "name": "lora_scale",
        "type": "float",
        "description": "Multiplier for the adapter's alpha/r scaling; default 1. Full-weight replacements are not scaled.",
        "required": false,
        "default": 1.0
      },
      {
        "name": "weight_type",
        "type": "enum",
        "description": "CosyVoice3 matmul weight storage type; default native.",
        "required": false,
        "default": "native",
        "values": [
          "native",
          "f32",
          "f16",
          "bf16",
          "q8_0",
          "q4_0",
          "q4_k"
        ]
      },
      {
        "name": "graph_arena_mb",
        "type": "int",
        "description": "Reusable runtime graph arena size in MiB; default 1024.",
        "required": false,
        "min": 1,
        "default": 1024
      },
      {
        "name": "weight_context_mb",
        "type": "int",
        "description": "Weight loading context size in MiB; default 2048.",
        "required": false,
        "min": 1,
        "default": 2048
      },
      {
        "name": "reference_cache_slots",
        "type": "int",
        "description": "Prepared reference-audio cache slots; set 0 to disable reuse.",
        "required": false,
        "min": 0,
        "default": 4
      },
      {
        "name": "mem_saver",
        "type": "bool",
        "description": "Release cached runtime graphs after each request to reduce peak VRAM; default false.",
        "required": false,
        "default": false
      },
      {
        "name": "exec_plan",
        "type": "string",
        "description": "JSON object of component execution plans. Component: flow. Each plan accepts impl, backend, artifacts, and params. impl is default/ggml/rknn. GGML keeps the session backend. RKNN requires artifacts.main, a comma-separated ladder of estimator engines compiled one per sequence length (tools/rknn/prepare_cosyvoice3_rknn_flow.py), and ENGINE_ENABLE_RKNN; omit backend. An utterance longer than the largest engine runs the CPU graph. Neither implementation takes params.",
        "required": false,
        "default": "{}"
      }
    ],
    "load": []
  },
  "packages": [
    {
      "id": "cosyvoice3_q8_0",
      "display_name": "CosyVoice3 Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "CosyVoice3-GGUF",
      "files": [
        "CosyVoice3-GGUF/cosyvoice3-q8_0.gguf"
      ],
      "strip_prefix": "CosyVoice3-GGUF",
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "audio-cpp/audio.cpp-gguf",
        "revision": "main",
        "gated": false
      }
    },
    {
      "id": "cosyvoice3_f32",
      "display_name": "CosyVoice3 F32 GGUF",
      "default": false,
      "format": "gguf",
      "precision": "f32",
      "target_directory": "CosyVoice3-GGUF",
      "files": [
        "CosyVoice3-GGUF/cosyvoice3-f32.gguf"
      ],
      "strip_prefix": "CosyVoice3-GGUF",
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "audio-cpp/audio.cpp-gguf",
        "revision": "main",
        "gated": false
      }
    }
  ],
  "ui": {
    "recommended_package": "cosyvoice3_q8_0",
    "tags": [
      "TTS",
      "Clone",
      "GGUF"
    ],
    "docs": [
      "docs/tts.md",
      "docs/gguf.md"
    ]
  },
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "cosyvoice3_yaml": "model:cosyvoice3.yaml",
        "qwen_config": "model:CosyVoice-BlankEN/config.json",
        "tokenizer_config": "model:CosyVoice-BlankEN/tokenizer_config.json",
        "vocab_json": "model:CosyVoice-BlankEN/vocab.json",
        "merges_txt": "model:CosyVoice-BlankEN/merges.txt"
      },
      "tensors": {
        "llm_weights": {
          "source": "weights:",
          "prefix": "llm"
        },
        "flow_weights": {
          "source": "weights:",
          "prefix": "flow"
        },
        "hift_weights": {
          "source": "weights:",
          "prefix": "hift"
        },
        "campplus_weights": {
          "source": "weights:",
          "prefix": "campplus"
        },
        "speech_tokenizer_weights": {
          "source": "weights:",
          "prefix": "speech_tokenizer"
        },
        "blank_en_weights": {
          "source": "weights:",
          "prefix": "blank_en"
        }
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"fish_audio", R"AUDIOCPP_SPEC({
  "family": "fish_audio",
  "display_name": "Fish Audio S2 Pro",
  "description": "Fish Audio S2 Pro text-to-speech model for expressive speech across 80+ languages, with automatic language handling, inline prosody/emotion controls, and rapid voice cloning from short reference samples.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts",
    "clone"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "80+ languages"
  ],
  "capabilities": {
    "clone": [
      "speaker_reference"
    ]
  },
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "options": {
    "request": [
      {
        "name": "reference_text",
        "type": "string",
        "description": "Reference transcript; required with inline reference audio.",
        "required": false
      },
      {
        "name": "multi_reference_cond",
        "type": "string",
        "description": "Fish Audio ordered JSON array of reference conditioning pairs for one generated speaker: [{\"audio\":\"ref1.wav\",\"text\":\"Transcript one.\"},{\"audio\":\"ref2.wav\",\"text\":\"Transcript two.\"}]. This is not a multi-speaker dialogue routing option.",
        "required": false
      },
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum Fish Audio semantic tokens to generate; default 1024. Zero selects the default token budget.",
        "required": false,
        "min": 0,
        "default": 1024
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Maximum characters per generated text chunk; default 200.",
        "required": false,
        "min": 1,
        "default": 200
      },
      {
        "name": "text_chunk_mode",
        "type": "enum",
        "description": "Framework text chunking mode; default word_budget.",
        "preset": "text_chunk_mode_full",
        "required": false,
        "default": "word_budget"
      },
      {
        "name": "top_p",
        "type": "float",
        "description": "Top-p sampling value in (0, 1]; default 0.8.",
        "required": false,
        "min": 0.0,
        "max": 1.0,
        "default": 0.8
      },
      {
        "name": "top_k",
        "type": "int",
        "description": "Top-k sampling value; default 30.",
        "required": false,
        "min": 1,
        "default": 30
      },
      {
        "name": "temperature",
        "type": "float",
        "description": "Semantic-token sampling temperature in (0, 2); default 0.8.",
        "required": false,
        "min": 0.0,
        "max": 2.0,
        "default": 0.8
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Sampling seed for reproducible output; omitted uses a random seed.",
        "required": false,
        "min": 0
      }
    ],
    "session": [
      {
        "name": "lora",
        "type": "path",
        "description": "Prepared Fish Speech adapter checkpoint; merged into slow/fast decoder and embedding weights at session creation. Codec weights are unchanged.",
        "required": false
      },
      {
        "name": "lora_scale",
        "type": "float",
        "description": "Multiplier for the adapter's alpha/r scaling; default 1.",
        "required": false,
        "default": 1.0
      },
      {
        "name": "mem_saver",
        "type": "bool",
        "description": "Release cached AR runtime graphs after each request; default false.",
        "required": false,
        "default": false
      },
      {
        "name": "reference_cache_slots",
        "type": "int",
        "description": "Prepared reference-audio cache slots; default 1.",
        "required": false,
        "min": 0,
        "default": 1
      },
      {
        "name": "weight_type",
        "type": "enum",
        "description": "AR matmul weight storage type; default native.",
        "preset": "weight_type_full",
        "required": false,
        "default": "native"
      },
      {
        "name": "codec_weight_type",
        "type": "enum",
        "description": "Codec conv/matmul weight storage type; default native.",
        "preset": "weight_type_codec_q8",
        "required": false,
        "default": "native"
      },
      {
        "name": "codec_encoder_bf16_compute",
        "type": "bool",
        "description": "Use BF16 reference-encoder arithmetic on CUDA with F16/BF16 codec weights; default false. Decoding is unchanged.",
        "required": false,
        "default": false
      },
      {
        "name": "ar_graph_arena_mb",
        "type": "int",
        "description": "AR runtime graph arena size in MiB; default 512.",
        "required": false,
        "min": 1,
        "default": 512
      },
      {
        "name": "ar_weight_context_mb",
        "type": "int",
        "description": "AR weight context size in MiB; default 32.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "codec_graph_arena_mb",
        "type": "int",
        "description": "Codec encode/decode graph arena size in MiB; default 512.",
        "required": false,
        "min": 1,
        "default": 512
      },
      {
        "name": "codec_weight_context_mb",
        "type": "int",
        "description": "Codec weight context size in MiB; default 32.",
        "required": false,
        "min": 1,
        "default": 32
      }
    ],
    "load": []
  },
  "ui": {
    "recommended_package": "fish_audio_s2_pro_q8_0",
    "tags": [
      "TTS",
      "Clone",
      "GGUF"
    ],
    "docs": [
      "docs/tts.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "fish_audio_s2_pro_q8_0",
      "display_name": "Fish Audio S2 Pro Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Fish-Audio-S2-Pro-GGUF",
      "files": [
        "Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf"
      ],
      "strip_prefix": "Fish-Audio-S2-Pro-GGUF"
    },
    {
      "id": "fish_audio_s2_pro_bf16",
      "display_name": "Fish Audio S2 Pro BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "Fish-Audio-S2-Pro-GGUF",
      "files": [
        "Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-bf16.gguf"
      ],
      "strip_prefix": "Fish-Audio-S2-Pro-GGUF"
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "tokenizer_json": "model:tokenizer.json"
      },
      "tensors": {
        "model_weights": {
          "source": "weights:",
          "prefix": "model_weights"
        },
        "codec_weights": {
          "source": "weights:",
          "prefix": "codec_weights"
        }
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "config": "model:config.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "tokenizer_json": "model:tokenizer.json"
      },
      "tensors": {
        "model_weights": "model:model_audio_cpp.safetensors.index.json",
        "codec_weights": "model:codec.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"kitten_tts2", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "kitten_tts2",
  "display_name": "Kitten TTS 2",
  "description": "Native multilingual Kitten TTS 2 Qwen3 speech generation, S3 meanflow decoder, and reference-audio voice cloning.",
  "category": "tts",
  "status": "experimental",
  "tasks": [
    "tts",
    "clone"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "en",
    "ar",
    "zh",
    "fr",
    "de",
    "hi",
    "it",
    "pt",
    "ru",
    "es",
    "nl",
    "id",
    "ja",
    "ko",
    "pl",
    "tr"
  ],
  "runtime": {
    "tags": [
      "gguf",
      "cpu"
    ]
  },
  "capabilities": {
    "tts": [
      "built_in_voices",
      "long_form"
    ],
    "clone": [
      "speaker_reference"
    ]
  },
  "options": {
    "request": [
      {
        "name": "voice_id",
        "type": "enum",
        "values": [
          "Bella",
          "Jasper",
          "Luna",
          "Bruno",
          "Rosie",
          "Hugo",
          "Kiki",
          "Leo",
          "Matthew",
          "Elliot",
          "Willow",
          "Dolores",
          "Victor",
          "Dante",
          "Alfred",
          "Saoirse",
          "Claire",
          "Raven",
          "Marcus",
          "Herbert",
          "Diana",
          "Laurence",
          "Maeve",
          "Walter",
          "Edith",
          "Miles",
          "Grace",
          "Reginald",
          "Iris",
          "Frank",
          "Serena",
          "Julian",
          "Eleanor",
          "Otis",
          "Vincent",
          "Martha",
          "Sable",
          "Victoria",
          "PreparedBruno",
          "Arabic",
          "Chinese",
          "French",
          "German",
          "Hindi",
          "Italian",
          "Portuguese",
          "Russian",
          "Spanish",
          "AirportAnnouncer",
          "ArabicChildSchool",
          "ArabicFalconer",
          "ArabicMother",
          "ArabicNews",
          "AudiobookNarratorFemale",
          "BoredTeenager",
          "CalmHostageNegotiator",
          "ChineseKidSpringFestival",
          "ChineseLivestreamSeller",
          "ChineseNewsCctv",
          "ChineseXianxiaMaster",
          "DutchBaker",
          "DutchGrandpaStory",
          "DutchWeatherPresenter",
          "FairytaleNarratorWhimsical",
          "FrenchDocumentary",
          "FrenchGrandmereRecette",
          "FrenchTeacher",
          "FrenchWaiter",
          "GermanKidBirthday",
          "GermanKneipe",
          "GermanProfessor",
          "GermanTrainAnnouncement",
          "GrandmaBedtimeStory",
          "GriefEulogy",
          "HindiBollywoodDrama",
          "HindiCollegeFriends",
          "HindiDadiKahani",
          "HindiYogaTeacher",
          "IndonesianNewsAnchor",
          "IndonesianTourGuide",
          "ItalianChildSchool",
          "ItalianFashionDesigner",
          "ItalianFootballFan",
          "ItalianGondolier",
          "ItalianNonnaKitchen",
          "ItalianOperaTenor",
          "JapaneseAnimeHeroine",
          "JapaneseGrandma",
          "JapaneseSalarymanApology",
          "JapaneseTrainConductor",
          "KoreanGrandpaAdvice",
          "KoreanKdramaConfession",
          "KoreanNewsAnchor",
          "LittleGirlExplaining",
          "NervousFirstDate",
          "NewsAnchorFemale",
          "PilotCabinAnnouncement",
          "PolishBabciaPierogi",
          "PolishMountainGuide",
          "PolishNewsAnchor",
          "PolishPoetryStudent",
          "PortugueseBeach",
          "PortugueseBusiness",
          "PortugueseFado",
          "PortugueseGrandpaFarm",
          "PortugueseKidFutebol",
          "PortugueseNewsAnchor",
          "RussianBabushka",
          "RussianFairyTale",
          "RussianHockeyCheer",
          "RussianLiteratureTeacher",
          "RussianSpaceControl",
          "RussianTaxiDriver",
          "SarcasticCoworker",
          "SchoolboyPresentation",
          "SpanishAbuela",
          "SpanishBreakupSad",
          "SpanishChildCuento",
          "SpanishNews",
          "SpanishTango",
          "TurkishFisherman",
          "TurkishGrandmaCooking",
          "TurkishNewsAnchor",
          "WeatherPresenterCheerful"
        ],
        "required": false,
        "default": "Bruno",
        "description": "Prepared voice name available in the loaded package. A supplied reference clip takes precedence."
      },
      {
        "name": "preset",
        "type": "enum",
        "values": [
          "stable",
          "expressive"
        ],
        "required": false,
        "default": "stable",
        "description": "Upstream sampling preset."
      },
      {
        "name": "temperature",
        "type": "float",
        "min": 0,
        "required": false,
        "description": "Sampling temperature; zero selects greedy decoding. Otherwise defaults to the preset."
      },
      {
        "name": "top_k",
        "type": "int",
        "min": 0,
        "required": false,
        "description": "Top-k sampling cutoff; defaults to the preset."
      },
      {
        "name": "top_p",
        "type": "float",
        "max": 1,
        "required": false,
        "description": "Nucleus sampling cutoff; defaults to the preset. Must be in (0, 1]."
      },
      {
        "name": "min_p",
        "type": "float",
        "min": 0,
        "max": 1,
        "required": false,
        "description": "Minimum relative probability; defaults to the preset."
      },
      {
        "name": "repetition_penalty",
        "type": "float",
        "min": 1,
        "required": false,
        "default": 1.1,
        "description": "Penalty over the last 50 generated tokens; silence and ending tokens are exempt."
      },
      {
        "name": "max_tokens",
        "type": "int",
        "min": 1,
        "max": 8192,
        "required": false,
        "description": "Speech-token budget per text chunk. Omitted budgets scale with text length, with a minimum of 200."
      },
      {
        "name": "seed",
        "type": "int",
        "min": 0,
        "required": false,
        "description": "Seed for sampling and waveform decoding."
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "min": 32,
        "max": 1000,
        "required": false,
        "default": 380,
        "description": "Maximum Unicode codepoints per framework text chunk."
      },
      {
        "name": "text_chunk_mode",
        "type": "enum",
        "values": [
          "default",
          "tag_aware",
          "japanese",
          "endline"
        ],
        "required": false,
        "default": "tag_aware",
        "description": "Framework long-form text chunking mode."
      },
      {
        "name": "reference_text",
        "type": "string",
        "required": false,
        "description": "Transcript of the reference audio; required when cloning from a 1\u201330 second clip."
      }
    ],
    "load": [],
    "session": [
      {
        "name": "weight_type",
        "type": "enum",
        "values": [
          "native",
          "f32",
          "f16",
          "bf16",
          "q4_0",
          "q8_0"
        ],
        "required": false,
        "default": "native",
        "description": "Qwen projection storage. native preserves the GGUF's intended tensor types. An explicit override changes projection storage only."
      }
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "dignome/kitten_tts2",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "kitten_tts2_bf16",
      "display_name": "Kitten TTS 2 BF16 GGUF (Previous Checkpoint)",
      "default": false,
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "kitten-tts2-v2",
      "files": [
        "kitten-tts2-bf16-multilingual.gguf",
        "LICENSE",
        "NOTICE",
        "native/LICENSE",
        "speaker/LICENSE",
        "SHA256SUMS"
      ]
    },
    {
      "id": "kitten_tts2_q8_v2",
      "display_name": "Kitten TTS 2 Q8 GGUF (Previous Checkpoint)",
      "default": false,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "kitten-tts2-v2",
      "files": [
        "kitten-tts2-q8-v2-multilingual.gguf",
        "LICENSE",
        "NOTICE",
        "native/LICENSE",
        "speaker/LICENSE",
        "SHA256SUMS"
      ]
    },
    {
      "id": "kitten_tts2_q4",
      "display_name": "Kitten TTS 2 Hybrid Q4 GGUF (Previous Checkpoint, Experimental)",
      "default": false,
      "format": "gguf",
      "precision": "q4_0",
      "target_directory": "kitten-tts2-v2",
      "files": [
        "kitten-tts2-q4-multilingual.gguf",
        "LICENSE",
        "NOTICE",
        "native/LICENSE",
        "speaker/LICENSE",
        "SHA256SUMS"
      ]
    },
    {
      "id": "kitten_tts2_20261021_q8_0",
      "display_name": "Kitten TTS 2 2026-10-21 Q8 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "KittenTTS2-GGUF",
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "audio-cpp/audio.cpp-gguf",
        "revision": "main",
        "gated": false
      },
      "files": [
        "KittenTTS2-GGUF/kitten-tts2-20261021-q8_0.gguf"
      ],
      "strip_prefix": "KittenTTS2-GGUF"
    },
    {
      "id": "kitten_tts2_20261021_q4_0",
      "display_name": "Kitten TTS 2 2026-10-21 Q4 GGUF (BF16 Embedding)",
      "default": false,
      "format": "gguf",
      "precision": "q4_0",
      "target_directory": "KittenTTS2-GGUF",
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "audio-cpp/audio.cpp-gguf",
        "revision": "main",
        "gated": false
      },
      "files": [
        "KittenTTS2-GGUF/kitten-tts2-20261021-q4_0.gguf"
      ],
      "strip_prefix": "KittenTTS2-GGUF"
    }
  ],
  "dependencies": [],
  "ui": {
    "recommended_package": "kitten_tts2_20261021_q8_0",
    "min_vram_gb": 7,
    "tags": [
      "TTS",
      "GGUF"
    ],
    "builtin_voices": [
      "Bella",
      "Jasper",
      "Luna",
      "Bruno",
      "Rosie",
      "Hugo",
      "Kiki",
      "Leo",
      "Matthew",
      "Elliot",
      "Willow",
      "Dolores",
      "Victor",
      "Dante",
      "Alfred",
      "Saoirse",
      "Claire",
      "Raven",
      "Marcus",
      "Herbert",
      "Diana",
      "Laurence",
      "Maeve",
      "Walter",
      "Edith",
      "Miles",
      "Grace",
      "Reginald",
      "Iris",
      "Frank",
      "Serena",
      "Julian",
      "Eleanor",
      "Otis",
      "Vincent",
      "Martha",
      "Sable",
      "Victoria",
      "Arabic",
      "Chinese",
      "French",
      "German",
      "Hindi",
      "Italian",
      "Portuguese",
      "Russian",
      "Spanish"
    ],
    "default_voice": "Bruno",
    "docs": [
      "docs/models/kitten_tts2.md"
    ]
  },
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "lm_config": "model:lm/config.json",
        "tokenizer_config": "model:lm/tokenizer_config.json",
        "tokenizer_json": "model:lm/tokenizer.json",
        "default_voices": "model:cpp/default/voices.json"
      },
      "tensors": {
        "language_model": {
          "source": "weights:",
          "prefix": "language_model"
        },
        "s3gen": {
)AUDIOCPP_SPEC" R"AUDIOCPP_SPEC(          "source": "weights:",
          "prefix": "s3gen"
        },
        "speaker": {
          "source": "weights:",
          "prefix": "speaker"
        }
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "config": "model:config.json",
        "lm_config": "model:lm/config.json",
        "tokenizer_config": "model:lm/tokenizer_config.json",
        "tokenizer_json": "model:lm/tokenizer.json",
        "default_voices": "model:cpp/default/voices.json"
      },
      "tensors": {
        "language_model": "model:lm/model.safetensors",
        "s3gen": "model:native/s3gen_meanflow.safetensors",
        "speaker": "model:speaker/model.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"maya1", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "maya1",
  "display_name": "Maya1",
  "description": "Maya Research's 3B expressive English text-to-speech model with natural-language voice design and inline emotion control.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts",
    "design"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "en"
  ],
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "capabilities": {
    "tts": [
      "voice_design",
      "emotion_control",
      "long_form"
    ],
    "design": [
      "voice_design"
    ]
  },
  "options": {
    "request": [
      {
        "name": "instruct",
        "type": "string",
        "description": "Natural-language description of the voice, accent, timbre, age, and delivery.",
        "required": true
      },
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum generated audio-token count per text chunk; default 2048.",
        "required": false,
        "min": 1,
        "default": 2048
      },
      {
        "name": "min_tokens",
        "type": "int",
        "description": "Minimum generated audio-token count before EOS may stop generation; default 28.",
        "required": false,
        "min": 0,
        "default": 28
      },
      {
        "name": "temperature",
        "type": "float",
        "description": "Autoregressive sampling temperature; default 0.4. Must be > 0.",
        "required": false,
        "min": 0.0,
        "default": 0.4
      },
      {
        "name": "top_p",
        "type": "float",
        "description": "Autoregressive nucleus sampling probability; must be in (0, 1], default 0.9.",
        "required": false,
        "min": 0.0,
        "max": 1.0,
        "default": 0.9
      },
      {
        "name": "repetition_penalty",
        "type": "float",
        "description": "Autoregressive repetition penalty; default 1.1. Must be > 0.",
        "required": false,
        "min": 0.0,
        "default": 1.1
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Sampling and SNAC decoder noise seed; omitted requests choose a random seed.",
        "required": false,
        "min": 0
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Maximum Unicode codepoints per long-form text chunk; default 300.",
        "required": false,
        "min": 1,
        "default": 300
      },
      {
        "name": "text_chunk_mode",
        "type": "enum",
        "description": "Framework long-form text chunking mode; tag_aware preserves inline emotion tags.",
        "values": [
          "default",
          "tag_aware",
          "japanese",
          "endline"
        ],
        "required": false,
        "default": "tag_aware"
      }
    ],
    "session": [
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Shared AR and SNAC decoder weight storage type; default native.",
        "values": [
          "native",
          "f32",
          "f16",
          "bf16",
          "q4_0",
          "q4_1",
          "q5_0",
          "q5_1",
          "q2_k",
          "q3_k",
          "q4_k",
          "q5_k",
          "q6_k",
          "q8_0",
          "nvfp4"
        ],
        "required": false,
        "default": "native"
      },
      {
        "name": "ar_weight_type",
        "type": "enum",
        "description": "AR backbone weight storage type; defaults to weight_type.",
        "values": [
          "native",
          "f32",
          "f16",
          "bf16",
          "q4_0",
          "q4_1",
          "q5_0",
          "q5_1",
          "q2_k",
          "q3_k",
          "q4_k",
          "q5_k",
          "q6_k",
          "q8_0",
          "nvfp4"
        ],
        "required": false
      },
      {
        "name": "codec_weight_type",
        "type": "enum",
        "description": "SNAC decoder weight storage type; only native or f32 is supported. Inherits weight_type when omitted; set codec_weight_type=f32 explicitly when using another shared weight_type.",
        "values": [
          "native",
          "f32"
        ],
        "required": false
      }
    ],
    "load": []
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "maya1_orig",
      "display_name": "Maya1 Original-Precision GGUF",
      "default": true,
      "format": "gguf",
      "precision": "orig",
      "target_directory": "Maya1-GGUF",
      "files": [
        "Maya1-GGUF/maya1-orig.gguf"
      ],
      "strip_prefix": "Maya1-GGUF"
    },
    {
      "id": "maya1_q8_0",
      "display_name": "Maya1 Q8_0 GGUF",
      "default": false,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Maya1-GGUF",
      "files": [
        "Maya1-GGUF/maya1-q8_0.gguf"
      ],
      "strip_prefix": "Maya1-GGUF"
    }
  ],
  "dependencies": [],
  "ui": {
    "recommended_package": "maya1_orig",
    "tags": [
      "TTS",
      "Design",
      "GGUF"
    ],
    "docs": [
      "docs/models/maya1.md",
      "docs/gguf.md"
    ]
  },
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_json": "model:tokenizer.json",
        "tokenizer_config": "model:tokenizer_config.json"
      },
      "tensors": {
        "model_weights": "weights:",
        "codec_weights": "weights:"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"ming3_tts", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "ming3_tts",
  "display_name": "Ming 3.0 TTS 0.5B",
  "description": "Multilingual continuous-latent speech synthesis with a Qwen backbone, flow-matching acoustic head, CAMPPlus speaker conditioning and an audio VAE.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts",
    "clone",
    "design"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "zh",
    "en",
    "ja",
    "ko",
    "de",
    "fr",
    "es"
  ],
  "capabilities": {
    "tts": [
      "long_form",
      "speaker_reference",
      "style_control",
      "emotion_control",
      "built_in_voices"
    ],
    "clone": [
      "long_form",
      "speaker_reference",
      "style_control",
      "emotion_control"
    ],
    "design": [
      "voice_design"
    ]
  },
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "options": {
    "request": [
      {
        "name": "template_name",
        "type": "enum",
        "required": false,
        "description": "Conditioning template; defaults to voice_design on that route, otherwise tts.",
        "values": [
          "tts",
          "multilingual",
          "basic",
          "emotion",
          "dialect",
          "ip",
          "voice_design",
          "freeform"
        ]
      },
      {
        "name": "language",
        "type": "string",
        "required": false,
        "description": "Target language name or code; defaults to the request's language (the server's top-level language field, the CLI's --language). Required by multilingual; ignored by dialect."
      },
      {
        "name": "instruct",
        "type": "string",
        "required": false,
        "description": "Voice description for voice_design; raw conditioning text for freeform or tts."
      },
      {
        "name": "instruction_schema",
        "type": "enum",
        "required": false,
        "description": "Structured instruction field language; defaults to en for dialect, otherwise zh.",
        "values": [
          "en",
          "zh"
        ]
      },
      {
        "name": "speed",
        "type": "enum",
        "required": false,
        "description": "Categorical speaking speed for the basic template, not waveform resampling.",
        "values": [
          "慢速",
          "中速",
          "快速"
        ]
      },
      {
        "name": "pitch",
        "type": "enum",
        "required": false,
        "description": "Categorical pitch for the basic template.",
        "values": [
          "低",
          "中",
          "高"
        ]
      },
      {
        "name": "volume",
        "type": "enum",
        "required": false,
        "description": "Categorical volume for the basic template.",
        "values": [
          "低",
          "中",
          "高"
        ]
      },
      {
        "name": "emotion",
        "type": "string",
        "required": false,
        "description": "Emotion label for the emotion template."
      },
      {
        "name": "dialect",
        "type": "enum",
        "required": false,
        "description": "Dialect for the dialect template.",
        "values": [
          "chuanyu dialect",
          "cantonese"
        ]
      },
      {
        "name": "voice_id",
        "type": "enum",
        "required": false,
        "description": "Built-in English voice for the ip template.",
        "values": [
          "US_Emma",
          "US_James",
          "UK_George",
          "UK_Charlotte"
        ]
      },
      {
        "name": "reference_text",
        "type": "string",
        "required": false,
        "description": "Transcript accompanying voice_ref; enables the acoustic reference prefix. Without a transcript, only speaker conditioning is used."
      },
      {
        "name": "speaker_embedding_file",
        "type": "path_list",
        "required": false,
        "description": "CAMPPlus embedding file or list, with shape [192] or [1, 192]. Supersedes voice_ref audio; zero_speaker_embedding takes precedence."
      },
      {
        "name": "use_speaker_embedding",
        "type": "bool",
        "required": false,
        "default": true,
        "description": "Condition on the reference speaker embedding."
      },
      {
        "name": "zero_speaker_embedding",
        "type": "bool",
        "required": false,
        "default": false,
        "description": "Use a zero projected speaker row instead of reference audio conditioning."
      },
      {
        "name": "max_tokens",
        "type": "int",
        "required": false,
        "default": 1000,
        "min": 1,
        "description": "Maximum generated acoustic patches per text chunk, also limited by the 512-position generation context."
      },
      {
        "name": "guidance_scale",
        "type": "float",
        "required": false,
        "default": 2,
        "description": "Flow guidance: conditioned prediction plus guidance_scale times its difference from the null prediction."
      },
      {
        "name": "sigma",
        "type": "float",
        "required": false,
        "default": 0.25,
        "min": 0,
        "description": "Flow SDE noise scale."
      },
      {
        "name": "temperature",
        "type": "float",
        "required": false,
        "default": 0,
        "min": 0,
        "description": "Flow sampling temperature; zero still uses seeded initial noise."
      },
      {
        "name": "seed",
        "type": "int",
        "required": false,
        "default": 1895,
        "min": 0,
        "description": "Reference-posterior and generation noise seed."
      },
      {
        "name": "raw_text",
        "type": "bool",
        "required": false,
        "default": false,
        "description": "Send the text as one synthesis fragment without frontend chunking."
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "required": false,
        "min": 1,
        "description": "Framework long-form chunk budget in Unicode codepoints; default 50 when hanzi, kana and Hangul outnumber other letters and digits, otherwise 300 (120 for voice design and freeform, whose chunks after the first use the first generated chunk as their reference)."
      },
      {
        "name": "text_chunk_mode",
        "type": "enum",
        "required": false,
        "default": "tag_aware",
        "description": "Framework text chunking policy.",
        "values": [
          "default",
          "tag_aware",
          "japanese",
          "endline"
        ]
      },
      {
        "name": "trim_silence",
        "type": "bool",
        "required": false,
        "default": true,
        "description": "Trim trailing low-energy 100-ms frames per fragment, retaining a 300-ms tail."
      }
    ],
    "session": [
      {
        "name": "reference_cache",
        "type": "bool",
        "required": false,
        "default": true,
        "description": "Reuse prepared conditioning for the most recently used reference waveform."
      }
    ],
    "load": []
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/Ming-3.0-TTS-0.5B-GGUF",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "ming_3_0_tts_0_5b_bf16",
      "display_name": "Ming 3.0 TTS 0.5B BF16",
      "format": "gguf",
      "precision": "bf16",
      "default": true,
      "target_directory": "Ming-3.0-TTS-0.5B-GGUF",
      "files": [
        "ming-3.0-tts-0.5b-bf16.gguf"
      ]
    },
    {
      "id": "ming_3_0_tts_0_5b_q8_0",
      "display_name": "Ming 3.0 TTS 0.5B Q8_0",
      "format": "gguf",
      "precision": "q8_0",
      "default": false,
      "target_directory": "Ming-3.0-TTS-0.5B-GGUF",
      "files": [
        "ming-3.0-tts-0.5b-q8_0.gguf"
      ]
    }
  ],
  "dependencies": [],
  "ui": {
    "recommended_package": "ming_3_0_tts_0_5b_bf16",
    "tags": [
      "TTS",
      "GGUF"
    ],
    "docs": [
      "docs/models/ming3_tts.md"
    ]
  },
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "tokenizer_json": "model:tokenizer.json",
        "tokenizer_config": "model:tokenizer_config.json"
      },
      "tensors": {
        "weights": "weights:",
        "speaker": {
          "source": "weights:",
          "prefix": "speaker"
        }
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"mms_forced_aligner", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "mms_forced_aligner",
  "display_name": "Meta MMS-300M Forced Aligner",
  "description": "Meta MMS-300M multilingual CTC forced aligner (Wav2Vec2ForCTC) that aligns an exact transcript to mono/stereo audio and returns word timestamps. The checkpoint covers 1,130 languages, but this port's native text normalization supports Dutch (nl/nld) and English (en/eng) Latin script only; text_normalization=pre_romanized accepts caller-supplied ASCII romanization, and unsupported non-Latin input is rejected. Checkpoint license: CC-BY-NC-4.0; GGUF conversion is local-only, no public redistribution is approved.",
  "category": "speech_analysis",
  "status": "community",
  "tasks": [
    "align"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "multilingual"
  ],
  "capabilities": {
    "align": [
      "word_timestamps"
    ]
  },
  "dependencies": [],
  "options": {
    "request": [
      {
        "name": "language",
        "type": "string",
        "description": "Language code. Built-in normalization supports nl/nld and en/eng; pre_romanized accepts any nonempty code.",
        "required": true
      },
      {
        "name": "text_normalization",
        "type": "enum",
        "description": "Transcript normalization mode; latin handles Dutch/English Latin script natively, pre_romanized trusts caller-supplied ASCII romanization.",
        "values": [
          "latin",
          "pre_romanized"
        ],
        "required": false,
        "default": "latin"
      },
      {
        "name": "star_frequency",
        "type": "enum",
        "description": "Placement of the virtual <star> CTC target between words (segment) or at transcript edges (edges); matches the reference default segment.",
        "values": [
          "segment",
          "edges"
        ],
        "required": false,
        "default": "segment"
      },
      {
        "name": "merge_threshold_sec",
        "type": "float",
        "description": "Close gaps at or below this threshold, rounded to alignment frames, by moving the later word start; word entries remain separate. Default 0.0 disables gap closure.",
        "required": false,
        "min": 0.0,
        "default": 0.0
      },
      {
        "name": "return_timestamps",
        "type": "bool",
        "description": "Compatibility option; word timestamps are always returned, including when false.",
        "required": false,
        "default": true
      }
    ],
    "session": [
      {
        "name": "emission_window_sec",
        "type": "float",
        "description": "Center emission window length in seconds used to split long waveforms; must be > 0 and at most 3600. Rounded 16 kHz sample count must be a multiple of 320 (20 ms); default 30.",
        "required": false,
        "min": 0.02,
        "max": 3600,
        "default": 30.0
      },
      {
        "name": "emission_context_sec",
        "type": "float",
        "description": "Left/right context appended to each emission window in seconds; must be nonnegative, at most 3600, and below emission_window_sec. Rounded 16 kHz sample count must be a multiple of 320 (20 ms); default 2.",
        "required": false,
        "min": 0.0,
        "max": 3600,
        "default": 2.0
      },
      {
        "name": "max_alignment_cells",
        "type": "int",
        "description": "Hard cap on CTC DP cells (frames x states) allocated per request; alignment fails before allocation when exceeded; default 50000000.",
        "required": false,
        "min": 1,
        "default": 50000000
      },
      {
        "name": "max_target_tokens",
        "type": "int",
        "description": "Hard cap on flattened CTC target tokens per request; default 8192.",
        "required": false,
        "min": 1,
        "default": 8192
      },
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Weight storage type; default native (tensors kept as stored in the checkpoint).",
        "preset": "weight_type_conv",
        "required": false,
        "default": "native"
      }
    ],
    "load": []
  },
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "ui": {
    "recommended_package": "mms_forced_aligner_300m_f16",
    "tags": [
      "Align",
      "GGUF"
    ],
    "docs": [
      "docs/models/mms_forced_aligner.md",
      "docs/speech_analysis.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "unsupported",
      "reason": "CC-BY-NC-4.0 checkpoint: convert locally with audiocpp_gguf; no public audio.cpp GGUF distribution is approved."
    }
  },
  "packages": [
    {
      "id": "mms_forced_aligner_300m_f16",
      "display_name": "Meta MMS-300M Forced Aligner F16 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "f16",
      "target_directory": "MMS-Forced-Aligner-GGUF",
      "files": [
        "MMS-Forced-Aligner-GGUF/mms-forced-aligner-f16.gguf"
      ],
      "strip_prefix": "MMS-Forced-Aligner-GGUF"
    },
    {
      "id": "mms_forced_aligner_300m_safetensors",
      "display_name": "Meta MMS-300M Forced Aligner Safetensors",
      "format": "safetensors",
      "precision": "native",
      "target_directory": "mms-300m-1130-forced-aligner",
      "files": [
        "config.json",
        "model.safetensors",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "vocab.json"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "MahmoudAshraf/mms-300m-1130-forced-aligner",
        "revision": "49402e9577b1158620820667c218cd494cc44486",
        "gated": false
      }
    },
    {
      "id": "mms_forced_aligner_300m_q8_0",
      "display_name": "Meta MMS-300M Forced Aligner Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "MMS-Forced-Aligner-GGUF",
      "files": [
        "MMS-Forced-Aligner-GGUF/mms-forced-aligner-q8_0.gguf"
      ],
      "strip_prefix": "MMS-Forced-Aligner-GGUF"
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "vocab": "model:vocab.json"
      },
      "optional_files": {
        "special_tokens_map": "model:special_tokens_map.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "preprocessor_config": "model:preprocessor_config.json"
      },
      "tensors": {
        "weights": "weights:"
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "config": "model:config.json",
        "vocab": "model:vocab.json"
      },
      "optional_files": {
        "special_tokens_map": "model:special_tokens_map.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "preprocessor_config": "model:preprocessor_config.json"
      },
      "tensors": {
        "weights": "model:model.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"neutts", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "neutts",
  "display_name": "NeuTTS",
  "description": "NeuTTS is an English text-to-speech family from Neuphonic. The current 2E package uses a Qwen3-style autoregressive speech-token backbone, NeuCodec waveform decoding, built-in speaker prompts, and emotion-token control.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "en"
  ],
  "runtime": {
    "tags": [
      "gguf",
      "stream"
    ]
  },
  "capabilities": {
    "tts": [
      "built_in_voices",
      "emotion_control",
      "long_form"
    ]
  },
  "options": {
    "request": [
      {
        "name": "voice_id",
        "type": "enum",
        "description": "Built-in NeuTTS speaker prompt; default emily.",
        "values": [
          "dave",
          "emily",
          "greta",
          "jo",
          "juliette",
          "mateo",
          "paul",
          "sophie",
          "steven"
        ],
        "required": false,
        "default": "emily"
      },
      {
        "name": "emotion",
        "type": "enum",
        "description": "Optional emotion token inserted between reference text and target text; neutral inserts no emotion token.",
        "values": [
          "angry",
          "disgusted",
          "sad",
          "happy",
          "fearful",
          "neutral",
          "surprised"
        ],
        "required": false,
        "default": "neutral"
      },
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum generated speech-token count for the autoregressive generator; 0 uses the remaining model context, default 0. Total generation context is capped at min(checkpoint context, 2048).",
        "required": false,
        "min": 0,
        "default": 0
      },
      {
        "name": "min_tokens",
        "type": "int",
        "description": "Minimum generated speech-token count before EOS may stop generation; default 50.",
        "required": false,
        "min": 0,
        "default": 50
      },
      {
        "name": "temperature",
        "type": "float",
        "description": "Autoregressive sampling temperature; must be > 0, default 1.0.",
        "required": false,
        "min": 0.0,
        "default": 1.0
      },
      {
        "name": "top_k",
        "type": "int",
        "description": "Autoregressive top-k sampling limit; default 50.",
        "required": false,
        "min": 1,
        "default": 50
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Autoregressive sampling seed; omitted requests choose a random seed.",
        "required": false,
        "min": 0
      },
      {
        "name": "text_chunk_mode",
        "type": "enum",
        "description": "Framework text chunking mode for long-form synthesis.",
        "values": [
          "default",
          "tag_aware",
          "japanese",
          "endline"
        ],
        "required": false,
        "default": "default"
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Maximum Unicode codepoints per long-form text chunk; default 600.",
        "required": false,
        "min": 1,
        "default": 600
      }
    ],
    "session": [
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Shared matmul weight storage type for the backbone and codec decoder; default native.",
        "preset": "weight_type_full",
        "required": false,
        "default": "native"
      },
      {
        "name": "generator_weight_type",
        "type": "enum",
        "description": "Generator weight storage; inherits explicit weight_type, otherwise F32 on CPU and native on other backends.",
        "preset": "weight_type_full",
        "required": false
      },
      {
        "name": "codec_weight_type",
        "type": "enum",
        "description": "NeuCodec decoder matmul weight storage type; defaults to weight_type when set, otherwise native.",
        "preset": "weight_type_full",
        "required": false
      },
      {
        "name": "codec_conv_weight_type",
        "type": "enum",
        "description": "NeuCodec convolution weight storage type; default native.",
        "preset": "weight_type_conv",
        "required": false,
        "default": "native"
      },
      {
        "name": "runtime_graph_arena_mb",
        "type": "int",
        "description": "Reusable ggml graph arena size in MiB for NeuTTS runtime graphs; default 1024.",
        "required": false,
        "min": 1,
        "default": 1024
      }
    ],
    "load": []
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "neutts_2e_orig",
      "display_name": "NeuTTS 2E Original-Precision GGUF",
      "default": true,
      "format": "gguf",
      "precision": "orig",
      "target_directory": "NeuTTS-2E-GGUF",
      "files": [
        "NeuTTS-2E-GGUF/neutts-2e-orig.gguf"
      ],
      "strip_prefix": "NeuTTS-2E-GGUF"
    }
  ],
  "dependencies": [],
  "ui": {
    "recommended_package": "neutts_2e_orig",
    "tags": [
      "TTS",
      "GGUF",
      "Stream"
    ],
    "docs": [
      "docs/tts.md",
      "docs/models/neutts.md",
      "docs/gguf.md"
    ]
  },
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_json": "model:tokenizer.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "chat_template": "model:chat_template.jinja",
        "codec_config": "model:neucodec_config.json",
        "codec_preprocessor_config": "model:neucodec_preprocessor_config.json",
        "speaker_text_dave": "model:samples/dave.txt",
        "speaker_text_emily": "model:samples/emily.txt",
        "speaker_text_greta": "model:samples/greta.txt",
        "speaker_text_jo": "model:samples/jo.txt",
        "speaker_text_juliette": "model:samples/juliette.txt",
        "speaker_text_mateo": "model:samples/mateo.txt",
        "speaker_text_paul": "model:samples/paul.txt",
        "speaker_text_sophie": "model:samples/sophie.txt",
        "speaker_text_steven": "model:samples/steven.txt"
      },
      "tensors": {
        "backbone": {
          "source": "weights:",
          "prefix": "backbone"
        },
        "codec": {
          "source": "weights:",
          "prefix": "codec"
        },
        "speaker_prompts": {
          "source": "weights:",
          "prefix": "speaker_prompts"
        }
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": ".",
        "codec": "../NeuCodec"
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_json": "model:tokenizer.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "chat_template": "model:chat_template.jinja",
        "codec_config": "codec:config.json",
        "codec_preprocessor_config": "codec:preprocessor_config.json",
        "speaker_text_dave": "model:samples/dave.txt",
        "speaker_text_emily": "model:samples/emily.txt",
        "speaker_text_greta": "model:samples/greta.txt",
        "speaker_text_jo": "model:samples/jo.txt",
        "speaker_text_juliette": "model:samples/juliette.txt",
        "speaker_text_mateo": "model:samples/mateo.txt",
        "speaker_text_paul": "model:samples/paul.txt",
        "speaker_text_sophie": "model:samples/sophie.txt",
        "speaker_text_steven": "model:samples/steven.txt"
      },
      "tensors": {
        "backbone": "model:model.safetensors",
        "codec": "codec:model.safetensors",
        "speaker_prompts": "model:samples/speaker_prompts.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"omnivoice", R"AUDIOCPP_SPEC({
  "family": "omnivoice",
  "display_name": "OmniVoice",
  "description": "Massively multilingual zero-shot TTS model from k2-fsa for 600+ languages, supporting short-reference voice cloning, attribute-based voice design, pronunciation controls, and nonverbal tags.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts",
    "clone",
    "design"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "600+ languages"
  ],
  "capabilities": {
    "clone": [
      "speaker_reference"
    ],
    "design": [
      "voice_design"
    ]
  },
  "options": {
    "request": [
      {
        "name": "language",
        "type": "string",
        "description": "Synthesis language code or label; omitted uses automatic language selection.",
        "required": false
      },
      {
        "name": "reference_text",
        "type": "string",
        "description": "Transcript for speaker reference audio used in voice cloning.",
        "required": false
      },
      {
        "name": "instruct",
        "type": "string",
        "description": "Voice-design instruction such as speaker attributes, accent, style, or delivery.",
        "required": false
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Generation seed for reproducible output; omitted value keeps the session RNG state.",
        "required": false,
        "min": 0,
        "max": 4294967295
      },
      {
        "name": "num_inference_steps",
        "type": "int",
        "description": "Diffusion language-model inference steps; default 32.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "guidance_scale",
        "type": "float",
        "description": "Classifier-free guidance scale; default 2.0.",
        "required": false,
        "default": 2
      },
      {
        "name": "speed",
        "type": "float",
        "description": "Speech speed multiplier used for target-length estimation; default 1.0.",
        "required": false,
        "default": 1
      },
      {
        "name": "duration_sec",
        "type": "float",
        "description": "Target output duration in seconds; omitted uses the model's estimated duration.",
        "required": false,
        "min": 0
      },
      {
        "name": "shift",
        "type": "float",
        "description": "Diffusion timestep schedule shift; default 0.1.",
        "required": false,
        "default": 0.1
      },
      {
        "name": "denoise",
        "type": "bool",
        "description": "Add the denoise control token when reference audio is present; default true.",
        "required": false,
        "default": true
      },
      {
        "name": "preprocess_prompt",
        "type": "bool",
        "description": "Preprocess speaker reference audio before tokenization; default true.",
        "required": false,
        "default": true
      },
      {
        "name": "postprocess_output",
        "type": "bool",
        "description": "Apply output postprocessing and trimming; default true.",
        "required": false,
        "default": true
      },
      {
        "name": "layer_penalty_factor",
        "type": "float",
        "description": "Layer-order penalty used while selecting masked audio-codebook positions; default 5.0.",
        "required": false,
        "default": 5
      },
      {
        "name": "position_temperature",
        "type": "float",
        "description": "Gumbel temperature for masked-position selection; default 5.0.",
        "required": false,
        "default": 5
      },
      {
        "name": "class_temperature",
        "type": "float",
        "description": "Audio-token class sampling temperature; default 0 for greedy class selection.",
        "required": false,
        "min": 0,
        "default": 0
      },
      {
        "name": "audio_chunk_duration_sec",
        "type": "float",
        "description": "Target chunk duration for automatic long-form splitting; default 15 seconds.",
        "required": false,
        "min": 0,
        "default": 15
      },
      {
        "name": "audio_chunk_threshold_sec",
        "type": "float",
        "description": "Estimated duration above which long-form generation is split into chunks; default 30 seconds.",
        "required": false,
        "min": 0,
        "default": 30
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Explicit long-form text chunk size in Unicode codepoints. Omitted value uses duration-based automatic chunking.",
        "required": false,
        "min": 1
      },
      {
        "name": "text_chunk_mode",
        "type": "enum",
        "description": "Text chunking mode; default tag_aware.",
        "preset": "text_chunk_mode_full",
        "required": false,
        "default": "tag_aware"
      }
    ],
    "session": [
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Shared generator weight storage type; default native.",
        "preset": "weight_type_full",
        "required": false,
        "default": "native"
      },
      {
        "name": "generator_weight_type",
        "type": "enum",
        "description": "Generator weight storage type; defaults to weight_type, which defaults to native.",
        "preset": "weight_type_full",
        "required": false
      },
      {
        "name": "audio_tokenizer_weight_type",
        "type": "enum",
        "description": "Audio tokenizer weight storage type; default native.",
        "preset": "weight_type_full",
        "required": false,
        "default": "native"
      },
      {
        "name": "audio_tokenizer_graph_arena_mb",
        "type": "int",
        "description": "Audio tokenizer graph arena size in MiB; default 128.",
        "required": false,
        "min": 1,
        "default": 128
      },
      {
        "name": "generator_prefill_graph_arena_mb",
        "type": "int",
        "description": "Generator prefill graph arena size in MiB; default 256.",
        "required": false,
        "min": 1,
        "default": 256
      },
      {
        "name": "generator_decode_graph_arena_mb",
        "type": "int",
        "description": "Generator decode graph arena size in MiB; default 256.",
        "required": false,
        "min": 1,
        "default": 256
      },
      {
        "name": "audio_tokenizer_weight_context_mb",
        "type": "int",
        "description": "Audio tokenizer weight context size in MiB; default 128.",
        "required": false,
        "min": 1,
        "default": 128
      },
      {
        "name": "generator_weight_context_mb",
        "type": "int",
        "description": "Generator weight context size in MiB; default 256.",
        "required": false,
        "min": 1,
        "default": 256
      },
      {
        "name": "mem_saver",
        "type": "bool",
        "description": "Release staged runtime graphs after request phases; default false. Cannot be combined with perf_mode=flash_attention.",
        "required": false,
        "default": false
      },
      {
        "name": "perf_mode",
        "type": "enum",
        "description": "Generator performance mode; default off keeps the exact-safe attention path. flash_attention requires mem_saver=false.",
        "preset": "perf_mode_flash_attention",
        "required": false,
        "default": "off"
      }
    ],
    "load": []
  },
  "runtime": {
    "tags": [
      "gguf",
      "stream"
    ]
  },
  "ui": {
    "recommended_package": "omnivoice_q8_0",
    "tags": [
      "TTS",
      "Clone",
      "Design",
      "GGUF",
      "Stream"
    ],
    "docs": [
      "docs/models/omnivoice.md",
      "docs/tts.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "omnivoice_q8_0",
      "display_name": "OmniVoice Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "OmniVoice-GGUF",
      "files": [
        "OmniVoice-GGUF/omnivoice-q8_0.gguf"
      ],
      "strip_prefix": "OmniVoice-GGUF"
    },
    {
      "id": "omnivoice_bf16",
      "display_name": "OmniVoice BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "OmniVoice-GGUF",
      "files": [
        "OmniVoice-GGUF/omnivoice-bf16.gguf"
      ],
      "strip_prefix": "OmniVoice-GGUF"
    },
    {
      "id": "omnivoice_f16",
      "display_name": "OmniVoice F16 GGUF",
      "format": "gguf",
      "precision": "f16",
      "target_directory": "OmniVoice-GGUF",
      "files": [
        "OmniVoice-GGUF/omnivoice-f16.gguf"
      ],
      "strip_prefix": "OmniVoice-GGUF"
    },
    {
      "id": "omnivoice_safetensors",
      "display_name": "OmniVoice Safetensors",
      "format": "safetensors",
      "precision": "native",
      "target_directory": "OmniVoice",
      "files": [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "audio_tokenizer/config.json",
        "audio_tokenizer/preprocessor_config.json",
        "audio_tokenizer/model.safetensors"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "k2-fsa/OmniVoice"
      }
    },
    {
      "id": "voicetut_tts_q8_0",
      "display_name": "VoiceTut-TTS Egyptian Arabic Q8_0 GGUF",
      "description": "Egyptian Arabic and Arabic-English code-switching fine-tune of OmniVoice from mohammedaly22/VoiceTut-TTS (same architecture and audio tokenizer as OmniVoice). Use language=arz.",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "VoiceTut-TTS-GGUF",
      "files": [
        "voicetut-tts-q8_0.gguf"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "mohammedaly22/VoiceTut-TTS-GGUF"
      }
    },
    {
      "id": "voicetut_tts_f16",
      "display_name": "VoiceTut-TTS Egyptian Arabic F16 GGUF",
      "description": "Egyptian Arabic and Arabic-English code-switching fine-tune of OmniVoice from mohammedaly22/VoiceTut-TTS (same architecture and audio tokenizer as OmniVoice). Use language=arz.",
      "format": "gguf",
      "precision": "f16",
      "target_directory": "VoiceTut-TTS-GGUF",
      "files": [
        "voicetut-tts-f16.gguf"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "mohammedaly22/VoiceTut-TTS-GGUF"
      }
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "tokenizer_json": "model:tokenizer.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "audio_tokenizer_config": "model:audio_tokenizer/config.json",
        "audio_tokenizer_preprocessor": "model:audio_tokenizer/preprocessor_config.json"
      },
      "optional_files": {
        "chat_template": "model:chat_template.jinja"
      },
      "tensors": {
        "weights": {
          "source": "weights:",
          "prefix": "weights"
        },
        "audio_tokenizer_weights": {
          "source": "weights:",
          "prefix": "audio_tokenizer_weights"
        }
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "config": "model:config.json",
)AUDIOCPP_SPEC" R"AUDIOCPP_SPEC(        "tokenizer_json": "model:tokenizer.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "audio_tokenizer_config": "model:audio_tokenizer/config.json",
        "audio_tokenizer_preprocessor": "model:audio_tokenizer/preprocessor_config.json"
      },
      "optional_files": {
        "chat_template": "model:chat_template.jinja"
      },
      "tensors": {
        "weights": "model:model.safetensors",
        "audio_tokenizer_weights": "model:audio_tokenizer/model.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"pocket_tts", R"AUDIOCPP_SPEC({
  "family": "pocket_tts",
  "display_name": "PocketTTS",
  "description": "Kyutai 100M-parameter CPU-friendly TTS package set for real-time local synthesis and small-footprint voice cloning in English, French, German, Italian, Portuguese, and Spanish.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts",
    "clone"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "en",
    "fr",
    "de",
    "it",
    "pt",
    "es"
  ],
  "options": {
    "request": [
      {
        "name": "frames_after_eos",
        "type": "int",
        "description": "Extra frames after EOS; -1 uses the model-derived value.",
        "required": false,
        "min": -1,
        "default": -1
      },
      {
        "name": "max_frames",
        "type": "int",
        "description": "Maximum generated audio frames; zero estimates the cap from text length. Captured during session preparation.",
        "required": false,
        "min": 0,
        "default": 0
      },
      {
        "name": "text_chunk_tokens",
        "type": "int",
        "description": "Tokenizer tokens per text chunk; must be positive, default 50. Set during preparation and overridable per request.",
        "required": false,
        "min": 1,
        "default": 50
      },
      {
        "name": "temperature",
        "type": "float",
        "description": "Positive flow noise temperature; defaults to the model configuration. Captured during session preparation.",
        "required": false
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Noise seed; omitted chooses a random seed. Captured during session preparation.",
        "required": false,
        "min": 0,
        "max": 4294967295
      },
      {
        "name": "noise_clamp",
        "type": "float",
        "description": "Noise clamp; a negative value disables clamping. Captured during session preparation.",
        "required": false,
        "default": -1
      },
      {
        "name": "eos_threshold",
        "type": "float",
        "description": "EOS detection threshold. Captured during session preparation.",
        "required": false,
        "default": -4
      },
      {
        "name": "noise_file",
        "type": "path",
        "description": "Precomputed noise schedule file. Captured during session preparation.",
        "required": false
      },
      {
        "name": "voice_embedding_file",
        "type": "path",
        "description": "Precomputed voice-state embedding path. Captured during session preparation.",
        "required": false
      },
      {
        "name": "truncate_clone_audio",
        "type": "bool",
        "description": "Truncate voice clone audio. Captured during session preparation.",
        "required": false,
        "default": false
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Optional per-request character chunk size; otherwise use sentence/token budgeting.",
        "required": false
      },
      {
        "name": "export_voice_state_file",
        "type": "path",
        "description": "Export the prepared voice state during session preparation.",
        "required": false
      }
    ],
    "session": [
      {
        "name": "voice_state_cache_slots",
        "type": "int",
        "description": "Cached prepared voice states; zero disables reuse.",
        "required": false,
        "min": 0,
        "default": 4
      },
      {
        "name": "offline_graph_capacity_mode",
        "type": "enum",
        "description": "Offline graph capacity policy; CPU/Metal default tiered, other backends double.",
        "required": false,
        "values": [
          "fixed",
          "double",
          "tiered",
          "grow"
        ]
      },
      {
        "name": "prompt_graph_capacity",
        "type": "int",
        "description": "Optional reserved prompt capacity.",
        "required": false,
        "min": 1
      },
      {
        "name": "generation_graph_capacity",
        "type": "int",
        "description": "Optional reserved generation capacity.",
        "required": false,
        "min": 1
      },
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Shared matmul weight storage; component matmul settings inherit it. Convolution storage remains independently native unless overridden.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "matmul_weight_type",
        "type": "enum",
        "description": "Weight storage type; component-specific settings inherit weight_type.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "conv_weight_type",
        "type": "enum",
        "description": "Convolution weight storage.",
        "required": false,
        "preset": "weight_type_conv",
        "default": "native"
      },
      {
        "name": "weight_context_mb",
        "type": "int",
        "description": "Context or graph arena size in MiB.",
        "required": false,
        "min": 1,
        "default": 64
      },
      {
        "name": "flow_weight_context_mb",
        "type": "int",
        "description": "Flow weight context in MiB; inherits pocket_tts.weight_context_mb when omitted.",
        "required": false,
        "min": 1
      },
      {
        "name": "mimi_encoder_weight_context_mb",
        "type": "int",
        "description": "Mimi encoder weight context in MiB; inherits pocket_tts.weight_context_mb when omitted.",
        "required": false,
        "min": 1
      },
      {
        "name": "mimi_decoder_weight_context_mb",
        "type": "int",
        "description": "Mimi decoder weight context in MiB; inherits pocket_tts.weight_context_mb when omitted.",
        "required": false,
        "min": 1
      },
      {
        "name": "flow_weights_view_context_mb",
        "type": "int",
        "description": "Context or graph arena size in MiB.",
        "required": false,
        "min": 1,
        "default": 256
      },
      {
        "name": "flow_step_graph_arena_mb",
        "type": "int",
        "description": "Flow-step host graph-metadata arena size in MiB, not device workspace.",
        "required": false,
        "min": 1,
        "default": 256
      },
      {
        "name": "mimi_encoder_graph_arena_mb",
        "type": "int",
        "description": "Mimi encoder host graph-metadata arena size in MiB, not device workspace.",
        "required": false,
        "min": 1,
        "default": 512
      },
      {
        "name": "mimi_conv_graph_arena_mb",
        "type": "int",
        "description": "Mimi convolution host graph-metadata arena size in MiB, not device workspace.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "mimi_transformer_graph_arena_mb",
        "type": "int",
        "description": "Mimi transformer host graph-metadata arena size in MiB, not device workspace.",
        "required": false,
        "min": 1,
        "default": 96
      },
      {
        "name": "mimi_tail_graph_arena_mb",
        "type": "int",
        "description": "Mimi tail host graph-metadata arena size in MiB, not device workspace.",
        "required": false,
        "min": 1,
        "default": 512
      },
      {
        "name": "mimi_full_chunk_frames",
        "type": "int",
        "description": "Full-sequence decoder chunk frames.",
        "required": false,
        "min": 1,
        "default": 90
      },
      {
        "name": "mimi_stage2_chunk_frames",
        "type": "int",
        "description": "Second-stage decoder chunk frames.",
        "required": false,
        "min": 1,
        "default": 900
      },
      {
        "name": "use_full_mimi",
        "type": "bool",
        "description": "Use full-sequence Mimi decoding.",
        "required": false,
        "default": true
      }
    ],
    "load": [
      {
        "name": "language",
        "type": "string",
        "description": "Model language selection.",
        "required": false,
        "default": "english"
      }
    ]
  },
  "capabilities": {
    "clone": [
      "speaker_reference"
    ]
  },
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "ui": {
    "recommended_package": "pocket_tts_english_q8_0",
    "default_voice": "alba",
    "builtin_voices": [
      "alba"
    ],
    "tags": [
      "TTS",
      "Clone",
      "GGUF"
    ],
    "docs": [
      "docs/tts.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "pocket_tts_english_q8_0",
      "display_name": "PocketTTS English Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "PocketTTS-GGUF/english",
      "files": [
        "PocketTTS-GGUF/english/pocket-tts-english-q8_0.gguf",
        "PocketTTS-GGUF/english/embeddings/alba.safetensors"
      ],
      "strip_prefix": "PocketTTS-GGUF/english"
    },
    {
      "id": "pocket_tts_english_bf16",
      "display_name": "PocketTTS English BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "PocketTTS-GGUF/english",
      "files": [
        "PocketTTS-GGUF/english/pocket-tts-english-bf16.gguf",
        "PocketTTS-GGUF/english/embeddings/alba.safetensors"
      ],
      "strip_prefix": "PocketTTS-GGUF/english"
    },
    {
      "id": "pocket_tts_french_q8_0",
      "display_name": "PocketTTS French Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "PocketTTS-GGUF/french",
      "files": [
        "PocketTTS-GGUF/french/pocket-tts-french-q8_0.gguf",
        "PocketTTS-GGUF/french/embeddings/cosette.safetensors"
      ],
      "strip_prefix": "PocketTTS-GGUF/french"
    },
    {
      "id": "pocket_tts_french_bf16",
      "display_name": "PocketTTS French BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "PocketTTS-GGUF/french",
      "files": [
        "PocketTTS-GGUF/french/pocket-tts-french-bf16.gguf",
        "PocketTTS-GGUF/french/embeddings/cosette.safetensors"
      ],
      "strip_prefix": "PocketTTS-GGUF/french"
    },
    {
      "id": "pocket_tts_german_q8_0",
      "display_name": "PocketTTS German Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "PocketTTS-GGUF/german",
      "files": [
        "PocketTTS-GGUF/german/pocket-tts-german-q8_0.gguf"
      ],
      "strip_prefix": "PocketTTS-GGUF/german"
    },
    {
      "id": "pocket_tts_german_bf16",
      "display_name": "PocketTTS German BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "PocketTTS-GGUF/german",
      "files": [
        "PocketTTS-GGUF/german/pocket-tts-german-bf16.gguf"
      ],
      "strip_prefix": "PocketTTS-GGUF/german"
    },
    {
      "id": "pocket_tts_italian_q8_0",
      "display_name": "PocketTTS Italian Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "PocketTTS-GGUF/italian",
      "files": [
        "PocketTTS-GGUF/italian/pocket-tts-italian-q8_0.gguf"
      ],
      "strip_prefix": "PocketTTS-GGUF/italian"
    },
    {
      "id": "pocket_tts_italian_bf16",
      "display_name": "PocketTTS Italian BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
)AUDIOCPP_SPEC" R"AUDIOCPP_SPEC(      "target_directory": "PocketTTS-GGUF/italian",
      "files": [
        "PocketTTS-GGUF/italian/pocket-tts-italian-bf16.gguf"
      ],
      "strip_prefix": "PocketTTS-GGUF/italian"
    },
    {
      "id": "pocket_tts_portuguese_q8_0",
      "display_name": "PocketTTS Portuguese Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "PocketTTS-GGUF/portuguese",
      "files": [
        "PocketTTS-GGUF/portuguese/pocket-tts-portuguese-q8_0.gguf"
      ],
      "strip_prefix": "PocketTTS-GGUF/portuguese"
    },
    {
      "id": "pocket_tts_portuguese_bf16",
      "display_name": "PocketTTS Portuguese BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "PocketTTS-GGUF/portuguese",
      "files": [
        "PocketTTS-GGUF/portuguese/pocket-tts-portuguese-bf16.gguf"
      ],
      "strip_prefix": "PocketTTS-GGUF/portuguese"
    },
    {
      "id": "pocket_tts_spanish_q8_0",
      "display_name": "PocketTTS Spanish Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "PocketTTS-GGUF/spanish",
      "files": [
        "PocketTTS-GGUF/spanish/pocket-tts-spanish-q8_0.gguf"
      ],
      "strip_prefix": "PocketTTS-GGUF/spanish"
    },
    {
      "id": "pocket_tts_spanish_bf16",
      "display_name": "PocketTTS Spanish BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "PocketTTS-GGUF/spanish",
      "files": [
        "PocketTTS-GGUF/spanish/pocket-tts-spanish-bf16.gguf"
      ],
      "strip_prefix": "PocketTTS-GGUF/spanish"
    },
    {
      "id": "pocket_tts_english_safetensors",
      "display_name": "PocketTTS English Safetensors",
      "format": "safetensors",
      "precision": "native",
      "target_directory": "pocket-tts",
      "files": [
        "languages/english/embeddings/alba.safetensors",
        "languages/english/embeddings/anna.safetensors",
        "languages/english/embeddings/azelma.safetensors",
        "languages/english/embeddings/bill_boerst.safetensors",
        "languages/english/embeddings/caro_davy.safetensors",
        "languages/english/embeddings/charles.safetensors",
        "languages/english/embeddings/cosette.safetensors",
        "languages/english/embeddings/eponine.safetensors",
        "languages/english/embeddings/estelle.safetensors",
        "languages/english/embeddings/eve.safetensors",
        "languages/english/embeddings/fantine.safetensors",
        "languages/english/embeddings/george.safetensors",
        "languages/english/embeddings/giovanni.safetensors",
        "languages/english/embeddings/jane.safetensors",
        "languages/english/embeddings/javert.safetensors",
        "languages/english/embeddings/jean.safetensors",
        "languages/english/embeddings/juergen.safetensors",
        "languages/english/embeddings/lola.safetensors",
        "languages/english/embeddings/marius.safetensors",
        "languages/english/embeddings/mary.safetensors",
        "languages/english/embeddings/michael.safetensors",
        "languages/english/embeddings/paul.safetensors",
        "languages/english/embeddings/peter_yearsley.safetensors",
        "languages/english/embeddings/rafael.safetensors",
        "languages/english/embeddings/stuart_bell.safetensors",
        "languages/english/embeddings/vera.safetensors",
        "languages/english/model.safetensors",
        "languages/english/tokenizer.model"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "kyutai/pocket-tts",
        "gated": true
      }
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "tokenizer": "model:tokenizer.model"
      },
      "optional_files": {
        "config": "model:config.yaml"
      },
      "tensors": {
        "weights": "weights:"
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "language": "languages/english"
      },
      "files": {
        "tokenizer": "language:tokenizer.model"
      },
      "optional_files": {
        "config": "language:config.yaml"
      },
      "tensors": {
        "weights": "language:model.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"qwen3_asr", R"AUDIOCPP_SPEC({
  "family": "qwen3_asr",
  "display_name": "Qwen3-ASR",
  "description": "Qwen ASR model family for language identification and speech recognition across 30 languages, 22 Chinese dialects, and multiple English accents, with robustness for noisy, long-form, and singing audio.",
  "category": "asr",
  "status": "supported",
  "tasks": [
    "asr"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "zh",
    "en",
    "yue",
    "ar",
    "de",
    "fr",
    "es",
    "pt",
    "id",
    "it",
    "ko",
    "ru",
    "th",
    "vi",
    "ja",
    "tr",
    "hi",
    "ms",
    "nl",
    "sv",
    "da",
    "fi",
    "pl",
    "cs",
    "fil",
    "fa",
    "el",
    "hu",
    "mk",
    "ro",
    "zh dialects"
  ],
  "capabilities": {
    "asr": [
      "word_timestamps",
      "vad_chunking",
      "partial_results"
    ]
  },
  "options": {
    "request": [
      {
        "name": "language",
        "type": "string",
        "description": "Recognition language code or label. Omit to detect language automatically; Auto also selects automatic detection.",
        "required": false
      },
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum generated transcript tokens; omitted uses the checkpoint generation_config.json (512 when absent).",
        "required": false,
        "min": 1
      },
      {
        "name": "return_timestamps",
        "type": "bool",
        "description": "Return word-level timestamps by running Qwen3 ForcedAligner after ASR; default false and requires forced_aligner_path when enabled. Offline only; streaming rejects true even when an aligner is configured.",
        "required": false,
        "default": false
      },
      {
        "name": "audio_chunk_mode",
        "type": "enum",
        "description": "Audio chunking mode; default auto uses fixed chunks normally and VAD chunks when timestamps are requested. Offline only; streaming uses fixed-duration windows regardless of this selection.",
        "values": [
          "auto",
          "fixed",
          "vad",
          "none"
        ],
        "required": false,
        "default": "auto"
      },
      {
        "name": "audio_chunk_duration_sec",
        "type": "float",
        "description": "Maximum audio chunk duration in seconds; must be > 0 when chunking or streaming. Ignored with audio_chunk_mode=none offline. Default 30 for streaming and offline transcription, or 15 for offline timestamps/VAD chunking.",
        "required": false,
        "min": 0
      },
      {
        "name": "clamp_timestamps_to_audio",
        "type": "bool",
        "description": "Opt-in guard for word timestamp output: keep repaired forced-aligner word spans inside the local audio chunk. Defaults to false to preserve existing timestamp repair behavior.",
        "required": false,
        "default": false
      },
      {
        "name": "preserve_punctuation",
        "type": "bool",
        "description": "Opt-in text output mode for timestamped chunked ASR: preserve ASR punctuation in text_output instead of rebuilding text from aligned words.",
        "required": false,
        "default": false
      }
    ],
    "session": [
      {
        "name": "lora",
        "type": "path",
        "description": "PEFT LoRA adapter directory or checkpoint file; merged into matching encoder/decoder weights at session creation.",
        "required": false
      },
      {
        "name": "lora_scale",
        "type": "float",
        "description": "Multiplier for the adapter's alpha/r scaling; default 1.",
        "required": false,
        "default": 1.0
      },
      {
        "name": "forced_aligner_path",
        "type": "path",
        "description": "Optional Qwen3 ForcedAligner model path required for return_timestamps.",
        "required": false
      },
      {
        "name": "vad_model_path",
        "type": "path",
        "description": "Optional Silero VAD model path for VAD chunking; default assets/framework/models/silero_vad.",
        "required": false,
        "default": "assets/framework/models/silero_vad"
      },
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Shared text decoder weight storage fallback; default native.",
        "required": false,
        "default": "native",
        "preset": "weight_type_full"
      },
      {
        "name": "audio_encoder_weight_type",
        "type": "enum",
        "description": "Audio encoder weight storage type; default native.",
        "required": false,
        "default": "native",
        "preset": "weight_type_conv"
      },
      {
        "name": "text_decoder_weight_type",
        "type": "enum",
        "description": "Text decoder matmul weight storage type; defaults to weight_type when set, otherwise native.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "audio_encoder_graph_arena_mb",
        "type": "int",
        "description": "Audio encoder graph arena size in MiB; default 128.",
        "required": false,
        "min": 1,
        "default": 128
      },
      {
        "name": "text_decoder_prefill_graph_arena_mb",
        "type": "int",
        "description": "Text decoder prefill graph arena size in MiB; default 256.",
        "required": false,
        "min": 1,
        "default": 256
      },
      {
        "name": "text_decoder_decode_graph_arena_mb",
        "type": "int",
        "description": "Text decoder cached-step graph arena size in MiB; default 256.",
        "required": false,
        "min": 1,
        "default": 256
      },
      {
        "name": "text_decoder_weight_context_mb",
        "type": "int",
        "description": "Text decoder weight context size in MiB; default 64.",
        "required": false,
        "min": 1,
        "default": 64
      }
    ],
    "load": []
  },
  "runtime": {
    "tags": [
      "gguf",
      "stream"
    ]
  },
  "ui": {
    "recommended_package": "qwen3_asr_1_7b_q8_0",
    "tags": [
      "ASR",
      "GGUF",
      "Stream"
    ],
    "docs": [
      "docs/models/qwen3_asr.md",
      "docs/asr.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "qwen3_asr_1_7b_q8_0",
      "display_name": "Qwen3-ASR 1.7B Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Qwen3-ASR-1.7B-GGUF",
      "files": [
        "Qwen3-ASR-1.7B-GGUF/qwen3-asr-1.7b-q8_0.gguf"
      ],
      "strip_prefix": "Qwen3-ASR-1.7B-GGUF"
    },
    {
      "id": "qwen3_asr_1_7b_f16",
      "display_name": "Qwen3-ASR 1.7B F16 GGUF",
      "format": "gguf",
      "precision": "f16",
      "target_directory": "Qwen3-ASR-1.7B-GGUF",
      "files": [
        "Qwen3-ASR-1.7B-GGUF/qwen3-asr-1.7b-f16.gguf"
      ],
      "strip_prefix": "Qwen3-ASR-1.7B-GGUF"
    },
    {
      "id": "qwen3_asr_0_6b_q8_0",
      "display_name": "Qwen3-ASR 0.6B Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Qwen3-ASR-0.6B-GGUF",
      "files": [
        "Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-q8_0.gguf"
      ],
      "strip_prefix": "Qwen3-ASR-0.6B-GGUF"
    },
    {
      "id": "qwen3_asr_0_6b_f16",
      "display_name": "Qwen3-ASR 0.6B F16 GGUF",
      "format": "gguf",
      "precision": "f16",
      "target_directory": "Qwen3-ASR-0.6B-GGUF",
      "files": [
        "Qwen3-ASR-0.6B-GGUF/qwen3-asr-0.6b-f16.gguf"
      ],
      "strip_prefix": "Qwen3-ASR-0.6B-GGUF"
    },
    {
      "id": "qwen3_asr_1_7b_safetensors",
      "display_name": "Qwen3-ASR 1.7B HF Safetensors",
      "format": "safetensors",
      "precision": "native",
      "target_directory": "Qwen3-ASR-1.7B-hf",
      "files": [
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "Qwen/Qwen3-ASR-1.7B-hf"
      }
    },
    {
      "id": "qwen3_asr_0_6b_safetensors",
      "display_name": "Qwen3-ASR 0.6B Safetensors",
      "format": "safetensors",
      "precision": "native",
      "target_directory": "Qwen3-ASR-0.6B",
      "files": [
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "tokenizer_config.json"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "Qwen/Qwen3-ASR-0.6B"
      }
    },
    {
      "id": "qwencleo_asr_q8_0",
      "display_name": "QwenCleo-ASR Egyptian Arabic Q8_0 GGUF",
      "description": "Egyptian Arabic and Arabic-English code-switching fine-tune of Qwen3-ASR-1.7B from mohammedaly22/QwenCleo-ASR. Use language=Arabic.",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "QwenCleo-ASR-GGUF",
      "files": [
        "qwencleo-asr-q8_0.gguf"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "mohammedaly22/QwenCleo-ASR-GGUF"
      }
    },
    {
      "id": "qwencleo_asr_f16",
      "display_name": "QwenCleo-ASR Egyptian Arabic F16 GGUF",
      "description": "Egyptian Arabic and Arabic-English code-switching fine-tune of Qwen3-ASR-1.7B from mohammedaly22/QwenCleo-ASR. Use language=Arabic.",
      "format": "gguf",
      "precision": "f16",
      "target_directory": "QwenCleo-ASR-GGUF",
      "files": [
        "qwencleo-asr-f16.gguf"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "mohammedaly22/QwenCleo-ASR-GGUF"
      }
    },
    {
      "id": "qwencleo_asr_safetensors",
      "display_name": "QwenCleo-ASR Egyptian Arabic Safetensors",
      "description": "Egyptian Arabic and Arabic-English code-switching fine-tune of Qwen3-ASR-1.7B from mohammedaly22/QwenCleo-ASR. Use language=Arabic.",
      "format": "safetensors",
      "precision": "native",
      "target_directory": "QwenCleo-ASR",
      "files": [
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "chat_template.json"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "mohammedaly22/QwenCleo-ASR"
      }
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_config": "model:tokenizer_config.json"
      },
      "optional_files": {
        "preprocessor_config": "model:preprocessor_config.json",
        "processor_config": "model:processor_config.json",
        "chat_template": "model:chat_template.json",
        "chat_template_jinja": "model:chat_template.jinja",
        "vocab": "model:vocab.json",
        "merges": "model:merges.txt",
        "tokenizer_json": "model:tokenizer.json"
      },
      "tensors": {
        "weights": "weights:"
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_config": "model:tokenizer_config.json"
)AUDIOCPP_SPEC" R"AUDIOCPP_SPEC(      },
      "optional_files": {
        "preprocessor_config": "model:preprocessor_config.json",
        "processor_config": "model:processor_config.json",
        "chat_template": "model:chat_template.json",
        "chat_template_jinja": "model:chat_template.jinja",
        "vocab": "model:vocab.json",
        "merges": "model:merges.txt",
        "tokenizer_json": "model:tokenizer.json"
      },
      "tensors": {
        "weights": "model:model.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"qwen3_forced_aligner", R"AUDIOCPP_SPEC({
  "family": "qwen3_forced_aligner",
  "display_name": "Qwen3 Forced Aligner",
  "description": "Qwen3 non-autoregressive forced aligner that aligns transcript text to speech and returns word- or character-level timestamps across 11 supported languages.",
  "category": "speech_analysis",
  "status": "supported",
  "tasks": [
    "align"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "zh",
    "en",
    "yue",
    "fr",
    "de",
    "it",
    "ja",
    "ko",
    "pt",
    "ru",
    "es"
  ],
  "capabilities": {
    "align": [
      "word_timestamps"
    ]
  },
  "options": {
    "request": [
      {
        "name": "clamp_timestamps_to_audio",
        "type": "bool",
        "description": "Opt-in guard for word timestamp output: keep repaired word spans inside the local audio input. Defaults to false to preserve existing timestamp repair behavior.",
        "required": false,
        "default": false
      }
    ],
    "session": [
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Shared thinker matmul storage; does not override audio encoder storage.",
        "required": false,
        "preset": "weight_type_full",
        "default": "native"
      },
      {
        "name": "audio_encoder_weight_type",
        "type": "enum",
        "description": "Audio encoder matmul storage.",
        "required": false,
        "values": [
          "native",
          "f32",
          "f16"
        ],
        "default": "native"
      },
      {
        "name": "thinker_weight_type",
        "type": "enum",
        "description": "Thinker matmul storage; inherits weight_type when omitted.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "audio_encoder_graph_arena_mb",
        "type": "int",
        "description": "Audio encoder graph metadata arena. Size in MiB; must be positive.",
        "required": false,
        "min": 1,
        "default": 128
      },
      {
        "name": "thinker_prefill_graph_arena_mb",
        "type": "int",
        "description": "Thinker prefill graph metadata arena. Size in MiB; must be positive.",
        "required": false,
        "min": 1,
        "default": 256
      },
      {
        "name": "thinker_decode_graph_arena_mb",
        "type": "int",
        "description": "Thinker cached-step graph metadata arena. Size in MiB; must be positive.",
        "required": false,
        "min": 1,
        "default": 256
      },
      {
        "name": "thinker_weight_context_mb",
        "type": "int",
        "description": "Thinker weight metadata context. Size in MiB; must be positive.",
        "required": false,
        "min": 1,
        "default": 64
      }
    ],
    "load": []
  },
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "ui": {
    "recommended_package": "qwen3_forced_aligner_0_6b_q8_0",
    "tags": [
      "Align",
      "GGUF"
    ],
    "docs": [
      "docs/models/qwen3_forced_aligner.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "qwen3_forced_aligner_0_6b_q8_0",
      "display_name": "Qwen3 Forced Aligner 0.6B Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Qwen3-ForcedAligner-0.6B-GGUF",
      "files": [
        "Qwen3-ForcedAligner-0.6B-GGUF/qwen3-forced-aligner-0.6b-q8_0.gguf"
      ],
      "strip_prefix": "Qwen3-ForcedAligner-0.6B-GGUF"
    },
    {
      "id": "qwen3_forced_aligner_0_6b_f16",
      "display_name": "Qwen3 Forced Aligner 0.6B F16 GGUF",
      "format": "gguf",
      "precision": "f16",
      "target_directory": "Qwen3-ForcedAligner-0.6B-GGUF",
      "files": [
        "Qwen3-ForcedAligner-0.6B-GGUF/qwen3-forced-aligner-0.6b-f16.gguf"
      ],
      "strip_prefix": "Qwen3-ForcedAligner-0.6B-GGUF"
    },
    {
      "id": "qwen3_forced_aligner_0_6b_safetensors",
      "display_name": "Qwen3 Forced Aligner 0.6B Safetensors",
      "format": "safetensors",
      "precision": "native",
      "target_directory": "Qwen3-ForcedAligner-0.6B",
      "files": [
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "tokenizer_config.json"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "Qwen/Qwen3-ForcedAligner-0.6B"
      }
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_config": "model:tokenizer_config.json"
      },
      "optional_files": {
        "preprocessor_config": "model:preprocessor_config.json",
        "processor_config": "model:processor_config.json",
        "chat_template": "model:chat_template.json",
        "chat_template_jinja": "model:chat_template.jinja",
        "vocab": "model:vocab.json",
        "merges": "model:merges.txt",
        "tokenizer_json": "model:tokenizer.json"
      },
      "tensors": {
        "weights": "weights:"
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_config": "model:tokenizer_config.json"
      },
      "optional_files": {
        "preprocessor_config": "model:preprocessor_config.json",
        "processor_config": "model:processor_config.json",
        "chat_template": "model:chat_template.json",
        "chat_template_jinja": "model:chat_template.jinja",
        "vocab": "model:vocab.json",
        "merges": "model:merges.txt",
        "tokenizer_json": "model:tokenizer.json"
      },
      "tensors": {
        "weights": "model:model.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"qwen3_tts", R"AUDIOCPP_SPEC({
  "family": "qwen3_tts",
  "display_name": "Qwen3-TTS",
  "description": "Qwen3-TTS for controllable 10-language synthesis, 3-second voice cloning, CustomVoice, and VoiceDesign.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts",
    "clone",
    "design"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "zh",
    "en",
    "ja",
    "ko",
    "de",
    "fr",
    "ru",
    "pt",
    "es",
    "it"
  ],
  "capabilities": {
    "clone": [
      "speaker_reference"
    ],
    "design": [
      "voice_design"
    ]
  },
  "options": {
    "request": [
      {
        "name": "stream_chunk_policy",
        "type": "enum",
        "description": "Streaming codec chunk schedule: grow starts with one frame and doubles to stream_frames_per_event; fixed uses that size throughout.",
        "required": false,
        "default": "grow",
        "values": [
          "grow",
          "fixed"
        ]
      },
      {
        "name": "stream_frames_per_event",
        "type": "int",
        "description": "Codec frames per fixed streaming event, or the maximum for growing events. Smaller values reduce chunk latency but increase decoding overhead.",
        "required": false,
        "default": 12,
        "min": 1
      },
      {
        "name": "language",
        "type": "string",
        "description": "Target synthesis language code or label; default auto lets the model infer from text and voice settings.",
        "required": false,
        "default": "auto"
      },
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum generated codec frames per text chunk; omitted uses the checkpoint generation_config.json (2048 when absent).",
        "required": false,
        "min": 1
      },
      {
        "name": "do_sample",
        "type": "bool",
        "description": "Sample the main codec stream instead of greedy decoding; default true.",
        "required": false,
        "default": true
      },
      {
        "name": "temperature",
        "type": "float",
        "description": "Main codec sampling temperature; must be > 0 when do_sample=true. Ignored when do_sample=false; default 0.9.",
        "required": false,
        "min": 0,
        "default": 0.9
      },
      {
        "name": "top_k",
        "type": "int",
        "description": "Main codec top-k sampling limit; default 50, 0 disables top-k filtering.",
        "required": false,
        "min": 0,
        "default": 50
      },
      {
        "name": "top_p",
        "type": "float",
        "description": "Main codec nucleus sampling limit; default 1.0.",
        "required": false,
        "min": 0,
        "max": 1,
        "default": 1
      },
      {
        "name": "repetition_penalty",
        "type": "float",
        "description": "Main codec repetition penalty; must be > 0, default 1.05.",
        "required": false,
        "min": 0,
        "default": 1.05
      },
      {
        "name": "subtalker_do_sample",
        "type": "bool",
        "description": "Enable subtalker sampling for the remaining audio codebooks instead of greedy decoding; default true.",
        "required": false,
        "default": true
      },
      {
        "name": "subtalker_temperature",
        "type": "float",
        "description": "Subtalker sampling temperature; must be > 0 when subtalker_do_sample=true. Ignored when subtalker_do_sample=false; default 0.9.",
        "required": false,
        "min": 0,
        "default": 0.9
      },
      {
        "name": "subtalker_top_k",
        "type": "int",
        "description": "Subtalker top-k sampling limit; default 50, 0 disables top-k filtering.",
        "required": false,
        "min": 0,
        "default": 50
      },
      {
        "name": "subtalker_top_p",
        "type": "float",
        "description": "Subtalker nucleus sampling limit; default 1.0.",
        "required": false,
        "min": 0,
        "max": 1,
        "default": 1
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Codec sampling seed; omitted requests choose a random seed.",
        "required": false,
        "min": 0,
        "max": 4294967295
      },
      {
        "name": "reference_text",
        "type": "string",
        "description": "Transcript matching the reference audio for voice cloning; required unless x_vector_only_mode=true.",
        "required": false
      },
      {
        "name": "x_vector_only_mode",
        "type": "bool",
        "description": "Use only the speaker embedding for voice cloning instead of ICL reference codec prompting; default false.",
        "required": false,
        "default": false
      },
      {
        "name": "instruct",
        "type": "string",
        "description": "Optional natural-language voice or style instruction for VoiceDesign and CustomVoice variants; empty instructions are accepted.",
        "required": false
      },
      {
        "name": "voice_id",
        "type": "enum",
        "description": "Named preset speaker from the CustomVoice checkpoint. Legacy speaker remains accepted.",
        "values": [
          "aiden",
          "dylan",
          "eric",
          "ono_anna",
          "ryan",
          "serena",
          "sohee",
          "uncle_fu",
          "vivian"
        ],
        "required": false
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Maximum UTF-8 codepoints per long-form text chunk; default 8192.",
        "required": false,
        "min": 1,
        "default": 8192
      }
    ],
    "session": [
      {
        "name": "lora",
        "type": "path",
        "description": "PEFT LoRA adapter directory or checkpoint file; optional speaker_embedding and tts_config.json sidecars provide a trained custom voice.",
        "required": false
      },
      {
        "name": "lora_scale",
        "type": "float",
        "description": "Multiplier for the adapter's alpha/r scaling; default 1.",
        "required": false,
        "default": 1.0
      },
      {
        "name": "mem_saver",
        "type": "bool",
        "description": "Release the talker cached-step graph after each request; default false.",
        "required": false,
        "default": false
      },
      {
        "name": "stitch_decode",
        "type": "bool",
        "description": "Voice the concatenated speech codes of all text chunks in one decoder pass instead of voicing each chunk separately; default false. Per-chunk voicing re-voices the voice-clone reference once per chunk and restarts the stateful vocoder cache at every chunk boundary; the stitched pass costs device memory proportional to the utterance.",
        "required": false,
        "default": false
      },
      {
        "name": "talker_kv_cache_alignment",
        "type": "int",
        "description": "Round talker KV capacity to this many rows. Defaults to 1 (no padding), or 256 with perf_mode=optimized. Explicit values override the preset. Larger alignments may use more memory and change numerical results.",
        "min": 1,
        "default": 1,
        "required": false
      },
      {
        "name": "stream_decoder",
        "type": "enum",
        "description": "GGML streaming decoder; stateful carries convolution and attention history and caches graphs for exact chunk lengths. Uses more graph memory and can change audio; default windowed preserves existing behavior.",
        "values": ["windowed", "stateful"],
        "default": "windowed",
        "required": false
      },
      {
        "name": "perf_mode",
        "type": "enum",
        "description": "Performance preset; default off. flash_attention enables flash attention; optimized also defaults convolution weights to f16, streaming decoding to stateful, and talker KV alignment to 256. Explicit session options override those defaults. May change audio and increase VRAM.",
        "values": ["off", "flash_attention", "optimized"],
        "required": false,
        "default": "off"
      },
      {
        "name": "voice_prompt_cache_slots",
        "type": "int",
        "description": "Voice prompt cache slots; default 1.",
        "required": false,
        "min": 0,
        "default": 1
      },
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Shared talker matmul weight storage type; default native.",
        "required": false,
        "default": "native",
        "preset": "weight_type_full"
      },
      {
        "name": "talker_weight_type",
        "type": "enum",
        "description": "Talker weight storage type; defaults to weight_type when set, otherwise native.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "speech_encoder_weight_type",
        "type": "enum",
        "description": "Reference speech encoder matmul weight storage type; default native.",
        "required": false,
        "default": "native",
        "preset": "weight_type_full"
      },
      {
        "name": "speech_decoder_weight_type",
        "type": "enum",
        "description": "Speech decoder matmul weight storage type; default native.",
        "required": false,
        "default": "native",
        "preset": "weight_type_full"
      },
      {
        "name": "conv_weight_type",
        "type": "enum",
        "description": "Speech tokenizer and speaker-encoder convolution weight storage type; default f32.",
        "required": false,
        "default": "f32",
        "preset": "weight_type_conv"
      },
      {
        "name": "exec_plan",
        "type": "string",
        "required": false,
        "default": "{}",
        "description": "JSON object of component execution plans. Component: speech_decoder. Each plan accepts impl, backend, artifacts, and params. impl is default/ggml/rknn. GGML supports the session backend. RKNN requires artifacts.main, optionally artifacts.first for the first streaming group, and ENGINE_ENABLE_RKNN; omit backend. RKNN skips GGML decoder weights. Neither implementation takes params."
      },
      {
        "name": "talker_graph_arena_mb",
        "type": "int",
        "description": "Talker graph arena size in MiB; default 32.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "speech_encoder_graph_arena_mb",
        "type": "int",
        "description": "Reference speech encoder graph arena size in MiB; default 32.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "speech_decoder_graph_arena_mb",
        "type": "int",
        "description": "Speech decoder graph arena size in MiB; default 32.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "speaker_encoder_graph_arena_mb",
        "type": "int",
        "description": "Speaker encoder graph arena size in MiB; default 32.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "talker_constant_context_mb",
        "type": "int",
        "description": "Talker constant tensor context size in MiB; default 4.",
        "required": false,
        "min": 1,
        "default": 4
      },
      {
        "name": "code_predictor_constant_context_mb",
        "type": "int",
        "description": "Code predictor constant tensor context size in MiB; default 4.",
        "required": false,
        "min": 1,
        "default": 4
      },
      {
        "name": "speech_decoder_constant_context_mb",
)AUDIOCPP_SPEC" R"AUDIOCPP_SPEC(        "type": "int",
        "description": "Speech decoder constant tensor context size in MiB; default 4.",
        "required": false,
        "min": 1,
        "default": 4
      }
    ],
    "load": []
  },
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "ui": {
    "recommended_package": "qwen3_tts_1_7b_base_q8_0",
    "tags": [
      "TTS",
      "Clone",
      "Design",
      "GGUF"
    ],
    "docs": [
      "docs/models/qwen3_tts.md",
      "docs/tts.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "qwen3_tts_1_7b_base_q8_0",
      "display_name": "Qwen3 TTS 12Hz 1.7B Base Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Qwen3-TTS-12Hz-1.7B-Base-GGUF",
      "files": [
        "Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf"
      ],
      "strip_prefix": "Qwen3-TTS-12Hz-1.7B-Base-GGUF"
    },
    {
      "id": "qwen3_tts_1_7b_base_bf16",
      "display_name": "Qwen3 TTS 12Hz 1.7B Base BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "Qwen3-TTS-12Hz-1.7B-Base-GGUF",
      "files": [
        "Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-bf16.gguf"
      ],
      "strip_prefix": "Qwen3-TTS-12Hz-1.7B-Base-GGUF"
    },
    {
      "id": "qwen3_tts_1_7b_base_orig",
      "display_name": "Qwen3 TTS 12Hz 1.7B Base Original-Dtype GGUF",
      "format": "gguf",
      "precision": "orig",
      "target_directory": "Qwen3-TTS-12Hz-1.7B-Base-GGUF",
      "files": [
        "Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-orig.gguf"
      ],
      "strip_prefix": "Qwen3-TTS-12Hz-1.7B-Base-GGUF"
    },
    {
      "id": "qwen3_tts_1_7b_customvoice_q8_0",
      "display_name": "Qwen3 TTS 12Hz 1.7B CustomVoice Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF",
      "files": [
        "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf"
      ],
      "strip_prefix": "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF"
    },
    {
      "id": "qwen3_tts_1_7b_customvoice_bf16",
      "display_name": "Qwen3 TTS 12Hz 1.7B CustomVoice BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF",
      "files": [
        "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-bf16.gguf"
      ],
      "strip_prefix": "Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF"
    },
    {
      "id": "qwen3_tts_1_7b_voicedesign_q8_0",
      "display_name": "Qwen3 TTS 12Hz 1.7B VoiceDesign Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF",
      "files": [
        "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-q8_0.gguf"
      ],
      "strip_prefix": "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF"
    },
    {
      "id": "qwen3_tts_1_7b_voicedesign_bf16",
      "display_name": "Qwen3 TTS 12Hz 1.7B VoiceDesign BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF",
      "files": [
        "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF/qwen3-tts-12hz-1.7b-voicedesign-bf16.gguf"
      ],
      "strip_prefix": "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF"
    },
    {
      "id": "qwen3_tts_0_6b_base_q8_0",
      "display_name": "Qwen3 TTS 12Hz 0.6B Base Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Qwen3-TTS-12Hz-0.6B-Base-GGUF",
      "files": [
        "Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-q8_0.gguf"
      ],
      "strip_prefix": "Qwen3-TTS-12Hz-0.6B-Base-GGUF"
    },
    {
      "id": "qwen3_tts_0_6b_base_bf16",
      "display_name": "Qwen3 TTS 12Hz 0.6B Base BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "Qwen3-TTS-12Hz-0.6B-Base-GGUF",
      "files": [
        "Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-bf16.gguf"
      ],
      "strip_prefix": "Qwen3-TTS-12Hz-0.6B-Base-GGUF"
    },
    {
      "id": "qwen3_tts_1_7b_base_safetensors",
      "display_name": "Qwen3 TTS 12Hz 1.7B Base Safetensors",
      "format": "safetensors",
      "precision": "native",
      "target_directory": "Qwen3-TTS-12Hz-1.7B-Base",
      "files": [
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "speech_tokenizer/config.json",
        "speech_tokenizer/model.safetensors",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
      }
    },
    {
      "id": "qwen3_tts_0_6b_base_speech_decoder_rk3588",
      "display_name": "Qwen3 TTS 12Hz 0.6B NPU Speech Decoder RKNN Pair (RK3588)",
      "format": "rknn",
      "precision": "f16",
      "target_directory": "Qwen3-TTS-12Hz-0.6B-Base-GGUF",
      "files": [
        "rk3588/qwen3-tts/vocoder_stateful_16_fp16.rknn",
        "rk3588/qwen3-tts/vocoder_stateful_64b_fp16.rknn"
      ],
      "strip_prefix": "rk3588/qwen3-tts",
      "description": "Pre-compiled RK3588 engine pair (chunk 16 for the first streaming group, chunk 64 for the rest) for the qwen3_tts RKNN speech decoder (qwen3_tts.exec_plan, artifacts.main/first); installs beside the 0.6B GGUF weights and is named by bare file name. Built by tools/rknn from the Qwen3-TTS-12Hz speech tokenizer decoder; see docs/build/rockchip-npu.md.",
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "wOvANAI/rknn-tts-engines",
        "revision": "main",
        "gated": false
      }
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "vocab": "model:vocab.json",
        "merges": "model:merges.txt",
        "speech_tokenizer_config": "model:speech_tokenizer/config.json"
      },
      "tensors": {
        "model_weights": {
          "source": "weights:",
          "prefix": "model_weights"
        },
        "speech_tokenizer_weights": {
          "source": "weights:",
          "prefix": "speech_tokenizer_weights"
        }
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "vocab": "model:vocab.json",
        "merges": "model:merges.txt",
        "speech_tokenizer_config": "model:speech_tokenizer/config.json"
      },
      "tensors": {
        "model_weights": "model:model.safetensors",
        "speech_tokenizer_weights": "model:speech_tokenizer/model.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"sense_asr", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "sense_asr",
  "display_name": "SenseVoice-Small",
  "description": "SenseVoice-Small multilingual speech recognition with rich event/emotion/ITN tags via a SAN-M encoder and CTC head, ported to audio.cpp.",
  "category": "asr",
  "status": "community",
  "tasks": [
    "asr"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "auto",
    "zh",
    "en",
    "yue",
    "ja",
    "ko",
    "pt",
    "ru",
    "es",
    "it",
    "fr",
    "de",
    "nl",
    "pl",
    "tr",
    "ar",
    "hi",
    "vi",
    "th",
    "id",
    "ms",
    "fa",
    "nospeech"
  ],
  "capabilities": {
    "asr": [
      "vad_chunking",
      "partial_results"
    ]
  },
  "options": {
    "request": [
      {
        "name": "language",
        "type": "string",
        "description": "Recognition language, or auto to let the model infer it from the audio.",
        "required": false,
        "default": "auto"
      },
      {
        "name": "enable_itn",
        "type": "bool",
        "description": "Enable inverse text normalization (adds the withitn query token).",
        "required": false,
        "default": true
      },
      {
        "name": "keep_tags",
        "type": "bool",
        "description": "Keep <|event|>/<|emotion|>/<|language|> tags inline in the output text.",
        "required": false,
        "default": false
      },
      {
        "name": "audio_chunk_mode",
        "type": "enum",
        "description": "Offline chunk mode: auto, fixed, vad, or none. Streaming always uses fixed-duration windows.",
        "values": [
          "auto",
          "fixed",
          "vad",
          "none"
        ],
        "required": false,
        "default": "auto"
      },
      {
        "name": "audio_chunk_duration_sec",
        "type": "float",
        "description": "Positive duration rounding to at least one sample; sets fixed windows and the VAD maximum chunk length.",
        "required": false,
        "default": 30
      }
    ],
    "session": [
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Shared model weight storage type.",
        "preset": "weight_type_full",
        "required": false,
        "default": "native"
      },
      {
        "name": "encoder_graph_arena_mb",
        "type": "int",
        "description": "Encoder graph arena size in MB.",
        "required": false,
        "min": 1,
        "default": 1024
      },
      {
        "name": "vad_model_path",
        "type": "string",
        "description": "Path to the Silero VAD model directory used by automatic audio chunking.",
        "required": false,
        "default": "assets/framework/models/silero_vad"
      }
    ],
    "load": []
  },
  "runtime": {
    "tags": [
      "gguf",
      "server",
      "stream",
      "cuda",
      "metal",
      "cpu"
    ]
  },
  "packages": [
    {
      "id": "sensevoice_small_q8",
      "display_name": "SenseVoice-Small Q8 GGUF",
      "description": "audio.cpp GGUF built from the SenseVoice-Small checkpoint via the SenseVoice llama.cpp export script.",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "SenseVoice-Small-GGUF",
      "files": [
        "sensevoice-small-q8-audiocpp-v1.gguf"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "FunAudioLLM/SenseVoiceSmall-GGUF-audiocpp",
        "revision": "5c3fcfe748a8714216bc135476d5863084fddb72",
        "gated": false
      }
    }
  ],
  "dependencies": [],
  "ui": {
    "recommended_package": "sensevoice_small_q8",
    "tags": [
      "ASR",
      "GGUF",
      "Stream"
    ],
    "docs": [
      "docs/models/sense_asr.md"
    ],
    "summary": "SenseVoice-Small transcription with event/emotion tags and ITN."
  },
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {},
      "optional_files": {},
      "tensors": {
        "weights": "weights:"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"sheetsage2", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "sheetsage2",
  "display_name": "SheetSage2",
  "description": "SheetSage2 audio-to-symbolic transcription. This native path consumes an input recording from a self-contained GGUF and emits an ABC score artifact.",
  "category": "audio_tools",
  "status": "supported",
  "tasks": [
    "midi"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "music"
  ],
  "runtime": {
    "tags": [
      "gguf",
      "cuda"
    ]
  },
  "capabilities": {
    "midi": [
      "midi_artifact"
    ]
  },
  "options": {
    "request": [
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum total decoder sequence length; default follows the embedded model context. Omitted uses checkpoint max_output_seq_len.",
        "required": false,
        "min": 1
      }
    ],
    "session": [
      {
        "name": "attention_tile_rows",
        "type": "int",
        "description": "Query rows per encoder attention tile on any backend; 0 disables tiling. Use 1024 to bound each score tensor below 512 MiB for the 300-second window.",
        "required": false,
        "min": 0,
        "default": 0
      },
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Encoder and decoder weight storage override.",
        "required": false,
        "default": "native",
        "values": [
          "native",
          "f32",
          "f16",
          "bf16",
          "q4_0",
          "q4_k"
        ]
      },
      {
        "name": "weight_context_mb",
        "type": "int",
        "description": "Weight context arena size in MiB; default 1024.",
        "required": false,
        "min": 1,
        "default": 1024
      },
      {
        "name": "decoder_graph_arena_mb",
        "type": "int",
        "description": "Encoder/decoder graph arena size in MiB; default 1536.",
        "required": false,
        "min": 1,
        "default": 1536
      }
    ],
    "load": []
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/SheetSage2-GGUF",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "sheetsage2_orig",
      "display_name": "SheetSage2 Original-Dtype GGUF",
      "default": true,
      "format": "gguf",
      "precision": "orig",
      "target_directory": "SheetSage2-GGUF",
      "files": [
        "sheetsage2-orig.gguf"
      ]
    }
  ],
  "dependencies": [],
  "ui": {
    "recommended_package": "sheetsage2_orig",
    "tags": [
      "Music",
      "MIDI",
      "GGUF"
    ],
    "docs": []
  },
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json"
      },
      "tensors": {
        "weights": "weights:"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"soprano_tts", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "soprano_tts",
  "display_name": "Soprano",
  "description": "Soprano is an ultra-lightweight (~80M) English-only text-to-speech model. Syntax uses a 17-layer Qwen3-style causal LM (hidden 512, vocab 8192) that autoregressively emits per-frame 512-dimensional features; a non-iterative Vocos-style decoder (ConvNeXt backbone + single ISTFT head, n_fft 2048 / hop 512) turns those features into 32 kHz audio. No diffusion refinement is performed in the decoder.",
  "category": "tts",
  "status": "community",
  "tasks": [
    "tts"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "en"
  ],
  "runtime": {
    "tags": [
      "gguf",
      "stream"
    ]
  },
  "capabilities": {
    "tts": [
      "long_form"
    ]
  },
  "options": {
    "request": [
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum generated audio frames for the autoregressive LM; default 512.",
        "required": false,
        "min": 1,
        "default": 512
      },
      {
        "name": "temperature",
        "type": "float",
        "description": "Autoregressive sampling temperature; must be > 0, default 0.3.",
        "required": false,
        "min": 0.0,
        "default": 0.3
      },
      {
        "name": "top_p",
        "type": "float",
        "description": "Nucleus sampling probability; default 0.95. Values >=1 disable nucleus filtering.",
        "required": false,
        "min": 0,
        "default": 0.95
      },
      {
        "name": "repetition_penalty",
        "type": "float",
        "description": "Repetition penalty applied to the LM head; default 1.2. Must be positive; values below 1 are accepted.",
        "required": false,
        "default": 1.2
      },
      {
        "name": "eos_bias",
        "type": "float",
        "description": "Additive bias on the EOS token logit during generation. Positive values make the model stop sooner when speech ends (mitigating runaway generations that hit max_tokens); negative values encourage longer utterances. Default 0 disables the adjustment.",
        "required": false,
        "default": 0.0
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Autoregressive sampling seed; omitted requests choose a random seed.",
        "required": false,
        "min": 0
      }
    ],
    "session": [
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Maximum codepoints per sentence chunk before the model generates and decodes separately. Smaller values keep prompts short (more reliable EOS) but increase overhead. Default 200.",
        "required": false,
        "min": 1,
        "default": 200
      },
      {
        "name": "backbone_weight_type",
        "type": "enum",
        "preset": "weight_type_full",
        "required": false,
        "default": "f32",
        "description": "Storage type for the Qwen3 LM backbone weights."
      },
      {
        "name": "decoder_weight_type",
        "type": "enum",
        "preset": "weight_type_conv",
        "required": false,
        "default": "f32",
        "description": "Storage type for the Vocos decoder weights."
      }
    ],
    "load": []
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "WalkingCat/Soprano-1.1-80M-GGUF",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "soprano_1_1_80m_q8_0",
      "display_name": "Soprano-1.1-80M Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Soprano-1.1-80M-GGUF",
      "files": [
        "Soprano-1.1-80M-GGUF/soprano-1.1-80m-q8_0.gguf"
      ],
      "strip_prefix": "Soprano-1.1-80M-GGUF"
    },
    {
      "id": "soprano_1_1_80m_bf16",
      "display_name": "Soprano-1.1-80M BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "Soprano-1.1-80M-GGUF",
      "files": [
        "Soprano-1.1-80M-GGUF/soprano-1.1-80m-bf16.gguf"
      ],
      "strip_prefix": "Soprano-1.1-80M-GGUF"
    }
  ],
  "dependencies": [],
  "ui": {
    "recommended_package": "soprano_1_1_80m_q8_0",
    "tags": [
      "TTS",
      "Stream"
    ],
    "docs": [
      "docs/models/soprano_tts.md"
    ]
  },
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_json": "model:tokenizer.json"
      },
      "tensors": {
        "backbone": "weights:",
        "decoder": "weights:"
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "config": "model:config.json",
        "generation_config": "model:generation_config.json",
        "tokenizer_json": "model:tokenizer.json"
      },
      "tensors": {
        "backbone": "model:combined.safetensors",
        "decoder": "model:combined.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"supertonic", R"AUDIOCPP_SPEC({
  "family": "supertonic",
  "display_name": "Supertonic 3",
  "description": "Supertone on-device TTS model designed for fast local speech synthesis across 31 languages, with preset voices and compact deployment for browser, mobile, and desktop applications.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "en",
    "ko",
    "ja",
    "ar",
    "bg",
    "cs",
    "da",
    "de",
    "el",
    "es",
    "et",
    "fi",
    "fr",
    "hi",
    "hr",
    "hu",
    "id",
    "it",
    "lt",
    "lv",
    "nl",
    "pl",
    "pt",
    "ro",
    "ru",
    "sk",
    "sl",
    "sv",
    "tr",
    "uk",
    "vi"
  ],
  "capabilities": {
    "tts": [
      "built_in_voices",
      "long_form"
    ]
  },
  "runtime": {
    "tags": [
      "gguf",
      "stream"
    ]
  },
  "options": {
    "request": [
      {
        "name": "voice_id",
        "type": "enum",
        "values": [
          "M1",
          "M2",
          "M3",
          "M4",
          "M5",
          "F1",
          "F2",
          "F3",
          "F4",
          "F5"
        ],
        "default": "M1",
        "description": "Built-in voice preset; --voice-id takes precedence.",
        "required": false
      },
      {
        "name": "num_inference_steps",
        "type": "int",
        "min": 1,
        "default": 8,
        "description": "Flow denoising steps.",
        "required": false
      },
      {
        "name": "speed",
        "type": "float",
        "min": 0,
        "default": 1.05,
        "description": "Positive speech speed multiplier; voice.style.speaking_rate takes precedence.",
        "required": false
      },
      {
        "name": "seed",
        "type": "int",
        "min": 0,
        "max": 4294967295,
        "default": 1234,
        "description": "Noise seed.",
        "required": false
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Framework text chunk size; defaults to 120 for Korean/Japanese, otherwise 300.",
        "required": false
      },
      {
        "name": "text_chunk_mode",
        "type": "enum",
        "values": [
          "default",
          "tag_aware",
          "japanese",
          "endline"
        ],
        "default": "default",
        "description": "Framework text chunking mode.",
        "required": false
      }
    ],
    "session": [
      {
        "name": "weight_type",
        "type": "enum",
        "preset": "weight_type_full",
        "default": "native",
        "description": "Weight storage type.",
        "required": false
      },
      {
        "name": "style_cache_slots",
        "type": "int",
        "min": 0,
        "default": 4,
        "description": "Cached preset style slots; zero disables reuse.",
        "required": false
      }
    ],
    "load": []
  },
  "ui": {
    "recommended_package": "supertonic_3_orig",
    "tags": [
      "TTS",
      "GGUF",
      "Stream"
    ],
    "docs": [
      "docs/tts.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "supertonic_3_q8_0",
      "display_name": "Supertonic 3 Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Supertonic-3-GGUF",
      "files": [
        "Supertonic-3-GGUF/supertonic-3-q8_0.gguf"
      ],
      "strip_prefix": "Supertonic-3-GGUF"
    },
    {
      "id": "supertonic_3_f16",
      "display_name": "Supertonic 3 F16 GGUF",
      "format": "gguf",
      "precision": "f16",
      "target_directory": "Supertonic-3-GGUF",
      "files": [
        "Supertonic-3-GGUF/supertonic-3-f16.gguf"
      ],
      "strip_prefix": "Supertonic-3-GGUF"
    },
    {
      "id": "supertonic_3_orig",
      "display_name": "Supertonic 3 Original-Dtype GGUF",
      "default": true,
      "format": "gguf",
      "precision": "orig",
      "target_directory": "Supertonic-3-GGUF",
      "files": [
        "Supertonic-3-GGUF/supertonic-3-orig.gguf"
      ],
      "strip_prefix": "Supertonic-3-GGUF"
    },
    {
      "id": "supertonic_3_safetensors",
      "display_name": "Supertonic 3 Safetensors",
      "format": "safetensors",
      "precision": "native",
      "target_directory": "supertonic-3",
      "files": [
        "config/tts.json",
        "config/unicode_indexer.json",
        "ggml/supertonic.safetensors",
        "voice_styles/F1.json",
        "voice_styles/F2.json",
        "voice_styles/F3.json",
        "voice_styles/F4.json",
        "voice_styles/F5.json",
        "voice_styles/M1.json",
        "voice_styles/M2.json",
        "voice_styles/M3.json",
        "voice_styles/M4.json",
        "voice_styles/M5.json"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "mlx-community/supertonic-3-mlx"
      }
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "tts_config": "model:config/tts.json",
        "unicode_indexer": "model:config/unicode_indexer.json",
        "voice_style_F1": "model:voice_styles/F1.json",
        "voice_style_F2": "model:voice_styles/F2.json",
        "voice_style_F3": "model:voice_styles/F3.json",
        "voice_style_F4": "model:voice_styles/F4.json",
        "voice_style_F5": "model:voice_styles/F5.json",
        "voice_style_M1": "model:voice_styles/M1.json",
        "voice_style_M2": "model:voice_styles/M2.json",
        "voice_style_M3": "model:voice_styles/M3.json",
        "voice_style_M4": "model:voice_styles/M4.json",
        "voice_style_M5": "model:voice_styles/M5.json"
      },
      "tensors": {
        "weights": {
          "source": "weights:",
          "prefix": "weights"
        }
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "tts_config": "model:config/tts.json",
        "unicode_indexer": "model:config/unicode_indexer.json",
        "voice_style_F1": "model:voice_styles/F1.json",
        "voice_style_F2": "model:voice_styles/F2.json",
        "voice_style_F3": "model:voice_styles/F3.json",
        "voice_style_F4": "model:voice_styles/F4.json",
        "voice_style_F5": "model:voice_styles/F5.json",
        "voice_style_M1": "model:voice_styles/M1.json",
        "voice_style_M2": "model:voice_styles/M2.json",
        "voice_style_M3": "model:voice_styles/M3.json",
        "voice_style_M4": "model:voice_styles/M4.json",
        "voice_style_M5": "model:voice_styles/M5.json"
      },
      "tensors": {
        "weights": "model:ggml/supertonic.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"tiny_voca", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "tiny_voca",
  "display_name": "tiny-voca",
  "description": "A 4.5M-parameter English text-to-speech model with two voices and its own phonemizer (dizione). No external phonemizer is needed.",
  "category": "tts",
  "status": "community",
  "tasks": [
    "tts"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "en"
  ],
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "capabilities": {
    "tts": [
      "built_in_voices",
      "long_form"
    ]
  },
  "options": {
    "request": [
      {
        "name": "voice_id",
        "type": "enum",
        "description": "Built-in voice: M2 (male) or F2 (female).",
        "values": [
          "M2",
          "F2"
        ],
        "required": false,
        "default": "M2"
      },
      {
        "name": "speed",
        "type": "float",
        "description": "Speech speed multiplier; larger values produce faster speech.",
        "required": false,
        "min": 0.25,
        "max": 4.0,
        "default": 1.0
      },
      {
        "name": "semitone_shift",
        "type": "int",
        "description": "Pitch shift in whole semitones; 0 leaves the voice as it is.",
        "required": false,
        "min": -24,
        "max": 24,
        "default": 0
      },
      {
        "name": "language",
        "type": "string",
        "description": "Language of the text. The model reads English only: en, en-us or English.",
        "required": false,
        "default": "en"
      },
      {
        "name": "pitch_shift",
        "type": "float",
        "description": "Fine pitch shift, added to semitone_shift, in units of the natural log of the pitch: 0.0578 is one semitone, 0.693 one octave.",
        "required": false,
        "min": -1.4,
        "max": 1.4,
        "default": 0.0
      },
      {
        "name": "pitch_range",
        "type": "float",
        "description": "Scales pitch movement around the mean; 1 leaves it as predicted, larger values are livelier.",
        "required": false,
        "min": 0.0,
        "max": 3.0,
        "default": 1.0
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Seed of the noise in the voice; the same seed gives the same audio. Default 0.",
        "required": false,
        "min": 0,
        "default": 0
      },
      {
        "name": "text_chunk_mode",
        "type": "enum",
        "description": "Long-form text chunking mode.",
        "values": [
          "default",
          "tag_aware",
          "japanese",
          "endline"
        ],
        "required": false,
        "default": "default"
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Maximum Unicode codepoints per long-form chunk.",
        "required": false,
        "min": 1,
        "default": 400
      }
    ],
    "session": [],
    "load": []
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "n4ze3m/tiny-voca",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "tiny_voca_orig",
      "display_name": "tiny-voca Original-Dtype GGUF",
      "default": true,
      "format": "gguf",
      "precision": "orig",
      "target_directory": "tiny-voca-GGUF",
      "files": [
        "gguf/tiny-voca-orig.gguf"
      ],
      "strip_prefix": "gguf"
    }
  ],
  "dependencies": [],
  "ui": {
    "recommended_package": "tiny_voca_orig",
    "tags": [
      "TTS",
      "GGUF"
    ],
    "builtin_voices": [
      "M2",
      "F2"
    ],
    "default_voice": "M2",
    "docs": [
      "docs/models/tiny_voca.md",
      "docs/tts.md",
      "docs/gguf.md"
    ]
  },
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "lexicon": "model:phonemizer/lexicon.tsv",
        "align": "model:phonemizer/align.json",
        "g2p": "model:phonemizer/g2p.json",
        "homographs": "model:phonemizer/homographs.json"
      },
      "tensors": {
        "weights": {
          "source": "weights:",
          "prefix": "model"
        },
        "g2p_weights": {
          "source": "weights:",
          "prefix": "g2p"
        }
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "config": "model:config.json",
        "lexicon": "model:phonemizer/lexicon.tsv",
        "align": "model:phonemizer/align.json",
        "g2p": "model:phonemizer/g2p.json",
        "homographs": "model:phonemizer/homographs.json"
      },
      "tensors": {
        "weights": "model:model.safetensors",
        "g2p_weights": "model:g2p.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"vibevoice", R"AUDIOCPP_SPEC({
  "family": "vibevoice",
  "display_name": "VibeVoice",
  "description": "Microsoft long-form multi-speaker TTS model for expressive conversational audio such as podcasts, supporting up to 90 minutes of speech with as many as four speakers.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "en",
    "zh"
  ],
  "options": {
    "request": [
      {
        "name": "voice_samples",
        "type": "string",
        "description": "Comma-separated reference WAV paths ordered by speaker ID; cannot be combined with voice_ref.",
        "required": false
      },
      {
        "name": "num_inference_steps",
        "type": "int",
        "description": "Diffusion steps; defaults to the checkpoint configuration.",
        "required": false,
        "min": 1
      },
      {
        "name": "guidance_scale",
        "type": "float",
        "description": "Classifier-free guidance scale.",
        "required": false,
        "min": 0,
        "default": 1.3
      },
      {
        "name": "max_length_times",
        "type": "float",
        "description": "Positive generation length multiplier.",
        "required": false,
        "default": 2
      },
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum generated tokens; zero uses the model-derived limit.",
        "required": false,
        "min": 0,
        "default": 0
      },
      {
        "name": "do_sample",
        "type": "bool",
        "description": "Enable sampling.",
        "required": false,
        "default": false
      },
      {
        "name": "temperature",
        "type": "float",
        "description": "Positive sampling temperature.",
        "required": false,
        "default": 1
      },
      {
        "name": "top_k",
        "type": "int",
        "description": "Top-k sampling limit; zero disables filtering.",
        "required": false,
        "min": 0,
        "default": 50
      },
      {
        "name": "top_p",
        "type": "float",
        "description": "Nucleus probability in (0, 1].",
        "required": false,
        "default": 1
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Sampling seed.",
        "required": false,
        "min": 0,
        "max": 4294967295,
        "default": 1234
      },
      {
        "name": "prompt_noise_file",
        "type": "path",
        "description": "F32 prompt acoustic noise file.",
        "required": false
      },
      {
        "name": "diffusion_noise_file",
        "type": "path",
        "description": "F32 initial diffusion noise file.",
        "required": false
      }
    ],
    "session": [
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Weight storage type; component-specific settings inherit weight_type.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "tokenizer_weight_type",
        "type": "enum",
        "description": "Weight storage type; component-specific settings inherit weight_type.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "connector_weight_type",
        "type": "enum",
        "description": "Weight storage type; component-specific settings inherit weight_type.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "decoder_weight_type",
        "type": "enum",
        "description": "Weight storage type; component-specific settings inherit weight_type.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "diffusion_head_weight_type",
        "type": "enum",
        "description": "Weight storage type; component-specific settings inherit weight_type.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "lora",
        "type": "path",
        "description": "Decoder adapter file or PEFT directory applied when creating the session; do not also supply the load option.",
        "required": false
      },
      {
        "name": "lora_scale",
        "type": "float",
        "description": "Session adapter scale override; omitted uses lora_alpha / r. Must be strictly positive when an adapter is supplied.",
        "required": false
      }
    ],
    "load": [
      {
        "name": "lora",
        "type": "path",
        "description": "Decoder adapter file or PEFT directory, merged at load time.",
        "required": false
      },
      {
        "name": "lora_scale",
        "type": "float",
        "description": "LoRA scale override; omitted uses lora_alpha / r. Must be strictly positive when an adapter is supplied.",
        "required": false
      }
    ]
  },
  "capabilities": {
    "tts": [
      "multi_speaker",
      "long_form"
    ]
  },
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "ui": {
    "recommended_package": "vibevoice_1_5b_q8_0",
    "tags": [
      "TTS",
      "GGUF"
    ],
    "docs": [
      "docs/tts.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "vibevoice_1_5b_q8_0",
      "display_name": "VibeVoice 1.5B Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "VibeVoice-1.5B-GGUF",
      "files": [
        "VibeVoice-1.5B-GGUF/vibevoice-1.5b-q8_0.gguf"
      ],
      "strip_prefix": "VibeVoice-1.5B-GGUF"
    },
    {
      "id": "vibevoice_1_5b_bf16",
      "display_name": "VibeVoice 1.5B BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "VibeVoice-1.5B-GGUF",
      "files": [
        "VibeVoice-1.5B-GGUF/vibevoice-1.5b-bf16.gguf"
      ],
      "strip_prefix": "VibeVoice-1.5B-GGUF"
    },
    {
      "id": "vibevoice_7b_q8_0",
      "display_name": "VibeVoice 7B Q8_0 GGUF",
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "VibeVoice-7B-GGUF",
      "files": [
        "vibevoice-7b-q8_0.gguf"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "audio-cpp/VibeVoice-7B-GGUF",
        "revision": "main",
        "gated": false
      }
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "preprocessor_config": "model:preprocessor_config.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "tokenizer_json": "model:tokenizer.json",
        "tokenizer_vocab": "model:vocab.json",
        "tokenizer_merges": "model:merges.txt"
      },
      "tensors": {
        "model_weights": "weights:"
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "config": "model:config.json",
        "preprocessor_config": "model:preprocessor_config.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "tokenizer_json": "model:tokenizer.json",
        "tokenizer_vocab": "model:vocab.json",
        "tokenizer_merges": "model:merges.txt"
      },
      "tensors": {
        "model_weights": "model:model.safetensors.index.json"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},
    {"voxcpm1", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "voxcpm1",
  "display_name": "VoxCPM1",
  "description": "OpenBMB VoxCPM 0.5B tokenizer-free TTS model supporting short-reference voice cloning and streaming output (16kHz).",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts",
    "clone"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "zh",
    "en",
    "ja",
    "ko"
  ],
  "capabilities": {
    "clone": [
      "speaker_reference"
    ]
  },
  "dependencies": [],
  "options": {
    "request": [
      {
        "name": "text_chunk_mode",
        "type": "enum",
        "description": "Text chunking mode; default tag_aware.",
        "preset": "text_chunk_mode_full",
        "required": false,
        "default": "tag_aware"
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Random seed for MiniCPM and diffusion sampling.",
        "required": false
      },
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum MiniCPM output tokens; default 4096. Zero selects model max_length; negative counts are rejected.",
        "required": false,
        "default": 4096
      },
      {
        "name": "min_tokens",
        "type": "int",
        "description": "Minimum MiniCPM output tokens before an EOS stop is honored; default 2.",
        "required": false,
        "default": 2
      },
      {
        "name": "num_inference_steps",
        "type": "int",
        "description": "CFM diffusion sampling steps; default 10. Must be positive.",
        "required": false,
        "default": 10
      },
      {
        "name": "guidance_scale",
        "type": "float",
        "description": "CFM classifier-free guidance rate. Must be nonnegative.",
        "required": false,
        "default": 2
      },
      {
        "name": "retry_badcase",
        "type": "bool",
        "description": "Retry when generation is detected as a bad case; defaults to true offline and false in streaming. Streaming ignores an explicit true value with a warning.",
        "required": false
      },
      {
        "name": "retry_badcase_max_times",
        "type": "int",
        "description": "Maximum total generation attempts when retrying bad cases, including the initial attempt; default 3. Must be positive.",
        "required": false,
        "default": 3
      },
      {
        "name": "retry_badcase_ratio_threshold",
        "type": "float",
        "description": "Bad-case ratio threshold for retry decisions. Must be positive.",
        "required": false
      },
      {
        "name": "prompt_text",
        "type": "string",
        "description": "Text prompt for prompt-continuation voice cloning.",
        "required": false
      },
      {
        "name": "reference_text",
        "type": "string",
        "description": "Alias for prompt_text; text prompt for prompt-continuation voice cloning.",
        "required": false
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Maximum characters per offline text chunk; must be positive. Does not control streaming chunk cadence.",
        "required": false,
        "min": 1,
        "default": 2048
      },
      {
        "name": "language",
        "type": "string",
        "description": "Language hint for Chinese-script normalization; Cantonese/yue preserves Traditional characters. Inherits structured transcript or voice language when provided.",
        "required": false
      }
    ],
    "session": [
      {
        "name": "lora",
        "type": "path",
        "description": "Native LoRA directory or checkpoint file with adjacent lora_config.json; merged into generator weights at session creation.",
        "required": false
      },
      {
        "name": "lora_scale",
        "type": "float",
        "description": "Multiplier for the adapter's configured alpha/r scaling; default 1.",
        "required": false,
        "default": 1.0
      },
      {
        "name": "mem_saver",
        "type": "bool",
        "description": "Use tighter graph workspaces and release request runtime graphs; default false.",
        "required": false,
        "default": false
      },
      {
        "name": "prompt_cache_slots",
        "type": "int",
        "description": "Prompt and prompt-audio embedding cache slots; default 1.",
        "required": false,
        "default": 1
      },
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Model weight storage type.",
        "preset": "weight_type_full",
        "required": false,
        "default": "native"
      },
      {
        "name": "audiovae_weight_type",
        "type": "enum",
        "description": "AudioVAE weight storage type.",
        "preset": "weight_type_full",
        "required": false,
        "default": "native"
      },
      {
        "name": "weight_context_mb",
        "type": "int",
        "description": "Model weight graph context size in MB.",
        "required": false
      },
      {
        "name": "text_embedding_graph_arena_mb",
        "type": "int",
        "description": "Text embedding host graph-metadata arena size in MiB, not device workspace.",
        "required": false
      },
      {
        "name": "lm_step_graph_arena_mb",
        "type": "int",
        "description": "LM step host graph-metadata arena size in MiB, not device workspace.",
        "required": false
      },
      {
        "name": "projection_graph_arena_mb",
        "type": "int",
        "description": "Projection host graph-metadata arena size in MiB, not device workspace.",
        "required": false
      },
      {
        "name": "local_encoder_graph_arena_mb",
        "type": "int",
        "description": "Local encoder host graph-metadata arena size in MiB, not device workspace.",
        "required": false
      },
      {
        "name": "dit_graph_arena_mb",
        "type": "int",
        "description": "DiT estimator host graph-metadata arena size in MiB, not device workspace.",
        "required": false
      },
      {
        "name": "audiovae_weight_context_mb",
        "type": "int",
        "description": "AudioVAE weight graph context size in MB.",
        "required": false
      },
      {
        "name": "audiovae_graph_arena_mb",
        "type": "int",
        "description": "AudioVAE decoder host graph-metadata arena size in MiB, not device workspace.",
        "required": false
      },
      {
        "name": "audiovae_encoder_graph_arena_mb",
        "type": "int",
        "description": "AudioVAE encoder host graph-metadata arena size in MiB, not device workspace.",
        "required": false
      },
      {
        "name": "audiovae_latent_capacity",
        "type": "int",
        "description": "AudioVAE decoder latent frame capacity.",
        "required": false
      },
      {
        "name": "audiovae_encoder_sample_capacity",
        "type": "int",
        "description": "AudioVAE encoder sample capacity.",
        "required": false
      }
    ],
    "load": []
  },
  "runtime": {
    "tags": [
      "gguf",
      "stream"
    ]
  },
  "ui": {
    "recommended_package": "voxcpm1_0_5b_q8_0",
    "tags": [
      "TTS",
      "Clone",
      "GGUF",
      "Stream"
    ],
    "docs": [
      "docs/models/voxcpm1.md",
      "docs/tts.md",
      "docs/gguf.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "voxcpm1_0_5b_q8_0",
      "display_name": "VoxCPM 0.5B Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "VoxCPM1-GGUF",
      "files": [
        "VoxCPM1-GGUF/voxcpm-0.5b-q8_0-audiovae-f16.gguf"
      ],
      "strip_prefix": "VoxCPM1-GGUF"
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "tokenizer_json": "model:tokenizer.json",
        "tokenizer_config": "model:tokenizer_config.json"
      },
      "optional_files": {
        "special_tokens_map": "model:special_tokens_map.json"
      },
      "tensors": {
        "weights": {
          "source": "weights:"
        },
        "audiovae_weights": {
          "source": "weights:"
        }
      }
    }
  ]
}

)AUDIOCPP_SPEC"},
    {"voxcpm2", R"AUDIOCPP_SPEC({
  "family": "voxcpm2",
  "display_name": "VoxCPM2",
  "description": "OpenBMB tokenizer-free TTS model supporting 30 languages and 9 Chinese dialects, with 48 kHz output, natural-language voice design, controllable short-reference voice cloning, and expressive style guidance.",
  "category": "tts",
  "status": "supported",
  "tasks": [
    "tts",
    "clone",
    "design"
  ],
  "modes": [
    "offline",
    "streaming"
  ],
  "languages": [
    "ar",
    "my",
    "zh",
    "zh dialects",
    "da",
    "nl",
    "en",
    "fi",
    "fr",
    "de",
    "el",
    "he",
    "hi",
    "id",
    "it",
    "ja",
    "km",
    "ko",
    "lo",
    "ms",
    "no",
    "pl",
    "pt",
    "ru",
    "es",
    "sw",
    "sv",
    "tl",
    "th",
    "tr",
    "vi"
  ],
  "options": {
    "request": [
      {
        "name": "min_tokens",
        "type": "int",
        "description": "Minimum generated audio tokens.",
        "required": false,
        "min": 0,
        "default": 2
      },
      {
        "name": "max_tokens",
        "type": "int",
        "description": "Maximum generated audio tokens. Zero resolves to model max_length; requires min_tokens <= resolved max_tokens <= model limit.",
        "required": false,
        "min": 0,
        "default": 4096
      },
      {
        "name": "num_inference_steps",
        "type": "int",
        "description": "Flow sampling steps. Must be positive.",
        "required": false,
        "default": 10
      },
      {
        "name": "guidance_scale",
        "type": "float",
        "description": "Classifier-free guidance scale. Must be nonnegative.",
        "required": false,
        "default": 2
      },
      {
        "name": "retry_badcase",
        "type": "bool",
        "description": "Retry detected bad generations. Offline only; streaming requires false.",
        "required": false,
        "default": true
      },
      {
        "name": "retry_badcase_max_times",
        "type": "int",
        "description": "Total attempts including the initial attempt, not extra retries; must be positive.",
        "required": false,
        "default": 3
      },
      {
        "name": "retry_badcase_ratio_threshold",
        "type": "float",
        "description": "Bad-case audio/text length ratio threshold. Must be positive.",
        "required": false,
        "default": 6
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Sampling seed.",
        "required": false,
        "min": 0,
        "max": 4294967295,
        "default": 1234
      },
      {
        "name": "cfm_noise_file",
        "type": "path",
        "description": "Precomputed flow noise file.",
        "required": false
      },
      {
        "name": "stream_chunk_policy",
        "type": "enum",
        "description": "Streaming decoder cadence: grow emits one patch first, then doubles toward stream_frames_per_event; fixed uses the configured size. Ignored offline.",
        "required": false,
        "values": [
          "grow",
          "fixed"
        ],
        "default": "grow"
      },
      {
        "name": "stream_frames_per_event",
        "type": "int",
        "description": "Maximum generated latent patches per streaming decoder event. Set to 1 for one-patch emission. Ignored offline.",
        "required": false,
        "min": 1,
        "default": 4
      },
      {
        "name": "stream_left_context",
        "type": "int",
        "description": "Previous patches decoded as streaming left context.",
        "required": false,
        "min": 0,
        "max": 8,
        "default": 3
      },
      {
        "name": "prompt_text",
        "type": "string",
        "description": "Transcript for continuation prompt audio, distinct from the base voice reference.",
        "required": false
      },
      {
        "name": "chunk_strategy",
        "type": "enum",
        "description": "Long-form continuation or independent generation per chunk. Offline only.",
        "required": false,
        "values": [
          "continuation",
          "stateless"
        ],
        "default": "continuation"
      },
      {
        "name": "text_chunk_size",
        "type": "int",
        "description": "Framework long-form text chunk size. Offline only.",
        "required": false,
        "default": 2048
      },
      {
        "name": "text_chunk_mode",
        "type": "enum",
        "description": "Framework text chunking mode. Offline only.",
        "required": false,
        "values": [
          "default",
          "tag_aware",
          "japanese",
          "endline"
        ],
        "default": "tag_aware"
      }
    ],
    "session": [
      {
        "name": "audiovae_tile_frames",
        "type": "int",
        "description": "Opt-in causal AudioVAE tiling. Maximum new latent frames per tile; zero preserves full decoding.",
        "required": false,
        "default": 0,
        "min": 0
      },
      {
        "name": "perf_mode",
        "type": "enum",
        "description": "Opt-in packed attention and MLP projections. May change numerical results; off preserves standard execution.",
        "required": false,
        "values": [
          "off",
          "optimized"
        ],
        "default": "off"
      },
      {
        "name": "lora",
        "type": "path",
        "description": "Native LoRA directory or checkpoint file with adjacent lora_config.json; merged into generator weights at session creation.",
        "required": false
      },
      {
        "name": "lora_scale",
        "type": "float",
        "description": "Multiplier for the adapter's configured alpha/r scaling; default 1.",
        "required": false,
        "default": 1.0
      },
      {
        "name": "weight_type",
        "type": "enum",
        "description": "Language-model weight storage; does not override AudioVAE storage.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "audiovae_weight_type",
        "type": "enum",
        "description": "AudioVAE weight storage; defaults independently to native, not the shared weight_type.",
        "required": false,
        "preset": "weight_type_full"
      },
      {
        "name": "prompt_cache_slots",
        "type": "int",
        "description": "Cached encoded prompt slots; zero disables reuse.",
        "required": false,
        "min": 0,
        "default": 1
      },
      {
        "name": "mem_saver",
        "type": "bool",
        "description": "Release staged runtime graphs.",
        "required": false,
        "default": true
      },
      {
        "name": "weight_context_mb",
        "type": "int",
        "description": "Context or graph arena size in MiB.",
        "required": false,
        "min": 1,
        "default": 3072
      },
      {
        "name": "text_embedding_graph_arena_mb",
        "type": "int",
        "description": "Text embedding host graph-metadata arena size in MiB, not device workspace.",
        "required": false,
        "min": 1,
        "default": 64
      },
      {
        "name": "lm_step_graph_arena_mb",
        "type": "int",
        "description": "LM step host graph-metadata arena size in MiB, not device workspace.",
        "required": false,
        "min": 1,
        "default": 1024
      },
      {
        "name": "projection_graph_arena_mb",
        "type": "int",
        "description": "Projection host graph-metadata arena size in MiB, not device workspace.",
        "required": false,
        "min": 1,
        "default": 256
      },
      {
        "name": "local_encoder_graph_arena_mb",
        "type": "int",
        "description": "Local encoder host graph-metadata arena size in MiB, not device workspace.",
        "required": false,
        "min": 1,
        "default": 512
      },
      {
        "name": "dit_graph_arena_mb",
        "type": "int",
        "description": "DiT estimator host graph-metadata arena size in MiB, not device workspace.",
        "required": false,
        "min": 1,
        "default": 1024
      },
      {
        "name": "audiovae_weight_context_mb",
        "type": "int",
        "description": "Context or graph arena size in MiB.",
        "required": false,
        "min": 1,
        "default": 768
      },
      {
        "name": "audiovae_graph_arena_mb",
        "type": "int",
        "description": "AudioVAE decoder host graph-metadata arena size in MiB, not device workspace.",
        "required": false,
        "min": 1,
        "default": 1024
      },
      {
        "name": "audiovae_encoder_graph_arena_mb",
        "type": "int",
        "description": "AudioVAE encoder host graph-metadata arena size in MiB, not device workspace.",
        "required": false,
        "min": 1,
        "default": 1024
      },
      {
        "name": "audiovae_latent_capacity",
        "type": "int",
        "description": "Optional decoder graph reservation in latent frames, reused by shorter requests and doubled when exceeded; omitted builds the graph at each request's own frame count.",
        "required": false,
        "min": 1
      },
      {
        "name": "exec_plan",
        "type": "string",
        "description": "JSON component execution plans. audiovae: impl=default/ggml; backend must match the session; no artifacts. params.threads is a nonnegative int: positive values require a CPU session and enable a dedicated AudioVAE backend with streaming decode overlap; also controls offline decoding and prompt encoding threads. Omitted/0 shares the session backend.",
        "required": false,
        "default": "{}"
      },
      {
        "name": "audiovae_encoder_sample_capacity",
        "type": "int",
        "description": "Reserved encoder sample capacity.",
        "required": false,
        "min": 1,
        "default": 240000
      }
    ],
    "load": []
  },
  "capabilities": {
    "clone": [
      "speaker_reference"
    ],
    "design": [
      "voice_design"
    ]
  },
  "runtime": {
    "tags": [
      "gguf",
      "stream"
    ]
  },
  "ui": {
    "recommended_package": "voxcpm2_q8_0",
    "tags": [
      "TTS",
      "Clone",
      "Design",
      "GGUF",
      "Stream"
    ],
    "docs": [
      "docs/tts.md",
      "docs/gguf.md",
      "docs/models/vocalrender.md"
    ]
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/audio.cpp-gguf",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "voxcpm2_q8_0",
      "display_name": "VoxCPM2 Q8_0 GGUF",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "VoxCPM2-GGUF",
      "files": [
        "VoxCPM2-GGUF/voxcpm2-q8_0.gguf"
      ],
      "strip_prefix": "VoxCPM2-GGUF"
    },
    {
      "id": "voxcpm2_bf16",
      "display_name": "VoxCPM2 BF16 GGUF",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "VoxCPM2-GGUF",
      "files": [
        "VoxCPM2-GGUF/voxcpm2-bf16.gguf"
      ],
      "strip_prefix": "VoxCPM2-GGUF"
    },
    {
      "id": "voxcpm2_orig",
      "display_name": "VoxCPM2 Original-Dtype GGUF",
      "format": "gguf",
      "precision": "orig",
      "target_directory": "VoxCPM2-GGUF",
      "files": [
        "VoxCPM2-GGUF/voxcpm2-orig.gguf"
      ],
      "strip_prefix": "VoxCPM2-GGUF"
    },
    {
      "id": "voxcpm2_vocalrender_pro",
      "display_name": "VocalRender-Pro (VoxCPM2) Original-Dtype GGUF",
      "format": "gguf",
)AUDIOCPP_SPEC" R"AUDIOCPP_SPEC(      "precision": "orig",
      "target_directory": "VoxCPM2-GGUF",
      "files": [
        "VoxCPM2-GGUF/finetune/vocalrender-pro-orig.gguf"
      ],
      "strip_prefix": "VoxCPM2-GGUF"
    },
    {
      "id": "voxcpm2_safetensors",
      "display_name": "VoxCPM2 Safetensors",
      "format": "safetensors",
      "precision": "native",
      "target_directory": "VoxCPM2",
      "files": [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json"
      ],
      "download": {
        "kind": "huggingface_snapshot",
        "repo": "OpenBMB/VoxCPM2"
      }
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "config": "model:config.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "tokenizer_json": "model:tokenizer.json",
        "special_tokens_map": "model:special_tokens_map.json"
      },
      "tensors": {
        "weights": {
          "source": "weights:",
          "prefix": "weights"
        },
        "audiovae_weights": {
          "source": "weights:",
          "prefix": "audiovae_weights"
        }
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "."
      },
      "files": {
        "config": "model:config.json",
        "tokenizer_config": "model:tokenizer_config.json",
        "tokenizer_json": "model:tokenizer.json",
        "special_tokens_map": "model:special_tokens_map.json"
      },
      "tensors": {
        "weights": "model:model.safetensors",
        "audiovae_weights": "model:audiovae.safetensors"
      }
    }
  ]
}

)AUDIOCPP_SPEC"},
    {"yue2", R"AUDIOCPP_SPEC({
  "schema_version": 1,
  "family": "yue2",
  "display_name": "YuE2",
  "description": "YuE2 music generation model with symbolic ABC planning, semantic codec generation, NAR acoustic flow synthesis, and Oobleck VAE decode.",
  "category": "audio_generation",
  "status": "supported",
  "tasks": [
    "music"
  ],
  "modes": [
    "offline"
  ],
  "languages": [
    "en"
  ],
  "capabilities": {
    "music": [
      "lyrics",
      "style_control"
    ]
  },
  "runtime": {
    "tags": [
      "gguf"
    ]
  },
  "dependencies": [],
  "ui": {
    "recommended_package": "yue2_main_q8_0",
    "tags": [
      "Music",
      "GGUF"
    ],
    "docs": [
      "docs/models/yue2.md",
      "docs/music_generation.md",
      "docs/gguf.md"
    ]
  },
  "options": {
    "request": [
      {
        "name": "style",
        "type": "string",
        "description": "Song style/tags.",
        "required": true
      },
      {
        "name": "lyrics",
        "type": "string",
        "description": "Lyrics text. Leave empty for instrumental generation; if omitted, the CLI text input is used.",
        "required": false
      },
      {
        "name": "cot",
        "type": "enum",
        "values": [
          "off",
          "melody",
          "full"
        ],
        "description": "Symbolic planning route. off skips ABC generation; melody/full generate or consume ABC before music tokens.",
        "required": false,
        "default": "full"
      },
      {
        "name": "stop_after",
        "type": "enum",
        "values": [
          "abc",
          "semantic",
          "audio"
        ],
        "description": "Last stage to run. abc writes the generated score only; semantic also writes the semantic token export; audio renders the full song.",
        "required": false,
        "default": "audio"
      },
      {
        "name": "abc",
        "type": "string",
        "description": "External ABC score text for melody/full routes.",
        "required": false
      },
      {
        "name": "abc_file",
        "type": "string",
        "description": "Path to an external ABC score file for melody/full routes.",
        "required": false
      },
      {
        "name": "semantic_prefix",
        "type": "string",
        "description": "JSON array of semantic codec indices to force as the start of the music stream.",
        "required": false
      },
      {
        "name": "semantic_prefix_file",
        "type": "string",
        "description": "Path to a JSON array of semantic codec indices to force as the start of the music stream.",
        "required": false
      },
      {
        "name": "nar_noise_file",
        "type": "string",
        "description": "Path to a raw float32 noise file for NAR generation, shaped [frames,64].",
        "required": false
      },
      {
        "name": "export_semantic",
        "type": "bool",
        "description": "Attach the semantic token stream as a semantic artifact (JSON array of codec indices); default false.",
        "required": false,
        "default": false
      },
      {
        "name": "guidance_scale",
        "type": "float",
        "description": "Semantic classifier-free guidance scale. Default follows the upstream route defaults. Omitted defaults to 1.01 with cot=off, otherwise 1.0.",
        "required": false,
        "min": 0,
        "max": 20
      },
      {
        "name": "seed",
        "type": "int",
        "description": "Generation seed. Must be nonnegative and less than 2^63.",
        "required": false,
        "min": 0,
        "default": 1234
      },
      {
        "name": "num_inference_steps",
        "type": "int",
        "description": "NAR midpoint ODE steps.",
        "required": false,
        "min": 1,
        "default": 8
      },
      {
        "name": "abc_temperature",
        "type": "float",
        "description": "ABC planner sampling temperature.",
        "required": false,
        "min": 0.0,
        "max": 5.0
      },
      {
        "name": "abc_top_p",
        "type": "float",
        "description": "ABC planner nucleus sampling probability. Must be in (0, 1].",
        "required": false,
        "max": 1
      },
      {
        "name": "abc_top_k",
        "type": "int",
        "description": "ABC planner top-k sampling limit.",
        "required": false,
        "min": 1
      },
      {
        "name": "abc_repetition_penalty",
        "type": "float",
        "description": "ABC planner repetition penalty. Must be positive.",
        "required": false
      },
      {
        "name": "abc_penalty_window",
        "type": "int",
        "description": "ABC planner repetition penalty window.",
        "required": false,
        "min": 1
      },
      {
        "name": "abc_min_tokens",
        "type": "int",
        "description": "Minimum ABC planner tokens before EOS is accepted.",
        "required": false,
        "min": 0
      },
      {
        "name": "abc_max_tokens",
        "type": "int",
        "description": "Maximum ABC planner tokens. Zero is allowed when min_tokens is also zero.",
        "required": false,
        "min": 0
      },
      {
        "name": "semantic_temperature",
        "type": "float",
        "description": "Semantic codec sampling temperature.",
        "required": false,
        "min": 0.0,
        "max": 5.0
      },
      {
        "name": "semantic_top_p",
        "type": "float",
        "description": "Semantic codec nucleus sampling probability. Must be in (0, 1].",
        "required": false,
        "max": 1
      },
      {
        "name": "semantic_top_k",
        "type": "int",
        "description": "Semantic codec top-k sampling limit.",
        "required": false,
        "min": 1
      },
      {
        "name": "semantic_repetition_penalty",
        "type": "float",
        "description": "Semantic codec repetition penalty. Must be positive.",
        "required": false
      },
      {
        "name": "semantic_penalty_window",
        "type": "int",
        "description": "Semantic codec repetition penalty window.",
        "required": false,
        "min": 1
      },
      {
        "name": "semantic_min_tokens",
        "type": "int",
        "description": "Minimum semantic tokens before EOS is accepted.",
        "required": false,
        "min": 0
      },
      {
        "name": "semantic_max_tokens",
        "type": "int",
        "description": "Maximum semantic codec tokens. Zero is allowed when min_tokens is also zero.",
        "required": false,
        "min": 0
      }
    ],
    "session": [
      {
        "name": "ar_lora",
        "type": "string",
        "description": "AR adapter safetensors file; native, PEFT, and ComfyUI LoRA layouts. Absolute path or relative to the model root. Requires session reload.",
        "required": false
      },
      {
        "name": "ar_lora_scale",
        "type": "float",
        "description": "AR LoRA delta scale; zero disables the adapter. Requires session reload.",
        "required": false,
        "default": 1.0
      },
      {
        "name": "nar_lora",
        "type": "string",
        "description": "NAR adapter safetensors file. Absolute path or relative to the model root. Requires session reload.",
        "required": false
      },
      {
        "name": "nar_lora_scale",
        "type": "float",
        "description": "NAR LoRA delta scale; full vae2llm/llm2vae replacements are unscaled. Zero disables the entire adapter. Requires session reload.",
        "required": false,
        "default": 1.0
      },
      {
        "name": "weight_type",
        "type": "enum",
        "values": [
          "native",
          "f32",
          "f16",
          "bf16",
          "q8_0",
          "q4_0",
          "q4_k"
        ],
        "description": "Shared weight storage type.",
        "required": false,
        "default": "native"
      },
      {
        "name": "model_weight_type",
        "type": "enum",
        "values": [
          "native",
          "f32",
          "f16",
          "bf16",
          "q8_0",
          "q4_0",
          "q4_k"
        ],
        "description": "YuE2 MoT weight storage type. Omitted inherits weight_type.",
        "required": false
      },
      {
        "name": "model_gguf",
        "type": "string",
        "description": "Yue2 main AR/NAR component GGUF file relative to the model root.",
        "required": false,
        "default": "yue2-3b-q8_0.gguf"
      },
      {
        "name": "vae_gguf",
        "type": "string",
        "description": "Yue2 VAE component GGUF file relative to the model root.",
        "required": false,
        "default": "yue2-vae-f16.gguf"
      },
      {
        "name": "vae_weight_type",
        "type": "enum",
        "values": [
          "native",
          "f32",
          "f16",
          "bf16",
          "q8_0",
          "q4_0",
          "q4_k"
        ],
        "description": "YuE2 VAE weight storage type. Omitted inherits weight_type.",
        "required": false
      },
      {
        "name": "model_weight_context_mb",
        "type": "int",
        "description": "YuE2 MoT weight context size in MiB.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "vae_weight_context_mb",
        "type": "int",
        "description": "YuE2 VAE weight context size in MiB.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "ar_prefill_graph_arena_mb",
        "type": "int",
        "description": "AR prefill graph arena size in MiB.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "ar_decode_graph_arena_mb",
        "type": "int",
        "description": "AR one-token decode graph arena size in MiB.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "nar_graph_arena_mb",
        "type": "int",
        "description": "NAR acoustic flow graph arena size in MiB.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "vae_graph_arena_mb",
        "type": "int",
        "description": "VAE decode graph arena size in MiB.",
        "required": false,
        "min": 1,
        "default": 32
      },
      {
        "name": "attention",
        "type": "enum",
        "description": "NAR acoustic-flow attention lowering; auto selects the backend-appropriate implementation.",
        "required": false,
        "values": [
          "auto",
          "flash",
          "eager"
        ],
        "default": "auto"
      },
      {
        "name": "attention_tile_rows",
        "type": "int",
        "description": "Query rows per eager NAR attention tile; nonpositive values select automatic tiling to keep each score matrix below 3 GiB.",
        "required": false,
        "default": 0
      }
    ],
    "load": []
  },
  "package_defaults": {
    "download": {
      "kind": "huggingface_snapshot",
      "repo": "audio-cpp/Yue2-3B-GGUF",
      "revision": "main",
      "gated": false
    }
  },
  "packages": [
    {
      "id": "yue2_main_q8_0",
      "display_name": "Yue2 3B Main Q8_0",
      "default": true,
      "format": "gguf",
      "precision": "q8_0",
      "target_directory": "Yue2-3B-GGUF",
      "files": [
        "sidecars/yue2-model-config.json",
        "sidecars/yue2-generation-config.json",
        "sidecars/yue2-qwen.tiktoken",
        "sidecars/yue2-vae-config.json",
        "yue2-3b-q8_0.gguf"
)AUDIOCPP_SPEC" R"AUDIOCPP_SPEC(      ]
    },
    {
      "id": "yue2_main_bf16",
      "display_name": "Yue2 3B Main BF16",
      "format": "gguf",
      "precision": "bf16",
      "target_directory": "Yue2-3B-GGUF",
      "files": [
        "sidecars/yue2-model-config.json",
        "sidecars/yue2-generation-config.json",
        "sidecars/yue2-qwen.tiktoken",
        "sidecars/yue2-vae-config.json",
        "yue2-3b-bf16.gguf"
      ]
    },
    {
      "id": "yue2_main_q4_0",
      "display_name": "Yue2 3B Main Q4_0",
      "format": "gguf",
      "precision": "q4_0",
      "target_directory": "Yue2-3B-GGUF",
      "files": [
        "sidecars/yue2-model-config.json",
        "sidecars/yue2-generation-config.json",
        "sidecars/yue2-qwen.tiktoken",
        "sidecars/yue2-vae-config.json",
        "yue2-3b-q4_0.gguf"
      ]
    },
    {
      "id": "yue2_vae_f16",
      "display_name": "Yue2 VAE F16",
      "format": "gguf",
      "precision": "f16",
      "target_directory": "Yue2-3B-GGUF",
      "files": [
        "sidecars/yue2-model-config.json",
        "sidecars/yue2-generation-config.json",
        "sidecars/yue2-qwen.tiktoken",
        "sidecars/yue2-vae-config.json",
        "yue2-vae-f16.gguf"
      ]
    },
    {
      "id": "yue2_vae_f32",
      "display_name": "Yue2 VAE F32",
      "format": "gguf",
      "precision": "f32",
      "target_directory": "Yue2-3B-GGUF",
      "files": [
        "sidecars/yue2-model-config.json",
        "sidecars/yue2-generation-config.json",
        "sidecars/yue2-qwen.tiktoken",
        "sidecars/yue2-vae-config.json",
        "yue2-vae-f32.gguf"
      ]
    }
  ],
  "sources": [
    {
      "format": "gguf",
      "roots": {
        "model": ".",
        "weights": "$gguf"
      },
      "files": {
        "model_config": "model:sidecars/yue2-model-config.json",
        "generation_config": "model:sidecars/yue2-generation-config.json",
        "tiktoken": "model:sidecars/yue2-qwen.tiktoken",
        "vae_config": "model:sidecars/yue2-vae-config.json"
      },
      "tensors": {
        "model_weights": {
          "source": "weights:",
          "prefix": "model_weights"
        }
      }
    },
    {
      "format": "safetensors",
      "roots": {
        "model": "YuE2-3B",
        "vae": "YuE2-Vae"
      },
      "files": {
        "model_config": "model:config.json",
        "generation_config": "model:yue2_generation_config.json",
        "tiktoken": "model:qwen.tiktoken",
        "vae_config": "vae:config.json"
      },
      "tensors": {
        "model_weights": "model:model.safetensors",
        "vae_weights": "vae:model.safetensors"
      }
    }
  ]
}
)AUDIOCPP_SPEC"},

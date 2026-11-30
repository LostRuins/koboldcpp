# Documentation

For the project overview and supported models, see the [project README](../README.md).

## Get started

- [Model and component guides](models/README.md): download weights and run model-specific examples.
- [Build from source](build.md)
- [Docker](docker.md)
- [CLI usage guide](../examples/cli/README.md)
- [Server setup](../examples/server/README.md)
- [Server API reference](../examples/server/api.md)
- [Community bindings, applications, and UIs](ecosystem.md)
- [Troubleshooting](troubleshooting.md)

## Generation and inputs

- [DGL generation scripts](dgl.md)
- [DGL model examples](dgl/README.md)
- [C API and migration](guides/c_api.md)
- [Sampling methods and schedulers](guides/sampling.md)
- [Image editing](guides/edit.md)
- [Images in prompts](guides/prompt_images.md)
- [Image preprocessing](guides/image_preprocessing.md)
- [Generation results and metadata](guides/generation_metadata.md)
- [JSON tokenizers](guides/tokenizers.md)

## Devices and performance

- [Backend selection and device placement](guides/backend.md)
- [Performance and memory usage](guides/performance.md)
- [Inference caching](guides/caching.md)
- [RPC](guides/rpc.md)
- [SageAttention](guides/sage_attention.md)

## Weights and quantization

- [Quantization and GGUF conversion](guides/quantization_and_gguf.md)
- [Importance matrix quantization](guides/imatrix.md)
- [INT8 and INT4 convrot weights](guides/int8_convrot.md)

## Development

- [C API internals](development/c_api.md)
- [DGL architecture](development/dgl.md)
- [Weight residency internals](development/weights.md)
- [Model configuration and integration conventions](development/model_config.md)
- [ggml operator extensions](development/ggml_extensions.md)
- [Backend performance probes](development/backend_probe.md)
- [Position embedding cache](development/pe_cache.md)
- [PuLID implementation and validation](development/pulid.md)
- [Qwen Image 2.1 prefix cache internals](development/qwen_image_prefix_cache.md)
- [Contribution guidelines](../CONTRIBUTING.md)

# How Betelgeuse Works

This directory explains **Betelgeuse** from the ground up: what it is, what problem it solves, how requests flow through it, and how its major subsystems work internally.

It is written for two audiences at once:

- **If you are new to LLM inference**: start at the top and read in order. Every important term is explained when it appears.
- **If you already know inference engines**: you can jump to the technical sections. The docs include concrete implementation details, code paths, flags, and behavior specific to Betelgeuse.

> **Scope note**
> Betelgeuse is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) with a native direct execution path for Inkling 2 Mini safetensors checkpoints, plus server/UI/telemetry and experimental features. This documentation focuses on the Betelgeuse behavior in this repository, especially the direct Inkling path, while also explaining where the normal llama.cpp/GGUF path fits.

## Quick glossary

| Term | Plain meaning | Technical meaning |
| --- | --- | --- |
| **Inference** | Using a trained model to produce an answer. | Running the model forward pass to compute logits and sample/generate tokens. |
| **Token** | A chunk of text the model reads/writes. | An integer ID in the model vocabulary; text is encoded to tokens and decoded back. |
| **Prompt / prefill** | Reading your input before writing the answer. | Processing input tokens to build KV cache state; often throughput-bound. |
| **Decode** | Writing the answer token by token. | Autoregressive generation: one or a few tokens per step using existing KV cache. |
| **KV cache** | The model's short-term memory for the current conversation context. | Cached Key/Value tensors for attention layers, so previous tokens do not need full recomputation. |
| **VRAM** | GPU memory. | Device memory used for weights, KV cache, activations, scratch buffers, and CUDA graphs. |
| **MoE (Mixture of Experts)** | A model with many specialist sub-networks; only a few are used per token. | Layers route each token to top-k experts; Betelgeuse evaluates routed experts in its native Inkling path. |
| **Safetensors** | A safe file format for model weights. | Checkpoint format used by the original Inkling 2 Mini weights; Betelgeuse can run it directly. |
| **GGUF** | A common llama.cpp model file format. | Quantized/packaged model format used by the normal llama.cpp path. |

## Start here

1. [What is Betelgeuse?](./01-what-is-betelgeuse.md)
2. [Architecture overview](./02-architecture.md)
3. [Request lifecycle](./03-request-lifecycle.md)
4. [The direct Inkling engine (`ink2`)](./04-ink2-engine.md)
5. [KV cache, memory, and VRAM](./05-kv-cache-and-memory.md)
6. [Experts, offload, and GPU pools](./06-experts-and-offload.md)
7. [Speculative decoding and Oracle](./07-speculative-and-oracle.md)
8. [Vision, tool calls, and parsing](./08-vision-and-tools.md)
9. [Configuration, telemetry, and operations](./09-config-telemetry-ops.md)
10. [Limitations and accuracy notes](./10-limitations.md)

## Visual map

![Betelgeuse high-level architecture](./assets/architecture.gif)

![Direct-mode request lifecycle](./assets/request-lifecycle.gif)

## Source map

These are the main code areas referenced by this documentation:

| Area | Purpose |
| --- | --- |
| `tools/server/server.cpp`, `tools/server/server-context.cpp` | HTTP server, request handling, direct backend integration, telemetry. |
| `tools/inkling2/ink2_engine.cu` | Native Inkling CUDA engine: model load, KV, attention, experts, prefill/decode, serve protocol. |
| `tools/inkling2/ink2_embedded.h` | Embedded engine interface used by `bel-server`. |
| `tools/inkling2/ink2_cpu.*`, `tools/inkling2/ink2_oracle.*` | CPU expert/oracle paths. |
| `common/chat.cpp`, `common/chat-parser*.cpp` | Chat template rendering and tool-call parsing. |
| `docs/*.md` | Existing focused docs for build, oracle, ngram-mod, MLA, GUI/TUI, installation. |

## Accuracy and honesty

This documentation tries to be precise. When something is implementation-specific, experimental, runtime-dependent, or not validated, it says so. For the canonical limitations, also read [../LIMITATIONS.md](../LIMITATIONS.md).

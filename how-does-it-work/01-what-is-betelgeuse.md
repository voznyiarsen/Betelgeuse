# 1. What is Betelgeuse?

## Plain-language explanation

Betelgeuse is a program that runs AI language models on your computer.

When you chat with an AI model, the model does not "look up" an answer in a database. Instead, it predicts the next piece of text, then the next, then the next, based on the input you gave it and the patterns it learned during training. The process of running a trained model to produce output is called **inference**.

Betelgeuse is an **inference engine**: the software responsible for loading model weights, managing memory, doing the math on CPU/GPU, and exposing an API or CLI so other programs can use the model.

## What makes Betelgeuse different?

Betelgeuse is based on **llama.cpp**, a well-known open-source C++ inference engine. It keeps the normal llama.cpp ability to run GGUF models, but adds a **native direct path** for **Inkling 2 Mini** safetensors checkpoints.

That matters because Inkling 2 Mini is not just a plain dense model in the usual GGUF workflow. It has a mixed-precision Mixture-of-Experts design and can be run from its original checkpoint format by Betelgeuse's `ink2` engine.

### Layman analogy

- **Model weights** are like the trained brain of the model: huge tables of numbers.
- **A checkpoint file** is how those numbers are stored on disk.
- **An inference engine** is like the runtime/engine that loads that brain, gives it memory, and makes it think fast enough to be useful.
- **Betelgeuse** is a specialized engine that can run Inkling 2 Mini in its native form, and can also run normal GGUF models through the llama.cpp path.

## The two main model paths

| Path | When used | Input model format | Main implementation |
| --- | --- | --- | --- |
| **Direct Inkling / `ink2`** | Checkpoint directory looks like Inkling safetensors | Original safetensors checkpoint | `tools/inkling2/ink2_engine.cu`, embedded via `tools/inkling2/ink2_embedded.h` |
| **Normal llama.cpp path** | GGUF or other llama.cpp-supported model flow | GGUF etc. | Upstream llama.cpp model/server stack in this fork |

The server can expose both through the same Betelgeuse server binary (`bel-server`), with OpenAI-compatible HTTP endpoints.

## Key components you will see in this repo

| Component | What it is | Who uses it |
| --- | --- | --- |
| `bel-server` | HTTP server. Receives API requests, handles chat templates, streams responses, exposes telemetry. | Apps, WebUI, scripts, `bel-monitor`. |
| `bel-cli` | Command-line interface for local chat/inference. | Users in terminal. |
| `llama-ink2` / `bel-inkling2` | Standalone Inkling engine/reference benchmark runtime. | Developers/benchmarks. |
| `ink2_engine.cu` | The core native Inkling CUDA engine. | Direct Inkling path. |
| `bel-monitor` | Terminal monitor for live telemetry. | Operators/users watching performance. |

## What "native Inkling" means

"Native" here means Betelgeuse runs the original Inkling checkpoint directly, without converting it to GGUF and without adding an extra target-weight quantization step for that path.

From `tools/inkling2/ink2_engine.cu`:

- Dense matrices are kept as **BF16**.
- Experts in layers 0-19 use **NVFP4**.
- Experts in layers 20-23 use **MXFP8**.
- Activations are fp32; sums are fp32.
- The engine evaluates routed experts.

This is important for accuracy and for understanding performance tradeoffs: Betelgeuse is designed around the model's actual checkpoint format.

## Who is this for?

Betelgeuse targets consumer-ish hardware, especially the validated native Inkling setup:

- Linux x86-64
- NVIDIA Ampere SM86 GPU (RTX 3060 12 GB validated)
- 16 GB system RAM
- AVX2 CPU, with better oracle performance on AVX-VNNI / AVX-512 VNNI

Windows packages in the referenced release line are GGUF-focused; native Inkling/oracle are Linux-only in that release context. See [../README.md](../README.md) and [../LIMITATIONS.md](../LIMITATIONS.md).

## What Betelgeuse is not

- **Not a training framework.** It runs models; it does not train them.
- **Not just a UI.** The web dashboard/monitor are interfaces around a running engine.
- **Not a magic "no VRAM limits" system.** Large contexts, KV cache, expert residency, and model weights still consume memory.
- **Not identical to upstream llama.cpp behavior in every detail.** The direct Inkling path has its own capabilities and limitations.

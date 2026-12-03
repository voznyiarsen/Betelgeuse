# 2. Architecture Overview

## The big picture

At a high level, Betelgeuse sits between a client and model weights:

1. A **client** sends a request (chat message, completion, tool-use request, etc.).
2. **`bel-server`** receives it over HTTP, validates/authenticates it, applies chat templates, and decides which backend path should handle it.
3. The selected backend runs **prefill** and **decode**.
4. Tokens are streamed or returned as a final response.
5. Telemetry endpoints report runtime stats.

![Architecture](./assets/architecture.gif)

## Main runtime components

### 1. `bel-server`

`bel-server` is the main user-facing process. It provides:

- OpenAI-compatible style HTTP API endpoints (e.g. chat/completions flow).
- WebUI/static file serving (when enabled).
- Authentication/API key handling (server options).
- Request queueing/scheduling.
- Telemetry endpoint: `/betelgeuse/telemetry`.
- Dashboard endpoint: `/betelgeuse`.
- Direct Inkling backend integration.

Key files:

- `tools/server/server.cpp` - server startup, routes, CLI args.
- `tools/server/server-context.cpp` - request/task handling, model/backend state, direct engine bridge.

### 2. Direct Inkling backend

When the model is an Inkling safetensors checkpoint directory, Betelgeuse can use the embedded direct engine.

Important implementation facts:

- `server-context.cpp` includes `ink2_embedded.h`.
- It has `direct_backend` state and a `direct_worker`.
- Direct mode supports a single active request in the documented/release behavior.
- It sends generation requests to the `ink2` engine and receives tokens/stats back.

The direct backend is not "llama.cpp pretending GGUF exists". It is a separate native execution path optimized for the Inkling checkpoint layout.

### 3. `ink2_engine.cu`

This is the heart of the native Inkling path. The file header describes its role clearly: direct execution path for Inkling-2-Mini, checked against fp32 reference.

It handles:

- Loading safetensors tensors.
- Keeping dense weights in BF16 and experts in NVFP4/MXFP8.
- KV cache allocation/growth.
- Attention kernels (split over chunks, sink logit, relative bias, sliding/full layers).
- Expert routing and MoE execution.
- Prompt prefill and token decode.
- CUDA graph capture/use for decode.
- Serve protocol (`GEN`, `T`, `DONE`, `PP`, `STOP`, etc.) for embedded/server use.

### 4. Normal llama.cpp path

For GGUF models, Betelgeuse uses the normal llama.cpp model/server infrastructure. This gives compatibility with the broader GGUF ecosystem. Some features/limits differ from direct mode.

## Data/control flow

```text
Client
  │  HTTP request
  ▼
bel-server
  │  parse/auth/template/tokenize/schedule
  ├── Direct Inkling path? ──► ink2_embedded / ink2_engine.cu ──► GPU/CPU
  └── GGUF/llama.cpp path? ──► llama.cpp context/model ──► GPU/CPU
  │
  ▼
tokens + timings + telemetry
  │
  ▼
Client / WebUI / bel-monitor
```

## Process boundaries

There are two common ways the engine runs:

1. **Embedded in `bel-server`** - the server process hosts the engine and serves HTTP. This is the normal deployment.
2. **Standalone/CLI paths** - `bel-cli` and `llama-ink2` are useful for local runs and benchmarking.

The server's direct mode communicates with the engine through an embedded serve protocol. In embedded mode, `ink2_emit` writes lines to an embedded queue instead of stdout.

## Memory domains

Betelgeuse uses several memory/storage domains:

| Domain | What lives there | Why |
| --- | --- | --- |
| **Disk** | Checkpoint files, oracle weights, logs | Persistent storage; too slow for per-token compute. |
| **System RAM** | Host buffers, embeddings/host-side structures, offloaded expert data, CPU oracle | Larger than VRAM, slower than GPU-local access. |
| **GPU VRAM** | Active weights/buffers, KV cache, expert pools, activations, graphs | Needed for fast GPU compute. |

The hard performance problem is balancing these domains: VRAM is fast but limited; RAM is bigger but PCIe transfers are expensive.

## Observability architecture

Betelgeuse exposes runtime telemetry over HTTP (`/betelgeuse/telemetry`) and a dashboard UI (`/betelgeuse`). `bel-monitor` reads the same telemetry.

This means the UI/monitor are observers; they do not run a separate model. They report what the server process is doing.

## Design philosophy visible in code

From the code and docs, Betelgeuse favors:

- **Correctness for the target model** - routed experts evaluated, original checkpoint format, exact-target speculative verification.
- **Consumer hardware viability** - memory pooling, offload, KV growth, optional oracle/speculative features.
- **Practical observability** - telemetry, monitor, dashboard.
- **Explicit experimental boundaries** - MLA/CISA, ngram-mod, direct-mode limitations are documented as experimental/limited where appropriate.

# 3. Request Lifecycle

This page follows a request from "user sends a message" to "model returns tokens".

![Request lifecycle](./assets/request-lifecycle.png)

## 1. Client sends a request

A client can be:

- the OpenAI-compatible WebUI,
- a script using `/v1/chat/completions`,
- `bel-cli`,
- another app/tool.

A typical chat request includes:

- model name/target (server-dependent),
- messages (`system`, `user`, `assistant`, `tool`, ...),
- sampling params (`temperature`, `top_p`, etc.),
- stream flag,
- tool definitions/schema (if tool calling).

## 2. Server receives and normalizes it

`bel-server` parses HTTP JSON, applies authentication/routing rules, and turns the request into internal server tasks.

For chat requests, it usually needs to:

1. Understand the model's chat template.
2. Convert messages into a prompt string/tokens the model expects.
3. Handle multimodal inputs (images) if present/supported.
4. Decide whether generation can be cached/reused.

## 3. Direct backend vs llama.cpp backend

### Direct Inkling path

Used when the loaded model is an Inkling safetensors checkpoint and direct backend is active.

Characteristics:

- Single active request (documented limitation).
- Uses embedded `ink2` engine.
- Supports text chat, streaming, tool-call parsing, some sampling params.
- Has specific limitations: no generation-time grammar enforcement, limited advanced sampler/request features compared to normal llama.cpp path.

### Normal llama.cpp path

Used for GGUF models. It uses llama.cpp's normal server/model/context mechanisms, with broader feature coverage in many areas.

## 4. Tokenization and prompt construction

Models do not read raw text directly. Text is converted to **tokens**.

- **Tokenizer**: maps text <-> token IDs.
- **Chat template**: formats roles/messages/special tokens in the model's expected structure.

In direct mode, the server has a direct vocabulary/BPE tokenizer setup and validates required special tokens (BOS/EOS/end-message as needed).

## 5. Prefill: processing the prompt

Prefill is the phase where the model reads the input prompt.

### What happens

- The prompt tokens are fed through the model.
- Attention layers compute keys/values for those tokens.
- Those K/V tensors are stored in the **KV cache**.
- The model produces logits for the next token.

### Why prefill can be expensive

Prefill processes many prompt tokens at once. It is often compute/memory-bandwidth heavy. Long prompts mean more KV cache and more attention work.

Betelgeuse/ink2 uses chunked prefill (`--chunk`, default 512 in the engine header comment; server/config may choose values like 4096 in tuned profiles) to process prompt tokens in blocks.

## 6. Decode: generating output tokens

After prefill, decode generates one token (or a small drafted batch, when speculation is enabled) at a time.

### Decode loop (simplified)

```text
current state + KV cache
        │
        ▼
model forward pass for next token
        │
        ▼
logits (score for every possible token)
        │
        ▼
sampler (temperature/top-p/top-k/etc.)
        │
        ▼
chosen token
        │
        ├── stream token to client
        └── append to sequence, repeat until stop
```

### Prefill vs decode

| Phase | Input size | Typical bottleneck | Good metric |
| --- | ---: | --- | --- |
| Prefill | Many tokens | Compute / memory bandwidth / KV writes | prompt tok/s, TTFT |
| Decode | Usually 1 token/step | Memory bandwidth, kernel launch, expert fetch, graph overhead | decode tok/s |

**TTFT** (time to first token) includes request/setup/prefill until first generated token is available.

## 7. Tool calls and structured output

If the model is asked to call tools, the server/tooling layer provides tool schemas in the prompt/template.

Important direct-mode detail:

- Direct ink2 engine does not have generation-time grammar enforcement.
- Tool calls are parsed after generation.
- If peg-native output is malformed, Betelgeuse can salvage/fallback to raw content by default, or throw in strict mode with `BETELGEUSE_STRICT_TOOL_PARSE=1`.

This means "the model intended a tool call" and "the tool call is parseable" are different things.

## 8. Streaming and completion

For streaming requests, tokens/chunks are sent as they are generated. For non-streaming, server accumulates until completion/stop condition.

Stop conditions can include:

- EOS/end-of-message token,
- max tokens reached,
- stop strings/sequences (feature-dependent),
- client disconnect/cancel.

## 9. Telemetry and timing

The server reports timings such as prompt/decode performance and TTFT. The `/betelgeuse/telemetry` endpoint provides live data used by the dashboard and `bel-monitor`.

For direct speculative/ngram-mod modes, telemetry can distinguish raw decode-loop comparisons from end-to-end generation speed, as documented in `docs/betelgeuse.md`.

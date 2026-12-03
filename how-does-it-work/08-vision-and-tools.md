# 8. Vision, Tool Calls, and Parsing

## Vision / image input

Betelgeuse's direct Inkling path supports image input in the native direct path, including WebUI image uploads. The server/engine has image capability plumbing (`INFO images=1` in direct serve protocol when vision is available).

### Plain language

Vision input means you can send an image as part of the prompt (for example, "what is in this picture?") and the model processes both text and image information.

### Technical notes

- Image support is implemented in the direct Inkling path and has WebUI support.
- Multimodal behavior is less validated than the text-only path (see limitations).
- Image payload handling involves chat/prompt parsing and multimodal input extraction in server code.

## Tool calling

Tool calling lets a model request an external function/tool instead of answering in plain text. For example: "get weather", "run search", "open file", etc.

### The normal flow

1. Client sends tool definitions/schemas.
2. Server renders them into the model prompt/chat template.
3. Model generates a tool call.
4. Server parses the tool call into structured `tool_calls`.
5. Client executes tool and sends result back.
6. Model continues.

### Direct-mode reality in Betelgeuse

Direct Inkling mode has an important limitation:

> No true generation-time grammar enforcement.

The ink2 `GEN` path accepts sampling params but not a grammar/schema constraint. That means the server cannot force the model's generated tokens to be valid tool-call JSON/grammar at decode time.

Instead, Betelgeuse parses tool calls **after generation**.

## Peg-native parsing and salvage

Inkling/peg-native tool-call output can be malformed. Historically, hard parse failure could cause a 500/request failure.

Current behavior (as of recent commits):

- On final peg-native parse failure, Betelgeuse attempts salvage/fallback to raw content with a warning.
- This prevents hard 500s in many cases, but **cannot** make malformed output grammar-valid.
- Strict mode can be restored with:

```bash
BETELGEUSE_STRICT_TOOL_PARSE=1
```

Accepted strict values in code include `1`, `true`, `on`.

## Why this matters

There is a difference between:

- **Model intent**: "I wanted to call a tool."
- **Valid structured output**: "The tool call is parseable and schema-correct."

Direct mode can detect/parse many valid outputs, but without generation-time grammar masking, malformed outputs are possible.

## Structured output limitations

Direct mode supports text chat, streaming, and structured function/tool calls through the checkpoint's chat template. But user GBNF/JSON-schema constraints, logit bias, and logprobs remain unsupported or limited compared to normal llama.cpp paths, as documented in `docs/betelgeuse.md` and `LIMITATIONS.md`.

## Practical advice

- Keep tool schemas simple and clear.
- Validate parsed tool arguments client-side.
- Use strict parse mode only when you prefer hard failure over salvage.
- For workflows that require guaranteed grammar-constrained generation, understand the direct-mode limitation before relying on it.

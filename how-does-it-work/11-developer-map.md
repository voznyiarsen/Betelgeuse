# 11. Developer Map and Debugging

## Where to look in code

| If you want to understand... | Start here |
| --- | --- |
| Server startup/routes/HTTP | `tools/server/server.cpp` |
| Request scheduling, direct backend bridge, telemetry | `tools/server/server-context.cpp` |
| Direct Inkling engine | `tools/inkling2/ink2_engine.cu` |
| Embedded engine interface | `tools/inkling2/ink2_embedded.h` |
| CPU expert/oracle | `tools/inkling2/ink2_cpu.*`, `tools/inkling2/ink2_oracle.*` |
| Chat templates/tool parsing | `common/chat.cpp`, `common/chat-parser-*.cpp` |
| Build/install docs | `docs/build.md`, `docs/installation.md`, `docs/betelgeuse.md` |

## Useful debugging questions

### Is it using direct mode?

Check server logs/model load path. Direct backend is selected for Inkling safetensors checkpoint directories. In code, `direct_backend` is set in server context.

### Is it slow because of prefill or decode?

Look at `prompt_per_second`/prefill timings vs `predicted_per_second`/decode timings. They are different bottlenecks.

### Is KV cache eating VRAM?

Check context length, KV type, grow mode, and telemetry. With `--kv-grow`, physical KV maps in chunks; without it, allocation is up front.

### Are experts missing VRAM residency?

Check offload/pool settings, `vram_keep`, KV growth, and oracle/fetch modes. Growing KV can evict pools.

### Why did a tool call fail?

In direct mode, grammar is not enforced at generation time. Check parse warnings. Try `BETELGEUSE_STRICT_TOOL_PARSE=1` to make failures explicit.

## Safe change strategy

1. Identify the path: direct ink2 or normal llama.cpp.
2. Reproduce with a minimal prompt/config.
3. Capture logs and telemetry.
4. Change one thing at a time.
5. For performance claims, run A/B/C or before/after benchmarks with variance.
6. For accuracy-sensitive changes, do not trade correctness for speed unless explicitly requested.

## Documentation maintenance

When engine behavior changes, update:

- `how-does-it-work/` docs for conceptual/operational understanding.
- `docs/*.md` for focused user/developer docs.
- `LIMITATIONS.md` for canonical limitation changes.
- benchmark reports/scripts when methodology changes.

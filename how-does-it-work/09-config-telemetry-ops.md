# 9. Configuration, Telemetry, and Operations

## Running Betelgeuse

### Build

```sh
make configure
make build
```

Or use the CMake flow in [../docs/betelgeuse.md](../docs/betelgeuse.md).

### Start server

```sh
./build/bin/bel-server -m /path/to/Inkling-2-Mini -c 16896 -t 5 --host 127.0.0.1 --port 8080 --no-webui
```

Key flags:

| Flag | Meaning |
| --- | --- |
| `-m` | Model/checkpoint path |
| `-c` | Context length |
| `-t` | CPU threads |
| `--host`, `--port` | HTTP bind address |
| `--no-webui` | Disable WebUI |
| `--spec-type` | Speculative mode selection (e.g. `draft-dspark`, `ngram-mod`) |
| `-ctk`, `-ctv` | KV cache types where supported |

## Direct-mode behavior

When loading an Inkling safetensors checkpoint directory, Betelgeuse can select the embedded direct engine. Direct mode has specific capabilities/limits (see [10-limitations.md](./10-limitations.md)).

## Important environment variables

From `docs/betelgeuse.md` and engine behavior:

| Variable | Purpose |
| --- | --- |
| `INK2_ORACLE=1` | Enable CPU routing oracle |
| `INK2_ORACLE_CODA/PRE` | Oracle weight paths |
| `INK2_ORACLE_TAU*` | Oracle thresholds |
| `INK2_GPU_FETCH` | GPU fetch mode for outer experts |
| `INK2_PIN_HOST_MIB` | Pinned host memory size |
| `INK2_ALLOW_TUNING_OVERRIDE` | Allow tuning env overrides |
| `INK2_DSPARK_*` | DSpark-related knobs |
| `INK2_KV_LATENT`, `INK2_CISA*` | MLA/CISA experimental profiles |
| `BETELGEUSE_STRICT_TOOL_PARSE=1` | Strict tool-parse failures instead of salvage fallback |

Be careful: some env vars are experimental/tuning-only and may be ignored unless override mode is enabled.

## Telemetry and monitoring

### Endpoints/UI

| Endpoint/tool | Purpose |
| --- | --- |
| `/betelgeuse/telemetry` | Live telemetry JSON/data source |
| `/betelgeuse` | Embedded dashboard |
| `bel-monitor` | Terminal monitor reading same telemetry |

### What to watch

- **Decode tok/s** - generation throughput.
- **Prefill/prompt tok/s** - prompt processing throughput.
- **TTFT** - time to first token.
- **VRAM/GPU memory** - pressure/limits.
- **Host RAM** - offload/pinning effects.
- **PCIe/transfer behavior** - expert fetch/offload costs (where exposed).

## Logging

Server logs depend on how you launch it. In router/start scripts, logs may be redirected to files. When debugging direct-mode parse issues, look for warnings such as peg-native parse salvage messages.

## Benchmarking

The repo includes `scripts/betelgeuse-abc-benchmark.py` and `benchmark-prompts/`. Good benchmarking practice:

- Keep hardware/config fixed.
- Warm up/cold-start consistently as needed.
- Report TTFT per request, not averaged into hiding.
- Report decode and prefill separately.
- Capture environment: model, ctx, kv format, oracle, speculative mode, cache settings.
- Use multiple runs and report variance.

## Operational safety

- Do not kill a running server you don't own unless asked.
- For long-running commands, use background execution where appropriate.
- When testing config changes, record old/new settings.
- Treat VRAM OOM and pool-floor errors as real capacity signals, not random noise.

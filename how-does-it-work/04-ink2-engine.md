# 4. The Direct Inkling Engine (`ink2`)

The direct Inkling engine is Betelgeuse's native execution path for Inkling 2 Mini safetensors checkpoints. Its main implementation is `tools/inkling2/ink2_engine.cu`.

## Why a direct engine exists

A normal llama.cpp GGUF flow is great for general compatibility, but Inkling 2 Mini has a specific architecture and checkpoint layout. The direct engine can:

- load the original checkpoint format;
- preserve the model's intended mixed precision layout;
- run custom CUDA kernels for Inkling's attention/MoE structure;
- manage memory aggressively for consumer GPUs.

## Model layout (as implemented)

From the engine header/constants:

| Constant | Value | Meaning |
| --- | ---: | --- |
| `H` | 2304 | Hidden size |
| `NL` | 24 | Base layers |
| `NQ` | 24 | Query heads |
| `NKV` | 8 | KV heads |
| `HD` | 128 | Head dimension |
| `KVD` | 1024 | KV dimension (`NKV*HD`) |
| `NE` | 128 | Experts per MoE layer |
| `TOPK` | 8 | Routed experts selected per token |
| `FF` | 1152 | Expert/feed-forward dimension parameter |
| `WINDOW` | 1024 | Sliding attention window |
| `BLOCK` | 6 | Layer block size used by full-layer pattern |
| `PASSES` | 3 | Loop passes over loop layers |
| `LOOP_BEGIN/END` | 6/18 | Loop layer range |
| `NCALLS` | 48 | Total slot/call count (`NL + (PASSES-1)*NLOOP`) |

### Full vs sliding attention layers

`full_layer(L)` returns `L % BLOCK == BLOCK - 1`. With `BLOCK=6`, base layers 5, 11, 17, 23 are full-attention layers. Loop/pass calls also produce full-attention slots by the same rule. This gives 8 full-attention slots and 40 sliding slots in the `NCALLS=48` slot layout.

## Weight formats

The engine keeps weights in checkpoint/native forms:

- **BF16 dense matrices** for dense parts.
- **NVFP4 experts** for layers 0-19 (e2m1 pairs, e4m3 scale per 16, fp32 factor).
- **MXFP8 experts** for layers 20-23 (e4m3, ue8m0 exponent per 32).

Activations and sums are fp32 ("W exact, A16" in the header comment). The design goal is to read weights in their native form efficiently without unnecessary requantization.

## Attention implementation

The header describes the attention model:

- Split over 256-position chunks per head.
- Log-sum-exp merge across chunks.
- Adds per-token sink logit.
- Relative bias table `[24][1024]` built per token.
- Sliding layers keep a 1024-position ring.
- Full layers keep the whole context.

KV format is selectable (`--kv`): fp16 default, fp32, int8 variants, k8v4/k8v8 as implemented.

## Prefill and decode

### Prefill

Prefill processes prompt tokens in chunks (`--chunk`, default 512 in engine; tuned profiles may use 4096). It uses dense and grouped expert kernels, writes KV cache, and produces prompt timings.

### Decode

Decode generates tokens after prompt processing. It can use CUDA graphs (`--graph 1` default) to reduce per-token launch overhead. It maintains per-layer state, including convolution history per layer application.

## The serve protocol

When embedded in Betelgeuse server, the engine talks through a simple line protocol. You can see this in `ink2_engine.cu`:

- `T <id>` - emitted token.
- `DONE <gen> <prompt> <prompt_ms> <decode_ms> <finish>` - generation complete.
- `PP <read> <total> <ms> <tok/s>` - prefill progress.
- `STOP` - stop request.
- `INFO images=...` - capability/info line.
- `READY ...` - engine ready, includes slots/expert/KV info.

In embedded mode, `ink2_emit()` writes to `ink2::embedded_*` queues instead of stdout.

## Memory management

The engine has several memory strategies:

- **KV cache grow** (`--kv-grow`): full-attention KV can reserve virtual address space and map physical pages on demand.
- **Expert pools**: NVFP4/MXFP8 device pools hold a subset of experts when offloading.
- **Host offload**: expert data can live in host memory and be promoted/fetched as needed.
- **GPU fetch/pinned arena**: optional post-prefill pinned host arena for evictable outer experts.
- **Sliding KV compaction/expansion**: sliding rings can be compacted/restored.

See [KV cache, memory, and VRAM](./05-kv-cache-and-memory.md) and [Experts, offload, and GPU pools](./06-experts-and-offload.md).

## CPU/GPU split

Not everything runs on GPU. Depending on configuration, some expert work can be done on CPU, and CPU oracle logic can influence expert residency. This is a deliberate tradeoff: PCIe/CPU is slower than VRAM-resident GPU compute, but it can make larger models/context feasible on small GPUs.

## Correctness guardrails

The engine includes checks and safeguards (graph invalidation, memory synchronization, pool floor checks, etc.). It is performance-oriented, but it is not "fast by skipping required work" in its intended native path: routed experts are evaluated.

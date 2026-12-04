# 6. Experts, Offload, and GPU Pools

This page explains Mixture-of-Experts (MoE) in Betelgeuse/Inkling, and how expert weights are managed across VRAM and RAM.

## MoE in plain language

A dense model uses most of its feed-forward parameters for every token. A **Mixture-of-Experts** model has many "expert" sub-networks, but only selects a few of them for each token.

Analogy: instead of asking every specialist in a company to work on every task, you route each task to the few specialists most relevant to it.

## Inkling 2 Mini MoE facts (from engine constants)

- `NE = 128` experts per MoE layer.
- `TOPK = 8` experts selected per token.
- Experts are native checkpoint formats:
  - layers 0-19: **NVFP4**
  - layers 20-23: **MXFP8**

The direct engine evaluates routed experts. This is a correctness property, not an optional shortcut.

## Why experts create memory pressure

Even if only 8 experts are used per token, the model contains many experts. Keeping all of them resident in VRAM is fast but may not fit, especially with large KV caches.

Betelgeuse solves this with **expert pools** and offload mechanisms.

## Expert pools

Ink2 maintains device pools for experts:

- `pool_nv` for NVFP4 experts.
- `pool_mx` for MXFP8 experts.
- `tabA/tabB` tables map expert `(layer, expert)` to device addresses/parts.

When offloading is active, pools hold a subset of experts. Experts not resident in VRAM can live in host memory and be fetched/promoted as needed.

## Pool fill and release

Two key functions control dynamic pool sizing:

### `pools_fill()`

- Active when `E.offload && E.grow`.
- Computes free VRAM above `vram_keep()` (+ VMM granularity slack).
- Grows MXFP8 share first (as configured by budget logic), then NVFP4.
- Can trigger refill of lazy pool data.

### `pools_release()`

- Shrinks pools to free VRAM for other needs (e.g. KV growth, sliding ring expansion).
- Releases MXFP8 first, then NVFP4, respecting floors (`FETCH_MAX`).
- Fails loudly if it cannot free enough without violating floors.

## Visualization

<video controls width="900" src="./assets/expert-pool-vram.mp4"></video>

## Offload modes and related mechanisms

The engine contains several mechanisms (names from code):

| Mechanism | Purpose |
| --- | --- |
| **Host offload** | Keep expert data in host memory; device pools hold resident subset. |
| **Lazy experts** | Safetensors experts stay file-backed/mapped; CPU reads only routed misses. |
| **GPU fetch** | Post-prefill pinned arena for evictable outer experts; GPU can fetch from pinned host memory. |
| **CPU experts** | Missed experts in a decode visit can be computed on CPU (`ink2_cpu`) when configured. |
| **Oracle** | Predicts/warms residency; changes residency, not routing/weights/sampling. |

## VRAM keep margin

`vram_keep()` includes `reserve_mib` and offload margin. This is intentional headroom. Pools should not consume memory below this margin. It reduces out-of-memory risk and leaves space for runtime allocations.

## Why not always keep all experts in VRAM?

Because VRAM is finite. On a 12 GB card, you must balance:

- model/runtime buffers,
- KV cache,
- expert pools,
- activations/scratch/graphs.

If you keep all experts resident, you may have less room for KV/context or may not fit at all. If you keep too few experts resident, you pay PCIe/host fetch or CPU fallback costs.

## Performance implications

- **More resident experts**: fewer misses/fetches, often better decode throughput.
- **Less resident experts**: more offload traffic, potentially lower throughput.
- **Large KV growth**: can evict experts and hurt decode.
- **KV trim**: can return VRAM to experts, improving later residency.

This is why Betelgeuse telemetry and memory-aware tuning matter.

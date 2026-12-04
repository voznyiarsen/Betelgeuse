# 5. KV Cache, Memory, and VRAM

This page explains one of the most important performance/memory concepts in LLM inference: the **KV cache**, and how Betelgeuse/ink2 manages it on consumer GPUs.

## KV cache in plain language

When a language model reads text, attention layers compare the current token to previous tokens. Recomputing everything for all previous tokens on every new generated token would be wasteful.

The **KV cache** stores intermediate attention data (**K**eys and **V**alues) for tokens that have already been processed. On decode, the model can reuse them.

Analogy: if you're reading a long document and answering questions, you keep notes instead of rereading the whole document from scratch every time you write one word.

## Why KV cache matters

- **Speed**: avoids recomputing old tokens.
- **Memory cost**: KV cache grows with context length, number of layers/slots, head dimensions, and data type.
- **VRAM pressure**: on a 12 GB GPU, KV cache competes with model weights, expert pools, activations, and runtime buffers.

## Ink2 KV layout (exact for fp16 default)

From `tools/inkling2/ink2_engine.cu`:

- `NCALLS = 48` total slots (`NL + (PASSES-1)*NLOOP`).
- `full_layer(L) = L % BLOCK == BLOCK - 1`, `BLOCK=6`.
- Result: **8 full-attention slots** and **40 sliding-attention slots**.
- `KVD = 1024`.
- `kvm=1` (fp16, default): K = `KVD*2`, V = `KVD*2`, scales = 0 => **4096 bytes/token/slot**.

| Component | Exact formula | Size |
| --- | --- | ---: |
| Full-attn KV max (131072 ctx) | `8 * 131072 * 4096` | 4.000 GiB |
| Initial full KV mapped (`grow_step=4096`) | `8 * 4096 * 4096` | 0.125 GiB |
| Sliding KV physical (`WINDOW+PF_RING_EXTRA=1536`) | `40 * 1536 * 4096` | 0.234 GiB |

> These are exact for the stated constants and fp16 KV. Other KV formats (`--kv`) change bytes per cell.

## Full-attention vs sliding-attention slots

Ink2 has two KV behaviors:

| Slot type | Meaning | Allocation behavior |
| --- | --- | --- |
| **Full-attention** | Keeps context over the whole configured context (for full layers) | Can be VMM-grown when `--kv-grow` is enabled |
| **Sliding-attention** | Keeps a fixed-size window (`WINDOW=1024`) plus ring extra | Physically allocated as ring buffers; can be compacted/expanded in grow+offload mode |

This is why you may see both a large "possible" full KV and a smaller fixed sliding KV.

## `--kv-grow`: virtual reservation vs physical mapping

This is the key subtlety.

### Without `--kv-grow`

KV buffers are physically allocated up front for their cap (`cudaMalloc` + memset in `dalloc`). Simple, but uses VRAM immediately.

### With `--kv-grow` (Betelgeuse direct mode passes `--kv-grow 1 --kv-grow-step 4096`)

For full-attention slots, ink2 uses CUDA Virtual Memory Management (VMM):

1. **Reserve virtual address space** for the full context cap (`VRange::init` does `cuMemAddressReserve`). This reserves addresses, not physical VRAM.
2. **Map physical pages on demand** (`map_to`) as context grows. Initial mapping is `min(E.ctx, E.grow_step)`.
3. **Unmap pages** (`unmap_to`) when trimmed; unmapped handles can be cached in VMM cache.

Code anchors:

- `alloc_state()` around `tools/inkling2/ink2_engine.cu:4375` allocates full slots as VRange when `E.grow && S.full`.
- `kv_fit()` grows mapped KV in grow-step chunks; may call `pools_release()` if VRAM is tight.
- `kv_trim()` unmaps KV down to a grow-step boundary and calls `pools_fill()`.

## Visualization

<video controls width="900" src="./assets/kv-grow-experts.mp4"></video>

<video controls width="900" src="./assets/kv-cache-grow-visualization.mp4"></video>

## What "unmapped KV" means

Unmapped VA is **not physical VRAM**. It does not sit in VRAM as empty bytes. It is address space reserved for possible future mapping.

That means the physical VRAM can be used for something else, such as expert pools, as long as allocator rules allow it. But unmapped VA is not "automatically the expert pool" — it is available physical memory that may be reclaimed.

## Interaction with expert pools

In offload+grow mode:

- `pools_fill()` grows expert pools into free VRAM above `vram_keep()`.
- `kv_fit()` can call `pools_release()` before mapping more KV.
- `kv_trim()` unmaps KV and then calls `pools_fill()`.

This creates a dynamic tradeoff: **more mapped KV => less room for resident experts**, and vice versa.

There can be **transient free VRAM** between unmap/release and fill points because pool growth happens at specific safe call sites, not as a continuous background allocator. `vram_keep()` margin is also intentionally left free.

## KV formats

Ink2 supports multiple KV formats (`--kv`):

| Format | Meaning | Tradeoff |
| --- | --- | --- |
| `f32/fp32` | 32-bit float | Highest memory, simplest |
| `f16/fp16` | 16-bit float | Default; good balance |
| `i8/int8` | 8-bit codes + scales | Lower memory, quantization behavior |
| `i8r` | int8 with rotation variant | Format-specific behavior |
| `k8v4` | K int8, V 4-bit style as implemented | More aggressive V compression |
| `k8v8` | K/V int8 variants as implemented | Memory/quality tradeoff |

The exact bytes per cell depend on format; the 4 GiB figure above is for fp16.

## Practical takeaways

- A half-full context does **not** mean full KV physical VRAM is allocated when `--kv-grow` is active.
- KV can still become the dominant VRAM user at large contexts.
- If KV grows, expert residency may drop, affecting decode performance.
- If you need predictable memory, reserve margin and understand grow-step behavior.

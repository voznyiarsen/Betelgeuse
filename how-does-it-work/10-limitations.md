# 10. Limitations and Accuracy Notes

This page summarizes important limitations. It should be read together with [../LIMITATIONS.md](../LIMITATIONS.md), which is the canonical repo limitations file.

## Direct Inkling mode limitations

### No generation-time grammar enforcement

The ink2 `GEN` path accepts sampling params but not grammar/schema constraints. Tool calls/structured outputs are parsed after generation.

Impact:

- The model can produce malformed tool-call output.
- Server can salvage/fallback by default, or throw in strict mode.
- Salvage prevents some 500s but cannot guarantee schema-valid output.

### Direct-mode feature gaps

Compared to normal llama.cpp server path, direct mode may lack/limit:

- batched/multi-request direct generation,
- user GBNF/JSON-schema constraints,
- logit bias,
- logprobs,
- some advanced sampling/request features.

## Speculative/oracle caveats

- Speculative methods cannot be combined.
- ngram-mod may be slower on target MoE setups despite being correct.
- Oracle changes residency only; it needs correct files/CPU features.
- DSpark/low-bit/some profiles may be development/integration status depending on release line - check docs.

## Memory/performance limitations

- Performance is sensitive to VRAM pressure and context length.
- Large contexts can approach 12 GB VRAM limits.
- KV growth can evict expert pools, reducing decode speed.
- PCIe/host offload costs can dominate when residency is poor.

## Platform/model limitations

- Native Inkling validated primarily on Linux CUDA SM86.
- Windows release packages in referenced line are GGUF-focused; native Inkling/oracle not enabled there.
- Old DeepSeek-V4.1-Flash and Alpha-Orionis-XS bundles are deprecated/unvalidated as noted in README.

## Vision

- Image input supported in native Inkling direct path, including WebUI uploads.
- Multimodal behavior less validated than text-only path.

## Documentation accuracy policy

When documenting Betelgeuse:

- Prefer code and canonical docs over assumptions.
- Label runtime-dependent values as runtime-dependent.
- Label experimental profiles as experimental.
- Do not claim performance wins without benchmark evidence.
- Do not claim output equivalence without evidence.

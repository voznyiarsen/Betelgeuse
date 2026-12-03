# 7. Speculative Decoding and Oracle

This page covers two different performance ideas that are easy to confuse:

- **Speculative decoding**: try to generate multiple candidate tokens cheaply, then verify them with the real target model.
- **Routing oracle**: predict which experts are likely needed so they can be resident/warm; it does not change model output.

## Speculative decoding in plain language

Normal decode asks the big model for one next token at a time. That is accurate, but can be slow.

Speculative decoding tries a shortcut:

1. A cheap drafter proposes one or more next tokens.
2. The real target model verifies them.
3. The engine accepts the longest correct prefix and corrects at the first mismatch.

If guesses are good, you gain speed. If guesses are bad, you waste some work.

![Speculative decoding](./assets/speculative-decoding.gif)

## Betelgeuse speculative methods

### ngram-mod

- Optional, disabled by default.
- Uses target tokens already present in prompt/context as n-gram candidates.
- No draft model weights.
- Every proposal is checked against the exact target model.
- Cannot be combined with DSpark or another speculative method.
- Benchmarked slower on the target MoE setup in some cases (see project notes/limitations).

Relevant docs: [../docs/ngram-mod.md](../docs/ngram-mod.md).

### DSpark (draft model)

- Native DSpark path exists in direct/server integration.
- Uses a draft model/checkpoint (e.g. MTP safetensors) to propose tokens.
- Target verifies proposals.
- Has specific constraints: no penalty combination in the documented DSpark mode; cannot combine with ngram-mod.
- Experimental/integration status depends on release line; check docs/betelgeuse.md and limitations.

Relevant docs: [../docs/betelgeuse.md](../docs/betelgeuse.md).

## Important correctness rule

Speculative decoding in Betelgeuse is designed around **exact target verification**. The draft/proposer can be wrong; the target model decides what is accepted.

## Oracle is not speculative decoding

The CPU routing oracle is different.

### What it does

- Predicts expert residency/warmup needs.
- Can improve decode by reducing expert misses/fetch latency.
- Enabled with `INK2_ORACLE=1` and oracle weight files.

### What it does not do

- It does **not** change routing decisions.
- It does **not** change model weights.
- It does **not** change sampling.
- It should **not** change generated tokens.

From docs: "It changes expert residency only; routing, weights, sampling and generated tokens are unchanged."

Relevant docs: [../docs/oracle.md](../docs/oracle.md).

## Oracle configuration

Common environment variables:

| Variable | Purpose |
| --- | --- |
| `INK2_ORACLE=1` | Enable oracle |
| `INK2_ORACLE_CODA` | Path to coda oracle weights |
| `INK2_ORACLE_PRE` | Path to pre oracle weights |
| `INK2_ORACLE_TAU` | Common threshold (default 0.22 in tuned configs) |
| `INK2_ORACLE_TAU_PRE/CNV/MX` | Per-part thresholds |
| `INK2_ORACLE_MODE` | Oracle mode selection |

Oracle files are external data, not model weights. They can be swapped without recompilation.

## Choosing between them

| Goal | Use | Caveat |
| --- | --- | --- |
| Better decode by warming experts | Oracle | Needs compatible CPU/features and oracle files |
| Try to accept multiple tokens per verification | Speculative decoding | May not help on all workloads; adds complexity |
| Maximum simplicity | Neither | Baseline behavior |

Do not enable mutually incompatible speculative methods together.

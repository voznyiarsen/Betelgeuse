# Betelgeuse A/B/C fresh benchmark

## Primary result

Exactly **3 requests** per benchmark. **TTFT is not averaged**; all three requests are shown separately below. `Decode` and `Prefill` use arithmetic mean ± sample standard deviation. `TTFT` is server `timings.ttft_ms`; `Decode` is `timings.predicted_per_second`; `Prefill` is `timings.prompt_per_second`. `Time spent benchmarking` is total external wall time for requests 1→3 in the session (not model loading/startup), in seconds.

### TTFT — separate per request, never averaged

| Benchmark | Request 1 `1.md` TTFT ms | Request 2 `2.md` TTFT ms | Request 3 `3.md` TTFT ms |
|---|---:|---:|---:|
| **A** | 32927.500 | 2847.400 | 2767.400 |
| **B** | 24396.400 | 2853.700 | 2771.500 |
| **C** | 23412.400 | 4253.300 | 2755.100 |

| Benchmark | Oracle | Conversation cache | Decode tok/s | Prefill tok/s | Time spent benchmarking s |
|---|---|---|---:|---:|---:|
| **A** | enabled | 4096 MiB | 36.722 ± 2.996 | 615.961 ± 422.613 | 95.545 |
| **B** | disabled | 4096 MiB | 34.150 ± 2.896 | 638.342 ± 380.962 | 91.051 |
| **C** | enabled | disabled (`cache-ram=0`) | 37.850 ± 3.205 | 696.594 ± 422.218 | 89.518 |

### Exact configuration differences

- **A:** `INK2_ORACLE=1`, `cache-ram=4096`, conversation cache enabled.
- **B:** `INK2_ORACLE=0`, `cache-ram=4096`, conversation cache enabled.
- **C:** `INK2_ORACLE=1`, `cache-ram=0`, conversation cache disabled.
- All retain `cache_prompt=true`; conversation cache is controlled separately by `cache-ram`.

## Aggregate timing and cache accounting

| Benchmark | Sum external request wall (s) | Startup excluded (s) | Mean request wall (ms) | Sum `prompt_n` | Sum `cache_n` | Sum `predicted_n` | Effective prefill (tok/s, total) | Effective decode (tok/s, total) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 95.540 | 1.257 | 31846.713 | 6129 | 5666 | 384 | 331.799 | 36.852 |
| B | 91.042 | 1.003 | 30347.190 | 6129 | 5666 | 384 | 445.778 | 34.261 |
| C | 89.513 | 1.253 | 29837.559 | 7794 | 4087 | 384 | 553.394 | 37.956 |

`Prefill` in the primary table is the arithmetic mean of per-request `prompt_per_second`; `prompt_n` counts newly processed tokens, while `cache_n` is reported separately. “Effective prefill, total” is `sum(prompt_n) / sum(prompt_ms)`. A/B and C therefore process different numbers of tokens and should not be compared by raw prefill alone.

## Methodology / reproducibility

- Source command: `python3 /home/user/work/betelgeuse-abc-benchmark.py`.
- Base preset: `/home/user/work/models.ini`, SHA-256 `9bb6fec5a605ba96b9d37e45b686e473f26bfb0c6679619a24609eb24fe5eb07`.
- Base sections preserved: `[*]` plus `[Inkling-2-Mini-Uncensored-131k]`; generated per-run presets only change the Inkling `cache-ram`.
- Router mode: `fresh router process per benchmark; model preloaded; same conversation; prompts 1,2,3; no warmup; TTFT separate per request; arithmetic mean for Decode/Prefill; external total wall time`.
- Fresh `bel-server` process per benchmark; `/models/load` called before timer; model loading and startup excluded; no warmup request; no cache carried between benchmarks.
- Same conversation; order **prompts 1.md → 2.md → 3.md**; model `Inkling-2-Mini-Uncensored-131k`; 3 requests total per benchmark.
- Actual generated output is appended as the assistant message (`content`, plus `reasoning_content` when present) before the next user prompt.
- Request controls: `stream=false`, `max_tokens=128`, `ignore_eos=true`, `temperature=0`, `seed=12345`, `top_p=1`, `top_k=0`, `min_p=0`, `presence_penalty=0`, `frequency_penalty=0`, `repeat_penalty=1`, `cache_prompt=true`.
- Fixed engine settings from base/local startup: 5 threads, `INK2_ORACLE_TAU=0.22`, Oracle INT8 files, `--kv-unified`, `--reasoning-preserve`, `--models-max 1`, `--models-autoload`; no DSpark/ngram-mod override added.
- `time.perf_counter()` for external timing; server timings reported separately. No averaging of ratios across requests except clearly labeled total-token totals.

### Prompt hashes

- `benchmark-prompts/1.md`: `62171957b873e0ebd3952aef17a845a40e6687cf42a10059652794c64e095354`
- `benchmark-prompts/2.md`: `a18cc1526bb3aca7d3668ee72079d67c174714acc385b9b0d133a9d0850c1b70`
- `benchmark-prompts/3.md`: `d529ddc9a0592ab9c89dab12ccd45896a01c686605965019064fb631501c7020`

## Per-request raw timing data

| Cfg | Req | Prompt | TTFT ms | Decode tok/s | Prefill tok/s | `prompt_n` | `cache_n` | `prompt_ms` | `predicted_ms` | `predicted_n` | External wall ms | Output SHA-256 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | 1 | 1.md | 32927.500 | 34.389385 | 127.991597 | 1706 | 0 | 13329.000 | 3693.000 | 128 | 83054.853 | `3572b666946e341392b557daff6f71240632100cf23e7d0b42da150d15e2510c` |
| A | 2 | 2.md | 2847.400 | 40.101042 | 863.932541 | 2254 | 1706 | 2609.000 | 3167.000 | 128 | 6111.235 | `713f8c3cae56ef5a1bf81d4b16c9429a3cff0493bb2d51e1598e8a70c39bccb7` |
| A | 3 | 3.md | 2767.400 | 35.674157 | 855.958958 | 2169 | 3960 | 2534.000 | 3560.000 | 128 | 6374.051 | `23872b92d284bb9e821f3b68e839e4f66de8467cd8715a25c81b425c0d11eae5` |
| B | 1 | 1.md | 24396.400 | 32.799587 | 198.464402 | 1706 | 0 | 8596.000 | 3872.000 | 128 | 77935.995 | `3572b666946e341392b557daff6f71240632100cf23e7d0b42da150d15e2510c` |
| B | 2 | 2.md | 2853.700 | 37.474181 | 861.950287 | 2254 | 1706 | 2615.000 | 3389.000 | 128 | 6341.017 | `713f8c3cae56ef5a1bf81d4b16c9429a3cff0493bb2d51e1598e8a70c39bccb7` |
| B | 3 | 3.md | 2771.500 | 32.176336 | 854.609929 | 2169 | 3960 | 2538.000 | 3947.000 | 128 | 6764.557 | `23872b92d284bb9e821f3b68e839e4f66de8467cd8715a25c81b425c0d11eae5` |
| C | 1 | 1.md | 23412.400 | 34.148965 | 221.558442 | 1706 | 0 | 7700.000 | 3719.000 | 128 | 75980.623 | `3572b666946e341392b557daff6f71240632100cf23e7d0b42da150d15e2510c` |
| C | 2 | 2.md | 4253.300 | 39.650328 | 1029.106029 | 3960 | 0 | 3848.000 | 3203.000 | 128 | 7546.092 | `91279795bfa65f546bceaedb7c14d73cd12bc07bf46fe9c78023670e5950764c` |
| C | 3 | 3.md | 2755.100 | 39.749609 | 839.116719 | 2128 | 4087 | 2536.000 | 3195.000 | 128 | 5985.963 | `5d7ab5959c1fc9466a8a68dcb722ee032bee5a520116bc6555c67d69c1558c92` |

## Output-integrity observation

Output SHA-256 is over canonical `content`, `reasoning_content`, and `finish_reason`. `predicted_n=128` for every request.

- **A**: `3572b666946e341392b557daff6f71240632100cf23e7d0b42da150d15e2510c`, `713f8c3cae56ef5a1bf81d4b16c9429a3cff0493bb2d51e1598e8a70c39bccb7`, `23872b92d284bb9e821f3b68e839e4f66de8467cd8715a25c81b425c0d11eae5`
- **B**: `3572b666946e341392b557daff6f71240632100cf23e7d0b42da150d15e2510c`, `713f8c3cae56ef5a1bf81d4b16c9429a3cff0493bb2d51e1598e8a70c39bccb7`, `23872b92d284bb9e821f3b68e839e4f66de8467cd8715a25c81b425c0d11eae5`
- **C**: `3572b666946e341392b557daff6f71240632100cf23e7d0b42da150d15e2510c`, `91279795bfa65f546bceaedb7c14d73cd12bc07bf46fe9c78023670e5950764c`, `5d7ab5959c1fc9466a8a68dcb722ee032bee5a520116bc6555c67d69c1558c92`

- Request 1 output hash is identical across A/B/C.
- A and B produce identical output hash sequences.
- **C is not output-identical to A:** request 1 matches, but requests 2 and 3 differ in this constructed session. Thus these latency numbers are not proof of output equivalence for C. Conversation-cache output preservation should not be inferred solely from `cache-ram=0`.
- C also has different cache accounting and can re-prefill more tokens.

## Raw data

- Raw JSON: `/home/user/work/betelgeuse-abc-benchmark.json`
- Server logs: `/mnt/scratch/junk/betelgeuse-bench-{A,B,C}-server.log`
- Generated presets: `/mnt/scratch/junk/betelgeuse-bench-{A,B,C}.ini`

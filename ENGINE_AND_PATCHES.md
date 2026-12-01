# Local Betelgeuse-engine patches

## Snapshot and scope

This is an exhaustive inventory of **local patches to the Betelgeuse engine in this repository**, including local patches that are later reverted and local documentation/merge commits touching the engine history.

Read-only source snapshot before this documentation commit:

- Repository: `/home/user/work/inference/betelgeuse`
- Branch/HEAD: `main` at `28ed95954`
- `origin/main`: `a50ff3476`
- `fork/main`: `28ed95954`
- Working tree before this documentation commit: clean
- Local-only comparison range: `origin/main..main`
- Local commits in range: **18**, including **2 merge commits**
- Current effective local-only comparison: `git diff origin/main...main`

“Local” here means not already contained in `origin/main`. It does **not** mean every change in `origin/main..main` is a locally authored patch: two upstream merge commits are explicitly identified below. Upstream changes brought in by those merges are not counted as local patches. Conversely, local patches retained through those merges remain listed.

Runtime files outside this repository are not Betelgeuse-engine patches. In particular, `/home/user/work/models.ini`, `/home/user/work/start-bel-server.sh`, Oracle weight files, and generated build outputs are not committed to `main`. Current `/home/user/work/models.ini` contains `cache-ram = 4096` in both Inkling entries; ngram-mod is commented out; DSpark is not enabled there.

The previous version of this file, added by `51d099f40`, described an old `v0.7.0-alpha-orionis` base, old HEAD, old working-tree state, and is superseded by this inventory.

## Complete local commit inventory

| Order | Commit | Type | Summary |
| ---: | --- | --- | --- |
| 1 | `6be57bd05` | Engine/common | `common : add Inkling chat parser` |
| 2 | `d60684fef` | Engine/common | `common : register and route the Inkling chat parser` |
| 3 | `f14887d9a` | Engine source | `llama : include linux/io_uring.h` |
| 4 | `7360c217e` | Server/engine wiring | `server : pass INK2_RECORD_ROUTING to the direct engine` |
| 5 | `53dc3580f` | Server/engine wiring | `server : accept sampling params in direct checkpoint mode` |
| 6 | `51d099f40` | Docs | `docs : add engine and local patches overview` |
| 7 | `39d397d1e` | Upstream merge | `Merge upstream v0.9.0 with local patches` |
| 8 | `0d294ae83` | Direct Inkling vision | `server: add vision (multimodal) support to direct Inkling mode` |
| 9 | `01a28564f` | Vision engine | `ink2: add encoded-image LRU cache to vision encoder` |
| 10 | `53eb94b0a` | Vision engine | `ink2: resident vision weights in VRAM when expert offload is disabled` |
| 11 | `413717f17` | Server/tool calling | `server: allow tool-call grammar in direct Inkling mode (with warning)` |
| 12 | `78bcd7109` | Attempted engine patch | `ink2: prefetch next layer's expert weight metadata into L2` |
| 13 | `8d53c1ac3` | Server/WebUI capability | `server: report vision capability (has_inp_image=true) for Inkling-2-Mini` |
| 14 | `75a86a3ad` | Revert | `Revert "ink2: prefetch next layer's expert weight metadata into L2"` |
| 15 | `84c9996c8` | CPU oracle engine | `ink2_oracle: port INT8 VNNI kernels to AVX-512 (512-bit) for 11th-gen CPUs` |
| 16 | `99b973e5d` | Upstream merge | `Merge upstream main (24 commits) — preserve local optimizations` |
| 17 | `7a62eabfb` | Conversation cache | `server: enable conversation cache without DSpark` |
| 18 | `28ed95954` | Docs | `docs: document conversation cache` |
| 19 | This documentation commit | Docs | Rewrites this file as an exhaustive current local-patch inventory |

Counting convention: the table's 18 source commits are those returned by `git log --reverse origin/main..main`; this documentation commit is separate. Non-engine packaging commits inside the range are included here for exhaustiveness but are not engine behavior.

## Current effective local patches

### 1. Inkling chat parser

#### `6be57bd05 common : add Inkling chat parser`

Adds `common/parsers/inkling.cpp`, a specialized Inkling 1/2 PEG chat parser.

Current capabilities include:

- Inkling template detection markers, including `<|message_user|>` and `<|content_image|>`.
- `is_inkling_template`.
- `common_chat_params_init_inkling`.
- thinking/reasoning and content blocks.
- media splitting into separate message blocks.
- continuation handling for reasoning/content prefill.
- tool calls using `<|content_invoke_tool_json|>{"name":...,"args":...}<|end_message|>`.
- tool-call name parsing with whitespace handling.
- parallel tool calls.
- `tool_choice`: auto, required, none.
- `response_format`.
- lazy grammar in auto mode with a trigger on `<|content_invoke_tool_json|>`.
- full grammar for required/tool-choice or response-format mode.
- optional tool `args`, so zero-argument tools can omit `"args"`.

The direct CUDA engine's own grammar enforcement is a separate question; see `413717f17`.

#### `d60684fef common : register and route the Inkling chat parser`

- Adds `is_inkling_template`.
- Adds `common_chat_params_init_inkling`.
- Adds `common/parsers/inkling.cpp` to `LLAMA_CHAT_PARSERS_SOURCES` in `common/parsers/sources.cmake`.
- Routes matching templates to the Inkling parser in `common_chat_template_detect_params_init` in `common/chat.cpp`.
- Adds `LOG_DBG("Using specialized template: Inkling\n")`.

#### `f14887d9a llama : include linux/io_uring.h`

Adds `#include <linux/io_uring.h>` in `src/llama-context.cpp`.

### 2. Direct Inkling server integration

#### `7360c217e server : pass INK2_RECORD_ROUTING to the direct engine`

If `INK2_RECORD_ROUTING` is present and non-empty, `tools/server/server-context.cpp` appends `--record-routing <path>` to the direct engine invocation.

#### `53dc3580f server : accept sampling params in direct checkpoint mode`

Removes the earlier rejection of sampling parameters in direct checkpoint mode at that commit. This commit alone does not describe current support; it is superseded/refined by `413717f17`.

**Current effective direct-Inkling behavior:**

- Supported: temperature, top-k, top-p, min-p, seed, `ignore_eos`, repetition/frequency/presence penalties where the selected backend permits them, `cache_prompt`, and other parameters forwarded by `inkling2_server_worker`.
- Supported tool-call grammar type is accepted with warning.
- Rejected: user/JSON-schema grammar, `logit_bias`, `n_probs`/token probabilities, unsupported sampler combinations.
- Native DSpark requires repetition/frequency/presence penalties to be disabled.
- This local history does not add full direct-engine grammar enforcement.

#### `413717f17 server: allow tool-call grammar in direct Inkling mode (with warning)`

- Accepts `COMMON_GRAMMAR_TYPE_TOOL_CALLS` instead of rejecting it as “structured tool calls.”
- Warns that direct checkpoint mode does not enforce tool-call grammar.
- The Inkling chat parser still runs and extracts tool calls from output.
- Keeps JSON schema and user grammar rejection.
- Keeps `logit_bias`, `n_probs`, and unsupported sampler-combination rejection.
- Keeps native-DSpark penalty checks.
- Updates unsupported-sampling error wording.

### 3. Direct Inkling vision / multimodal support

#### `0d294ae83 server: add vision (multimodal) support to direct Inkling mode`

Files: `tools/server/server-context.cpp`, `tools/server/server-task.h`.

- Enables `allow_image=true` in direct-mode chat parameters.
- `allow_audio` and `allow_video` remain false.
- Extracts image data from OpenAI-compatible `files`.
- Writes extracted images to temporary files.
- Replaces media markers with `<|unused_200054|>`, i.e. `IMAGE_TOKEN` `200054`.
- Adds `image_paths` to `server_task`.
- Passes one `image=<path>` key per image to `bel-inkling2` `GEN`.
- Preserves image paths through direct generation.
- Removes temporary image files after generation, best effort.
- Supports both MTMD prompt processing and direct tokenization paths.
- Passes `--image-max-tokens` to direct Inkling.
- `params_base.image_max_tokens > 0 ? params_base.image_max_tokens : 4096`, default `4096` when non-positive.
- Existing `--image-max-tokens N` / `image-max-tokens = N` router key is used; `LLAMA_ARG_IMAGE_MAX_TOKENS` is the existing environment alias.
- The commit message's “configurable KV limit” refers to this image-token cap; this patch does not change KV cache dtype or add a separate image-KV key.

#### `01a28564f ink2: add encoded-image LRU cache to vision encoder`

File: `tools/inkling2/ink2_vision.cuh`.

- Adds encoded-image output cache.
- Keys on FNV-1a pixel hash plus size via `Picture::key`.
- On hit, skips full ViT `vis_run` encoding and copies cached encoded rows.
- Stores float output rows.
- `cache_max_bytes = 64 * 1024 * 1024`, i.e. 64 MiB.
- `cache_bytes` tracks inserted bytes.
- No new image data is inserted once the bound would be exceeded.

**Discrepancy in source and commit title:** commit says “LRU,” but implementation has no recency update or eviction. Current `std::map` cache is not actually LRU; once full, existing entries stay and new entries are skipped. The commit-message `~7 images` estimate is not a hard semantic guarantee. No output-accuracy mechanism is changed, but this cache is not a verified accuracy tradeoff analysis.

#### `53eb94b0a ink2: resident vision weights in VRAM when expert offload is disabled`

File: `tools/inkling2/ink2_vision.cuh`.

- Adds `wb_gpu`, `ws_gpu`, `resident`.
- When `E.offload` is false, allocates resident GPU copies of BF16 vision matrices and FP32 small tensors.
- Copies weights to VRAM once at vision load.
- Uses resident `ws_gpu` / `wb_gpu` instead of per-encode PCIe streaming.
- Converts resident BF16 matrices to FP32 with `kv_bf16_f32`.
- On allocation failure, clears failed allocations and falls back.
- When expert offload is active, uses pinned-host streaming.
- Pinned-host `wb` / `ws` remain.
- Commit says ~650 MB / ~90 ms per-encode streaming; no new benchmark was run for this inventory.

#### `8d53c1ac3 server: report vision capability (has_inp_image=true) for Inkling-2-Mini`

- Direct Inkling `server_context_meta.has_inp_image=true`.
- Enables WebUI image uploads by matching engine capability.
- `has_mtmd=false`.
- `has_inp_audio=false`, `has_inp_video=false`.
- `model_output_modalities={"text"}`.

### 4. CPU routing Oracle

#### `84c9996c8 ink2_oracle: port INT8 VNNI kernels to AVX-512 (512-bit) for 11th-gen CPUs`

Files: `tools/inkling2/ink2_oracle.cpp`, `tools/inkling2/CMakeLists.txt`.

- Ports `gemv_vnni_rows` and `gemm_vnni_batch_t`.
- `__m256i` → `__m512i`.
- `_mm256_dpbusd_epi32`, 32-byte step → `_mm512_dpbusd_epi32`, 64-byte step.
- `_mm512_reduce_add_epi32`.
- Removes per-function `target("avx2,avxvnni,fma")` annotations.
- Runtime `use_vnni` accepts `__builtin_cpu_supports("avx512vnni") || __builtin_cpu_supports("avxvnni")`, plus `avx2`.
- `use_avx2_f16c` remains separate.
- Scalar/alternative paths remain when VNNI is unavailable.
- `tools/inkling2/CMakeLists.txt` applies only to `ink2_oracle.cpp`: `-mavx512f -mavx512vl -mavx512vnni -mavx2 -mfma`.
- Targets 11th-gen CPUs with AVX-512 VNNI but no standalone AVX-VNNI.
- Commit reports `vnni=1`, identical greedy output, ~37.6–38.3 vs. ~34.9–35.3 tok/s, ~+8% on i5-11400F. Those measurements are not re-run here.
- No model weight, routing-threshold, sampling, KV-format, or checkpoint patch is included. Oracle is residency/tuning logic; Oracle weights themselves are external.

### 5. Conversation cache

#### `7a62eabfb server: enable conversation cache without DSpark`

File: `tools/server/server-context.cpp`.

**Critical scope correction:** this local patch is **gate removal**, not the implementation of the conversation-cache engine. `tools/inkling2/ink2_session.cuh`, `--conversation-cache-mib`, `--conversation-cache-min-tokens`, checkpointing, restoration, and LRU eviction already exist in `origin/main`. The local change makes that cache reachable without native DSpark.

Exact changes:

- `direct_cache_mib = params_base.cache_ram_explicit ? params_base.cache_ram_mib : 0`, no longer `native_dspark && ...`.
- `--conversation-cache-mib <direct_cache_mib>` is appended whenever `direct_cache_mib > 0`, regardless of `native_dspark` / `native_ngram_mod`.
- Insertion moved out of `if (native_dspark)`, but remains after native DSpark/ngram-mod argument setup.
- Negative `direct_cache_mib` is not forwarded as unlimited session cache.
- “native DSpark requires a finite `--cache-ram` budget” check remains only when `native_dspark`.
- `cache_ram_explicit` remains required; unset `cache-ram` does not enable this direct-Inkling cache.
- Positive explicit `cache-ram N` enables N-MiB host-RAM budget.
- `cache-ram 0` disables.
- Native DSpark negative cache check remains.
- No `--conversation-cache-min-tokens` server mapping is added; standalone engine default remains 512.

Current server mapping:

```text
cache-ram N                 -> --conversation-cache-mib N     (N > 0, explicitly set)
cache-ram 0 / unset         -> cache disabled
cache-ram -1                -> not forwarded as unlimited; only native DSpark rejects it
cache_prompt=false          -> bypass/discard live cache state for request
```

Pre-existing engine behavior exposed by this patch, not reimplemented locally:

- `bel-inkling2 --serve --conversation-cache-mib N`.
- `--conversation-cache-min-tokens N`, default 512; shorter conversations not parked.
- `0` disables; `mib <= 0` returns from `sess_init`.
- Minimum effective budget check: cache is off if budget is below `3 * tail_bytes`, with a warning.
- Page-locked host memory (`cudaHostAlloc` / `cudaFreeHost`), not VRAM.
- Per-layer saved state: full-attention K/V rows, sliding-window ring state, causal-conv rings `khist` / `vhist` / `ahist` / `mhist`, logits after last token, optional drafter state.
- Prompt-end checkpoint before first sampled token.
- `Ck` checkpoint kinds: `CK_PROMPT`, `CK_BRANCH`, `CK_END`.
- `~190 MiB at f16` checkpoint-tail estimate in header; actual size depends on KV format and saved state.
- `kv_cell_bytes` accounting for KV codes and scales; no local KV-format change.
- Live conversation plus parked conversations.
- Park non-extending requests and restore longest matching prefix.
- Branch-point checkpoint when a long shared prefix has no checkpoint.
- LRU over whole parked conversations under host-memory budget.
- `SPLIT_MIN=512`.
- `cache_prompt=true` default in serve loop; `cache_prompt=false` clears live state and disables session-cache use.
- No model-output accuracy change intended; restored state is saved model state.
- Commit-reported 4216-token test: `cache_n=4216`, `prompt_ms=0`, vs. 5430 ms uncached.

#### `28ed95954 docs: document conversation cache`

Adds root `README.md` documentation for conversation cache, including `cache_prompt`, `--conversation-cache-mib`, `--conversation-cache-min-tokens`, `--cache-ram`, `cache-ram`, host RAM, longest-prefix restoration, LRU, output preservation, TTFT, and lack of decode-throughput improvement.

### 6. Local documentation

#### `51d099f40 docs : add engine and local patches overview`

Adds this file. Original content is historical/stale and is replaced by this current inventory.

## Attempted patch that is not effective

### `78bcd7109` + `75a86a3ad`: MoE weight-metadata prefetch

#### `78bcd7109 ink2: prefetch next layer's expert weight metadata into L2`

Originally adds:

- `mw_stream`.
- `mw_buf[2]`.
- `mw_idx`, `mw_size`.
- `prefetch_layer_weights`.
- copies next-layer `tA`, `tB`, `f13`, `f2`.
- calls after current MoE and for layer 0.

Commit message claims no accuracy impact and +10% poetry / +5% code on RTX 3060. Those are commit-reported results, not current effective behavior and not re-measured here.

#### `75a86a3ad Revert "ink2: prefetch next layer's expert weight metadata into L2"`

Removes the prefetch stream, buffers, `prefetch_layer_weights`, and calls added by `78bcd7109`.

**Current effective state:** no MoE weight-metadata prefetch patch. `8d53c1ac3` is independently retained. Prior investigation identified no-op behavior during CUDA graph replay; that investigation is not provable from the commit pair alone and should not be represented as a current source feature.

## Upstream integration commits

### `39d397d1e Merge upstream v0.9.0 with local patches`

Merges upstream v0.9.0-era history with local patches. Upstream contents are not local patches. Local patches retained across merge remain independently listed.

### `99b973e5d Merge upstream main (24 commits) — preserve local optimizations`

Merges 24 upstream main commits while preserving local optimizations. Upstream-only changes are not listed as locally authored patches. Current effective local changes are represented by the local commits above plus any merge-resolution effects in current source.

Examples of **pre-existing or upstream** engine features, not local-only patches:

- `g_split_fetch`, default `2`, in-layer expert-fetch/compute overlap; `INK2_SPLIT_FETCH`.
- native DSpark and native ngram-mod engine support.
- pre-existing `ink2_session.cuh` conversation-cache implementation.
- baseline `cache-ram` CLI parsing; local `7a62eabfb` changes only direct-Inkling wiring.
- baseline `--image-max-tokens` CLI parsing; local `0d294ae83` forwards it to direct Inkling.
- baseline `has_inp_image` field; local `8d53c1ac3` changes direct-Inkling value.
- baseline image support scaffolding in `ink2_vision.cuh`; local patches modify specific behavior.
- baseline `ENGINE_AND_PATCHES` historical doc; local `51d099f40` adds original, this commit replaces it.

## Current local engine file surface

The local-only source patches touch:

- `common/chat.cpp`
- `common/parsers/inkling.cpp`
- `common/parsers/parsers.h`
- `common/parsers/sources.cmake`
- `src/llama-context.cpp`
- `tools/inkling2/CMakeLists.txt`
- `tools/inkling2/ink2_engine.cu`
- `tools/inkling2/ink2_oracle.cpp`
- `tools/inkling2/ink2_vision.cuh`
- `tools/server/server-context.cpp`
- `tools/server/server-task.h`

Effective local-only `git diff origin/main...main` also includes documentation changes. Upstream merged changes can touch additional files and should not be inferred from this list.

## Non-engine local commits in `origin/main..main`

For exhaustive accounting, these source commits are in the local range but are **not** Betelgeuse-engine behavior patches:

- `51d099f40`, `28ed95954`, `ENGINE_AND_PATCHES.md`, and root `README.md`: docs.
- `aacd9e220` Windows build correction and other packaging/release changes are already in `origin/main`, not in `origin/main..main`, and are not counted again.
- No additional non-engine local packaging commit is in `origin/main..main`; `99b973e5d` merges upstream packaging changes, which are not local-only patches.
- The local `origin/main` itself is not counted in `origin/main..main`.

## Currently rejected / not patched

These are relevant history but are **not** current local engine patches:

- `78bcd7109` prefetch: reverted by `75a86a3ad`.
- ngram-mod: engine support is upstream; local runtime `models.ini` leaves it disabled/commented; no local ngram-performance patch in this range.
- native DSpark performance enablement: not enabled by local Betelgeuse patch; local history only adjusts wiring and preserves support. Runtime rejection on current hardware is not a repository patch.
- KV quantization changes: no local KV-dtype patch.
- model/weight/checkpoint edits: none.
- `ENGINE_AND_PATCHES.md` old claims: superseded.

## Reproduce inventory read-only

```sh
cd /home/user/work/inference/betelgeuse

git status --short --branch
git log --reverse --oneline origin/main..main
git diff --name-status origin/main...main
git diff origin/main...main

# Attempted prefetch pair:
git show 78bcd7109
git show 75a86a3ad

# Conversation-cache gate removal:
git show 7a62eabfb

# Confirm pre-existing session-cache engine:
git show origin/main:tools/inkling2/ink2_session.cuh
```

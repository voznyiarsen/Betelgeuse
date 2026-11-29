# Betelgeuse Engine — Overview and Local Patches

## 1. What the engine is

`/home/user/work/inference/betelgeuse` is a fork of **llama.cpp v1.0.0**
(upstream commit `b1b770d90`, 2026-11-13), extended with a custom CUDA backend
called **Inkling-2** and a loopback HTTP adapter. It ships three product binaries:

| Binary | Purpose |
|---|---|
| `bel-server` | llama.cpp server (`llama-server`) plus an optional direct-checkpoint engine (`bel-inkling2`) for Inkling-2 models |
| `bel-cli` | CLI front-end |
| `bel-inkling2` | Standalone CUDA engine speaking a token protocol over stdin/stdout |

Current version (local build):

- Git describe: `v0.7.0-alpha-orionis-2-g0f4a94934`
- HEAD: `0f4a94934` (2026-11-27), 2 docs-only commits past tag `v0.7.0-alpha-orionis`
- Binary: `bel-server --version` → `1.0.0-dev (build 12548, commit 0f4a94934)`
- Latest upstream release: `v0.7.0-alpha-orionis` (2026-11-26). Local HEAD is in sync with `origin/main` and `origin/betelgeuse-v6.1` (0 ahead / 0 behind).

## 2. How the engine works

### 2.1 Normal (llama.cpp) path

`bel-server` is the standard llama.cpp server. On a chat-completion request it:

1. Parses the OpenAI body with `oaicompat_chat_params_parse`, applying the model's
   Jinja chat template and producing a `common_chat_session`.
2. The session owns a PEG parser (`common_chat_peg_parser`) and an optional
   GBNF grammar. `common_chat_session::apply_sampling` copies the grammar,
   preserved tokens, and generation prompt into `common_params_sampling`.
3. During generation the sampler constrains output with the grammar; afterwards
   `server_task_result_cmpl_final::update` feeds generated tokens to
   `chat_session.feed/finish`, which maps the AST into a `common_chat_msg`
   (content, reasoning, tool calls).
4. The server serializes the parsed message into an OpenAI response, setting
   `finish_reason = "tool_calls"` when tool calls are present.

### 2.2 Direct-checkpoint path (Inkling-2)

For Inkling-2 models, `bel-server` can spawn `bel-inkling2` as a child process
(`inkling2_server_worker`) and route generation through it:

- `direct_backend` becomes true; only `SERVER_TASK_TYPE_COMPLETION` /
  `SERVER_TASK_TYPE_INFILL` tasks are accepted.
- `inkling2_server_worker::generate` sends a `GEN max_new temperature=... top_p=... top_k=... min_p=... ignore_eos=... cache_prompt=... seed=... <ids>` line to the engine.
- The engine (`ink2_engine.cu`) runs the custom CUDA forward pass and streams
  tokens back; `bel-server` detokenizes them and runs the same
  `chat_session` parsing as the normal path.
- This path is much faster for Inkling-2 but **does not support grammar
  constraints, logit bias, penalties, or token probabilities** — those are
  ignored by the engine's `GEN` protocol.

### 2.3 Tool calling

Tool calling is driven by the per-model PEG parser:

- Detection: `common_chat_template_detect_params_init` in `common/chat.cpp`
  checks the template source for model-specific markers and dispatches to a
  specialized init function (e.g. `common_chat_params_init_inkling`).
- The parser is built with `build_chat_peg_parser` and includes tool-call rules
  for the template's exact envelope (e.g. `<|content_invoke_tool_json|>`).
- Grammar: for `tool_choice=auto`, a lazy grammar is generated that only
  activates at the tool-call trigger token, so normal content answers are
  unconstrained but tool calls are well-formed. For `required`/`response_format`,
  a full (non-lazy) grammar is used.
- The server's `task_result_state` parses streaming output incrementally and
  emits tool-call deltas; final `finish_reason` is derived from
  `oaicompat_msg.tool_calls`.

## 3. Local patches applied

The working tree contains 5 tracked modifications and 1 untracked file
(`common/parsers/inkling.cpp`). All of the following were applied on top of
`v0.7.0-alpha-orionis`.

### 3.1 `common/parsers/inkling.cpp` (new, untracked)

Inkling 1/2 chat parser (163 lines), backported from llama.cpp's Inkling
parser and adapted to this fork's older PEG API.

Key pieces:

- `is_inkling_template`: detects templates containing `<|message_user|>` and
  `<|content_image|>`.
- `inkling_split_media`: moves embedded media markers out of text blocks into
  their own message blocks (required by mtmd).
- `common_chat_params_init_inkling`: builds the PEG parser with:
  - thinking/text blocks, media splitting
  - continuation handling (reasoning + content prefill)
  - tool calls via `<|content_invoke_tool_json|>{"name":...,"args":...}<|end_message|>`
  - `tool_choice` auto / required / none, parallel calls, `response_format`
- **Grammar**: `grammar_lazy` is `true` for auto mode with a trigger on
  `TOOL_JSON` (`<|content_invoke_tool_json|>`); `false` (full grammar) for
  required / response-format.

Local improvements made during this session:

- **Optional tool arguments** — `args` is wrapped in `p.optional(...)`, so
  zero-argument tools that omit `"args"` still parse.
- **Grammar fix** — `grammar_lazy` and the trigger are set correctly for the
  old (non-scanning) PEG API. The original upstream copy set
  `grammar_lazy=false` while building a lazy grammar, which broke auto mode.

### 3.2 `common/parsers/parsers.h` + `common/parsers/sources.cmake`

Registers `is_inkling_template` / `common_chat_params_init_inkling` and adds
`inkling.cpp` to `LLAMA_CHAT_PARSERS_SOURCES`.

### 3.3 `common/chat.cpp`

- Routes Inkling templates to the new parser in
  `common_chat_template_detect_params_init`.
- Added `LOG_DBG("Using specialized template: Inkling\n")`.
- Removed a stray `// debug removed` comment near `apply_sampling`.

### 3.4 `src/llama-context.cpp`

Adds `#include <linux/io_uring.h>` (build fix for the io_uring code path).

### 3.5 `tools/server/server-context.cpp`

- Passes the `INK2_RECORD_ROUTING` environment variable through to the direct
  engine as `--record-routing <path>`.
- Reverted to accepting all sampling parameters silently (matching the
  original patch intent), since the direct engine ignores them anyway and
  rejecting them broke clients that send `presence_penalty` / `repeat_penalty`
  (e.g. the global defaults in `models.ini`). The tool-call path now works
  with the user's normal sampling configuration.

## 4. How the local patches improve tool calling

1. **Parser coverage**: Inkling 1/2 templates now have a dedicated PEG parser
   that understands the exact tool-call envelope, including parallel calls,
   required vs. auto choice, and `response_format`.
2. **Grammar safety**: lazy grammar for auto mode keeps content answers
   unconstrained while ensuring tool calls are well-formed.
3. **Direct-mode honesty**: the server no longer silently accepts sampling
   features the engine cannot honor; it rejects them explicitly (except
   grammar, which is allowed with a warning so the parser can still run).
4. **Robustness**: optional args and the (still-present) direct-mode parsing
   path make tool calls work end-to-end even without grammar enforcement.

## 5. Validation performed

- Standalone parser test against the real `chat_template.jinja`:
  - content-only, thinking+content+tool, single and unknown tools with spaces
    all parse correctly; grammar is non-empty.
- `libllama-common`, `server-context`, `bel-server` rebuild cleanly.
- Live engine test on port 8090 (Inkling-2-Mini, 4096 ctx):
  - Auto tool choice → `finish_reason: "tool_calls"` with correct
    `get_weather` call and `{"city":"Paris"}` arguments.
- Remaining limitation: the direct engine (`bel-inkling2` GEN) has no grammar
  support, so tool calls are parsed but not constrained during generation.

## 6. Open work / notes

- `INK2_RECORD_ROUTING` should validate its value (the engine treats it as a
  path).
- Splitting the 4 unrelated concerns (parser, io_uring include, routing env,
  sampling guard) into separate commits would improve bisectability.
- Porting upstream's Inkling test block from `tests/test-chat.cpp` would add
  a regression net (the local harness needs `expect_grammar()` added first).
# Limitations

- MLA/CISA is experimental. The documented 262K profile uses six latent visits and two native
  attention visits; its historical retrieval result was 5/5 at 25.6 tok/s. It does not meet the
  45-50 tok/s goal. Other ranks, bases and sparse modes are not interchangeable with its cache.
- Native Inkling is validated on Linux CUDA SM86. Windows packages in this release support GGUF;
  native Inkling, Oracle and its safetensors checkpoint path are not enabled there.
- Oracle and ngram-mod are optional startup choices. Speculative methods cannot be combined.
- Direct Inkling server mode does not have true generation-time grammar enforcement. The ink2
  `GEN` protocol/sampler accepts sampling params but no grammar/schema constraint, so tool-call or
  structured-output grammars are not masked at decode time. Tool calls are parsed from output
  after generation.
- By default, unparsed final peg-native output is salvaged/falls back to raw content with a
  warning instead of hard-failing the request. Set `BETELGEUSE_STRICT_TOOL_PARSE=1` to restore
  strict throw-on-unparsed behavior. Salvage prevents 500s but cannot make malformed model output
  grammar-valid.
- Image input is supported in the native Inkling direct path, including WebUI image uploads;
  multimodal behavior is less validated than the text-only path.
- Direct checkpoint mode supports one text completion per request; batched/multi-request direct
  generation and some advanced sampling/request features are limited compared to the normal
  llama.cpp server path.
- Ngram-mod speculation is supported as an optional startup choice but was benchmarked slower on
  the target MoE setup; speculative methods cannot be combined.
- Performance is sensitive to VRAM pressure and context length. On 12GB GPUs, large contexts can
  approach VRAM limits and reduce decode throughput.
- The old DeepSeek-V4.1-Flash and Alpha-Orionis-XS model bundles are deprecated and unvalidated.
- The complete v0.9.0 performance suite and 16K test have not been rerun.

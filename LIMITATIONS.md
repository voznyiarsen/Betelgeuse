# Limitations

- MLA/CISA is experimental. The documented 262K profile uses six latent visits and two native
  attention visits; its historical retrieval result was 5/5 at 25.6 tok/s. It does not meet the
  45-50 tok/s goal. Other ranks, bases and sparse modes are not interchangeable with its cache.
- Native Inkling is validated on Linux CUDA SM86. Windows packages in this release support GGUF;
  native Inkling, Oracle and its safetensors checkpoint path are not enabled there.
- Oracle and ngram-mod are optional startup choices. Speculative methods cannot be combined.
- Direct Inkling server mode parses tool calls from output but does not enforce tool-call or
  structured-output grammar during sampling.
- Image input is supported in the native Inkling direct path, including WebUI image uploads;
  multimodal behavior is less validated than the text-only path.
- The old DeepSeek-V4.1-Flash and Alpha-Orionis-XS model bundles are deprecated and unvalidated.
- The complete v0.9.0 performance suite and 16K test have not been rerun.

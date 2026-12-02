<h1 align="center">Betelgeuse <sub><i>Alpha-Orionis</i></sub></h1>

![Betelgeuse: a deep-red block star with an amber core](assets/betelgeuse.svg)

> Native inference for Inkling 2 Mini and GGUF models, designed for consumer hardware.

Betelgeuse is a C++ inference engine based on llama.cpp. Its native Inkling engine runs the original
mixed NVFP4, MXFP8 and BF16 checkpoint without GGUF conversion or additional target-weight
quantisation. The engine preserves model routing and evaluates all routed experts.

## Configure, build, and run

Use the top-level `Makefile` to configure, build, and run the engine from source.

### Configure

```sh
make configure
```

### Build

```sh
make build
```

This configures CMake in `build/` (Release, CUDA SM86, Inkling engine enabled) and builds `bel-server`, `bel-cli`, and `llama-ink2`.

### Run

Start the server with a local Inkling-2-Mini checkpoint with 16k context:

```sh
./build/bin/bel-server -m /path/to/Inkling-2-Mini -c 16896 -t 5 --host 127.0.0.1 --port 8080 --no-webui
```

Run a CLI prompt:

```sh
./build/bin/bel-cli -m /path/to/Inkling-2-Mini -c 1536 -t 5 -p "Hello, my name is" -n 128 --no-display-prompt
```

For all Makefile targets and defaults, run `make help`.

### Windows

The v0.9.0 Windows CUDA packages are standard GGUF builds. Native Inkling safetensors execution is
not included in the Windows build. Install from PowerShell without administrator rights:

```powershell
Invoke-WebRequest https://github.com/Betelgeuse-AI/Betelgeuse/releases/download/v0.9.0/install.ps1 `
  -OutFile "$env:TEMP\betelgeuse-install.ps1"
powershell -ExecutionPolicy Bypass -File "$env:TEMP\betelgeuse-install.ps1"
```

The installer selects a compatible CUDA package automatically, or choose CUDA 12/13 with
`--backend cuda12` or `--backend cuda13`. The packages include required CUDA runtime DLLs; an NVIDIA
display driver is still required. See [installation](docs/installation.md) for overrides and
checksums.

For a GGUF model already on disk, start the packaged server from PowerShell:

```powershell
& "$env:LOCALAPPDATA\Programs\Betelgeuse\bin\bel-server.exe" `
  -m C:\Models\model.gguf -c 8192 --host 127.0.0.1 --port 8080
```

## Supported models and hardware

| Build | Model formats | Validation |
| --- | --- | --- |
| Linux x86-64, CUDA 13, SM86 | Native Inkling safetensors and GGUF | Native Inkling validated on RTX 3060 12 GB; GGUF build included |
| Windows x86-64, CUDA 12/13 | GGUF | Native MSVC/NVCC compile and package checks; runtime GPU validation depends on user hardware |

The primary native Inkling target is an **NVIDIA Ampere SM86 GPU, 16 GB system RAM, and an AVX2 CPU**.
The CPU routing oracle has the best performance with **AVX-VNNI or AVX-512 VNNI**.
The adapted oracle uses 512-bit `_mm512_dpbusd_epi32` kernels when `avx512vnni` is available, while retaining AVX-VNNI selection and disabling VNNI when unsupported.
Windows support in this release is for GGUF; the native Inkling engine and oracle are Linux-only.

## Performance

### Hardware setup
- **Platform:** Linux x86-64.
- **GPU:** NVIDIA RTX 3060 12 GB, NVIDIA Ampere SM86.
- **CPU:** Intel Core i5-11400F.
- **Memory:** 16 GB single-channel DDR4-2933.

### Configuration
- **Engine threads:** 5 CPU threads.
- **Model:** [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- **Context length:** 131,072.
- **Decoding:** greedy, non-speculative; DSpark and ngram-mod off.
- **Vision:** Disabled.
- **Oracle:** `INK2_ORACLE=1`, `INK2_ORACLE_TAU=0.22`.
- **Prefill:** 4,096-token chunk, `--tc 1`.

### Benchmark methodology
- **Session:** single-session, multi-turn; 3 prompts per benchmark from `benchmark-prompts/` (`1.md` → `2.md` → `3.md`).
- **Runs:** 3 requests per benchmark session.
- **Decode / Prefill:** arithmetic mean ± sample SD (`n=3`).
- **Decode Source:** `predicted_per_second`.
- **Prefill Source:** `prompt_per_second`.
- **TTFT source:** `timings.ttft_ms`.

### Results

#### TTFT

| Benchmark | Conversation cache | Request 1 `1.md` TTFT (ms) | Request 2 `2.md` TTFT (ms) | Request 3 `3.md` TTFT (ms) |
| --------- | ------------------ | -------------------------: | -------------------------: | -------------------------: |
| **A**     | Enabled            |                  32927.500 |                   2847.400 |                   2767.400 |
| **B**     | Enabled            |                  24396.400 |                   2853.700 |                   2771.500 |
| **C**     | Disabled           |                  23412.400 |                   4253.300 |                   2755.100 |

#### Throughput and total time

| Benchmark | Oracle   | Conversation cache        | Decode (tok/s) |   Prefill (tok/s) | Time spent benchmarking (s) |
| --------- | -------- | ------------------------- | -------------: | ----------------: | --------------------------: |
| **A**     | Enabled  | `cache-ram=4096`, enabled | 36.722 ± 2.996 | 615.961 ± 422.613 |                      95.545 |
| **B**     | Disabled | `cache-ram=4096`, enabled | 34.150 ± 2.896 | 638.342 ± 380.962 |                      91.051 |
| **C**     | Enabled  | `cache-ram=0`, disabled   | 37.850 ± 3.205 | 696.594 ± 422.218 |                      89.518 |

**IMPORTANT NOTE:** Actual decode/prefill speeds may be lower, these benchmarks were done in a controlled environment.

### Hardware setup from upstream Betelgeuse-AI/Betelgeuse

#### v0.8.0-0.9.0

- **Platform:** Linux x86-64.
- **GPU:** NVIDIA RTX 3060 12 GB, NVIDIA Ampere SM86.
- **CPU:** Intel Core i5-12400.
- **Memory:** 16 GB single-channel DDR4.

### Results from upstream Betelgeuse-AI/Betelgeuse

#### v0.8.0

| Workload                                  |  Oracle enabled | Oracle disabled |
| ----------------------------------------- | --------------: | --------------: |
| LRU cache with TTL                        |     48.30 tok/s |     43.35 tok/s |
| Directed cycle detection                  |     47.82 tok/s |     43.99 tok/s |
| Race-condition reasoning                  |     49.99 tok/s |     46.25 tok/s |
| Token-bucket rate limiter                 |     48.42 tok/s |     43.76 tok/s |
| Serializability reasoning                 |     48.43 tok/s |     44.14 tok/s |
| **Median**                                | **48.42 tok/s** |     43.99 tok/s |
| Mean                                      |     48.59 tok/s |     44.50 tok/s |
| Peak                                      | **49.99 tok/s** |     46.25 tok/s |
| Coherent 16K source review, 128 generated |     47.05 tok/s |     44.70 tok/s |

| Prompt/startup measurement                | Oracle enabled | Oracle disabled |
| ----------------------------------------- | -------------: | --------------: |
| Server ready                              |         36.4 s |          39.6 s |
| Cold uncached 16K prefill                 |    949.4 tok/s |     833.6 tok/s |
| Cold first request, including arena setup |         33.2 s |          32.9 s |
| Warm uncached 16K prefill                 |  1,244.8 tok/s |   1,246.9 tok/s |
| Peak process RSS                          |   13,086.7 MiB |    13,137.2 MiB |
| Peak GPU memory                           |     11,832 MiB |      11,832 MiB |

Full v0.8.0 results and output hashes are in the
[validation report](tools/inkling2/benchmarks/v0.8.0-release-validation/RESULTS.md).

### v0.9.0 spot check

| Configuration | Generation speed |
| --- | ---: |
| v0.8.0 Oracle | 48.42 tok/s |
| v0.9.0 Oracle | 49.11 tok/s |

Hardware: RTX 3060 12 GB. Build: Release, CUDA 13.3, SM86, FlashAttention, CUDA graphs and native
CPU tuning. The v0.9.0 result is one 512-token rate-limiter task. The complete benchmark suite and
16K test have not been rerun, so this spot check is not a full performance regression analysis.

## GUI and terminal monitor

Start `bel-server` and open `/betelgeuse` on the same host. The `bel-monitor` program connects to a
running server and displays live telemetry without loading another model:

```sh
bel-monitor
```

On a default Windows install:

```powershell
& "$env:LOCALAPPDATA\Programs\Betelgeuse\bin\bel-monitor.exe"
```

### Interface preview

<p align="center"><img src="assets/betelgeuse-dashboard-preview.png" alt="Betelgeuse web dashboard with decode, prefill, GPU, VRAM, host RAM and PCIe telemetry" width="1100"></p>

<p align="center"><img src="assets/betelgeuse-monitor-preview.png" alt="Betelgeuse terminal monitor with decode, prefill, GPU, VRAM, host RAM and PCIe telemetry" width="1100"></p>

<sub>These previews use illustrative demo telemetry from the supplied interface references. Their sample values are not benchmark results.</sub>

The monitor finds Betelgeuse servers started by the current user. Use `--url URL` only to select a
remote or otherwise undiscovered endpoint.

See [GUI and TUI](docs/gui-tui.md) for remote connections, API keys and controls.

## Documentation

- [Installation and model downloads](docs/installation.md)
- [MLA and sparse latent attention](docs/mla.md)
- [ngram-mod speculative decoding](docs/ngram-mod.md)
- [Oracle configuration and benchmarks](docs/oracle.md)
- [Dashboard and terminal monitor](docs/gui-tui.md)
- [Full engine guide and environment settings](docs/betelgeuse.md)

## Limitations

See [LIMITATIONS.md](LIMITATIONS.md).

## License

Betelgeuse and llama.cpp are distributed under the MIT License. See [LICENSE](LICENSE),
[AUTHORS](AUTHORS), and the third-party notices included with each release archive. The native
Inkling components retain the provenance and notices in `tools/inkling2/LICENSE.Strata` and
`tools/inkling2/CONTRIBUTING.md`.

## Star history

[![Star History Chart](https://api.star-history.com/svg?repos=voznyiarsen/Betelgeuse&type=Date)](https://star-history.com/#voznyiarsen/Betelgeuse&Date)
[![Star History Chart](https://api.star-history.com/svg?repos=Betelgeuse-AI/Betelgeuse&type=Date)](https://star-history.com/#Betelgeuse-AI/Betelgeuse&Date)

# NanoInfer

**Zero-dependency C++20 GPT-2 124M CPU inference engine with Q8_0 block quantization, a KV-INT8 cache, AVX2/OpenMP kernels, and a recorded-trace logit inspector.**

[![CI](https://github.com/DhruvKithany/NanoInfer/actions/workflows/ci.yml/badge.svg)](https://github.com/DhruvKithany/NanoInfer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Recorded Trace Inspector](https://dhruvkithany.github.io/NanoInfer/) - replays 11 recorded runs (logits, entropy, Top-5). It does not run the model in your browser.

![NanoInfer recorded-trace logit inspector showing the serif token stream with per-token entropy underlines, Top-5 probability spectrum, and stacked entropy and Top-1 signal charts](docs/assets/nanoinfer-preview.png)

## Highlights

- Real byte-level BPE tokenizer, 50,257 vocab, 100 percent token-ID match vs HuggingFace
- FP32 parity vs transformers: max logit diff `5.65e-04` (prose), 3/3 exact 20-token greedy rollouts
- Q8_0 weights `474.70 MiB` to `136.00 MiB`, KV cache `73,728` to `19,584 B/token` (`3.76x`)
- Decode `57.30 tok/s` with Q8_0 + KV-INT8, `4.52x` scalar FP32, `205.1 MiB` peak RSS (i9-12900H)
- Honest tradeoff: WikiText-2 sample PPL (`N=15`) rises `106.482` to `111.985` (+5.504). Measured, not hidden.

## Architecture

The runtime uses only the C++20 standard library, x86 AVX2/FMA intrinsics, optional OpenMP (with a `std::thread` fallback), and OS RSS APIs. Weights (`wte` tied with `lm_head`) and BPE tables export from HuggingFace into flat little-endian binaries.

```text
gpt2_fp32.bin (474.70 MiB) + gpt2_tokenizer.bin (50,257 BPE)
  -> GPT2Tokenizer::encode()
  -> prefill() [sequential KV-fill, last-token logits]
  -> KVCache [12][12][1024][64] (FP32 or KV-INT8, vectorized reads)
  -> decode_step() [zero-alloc, AVX2 FMA / Q8_0 + OpenMP]
  -> sample_logits_into() [zero-alloc, Temp/Top-K/Top-P/Min-P]
  -> stdout stream / trace.json
```

## Quickstart

### Prerequisites

- **CPU:** x86-64 with AVX2 and FMA for the fast paths. ARM CPUs are not supported by the AVX2 kernels.
- **C++ toolchain:** CMake 3.16+, a C++20 compiler (GCC, Clang, or MSVC), and OpenMP (optional; falls back to `std::thread`).
- **Python (export, verification, and benchmarks only):** Python 3.12+ with `numpy`, `torch`, and `transformers`. `datasets` is only needed for `benchmarks/eval_ppl.py`.
- **Disk & network:** ~500 MB free for exported FP32 weights, plus network access to HuggingFace on first export.

### Build and test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

To build a portable binary without `-march=native`:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DNANOINFER_MARCH_NATIVE=OFF
```

The compiled executable is `build/nanoinfer` on Linux and macOS, or `build/nanoinfer.exe` on Windows.

### Install Python tools and export weights

```bash
# Optional: CPU-only PyTorch wheel
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python scripts/export_gpt2.py
```

### Run

```bash
./build/nanoinfer \
  --model models/gpt2_fp32.bin \
  --tokenizer models/gpt2_tokenizer.bin \
  --prompt "The architecture of modern operating systems" \
  --max-tokens 16 --temp 0.0 --opt 2 --int8 --kv-int8
```

Expected output from one sample run on the same machine (timings vary between runs):

```text
The architecture of modern operating systems is a complex one. The most common architecture is the C language, which is

[NanoInfer] Prefill: 6 tok in 83.9 ms (71.5 tok/s) | Decode: 15 steps (16 gen tok) in 305.7 ms (49.1 tok/s) | Peak RSS: 205.2 MB
```

### Record traces and open the visualizer

```bash
# Export a single v2 trace (local, gitignored)
./build/nanoinfer \
  --model models/gpt2_fp32.bin --tokenizer models/gpt2_tokenizer.bin \
  --prompt "The architecture of modern operating systems" --max-tokens 32 \
  --temp 0.8 --top-k 40 --top-p 0.95 --seed 42 --opt 2 --int8 --kv-int8 \
  --machine "Intel Core i9-12900H (14C/20T, 15.7 GB RAM)" \
  --json-trace visualizer/trace_custom.json

# Or regenerate the full curated trace library (visualizer/traces/)
python scripts/record_traces.py
```

Open the hosted [Recorded Trace Inspector](https://dhruvkithany.github.io/NanoInfer/) or serve `visualizer/` locally and load your JSON file via the **Load JSON** button.

## Verification vs HuggingFace

Verified with `python tests/verify_hf.py` against `transformers.GPT2LMHeadModel` (`gpt2`, 124M) across three prompts (prose, historical, Python):

- **BPE Tokenizer:** 100% token-ID match (`50,257` vocab, `50,000` merges)
- **Max Absolute Logit Diff (FP32):** `5.65e-04` (prose), `5.42e-04` (historical), `5.34e-04` (Python)
- **Top-1 Token Agreement (FP32):** 3 / 3
- **20-Token Greedy Generation (FP32):** 3 / 3 exact text match
- **Q8_0 / Q8_0 + KV-INT8 vs FP32:** 3 / 3 Top-1 agreement (`cos_sim = 0.999993` to `0.999995`)

On Linux or macOS, `verify_hf.py`, `bench_opts.py`, and `eval_ppl.py` pick up `build/nanoinfer` automatically. Set `NANOINFER_EXE` to override the binary path.

## Benchmarks

Measured on **Intel Core i9-12900H (14C/20T, 15.7 GB RAM)** using `benchmarks/bench_opts.py` (exact 24-token sequential prefill plus 23-step greedy decode):

| Configuration | Prefill (tok/s) | Decode (tok/s) | Speedup vs Scalar | Peak RSS* |
| :--- | :---: | :---: | :---: | :---: |
| Scalar FP32 (`--opt 0`) | 17.63 | 12.69 | 1.00x | 561.2 MiB |
| AVX2 FMA FP32 (`--opt 1`) | 52.12 | 29.88 | 2.35x | 561.2 MiB |
| AVX2 + OpenMP FP32 (`--opt 2`) | 69.76 | 41.02 | 3.23x | 561.4 MiB |
| Q8_0 GEMM (`--int8`) | **106.64** | 52.64 | 4.15x | 222.6 MiB |
| Q8_0 + KV-INT8 (`--int8 --kv-int8`) | 94.65 | **57.30** | **4.52x** | **205.1 MiB** |

*\*Binary prints `bytes / (1024 * 1024)` labeled `MB`; values in this table are binary MiB.*

**Methodology and caveats:**

- **Exact decode timing:** token 0 is sampled from `prefill()` logits before starting the decode clock, so `decode_tok_s` matches exact `decode_step()` plus zero-alloc `sample_logits_into()` iterations (23 steps for 24 generated tokens).
- **Compiler & flags:** MinGW GCC 13.2.0, `-O3 -march=native -mavx2 -mfma -fopenmp`. Binaries built with `-march=native` are not portable across different CPU microarchitectures.
- **Thread cap:** OpenMP parallelism is capped at `min(hardware_concurrency, 8)`.
- **Variance:** numbers are single-run wall-clock measurements. Hybrid P/E-core scheduling, thermals, and background load on laptops can shift throughput significantly between runs.

## Memory and quantization fidelity

- **Model footprint:** `474.70 MiB` (FP32) to `136.00 MiB` (Q8_0: 32-element block INT8 weights plus FP32 scales, including tied `wte`). FP32 weights are freed immediately after quantization on Q8_0 runs, and INT8 buffers are skipped on FP32 runs.
- **KV cache footprint:** `73,728 B/token` (FP32) to `19,584 B/token` (KV-INT8, `3.76x` smaller, AVX2 vectorized dequant on read).
- **WikiText-2 sample perplexity (`benchmarks/eval_ppl.py`, `N=15` next-token predictions only):**
  - FP32: `106.482`
  - Q8_0: `109.279` (`+2.797`)
  - Q8_0 + KV-INT8: `111.985` (`+5.504`)

This `N=15` sample is a quick regression check, not a full WikiText-2 benchmark score. Quantization introduces a real, measured perplexity tradeoff (+2.797 and +5.504) in exchange for smaller memory footprint and higher CPU throughput.

## Repository layout

```text
include/      Header-only GPT-2 runtime (nanoinfer.hpp) and BPE tokenizer (tokenizer.hpp)
src/          Primary CLI (main.cpp)
scripts/      HuggingFace weight/tokenizer exporter and recorded-trace generator
benchmarks/   Throughput/scaling ablation, WikiText-2 sample PPL, and legacy toy benchmark
tests/        C++ kernel unit tests, trace/schema regression suite, HF parity check, toy test
visualizer/   Standalone static recorded-trace logit inspector (deployed to GitHub Pages)
legacy/       Earlier random-weight 4-layer toy prototype (Makefile + README)
docs/         README preview screenshot and binary format spec (docs/format.md)
```

## Legacy prototype

`legacy/` holds an earlier random-weight toy Transformer (`legacy/nanoinfer.cpp`, 4 layers, 4 heads, `d_model=128`, `vocab=512`) built with `make -C legacy` into `legacy/nanoinfer_toy` (`legacy/nanoinfer_toy.exe` on Windows) so it never collides with `build/nanoinfer`. It is kept as a standalone teaching artifact for naive `O(T^2)` vs `O(T)` KV-cache scaling (`benchmarks/bench_kv_quant.py` and `tests/test_inference.py`).

## Limitations

- Supports **GPT-2 small (124M)** only, with a 1024-token context limit.
- `prefill()` loops sequentially over `decode_step()` rather than running batched matrix-matrix GEMM prefill.
- Fast kernels require x86-64 AVX2 and FMA; ARM is not supported by the AVX2 paths.
- Perplexity numbers come from a 15-token WikiText-2 sample (`N=15`), and Q8_0 trades a small measured quality drop (+2.797 to +5.504 PPL) for memory and speed.
- No `llama.cpp` side-by-side baseline is included yet. To compare locally with a `gpt2-q8_0.gguf` model:

```bash
llama-cli -m gpt2-q8_0.gguf -p "The architecture of modern operating systems" -n 24 -t 8
```

- Single-run laptop benchmarks vary with Intel hybrid P/E-core scheduling and thermals.
- The hosted trace inspector replays 11 recorded traces (`visualizer/traces/`). It does not run inference in the browser.

## Third-party credits

NanoInfer has zero external runtime dependencies. Supporting tools, weights, and format inspiration:

- [OpenAI GPT-2](https://github.com/openai/gpt-2) weights (MIT)
- [HuggingFace `transformers`](https://github.com/huggingface/transformers) (Apache-2.0) for export and parity verification
- WikiText-2 (CC BY-SA) for the `N=15` perplexity sample
- [`llama.cpp` / `ggml`](https://github.com/ggerganov/llama.cpp) for the `Q8_0` 32-element block quantization format inspiration

## License

Released under the [MIT License](LICENSE).

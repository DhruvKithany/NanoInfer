# NanoInfer — C++20 GPT-2 124M Inference & Q8_0 Quantization Engine

A zero-dependency C++20 inference runtime for **GPT-2 small (124M)** featuring a real byte-level BPE tokenizer (50,257 vocab), contiguous preallocated `[layer][head][max_T][d_head]` KV-cache, AVX2 FMA + OpenMP matmul kernels, 32-element block quantization (`Q8_0`, INT8×INT8→INT32 GEMM), vectorized KV-INT8 attention reads, zero-allocation decode/sampling loops, and a real-trace logit/entropy visualizer.

**Recorded Trace Inspector (GitHub Pages):** https://dhruvkithany.github.io/NanoInfer/

## Architecture
```text
HuggingFace GPT-2 (124M) ──► scripts/export_gpt2.py ──► gpt2_fp32.bin (474.70 MB)
                                                      └── gpt2_tokenizer.bin (50,257 BPE)
                                                               │
                                                               ▼
Prompt ──► GPT2Tokenizer::encode() ──► prefill() [Sequential Prompt Pass]
                                               │
                                               ▼  Contiguous KVCache [12][12][1024][64]
                                       decode_step() [Zero-Alloc Loop]
                                               │
                                   AVX2 FMA / Q8_0 GEMM + OpenMP
                                   (vectorized KV-INT8 attention read)
                                               │
                                               ▼
                         sample_logits_into() (Temp/Top-K/Top-P/Min-P) ──► Stream / trace.json
```

## Build & Run
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Export real GPT-2 124M weights & tokenizer
python scripts/export_gpt2.py

# Stream text + export real v2 logit/entropy trace for visualizer/index.html
./build/nanoinfer --model models/gpt2_fp32.bin --tokenizer models/gpt2_tokenizer.bin \
  --prompt "The architecture of modern operating systems" --max-tokens 32 \
  --temp 0.8 --top-k 40 --top-p 0.95 --seed 42 --opt 2 --int8 --kv-int8 \
  --machine "Intel Core i9-12900H (14C/20T, 15.7 GB RAM)" \
  --json-trace visualizer/trace_custom.json

# Record the curated multi-prompt / multi-config trace library (visualizer/traces/)
python scripts/record_traces.py
```

## HuggingFace Verification (`tests/verify_hf.py`)
Verified against `transformers.GPT2LMHeadModel` (`gpt2`, 124M) across 3 prompts (prose, historical, Python code):
- **BPE Tokenizer:** 100% token-ID match (`50,257` vocab, `50,000` merges)
- **Max Absolute Logit Diff (FP32):** `5.65e-04` (prose), `5.42e-04` (historical), `5.34e-04` (Python)
- **Top-1 Token Agreement (FP32):** **3 / 3**
- **20-Token Greedy Generation (FP32):** **3 / 3** exact text match
- **Q8_0 / Q8_0 + KV-INT8 vs FP32:** **3 / 3** Top-1 agreement (`cos_sim = 0.999993–0.999995`)

## Benchmarks (Intel Core i9-12900H, 14C/20T, 15.7 GB RAM)
Measured on 24-token sequential prefill + exact 23-step greedy decode (`benchmarks/bench_opts.py`). Token 0 is sampled from prefill logits before starting the decode timer so reported `decode_tok_s` matches actual `decode_step()` + `sample_logits_into()` iterations:

| Configuration | Prefill (tok/s) | Decode (tok/s) | Speedup vs Scalar | Peak RSS |
| :--- | :---: | :---: | :---: | :---: |
| Scalar FP32 (`--opt 0`) | 17.63 | 12.69 | 1.00x | 561.2 MB |
| AVX2 FMA FP32 (`--opt 1`) | 52.12 | 29.88 | 2.35x | 561.2 MB |
| AVX2 + OpenMP FP32 (`--opt 2`) | 69.76 | 41.02 | 3.23x | 561.4 MB |
| AVX2 + OpenMP Q8_0 GEMM (`--int8`) | **106.64** | 52.64 | 4.15x | 222.6 MB |
| AVX2 + OpenMP Q8_0 + KV-INT8 (`--int8 --kv-int8`) | 94.65 | **57.30** | **4.52x** | **205.1 MB** |

### Memory & Quantization Fidelity (`benchmarks/eval_ppl.py`)
- **Model Footprint:** `474.70 MB` (FP32) → `136.00 MB` (Q8_0: 32-element block INT8 weights + FP32 scales, including `wte`)
- **Duplicate-Weight Elimination:** `model.load(path, prepare_int8, free_fp32)` skips INT8 allocation on FP32 runs and immediately frees `w_fp32`/`wte` after Q8_0 quantization (`Peak RSS: 561.2 MB → 205.1 MB`)
- **KV-Cache Footprint:** `73,728 B/token` (FP32) → `19,584 B/token` (KV-INT8: quantized on store, AVX2 vectorized dequant on read)
- **WikiText-2 Sample Perplexity (15 next-token predictions):**
  - `FP32`: `106.482`
  - `Q8_0 Weights`: `109.279` (`+2.797`, down from `+50.299` with per-tensor activation quant)
  - `Q8_0 + KV-INT8`: `111.985` (`+5.504`, down from `+40.538` with per-tensor activation quant)

### `llama.cpp` Comparison Note
`llama-cli` was not installed in this environment (and GitHub TLS root certificates were blocked on the current network). To run a direct side-by-side comparison on the same machine with `gpt2-q8_0.gguf`:
```bash
llama-cli -m gpt2-q8_0.gguf -p "The architecture of modern operating systems" -n 24 -t 8
```

## Unit Tests & CI
- `tests/test_ops.cpp`: LayerNorm, numerically stable Softmax, GELU, Q8_0 block round-trip + outlier-channel resilience (`cos_sim > 0.999`), `w_fp32` free check, vectorized KV-INT8 dot/axpy parity, `int8_model_bytes()` accounting (`wte` counted as Q8_0), zero-alloc `sample_logits_into()` reuse, causal mask + KV-cache equivalence, Top-K/Top-P/Min-P & seeded RNG reproducibility.
- `tests/test_traces.py`: Regression checks for `visualizer/trace.json` (baseline peak entropy step 24, `H=7.7738`, step 1 sampled `" has"` rank #2 vs Top-1 `" is"`), `visualizer/schema.json`, and every v2 trace in `visualizer/traces/manifest.json`.
- `tests/verify_hf.py`: Live numerical parity verification against HuggingFace `transformers` (`NANOINFER_EXE` configurable).
- `.github/workflows/ci.yml`: CMake matrix (`Release`, `Debug`, `ASan+UBSan`), `trace-tests` (`python3 tests/test_traces.py`), and `verify-hf-parity` (`push` to `main` / `workflow_dispatch`).

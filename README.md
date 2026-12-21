# NanoInfer — C++20 GPT-2 124M Inference & INT8 Quantization Engine

A zero-dependency C++20 inference runtime for **GPT-2 small (124M)** featuring a real byte-level BPE tokenizer (50,257 vocab), contiguous preallocated `[layer][head][max_T][d_head]` KV-cache, AVX2 FMA + OpenMP matmul kernels, true INT8×INT8→INT32 GEMM, and a real-trace logit/entropy visualizer.

**Recorded Trace Inspector (GitHub Pages):** https://dhruvkithany.github.io/NanoInfer/

## Architecture
```text
HuggingFace GPT-2 (124M) ──► scripts/export_gpt2.py ──► gpt2_fp32.bin (474.70 MB)
                                                      └── gpt2_tokenizer.bin (50,257 BPE)
                                                               │
                                                               ▼
Prompt ──► GPT2Tokenizer::encode() ──► prefill() [Batched Prompt Pass]
                                               │
                                               ▼  Contiguous KVCache [12][12][1024][64]
                                       decode_step() [Zero-Alloc Loop]
                                               │
                                    AVX2 FMA / INT8 GEMM + OpenMP
                                               │
                                               ▼
                             sample_logits() (Temp/Top-K/Top-P/Min-P) ──► Stream / trace.json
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
- **Max Absolute Logit Diff:** `5.80e-04` (prose), `5.42e-04` (historical), `5.26e-04` (Python)
- **Top-1 Token Agreement:** **3 / 3**
- **20-Token Greedy Generation:** **3 / 3** exact text match

## Benchmarks (Intel Core i9-12900H, 14C/20T, 15.7 GB RAM)
Measured on 24-token prefill + 24-token greedy decode (`benchmarks/bench_opts.py`):

| Configuration | Prefill (tok/s) | Decode (tok/s) | Speedup vs Scalar | Peak RSS |
| :--- | :---: | :---: | :---: | :---: |
| Scalar FP32 (`--opt 0`) | 21.92 | 11.88 | 1.00x | 679.4 MB |
| AVX2 FMA FP32 (`--opt 1`) | 40.20 | 25.89 | 2.18x | 679.4 MB |
| AVX2 + OpenMP FP32 (`--opt 2`) | 31.73 | 33.48 | 2.82x | 679.5 MB |
| AVX2 + OpenMP INT8 GEMM (`--int8`) | **77.36** | 60.02 | 5.05x | 679.6 MB |
| AVX2 + OpenMP INT8 + KV-INT8 (`--int8 --kv-int8`) | 75.10 | **62.09** | **5.23x** | **626.7 MB** |

### Memory & Quantization Fidelity (`benchmarks/eval_ppl.py`)
- **Model Footprint:** `474.70 MB` (FP32) → `232.02 MB` (INT8 per-channel weights)
- **KV-Cache Footprint:** `73,728 B/token` (FP32) → `19,584 B/token` (KV-INT8: quantized on store, dequantized on read)
- **WikiText-2 Sample Perplexity (15 next-token predictions):**
  - `FP32`: `106.482`
  - `INT8 Weights`: `156.781` (`+50.299`)
  - `INT8 + KV-INT8`: `147.019` (`+40.538`)
  - *Note:* Per-tensor symmetric activation quantization (`absmax / 127`) degrades PPL on GPT-2 due to activation outliers in MLP projections; group-wise quantization (e.g. `Q8_0` 32-element blocks) is the standard fix.

### `llama.cpp` Comparison Note
`llama-cli` was not installed in this environment (and GitHub TLS root certificates were blocked on the current network). To run a direct side-by-side comparison on the same machine with `gpt2-q8_0.gguf`:
```bash
llama-cli -m gpt2-q8_0.gguf -p "The architecture of modern operating systems" -n 24 -t 8
```

## Unit Tests & CI
- `tests/test_ops.cpp`: LayerNorm, numerically stable Softmax, GELU, INT8 quant round-trip bounds, INT8 GEMM cosine similarity (`>0.998`), causal mask + KV-cache equivalence, Top-K/Top-P/Min-P & seeded RNG reproducibility.
- `tests/test_traces.py`: Regression checks for `visualizer/trace.json` (baseline peak entropy step 24, `H=7.7738`, step 1 sampled `" has"` rank #2 vs Top-1 `" is"`), `visualizer/schema.json`, and every v2 trace in `visualizer/traces/manifest.json`.
- `.github/workflows/ci.yml`: CMake matrix (`Release`, `Debug`, `ASan+UBSan`).

"""
NanoInfer Optimization & Scaling Benchmark:
  1. Matmul Hot-Path Ablation: Scalar (--opt 0) -> AVX2 FMA (--opt 1) -> AVX2 + std::thread (--opt 2)
  2. INT8 Weight Quantization + KV-INT8 Cache Throughput
  3. Long-sequence decode latency scaling (32, 128, 256, 512 tokens)
"""
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_EXE = os.path.join(ROOT, "build", "nanoinfer.exe" if os.name == "nt" else "nanoinfer")
EXE = os.environ.get("NANOINFER_EXE", _DEFAULT_EXE)
MODEL = os.path.join(ROOT, "models", "gpt2_fp32.bin")
TOK = os.path.join(ROOT, "models", "gpt2_tokenizer.bin")


def run_bench(prompt, max_tokens=24, opt=2, int8=False, kv_int8=False):
    cmd = [
        EXE, "--model", MODEL, "--tokenizer", TOK,
        "--prompt", prompt, "--max-tokens", str(max_tokens),
        "--opt", str(opt), "--bench"
    ]
    if int8:
        cmd.append("--int8")
    if kv_int8:
        cmd.append("--kv-int8")
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def main():
    prompt = "The architecture of modern operating systems relies on virtual memory, process scheduling, and hardware interrupts to isolate"
    print("=" * 84)
    print("NanoInfer GPT-2 124M Benchmark (Intel Core i9-12900H, 14C/20T, 15.7 GB RAM)")
    print("=" * 84)

    # Memory report
    mem_res = subprocess.run([EXE, "--model", MODEL, "--tokenizer", TOK, "--mem-report"], capture_output=True, text=True, check=True)
    mem = json.loads(mem_res.stdout)
    print(f"Memory: FP32={mem['fp32_model_mb']:.2f} MB | INT8={mem['int8_model_mb']:.2f} MB | "
          f"KV/tok FP32={mem['kv_bytes_per_tok_fp32']} B | KV/tok INT8={mem['kv_bytes_per_tok_int8']} B | "
          f"Peak RSS={mem['peak_rss_mb']:.1f} MB\n")

    print("--- 1. Matmul Hot-Path Ablation (24-token prefill + 24-token decode) ---")
    configs = [
        ("Scalar FP32 (--opt 0)", 0, False, False),
        ("AVX2 FMA FP32 (--opt 1)", 1, False, False),
        ("AVX2 + OpenMP FP32 (--opt 2)", 2, False, False),
        ("AVX2 + OpenMP INT8 GEMM", 2, True, False),
        ("AVX2 + OpenMP INT8 + KV-INT8", 2, True, True),
    ]
    base_dec = None
    for label, opt, i8, kvi8 in configs:
        out = run_bench(prompt, max_tokens=24, opt=opt, int8=i8, kv_int8=kvi8)
        if base_dec is None:
            base_dec = out["decode_tok_s"]
        speedup = out["decode_tok_s"] / base_dec
        print(f"  {label:38s} | Prefill: {out['prefill_tok_s']:6.2f} tok/s | Decode: {out['decode_tok_s']:6.2f} tok/s ({speedup:5.2f}x) | RSS: {out['peak_rss_mb']:.1f} MB")

    print("\n--- 2. Long-Sequence Decode Scaling (AVX2 + MT FP32) ---")
    long_word = " systems"
    for p_len in [16, 128, 256, 512]:
        p_str = "Modern" + long_word * (p_len - 1)
        out = run_bench(p_str, max_tokens=16, opt=2, int8=False, kv_int8=False)
        print(f"  Prompt={out['prompt_tokens']:3d} tok | Prefill: {out['prefill_tok_s']:6.2f} tok/s | Decode: {out['decode_tok_s']:6.2f} tok/s")


if __name__ == "__main__":
    main()

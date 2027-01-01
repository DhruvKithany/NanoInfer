"""
NanoInfer Benchmark Runner: Naive O(T^2) vs. KV-Cache FP32 vs. KV-Cache INT8
"""
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_EXE = os.path.join(ROOT, "legacy", "nanoinfer_toy.exe" if os.name == "nt" else "nanoinfer_toy")
EXE = os.environ.get("NANOINFER_TOY_EXE", _DEFAULT_EXE)


def main():
    res = subprocess.run([EXE, "--bench"], capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)

    print("=" * 78)
    print("NanoInfer C++20 Transformer Benchmark (4L, 4H, D=128, Vocab=512)")
    print("=" * 78)
    print(f"Model Footprint: FP32 = {data['fp32_bytes']/1e6:.2f} MB | INT8 = {data['int8_bytes']/1e6:.2f} MB ({data['compression_ratio']}x compression)\n")

    for row in data["benchmarks"]:
        print(
            f"SeqLen {row['seq_len']:3d} | "
            f"Naive: {row['naive_ms']:8.2f} ms | "
            f"KV-FP32: {row['kv_fp32_ms']:6.2f} ms ({row['kv_fp32_tok_s']:6.1f} tok/s) | "
            f"KV-INT8: {row['kv_int8_ms']:6.2f} ms ({row['kv_int8_tok_s']:6.1f} tok/s) | "
            f"Speedup: {row['speedup_vs_naive']:6.2f}x"
        )


if __name__ == "__main__":
    main()

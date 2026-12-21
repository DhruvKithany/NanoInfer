#!/usr/bin/env python3
"""
Record a curated set of real GPT-2 124M inference traces using the compiled
C++20 NanoInfer binary and emit visualizer/traces/manifest.json.

Notes:
  - visualizer/trace.json (the original legacy v1 baseline trace) is NEVER overwritten.
  - Every v2 trace in visualizer/traces/ is produced directly by build/nanoinfer.exe
    with real weights, real BPE tokenization, and honest wall-clock throughput.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "build" / ("nanoinfer.exe" if os.name == "nt" else "nanoinfer")
MODEL = ROOT / "models" / "gpt2_fp32.bin"
TOK = ROOT / "models" / "gpt2_tokenizer.bin"
VIS = ROOT / "visualizer"
OUT_DIR = VIS / "traces"

MACHINE = "Intel Core i9-12900H (14C/20T, 15.7 GB RAM)"
MODEL_NAME = "GPT-2 small (124M)"

PROMPTS = {
    "os": {
        "label": "Operating Systems",
        "text": "The architecture of modern operating systems",
    },
    "apollo": {
        "label": "Apollo 11 (1969)",
        "text": "In 1969, the Apollo 11 mission landed",
    },
    "fib": {
        "label": "Python fibonacci(n)",
        "text": "def fibonacci(n):\n    if n <= 1:",
    },
}

# (id, prompt_id, config_id, opt, int8, kv_int8, temp, temp_id, top_k, top_p, min_p, max_tokens, seed)
RUNS = [
    # Prompt A: Operating Systems — kernel/quant ablation at T=0.8 (seed=42)
    ("os-fp32-scalar-t08",     "os",     "fp32-scalar",    0, False, False, 0.8, "t08",    40, 0.95, 0.05, 32, 42),
    ("os-fp32-avx2mt-t08",     "os",     "fp32-avx2mt",    2, False, False, 0.8, "t08",    40, 0.95, 0.05, 32, 42),
    ("os-int8-t08",            "os",     "int8",           2, True,  False, 0.8, "t08",    40, 0.95, 0.05, 32, 42),
    ("os-int8-kvint8-t08",     "os",     "int8-kvint8",    2, True,  True,  0.8, "t08",    40, 0.95, 0.05, 32, 42),
    # Prompt A: Operating Systems — sampling sweep on AVX2+OMP FP32
    ("os-fp32-avx2mt-greedy",  "os",     "fp32-avx2mt",    2, False, False, 0.0, "greedy", 40, 0.95, 0.05, 32, 42),
    ("os-fp32-avx2mt-t12",     "os",     "fp32-avx2mt",    2, False, False, 1.2, "t12",    40, 0.95, 0.05, 32, 42),
    # Prompt B: Apollo 11
    ("apollo-fp32-avx2mt-t02", "apollo", "fp32-avx2mt",    2, False, False, 0.2, "t02",    40, 0.95, 0.05, 32, 42),
    ("apollo-int8-kvint8-t08", "apollo", "int8-kvint8",    2, True,  True,  0.8, "t08",    40, 0.95, 0.05, 32, 42),
    # Prompt C: Python fibonacci(n)
    ("fib-fp32-avx2mt-t02",    "fib",    "fp32-avx2mt",    2, False, False, 0.2, "t02",    40, 0.95, 0.05, 32, 42),
    ("fib-int8-kvint8-t08",    "fib",    "int8-kvint8",    2, True,  True,  0.8, "t08",    40, 0.95, 0.05, 32, 42),
]

CONFIG_LABELS = {
    "legacy-v1":   "Legacy v1 (flags unlabeled)",
    "fp32-scalar": "FP32 Scalar (--opt 0)",
    "fp32-avx2mt": "FP32 AVX2+OMP (--opt 2)",
    "int8":        "INT8 GEMM (--int8)",
    "int8-kvint8": "INT8 + KV-INT8 (--int8 --kv-int8)",
}

TEMP_LABELS = {
    "greedy": "Greedy (T=0.0)",
    "t02":    "Focused (T=0.2)",
    "t08":    "Balanced (T=0.8)",
    "t12":    "Exploratory (T=1.2)",
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    recorded_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Include untouched legacy baseline first so default load stays regression-compatible
    legacy_path = VIS / "trace.json"
    legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
    legacy_steps = legacy["steps"]
    legacy_peak_idx = max(range(len(legacy_steps)), key=lambda i: legacy_steps[i]["entropy"])

    manifest_entries = [
        {
            "id": "legacy-os-t08",
            "path": "trace.json",
            "prompt_id": "os",
            "prompt_label": PROMPTS["os"]["label"],
            "config_id": "legacy-v1",
            "config_label": CONFIG_LABELS["legacy-v1"],
            "temp_id": "t08",
            "temp_label": TEMP_LABELS["t08"],
            "temp": legacy["temp"],
            "top_k": legacy["top_k"],
            "top_p": legacy["top_p"],
            "min_p": legacy["min_p"],
            "steps": len(legacy_steps),
            "prefill_tok_s": legacy["prefill_tok_s"],
            "decode_tok_s": legacy["decode_tok_s"],
            "peak_entropy_step": legacy_peak_idx + 1,
            "peak_entropy_bits": legacy_steps[legacy_peak_idx]["entropy"],
            "schema_version": 1,
            "note": "Original baseline trace committed before v2 metadata; engine kernel/quant flags were not recorded in the JSON.",
        }
    ]

    for (tid, prompt_id, config_id, opt, int8, kv_int8, temp, temp_id, top_k, top_p, min_p, max_tok, seed) in RUNS:
        out_path = OUT_DIR / f"{tid}.json"
        prompt_text = PROMPTS[prompt_id]["text"]
        cmd = [
            str(EXE),
            "--model", str(MODEL),
            "--tokenizer", str(TOK),
            "--prompt", prompt_text,
            "--max-tokens", str(max_tok),
            "--temp", str(temp),
            "--top-k", str(top_k),
            "--top-p", str(top_p),
            "--min-p", str(min_p),
            "--seed", str(seed),
            "--opt", str(opt),
            "--machine", MACHINE,
            "--model-name", MODEL_NAME,
            "--json-trace", str(out_path),
        ]
        if int8:
            cmd.append("--int8")
        if kv_int8:
            cmd.append("--kv-int8")

        print(f"Recording {tid} ...", flush=True)
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"  {res.stderr.strip()}")

        data = json.loads(out_path.read_text(encoding="utf-8"))
        # Append provenance annotations without altering any measured numerical fields
        rel_cmd = (
            f"./build/nanoinfer --model models/gpt2_fp32.bin --tokenizer models/gpt2_tokenizer.bin "
            f'--prompt {json.dumps(prompt_text)} --max-tokens {max_tok} --temp {temp} '
            f"--top-k {top_k} --top-p {top_p} --min-p {min_p} --seed {seed} --opt {opt}"
            + (" --int8" if int8 else "")
            + (" --kv-int8" if kv_int8 else "")
            + f" --json-trace visualizer/traces/{tid}.json"
        )
        data["id"] = tid
        data["recorded_at"] = recorded_at
        data["command"] = rel_cmd
        out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

        steps = data["steps"]
        peak_idx = max(range(len(steps)), key=lambda i: steps[i]["entropy"])
        manifest_entries.append({
            "id": tid,
            "path": f"traces/{tid}.json",
            "prompt_id": prompt_id,
            "prompt_label": PROMPTS[prompt_id]["label"],
            "config_id": config_id,
            "config_label": CONFIG_LABELS[config_id],
            "temp_id": temp_id,
            "temp_label": TEMP_LABELS[temp_id],
            "temp": data["temp"],
            "top_k": data["top_k"],
            "top_p": data["top_p"],
            "min_p": data["min_p"],
            "seed": data["seed"],
            "steps": len(steps),
            "prefill_tok_s": data["prefill_tok_s"],
            "decode_tok_s": data["decode_tok_s"],
            "peak_entropy_step": peak_idx + 1,
            "peak_entropy_bits": steps[peak_idx]["entropy"],
            "schema_version": data["schema_version"],
            "machine": data["machine"],
            "kernel": data["kernel"],
        })

    manifest = {
        "schema_version": 2,
        "mode": "recorded",
        "model": MODEL_NAME,
        "machine": MACHINE,
        "generated_at": recorded_at,
        "default_trace_id": "legacy-os-t08",
        "prompts": [{"id": k, "label": v["label"], "text": v["text"]} for k, v in PROMPTS.items()],
        "configs": [{"id": k, "label": v} for k, v in CONFIG_LABELS.items()],
        "temps": [{"id": k, "label": v} for k, v in TEMP_LABELS.items()],
        "traces": manifest_entries,
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest_entries)} entries to {manifest_path}")


if __name__ == "__main__":
    main()

"""
Evaluate FP32 vs INT8 Perplexity (PPL) on a WikiText-2 sample using NanoInfer logits.
"""
import json
import math
import os
import subprocess
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_EXE = os.path.join(ROOT, "build", "nanoinfer.exe" if os.name == "nt" else "nanoinfer")
EXE = os.environ.get("NANOINFER_EXE", _DEFAULT_EXE)
MODEL = os.path.join(ROOT, "models", "gpt2_fp32.bin")
TOK = os.path.join(ROOT, "models", "gpt2_tokenizer.bin")


def eval_text_nll(tokens: list[int], hf_tok, use_int8: bool, use_kv_int8: bool):
    total_nll = 0.0
    count = 0
    for i in range(10, min(len(tokens) - 1, 25)):
        prefix_str = hf_tok.decode(tokens[:i])
        target_tok = tokens[i]
        cmd_p = [EXE, "--model", MODEL, "--tokenizer", TOK, "--dump-logits", prefix_str]
        if use_int8:
            cmd_p.append("--int8")
        if use_kv_int8:
            cmd_p.append("--kv-int8")
        out_p = json.loads(subprocess.run(cmd_p, capture_output=True, text=True, check=True).stdout)
        logits = np.array(out_p["logits"], dtype=np.float64)
        logits -= np.max(logits)
        log_probs = logits - np.log(np.sum(np.exp(logits)))
        total_nll += -float(log_probs[target_tok])
        count += 1
    return math.exp(total_nll / max(count, 1)), count


def main():
    hf_tok = AutoTokenizer.from_pretrained("gpt2")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    sample = " ".join([x["text"].strip() for x in ds if len(x["text"].strip()) > 80][:2])
    tokens = hf_tok.encode(sample)

    ppl_fp32, n = eval_text_nll(tokens, hf_tok, use_int8=False, use_kv_int8=False)
    ppl_int8, _ = eval_text_nll(tokens, hf_tok, use_int8=True, use_kv_int8=False)
    ppl_kvi8, _ = eval_text_nll(tokens, hf_tok, use_int8=True, use_kv_int8=True)

    print(f"WikiText-2 Sample Perplexity ({n} next-token predictions):")
    print(f"  FP32            : PPL = {ppl_fp32:.3f}")
    print(f"  INT8 Weights    : PPL = {ppl_int8:.3f} (delta = {ppl_int8 - ppl_fp32:+.3f})")
    print(f"  INT8 + KV-INT8  : PPL = {ppl_kvi8:.3f} (delta = {ppl_kvi8 - ppl_fp32:+.3f})")


if __name__ == "__main__":
    main()

"""
Verify NanoInfer C++ GPT-2 124M against HuggingFace transformers.GPT2LMHeadModel:
  1. Compare raw logits on multiple prompts (max abs diff, top-1 token agreement).
  2. Compare greedy generation (20 tokens) and assert identical text.
"""
import json
import os
import subprocess
import numpy as np
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.environ.get("NANOINFER_EXE") or os.path.join(
    ROOT, "build", "nanoinfer.exe" if os.name == "nt" else "nanoinfer"
)
MODEL = os.path.join(ROOT, "models", "gpt2_fp32.bin")
TOK = os.path.join(ROOT, "models", "gpt2_tokenizer.bin")

PROMPTS = [
    "The architecture of modern operating systems",
    "In 1969, the Apollo 11 mission landed",
    "def fibonacci(n):\n    if n <= 1:",
]


def main():
    print("Loading HuggingFace gpt2 reference...")
    hf_tok = AutoTokenizer.from_pretrained("gpt2")
    hf_model = GPT2LMHeadModel.from_pretrained("gpt2")
    hf_model.eval()

    max_diff_all = 0.0
    top1_matches = 0

    for prompt in PROMPTS:
        # 1. Logit verification
        inputs = hf_tok(prompt, return_tensors="pt")
        with torch.no_grad():
            hf_logits = hf_model(**inputs).logits[0, -1, :].numpy()

        res = subprocess.run(
            [EXE, "--model", MODEL, "--tokenizer", TOK, "--dump-logits", prompt],
            capture_output=True,
            text=True,
            check=True,
        )
        cpp_data = json.loads(res.stdout)
        cpp_tokens = cpp_data["tokens"]
        cpp_logits = np.array(cpp_data["logits"], dtype=np.float32)

        assert cpp_tokens == inputs["input_ids"][0].tolist(), f"Tokenizer mismatch on {prompt!r}"

        max_diff = float(np.max(np.abs(hf_logits - cpp_logits)))
        max_diff_all = max(max_diff_all, max_diff)
        hf_top1 = int(np.argmax(hf_logits))
        cpp_top1 = int(np.argmax(cpp_logits))
        if hf_top1 == cpp_top1:
            top1_matches += 1

        # 2. Greedy generation verification (20 tokens)
        with torch.no_grad():
            gen_ids = hf_model.generate(
                inputs["input_ids"],
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=hf_tok.eos_token_id,
            )[0][inputs["input_ids"].shape[1]:]
        hf_text = hf_tok.decode(gen_ids)

        res_gen = subprocess.run(
            [EXE, "--model", MODEL, "--tokenizer", TOK, "--prompt", prompt, "--max-tokens", "20", "--bench"],
            capture_output=True,
            text=True,
            check=True,
        )
        cpp_text = json.loads(res_gen.stdout)["text"]

        print(f"\nPrompt: {prompt!r}")
        print(f"  Tokens match HF : True ({len(cpp_tokens)} tokens)")
        print(f"  Max Abs Diff    : {max_diff:.2e}")
        print(f"  Top-1 Match     : {hf_top1 == cpp_top1} (token {cpp_top1})")
        print(f"  Greedy Match    : {hf_text == cpp_text}")
        if hf_text != cpp_text:
            print(f"    HF : {hf_text!r}")
            print(f"    C++: {cpp_text!r}")
        assert max_diff < 1e-3, f"Logit diff too high: {max_diff}"
        assert hf_text == cpp_text, "Greedy generation mismatch!"

    print(f"\n[VERIFIED] {len(PROMPTS)}/{len(PROMPTS)} prompts exact greedy match, top-1={top1_matches}/{len(PROMPTS)}, global max_abs_diff={max_diff_all:.2e}")


if __name__ == "__main__":
    main()

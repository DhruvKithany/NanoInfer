"""
Export HuggingFace GPT-2 small (124M) weights & byte-level BPE tokenizer to NanoInfer binary format.

Binary weight layout (little-endian):
  - Header:
      uint32 magic = 0x4E414E4F ("NANO")
      uint32 version = 2
      int32  vocab_size (50257)
      int32  max_seq_len (1024)
      int32  n_layer (12)
      int32  n_head (12)
      int32  d_model (768)
      int32  d_ff (3072)
  - Weights (float32):
      wte: [vocab_size, d_model]  (also tied as lm_head)
      wpe: [max_seq_len, d_model]
      For each layer 0..n_layer-1:
        ln1_g [d_model], ln1_b [d_model]
        c_attn_w [3*d_model, d_model]  (transposed from HF Conv1D [d_model, 3*d_model])
        c_attn_b [3*d_model]
        c_proj_w [d_model, d_model]    (transposed from HF Conv1D [d_model, d_model])
        c_proj_b [d_model]
        ln2_g [d_model], ln2_b [d_model]
        fc_w [d_ff, d_model]           (transposed from HF Conv1D [d_model, d_ff])
        fc_b [d_ff]
        proj_w [d_model, d_ff]         (transposed from HF Conv1D [d_ff, d_model])
        proj_b [d_model]
      ln_f_g [d_model], ln_f_b [d_model]
"""

import json
import os
import struct
import numpy as np
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def write_arr(f, tensor: torch.Tensor, transpose: bool = False):
    arr = tensor.detach().cpu().float()
    if transpose:
        arr = arr.t().contiguous()
    else:
        arr = arr.contiguous()
    f.write(arr.numpy().tobytes())


def export_tokenizer(tok):
    # Save vocab (id -> bytes) and merges in a simple binary format for C++
    vocab = tok.get_vocab()  # token_str -> id
    id_to_tok = [None] * len(vocab)
    for k, v in vocab.items():
        id_to_tok[v] = k

    # GPT-2 byte encoder mapping
    # Save vocab strings + merges from tokenizer backend
    tok_json_path = os.path.join(MODELS_DIR, "tokenizer_gpt2.json")
    tok.backend_tokenizer.save(tok_json_path)

    with open(tok_json_path, "r", encoding="utf-8") as jf:
        tj = json.load(jf)

    model_data = tj["model"]
    vocab_map = model_data["vocab"]  # token_str -> int
    merges = model_data["merges"]    # list of "a b" strings (or [a, b])

    bin_tok_path = os.path.join(MODELS_DIR, "gpt2_tokenizer.bin")
    with open(bin_tok_path, "wb") as f:
        f.write(struct.pack("<II", 0x544F4B4E, len(vocab_map)))  # "TOKN", vocab_size
        ordered = [None] * len(vocab_map)
        for k, idx in vocab_map.items():
            ordered[idx] = k.encode("utf-8")
        for b in ordered:
            f.write(struct.pack("<H", len(b)))
            f.write(b)

        f.write(struct.pack("<I", len(merges)))
        for m in merges:
            if isinstance(m, str):
                parts = m.split(" ")
            else:
                parts = m
            a = parts[0].encode("utf-8")
            b = parts[1].encode("utf-8")
            f.write(struct.pack("<HH", len(a), len(b)))
            f.write(a)
            f.write(b)

    print(f"Exported tokenizer: {len(vocab_map)} tokens, {len(merges)} merges -> {bin_tok_path}")


def main():
    print("Loading HuggingFace gpt2 (124M)...")
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()
    sd = model.state_dict()
    cfg = model.config

    export_tokenizer(tok)

    out_path = os.path.join(MODELS_DIR, "gpt2_fp32.bin")
    with open(out_path, "wb") as f:
        f.write(
            struct.pack(
                "<IIiiiiii",
                0x4E414E4F,
                2,
                cfg.vocab_size,
                cfg.n_positions,
                cfg.n_layer,
                cfg.n_head,
                cfg.n_embd,
                cfg.n_embd * 4,
            )
        )
        write_arr(f, sd["transformer.wte.weight"], transpose=False)
        write_arr(f, sd["transformer.wpe.weight"], transpose=False)

        for l in range(cfg.n_layer):
            p = f"transformer.h.{l}"
            write_arr(f, sd[f"{p}.ln_1.weight"])
            write_arr(f, sd[f"{p}.ln_1.bias"])
            write_arr(f, sd[f"{p}.attn.c_attn.weight"], transpose=True)
            write_arr(f, sd[f"{p}.attn.c_attn.bias"])
            write_arr(f, sd[f"{p}.attn.c_proj.weight"], transpose=True)
            write_arr(f, sd[f"{p}.attn.c_proj.bias"])
            write_arr(f, sd[f"{p}.ln_2.weight"])
            write_arr(f, sd[f"{p}.ln_2.bias"])
            write_arr(f, sd[f"{p}.mlp.c_fc.weight"], transpose=True)
            write_arr(f, sd[f"{p}.mlp.c_fc.bias"])
            write_arr(f, sd[f"{p}.mlp.c_proj.weight"], transpose=True)
            write_arr(f, sd[f"{p}.mlp.c_proj.bias"])

        write_arr(f, sd["transformer.ln_f.weight"])
        write_arr(f, sd["transformer.ln_f.bias"])

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Exported GPT-2 124M weights -> {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()

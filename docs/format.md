# Binary formats

NanoInfer exports HuggingFace GPT-2 small (124M) weights and its byte-level BPE tokenizer into two flat little-endian binary files produced by `scripts/export_gpt2.py`. Both files are gitignored under `models/` and never committed.

## Weight file (`models/gpt2_fp32.bin`)

Total size: `497,759,264` bytes (`474.70 MiB`).

### Header (32 bytes, `<IIiiiiii`)

| Offset | Type | Value |
| ---: | :--- | :--- |
| 0 | `uint32` | `magic = 0x4E414E4F` (`"NANO"`) |
| 4 | `uint32` | `version = 2` |
| 8 | `int32` | `vocab_size` (`50257`) |
| 12 | `int32` | `max_seq_len` (`1024`) |
| 16 | `int32` | `n_layer` (`12`) |
| 20 | `int32` | `n_head` (`12`, `d_head = d_model / n_head = 64`) |
| 24 | `int32` | `d_model` (`768`) |
| 28 | `int32` | `d_ff` (`3072`) |

### Payload (`497,759,232` bytes, `124,439,808` FP32 values)

Linear projection weights are transposed from HuggingFace `Conv1D` layout `[in, out]` to row-major `[out, in]` for contiguous dot products during inference. `wte` is tied with `lm_head` (no bias).

```text
wte [50257, 768]
wpe [1024, 768]
for layer in 0..11:
  ln1_g [768], ln1_b [768]
  c_attn_w [2304, 768], c_attn_b [2304]
  c_proj_w [768, 768],  c_proj_b [768]
  ln2_g [768], ln2_b [768]
  fc_w [3072, 768],     fc_b [3072]
  proj_w [768, 3072],   proj_b [768]
ln_f_g [768], ln_f_b [768]
```

## Tokenizer file (`models/gpt2_tokenizer.bin`)

Total size: `1,013,565` bytes (`0.97 MiB`).

```text
uint32 magic = 0x544F4B4E ("TOKN")
uint32 vocab_size (50257)
repeat vocab_size times:
  uint16 byte_len
  uint8  utf8_bytes[byte_len]
uint32 num_merges (50000)
repeat num_merges times:
  uint16 len_a, uint16 len_b
  uint8  a[len_a]
  uint8  b[len_b]
```

EOS token id is `50256` (`<|endoftext|>`).

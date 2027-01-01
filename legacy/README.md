# Legacy toy prototype

This directory holds an earlier standalone teaching prototype (`nanoinfer.cpp`, 4 layers, 4 heads, `d_model=128`, `vocab=512`, random weights) used to demonstrate naive `O(T^2)` recompute versus `O(T)` KV-cache scaling.

It is unrelated to the primary GPT-2 124M engine built by the root `CMakeLists.txt` into `build/nanoinfer`.

## Build and test

```bash
make -C legacy
python tests/test_inference.py
python benchmarks/bench_kv_quant.py
```

Output binary: `legacy/nanoinfer_toy` (`legacy/nanoinfer_toy.exe` on Windows).

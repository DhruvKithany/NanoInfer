"""
Regression test suite for NanoInfer recorded trace JSON files and visualizer manifest.
Validates:
  - Baseline visualizer/trace.json internal consistency (top-5 + tail == 100%, step 1 rank/prob, peak entropy step 24 H~7.77).
  - Every v2 trace in visualizer/traces/ satisfies schema constraints, monotonic top-5 ordering, and valid sampled_rank/sampled_p.
  - visualizer/traces/manifest.json resolves every referenced file path with accurate step counts and peak entropy metadata.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIS = ROOT / "visualizer"


def check_trace_math(path: Path, data: dict, is_v2: bool) -> tuple[int, float]:
    assert isinstance(data.get("prompt"), str) and len(data["prompt"]) > 0, f"{path}: empty prompt"
    for field in ("temp", "top_k", "top_p", "min_p", "prefill_tok_s", "decode_tok_s"):
        val = data.get(field)
        assert isinstance(val, (int, float)) and math.isfinite(val) and val >= 0, f"{path}: bad {field}={val}"

    steps = data.get("steps")
    assert isinstance(steps, list) and len(steps) > 0, f"{path}: empty steps"

    for i, st in enumerate(steps, start=1):
        assert isinstance(st["token"], str), f"{path} step {i}: missing token"
        ent = st["entropy"]
        top1 = st["top1"]
        top5 = st["top5"]
        assert isinstance(ent, (int, float)) and math.isfinite(ent) and 0.0 <= ent <= math.log2(50257) + 1e-3, (
            f"{path} step {i}: entropy out of range ({ent})"
        )
        assert 0.0 <= top1 <= 1.0001, f"{path} step {i}: top1 out of range ({top1})"
        assert isinstance(top5, list) and 1 <= len(top5) <= 5, f"{path} step {i}: invalid top5 length"

        probs = [item["p"] for item in top5]
        for j in range(len(probs) - 1):
            assert probs[j] + 1e-6 >= probs[j + 1], f"{path} step {i}: top5 not sorted desc ({probs})"
        assert abs(probs[0] - top1) <= 1e-4, f"{path} step {i}: top5[0].p ({probs[0]}) != top1 ({top1})"

        top5_sum = sum(probs)
        tail = max(0.0, 1.0 - top5_sum)
        assert top5_sum <= 1.001, f"{path} step {i}: top5 sum exceeds 1 ({top5_sum})"
        assert abs((top5_sum + tail) - 1.0) <= 1e-3, f"{path} step {i}: top5+tail != 1"

        if is_v2:
            assert data.get("schema_version") == 2, f"{path}: expected schema_version 2"
            assert data.get("mode") == "recorded", f"{path}: expected mode='recorded'"
            assert isinstance(data.get("kernel"), str) and data["kernel"], f"{path}: missing kernel"
            assert isinstance(data.get("machine"), str) and data["machine"], f"{path}: missing machine"
            assert isinstance(st.get("sampled_rank"), int) and st["sampled_rank"] >= 1, f"{path} step {i}: bad sampled_rank"
            assert 0.0 <= st.get("sampled_p", -1) <= 1.0001, f"{path} step {i}: bad sampled_p"
            if st["sampled_rank"] <= len(top5):
                cand = top5[st["sampled_rank"] - 1]
                assert cand["tok"] == st["token"], f"{path} step {i}: rank/token mismatch"
                assert abs(cand["p"] - st["sampled_p"]) <= 1e-4, f"{path} step {i}: rank/p mismatch"

    peak_idx = max(range(len(steps)), key=lambda idx: steps[idx]["entropy"])
    return peak_idx + 1, steps[peak_idx]["entropy"]


def main() -> None:
    # 1. Baseline legacy trace.json regression checks
    base_path = VIS / "trace.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))
    peak_step, peak_h = check_trace_math(base_path, base, is_v2=False)
    assert len(base["steps"]) == 32, f"Expected 32 baseline steps, got {len(base['steps'])}"
    assert base["temp"] == 0.8 and base["top_k"] == 40
    assert peak_step == 24, f"Expected peak entropy at step 24, got {peak_step}"
    assert abs(peak_h - 7.7738) < 0.01, f"Expected peak entropy ~7.7738, got {peak_h}"
    assert abs(base["steps"][23]["top1"] - 0.104314) < 0.005

    # Step 1 sampled " has" is rank #2 (~11.0%), NOT top-1 " is" (~55.7%)
    s1 = base["steps"][0]
    assert s1["token"] == " has"
    assert s1["top5"][0]["tok"] == " is"
    assert abs(s1["top1"] - 0.557053) < 1e-4
    assert s1["top5"][1]["tok"] == " has"
    assert abs(s1["top5"][1]["p"] - 0.110017) < 1e-4
    print(f"[PASS] baseline trace.json (32 steps, peak step #{peak_step} H={peak_h:.4f}, step1 sampled ' has' rank #2)")

    # 2. Schema & manifest checks
    schema = json.loads((VIS / "schema.json").read_text(encoding="utf-8"))
    assert "steps" in schema["required"]
    manifest = json.loads((VIS / "traces" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "recorded"
    assert len(manifest["traces"]) >= 5

    for entry in manifest["traces"]:
        tpath = VIS / entry["path"]
        assert tpath.exists(), f"Missing trace file: {tpath}"
        tdata = json.loads(tpath.read_text(encoding="utf-8"))
        ps, ph = check_trace_math(tpath, tdata, is_v2=(entry["schema_version"] == 2))
        assert len(tdata["steps"]) == entry["steps"], f"{entry['id']}: step count mismatch"
        assert ps == entry["peak_entropy_step"], f"{entry['id']}: peak step mismatch ({ps} vs {entry['peak_entropy_step']})"
        assert abs(ph - entry["peak_entropy_bits"]) < 1e-4, f"{entry['id']}: peak H mismatch"
        print(f"[PASS] {entry['id']:24s} ({entry['steps']:2d} steps, peak #{ps:2d} H={ph:.2f}b, decode={entry['decode_tok_s']:5.1f} tok/s)")

    print(f"\nAll {len(manifest['traces'])} recorded traces + schema passed consistency checks!")


if __name__ == "__main__":
    main()

import json
import os
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_EXE = os.path.join(ROOT, "legacy", "nanoinfer_toy.exe" if os.name == "nt" else "nanoinfer_toy")
EXE = os.environ.get("NANOINFER_TOY_EXE", _DEFAULT_EXE)


class TestNanoInfer(unittest.TestCase):
    def test_binary_exists(self):
        self.assertTrue(os.path.exists(EXE), f"{os.path.basename(EXE)} must be compiled (make)")

    def test_kv_cache_and_int8_accuracy(self):
        res = subprocess.run([EXE, "--verify"], capture_output=True, text=True, check=True)
        out = json.loads(res.stdout.strip())
        self.assertLess(out["kv_max_diff"], 1e-4)
        self.assertGreater(out["int8_cosine_sim"], 0.995)
        self.assertLess(out["int8_bytes"], out["fp32_bytes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

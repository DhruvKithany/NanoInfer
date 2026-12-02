import json
import os
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "nanoinfer.exe")


class TestNanoInfer(unittest.TestCase):
    def test_binary_exists(self):
        self.assertTrue(os.path.exists(EXE), "nanoinfer.exe must be compiled")

    def test_kv_cache_and_int8_accuracy(self):
        res = subprocess.run([EXE, "--verify"], capture_output=True, text=True, check=True)
        out = json.loads(res.stdout.strip())
        self.assertLess(out["kv_max_diff"], 1e-4)
        self.assertGreater(out["int8_cosine_sim"], 0.995)
        self.assertLess(out["int8_bytes"], out["fp32_bytes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

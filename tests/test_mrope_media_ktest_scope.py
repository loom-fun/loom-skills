"""make_kernel_tests.py's qk_rope_mrope_media case is qwen4exp-only: the other mrope models (qwen2vl / qwen3vl families,
about 20 fleet cards) keep exactly the kernel tests they had (PR #2005's loom-scope declares no leak)."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills/loom-port-llm/starter"
sys.path.insert(0, str(STARTER))

from qwen4exp import gen_qwen4exp  # noqa: E402

MROPE = {"mrope": {"sections": [24, 20, 20, 0], "interleaved": True}}


class MropeMediaKtestScope(unittest.TestCase):
    def test_non_qwen4exp_mrope_gets_no_case(self):
        for arch in ("qwen3vl", "qwen3vlmoe", "qwen2vl", "qwen35", "qwen35moe", None):
            cfg = dict(MROPE, arch=arch) if arch else dict(MROPE)
            self.assertFalse(gen_qwen4exp.mrope_media_ktest(cfg), arch)

    def test_qwen4exp_mrope_gets_case(self):
        self.assertTrue(gen_qwen4exp.mrope_media_ktest(dict(MROPE, arch="qwen4exp")))
        self.assertFalse(gen_qwen4exp.mrope_media_ktest({"arch": "qwen4exp"}))   # no mrope: no case

    def test_make_kernel_tests_gates_the_case(self):
        src = (STARTER / "make_kernel_tests.py").read_text()
        i = src.index('"@qk_rope_mrope_media {"')
        gate = [m for m in re.finditer(r"^if [^\n]*:$", src[:i], re.M)][-1].group(0)
        self.assertEqual(gate, "if MR and gen_qwen4exp.mrope_media_ktest(cfg):")


if __name__ == "__main__":
    unittest.main()

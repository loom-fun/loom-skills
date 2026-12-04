"""Choices prefill.gemm.m128_min_rows / m256_min_rows (GEMM_M128_MIN / GEMM_M256_MIN): the epoch row counts from which a
prefill GEMM takes the 128-row and 256-row tiles. The legacy 128 / 256 leave llm.loom byte-identical; other values compare
the epoch's token count with a constant defined before its use (a ~240-token image prompt in a 256-row epoch then runs the
64 x 64 tiles, which fill the GPU, instead of 8 workgroups of 256 x 128)."""
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-kb"))
import choices  # noqa: E402

SLUG = "openbmb-MiniCPM-V-4.7-1B-F16-loom"


class Registry(unittest.TestCase):
    def test_choices(self):
        self.assertEqual(choices.CHOICES["prefill.gemm.m128_min_rows"].env, "GEMM_M128_MIN")
        self.assertEqual(choices.CHOICES["prefill.gemm.m128_min_rows"].legacy, 128)
        self.assertEqual(choices.CHOICES["prefill.gemm.m256_min_rows"].env, "GEMM_M256_MIN")
        self.assertEqual(choices.CHOICES["prefill.gemm.m256_min_rows"].legacy, 256)


class Programs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import gguf, jinja2  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("fleet builds need gguf and jinja2")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.text = {}
        for tag, env in (("legacy", {}), ("default", {"GEMM_M128_MIN": "128", "GEMM_M256_MIN": "256"}),
                         ("m512", {"GEMM_M128_MIN": "512", "GEMM_M256_MIN": "512"})):
            out = os.path.join(cls.tmp.name, tag)
            e = {k: v for k, v in os.environ.items() if k not in ("GEMM_M128_MIN", "GEMM_M256_MIN")}
            p = subprocess.run([sys.executable, os.path.join(ROOT, "fleet", "build_fleet.py"), "--tree", ROOT, "--out", out, "--slugs", SLUG],
                               capture_output=True, text=True, env=dict(e, **env))
            if p.returncode:
                raise AssertionError(p.stdout + p.stderr)
            cls.text[tag] = open(os.path.join(out, SLUG, "program", "llm.loom")).read()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_legacy_unchanged(self):
        self.assertEqual(self.text["legacy"], self.text["default"])
        self.assertNotIn("%c_m128min", self.text["legacy"])
        self.assertIn("%big = index.cmp uge, %t, %c128 : index", self.text["legacy"])

    @staticmethod
    def program(text, name):
        i = text.index("@" + name + "()")
        return text[i:text.index("\ncommand.def", i) if "\ncommand.def" in text[i:] else len(text)]

    def test_thresholds(self):
        for name in ("llm_advance", "llm_verify"):   # the target's prefill programs (drafter programs keep theirs)
            t = self.program(self.text["m512"], name)
            self.assertNotIn("%big = index.cmp uge, %t, %c128 : index", t, name)
            u = t.index("%big = index.cmp uge, %t, %c_m128min : index")
            self.assertLess(t.index("%c_m128min = index.constant 512 : index"), u, name)   # defined before its use
            u = t.index("%t_ge256 = index.cmp uge, %t, %c_m256min : index")
            self.assertLess(t.index("%c_m256min = index.constant 512 : index"), u, name)
            self.assertNotIn("%t_ge256 = index.cmp uge, %t, %c256_rows : index", t, name)


if __name__ == "__main__":
    unittest.main()

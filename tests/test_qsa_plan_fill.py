"""qsa_plan fills the tile list past its count with token 0 (fix by prodbysimo): qsa_attend_tiles runs one workgroup per 16 tokens
and reads its list entry, then that token's info, before its listed check, so an unwritten entry is an out-of-range index. Built
on a real package (CPU only); the GPU check is qsa_ktest.plan_fill_case (qsa_plan_fill, with a poisoned buffer)."""
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "Qwen-Qwen4-35B-A3B-loom"


def kernel(text, name):
    m = re.search(r'kernel\.def export\("%s"\).*?\n  kernel\.return\n\}\n' % name, text, re.S)
    return m.group(0) if m else None


class PlanFill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import gguf, jinja2  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("fleet builds need gguf and jinja2")
        cls.tmp = tempfile.TemporaryDirectory()
        p = subprocess.run([sys.executable, os.path.join(ROOT, "fleet", "build_fleet.py"), "--tree", ROOT, "--out", cls.tmp.name,
                            "--slugs", SLUG], capture_output=True, text=True)
        if p.returncode:
            raise AssertionError(p.stdout + p.stderr)
        cls.llm = open(os.path.join(cls.tmp.name, SLUG, "program", "llm.loom")).read()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_attend_tiles_reads_its_entry_before_the_listed_check(self):
        """The reason for the fill: every workgroup of qsa_attend_tiles (launched over all tokens / 16) loads its entry and indexes
        info with it before scf.if %listed."""
        k = kernel(self.llm, "qsa_attend_tiles")
        self.assertIsNotNone(k)
        read = k.index("%entry32 = view.load %tiles_view[%entry_slot]")
        info = k.index("view.load %info_view[%first_token, %c0]")
        guard = k.index("scf.if %listed {")
        self.assertLess(read, guard)
        self.assertLess(info, guard)
        self.assertRegex(self.llm, r"kernel\.launch @qsa_attend_tiles\[%t\]\(%t, ")

    def test_plan_fills_the_entries_past_the_count(self):
        k = kernel(self.llm, "qsa_plan")
        fill = re.search(r"scf\.for %qf_e = \[%qf_from to %ntile step %c256\] \{\n.*?view\.store %c0_i32, %tiles_view\[%qf_s\]", k, re.S)
        self.assertIsNotNone(fill)
        self.assertLess(k.index("%qf_n32 = view.load %ctr[%c3]"), k.index("view.store %n3, %tiles_view[%c0]"))


if __name__ == "__main__":
    unittest.main()

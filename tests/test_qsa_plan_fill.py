"""qsa_plan fills the tile list past its count with token 0 through entry ntile + 1 (fix by prodbysimo, extended to the packed
grid): qsa_attend_tiles reads its tile's list entry, then that token's info, before its listed check, so an unwritten entry is an
out-of-range index; packed (tokens / PACK workgroups, tile = workgroup / (16 / PACK)) it reaches tile ntile. Built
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
        fill = re.search(r"scf\.for %qf_e = \[%qf_from to %qf_to step %c256\] \{\n.*?view\.store %c0_i32, %tiles_view\[%qf_s\]", k, re.S)
        self.assertIsNotNone(fill)
        self.assertIn("%qf_nt1 = index.add %ntile, %c1 : index", k)   # through entry ntile + 1
        self.assertIn("%qf_to = index.min %qf_nt1, %qf_tm1 : index", k)   # at most tokens - 1
        self.assertLess(k.index("%qf_n32 = view.load %ctr[%c3]"), k.index("view.store %n3, %tiles_view[%c0]"))


    def test_packed_grid_reaches_tile_ntile(self):
        """The packed attend's last tile is ntile for a pass of 16 k + r tokens (r >= PACK); its assume allows it."""
        k = kernel(self.llm, "qsa_attend_tiles")
        pack = int(re.search(r"%cpkh = index\.constant (\d+) : index", k).group(1))
        self.assertLess(pack, 16)
        self.assertIn("%tile = index.assume %tile_v [lt(%tile_v, %tile_end)] : index", k)
        self.assertNotIn("[lt(%tile_v, %tile_count)]", k)
        for t in range(1, 200):
            last = (t // pack - 1) // (16 // pack)
            if t // pack:
                self.assertLessEqual(last + 1, min(t // 16 + 1, t - 1) if t > 1 else 0)


if __name__ == "__main__":
    unittest.main()

"""Reduced depth at occupancy (SPEC_OCC_DEPTH, choice draft.gate.occ_depth): an epoch the occupancy gate would cut to its anchors
verifies D drafts per span through the packing shape of s spans x (D + 1) tokens (GATE2_TABLE, filled at prepare), keeps its spans
speculative and its proposals on, and the proposals publish only each span's verified draft count. Without the choice the
control, prepare and kernel text is unchanged."""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-kb"))
import choices  # noqa: E402

SLUG = "openbmb-MiniCPM-V-4.7-1B-F16-loom"


class Registry(unittest.TestCase):
    def test_choice(self):
        c = choices.CHOICES["draft.gate.occ_depth"]
        self.assertEqual((c.env, c.legacy), ("SPEC_OCC_DEPTH", 0))


class Programs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import gguf, jinja2  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("fleet builds need gguf and jinja2")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dirs = {}
        for tag, v in (("off", "0"), ("on", "1")):
            out = os.path.join(cls.tmp.name, tag)
            p = subprocess.run([sys.executable, os.path.join(ROOT, "fleet", "build_fleet.py"), "--tree", ROOT, "--out", out, "--slugs", SLUG],
                               capture_output=True, text=True, env=dict(os.environ, SPEC_OCC_DEPTH=v))
            if p.returncode:
                raise AssertionError(p.stdout + p.stderr)
            cls.dirs[tag] = os.path.join(out, SLUG)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def text(self, tag, name):
        return open(os.path.join(self.dirs[tag], "program", name)).read()

    def test_off(self):
        self.assertNotIn("%d2_", self.text("off", "control.loom") + self.text("off", "prepare.loom"))
        self.assertNotIn("%pdepth", self.text("off", "llm.loom"))

    def test_control(self):
        c = self.text("on", "control.loom")
        self.assertIn("%d2_at = index.constant 1840 : offset", c)
        self.assertIn("%red_width = scalar.constant 2 : i32", c)
        self.assertIn("%length = scf.select %anchors, %c1_i32, %length_g : i32", c)
        self.assertIn("%mark_spec = scf.select %anchors, %false_gate, %speculative : i1", c)   # reduced spans stay speculative
        self.assertIn("%vstage = scf.select %anchor_epoch, %gated_stage, %vstage_table : i32", c)
        self.assertIn("%propose_on = scalar.andi %propose, %drafts_on : i1", c)
        p = self.text("on", "prepare.loom")
        self.assertIn("%d2_mul = scalar.constant 2 : i64", p)
        self.assertIn("view.store %d2_idx1, %d2_view[%d2_slot]", p)

    def test_publish(self):
        t = self.text("on", "llm.loom")
        i = t.index('kernel.def export("g_dfl_publish")')
        pub = t[i:t.index("\n  kernel.return\n}\n", i)]
        self.assertIn("scf.for %j = [%c0 to %pdepth step %c1i]", pub)
        i = t.index('kernel.def export("g_dfl_prepare")')
        self.assertIn("view.store %slot_tag, %slot_v[%kb]", t[i:t.index("\n  kernel.return\n}\n", i)])


if __name__ == "__main__":
    unittest.main()

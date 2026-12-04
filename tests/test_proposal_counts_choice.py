"""SDK 0.3.0 proposal accounting at build time (SPEC_PROPOSAL_COUNTS, choice draft.proposal_counts): a drafted package's
g_spec_accept writes each span's verified draft count and its ABI 1 publishers pass the counts to the SDK
(skills/loom-migrate/scripts/sdk030_proposal_counts.py). Without the choice the programs are unchanged."""
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-kb"))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-migrate", "scripts"))
import choices  # noqa: E402
import sdk030_proposal_counts  # noqa: E402

SLUG = "openbmb-MiniCPM-V-4.7-1B-F16-loom"


class Registry(unittest.TestCase):
    def test_choice(self):
        c = choices.CHOICES["draft.proposal_counts"]
        self.assertEqual((c.env, c.legacy), ("SPEC_PROPOSAL_COUNTS", False))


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
                               capture_output=True, text=True, env=dict(os.environ, SPEC_PROPOSAL_COUNTS=v))
            if p.returncode:
                raise AssertionError(p.stdout + p.stderr)
            cls.dirs[tag] = os.path.join(out, SLUG)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def text(self, tag, name):
        return open(os.path.join(self.dirs[tag], "program", name)).read()

    def test_off(self):
        self.assertNotIn(sdk030_proposal_counts.COUNT, self.text("off", "llm.loom"))
        self.assertNotIn("@publish_epoch_pc(", self.text("off", "service.loom") + self.text("off", "control.loom"))

    def test_on(self):
        self.assertEqual(self.text("on", "llm.loom").count(sdk030_proposal_counts.EMITTED + sdk030_proposal_counts.COUNT), 1)
        self.assertEqual(self.text("on", "service.loom").count("%proposal_counts: buffer) {"), 2)
        self.assertIn("@publish_epoch_pc(", self.text("on", "control.loom"))


if __name__ == "__main__":
    unittest.main()

"""draft.mtp.couple_mode gumbel on a real build (CPU only, a fleet package with MTP drafting that no scope rule couples): the
mode alone changes nothing, the cdf coupling keeps g_head_select's bytes, and gumbel replaces exactly the two draws
(g_head_select's and g_mtp_sample_p's) by races; this also proves target_patch's anchors exist in gen_llm.head()."""
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "Qwen4-35B-A3B-UD-Q8_K_XL-loom"
MODES = {"off": {}, "off_mode": {"MTP_COUPLE_MODE": "gumbel"}, "cdf": {"MTP_COUPLE": "0.55"},
         "gumbel": {"MTP_COUPLE": "0.55", "MTP_COUPLE_MODE": "gumbel"}}


def kernel(text, name):
    m = re.search(r'kernel\.def export\("%s"\).*?\n  kernel\.return\n\}\n' % name, text, re.S)
    return m.group(0) if m else None


class Build(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import gguf, jinja2  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("fleet builds need gguf and jinja2")
        cls.tmp = tempfile.TemporaryDirectory()
        base = {k: v for k, v in os.environ.items() if k not in ("MTP_COUPLE", "MTP_COUPLE_MODE", "MTP_COUPLE_POS")}
        procs = {}
        for tag, env in MODES.items():
            out = os.path.join(cls.tmp.name, tag)
            procs[tag] = (out, subprocess.Popen([sys.executable, os.path.join(ROOT, "fleet", "build_fleet.py"), "--tree", ROOT,
                                                 "--out", out, "--slugs", SLUG], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                text=True, env=dict(base, **env)))
        cls.llm = {}
        for tag, (out, p) in procs.items():
            log = p.communicate()[0]
            if p.returncode:
                raise AssertionError(f"{tag}: {log}")
            cls.llm[tag] = open(os.path.join(out, SLUG, "program", "llm.loom")).read()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_mode_alone_changes_nothing(self):
        self.assertEqual(self.llm["off"], self.llm["off_mode"])
        self.assertIsNone(kernel(self.llm["off"], "g_mtp_sample_p"))

    def test_cdf_keeps_the_targets_draw(self):
        self.assertEqual(kernel(self.llm["off"], "g_head_select"), kernel(self.llm["cdf"], "g_head_select"))
        self.assertNotIn("%dr_pick", self.llm["cdf"])
        self.assertNotIn("%tg_pick", self.llm["cdf"])

    def test_gumbel_replaces_both_draws_and_nothing_else(self):
        cdf, gum = self.llm["cdf"], self.llm["gumbel"]
        hs, sp = kernel(gum, "g_head_select"), kernel(gum, "g_mtp_sample_p")
        self.assertIn("%tg_pick", hs)
        self.assertNotIn("%picked", hs)
        self.assertIn("%dr_pick", sp)
        self.assertIn("%gm_tok", sp)
        rest = lambda t: t.replace(kernel(t, "g_head_select"), "").replace(kernel(t, "g_mtp_sample_p"), "")
        self.assertEqual(rest(cdf), rest(gum))


if __name__ == "__main__":
    unittest.main()

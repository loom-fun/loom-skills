"""Exact Q8_0-screened head (gen_llm HEAD_SCREEN, choice decode.head.screen): every command program's F16 head dispatch over
%weights becomes a screen over a load-time Q8_0 copy (logit and a rigorous error bound per row), a per-span threshold and an
exact F16 recompute of the rows whose upper bound reaches it. The proposals' head copies are left alone; with the choice off the
programs are unchanged."""
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STARTER = os.path.join(ROOT, "skills", "loom-port-llm", "starter")
sys.path.insert(0, STARTER)
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-kb"))
import head_screen as hs  # noqa: E402
import choices  # noqa: E402

V, H = 248094, 1024
QSIZE = V * H // 32 * 34
SLUG = "openbmb-MiniCPM-V-4.7-1B-F16-loom"

PROGRAM = """
command.def public target(@device) @llm_advance() launch(%weights: buffer, %w_phead: buffer) {
  %head = command.parameter %weights, "output.weight" : view<508096512xi8>
  %ph = command.parameter %w_phead, "output.weight" : view<508096512xi8>
  scf.if %one {
    kernel.launch @g_head_mv[%spans](%spans, %t, %metadata, %h, %head, %partials, %logits) : [index](index, index, buffer, buffer, view<508096512xi8>, buffer, buffer)
  } else {
    kernel.launch @g_head_mv_t4[%spans](%spans, %t, %metadata, %h, %head, %partials, %logits) : [index](index, index, buffer, buffer, view<508096512xi8>, buffer, buffer)
  }
  scf.if %one {
    kernel.launch @g_head_mv[%spans](%spans, %t, %metadata, %h, %ph, %partials, %logits) : [index](index, index, buffer, buffer, view<508096512xi8>, buffer, buffer)
  } else {
    kernel.launch @g_head_mv_t4[%spans](%spans, %t, %metadata, %h, %ph, %partials, %logits) : [index](index, index, buffer, buffer, view<508096512xi8>, buffer, buffer)
  }
  command.return
}

command.def public target(@device) @llm_other() launch(%x: buffer) {
  command.return
}
"""


class Rewrite(unittest.TestCase):
    def test_rewrite(self):
        t, n = hs.rewrite(PROGRAM, "output.weight", QSIZE)
        self.assertEqual(n, 1)                                                   # only the head over %weights
        self.assertIn(f'%head_s_hs1 = command.parameter %weights, "output.weight#s" : view<{QSIZE}xi8>', t)
        for k in ("g_head_scr", "g_head_scr_t4", "g_head_thr", "g_head_ref"):
            self.assertEqual(len(re.findall(r"@%s\[" % k, t)), 1, k)
        self.assertIn("@g_head_ref[%spans](%spans, %t, %metadata, %h, %head, %thr_hs1, %partials, %logits)", t)
        self.assertEqual(len(re.findall(r"@g_head_mv\[%spans\]\(%spans, %t, %metadata, %h, %ph,", t)), 1)   # the copy's head stays
        self.assertNotIn("%head, %partials", t)
        self.assertIn("@llm_other() launch(%x: buffer) {\n  command.return\n}", t)

    def test_no_head(self):
        t, n = hs.rewrite(PROGRAM.replace('"output.weight" : view<508096512xi8>\n  %ph', '"x" : view<508096512xi8>\n  %ph'), "output.weight", QSIZE)
        self.assertEqual(n, 0)

    def test_kernels(self):
        k = hs.kernels(V, H, 1939, NW=8, U=2)
        for name in ("g_head_scr", "g_head_scr_t4", "g_head_thr", "g_head_ref"):
            self.assertEqual(k.count(f'kernel.def export("{name}")'), 1, name)
        self.assertEqual(k.count("{"), k.count("}"))
        self.assertIn("0.66", k)                                                 # the per-block bound factor (d16 * 0.66)

    def test_registry(self):
        c = choices.CHOICES["decode.head.screen"]
        self.assertEqual((c.env, c.legacy), ("HEAD_SCREEN", False))


class Programs(unittest.TestCase):
    """The card built from its fleet entry (CPU only) with the choice off and on."""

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
                               capture_output=True, text=True, env=dict(os.environ, HEAD_SCREEN=v))
            if p.returncode:
                raise AssertionError(p.stdout + p.stderr)
            cls.dirs[tag] = os.path.join(out, SLUG)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def llm(self, tag):
        return open(os.path.join(self.dirs[tag], "program", "llm.loom")).read()

    @staticmethod
    def program(text, name):
        i = text.index("@" + name + "()")
        return text[i:text.index("\n}\n", i)]

    def test_screened(self):
        off, on = self.llm("off"), self.llm("on")
        self.assertNotIn("g_head_scr", off)
        for name in ("llm_advance", "llm_verify"):
            p = self.program(on, name)
            self.assertIn(f'"output.weight#s" : view<{QSIZE}xi8>', p)
            self.assertNotIn("@g_head_mv[", p)
            self.assertEqual(len(re.findall(r"@g_head_ref\[", p)), 1)
        self.assertEqual(self.program(off, "llm_dflash_propose"), self.program(on, "llm_dflash_propose"))
        w = open(os.path.join(self.dirs["on"], "weights.loom")).read()
        self.assertIn('// "output.weight#s"', w)
        self.assertNotIn('"output.weight#s"', open(os.path.join(self.dirs["off"], "weights.loom")).read())


if __name__ == "__main__":
    unittest.main()

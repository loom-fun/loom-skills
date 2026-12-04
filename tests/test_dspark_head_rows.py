"""A reduced proposal vocabulary for a DSpark drafter over an F16 GGUF head (PROPOSE_HEAD_ROWS, choice draft.propose.head_rows):
the proposals' head reads a load-time Q4_0 copy of rows [0, N) plus the added-token rows (prep_weights "f16r", two staged ranges),
and the Markov chain scores the same rows: copy row r is token r (r < N) or r + shift (w2 / bias rows and draft ids by token).
Without the choice the programs are unchanged."""
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STARTER = os.path.join(ROOT, "skills", "loom-port-llm", "starter")
sys.path.insert(0, os.path.join(STARTER, "draft"))
import prep_weights as pw  # noqa: E402

V, B, H, N = 248094, 248044, 1024, 98304
ROWS = N + V - B
SLUG = "openbmb-MiniCPM-V-4.7-1B-F16-loom"


class Prep(unittest.TestCase):
    def test_entry(self):
        src, dst, blocks, (l1, split, z, o2, l2) = pw.subset_entry("f16r", "q4_0", N, B, V, H)
        self.assertEqual((src, dst, blocks, z), ("f16r", "q4_0", ROWS * H // 32, 0))
        self.assertEqual((l1, split, o2, l2), (N * H * 2, N * H // 32, B * H * 2, (V - B) * H * 2))

    def test_kernel(self):
        k = pw.kernel("f16r", "q4_0")
        self.assertIn('kernel.def export("g_prep_f16r_q4_0")', k)
        self.assertIn("view<32xf16>", k)
        self.assertNotIn("bf16", k)
        self.assertIn("view<32xbf16>", pw.kernel("bf16r", "q4_0"))           # the BF16 form keeps its decode
        lib = pw.library({("f16r", "q4_0")})
        self.assertIn("config.decl @llm.prep_split : i64", lib)
        t = pw.policy({"output.weight": pw.subset_entry("f16r", "q4_0", N, B, V, H)}, "the proposal head")
        self.assertIn("%second", t)                                         # the tail range's origin goes to llm.prep_skip


class Programs(unittest.TestCase):
    """The card built from its fleet entry (CPU only) without and with PROPOSE_HEAD_ROWS."""

    @classmethod
    def setUpClass(cls):
        try:
            import gguf, jinja2  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("fleet builds need gguf and jinja2")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dirs = {}
        for tag, v in (("off", "0"), ("on", str(N))):
            out = os.path.join(cls.tmp.name, tag)
            p = subprocess.run([sys.executable, os.path.join(ROOT, "fleet", "build_fleet.py"), "--tree", ROOT, "--out", out, "--slugs", SLUG],
                               capture_output=True, text=True, env=dict(os.environ, PROPOSE_HEAD_ROWS=v))
            if p.returncode:
                raise AssertionError(p.stdout + p.stderr)
            cls.dirs[tag] = os.path.join(out, SLUG)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def llm(self, tag):
        return open(os.path.join(self.dirs[tag], "program", "llm.loom")).read()

    @staticmethod
    def kernel(text, name):
        i = text.index(f'kernel.def export("{name}")')
        return text[i:text.index("\n  kernel.return\n}\n", i)]

    def test_markov(self):
        off, on = self.llm("off"), self.llm("on")
        m_off, m_on = self.kernel(off, "g_dsp_markov"), self.kernel(on, "g_dsp_markov")
        self.assertIn(f"%vocab = index.constant {V} : index", m_off)
        self.assertNotIn("%vsplit", m_off)
        self.assertIn(f"%vocab = index.constant {ROWS} : index", m_on)
        self.assertIn(f"%chunks = index.constant {(ROWS + 127) // 128} : index", m_on)
        self.assertIn(f"%vsplit = index.constant {N} : index", m_on)
        self.assertIn(f"%vshift = index.constant {B - N} : index", m_on)
        self.assertIn("%id = index.cast %vt : index to i32", m_on)        # draft ids are tokens, not copy rows
        self.assertIn(f"%chunks = index.constant {(ROWS + 127) // 128} : index", self.kernel(on, "g_dsp_pick"))

    def test_head(self):
        on = self.llm("on")
        self.assertIn(f'%head = command.parameter %w_phead, "output.weight" : view<{ROWS * H // 32 * 18}xi8>', on)
        self.assertIn('kernel.def export("g_prep_f16r_q4_0")', on)
        w = open(os.path.join(self.dirs["on"], "head_weights.loom")).read()
        self.assertIn(f"scalar.constant {N * H * 2} : i64", w)              # only the head rows' bytes are staged
        self.assertNotIn("g_prep_f16r", self.llm("off"))
        # verification is unchanged: the verified head reads the F16 head
        for name in ("llm_advance", "llm_verify"):
            i = on.index("@" + name + "()")
            self.assertEqual(len(re.findall(r'"output\.weight" : view<508096512xi8>', on[i:on.index("\n}\n", i)])), 1, name)


if __name__ == "__main__":
    unittest.main()

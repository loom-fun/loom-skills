"""formats.lift_context_cap (choice context.kernel_max): the default cap leaves the program text unchanged; a lifted cap moves the
context / position bounds only (not width bounds with a multiple_of clause, not bounds with an lt clause), and leaves gen_qsa.py's
@qsa_* definitions alone (generated at the cap: their pooled-block bound cap / 4 - 1 equals the old position bound at 1048576)."""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/loom-port-llm/starter"))

import formats  # noqa: E402

TEXT = """// header
kernel.def export("g_attention_split") @g_attention_split(%t: index) {
  %context = index.assume %context_arg [range(%context_arg, 16, 262144)] : index
  %p = index.assume %position [range(%position, 0, 262143)] : index
  %p0 = scalar.assume %pos0_32 [range(%pos0_32, 0, 262128)] : i32
  %n = index.assume %n_arg [range(%n_arg, 16, 262144), multiple_of(%n_arg, 16)] : index
  %nv = index.assume %nv_v [range(%nv_v, 0, 262144), lt(%nv_v, %nb_max)] : index
}
kernel.def export("qsa_union") @qsa_union(%count_buffer: buffer) {
} launch(%tokens_arg: index) {
  %blk_b = scalar.assume %blk32 [range(%blk32, 0, 262143)] : i32
}
kernel.def target(@rdna4) export("qsa_attend_tiles_rdna4") @qsa_attend_tiles_rdna4(%t: index) {
  %ub = scalar.assume %qsa_ub32 [range(%qsa_ub32, 0, 262143)] : i32
}
config.decl @llm.context : index [range(%value, 16, 262144)]
"""


class LiftContextCap(unittest.TestCase):
    def test_default_unchanged(self):
        self.assertIs(formats.lift_context_cap(TEXT, 262144), TEXT)
        env = os.environ.pop("KERNEL_CONTEXT", None)
        try:
            self.assertEqual(formats.kernel_context(), 262144)
            self.assertIs(formats.lift_context_cap(TEXT), TEXT)
        finally:
            if env is not None:
                os.environ["KERNEL_CONTEXT"] = env

    def test_lifted(self):
        out = formats.lift_context_cap(TEXT, 1048576)
        for s in ("[range(%context_arg, 16, 1048576)]", "[range(%position, 0, 1048575)]", "[range(%pos0_32, 0, 1048560)]",
                  "[range(%n_arg, 16, 262144), multiple_of(%n_arg, 16)]", "[range(%nv_v, 0, 262144), lt(%nv_v, %nb_max)]",
                  "[range(%blk32, 0, 262143)]", "[range(%qsa_ub32, 0, 262143)]", "[range(%value, 16, 1048576)]"):
            self.assertIn(s, out)
        self.assertEqual(out.count("\n"), TEXT.count("\n"))

    def test_bad_cap(self):
        for cap in (131072, 1048570):
            with self.assertRaises(AssertionError):
                formats.lift_context_cap(TEXT, cap)


class RopeInvFreq(unittest.TestCase):
    def test_correctly_rounded(self):
        """llama.cpp's f32 frequencies, each power rounded once from f64 (= glibc powf), whatever numpy's f32 power does on this host."""
        inv = formats.rope_inv_freq_f32(1e7, 64)
        self.assertEqual(len(inv), 32)
        self.assertEqual(inv[0], 1.0)
        self.assertEqual(inv[4], 0.1333521455526352)


if __name__ == "__main__":
    unittest.main()

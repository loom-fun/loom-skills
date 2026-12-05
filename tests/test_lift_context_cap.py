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


PINNED_1E7_64 = [
    1.0, 0.6042963862419128, 0.3651741147041321, 0.22067339718341827, 0.1333521455526352, 0.08058421313762665,
    0.04869674891233444, 0.029427269473671913, 0.017782792448997498, 0.010746077634394169, 0.006493815686553717,
    0.003924189601093531, 0.00237137358635664, 0.001433012424968183, 0.0008659642189741135, 0.0005232990370132029,
    0.00031622772803530097, 0.00019109527056571096, 0.0001154781857621856, 6.978304736549035e-05, 4.216964589431882e-05,
    2.548296470195055e-05, 1.5399262338178232e-05, 9.305718776886351e-06, 5.623412562272279e-06, 3.398207809368614e-06,
    2.053524667644524e-06, 1.240937535840203e-06, 7.498940703953849e-07, 4.531582646905008e-07, 2.738419198067277e-07,
    1.6548167991459195e-07]


class RopeInvFreq(unittest.TestCase):
    def test_correctly_rounded(self):
        """llama.cpp's f32 frequencies, each power rounded once from f64 (= glibc powf), whatever numpy's f32 power does on this host."""
        inv = formats.rope_inv_freq_f32(1e7, 64)   # the model with a lifted cap: base 1e7, 64 rotary dims
        self.assertEqual(inv, PINNED_1E7_64)   # checked against 60-digit decimal pow, each rounded once to f32


if __name__ == "__main__":
    unittest.main()

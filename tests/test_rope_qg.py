"""rope_qg.fuse (choice decode.attn.rope_qg): the q|gate split folds into the RoPE kernel only in the epochs whose split it
replaces. A split in the else branch of `scf.if %gemm` leaves the GEMM epochs on the plain kernel (their q / gate come from
the GEMM-epoch split or, under QG_SPLIT, the 256-row GEMM's epilogue, which never writes qg: the fused kernel read a stale qg
there); an unconditional split (@llm_verify) folds in every epoch."""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-port-llm", "starter"))
import rope_qg  # noqa: E402

KERNEL = """kernel.def export("g_qk_rope_store") @g_qk_rope_store(%tokens: index) {
} launch(%tokens_arg: index, %layer: index, %rope: i32, %context_arg: index, %pool_arg: index, %q: buffer, %k: buffer, %v: buffer) {
  %zero = index.constant 0 : offset
  %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x8x256xf32>
  %a = view.load %q_view[%token, %head, %dim] : view<[%tokens]x8x256xf32> -> f32
  %r1 = scalar.mulf %a, %a : f32
  view.store %r1, %q_view[%token, %head, %dim] : f32, view<[%tokens]x8x256xf32>
  kernel.return
}
"""
ROPE = ("kernel.launch @g_qk_rope_store[%t](%t, %layer_3, %rope_3, %context, %pool, %q, %k, %v) : "
        "[index](index, index, i32, index, index, buffer, buffer, buffer, buffer)")
QG = "kernel.launch @g_qk_rope_store_qg[%t](%t, %layer_3, %rope_3, %context, %pool, %qg, %q, %gate, %k, %v)"


def advance():
    return ("command.def public @llm_advance() {\n  scf.if %qgs_nhuge {\n    scf.if %gemm {\n"
            "      kernel.launch @g_split_qgate_lv[%t](%t, %qg, %q, %gate, %info) : [index](index, buffer, buffer, buffer, buffer)\n"
            f"    }} else {{\n      {rope_qg.SPLIT}\n    }}\n  }}\n  {ROPE}\n}}\n")


def verify():
    return f"command.def public @llm_verify() {{\n  {rope_qg.SPLIT}\n  {ROPE}\n}}\n"


class RopeQg(unittest.TestCase):
    def test_gemm_epochs_keep_the_plain_kernel(self):
        text, n = rope_qg.fuse(KERNEL + advance())
        self.assertEqual(n, 1)
        self.assertNotIn(rope_qg.SPLIT, text)
        self.assertIn(f"  scf.if %gemm {{\n    {ROPE}\n  }} else {{\n    {QG}", text)

    def test_unconditional_split_folds_everywhere(self):
        text, n = rope_qg.fuse(KERNEL + verify())
        self.assertEqual(n, 1)
        self.assertIn(f"\n  {QG}", text)
        self.assertNotIn("@g_qk_rope_store[", text.split("command.def")[1])

    def test_then_branch_split_is_not_folded(self):
        """A split in a then branch: folding would put the qg kernel in the epochs that did not split (inverted)."""
        src = (KERNEL + "command.def public @llm_advance() {\n  scf.if %qgs_nhuge {\n    scf.if %gemm {\n"
               f"      {rope_qg.SPLIT}\n    }} else {{\n    }}\n  }}\n  {ROPE}\n}}\n")
        text, n = rope_qg.fuse(src)
        self.assertEqual(n, 0)
        self.assertIn(rope_qg.SPLIT, text)
        self.assertNotIn("@g_qk_rope_store_qg[", text)


if __name__ == "__main__":
    unittest.main()

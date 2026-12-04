"""gen_llm.gemm_cat2 + gen_gemm.cat2 (choice prefill.gemm.cat2): two consecutive 256-row store GEMMs of the same activations (GDN
qkv | z, attention k | v) run as one `<K>_cat2` launch; the second %huge leaf is left empty, the other leaves and the matvecs keep their
launches, and the kernel selects weight / output / row stride per output tile."""
import ast
import os
import re
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STARTER = os.path.join(ROOT, "skills", "loom-port-llm", "starter")
SRC = os.path.join(STARTER, "gen_llm.py")
sys.path.insert(0, STARTER)
import gen_gemm  # noqa: E402

NAMES = ("_CAT2_LAUNCH", "_CAT2_GUARD", "_CAT2_BETWEEN", "gemm_cat2")


def load():
    tree = ast.parse(open(SRC).read())
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in NAMES)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in NAMES for t in n.targets))]
    assert len(body) == len(NAMES), [getattr(n, "name", None) for n in body]
    ns = {"re": re, "NVAL": {"%nC": 6144, "%nVD": 2048, "%nH": 1024}}
    exec(compile(ast.Module(body=body, type_ignores=[]), SRC, "exec"), ns)
    return ns


def block(n, w, y):
    ty = "[index, index](index, index, index, buffer, buffer, view<64xi8>, buffer)"
    return (f"  scf.if %mm {{\n    scf.if %big {{\n      scf.if %huge {{\n"
            f"        kernel.launch @g_gemm_f16_store_m256[%tp, {n}](%tp, %nH, {n}, %h16, %s_h, {w}, {y}) : {ty}\n"
            f"      }} else {{\n        kernel.launch @g_gemm_f16_store_m128[%tp, {n}](%tp, %nH, {n}, %h16, %s_h, {w}, {y}) : {ty}\n      }}\n"
            f"    }} else {{\n      kernel.launch @g_gemm_f16_store[%tp, {n}](%tp, %nH, {n}, %h16, %s_h, {w}, {y}) : {ty}\n    }}\n"
            f"    }} else {{\n    scf.if %single {{\n    }} else {{\n    }}\n    }}\n")


KERNEL = """kernel.def target(@rdna3) export("g_gemm_f16_store_m256") @g_gemm_f16_store_m256(%rows: index, %n: index) {
  %out_tiles = index.div %n, %tn : index
} launch(%rows_arg: index, %k_arg: index, %n_arg: index, %x: buffer, %scales: buffer, %w: buffer, %y: buffer) {
  %out_origin = index.mul %out_group, %tn : index
  %w_out_row_value = index.add %out_origin, %stage_row : index
  %w_out_row = index.assume %w_out_row_value [lt(%w_out_row_value, %n)] : index
  %dqa_view = buffer.view %w[%dqa_origin] : buffer -> view<8xi32>
  %y_layout = encoding.layout.strided [%n, %c1] : encoding<layout>
  %tile_first = index.madd %row_origin, %n, %out_origin : index
  %y_view = buffer.view %y[%tile_offset] : buffer -> view<256x128xf32, %y_layout>
}
"""
PROGRAM = KERNEL + "command.def public @llm_advance() launch() {\n" + block("%nC", "%wqkv_0", "%gq") + block("%nVD", "%wz_0", "%gz") + "}\n"


class Cat2(unittest.TestCase):
    def test_pair_becomes_one_launch(self):
        ns = load()
        out, n = ns["gemm_cat2"](PROGRAM)
        self.assertEqual(n, 1)
        self.assertIn("kernel.launch @g_gemm_f16_store_m256_cat2[%tp, %ncat2_0](%tp, %nH, %ncat2_0, %h16, %s_h, %wqkv_0, %gq, %wz_0, %gz, %nC)", out)
        self.assertIn("%ncat2_0 = index.constant 8192 : index", out)
        self.assertEqual(ns["NVAL"]["%ncat2_0"], 8192)                       # m256_order sees the combined width
        self.assertNotIn("@g_gemm_f16_store_m256[", out)
        self.assertEqual(out.count("@g_gemm_f16_store_m128["), 2)            # the other epoch shapes keep both launches
        self.assertIn('export("g_gemm_f16_store_m256_cat2")', out)

    def test_different_inputs_are_not_paired(self):
        text = PROGRAM.replace("(%tp, %nH, %nVD, %h16, %s_h, %wz_0", "(%tp, %nH, %nVD, %o16, %s_o, %wz_0")
        self.assertEqual(load()["gemm_cat2"](text), (text, 0))

    def test_kernel_selects_per_output_tile(self):
        k = gen_gemm.cat2(KERNEL)
        self.assertIn('export("g_gemm_f16_store_m256_cat2")', k)
        self.assertIn("%w: buffer, %y: buffer, %w2: buffer, %y2: buffer, %n1_arg: index) {", k)
        self.assertIn("%cat_w = scf.select %cat_b, %w2, %w : buffer", k)
        self.assertIn("buffer.view %cat_w[%dqa_origin]", k)
        self.assertIn("buffer.view %cat_y[%tile_offset]", k)
        self.assertIn("strided [%cat_n, %c1]", k)
        self.assertIn("[lt(%w_out_row_value, %cat_n)]", k)
        self.assertNotIn("%w[", k)


if __name__ == "__main__":
    unittest.main()

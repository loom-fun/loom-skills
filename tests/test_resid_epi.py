"""gen_llm.resid_epi (choice prefill.fuse.resid_epi): an output GEMM accumulates into the residual stream only when the
g_post_add_norm_rs_live[_noh]_lv of its %y is the next block. A drafter-tapped layer's FFN down feeds g_post_add_norm_lv
(under %gemm) first: it keeps its store, and the next layer's ssm_out GEMM (whose block closes with a misindented else) is the
one rewritten - before, the down GEMM took the acc and 256-token epochs skipped ssm_out (and its weight)."""
import ast
import os
import re
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "skills", "loom-port-llm", "starter", "gen_llm.py")


def load_resid_epi():
    tree = ast.parse(open(SRC).read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "resid_epi")
    ns = {"re": re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), SRC, "exec"), ns)
    return ns["resid_epi"]


TY = "[index, index](index, index, index, buffer, buffer, view<64xi8>, buffer)"


def gemm_block(w, src, misindent):
    e = "    } else {" if misindent else "  } else {"
    c = "    }" if misindent else "  }"
    return (f"  scf.if %mm {{\n    scf.if %huge {{\n      kernel.launch @g_gemm_f16_store_m256[%tp, %nH](%tp, %nK, %nH, {src}, %s, {w}, %y) : {TY}\n"
            f"    }} else {{\n      kernel.launch @g_gemm_f16_store[%tp, %nH](%tp, %nK, %nH, {src}, %s, {w}, %y) : {TY}\n    }}\n"
            f"{e}\n    kernel.launch @g_mv_f16_r1[%nH, %t](%nH, %t, %zero_i32, %o, {w}, %y) : {TY}\n{c}\n")


def norm_block(n):
    return (f"  scf.if %mm {{\n    kernel.launch @g_post_add_norm_rs_live_noh_lv[%t](%t, %info, %y, {n}, %x, {n}, %h, %s_h, %h16) : "
            f"[index](index, buffer, buffer, view<1024xf32>, buffer)\n  }} else {{\n"
            f"    kernel.launch @g_post_add_norm[%t](%t, %y, {n}, %x, {n}, %h) : [index](index, buffer)\n  }}\n")


PROGRAM = ("command.def public @llm_advance() {\n"
           "  // ---- layer 3 (attention)\n" + gemm_block("%wo_3", "%o16", False) + norm_block("%ffn_norm_3")
           + gemm_block("%w_down_3", "%f16", True)
           + "  %next_norm_3 = command.parameter %weights, \"n\" : view<1024xf32>\n"
           "  scf.if %gemm {\n    kernel.launch @g_post_add_norm_lv[%t](%t, %y, %ffn_norm_3, %x, %next_norm_3, %h, %info) : [index](index)\n"
           "  } else {\n    kernel.launch @g_post_add_norm[%t](%t, %y, %ffn_norm_3, %x, %next_norm_3, %h) : [index](index)\n  }\n"
           "  kernel.launch @g_dfl_tap[%t](%t, %tap_slot_0, %x, %features) : [index](index, index, buffer, buffer)\n"
           "  // ---- layer 4 (gated delta-net)\n"
           "  scf.if %mm {\n    kernel.launch @g_row_scale_f16_live_lv[%t](%t, %info, %nH, %h, %s_h, %h16) : [index](index)\n  }\n"
           + gemm_block("%wout_4", "%o16", True) + norm_block("%ffn_norm_4")
           + "}\n")


class ResidEpi(unittest.TestCase):
    def test_tapped_layer(self):
        text, n, fmts = load_resid_epi()(PROGRAM)
        self.assertEqual((n, fmts), (2, {"f16"}))
        acc = re.findall(r"g_gemm_f16_acc_m256\[[^\]]*\]\([^)]*, (%w\w+), %x\)", text)
        self.assertEqual(acc, ["%wo_3", "%wout_4"])   # the tapped layer's down GEMM keeps its store
        self.assertIn("%w_down_3, %y)", text)
        # 256-token epochs still run layer 4's ssm_out GEMM: it is not inside the %huge norm's else branch
        i = text.index("%wout_4, %x)")
        self.assertLess(text.rindex("// ---- layer 4", 0, i), i)
        self.assertGreater(text.index("scf.if %huge {\n    kernel.launch @g_add_norm_rs_live_noh_lv", text.index("// ---- layer 4")), i)


if __name__ == "__main__":
    unittest.main()

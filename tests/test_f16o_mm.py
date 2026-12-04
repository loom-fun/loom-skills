"""f16o_fuse.fuse(gfx11=True, mm=True) (choice prefill.gemm.m256_f16o_mm): the row scale under `scf.if %mm { RS }` with no else
branch (F16 weights, the 1B F16 node's @llm_advance) moves into the GEMM leaves and the _m256 swiglu leaf writes f16 + scales."""
import sys
import unittest
from pathlib import Path

STARTER = Path(__file__).resolve().parents[1] / "skills" / "loom-port-llm" / "starter"
sys.path.insert(0, str(STARTER))
import f16o_fuse  # noqa: E402

W = "view<7340032xi8>"
SIG = f"[index, index](index, index, index, buffer, buffer, {W}, {W}, buffer)"
PROGRAM = f'''command.def public @llm_advance() launch() {{
  scf.if %mm {{
    scf.if %big {{
      scf.if %huge {{
        kernel.launch @g_gemm_f16_swiglu_m256[%tp, %nF](%tp, %nH, %nF, %h16, %s_h, %wg, %wu, %f) : {SIG}
      }} else {{
        kernel.launch @g_gemm_f16_swiglu_m128[%tp, %nF](%tp, %nH, %nF, %h16, %s_h, %wg, %wu, %f) : {SIG}
      }}
    }} else {{
      kernel.launch @g_gemm_f16_swiglu[%tp, %nF](%tp, %nH, %nF, %h16, %s_h, %wg, %wu, %f) : {SIG}
    }}
  }} else {{
    kernel.launch @g_mv_f16_k1024_swiglu_r1[%nF, %t](%nF, %t, %z, %h, %wg, %wu, %f) : [index, index](index, index, i32, buffer, {W}, {W}, buffer)
  }}
  scf.if %mm {{
    kernel.launch @g_row_scale_f16_live_lv[%t](%t, %info, %nF, %f, %s_f, %f16) : [index](index, buffer, index, buffer, buffer, buffer)
  }}
}}
'''


class F16oMm(unittest.TestCase):
    def test_mm_row_scale_without_else_is_fused(self):
        out, n = f16o_fuse.fuse(PROGRAM, gfx11=True, mm=True)
        self.assertEqual(n, 1)
        self.assertIn("@g_gemm_f16_swiglu_m256_f16o[%tp, %nF](%tp, %nH, %nF, %h16, %s_h, %wg, %wu, %f16, %s_f)", out)
        self.assertEqual(out.count("@g_row_scale_f16_live_lv"), 2)          # the m128 and 64-row leaves keep it; the m256 leaf writes it

    def test_legacy_leaves_the_mm_form_alone(self):
        self.assertEqual(f16o_fuse.fuse(PROGRAM, gfx11=True), (PROGRAM, 0))


if __name__ == "__main__":
    unittest.main()

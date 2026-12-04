"""gen_gdn_ab with F16 alpha/beta weights (choice prefill.gdn.ab_wmma on F16 GGUFs): a one-slot kernel for HV <= 32 that stages the
weights as stored, and fuse() rewriting the f16 matvecs while keeping the beta block's `scf.if %gemm { } else {` shape."""
import sys
import unittest
from pathlib import Path

STARTER = Path(__file__).resolve().parents[1] / "skills" / "loom-port-llm" / "starter"
sys.path.insert(0, str(STARTER))
import gen_gdn_ab  # noqa: E402

V = "view<32768xi8>"
SIG = f"[index, index](index, index, i32, buffer, {V}, buffer)"
PROGRAM = f'''command.def public @llm_advance() launch() {{
  %gemm = index.cmp uge, %t, %c64 : index
  scf.if %gemm {{
    kernel.launch @g_mv_f16_k1024_t4[%nHV, %t](%nHV, %t, %zero_i32, %h, %walpha_0, %galpha) : {SIG}
  }} else {{
    kernel.launch @g_mv_f16_k1024_r1[%nHV, %t](%nHV, %t, %zero_i32, %h, %walpha_0, %galpha) : {SIG}
  }}
  scf.if %gemm {{
    kernel.launch @g_mv_f16_k1024_t4[%nHV, %t](%nHV, %t, %zero_i32, %h, %wbeta_0, %gbeta) : {SIG}
  }} else {{
    kernel.launch @g_mv_f16_k1024_r1[%nHV, %t](%nHV, %t, %zero_i32, %h, %wbeta_0, %gbeta) : {SIG}
  }}
}}
'''


class GdnAbF16(unittest.TestCase):
    def test_one_slot_f16_kernel(self):
        k = gen_gdn_ab.kernel(1024, 16, "f16")
        self.assertIn('export("g_gemm_ab_f16w")', k)
        self.assertIn("%w0_sr = index.assume", k)                     # WR = 32 stacked rows: one staging slot
        self.assertNotIn("%s1_row", k)
        self.assertNotIn("vector.fptrunc", k)                         # staged as stored
        self.assertIn("view<16x1024xf16>", k)

    def test_two_slot_f32_kernel_keeps_its_form(self):
        k = gen_gdn_ab.kernel(4096, 64, "f32")
        self.assertIn("%s1_row", k)
        self.assertIn("vector.fptrunc", k)

    def test_fuse_f16_keeps_the_beta_block_shape(self):
        out, n = gen_gdn_ab.fuse(PROGRAM)
        self.assertEqual(n, 1)
        self.assertIn(f"kernel.launch @g_gemm_ab_f16w[%tp](%tp, %h16, %s_h, %walpha_0, %wbeta_0, %galpha, %gbeta) : "
                      f"[index](index, buffer, buffer, {V}, {V}, buffer, buffer)", out)
        self.assertIn("  scf.if %gemm {\n  } else {\n    kernel.launch @g_mv_f16_k1024_r1[%nHV, %t](%nHV, %t, %zero_i32, %h, %wbeta_0", out)
        self.assertNotIn("@g_mv_f16_k1024_t4", out)


if __name__ == "__main__":
    unittest.main()

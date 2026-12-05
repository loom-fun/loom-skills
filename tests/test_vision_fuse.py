"""Choices vision.fuse / vision.gemm.m128 (VISION_FUSE / VISION_GEMM_M128): the minicpmv4_7 encoder with LayerNorm straight
into the row-scaled GEMM operand (gen_vision.norm_scale), the bias / GELU / residual add in the GEMM epilogue
(gen_vision.gemm_epi) and the FFN zero-padded to a 128 multiple. Legacy (unset) keeps the plan; fused, a SigLIP layer is
2 norm_scale + 2 row scales + 6 GEMMs + attention and no bias_act / add launch."""
import glob
import importlib.util
import os
import re
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
V = os.path.join(ROOT, "skills", "loom-port-llm", "starter", "vision")
sys.path.insert(0, V)
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-kb"))
MMPROJ = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--openbmb--MiniCPM-V-4.7-1B-gguf/snapshots/*/mmproj-model-f16.gguf"))
ENV = ("VISION_FUSE", "VISION_GEMM_M128", "VISION_ATTN_KB", "VISION_ATTN_WMMA")


class Kernels(unittest.TestCase):
    def setUp(self):
        import gen_vision
        self.G = gen_vision

    def test_epilogue_order(self):
        """bias then activation after the row inverse scale; the residual add is old + that (ew add's x + y)."""
        n, s = self.G.gemm_epi("bf16", 1152, 1152, "bias_acc", 64)
        self.assertEqual(n, "v_gemm_bf16_bias_acc_m64_1152x1152")
        self.assertIn("%bias: buffer, %y: buffer) {", s)
        self.assertIn("%a0_b = vector.addf %a0, %bf0 : vector<8xf32>", s)
        self.assertRegex(s, r"= vector\.addf %old0, %a0_e : vector<8xf32>")
        n, s = self.G.gemm_epi("bf16", 1152, 1152, "bias_gelu_tanh", 128)
        self.assertIn("%v00_s_b = vector.addf %v00_s, %bf0 : vector<8xf32>", s)
        self.assertIn("%v00_e = vector.divf %v00_s_b, %v00_e_den : vector<8xf32>", s)
        self.assertIn("%v00 = vector.addf %v00_e, %zero8 : vector<8xf32>", s)

    def test_edges(self):
        n, s = self.G.gemm_epi("bf16", 1152, 4304, "bias_gelu_tanh", 64, NP=4352)
        self.assertEqual(n, "v_gemm_bf16_bias_gelu_tanh_m64_1152x4304_n4352")
        self.assertIn("%n = index.constant 4352 : index", s)
        self.assertIn("%w_out_cl = index.min %w_out_row, %w_nlast : index", s)
        self.assertIn("scf.select %w_row_live, %deq0, %w_zero16 : vector<16xf16>", s)
        self.assertIn("%bt_nreal = index.constant 4304 : index", s)
        n, s = self.G.gemm_epi("bf16", 4352, 1152, "bias_acc", 128, KW=4304)
        self.assertIn("%row_bytes = index.constant 8608 : offset", s)
        self.assertGreaterEqual(len(re.findall(r"index\.min %wcol_\d+_\d+\w*_raw, %kw_last16", s)), 3)
        self.assertIn('export("v_gemm_bf16_bias_acc_m128_4304x1152_k4352_rdna4")', s)

    def test_norm_scale(self):
        n, s = self.G.norm_scale(1152, 1e-6)
        self.assertEqual(n, "v_norm_ln_scale_1152")
        self.assertIn("%b: buffer, %scales: buffer, %x16: buffer) {", s)
        self.assertIn("%maximum = kernel.workgroup.reduce<maxnumf> %m_local : f32", s)
        self.assertNotIn("%y_view", s)
        n, s = self.G.row_scale_vec(4352)
        self.assertIn("%k = index.constant 4352 : index", s)
        self.assertIn("vector<8xf32> to vector<8xf16>", s)

    def test_choices(self):
        import choices
        self.assertEqual(choices.CHOICES["vision.fuse"].env, "VISION_FUSE")
        self.assertEqual(choices.CHOICES["vision.gemm.m128"].env, "VISION_GEMM_M128")
        self.assertFalse(choices.CHOICES["vision.fuse"].legacy)


@unittest.skipUnless(MMPROJ and importlib.util.find_spec("gguf"), "needs the MiniCPM-V-4.7-1B mmproj in the HF cache and the gguf package")
class Plan(unittest.TestCase):
    def plan(self, **env):
        import encoder
        old = {k: os.environ.pop(k, None) for k in ENV}
        try:
            os.environ.update(env)
            c = encoder.config(MMPROJ[0])
            return c, encoder.build(c), encoder.buffer_exprs(c)
        finally:
            for k in ENV:
                os.environ.pop(k, None)
                if old[k] is not None:
                    os.environ[k] = old[k]

    def test_legacy(self):
        c, p, b = self.plan()
        names = [op[0] for op in p.ops]
        self.assertFalse([n for n in names if "norm_ln_scale" in n or "_bias_" in n and n.startswith("v_gemm")])
        self.assertEqual(b["f"], ("Tp", c["ffn"], 4))

    def test_fused(self):
        c, p, b = self.plan(VISION_FUSE="1", VISION_GEMM_M128="1")
        names = [op[0] for op in p.ops]
        self.assertFalse([n for n in names if n.startswith(("v_bias_", "v_ew_add"))], names)
        self.assertEqual(sum(n.startswith("v_norm_ln_scale_") for n in names), 2 * c["layers"] + 3)   # + merger ln1, ds_ln, input_norm
        self.assertIn("v_gemm_bf16_bias_gelu_tanh_m128_1152x4304_n4352", names)       # layers 0..ins on 128-row tiles
        self.assertIn("v_gemm_bf16_bias_acc_m64_4304x1152_k4352", names)              # the T/4-row layers on 64-row tiles
        self.assertEqual(b["f"], ("Tp", 4352, 4))
        self.assertGreaterEqual(b["x16"][1], 4352)
        _, p0, _ = self.plan()
        self.assertLess(len(p.ops), len(p0.ops) // 2)

    def test_attn_kb(self):
        """vision.attn.kb: the fused encoder's tile attention takes 64 keys per block."""
        _, p, _ = self.plan(VISION_FUSE="1", VISION_ATTN_WMMA="1", VISION_ATTN_KB="64")
        names = {op[0] for op in p.ops if op[0].startswith("v_mcv_attn_")}
        self.assertTrue(names and all(n.endswith("_wmma64") for n in names), names)


if __name__ == "__main__":
    unittest.main()

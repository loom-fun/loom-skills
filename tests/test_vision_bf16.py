"""Choices vision.bf16 / vision.bf16.bm / vision.bf16.fa (VISION_BF16 / VISION_BF16_BM / VISION_BF16_FA): the minicpmv4_7 SigLIP
layers on BF16 activations into BF16 WMMA (gen_vbf16): LayerNorm into BF16 rows, one q|k|v GEMM into f16 rows with q scaled,
the tile flash attention into BF16 rows, GELU output in BF16, no row-scale launch. Unset: the fused plan is unchanged."""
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
ENV = ("VISION_FUSE", "VISION_GEMM_M128", "VISION_ATTN_WMMA", "VISION_BF16", "VISION_BF16_BM", "VISION_BF16_FA")


class Kernels(unittest.TestCase):
    def setUp(self):   # the gfx11 kernels alone (the twins: Twins below)
        import gen_vbf16
        self.B = gen_vbf16
        self._r4 = os.environ.get("LOOM_RDNA4"); os.environ["LOOM_RDNA4"] = "0"

    def tearDown(self):
        os.environ.pop("LOOM_RDNA4")
        if self._r4 is not None:
            os.environ["LOOM_RDNA4"] = self._r4

    def test_bgemm_bf16_wmma(self):
        n, s = self.B.bgemm(1152, 1152, "bias_acc", 256)
        self.assertEqual(n, "v_bgemm_bias_acc_m256_1152x1152")
        self.assertEqual(s.count("vector.mma "), 4 * 4 * 4)   # 4 K slices x 4 row x 4 column fragments per wave
        self.assertNotIn("xf16", s)                            # BF16 operands only: no conversion, no row scale
        self.assertNotIn("%scales", s)
        self.assertIn("vector<16xbf16>, vector<16xbf16>, vector<8xf32>", s)
        self.assertRegex(s, r"%vr0c0_s = vector\.addf %vr0c0_old, %vr0c0_b : vector<8xf32>")

    def test_qkv_and_edges(self):
        n, s = self.B.bgemm(1152, 1152, "bias", 128, "f16", nw=3, qscale=0.125)
        self.assertEqual(n, "v_bgemm_bias_m128_1152x1152_w3_qs_f16")
        self.assertIn("%w0: buffer, %w1: buffer, %w2: buffer, %b0: buffer, %b1: buffer, %b2: buffer, %y: buffer", s)
        self.assertIn("%wsel2 = scf.select %is2, %w2, %wsel1 : buffer", s)
        self.assertIn("%qs = scf.select %is_q, %qs_c, %one_f : f32", s)
        self.assertIn("vector<8xf32> to vector<8xf16>", s)
        n, s = self.B.bgemm(1152, 4304, "bias_gelu_tanh", 256, "bf16", NP=4352)
        self.assertIn("%w_row_cl = index.min %w_row_raw, %w_nlast : index", s)
        self.assertIn("vector.select %elv0, %vr0c0_a, %zero8", s)   # columns past N exactly 0 after GELU
        n, s = self.B.bgemm(4352, 1152, "bias_acc", 64, KW=4304)
        self.assertIn("%kw_last = index.constant 4288 : index", s)
        self.assertIn("%wcc1p = index.min %wcr1p, %kw_last : index", s)   # 16-value halves: a real column never moves
        self.assertIn("view<1152x4304xbf16>", s)

    def test_fa(self):
        n, s = self.B.fa(72, 16, 3456, QW=128, KB=64)
        self.assertEqual(n, "v_mcv_fa_72x16_s3456_q128_k64")
        self.assertEqual(s.count("vector.mma "), 2 * 4 * 5)      # S^T and O^T: 4 key fragments x 5 head-dim fragments
        self.assertIn("kernel.subgroup.shuffle<xor>", s)
        self.assertIn("view<[%tokens]x1152xbf16>", s)
        self.assertNotRegex(s, r"oc4_[4-7]_c = ")                  # head dims 72..79 (padding) are never stored

    def test_norm(self):
        n, s = self.B.norm_bf16(1152, 1e-6)
        self.assertEqual(n, "v_norm_ln_bf16_1152")
        self.assertIn("vector<32xf32> to vector<32xbf16>", s)

    def test_choices(self):
        import choices
        self.assertEqual(choices.CHOICES["vision.bf16"].env, "VISION_BF16")
        self.assertFalse(choices.CHOICES["vision.bf16"].legacy)
        self.assertEqual(choices.CHOICES["vision.bf16.bm"].legacy, "256,128,128,64")
        self.assertEqual(choices.CHOICES["vision.bf16.fa"].legacy, "128,64,64,32")


class Twins(unittest.TestCase):
    """The gfx12 twins K_rdna4: vector<8x...> operands (lane l holds k = 8 (l / 16) + j), the same launch signature; in fa the
    S^T result is the P^T operand (no shuffles), and output element i is head dim 16 d + 8 (l / 16) + i."""
    def setUp(self):
        import gen_vbf16
        self.B = gen_vbf16
        self._r4 = os.environ.get("LOOM_RDNA4"); os.environ["LOOM_RDNA4"] = "1"

    def tearDown(self):
        os.environ.pop("LOOM_RDNA4")
        if self._r4 is not None:
            os.environ["LOOM_RDNA4"] = self._r4

    def test_bgemm_twin(self):
        n, s = self.B.bgemm(4352, 1152, "bias_acc", 128, KW=4304)
        g11, g12 = s.split("kernel.def target(@rdna4) ")
        self.assertIn(f'export("{n}_rdna4") @{n}_rdna4(%rows: index, %n: index)', g12)
        self.assertEqual(g11.split("launch(", 1)[1].split(")", 1)[0], g12.split("launch(", 1)[1].split(")", 1)[0])
        self.assertEqual(g12.count("vector.mma "), g11.count("vector.mma "))
        self.assertIn(": vector<8xbf16>, vector<8xbf16>, vector<8xf32>", g12)
        self.assertNotIn("vector<16xbf16>, vector<16xbf16>, vector<8xf32>", g12)
        self.assertRegex(g12, r"%fh0_0 = index.add %fk0, %lane_h8 : index")

    def test_fa_twin(self):
        n, s = self.B.fa(72, 16, 3456, QW=128, KB=64)
        g11, g12 = s.split("kernel.def target(@rdna4) ")
        self.assertIn(f'export("{n}_rdna4")', g12)
        self.assertIn("kernel.subgroup.shuffle<xor> %pi0_0", g11)
        self.assertNotIn("%pi0_0", g12)                                    # P^T = the S^T result as it is
        self.assertIn("%pt0_h = vector.fptrunc %p0 : vector<8xf32> to vector<8xf16>", g12)
        self.assertIn("%row_off = vector.iota %lh32 step %one_i32", g12)   # key 8 (l / 16) + i
        self.assertIn("%qm4 = scf.select %hi_half, %z8h, %qraw4 : vector<8xf16>", g12)   # dims 72..79 zero
        self.assertIn("%oc4_7_c = index.constant 71 : index", g12)          # dims 64..71 in the lower lane half only
        self.assertNotIn("vector<16xf16>, vector<16xf16>, vector<8xf32>", g12)


@unittest.skipUnless(MMPROJ and importlib.util.find_spec("gguf"), "needs the MiniCPM-V-4.7-1B mmproj in the HF cache and the gguf package")
class Plan(unittest.TestCase):
    def plan(self, **env):
        import encoder
        import gen_component
        old = {k: os.environ.pop(k, None) for k in ENV}
        try:
            os.environ.update(env)
            c = encoder.config(MMPROJ[0])
            return c, encoder.build(c), encoder.buffer_exprs(c), gen_component.mcv_prelude(c)
        finally:
            for k in ENV:
                os.environ.pop(k, None)
                if old[k] is not None:
                    os.environ[k] = old[k]

    def test_off_is_fused_plan(self):
        _, p0, b0, pre0 = self.plan(VISION_FUSE="1", VISION_GEMM_M128="1", VISION_ATTN_WMMA="1")
        _, p1, b1, pre1 = self.plan(VISION_FUSE="1", VISION_GEMM_M128="1", VISION_ATTN_WMMA="1", VISION_BF16_BM="128,128,128,128")
        self.assertEqual(p0.ops, p1.ops)
        self.assertEqual(b0, b1)
        self.assertEqual(pre0, pre1)
        self.assertNotIn("T1q", pre0)

    def test_bf16(self):
        c, p, b, pre = self.plan(VISION_FUSE="1", VISION_GEMM_M128="1", VISION_ATTN_WMMA="1", VISION_BF16="1")
        names = [op[0] for op in p.ops]
        L = c["layers"]
        self.assertEqual(sum(n.startswith("v_norm_ln_bf16_") for n in names), 2 * L + 1)   # + the merger's ds_ln
        self.assertEqual(sum(n.startswith("v_mcv_fa_") for n in names), L)
        self.assertEqual(sum(n.startswith("v_bgemm_") for n in names), 4 * L + 2)          # + the merger's ds_ffn up / down
        self.assertEqual(sum(n.startswith("v_row_scale") for n in names), 2)   # the merger out and the projector down only
        E, DF = c["E"], c["ds_ffn"]; DP = -(-DF // 128) * 128
        self.assertIn(f"v_bgemm_bias_gelu_tanh_m128_{4 * E}x{DF}_n{DP}_bf16", names)
        self.assertIn(f"v_bgemm_bias_m128_{DF}x{E}_k{DP}", names)
        self.assertEqual(b["xm"], ("Tp", 2 * E, 2))
        self.assertIn("v_bgemm_bias_m256_1152x1152_w3_qs_f16", names)            # T rows on 256-row tiles
        self.assertIn("v_bgemm_bias_acc_m64_4304x1152_k4352", names)             # T1 rows, narrow output on 64-row tiles
        self.assertIn("v_mcv_fa_72x16_s3456_q64_k32", names)
        self.assertEqual(b["qkvh"], ("Tp", 3 * c["E"], 2))
        self.assertEqual(b["fb"], ("Tp", 4352, 2))
        self.assertIn("%T1q = index.mul %T1q_t, %c128 : index", pre)
        t1 = [op for op in p.ops if op[0] == "v_bgemm_bias_acc_m64_4304x1152_k4352"]
        self.assertTrue(all(op[1][0] == ("S", "T1q") for op in t1))

    def test_non_bf16_weights_keep_the_fused_plan(self):
        """vision.bf16 on an mmproj whose layer matrices are not BF16 (an F16 or quantized export): the BF16 GEMMs would misread
        them, so the choice does not apply and the plan is the fused one."""
        import encoder
        env = dict(VISION_FUSE="1", VISION_GEMM_M128="1", VISION_ATTN_WMMA="1")
        c, _, _, _ = self.plan(**env)
        self.assertTrue(encoder.bf16_weights(c))
        for fmt, typ in (("f16", "F16"), ("q8_0", "Q8_0")):
            old = {k: os.environ.pop(k, None) for k in ENV}
            try:
                os.environ.update(env, VISION_BF16="1")
                c2 = encoder.config(MMPROJ[0])
                c2["fmt"] = fmt
                for n, t in c2["tensors"].items():
                    if t["type"] == "BF16":
                        t["type"] = typ
                self.assertFalse(encoder.bf16(c2), fmt)
                if fmt == "f16":   # an F16 export builds the fused plan it builds without the choice
                    with_bf16 = encoder.build(c2).ops
                    os.environ.pop("VISION_BF16")
                    self.assertEqual(with_bf16, encoder.build(c2).ops)
                    os.environ["VISION_BF16"] = "1"
                c3 = encoder.config(MMPROJ[0])   # only one layer matrix in another format is enough to fall back
                c3["tensors"]["v.blk.3.attn_q.weight"]["type"] = typ
                self.assertFalse(encoder.bf16(c3), fmt)
            finally:
                for k in ENV:
                    os.environ.pop(k, None)
                    if old[k] is not None:
                        os.environ[k] = old[k]

    def test_tiles_and_fa(self):
        _, p, _, _ = self.plan(VISION_FUSE="1", VISION_BF16="1", VISION_BF16_BM="128,256,64,128", VISION_BF16_FA="64,32,128,64")
        names = set(op[0] for op in p.ops)
        self.assertIn("v_bgemm_bias_m128_1152x1152_w3_qs_f16", names)
        self.assertIn("v_bgemm_bias_acc_m256_4304x1152_k4352", names)
        self.assertIn("v_bgemm_bias_m64_1152x1152_w3_qs_f16", names)
        self.assertEqual({n for n in names if n.startswith("v_mcv_fa_")}, {"v_mcv_fa_72x16_s3456_q64_k32", "v_mcv_fa_72x16_s3456_q128_k64"})


if __name__ == "__main__":
    unittest.main()

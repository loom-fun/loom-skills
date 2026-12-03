"""CPU checks of the head_dim 64 flash attention's generator and encoder wiring (choice vision.attn.flash64)."""

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gen_vision as G
import encoder as E
import gen_component as C

BLOCK = ("ln1", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm",
         "attn_out", "attn_post_norm", "ln2", "ffn_gate", "ffn_up", "ffn_down", "ffn_post_norm")


def gemma4v(E_, NH, layers=2):
    names = ["v.patch_embd.weight", "v.position_embd.weight", "mm.input_projection.weight"]
    names += [f"v.blk.{i}.{n}.weight" for i in range(layers) for n in BLOCK]
    return dict(family="gemma4v", E=E_, NH=NH, D=64, ffn=4 * E_, patch=16, eps=1e-6, out=2048, out_row=2048, layers=layers,
                merge=3, pos_n=64, mean=[0.5] * 3, std=[0.5] * 3, deepstack=[],
                tensors={n: dict(type="F16", shape=[E_, E_], bytes=2 * E_ * E_) for n in names})


def attn_ops(plan):
    return [(name, [a[1] for a in args if a[0] == "B"]) for name, _, args in plan.ops if name.startswith("v_attn")]


class FlashSourceTests(unittest.TestCase):
    def test_flash_kernel_tiles_queries_and_keys(self):
        for NH, S, OQ in ((16, 1024, 0), (12, 768, 0), (16, 3072, 0)):
            with self.subTest(NH=NH, S=S):
                name, source = G.attention_flash64(NH, S, 0.125, OQ)
                self.assertEqual(name, f"v_attn_64x{NH}_s{S}_{OQ}_kv16")
                self.assertIn("vector.mma", source)
                self.assertIn(f"%heads = index.constant {NH} : index", source)
                self.assertIn("%cKT = index.constant 64 : index", source)
                self.assertIn(f"%qv = buffer.view %q[%zero] : buffer -> view<[%tokens]x{S}xf32>", source)
                self.assertIn(f"%kv = buffer.view %k[%zero] : buffer -> view<[%tokens]x{64 * NH}xf16>", source)
                self.assertNotIn("$", source)

    def test_pack_reads_fused_offsets(self):
        name, source = G.attention_pack_kv_f16(1024, 3072, 1024, 2048)
        self.assertEqual(name, "v_attn_pack_kv_f16_1024_s3072_1024_2048")
        self.assertIn("view<[%tokens]x3072xf32>", source)
        self.assertIn("view<[%tokens]x1024xf16>", source)
        self.assertIn("%cok = index.constant 1024 : index", source)
        self.assertEqual(G.attention_pack_kv_f16(768)[0], "v_attn_pack_kv_f16_768")
        self.assertIn("%cWI = index.constant 192 : index", G.attention_pack_kv_f16(768)[1])

    def test_choice_off_keeps_the_plan(self):
        with patch.dict("os.environ", {"VISION_ATTN_FLASH64": "0", "VISION_ATTN_WMMA": "0"}):
            plan = E.build(gemma4v(768, 12))
            self.assertNotIn("k16", E.buffer_exprs(gemma4v(768, 12)))
        self.assertEqual(attn_ops(plan), [("v_attn_64x12_s768_0_0_0", ["q", "k", "v", "o"])] * 2)
        self.assertEqual(plan.rdna4_fallbacks, {})

    def test_encoder_packs_then_flash_with_rdna4_fallback(self):
        for wmma, alt in (("0", "v_attn_64x12_s768_0_0_0"), ("1", "v_attn_64x12_s768_full_wmma32_rdna4")):
            with self.subTest(wmma=wmma), patch.dict("os.environ", {"VISION_ATTN_FLASH64": "1", "VISION_ATTN_WMMA": wmma,
                                                                    "LOOM_RDNA4": "1"}):
                c = gemma4v(768, 12)
                plan = E.build(c)
                self.assertEqual(attn_ops(plan), [("v_attn_pack_kv_f16_768", ["k", "v", "k16", "v16"]),
                                                  ("v_attn_64x12_s768_0_kv16", ["q", "k16", "v16", "o"])] * 2)
                self.assertEqual(E.buffer_exprs(c)["k16"], ("Tp", 768, 2))
                self.assertEqual(len(plan.rdna4_fallbacks), 2)
                for start, (end, fallback) in plan.rdna4_fallbacks.items():
                    self.assertEqual(end - start, 2)
                    self.assertEqual(fallback[0], alt)
                    self.assertEqual([a[1] for a in fallback[2] if a[0] == "B"], ["q", "k", "v", "o"])
                program = C.encoder_program(c)   # two layers: the flash kernel is tagged once
                self.assertEqual(program.count('kernel.def target(@rdna3) export("v_attn_64x12_s768_0_kv16")'), 1)
                self.assertEqual(program.count(f"// dual-group: rdna4 kernel.launch @{alt}["), 2)
                self.assertEqual(program.count("// dual-group: end"), 2)
        with patch.dict("os.environ", {"VISION_ATTN_FLASH64": "1", "LOOM_RDNA4": "0"}):
            single = C.encoder_program(gemma4v(768, 12))
        self.assertNotIn("// dual-group:", single)
        self.assertNotIn("target(@rdna3)", single)

    def test_other_head_dims_keep_attn_full(self):
        c = dict(gemma4v(1152, 16), D=72)
        with patch.dict("os.environ", {"VISION_ATTN_FLASH64": "1"}):
            self.assertFalse(E.flash64(c))


if __name__ == "__main__":
    unittest.main()

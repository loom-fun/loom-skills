"""skills/loom-roofline/vision_roofline.py: the image TTFT floor per vision-gate image (the encoder over every tile + the
projector + the text prefill of the prompt). Its cases are the vision gate's images; the minicpmv4_7 plan matches the
port's slicing (overview + slices, patches and LLM rows per image); the floor is the sum of per-stage max(FLOPs/F, bytes/BW)."""
import glob
import importlib.util
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-roofline"))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts"))
MMPROJ = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--openbmb--MiniCPM-V-4.7-1B-gguf/snapshots/*/mmproj-model-f16.gguf"))


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("PIL", "numpy")), "needs PIL and numpy")
class Cases(unittest.TestCase):
    def test_cases_are_the_gate_images(self):
        import vision_roofline as VR
        import vision_golden
        imgs = vision_golden.builtin_images()
        for k, im in imgs.items():   # name -> (image, question)
            self.assertEqual(VR.CASES[k], im[0].size, k)

    def test_other_family_stops(self):
        import vision_roofline as VR
        with self.assertRaises(SystemExit):
            VR.tiles_of({"family": "gemma3"}, 640, 480)


@unittest.skipUnless(MMPROJ, "needs the MiniCPM-V-4.7-1B mmproj in the HF cache")
class MiniCPMV47(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import gguf  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("needs gguf")
        import vision_roofline as VR
        cls.VR = VR
        cls.c = VR.encoder_config(MMPROJ[0])

    def floor(self, case, P=None):
        return self.VR.image_floor(self.c, *self.VR.CASES[case], 43.8e12, 228e9, None, P)

    def test_plans(self):
        s, p = self.floor("shapes"), self.floor("photo")
        self.assertEqual((s["slices"], s["patches"], s["rows"]), (2, [1008, 1120, 1120], 208))
        self.assertEqual((p["slices"], p["patches"], p["rows"]), (4, [1008] * 5, 325))

    def test_floor_is_the_stage_sum(self):
        s = self.floor("shapes")
        self.assertAlmostEqual(s["ttft_ms"], sum(x["ms"] for x in s["stages"]), places=1)
        # ~1.5 TFLOP of encoder work for 3248 patches through a 27-layer 1152-wide SigLIP: compute bound, 30-40 ms at 43.8 TFLOP/s
        self.assertTrue(1400 < s["encoder_gflop"] < 1700, s["encoder_gflop"])
        self.assertTrue(30 < s["encoder_ms"] < 40, s["encoder_ms"])
        self.assertGreater(self.floor("photo")["encoder_ms"], s["encoder_ms"])


if __name__ == "__main__":
    unittest.main()

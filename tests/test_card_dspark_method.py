"""render_card: a DSpark drafter (dspark-*.gguf on Loom's DFlash path) is the method llama.cpp calls draft-dspark, so a card
whose llama.cpp baseline runs --spec-type draft-dspark states the same drafting choice on both engines."""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card"))
import render_card  # noqa: E402


class DsparkMethod(unittest.TestCase):
    def test_dspark_drafter_matches_llama_draft_dspark(self):
        drafter = "openbmb/MiniCPM-V-4.7-1B-gguf / dspark-MiniCPM-V-4_7-1B-F16.gguf"
        self.assertEqual(render_card.loom_method(("dflash", 2), drafter), "DSpark")
        args = "-ngl 99 --spec-type draft-dspark --spec-draft-model x.gguf --spec-draft-n-max 15"
        self.assertEqual(render_card.llama_draft(args), ("DSpark", 15))

    def test_dflash_drafter_stays_dflash(self):
        self.assertEqual(render_card.loom_method(("dflash", 3), "z-lab/Qwen3-8B-DFlash / model.gguf"), "DFlash")
        self.assertEqual(render_card.loom_method(("mtp", 1), None), "MTP")
        self.assertIsNone(render_card.loom_method(None, None))


if __name__ == "__main__":
    unittest.main()

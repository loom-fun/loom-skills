"""The card's roofline (make_info.py roofline) counts the bytes the shipped head reads: with decode.head.screen a decoded token
reads the head's Q8_0 screen (34 bytes per 32 values) plus the few F16 rows the exact refine re-reads, not the whole F16 head.
Every package without the choice keeps its shape (and so its ceilings) exactly."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/loom-benchmark/scripts/card"))
import make_info  # noqa: E402

ROWS, HIDDEN = 248094, 1024   # the 1B DSpark card's untied F16 head
HEAD = ROWS * HIDDEN * 2
TRUNK = 997_225_728


def shape():
    return {"geo": {"hidden": HIDDEN, "n_exp": 0}, "wb": TRUNK + HEAD, "head": HEAD, "head_params": ROWS * HIDDEN, "params": 1, "detail": {}}


def cfg(screen):
    return {"resolved": {"choices": {"decode.head.screen": {"value": screen, "from": "model/x"}}}}


class ScreenedHead(unittest.TestCase):
    def test_screen_counts_q8_copy_and_refine_rows(self):
        m = make_info.screened_head(shape(), cfg(True))
        screen = ROWS * HIDDEN * 34 / 32 + make_info.SCREEN_REFINE_ROWS * HIDDEN * 2
        self.assertEqual(m["head"], screen)
        self.assertEqual(m["wb"], TRUNK + screen)
        self.assertAlmostEqual(m["wb"] / 1e9, 1.267, places=3)   # was 1.505 GB per token with the whole F16 head

    def test_without_the_choice_the_shape_is_unchanged(self):
        for c in ({}, cfg(False), {"resolved": {"choices": {}}}):
            self.assertEqual(make_info.screened_head(shape(), c), shape())

    def test_a_head_already_at_or_below_q8_is_unchanged(self):
        m = dict(shape(), wb=TRUNK + ROWS * HIDDEN * 34 // 32, head=ROWS * HIDDEN * 34 // 32)   # a Q8_0 head: no screen saving
        self.assertEqual(make_info.screened_head(m, cfg(True)), m)


if __name__ == "__main__":
    unittest.main()

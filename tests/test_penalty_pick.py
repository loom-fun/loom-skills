"""make_kernel_tests.py's penalties case (penalty_pick.clear_greedy): an exact tie through the same penalty arithmetic is a
case (its expected token is the lowest tied id, so a kernel that picks another tied id fails it); a tie or near tie that
float32 penalties could break another way is not (other inputs are drawn)."""
import os
import sys
import unittest

try:
    import numpy as np
except ModuleNotFoundError:   # Windows CI has no numpy: the module skips itself
    raise unittest.SkipTest("numpy")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "skills", "loom-port-llm", "starter"))
from penalty_pick import clear_greedy  # noqa: E402


def penalize(raw, window, presence=0.0, frequency=0.0, repeat=1.0):   # llama.cpp's penalties (make_kernel_tests.penalize_ref)
    out = np.asarray(raw, np.float64).copy()
    ids, counts = np.unique(np.asarray(window), return_counts=True)
    for t, c in zip(ids, counts):
        y = out[t]
        y = y * repeat if y <= 0 else y / repeat
        out[t] = y - c * frequency - presence
    return out


class ClearGreedy(unittest.TestCase):
    def pick(self, raw, window, presence=0.0, frequency=0.0, repeat=1.0):
        raw = np.asarray(raw, np.float32)
        return clear_greedy(penalize(raw, window, presence, frequency, repeat), raw, np.asarray(window), frequency, True)

    def test_same_arithmetic_tie_is_a_case(self):
        """Three ids at raw 6.5, all in the window, repeat penalty only: the case expects the lowest tied id; a kernel that
        breaks the tie by the highest id (or any other) gives another token and fails it."""
        raw = [0.0, 6.5, 1.0, 6.5, 6.5, 2.0]
        want = self.pick(raw, [1, 3, 4, 5], repeat=1.3)
        self.assertEqual(want, 1)
        self.assertNotEqual(want, 4)   # the highest tied id: a kernel picking it fails the case

    def test_every_tied_id_is_checked(self):
        """Ids 1 and 2 tie through the same arithmetic (raw 6.5, in the window, presence 0.5: 6.0), and id 4 ties them
        exactly through other arithmetic (raw 6.0, outside the window): rejected, since float32 penalties could put 1 and 2
        below 4. A pairwise check of the two lowest ids alone would accept it."""
        raw = [0.0, 6.5, 6.5, 1.0, 6.0]
        self.assertIsNone(self.pick(raw, [1, 2, 3], presence=0.5))
        self.assertEqual(self.pick([0.0, 6.5, 6.5, 1.0, 5.0], [1, 2, 3], presence=0.5), 1)

    def test_different_arithmetic_ties_are_rejected(self):
        # one id in the window, one out: 7.0 - presence 0.5 == 6.5
        self.assertIsNone(self.pick([0.0, 7.0, 6.5, 1.0], [1, 3], presence=0.5))
        # both in the window, different counts under a frequency penalty: 7.0 - 2 x 0.5 == 6.5 - 1 x 0.5
        self.assertIsNone(self.pick([0.0, 7.0, 6.5, 1.0], [1, 1, 2], frequency=0.5))
        # the same raw logit and the same count under a frequency penalty: a case
        self.assertEqual(self.pick([0.0, 6.5, 6.5, 1.0], [1, 2, 1, 2], frequency=0.5, presence=0.25), 1)
        # the same raw logit, different counts: not a tie, the lower count leads clearly
        self.assertEqual(self.pick([0.0, 6.5, 6.5, 1.0], [1, 2, 2], frequency=0.5), 1)

    def test_near_tie_with_a_penalized_id_is_rejected(self):
        self.assertIsNone(self.pick([0.0, 6.5, 6.5004, 1.0], [2], repeat=1.0001))

    def test_unpenalized_ties_keep_the_lowest_id(self):
        """Ids outside the window keep their raw logits, exact in both: a tie or near tie among them is clear."""
        self.assertEqual(self.pick([0.0, 6.5, 6.5, 6.5, 1.0], [0, 4], presence=1.0), 1)
        self.assertEqual(self.pick([0.0, 6.5, 6.5004, 1.0], [0], presence=1.0), 2)


if __name__ == "__main__":
    unittest.main()

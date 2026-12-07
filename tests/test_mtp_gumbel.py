"""Choice draft.mtp.couple, MTP_COUPLE_MODE=gumbel (gen_mtp_couple.py): the target's sampled draw becomes an exponential race over the
kept candidates. Its distribution must stay the softmax over the kept set under every sampling field (top-k: the candidate list;
top-p; min_p; penalties: they change the logits before the draw), the IR must use the reference's hash, and off / cdf mode keep
their bytes."""
import math
import os
import sys
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:   # Windows CI has no numpy: the module skips itself
    raise unittest.SkipTest("numpy")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-port-llm", "starter"))
import gen_mtp_couple as g  # noqa: E402

N = 200_000   # draws per case: the TV distance of an exact sampler is ~0.003 at this count


def softmax_kept(logits, t, top_p, min_p):
    n = g.kept(logits, t, top_p, min_p)
    w = np.exp((np.asarray(logits[:n]) - logits[0]) / t)
    return w / w.sum()


class RaceDistribution(unittest.TestCase):
    def check(self, logits, t, top_p=1.0, min_p=0.0, position=1234):
        ids = list(range(1000, 1000 + len(logits)))
        draws = g.race_reference(logits, ids, t, top_p, min_p, np.arange(N), position)
        want = softmax_kept(logits, t, top_p, min_p)
        got = np.bincount(np.asarray(draws) - 1000, minlength=len(logits))[:len(want)] / N
        self.assertEqual(int(np.sum(np.asarray(draws) - 1000 >= len(want))), 0, "a draw outside the kept set")
        self.assertLess(0.5 * np.abs(got - want).sum(), 0.01, (logits, t, top_p, min_p))

    def test_plain_softmax(self):
        self.check([3.0, 2.5, 2.0, 1.0, 0.0, -1.0], 1.0)

    def test_temperature(self):
        self.check([3.0, 2.5, 2.0, 1.0, 0.0, -1.0], 0.6)
        self.check([3.0, 2.5, 2.0, 1.0, 0.0, -1.0], 1.7)

    def test_top_k_is_the_candidate_list(self):
        logits = [5.0 - 0.3 * i for i in range(20)]
        self.check(logits[:5], 1.0)   # top_k 5: the draw only ever sees the first 5 candidates

    def test_top_p(self):
        self.check([3.0, 2.8, 2.0, 1.5, 0.5, 0.0, -0.5], 1.0, top_p=0.8)
        self.check([3.0, 2.8, 2.0, 1.5, 0.5, 0.0, -0.5], 0.7, top_p=0.95)

    def test_min_p(self):
        self.check([3.0, 2.8, 2.0, 1.5, 0.5, 0.0, -0.5], 1.0, min_p=0.2)

    def test_penalties_change_the_logits_before_the_draw(self):
        logits = [3.0, 2.8, 2.0, 1.5, 0.5]
        penalized = sorted([3.0 - 1.1, 2.8 / 1.3, 2.0, 1.5 - 0.4, 0.5], reverse=True)   # presence / repeat / frequency, re-sorted
        self.check(penalized, 1.0, top_p=0.95)
        self.assertNotEqual(penalized, logits)

    def test_positions_and_seeds_are_independent_draws(self):
        a = g.race_reference([1.0, 0.9, 0.8], [7, 8, 9], 1.0, 1.0, 0.0, np.arange(5000), 10)
        b = g.race_reference([1.0, 0.9, 0.8], [7, 8, 9], 1.0, 1.0, 0.0, np.arange(5000), 11)
        self.assertLess(np.mean(a == b), 0.5)   # independent: ~0.34 for this distribution

    def test_kept_matches_the_inverse_cdf_prefix(self):
        """kept() is the set g_head_select's inverse-CDF draw samples from: the shortest prefix reaching top_p, cut at min_p."""
        self.assertEqual(g.kept([3.0, 2.0, 1.0], 1.0, 1.0), 3)
        w = [math.exp(x - 3.0) for x in (3.0, 2.0, 1.0)]
        self.assertEqual(g.kept([3.0, 2.0, 1.0], 1.0, w[0] / sum(w) - 1e-6), 1)
        self.assertEqual(g.kept([3.0, 2.0, 1.0], 1.0, w[0] / sum(w) + 1e-6), 2)
        self.assertEqual(g.kept([3.0, 2.0, 1.0], 1.0, 1.0, min_p=math.exp(-1.5)), 2)


class Coupling(unittest.TestCase):
    def test_a_close_drafter_proposes_the_targets_token(self):
        """The point of the coupling: a drafter whose logits are close to the target's picks the target's token far more often
        than an independent draw would."""
        rng = np.random.default_rng(0)
        target = sorted(rng.normal(0, 1.5, 20), reverse=True)
        draft = list(np.asarray(target) + rng.normal(0, 0.2, 20))
        ids = list(range(20))
        order = np.argsort(draft)[::-1]
        seeds = np.arange(20000)
        t = g.race_reference(list(target), ids, 1.0, 1.0, 0.0, seeds, 5)
        d = g.race_reference([draft[i] for i in order], [ids[i] for i in order], 1.0, 1.0, 0.0, seeds, 5)
        p = softmax_kept(list(target), 1.0, 1.0, 0.0)
        self.assertGreater(np.mean(t == d), 0.8)
        self.assertGreater(np.mean(t == d), float(np.sum(p * p)) + 0.4)   # independent draws: sum p^2


class Ir(unittest.TestCase):
    HEAD = ("        // Counter-based uniform in [0, 1) from (seed, position of the drawn token).\n"
            "        %u = scalar.mulf %uf, %scale24 : f32\n"
            "        %sampled = scf.select %unset_final, %fallback, %picked : i32\n")

    def test_off_and_cdf_keep_the_target_bytes(self):
        for env in ({}, {"MTP_COUPLE": "0.55"}, {"MTP_COUPLE": "0.55", "MTP_COUPLE_MODE": "cdf"}):
            with patch.dict(os.environ, env, clear=False):
                os.environ.pop("MTP_COUPLE_MODE", None) if "MTP_COUPLE_MODE" not in env else None
                self.assertEqual(g.target_patch(self.HEAD), self.HEAD, env)

    def test_gumbel_uses_the_reference_hash(self):
        with patch.dict(os.environ, {"MTP_COUPLE": "0.55", "MTP_COUPLE_MODE": "gumbel"}):
            ir = g.target_patch(self.HEAD)
            k = g.kernel(65812, 65536, 248044, "        %token = scalar.addi %winner, %c0_i32 : i32\n")
        for text in (ir, k):
            for v in g.HASH.values():
                self.assertIn(f"scalar.constant {v} : i32", text)
            self.assertIn("%noise = scalar.logf<afn> %e : f32", text)
        self.assertIn("%tg_pick", ir)
        self.assertNotIn("%picked", ir)
        self.assertIn("%gm_tok", k)   # the drafter's noise keys on the token id of its row
        with patch.dict(os.environ, {"MTP_COUPLE_MODE": "bad"}), self.assertRaises(AssertionError):
            g.mode()


if __name__ == "__main__":
    unittest.main()

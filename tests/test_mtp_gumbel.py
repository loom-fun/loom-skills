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


class Uniform(unittest.TestCase):
    """race()'s u in f32: (u23 + 0.5) * 2^-23 from the hash's top 23 bits."""

    @staticmethod
    def f32(h):
        f = np.float32
        u23 = (np.asarray(h, dtype=np.uint64) >> np.uint64(9)).astype(np.uint32)
        return (u23.astype(f) + f(0.5)) * f(2.0 ** -23)

    def test_the_top_hash_stays_below_one(self):
        """u = 1 would make the noise log(-log u) = -inf and that candidate always win; 24 bits rounded the top value to 1."""
        h = 0xFFFFFFFF
        self.assertLess(float(self.f32(h)), 1.0)
        self.assertEqual(float(self.f32(h)), float(g.uniform_of_hash(h)))
        self.assertTrue(np.isfinite(np.log(-np.log(np.float64(self.f32(h))))))
        f = np.float32
        self.assertEqual(float((f(0xFFFFFF) + f(0.5)) * f(2.0 ** -24)), 1.0)   # the old 24-bit form
        self.assertGreater(float(self.f32(0)), 0.0)

    def test_f32_equals_the_reference(self):
        h = np.random.default_rng(3).integers(0, 2 ** 32, 100000, dtype=np.uint64)
        self.assertTrue(np.array_equal(self.f32(h).astype(np.float64), g.uniform_of_hash(h)))


class KernelTestReference(unittest.TestCase):
    """make_kernel_tests.sample_ref (the GPU kernel tests' reference for g_head_select) in gumbel mode draws what race_reference
    draws: the same kept prefix and the same race, on random rows with ties, top-k, top-p and min_p."""

    @classmethod
    def setUpClass(cls):
        import ast
        path = os.path.join(ROOT, "skills", "loom-port-llm", "starter", "make_kernel_tests.py")
        tree = ast.parse(open(path).read())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "sample_ref")
        cls.V = 300
        ns = {"np": np, "cfg": {"vocab": cls.V}, "_sc": None, "sc_value": None, "GUMBEL": True, "_gmc": g,
              "draw_u": None}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), ns)
        cls.sample_ref = staticmethod(ns["sample_ref"])

    def test_same_draws(self):
        rng = np.random.default_rng(11)
        cases = [(1.0, 1.0, 0, 0.0), (0.7, 0.9, 20, 0.0), (1.0, 0.95, 40, 0.05), (1.3, 1.0, 5, 0.0), (1.0, 0.5, 64, 0.1)]
        for row_i in range(6):
            row = (np.round(rng.standard_normal(self.V) * 4) / 2).astype(np.float32)   # steps of 0.5: ties
            order = np.lexsort((np.arange(self.V), -row.astype(np.float64)))
            for t, top_p, top_k, min_p in cases:
                k = min(top_k, 64) if top_k > 0 else 64
                cand = order[:k]
                lv = [float(x) for x in row.astype(np.float64)[cand]]
                seeds = np.arange(200)
                want = g.race_reference(lv, list(cand), t, top_p, min_p, seeds, 77 + row_i)
                got = [self.sample_ref(row, t, top_p, top_k, int(s), 77 + row_i, min_p)[0] for s in seeds]
                self.assertEqual(list(want), got, (row_i, t, top_p, top_k, min_p))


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
                if "MTP_COUPLE_MODE" not in env:
                    os.environ.pop("MTP_COUPLE_MODE", None)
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
        for text in (ir, k):          # the 23-bit uniform (Uniform below)
            self.assertIn("_c9 = scalar.constant 9 : i32", text)
            self.assertIn("_scale23 = scalar.constant 1.1920928955078125e-07 : f32", text)
        with patch.dict(os.environ, {"MTP_COUPLE_MODE": "bad"}), self.assertRaises(AssertionError):
            g.mode()


if __name__ == "__main__":
    unittest.main()

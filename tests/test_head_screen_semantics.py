"""decode.head.screen semantics in numpy, with the constants and comparisons read from the generated kernels (head_screen.py):
the screen's bound (bound_k * d16 + bound_e) * |x_block|_1 covers |Q8_0 logit - exact logit| for every row, the threshold is the
largest lower bound, and the refine recomputes exactly every row whose upper bound reaches it (`oge`). On a head built as a
near-tie inside the bound (the Q8_0 screen alone picks the wrong row) the pipeline returns the exact F16 argmax. A weaker bound
or another refine comparison in the generator fails here."""
import os
import re
import sys
import importlib.util
import unittest

HAVE_NP = importlib.util.find_spec("numpy") is not None
if HAVE_NP:
    import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-port-llm", "starter"))
import head_screen as hs  # noqa: E402

H, CHUNK = 256, 128
CMP = {"oge": np.greater_equal, "ogt": np.greater, "olt": np.less, "ole": np.less_equal} if HAVE_NP else {}


def generated():
    """(bound_k, bound_e, refine comparison, threshold comparison) as the kernels are generated."""
    scr = hs.screen(1, 4 * CHUNK, H, 4)
    ref = hs.refine(4 * CHUNK, H, 4)
    thr = hs.threshold(4)
    k = float(re.search(r"%bound_k = scalar.constant (\S+) : f32", scr).group(1))
    e = float(re.search(r"%bound_e = scalar.constant (\S+) : f32", scr).group(1))
    cand = re.search(r"%cand = scalar.cmpf (\w+), %upper, %threshold : f32", ref).group(1)
    best = re.search(r"%gt = scalar.cmpf (\w+), %value, %v : f32", thr).group(1)
    return k, e, cand, best


def q8_0(w):
    """ggml Q8_0 of F16 rows: per 32 values d = amax / 127 (stored F16), q = round(w / d)."""
    b = w.astype(np.float32).reshape(w.shape[0], -1, 32)
    d = (np.abs(b).max(axis=2) / 127).astype(np.float16).astype(np.float32)
    q = np.round(np.divide(b, d[..., None], out=np.zeros_like(b), where=d[..., None] > 0)).clip(-127, 127)
    return q, d


def screen(w, x, k, e):
    """Per row the Q8_0 approximation a and the bound b."""
    q, d = q8_0(w)
    xb = x.astype(np.float64).reshape(-1, 32)
    a = np.einsum("rbi,bi->r", q * d[..., None], xb)
    n1 = np.abs(xb).sum(axis=1)
    b = ((k * d + e) * n1).sum(axis=1)
    return a, b


def pipeline(w, x, k, e, cand, best):
    """The greedy token of a screened span: screen partials, threshold, refine, select (lowest row on a tie)."""
    a, b = screen(w, x, k, e)
    exact = w.astype(np.float64) @ x.astype(np.float64)
    upper, lower = a + b, a - b
    T = -np.inf
    for v in lower[::-1]:   # the threshold kernel's running comparison over the partials
        if CMP[best](v, T):
            T = v
    parts = []
    for c in range(0, w.shape[0], CHUNK):
        rows = np.arange(c, min(c + CHUNK, w.shape[0]))
        sel = rows[CMP[cand](upper[rows], T)]
        if len(sel):
            r = sel[np.argmax(exact[sel])]
            parts.append((exact[r], -r))
        else:
            r = rows[np.argmax(lower[rows])]
            parts.append((lower[r], -r))
    return -max(parts)[1]


def near_tie(seed=3):
    """A head whose two best rows are closer than the screen's bound and in the other order after Q8_0, plus filler rows."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(H).astype(np.float32)
    for _ in range(2000):
        base = rng.standard_normal(H).astype(np.float16)
        w = np.vstack([rng.standard_normal((4 * CHUNK - 2, H)).astype(np.float16) * np.float16(0.5),
                       base, (base.astype(np.float32) + rng.standard_normal(H).astype(np.float32) * 2e-3).astype(np.float16)])
        perm = rng.permutation(w.shape[0])
        w = w[perm]
        exact = w.astype(np.float64) @ x.astype(np.float64)
        q, d = q8_0(w)
        a = np.einsum("rbi,bi->r", q * d[..., None], x.astype(np.float64).reshape(-1, 32))
        if np.argmax(a) != np.argmax(exact):
            return w, x
    raise AssertionError("no near-tie found")


@unittest.skipUnless(HAVE_NP, "needs numpy")
class Semantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k, cls.e, cls.cand, cls.best = generated()

    def test_bound_covers_the_q8_error(self):
        rng = np.random.default_rng(0)
        for scale in (1e-3, 0.05, 1.0, 30.0):
            w = (rng.standard_normal((512, H)) * scale).astype(np.float16)
            x = (rng.standard_normal(H) * rng.choice([0.01, 1, 20], H)).astype(np.float32)
            a, b = screen(w, x, self.k, self.e)
            exact = w.astype(np.float64) @ x.astype(np.float64)
            self.assertTrue(np.all(np.abs(a - exact) <= b), f"scale {scale}: max excess {np.max(np.abs(a - exact) - b)}")

    def test_bound_covers_the_worst_rounding(self):
        """Every value just under half a step off its code, all with the sign of x: the error is ~0.49 d |x|_1 per block."""
        rng = np.random.default_rng(1)
        d = 2.0 ** -4
        codes = rng.integers(-7, 8, (64, H)).astype(np.float64)   # small codes: F16 holds k + 0.49 to 2^-8 of a step
        w = ((codes + 0.49) * d)
        w[:, ::32] = 127 * d   # each block's amax: d = amax / 127 exactly
        w = w.astype(np.float16)
        x = np.ones(H, np.float32)
        a, b = screen(w, x, self.k, self.e)
        exact = w.astype(np.float64) @ x.astype(np.float64)
        self.assertGreater(np.max(np.abs(a - exact) / b), 0.6)   # the fixture really is near the worst case
        self.assertTrue(np.all(np.abs(a - exact) <= b), f"max excess {np.max(np.abs(a - exact) - b)}")

    def test_near_tie_picks_the_exact_argmax(self):
        w, x = near_tie()
        exact = w.astype(np.float64) @ x.astype(np.float64)
        self.assertEqual(pipeline(w, x, self.k, self.e, self.cand, self.best), int(np.argmax(exact)))

    def test_fixture_discriminates(self):
        """Negative controls: the same head through a refine with another comparison, or with no bound, misses the exact row."""
        w, x = near_tie()
        want = int(np.argmax(w.astype(np.float64) @ x.astype(np.float64)))
        self.assertNotEqual(pipeline(w, x, self.k, self.e, "olt", self.best), want)
        self.assertNotEqual(pipeline(w, x, 0.0, 0.0, self.cand, self.best), want)


if __name__ == "__main__":
    unittest.main()

"""sampling_check's penalty behaviour check: Loom's penalties must cut repetition about as much as
llama.cpp's do, and a deliberately wrong Loom (penalties ignored, doubled, sign-flipped, presence and frequency swapped, a
history that leaks from one request into the next) must fail. A numpy model of a repetitive greedy completion with
llama.cpp's penalty arithmetic stands in for both servers; the two engines differ by a small numerics noise. No server."""
import collections
import sys
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts"))
try:
    import sampling_check as sc  # noqa: E402
except ImportError:   # requests / tokenizers: not on every CI image
    sc = None

V, APPLE, EOS = 64, 1, 9
BASE = np.full(V, -4.0)
BASE[APPLE] = 16.0                       # "apple" leads every alternative by 8 nats: greedy repeats it
ALTS = [t for t in range(2, 40) if t != EOS]
BASE[ALTS] = np.linspace(8.0, 1.0, len(ALTS))
BASE[EOS] = 0.0
PROMPT = [APPLE] + list(range(40, 59))   # 20 prompt tokens, "apple" once
LLAMA, LOOM = 1, 2                       # engine seeds: the same model, other numerics


def logits(ctx, engine):
    h = zlib.crc32(bytes(x % 256 for x in ctx[-3:]))
    model = np.random.default_rng(h).normal(0, 0.7, V)            # the model's dependence on context: both engines
    numerics = np.random.default_rng(h ^ engine).normal(0, 0.05, V)
    return BASE + model + numerics


def generate(n, engine, presence=0.0, frequency=0.0, repeat=1.0, history=()):
    """Greedy continuation of PROMPT with llama.cpp's penalties over the last 64 tokens (repeat first, then frequency and
    presence); `history`: tokens a leaking server still counts from an earlier request."""
    out = []
    for _ in range(n):
        lg = logits(PROMPT + out, engine)
        for t, c in collections.Counter((list(history) + PROMPT + out)[-64:]).items():
            if repeat != 1.0:
                lg[t] = lg[t] / repeat if lg[t] > 0 else lg[t] * repeat
            lg[t] -= c * frequency + (presence if c else 0.0)
        t = int(np.argmax(lg))
        out.append(t)
        if t == EOS:
            break
    return out


class Tok:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(("" if skip_special_tokens else "<e>") if i == EOS else f"w{i} " for i in ids)


class Pkg:
    tok = Tok()
    cfg = {}

    @staticmethod
    def ids(text):
        return [int(w[1:]) for w in text.split() if w.startswith("w")]


class Args:
    llama = "http://reference"


class Loom:
    """A Loom server under test: `mutant` None (correct), "ignored", "doubled", "sign", "swapped" or "leak"."""
    def __init__(self, mutant=None):
        self.mutant, self.last = mutant, []

    def ask(self, presence_penalty=0.0, frequency_penalty=0.0, repeat_penalty=1.0):
        p, f, r = presence_penalty, frequency_penalty, repeat_penalty
        m = self.mutant
        if m == "ignored":
            p, f, r = 0.0, 0.0, 1.0
        elif m == "doubled":
            p, f, r = 2 * p, 2 * f, r * r
        elif m == "sign":
            p, f, r = -p, -f, 1 / r
        elif m == "swapped":
            p, f = f, p
        out = generate(sc.PENALTY_TOKENS, LOOM, p, f, r, self.last if m == "leak" else ())
        self.last = out
        return Tok().decode(out, skip_special_tokens=True)


def fake_llama(sent):
    def llama_greedy(url, ids, n, pkg, n_probs=5, **pen):
        sent.append(pen)
        g = generate(n, LLAMA, pen.get("presence_penalty", 0.0), pen.get("frequency_penalty", 0.0), pen.get("repeat_penalty", 1.0))
        return {}, g, []
    return llama_greedy


@unittest.skipIf(sc is None, "sampling_check needs requests")
class PenaltyBehavior(unittest.TestCase):
    def run_check(self, fn, mutant=None):
        loom, sent = Loom(mutant), []
        old, sc.llama_greedy = sc.llama_greedy, fake_llama(sent)
        try:
            plain = loom.ask()
            checks = fn(Args(), Pkg(), PROMPT, loom.ask, plain)
        finally:
            sc.llama_greedy = old
        self.sent = sent
        return checks

    def presence_frequency(self, mutant=None):
        return self.run_check(sc.penalty_reference, mutant)

    def test_correct_loom_passes(self):
        c = self.presence_frequency()
        self.assertTrue(c and all(ok for _, ok in c), c)
        self.assertEqual(len(self.sent), 1 + 3 * len(sc.PENALTY_LADDER))   # plain, then each setting at 1, 0.75 and 1.25x

    def test_mutants_fail(self):
        for mutant in ("ignored", "doubled", "sign", "swapped", "leak"):
            with self.subTest(mutant=mutant):
                c = self.presence_frequency(mutant)
                self.assertFalse(all(ok for _, ok in c), (mutant, c))

    def test_repeat_correct_passes_and_ignored_fails(self):
        c = self.run_check(sc.repeat_reference)   # 20 prompt tokens: the reference continues 44 inside the 64-token window
        self.assertTrue(c and all(ok for _, ok in c), c)
        for mutant in ("ignored", "sign", "doubled"):
            with self.subTest(mutant=mutant):
                self.assertFalse(all(ok for _, ok in self.run_check(sc.repeat_reference, mutant)), mutant)

    def test_uninformative_reference_fails(self):
        """A model llama.cpp's penalties barely move: the check cannot tell a working penalty from none."""
        global BASE
        saved = BASE.copy()
        BASE[APPLE] = 80.0
        try:
            c = self.presence_frequency()
        finally:
            BASE[:] = saved
        self.assertFalse(all(ok for _, ok in c), c)
        self.assertIn("cannot tell", " ".join(n for n, ok in c if not ok))

    def test_pending_reference_defers(self):
        def pending(url, ids, n, pkg, n_probs=5, **pen):
            return {"_pending": True}, [], []
        old, sc.llama_greedy = sc.llama_greedy, pending
        try:
            self.assertEqual(sc.penalty_reference(Args(), Pkg(), PROMPT, lambda **kw: self.fail("no Loom ask"), ""), [])
        finally:
            sc.llama_greedy = old

    def test_the_cached_central_requests_are_reused(self):
        """The central settings go out exactly as the earlier gate sent them (n_probs 20), so the reference cache answers them."""
        seen = []

        def spy(url, ids, n, pkg, n_probs=5, **pen):
            seen.append((n, n_probs, pen))
            return {}, generate(n, LLAMA, pen.get("presence_penalty", 0.0), pen.get("frequency_penalty", 0.0)), []
        old, sc.llama_greedy = sc.llama_greedy, spy
        try:
            sc.penalty_reference(Args(), Pkg(), PROMPT, Loom().ask, Loom().ask())
        finally:
            sc.llama_greedy = old
        self.assertIn((sc.PENALTY_TOKENS, 0, {}), seen)
        for p, f in sc.PENALTY_LADDER:
            self.assertIn((sc.PENALTY_TOKENS, 20, {"presence_penalty": p, "frequency_penalty": f}), seen)


if __name__ == "__main__":
    unittest.main()

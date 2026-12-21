"""sampling_check's penalty checks: Loom's penalties must cut repetition about as much as llama.cpp's do (`penalty_reference`,
`repeat_reference`) and move the first-token distribution as llama.cpp's do (`penalty_probe`); a deliberately wrong Loom
(penalties ignored, doubled, sign-flipped, presence and frequency swapped, presence or frequency dropped, a history that leaks
from one request into the next) must fail. A numpy model with llama.cpp's penalty arithmetic stands in for both servers: a
repetitive greedy completion, and a first-token distribution whose likely token is in the prompt; the two engines differ by a
small numerics noise. No server."""
import collections
import contextlib
import io
import sys
import unittest
import zlib
from pathlib import Path

try:
    import numpy as np
except ImportError:   # not on the Windows CI image
    raise unittest.SkipTest("needs numpy")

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
    @staticmethod
    def id_to_token(i):
        return f"w{i}"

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


MUTANTS = ("ignored", "doubled", "sign", "swapped", "nopres", "nofreq", "leak")
# repeat_penalty alone wrong (presence and frequency right): ignored, twice the strength (1 + 2 (r - 1), the gate's own 2x),
# squared, and inverted (divides a negative logit, multiplies a positive one)
REPEAT_MUTANTS = ("rignored", "rdoubled", "rsquared", "rsign")


def mutate(m, p, f, r):
    """The penalties a mutant Loom applies when asked for presence p, frequency f, repeat r."""
    return {"ignored": (0.0, 0.0, 1.0), "doubled": (2 * p, 2 * f, r * r), "sign": (-p, -f, 1 / r), "swapped": (f, p, r),
            "nopres": (0.0, f, r), "nofreq": (p, 0.0, r), "rignored": (p, f, 1.0), "rdoubled": (p, f, 1 + 2 * (r - 1)),
            "rsquared": (p, f, r * r), "rsign": (p, f, 1 / r)}.get(m, (p, f, r))


class Loom:
    """A Loom server under test: `mutant` None (correct) or one of MUTANTS."""
    def __init__(self, mutant=None):
        self.mutant, self.last = mutant, []

    def ask(self, presence_penalty=0.0, frequency_penalty=0.0, repeat_penalty=1.0):
        p, f, r = mutate(self.mutant, presence_penalty, frequency_penalty, repeat_penalty)
        out = generate(sc.PENALTY_TOKENS, LOOM, p, f, r, self.last if self.mutant == "leak" else ())
        self.last = out
        return Tok().decode(out, skip_special_tokens=True)

    def ask_first(self, i, seed, presence_penalty=0.0, frequency_penalty=0.0):
        p, f, _ = mutate(self.mutant, presence_penalty, frequency_penalty, 1.0)
        pr = first_token_probs(PROBES[i], LOOM, p, f, self.last if self.mutant == "leak" else ())
        ids = sorted(pr)
        return int(np.random.default_rng(seed).choice(ids, p=[pr[t] for t in ids]))


# The probe: token 1 leads (p ~0.7) and is in the prompt; the rest are not. Probe 0 does not react (its token is far ahead).
PROBE_BASE = {0: np.array([12.0, 3.0, 2.0, 1.0]), 1: np.array([3.0, 1.5, 1.0, 0.0])}
PROBES = [[1, 40, 41], [1, 42, 43]]


LOOM_PROBE_OFFSET = [0.0]   # Loom's logit of token 1 minus llama.cpp's on the probe (an unpenalized difference)


def first_token_probs(prompt, engine, presence=0.0, frequency=0.0, history=()):
    lg = np.full(V, -30.0)
    lg[1:5] = PROBE_BASE[PROBES.index(prompt)] + np.random.default_rng(engine).normal(0, 0.05, 4)
    if engine == LOOM:
        lg[1] += LOOM_PROBE_OFFSET[0]
    for t, c in collections.Counter(list(history) + prompt).items():
        lg[t] -= c * frequency + (presence if c else 0.0)
    e = np.exp(lg - lg.max())
    return {t: float(x) for t, x in enumerate(e / e.sum()) if x > 1e-9}


def fake_llama(sent):
    def llama_greedy(url, ids, n, pkg, n_probs=5, **pen):
        sent.append(pen)
        g = generate(n, LLAMA, pen.get("presence_penalty", 0.0), pen.get("frequency_penalty", 0.0), pen.get("repeat_penalty", 1.0))
        return {}, g, []
    return llama_greedy


def fake_llama_probs(body, *_):
    pr = first_token_probs(body["prompt"], LLAMA, body["presence_penalty"], body["frequency_penalty"])
    return {"completion_probabilities": [{"top_probs": [{"id": t, "prob": q} for t, q in pr.items()]}]}


def checks_of(mutant):
    """Every penalty check of the gate against the model -> [(name, ok)]."""
    loom = Loom(mutant)
    old = sc.llama_greedy, sc.llama_completion
    sc.llama_greedy, sc.llama_completion = fake_llama([]), lambda url, body, pkg=None, *a: fake_llama_probs(body)
    try:
        checks = sc.penalty_reference(Args(), Pkg(), PROMPT, loom.ask, loom.ask())
        checks += sc.repeat_reference(Args(), Pkg(), PROMPT, loom.ask, loom.ask())
        checks += sc.penalty_probe(Args(), Pkg(), PROBES, loom.ask_first, sc.PROBE_DRAWS)
    finally:
        sc.llama_greedy, sc.llama_completion = old
    return checks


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

    def test_correct_loom_passes_every_check(self):
        c = checks_of(None)
        self.assertTrue(c and all(ok for _, ok in c), [n for n, ok in c if not ok])

    def test_every_mutant_fails(self):
        for mutant in MUTANTS:
            with self.subTest(mutant=mutant):
                c = checks_of(mutant)
                self.assertFalse(all(ok for _, ok in c), (mutant, c))

    def test_repeat_only_mutants_fail_only_repeat_checks(self):
        # the values each mutant leaves inside the reference's band: a weak repeat_penalty barely moves the toy's
        # repetition, so an ignored or inverted one is caught at 3 and 5, a doubled or squared one at every value
        expect = {"rignored": {3.0, 5.0}, "rsign": {3.0, 5.0}, "rdoubled": {1.5, 2.0, 3.0, 5.0}, "rsquared": {1.5, 2.0, 3.0, 5.0}}
        for m in REPEAT_MUTANTS:
            with self.subTest(mutant=m):
                with contextlib.redirect_stdout(io.StringIO()):
                    checks = checks_of(m)
                failed = [n for n, ok in checks if not ok]
                self.assertTrue(failed and all(n.startswith("repeat_penalty cuts repetition at repeat ") for n in failed), failed)
                self.assertEqual({float(n.split("at repeat ")[1].split()[0]) for n in failed}, expect[m])

    def test_presence_and_frequency_dropped_fail_the_probe(self):
        """A repetitive completion barely feels presence: the probe is what catches a dropped one (and a dropped frequency)."""
        for mutant, setting in (("nopres", "presence 2.0, frequency 0.0"), ("nofreq", "presence 0.0, frequency 2.0")):
            with self.subTest(mutant=mutant):
                c = checks_of(mutant)
                self.assertIn(f"penalty first-token probe at {setting}", " ".join(n for n, ok in c if not ok))

    def test_doubled_fails_by_design(self):
        """At least one setting puts llama.cpp's own 2x cut outside the bar, and the doubled Loom fails there."""
        out = None
        old, sc.llama_greedy = sc.llama_greedy, fake_llama([])
        try:
            loom = Loom("doubled")
            out = sc.penalty_behavior(Args.llama, Pkg(), PROMPT, loom.ask, loom.ask(),
                                      [dict(presence_penalty=p, frequency_penalty=f) for p, f in sc.PENALTY_LADDER], sc.PENALTY_TOKENS, 20)
        finally:
            sc.llama_greedy = old
        checks, _, discriminating = out
        self.assertTrue(discriminating)
        failed = [n for n, ok in checks if not ok]
        self.assertTrue(any(label in " ".join(failed) for label in (sc.label_of(s) for s in discriminating)), failed)

    def test_no_discriminating_setting_fails(self):
        """llama.cpp's cut saturates at every setting (2x strength cuts no more): a doubled penalty would pass, so the check fails."""
        def flat(url, ids, n, pkg, n_probs=5, **pen):
            return {}, ([1] * 4 + [2] * 44) if pen else [1] * 48, []
        old, sc.llama_greedy = sc.llama_greedy, flat
        try:
            c = sc.penalty_reference(Args(), Pkg(), PROMPT, lambda **kw: "w1 w1 w1 w1 " + "w2 " * 44 if kw else "w1 " * 48, "w1 " * 48)
        finally:
            sc.llama_greedy = old
        self.assertIn("doubled", " ".join(n for n, ok in c if not ok))

    def test_mutant_failures_carry_the_measured_cut(self):
        c = checks_of("ignored")
        self.assertRegex(next(n for n, ok in c if not ok), r"cut -?\d+ vs llama\.cpp range -?\d+\.\.-?\d+")

    def test_central_requests_are_reused(self):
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
        self.assertEqual(len(seen), 1 + 4 * len(sc.PENALTY_LADDER))   # plain, then each setting at 1, 0.75, 1.25 and 2x

    def test_uninformative_reference_fails(self):
        """A model llama.cpp's penalties barely move: the check cannot tell a working penalty from none."""
        saved = BASE.copy()
        BASE[APPLE] = 80.0
        try:
            c = self.run_check(sc.penalty_reference)
        finally:
            BASE[:] = saved
        self.assertIn("cannot tell a working penalty from none", " ".join(n for n, ok in c if not ok))

    def test_pending_reference_defers(self):
        sent = []

        def pending(url, ids, n, pkg, n_probs=5, **pen):
            sent.append(pen)
            return {"_pending": True}, [], []
        old, sc.llama_greedy = sc.llama_greedy, pending
        try:
            self.assertEqual(sc.penalty_reference(Args(), Pkg(), PROMPT, lambda **kw: self.fail("no Loom ask"), ""), [])
        finally:
            sc.llama_greedy = old
        self.assertEqual(len(sent), 1 + 4 * len(sc.PENALTY_LADDER))   # every request before any answer is read

    def test_probe_measures_the_shift_not_the_start(self):
        """Loom's unpenalized distribution differs from llama.cpp's on the probe (token 1 1.3 nats lower): a correct penalty
        still passes the probe, a dropped one still fails it."""
        LOOM_PROBE_OFFSET[0] = -1.3
        try:
            ok = [ok for n, ok in checks_of(None) if n.startswith("penalty first-token probe")]
            bad = [ok for n, ok in checks_of("nopres") if n.startswith("penalty first-token probe at presence 2.0")]
        finally:
            LOOM_PROBE_OFFSET[0] = 0.0
        self.assertEqual(ok, [True, True])
        self.assertEqual(bad, [False])

    def test_probe_uninformative_fails(self):
        """No probe prompt moves llama.cpp's distribution: the probe cannot tell a working penalty from none."""
        old = sc.llama_completion
        sc.llama_completion = lambda url, body, pkg=None, *a: {"completion_probabilities": [{"top_probs": [{"id": 1, "prob": 1.0}]}]}
        try:
            c = sc.penalty_probe(Args(), Pkg(), PROBES, lambda i, seed, **kw: 1, 100)
        finally:
            sc.llama_completion = old
        self.assertEqual(len(c), 2)
        self.assertFalse(any(ok for _, ok in c))

    def test_probe_structural_first_token_skips(self):
        """A format whose first generated token is a channel header (no text token on any draw) SKIPs; a text-first
        model on the same unusable reference still fails (test_probe_uninformative_fails)."""
        old = sc.llama_completion
        sc.llama_completion = lambda url, body, pkg=None, *a: {"completion_probabilities": [{"top_probs": [{"id": 1, "prob": 1.0}]}]}
        try:
            self.assertEqual(sc.penalty_probe(Args(), Pkg(), PROBES, lambda i, seed, **kw: None, 100), [])
        finally:
            sc.llama_completion = old

    def test_probe_pending_defers(self):
        old = sc.llama_completion
        sc.llama_completion = lambda url, body, pkg=None, *a: {"_pending": True}
        try:
            self.assertIsNone(sc.penalty_probe(Args(), Pkg(), PROBES, lambda *a, **k: self.fail("no Loom ask"), 100))
        finally:
            sc.llama_completion = old


@unittest.skipIf(sc is None, "sampling_check needs requests")
class RepeatReference(unittest.TestCase):
    def run_with(self, llama, rids=PROMPT, loom=None, plain="w1 " * 44):
        sent = []

        def fake(url, ids, n, pkg, n_probs=5, **pen):
            sent.append(pen)
            return llama(n, **pen)
        old, sc.llama_greedy = sc.llama_greedy, fake
        try:
            c = sc.repeat_reference(Args(), Pkg(), rids, loom or Loom().ask, plain)
        finally:
            sc.llama_greedy = old
        self.sent = sent
        return c

    def test_short_window_keeps_the_change_check(self):
        """A prompt of 57 or more tokens leaves under 8 inside the window: only "the penalty changes the text" is checked."""
        c = self.run_with(lambda n, **pen: self.fail("no reference ask"), rids=list(range(60)), loom=lambda **kw: "w2 ", plain="w1 ")
        self.assertEqual([ok for _, ok in c], [True])
        c = self.run_with(lambda n, **pen: self.fail("no reference ask"), rids=list(range(60)), loom=lambda **kw: "w1 ", plain="w1 ")
        self.assertEqual([ok for _, ok in c], [False])

    def test_pending_asks_every_value_once_then_returns(self):
        c = self.run_with(lambda n, **pen: ({"_pending": True}, [], []), loom=lambda **kw: self.fail("no Loom ask"))
        self.assertEqual(c, [])
        self.assertEqual(len(self.sent), 1 + 4 * len(sc.REPEAT_LADDER))

    def test_empty_reference_fails(self):
        c = self.run_with(lambda n, **pen: ({"error": "boom"}, [], []))
        self.assertEqual([ok for _, ok in c], [False])
        self.assertIn("boom", c[0][0])

    def test_non_informative_reference_checks_cuts_without_failing(self):
        """The reference repeats through every value: a Loom that also repeats passes (noted), one that cuts fails."""
        same = lambda n, **pen: ({}, [1] * n, [])
        c = self.run_with(same, loom=lambda **kw: "w1 " * 48)
        self.assertTrue(c and all(ok for _, ok in c), c)
        c = self.run_with(same, loom=lambda **kw: "w1 w2 w3 w4 w5 w6 " * 8)
        self.assertFalse(all(ok for _, ok in c), c)



@unittest.skipIf(sc is None, "sampling_check needs requests")
class ProbeSelection(unittest.TestCase):
    """Every probe `probe_usable` accepts fails a dropped and a doubled penalty in nearly every run, not just on average:
    Loom's statistic is simulated from binomial draws, smoothed and barred exactly as penalty_probe does."""

    @staticmethod
    def pass_rate(m0, ref, engine_shift, n=sc.PROBE_DRAWS if sc else 1000, runs=4000):
        rng = np.random.default_rng(int(m0 * 1000) * 7919 + int(ref * 100))
        m1 = 1 / (1 + np.exp(engine_shift - sc.logit(m0)))
        l0 = (rng.binomial(n, m0, runs) + 0.5) / (n + 1)
        l1 = (rng.binomial(n, m1, runs) + 0.5) / (n + 1)
        shift = np.log(l0 / (1 - l0)) - np.log(l1 / (1 - l1))
        bar = 3 * np.sqrt(1 / (n * l0 * (1 - l0)) + 1 / (n * l1 * (1 - l1))) + sc.PROBE_MARGIN
        return float(np.mean(np.abs(shift - ref) <= bar))

    def test_accepted_probes_fail_dropped_and_doubled(self):
        accepted = 0
        for m0 in (0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.85, 0.9):
            for ref in (0.5, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0):
                if not sc.probe_usable(m0, ref, sc.PROBE_DRAWS):
                    continue
                accepted += 1
                with self.subTest(m0=m0, ref=ref):
                    self.assertGreater(self.pass_rate(m0, ref, ref), 0.98)      # a working penalty passes
                    self.assertLess(self.pass_rate(m0, ref, 0.0), 0.01)         # a dropped one fails
                    self.assertLess(self.pass_rate(m0, ref, 2 * ref), 0.01)     # a doubled one fails
        self.assertGreater(accepted, 10)

    def test_marginal_probe_is_rejected(self):
        # presence 2 at m0 0.15: the doubled mass is ~0.003, where a doubled penalty passes about half the time under the plain bar
        self.assertFalse(sc.probe_usable(0.15, 2.0, sc.PROBE_DRAWS))
        self.assertGreater(self.pass_rate(0.15, 2.0, 4.0), 0.2)


if __name__ == "__main__":
    unittest.main()

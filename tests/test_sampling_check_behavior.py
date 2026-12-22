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
RESTATE = [False]   # a reasoning-first model's reply restates the prompt before it repeats (Muse-Glimmer 1.0)
HEADER = [60, 61]   # a reasoning-first format's structural reply header (Muse-Glimmer: " to=self<|message|>")


def logits(ctx, engine):
    h = zlib.crc32(bytes(x % 256 for x in ctx[-3:]))
    model = np.random.default_rng(h).normal(0, 0.7, V)            # the model's dependence on context: both engines
    numerics = np.random.default_rng(h ^ engine).normal(0, 0.05, V)
    lg = BASE + model + numerics
    pos = len(ctx) - len(PROMPT)
    if RESTATE[0] and 0 <= pos < len(PROMPT):   # the restated prompt token leads "apple" by 14 nats: penalties keep it
        lg[PROMPT[pos]] = 30.0
    return lg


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
    chat = {}

    @staticmethod
    def ids(text):
        return [int(w[1:]) for w in text.split() if w.startswith("w")]


class SPkg(Pkg):
    """A reasoning-first format whose every reply opens with the structural HEADER (stripped from the reply's text)."""
    chat = {"thinking": "always", "starts_in_reasoning": True, "thinking_default": True, "generation_prompt": "<g>",
            "think_open": "<g>" + "".join(f" w{t}" for t in HEADER)}


class Args:
    llama = "http://reference"


MUTANTS = ("ignored", "doubled", "sign", "swapped", "nopres", "nofreq", "leak", "halfleave")
# halfleave: penalties right, but half of the first-token draws give no text token (another channel after a header)
HEADER_MUTANTS = {"noheader": 0, "partheader": 1, "halfheader": 0}   # header tokens generated before the reasoning text, on
# every draw (halfheader: on half of them); the text is published as reasoning all the same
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
    def __init__(self, mutant=None, n=None):
        self.mutant, self.last, self.n = mutant, [], n or sc.PENALTY_TOKENS

    def ask(self, presence_penalty=0.0, frequency_penalty=0.0, repeat_penalty=1.0):
        p, f, r = mutate(self.mutant, presence_penalty, frequency_penalty, repeat_penalty)
        out = generate(self.n, LOOM, p, f, r, self.last if self.mutant == "leak" else ())
        self.last = out
        return Tok().decode(out, skip_special_tokens=True)

    def ask_first(self, i, seed, presence_penalty=0.0, frequency_penalty=0.0):
        p, f, _ = mutate(self.mutant, presence_penalty, frequency_penalty, 1.0)
        pr = first_token_probs(PROBES[i], LOOM, p, f, self.last if self.mutant == "leak" else ())
        ids = sorted(pr)
        rng = np.random.default_rng(seed)
        t = int(rng.choice(ids, p=[pr[t] for t in ids]))
        return None if self.mutant == "halfleave" and rng.random() < 0.5 else t

    def chat(self, i, seed, max_tokens, presence_penalty=0.0, frequency_penalty=0.0):
        """A structural-first-token Loom's chat reply on probe i (SPkg): it generates HEADER (stripped from the text; as
        llama.cpp, 1 - 0.999^2 of replies take another channel, whose text is the answer's content; halfleave: half), then
        samples the probe's token."""
        if max_tokens <= len(HEADER):
            return {"reasoning_content": "", "content": ""}
        p, f, _ = mutate(self.mutant, presence_penalty, frequency_penalty, 1.0)
        pr = first_token_probs(PROBES[i] + HEADER, LOOM, p, f, self.last if self.mutant == "leak" else (), True)
        ids = sorted(pr)
        rng = np.random.default_rng(seed)
        t = int(rng.choice(ids, p=[pr[t] for t in ids]))
        other = rng.random() < (0.5 if self.mutant == "halfleave" else 1 - 0.999 ** len(HEADER))
        if self.mutant in HEADER_MUTANTS and (self.mutant != "halfheader" or rng.random() < 0.5):   # the budget left holds more text
            return {"reasoning_content": f"w{t} " + "w50 " * (max_tokens - 1 - HEADER_MUTANTS[self.mutant]), "content": ""}
        return {"reasoning_content": "", "content": f"w{t} "} if other else {"reasoning_content": f"w{t} ", "content": ""}


# The probe: token 1 leads (p ~0.7) and is in the prompt; the rest are not. Probe 0 does not react (its token is far ahead).
PROBE_BASE = {0: np.array([12.0, 3.0, 2.0, 1.0]), 1: np.array([3.0, 1.5, 1.0, 0.0])}
PROBES = [[1, 40, 41], [1, 42, 43]]


LOOM_PROBE_OFFSET = [0.0]   # Loom's logit of token 1 minus llama.cpp's on the probe (an unpenalized difference)


def first_token_probs(prompt, engine, presence=0.0, frequency=0.0, history=(), structural=False):
    """The probe's next-token distribution after `prompt`: a probe (text-first), or a probe and the HEADER (`structural`:
    the same distribution, the header's tokens in the window); after a probe and part of the header, the header's next
    token (p 0.999)."""
    base, rest = prompt[:3], prompt[3:]
    if structural and len(rest) < len(HEADER) and rest == HEADER[:len(rest)]:
        return {HEADER[len(rest)]: 0.999, 1: 0.001}
    lg = np.full(V, -30.0)
    lg[1:5] = PROBE_BASE[PROBES.index(base)] + np.random.default_rng(engine).normal(0, 0.05, 4)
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


def fake_llama_probs(body, pkg=None):
    pr = first_token_probs(body["prompt"], LLAMA, body["presence_penalty"], body["frequency_penalty"], structural=isinstance(pkg, SPkg))
    return {"completion_probabilities": [{"top_probs": [{"id": t, "prob": q} for t, q in pr.items()]}]}


def checks_of(mutant, pkg=None, restate=False):
    """Every penalty check of the gate against the model -> [(name, ok)]. `pkg` SPkg: a reasoning-first format with a
    structural reply header, probed after it as main() does (`reply_headers`, `first_text_id`), with the repetition
    completion of `penalty_tokens`; `restate`: the reply restates the prompt first."""
    pkg = pkg or Pkg()
    n = sc.penalty_tokens(pkg, None)
    loom = Loom(mutant, n)
    old = sc.llama_greedy, sc.llama_completion
    sc.llama_greedy, sc.llama_completion = fake_llama([]), lambda url, body, pkg=None, *a: fake_llama_probs(body, pkg)
    RESTATE[0] = restate
    try:
        checks = sc.penalty_reference(Args(), pkg, PROMPT, loom.ask, loom.ask(), n)
        checks += sc.repeat_reference(Args(), pkg, PROMPT, loom.ask, loom.ask())
        heads = sc.reply_headers(Args(), pkg, PROBES)
        if pkg.chat.get("think_open"):
            assert heads == [HEADER] * len(PROBES), heads

            def ask_first(i, seed, **pen):
                return sc.first_text_id(pkg, loom.chat(i, seed, 1 + len(heads[i]), **pen), heads[i])
        else:
            ask_first = loom.ask_first
        with contextlib.redirect_stdout(io.StringIO()):
            checks += sc.penalty_probe(Args(), pkg, [p + h for p, h in zip(PROBES, heads)], ask_first, sc.PROBE_DRAWS,
                                       lambda i, **pen: sc.header_leave(Args(), pkg, PROBES[i], heads[i], **pen))
    finally:
        sc.llama_greedy, sc.llama_completion = old
        RESTATE[0] = False
    return checks


SETUPS = {"text-first": {}, "structural first token": {"pkg": SPkg()},
          "structural, restating, 128 tokens": {"pkg": SPkg(), "restate": True}}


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
        for setup, kw in SETUPS.items():
            with self.subTest(setup=setup):
                c = checks_of(None, **kw)
                self.assertTrue(c and all(ok for _, ok in c), [n for n, ok in c if not ok])
                self.assertEqual(len([n for n in c if n[0].startswith("penalty first-token probe")]), 2)

    def test_every_mutant_fails(self):
        for setup, kw in SETUPS.items():
            for mutant in MUTANTS:
                with self.subTest(setup=setup, mutant=mutant):
                    c = checks_of(mutant, **kw)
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
        for setup, kw in SETUPS.items():
            for mutant, setting in (("nopres", "presence 2.0, frequency 0.0"), ("nofreq", "presence 0.0, frequency 2.0")):
                with self.subTest(setup=setup, mutant=mutant):
                    c = checks_of(mutant, **kw)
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

    def test_penalty_tokens_reasoning_first(self):
        """A reply that opens in a reasoning channel gets the longer completion; every other format keeps 48 tokens."""
        class C:
            def __init__(self, chat): self.chat = chat
        glimmer = C({"starts_in_reasoning": True, "thinking": "always", "thinking_default": True})
        toggle = C({"starts_in_reasoning": True, "thinking": "toggle", "thinking_default": True})
        self.assertEqual(sc.penalty_tokens(glimmer, None), sc.PENALTY_TOKENS_REASONING)
        self.assertEqual(sc.penalty_tokens(toggle, False), sc.PENALTY_TOKENS)   # the gate asks a toggle model with thinking off
        self.assertEqual(sc.penalty_tokens(C({"thinking_default": True}), None), sc.PENALTY_TOKENS)
        self.assertEqual(sc.penalty_tokens(C({"starts_in_reasoning": True, "thinking_default": False}), None), sc.PENALTY_TOKENS)
        self.assertEqual(sc.penalty_tokens(C({}), None), sc.PENALTY_TOKENS)
        self.assertGreater(sc.PENALTY_TOKENS_REASONING, sc.PENALTY_TOKENS)

    def test_no_text_token_fails(self):
        """A text-first package whose Loom never yields a text token (or a reasoning-first one whose header llama.cpp does not
        confirm): the probe and the penalized first-token distribution fail, never skip."""
        old = sc.llama_completion
        sc.llama_completion = lambda url, body, pkg=None, *a: fake_llama_probs(body, pkg)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                c = sc.penalty_probe(Args(), Pkg(), PROBES, lambda i, seed, **kw: None, sc.PROBE_DRAWS)
                fails = sc.penalized_first_token(type("A", (), {"llama": "x", "draws": 50})(), Pkg(), lambda seed, **kw: None, PROBES[1])
                fails += sc.penalized_first_token(type("A", (), {"llama": "x", "draws": 50})(), SPkg(), lambda seed, **kw: None,
                                                  PROBES[1], HEADER)
        finally:
            sc.llama_completion = old
        self.assertEqual(len(c), 2)
        self.assertFalse(any(ok for _, ok in c), c)
        self.assertIn("Loom draws with no text token 1000 unpenalized, 1000 penalized", c[0][0])
        self.assertEqual(fails, 2)

    def test_header_needs_declaration_and_llama_confirmation(self):
        glimmer = type("G", (), {"chat": {"thinking": "always", "starts_in_reasoning": True, "generation_prompt": "<|start|>assistant",
                                          "think_open": "<|start|>assistant to=self<|message|>"}})()
        flint = type("F", (), {"chat": {"thinking": "always", "starts_in_reasoning": True, "generation_prompt": "<|assistant|><think>",
                                        "think_open": "<think>"}})()
        toggle = type("T", (), {"chat": dict(glimmer.chat, thinking="toggle")})()
        self.assertEqual(sc.declared_header(glimmer), " to=self<|message|>")
        self.assertEqual(sc.declared_header(flint), "")
        self.assertEqual(sc.declared_header(toggle), "")
        old = sc.llama_completion
        try:
            sc.llama_completion = lambda url, body, pkg=None, *a: fake_llama_probs(body, pkg)
            self.assertEqual(sc.reply_headers(Args(), SPkg(), PROBES), [HEADER, HEADER])
            self.assertEqual(sc.reply_headers(Args(), Pkg(), PROBES), [[], []])   # not declared: llama.cpp is not asked

            def unsure(url, body, pkg=None, *a):   # llama.cpp's top first token is the header's at p 0.9: not structural
                r = fake_llama_probs(body, pkg)
                if body["prompt"][3:] == []:
                    r["completion_probabilities"][0]["top_probs"] = [{"id": HEADER[0], "prob": 0.9}, {"id": 1, "prob": 0.1}]
                return r
            sc.llama_completion = unsure
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(sc.reply_headers(Args(), SPkg(), PROBES), [[], []])
            asked = []
            sc.llama_completion = lambda url, body, pkg=None, *a: asked.append(body) or {"_pending": True}
            self.assertIsNone(sc.reply_headers(Args(), SPkg(), PROBES))
            self.assertEqual(len(asked), len(PROBES) * len(HEADER))   # every step asked in one deferred round
            asked.clear()
            self.assertIsNone(sc.header_leave(Args(), SPkg(), PROBES[0], HEADER, presence_penalty=2.0))
            self.assertEqual(len(asked), len(HEADER))
        finally:
            sc.llama_completion = old

    def test_first_text_id(self):
        """After a header, only a single token in the reasoning channel is a draw: another channel, or reasoning that starts
        before the header is complete, is none."""
        self.assertIsNone(sc.first_text_id(SPkg(), {"reasoning_content": "w3 w4 ", "content": ""}, HEADER))
        self.assertIsNone(sc.first_text_id(SPkg(), {"reasoning_content": "w3 ", "content": "w1 "}, HEADER))   # stray text first
        self.assertEqual(sc.first_text_id(SPkg(), {"reasoning_content": "w3 ", "content": ""}, HEADER), 3)
        self.assertIsNone(sc.first_text_id(SPkg(), {"reasoning_content": "", "content": "w3 "}, HEADER))
        self.assertEqual(sc.first_text_id(Pkg(), {"reasoning_content": "", "content": "w3 "}, []), 3)

    def test_probe_pending_defers(self):
        old = sc.llama_completion
        sc.llama_completion = lambda url, body, pkg=None, *a: {"_pending": True}
        try:
            self.assertIsNone(sc.penalty_probe(Args(), Pkg(), PROBES, lambda *a, **k: self.fail("no Loom ask"), 100))
        finally:
            sc.llama_completion = old


class Draws:
    """A Loom's first-token draws for `first_token_check`: from `probs` (text-first) or, after a header, leaving the header
    path at rate `leave` (None: no text token)."""
    def __init__(self, probs, leave=0.0):
        self.probs, self.leave = probs, leave

    def __call__(self, seed, **pen):
        rng = np.random.default_rng(seed)
        ids = sorted(self.probs)
        t = int(rng.choice(ids, p=[self.probs[i] for i in ids]))
        return None if rng.random() < self.leave else t


@unittest.skipIf(sc is None, "sampling_check needs requests")
class FirstTokenDistribution(unittest.TestCase):
    """`first_token_check` (the first-token and penalized first-token distributions): draws with no text token count against
    Loom unless llama.cpp leaves the header path as often."""
    REF = {1: 0.6, 2: 0.3, 3: 0.1}

    def check(self, draws, q, n=200):
        return sc.first_token_check("t", draws, n, 1000, self.REF, q)[0]

    def test_text_first(self):
        self.assertTrue(self.check(Draws(self.REF), 0.0))
        self.assertFalse(self.check(Draws(self.REF, leave=0.5), 0.0))   # half the draws give no text token
        self.assertFalse(self.check(Draws(self.REF, leave=1.0), 0.0))   # never a text token
        self.assertFalse(self.check(Draws({1: 0.2, 2: 0.3, 3: 0.5}), 0.0))   # another distribution

    def test_after_a_header(self):
        self.assertTrue(self.check(Draws(self.REF, leave=0.01), 0.01))
        self.assertTrue(self.check(Draws(self.REF, leave=0.3), 0.3))     # llama.cpp leaves as often
        self.assertFalse(self.check(Draws(self.REF, leave=0.5), 0.01))   # Loom takes another channel on half its draws
        self.assertFalse(self.check(Draws(self.REF, leave=0.0), 0.4))    # Loom never leaves where llama.cpp often does
        for q in (0.9, 1.0):
            self.assertFalse(self.check(Draws(self.REF, leave=1.0), q))  # no text token at all: nothing was compared
        self.assertFalse(self.check(Draws(self.REF), float("nan")))      # llama.cpp gave no probabilities for a header step

    def test_header_leave_without_probabilities(self):
        old, sc.llama_completion = sc.llama_completion, lambda *a: {"error": "boom"}
        try:
            q = sc.header_leave(Args(), SPkg(), PROBES[0], HEADER)
        finally:
            sc.llama_completion = old
        self.assertNotEqual(q, q)
        self.assertFalse(sc.leave_ok(0, 1000, q))

    def test_leave_ok(self):
        self.assertTrue(sc.leave_ok(2, 1000, 0.002))
        self.assertTrue(sc.leave_ok(3, 1000, 0.0))
        self.assertFalse(sc.leave_ok(500, 1000, 0.002))
        self.assertFalse(sc.leave_ok(20, 1000, 0.0))

    def gates(self, pkg, loom_first, completion=None):
        """`first_token_gates` (main's first-token path) on the toy: the distribution prompt is probe 1, the probes PROBES."""
        msgs = [{"role": "user", "content": "m"}]
        P = type("TP", (type(pkg),), {"render_messages": staticmethod(lambda m, tools, th: "w1 w42 w43" if m == msgs else
                                                                       " ".join(f"w{t}" for t in PROBES[sc.PROBE_PROMPTS.index(m[0]["content"]) % 2]))})()

        def greedy(url, ids, n, pkg, n_probs=5, **pen):
            pr = first_token_probs(list(ids), LLAMA, structural=isinstance(pkg, SPkg))
            return {"completion_probabilities": [{"top_logprobs": [{"id": t, "logprob": float(np.log(q))} for t, q in pr.items()]}]}, [], []
        old = sc.llama_greedy, sc.llama_completion
        sc.llama_greedy, sc.llama_completion = greedy, completion or (lambda url, body, pkg=None, *a: fake_llama_probs(body, pkg))
        try:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                fails = sc.first_token_gates(type("A", (), {"llama": "x", "draws": 200})(), P, msgs, None, loom_first, True)
        finally:
            sc.llama_greedy, sc.llama_completion = old
        return fails, out.getvalue()

    def test_deferred_references_fill_in_two_rounds(self):
        """gates.sh's one-model-at-a-time mode: a missing reference is pending until the next fill round. A header format's
        first-token checks need two rounds (the header steps, then everything after the header), within gates.sh's five."""
        import json as _json
        msgs = [{"role": "user", "content": "m"}]
        P = type("TP", (SPkg,), {"render_messages": staticmethod(lambda m, tools, th: "w1 w42 w43" if m == msgs else
                                                                   " ".join(f"w{t}" for t in PROBES[sc.PROBE_PROMPTS.index(m[0]["content"]) % 2]))})()
        filled, pending = set(), set()

        def deferred(answer):
            def f(*args, **kw):
                key = _json.dumps([list(map(str, args[1:3])), sorted(kw.items()) if kw else None], default=str)
                if key in filled:
                    return answer(*args, **kw)
                pending.add(key)
                return ({"_pending": True}, [], []) if answer is greedy else {"_pending": True}
            return f

        def greedy(url, ids, n, pkg, n_probs=5, **pen):
            pr = first_token_probs(list(ids), LLAMA, structural=True)
            return {"completion_probabilities": [{"top_logprobs": [{"id": t, "logprob": float(np.log(q))} for t, q in pr.items()]}]}, [], []
        loom = Loom()
        first = lambda messages, header, seed, presence_penalty=0.0, frequency_penalty=0.0, repeat_penalty=1.0: sc.first_text_id(
            SPkg(), loom.chat(1 if messages[0]["content"] == "m" else sc.PROBE_PROMPTS.index(messages[0]["content"]) % 2, seed,
                              1 + len(header), presence_penalty, frequency_penalty), header)
        old = sc.llama_greedy, sc.llama_completion
        sc.llama_greedy = deferred(greedy)
        sc.llama_completion = deferred(lambda url, body, pkg=None, *a: fake_llama_probs(body, pkg))
        try:
            rounds = 0
            while True:
                rounds += 1
                pending.clear()
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    fails = sc.first_token_gates(type("A", (), {"llama": "x", "draws": 200})(), P, msgs, None, first, True)
                if not pending:
                    break
                filled.update(pending)
                self.assertLess(rounds, 5)
        finally:
            sc.llama_greedy, sc.llama_completion = old
        self.assertEqual(rounds, 3, out.getvalue())   # two fill rounds, then the run that reads every answer from the cache
        self.assertEqual(fails, 0, out.getvalue())

    def first(self, mutant, structural):
        def f(messages, header, seed, presence_penalty=0.0, frequency_penalty=0.0, repeat_penalty=1.0):
            i = 1 if messages[0]["content"] == "m" else sc.PROBE_PROMPTS.index(messages[0]["content"]) % 2
            loom = Loom(mutant)
            if structural:
                self.assertEqual(header, HEADER)
                return sc.first_text_id(SPkg(), loom.chat(i, seed, 1 + len(header), presence_penalty, frequency_penalty), header)
            self.assertEqual(header, [])
            return loom.ask_first(i, seed, presence_penalty, frequency_penalty)
        return f

    def test_header_not_generated_fails(self):
        """A Loom that leaves out all or part of the header, or all of it on half its draws, and publishes its text as
        reasoning fails every first-token check."""
        for mutant in HEADER_MUTANTS:
            with self.subTest(mutant=mutant):
                fails, out = self.gates(SPkg(), self.first(mutant, True))
                self.assertEqual(fails, 4, out)

    def test_header_with_a_vllm_reference(self):
        """vLLM answers greedy requests only: the header is confirmed from its greedy log-probabilities, a correct Loom passes
        the unpenalized distribution (the penalized checks have no vLLM reference), one that skips the header fails."""
        pkg = type("VPkg", (SPkg,), {"cfg": {"source": {"kind": "safetensors", "repo": "r", "revision": "v"}}})()
        refuse = lambda *a: self.fail("a sampled request to the vLLM reference")
        fails, out = self.gates(pkg, self.first(None, True), completion=refuse)
        self.assertEqual(fails, 0, out)
        self.assertIn("OK   first-token distribution", out)
        fails, out = self.gates(pkg, self.first("noheader", True), completion=refuse)
        self.assertEqual(fails, 1, out)

    def test_main_path(self):
        """Text-first and header packages: a correct Loom passes all three first-token checks, one that gives no text token
        (or takes another channel) on half its draws fails all three."""
        for pkg in (Pkg(), SPkg()):
            structural = isinstance(pkg, SPkg)
            with self.subTest(structural=structural):
                fails, out = self.gates(pkg, self.first(None, structural))
                self.assertEqual(fails, 0, out)
                fails, out = self.gates(pkg, self.first("halfleave", structural))
                self.assertEqual(fails, 4, out)   # the distribution, the penalized distribution, both probe settings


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

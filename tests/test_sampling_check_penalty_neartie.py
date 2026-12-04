"""sampling_check.penalized_match's near-tie allowance against a simulated model: llama.cpp's penalized text changes only after
frequency counts build up, so its flips are near ties of the penalized logits that the penalty itself creates. A Loom whose
penalty is too weak (scaled to 0.8x, or presence dropped) flips a token or two later each time; scored by llama.cpp on Loom's own
text, its deficits add up past NEAR_TIE, so both fail. A correct penalty passes, and so do a genuine near tie at the same
position, numerics noise on every logit (also where two alternatives trade places on near ties all along), a split the tokenizer would
merge, and Loom ending its text at a near tie. Fake reference, no server."""
import random
import collections
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts"))
try:
    import sampling_check as sc  # noqa: E402
except ImportError:   # requests / tokenizers: not on every CI image
    sc = None

# raw log-probs of a repetitive model: "w1" (apple) far ahead, the alternatives 4.2 / 4.6 / 7 / 9 nats behind
RAW = {1: 0.0, 2: -4.2, 3: -4.6, 4: -7.0, 5: -9.0}
PROMPT = list(range(100, 120))   # no vocabulary token: counts come from the completion only
N = 48


END = 9      # the end of turn: a special token
MERGED = 77  # "w3 w2 ": one token the tokenizer prefers (MergingPkg) where Loom may produce w3, w2


class Tok:
    def decode(self, ids, skip_special_tokens=False):
        return "".join("" if i == END and skip_special_tokens else "<e>" if i == END else "w3 w2 " if i == MERGED else f"w{i} "
                       for i in ids)


class Pkg:
    tok = Tok()
    cfg = {}

    @staticmethod
    def ids(text):
        return [int(w[1:]) for w in text.split()]


class MergingPkg(Pkg):
    """A tokenizer that merges "w3 w2 " into MERGED (Loom may still produce w3, w2 as two tokens)."""
    @staticmethod
    def ids(text):
        out = []
        for w in text.split():
            t = int(w[1:])
            if out and out[-1] == 3 and t == 2:
                out[-1] = MERGED
            else:
                out.append(t)
        return out


class BytePkg:
    """A byte-level tokenizer: 50 and 51 are the two halves of an emoji (each decodes alone to U+FFFD), 52 a space."""
    PIECE = {1: b"w1 ", 2: b"w2 ", 3: b"w3 ", 4: b"w4 ", 50: b"\xf0\x9f", 51: b"\x98\x80", 52: b" "}
    cfg = {}

    class tok:
        @staticmethod
        def decode(ids, skip_special_tokens=False):
            return b"".join(b"" if i == END and skip_special_tokens else b"<e>" if i == END else BytePkg.PIECE[i]
                            for i in ids).decode("utf-8", "replace")

    @classmethod
    def ids(cls, text):
        b, out = text.encode(), []
        while b:
            t = next(t for t, p in cls.PIECE.items() if b.startswith(p))
            out.append(t)
            b = b[len(cls.PIECE[t]):]
        return out


def emoji_raw(seq):
    """The emoji model: after the first half the second follows, then a space; otherwise w1 leads, the emoji 2.3 nats back."""
    if seq[-1] == 50:
        return {51: 0.0, 1: -9.0, 2: -9.0, 3: -9.0, 4: -9.0, 50: -9.0}
    if seq[-1] == 51:
        return {52: 0.0, 1: -9.0, 2: -9.0, 3: -9.0, 4: -9.0, 50: -9.0}
    return {1: 0.0, 2: -2.0, 3: -2.6, 4: -3.4, 50: -2.3, 51: -12.0, 52: -12.0}


def emoji_generate(ids, n, presence, frequency, nudge=None):
    seq, tops = list(ids), []
    for _ in range(n):
        pos = len(seq) - len(PROMPT)
        counts = collections.Counter(seq[-sc.PENALTY_WINDOW:])
        base = emoji_raw(seq)
        raw = dict(base)
        if nudge and pos in nudge:
            raw[nudge[pos][0]] += nudge[pos][1]
        scored = {t: lp - counts[t] * frequency - (presence if counts[t] else 0.0) for t, lp in raw.items()}
        tops.append({"top_logprobs": [{"id": t, "logprob": lp} for t, lp in base.items()]})
        seq.append(max(scored, key=scored.get))
    return seq[len(ids):], tops


class Args:
    llama = "http://reference"


def generate(ids, n, presence, frequency, nudge=None, base=None):
    """Greedy penalized decoding of the simulated model from `ids` -> (tokens, top lists), stopping after END. nudge:
    {position: (token, nats) or {token: nats}} added to raw logits at absolute completion positions (Loom's numerics)."""
    base = base or RAW
    seq, tops = list(ids), []
    for _ in range(n):
        pos = len(seq) - len(PROMPT)
        counts = collections.Counter(seq[-sc.PENALTY_WINDOW:])
        raw = dict(base)
        if nudge and pos in nudge:
            for t, v in (nudge[pos].items() if isinstance(nudge[pos], dict) else [nudge[pos]]):
                raw[t] += v
        scored = {t: lp - counts[t] * frequency - (presence if counts[t] else 0.0) for t, lp in raw.items()}
        tops.append({"top_logprobs": [{"id": t, "logprob": lp} for t, lp in base.items()]})
        seq.append(max(scored, key=scored.get))
        if seq[-1] == END:
            break
    return seq[len(ids):], tops


@unittest.skipIf(sc is None, "sampling_check needs requests")
class NearTie(unittest.TestCase):
    def run_loom(self, scale=1.0, drop_presence=False, nudge=None, pending=False, base=None, pkg=Pkg):
        """Loom: the simulated model with its presence / frequency scaled (and presence optionally dropped)."""
        self.reruns = []

        def fake(url, ids, n, pkg, n_probs=5, **pen):
            if not pen:
                return {}, generate(ids, n, 0.0, 0.0, base=base)[0], []
            if list(ids) != PROMPT:
                self.reruns.append(len(ids) - len(PROMPT))
                if pending:
                    return {"_pending": True}, [], []
            toks, tops = generate(ids, n, pen["presence_penalty"], pen["frequency_penalty"], base=base)
            return {}, toks, tops

        def ask(presence_penalty=0.0, frequency_penalty=0.0):
            p = 0.0 if drop_presence else presence_penalty * scale
            toks = generate(PROMPT, N, p, frequency_penalty * scale, nudge, base)[0]
            return Pkg.tok.decode(toks, skip_special_tokens=True), toks[-1] == END   # (text, whether Loom ended it)
        old, sc.llama_greedy = sc.llama_greedy, fake
        try:
            return sc.penalty_reference(Args(), pkg(), PROMPT, ask, ask()[0])
        finally:
            sc.llama_greedy = old

    def flip(self):
        """Where llama.cpp's 1.5 / 0.5 text first leaves "w1", and its penalized top-2 gap there."""
        toks, tops = generate(PROMPT, N, 1.5, 0.5)
        at = toks.index(2)
        gap = sc.penalized_divergence(Pkg(), PROMPT, "w1 " * at + "w1 ", toks, tops, 1.5, 0.5)
        return at, gap

    def test_simulation_is_the_late_flip_case(self):
        at, (div, gap) = self.flip()
        self.assertGreaterEqual(at, 5)               # the text changes only after counts build up
        self.assertEqual(div, at)
        self.assertLess(gap, sc.NEAR_TIE)            # where the old allowance forgave anything after

    def test_correct_penalty_passes(self):
        c = self.run_loom()
        self.assertTrue(c and all(ok for _, ok in c), c)
        self.assertEqual(self.reruns, [])

    def test_genuine_near_tie_at_the_same_position_passes(self):
        at, _ = self.flip()
        c = self.run_loom(nudge={at: (1, 0.4)})     # Loom's numerics keep "w1" at llama.cpp's flip, then follow the penalties
        self.assertTrue(c and all(ok for _, ok in c), c)
        self.assertEqual(self.reruns, list(range(at + 1, N)))   # llama.cpp scores each of Loom's later positions

    def test_small_noise_at_every_position_passes(self):
        for seed in range(20):
            rng = random.Random(seed)
            c = self.run_loom(nudge={pos: (rng.choice(list(RAW)), rng.gauss(0, 0.03)) for pos in range(N)})
            self.assertTrue(c and all(ok for _, ok in c), (seed, c))

    def test_noise_on_every_logit_with_trading_alternatives_passes(self):
        base = {1: 0.0, 2: -1.28, 3: -1.23, 4: -5.0}   # two alternatives that trade places on near ties all along
        for seed in range(20):
            rng = random.Random(seed)
            noise = {pos: {t: rng.gauss(0, 0.1) for t in base} for pos in range(N)}
            c = self.run_loom(nudge=noise, base=base)
            self.assertTrue(c and all(ok for _, ok in c), (seed, c))

    def test_noise_on_every_logit_does_not_hide_a_weak_penalty(self):
        for seed in range(5):
            rng = random.Random(seed)
            noise = {pos: {t: rng.gauss(0, 0.1) for t in RAW} for pos in range(N)}
            c = self.run_loom(scale=0.8, nudge=noise)
            self.assertFalse(all(ok for _, ok in c), (seed, c))

    def test_split_the_tokenizer_would_merge_passes(self):
        at, _ = self.flip()
        c = self.run_loom(nudge={at: (1, 0.4)}, pkg=MergingPkg)   # Loom's later "w3 w2 " re-encodes to one token
        self.assertTrue(c and all(ok for _, ok in c), c)

    def test_deferred_scoring_with_many_splits_takes_one_round(self):
        """gates.sh's LLAMA_DEFER: a missing reference is pending until the next fill round. llama.cpp's answers take one
        round, the scoring of Loom's text one more, however many splits Loom's text holds."""
        at, _ = self.flip()
        cache, rounds, real = set(), 0, generate

        def fake(url, ids, n, pkg, n_probs=5, **pen):
            key = (tuple(ids), n, tuple(sorted(pen.items())))
            if key not in cache:
                pending.append(key)
                return {"_pending": True}, [], []
            toks, tops = real(ids, n, pen.get("presence_penalty", 0.0), pen.get("frequency_penalty", 0.0))
            return {}, toks, tops

        def ask(presence_penalty=0.0, frequency_penalty=0.0):
            toks = real(PROMPT, N, presence_penalty, frequency_penalty, {at: (1, 0.4)})[0]
            return Pkg.tok.decode(toks, skip_special_tokens=True), toks[-1] == END
        self.assertGreaterEqual(ask(1.5, 0.5)[0].count("w3 w2 "), 3)   # at least 3 splits MergingPkg merges
        old, sc.llama_greedy = sc.llama_greedy, fake
        try:
            while True:
                pending = []
                c = sc.penalty_reference(Args(), MergingPkg(), PROMPT, ask, ask()[0])
                if not pending:
                    break
                cache.update(pending)
                rounds += 1
        finally:
            sc.llama_greedy = old
        self.assertTrue(c and all(ok for _, ok in c), c)
        self.assertEqual(rounds, 2)

    def test_emoji_split_into_byte_tokens_passes(self):
        """A correct Loom with one genuine near tie whose later text holds an emoji split into two byte tokens."""
        def fake(url, ids, n, pkg, n_probs=5, **pen):
            if not pen:
                return {}, emoji_generate(ids, n, 0.0, 0.0)[0], []
            toks, tops = emoji_generate(ids, n, pen["presence_penalty"], pen["frequency_penalty"])
            # llama-server leaves out the list of a token that ends inside a UTF-8 character (bench_common.llama_greedy)
            cut = next((i for i, t in enumerate(toks) if t == 50), len(toks))
            if n == 1 and cut == 0:
                nonlocal skipped
                skipped += 1
            return {}, toks, tops[:cut]
        llama = emoji_generate(PROMPT, N, 1.5, 0.5)[0]
        tried = skipped = 0
        old, sc.llama_greedy = sc.llama_greedy, fake
        try:
            for pos, amt in ((p, a) for p in range(N) for a in (0.3, 0.6, 0.9)):
                for t in (2, 3, 4, 50, 1):
                    toks = emoji_generate(PROMPT, N, 1.5, 0.5, {pos: (t, amt)})[0]
                    text = BytePkg.tok.decode(toks)
                    if toks == llama or 50 not in toks[pos:] or "\ufffd" in text:   # a reply cut inside the emoji
                        continue
                    lr, lgen, lcp = fake("u", PROMPT, N, BytePkg(), presence_penalty=1.5, frequency_penalty=0.5)
                    if (sc.penalized_divergence(BytePkg, PROMPT, text, lgen, lcp, 1.5, 0.5)[1] or 9) >= sc.NEAR_TIE:
                        continue
                    tried += 1
                    c = sc.penalized_match("u", BytePkg, PROMPT, text, lr, lgen, lcp, dict(presence_penalty=1.5, frequency_penalty=0.5),
                                           False)
                    self.assertEqual(c, [], (pos, amt, t, c))
                    break
        finally:
            sc.llama_greedy = old
        self.assertGreater(tried, 0)
        self.assertGreater(skipped, 0)   # some scoring answer came back without a list

    def test_loom_ending_at_a_near_tie_passes(self):
        base = {**RAW, END: -4.9}   # the end of turn 0.7 nats below llama.cpp's flip
        toks, _ = generate(PROMPT, N, 1.5, 0.5, base=base)
        at = toks.index(2)
        c = self.run_loom(nudge={at: (END, 0.8)}, base=base)
        self.assertTrue(c and all(ok for _, ok in c), c)
        self.assertEqual(self.reruns, [])            # position `at` is llama.cpp's own top list

    def test_loom_ending_far_below_the_top_fails(self):
        base = {**RAW, END: -6.0}
        toks, _ = generate(PROMPT, N, 1.5, 0.5, base=base)
        c = self.run_loom(nudge={toks.index(2): (END, 2.0)}, base=base)
        self.assertFalse(all(ok for _, ok in c), c)

    def test_penalty_scaled_to_0_8_fails(self):
        c = self.run_loom(scale=0.8)
        self.assertFalse(all(ok for _, ok in c), c)
        self.assertIn("scored by llama.cpp", " ".join(n for n, ok in c if not ok))

    def test_presence_dropped_fails(self):
        c = self.run_loom(drop_presence=True)
        self.assertFalse(all(ok for _, ok in c), c)
        self.assertIn("scored by llama.cpp", " ".join(n for n, ok in c if not ok))

    def test_loom_token_not_near_the_penalized_top_fails(self):
        at, _ = self.flip()
        c = self.run_loom(nudge={at: (5, 20.0)})    # top-2 gap is small, but Loom's token is far below both
        self.assertFalse(all(ok for _, ok in c), c)

    def test_pending_rerun_never_passes(self):
        at, _ = self.flip()
        c = self.run_loom(nudge={at: (1, 0.4)}, pending=True)
        self.assertFalse(all(ok for _, ok in c), c)
        self.assertIn("pending", " ".join(n for n, ok in c if not ok))


if __name__ == "__main__":
    unittest.main()

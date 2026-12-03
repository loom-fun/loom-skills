"""sampling_check.repeat_reference: repeat_penalty against the reference inside llama.cpp's 64-token window, and the
"changes the completion" check only where the reference's completion changes too. Fake reference, no server."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts"))
try:
    import sampling_check as sc  # noqa: E402
except ImportError:   # requests / tokenizers: not on every CI image
    sc = None


class Tok:
    def decode(self, ids, skip_special_tokens=False):
        return "".join("<e>" if i == 9 and not skip_special_tokens else ("" if i == 9 else f"w{i} ") for i in ids)


class Pkg:
    tok = Tok()
    cfg = {}

    @staticmethod
    def ids(text):
        return [int(w[1:]) for w in text.split()]


class Args:
    llama = "http://reference"


@unittest.skipIf(sc is None, "sampling_check needs requests")
class RepeatReference(unittest.TestCase):
    def run_with(self, by_value, plain, loom_by_value, loom_plain, prompt=20, top=None, pen=None):
        """by_value: the reference's tokens per repeat_penalty; loom_by_value: Loom's text per value."""
        asked = []

        def fake(url, ids, n, pkg, n_probs=5, **extra):
            self.assertEqual(n, 64 - prompt)
            toks = list(by_value.get(extra.get("repeat_penalty"), plain))
            cp = [{"top_logprobs": [{"id": t, "logprob": lp} for t, lp in (top or {}).get(i, [])]} for i in range(len(toks))]
            return {}, toks, cp

        def ask(value):
            asked.append(value)
            return loom_by_value[value]
        self.pen_bodies = []

        def fake_completion(url, body, pkg=None, salt=""):   # the penalized log-probs request: {id: prob} or pending
            self.pen_bodies.append(body)
            if pen == "pending":
                return {"_pending": True}
            return {"completion_probabilities": [{"top_probs": [{"id": t, "prob": p} for t, p in (pen or {}).items()]}]}
        old, sc.llama_greedy = sc.llama_greedy, fake
        old_c, sc.llama_completion = sc.llama_completion, fake_completion
        try:
            checks = sc.repeat_reference(Args(), Pkg(), list(range(prompt)), ask, loom_plain)
        finally:
            sc.llama_greedy, sc.llama_completion = old, old_c
        self.asked = asked
        return dict(checks)

    def test_agrees_and_changes(self):
        c = self.run_with({1.5: [1, 2, 9]}, [1, 1, 1], {1.5: "w1 w2 "}, "w1 w1 w1 ")
        self.assertEqual(list(c.values()), [True, True])
        self.assertEqual(self.asked, [1.5])

    def test_steps_up_until_the_reference_changes(self):
        c = self.run_with({3.0: [1, 2, 9]}, [1, 1, 1], {3.0: "w1 w2 "}, "w1 w1 w1 ")
        self.assertEqual(list(c.values()), [True, True])
        self.assertEqual(self.asked, [3.0])

    def test_robust_reference_skips(self):
        c = self.run_with({}, [1, 1, 1], {}, "w1 w1 w1 w1 ")
        self.assertEqual(c, {})
        self.assertEqual(self.asked, [])

    def test_divergence_fails(self):
        c = self.run_with({2.0: [1, 2, 3]}, [1, 1, 1], {2.0: "w1 w3 w3 "}, "w1 w1 w1 ")
        self.assertIn(False, c.values())

    def test_matching_the_unpenalized_text_fails(self):
        c = self.run_with({2.0: [1, 1, 1, 2]}, [1, 1, 1, 1], {2.0: "w1 w1 w1 w2 "}, "w1 w1 w1 w2 ")
        self.assertEqual(list(c.values()), [True, False])

    def test_near_tie_outside_the_window_passes(self):
        # step 1: the reference takes 50, Loom 51; neither is in the window (prompt 0..19 and token 1), 0.1 nats apart
        c = self.run_with({2.0: [1, 50, 2]}, [1, 1, 1], {2.0: "w1 w51 w2 "}, "w1 w1 w1 ", top={1: [(50, -3.3), (51, -3.4), (1, -1.0)]})
        self.assertTrue(all(c.values()))
        self.assertFalse([k for k in c if "== reference" in k])

    def test_wide_gap_outside_the_window_fails(self):
        c = self.run_with({2.0: [1, 50, 2]}, [1, 1, 1], {2.0: "w1 w51 w2 "}, "w1 w1 w1 ", top={1: [(50, -1.0), (51, -3.4)]})
        self.assertIn(False, c.values())

    def test_penalized_token_gets_no_allowance(self):
        c = self.run_with({2.0: [1, 50, 2]}, [1, 1, 1], {2.0: "w1 w5 w2 "}, "w1 w1 w1 ", top={1: [(50, -3.3), (5, -3.31)]})
        self.assertIn(False, c.values())

    def test_listed_prefix_is_not_looms_token(self):
        # Loom's token 512 is not listed; listed 51 decodes to a prefix of it ("w51" of "w512"): no allowance
        c = self.run_with({2.0: [1, 50, 2]}, [1, 1, 1], {2.0: "w1 w512 w2 "}, "w1 w1 w1 ", top={1: [(50, -3.3), (51, -3.4)]})
        self.assertIn(False, c.values())

    PEN = {2.0: [1, 5, 2]}   # the reference takes 5 (in the window: a repeat), Loom 51

    def test_penalized_near_tie_passes(self):
        # probs 0.30 vs 0.20: gap ln(1.5) = 0.41 nats < NEAR_TIE
        c = self.run_with(self.PEN, [1, 1, 1], {2.0: "w1 w51 w2 "}, "w1 w1 w1 ", pen={5: 0.30, 51: 0.20})
        self.assertTrue(all(c.values()))
        self.assertFalse([k for k in c if "== reference" in k])
        (b,) = self.pen_bodies
        self.assertEqual((b["prompt"], b["n_predict"], b["post_sampling_probs"], b["samplers"], b["temperature"], b["top_k"], b["repeat_penalty"]),
                         (list(range(20)) + [1], 1, True, ["penalties", "temperature"], 1.0, 0, 2.0))

    def test_penalized_large_gap_fails(self):
        c = self.run_with(self.PEN, [1, 1, 1], {2.0: "w1 w51 w2 "}, "w1 w1 w1 ", pen={5: 0.60, 51: 0.05})
        self.assertIn(False, c.values())

    def test_penalized_token_not_listed_fails(self):
        c = self.run_with(self.PEN, [1, 1, 1], {2.0: "w1 w51 w2 "}, "w1 w1 w1 ", pen={5: 0.30})
        self.assertIn(False, c.values())

    def test_penalized_pending_skips_after_one_request(self):
        c = self.run_with(self.PEN, [1, 1, 1], {2.0: "w1 w51 w2 "}, "w1 w1 w1 ", pen="pending")
        self.assertEqual(c, {})
        self.assertEqual(len(self.pen_bodies), 1)

    def test_agreement_asks_nothing_more(self):
        self.run_with({2.0: [1, 2, 9]}, [1, 1, 1], {2.0: "w1 w2 "}, "w1 w1 w1 ")
        self.assertEqual(self.pen_bodies, [])

    def test_truncated_lists_get_no_allowance(self):
        c = self.run_with({2.0: [1, 50, 2]}, [1, 1, 1], {2.0: "w1 w51 w2 "}, "w1 w1 w1 ", top={})
        self.assertIn(False, c.values())

    def test_long_prompt_keeps_the_change_check(self):
        c = sc.repeat_reference(Args(), Pkg(), list(range(60)), lambda v: "a", "b")
        self.assertEqual([ok for _, ok in c], [True])
        c = sc.repeat_reference(Args(), Pkg(), list(range(60)), lambda v: "b", "b")
        self.assertEqual([ok for _, ok in c], [False])

    def test_pending_asks_every_value_once_then_returns(self):
        calls = []

        def fake(url, ids, n, pkg, n_probs=5, **extra):
            calls.append(extra.get("repeat_penalty"))
            return {"_pending": True}, [], []
        old, sc.llama_greedy = sc.llama_greedy, fake
        try:
            c = sc.repeat_reference(Args(), Pkg(), list(range(20)), lambda v: self.fail("no Loom ask"), "b")
        finally:
            sc.llama_greedy = old
        self.assertEqual(c, [])
        self.assertEqual(calls, [None] + list(sc.REPEAT_LADDER))

    def test_empty_reference_fails(self):
        c = self.run_with({v: [] for v in sc.REPEAT_LADDER}, [1, 1, 1], {}, "w1 ")
        self.assertEqual(list(c.values()), [False])

    def test_late_value_found_in_one_pass(self):
        c = self.run_with({5.0: [1, 2, 9]}, [1, 1, 1], {5.0: "w1 w2 "}, "w1 w1 w1 ")
        self.assertEqual(list(c.values()), [True, True])


class PieceTok:
    """Pieces 10 'a', 11 ' a', 12 ' ', 13 'b'; encode takes the longest piece."""
    PIECES = {10: "a", 11: " a", 12: " ", 13: "b"}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.PIECES[i] for i in ids)

    def encode(self, text):
        out = []
        while text:
            i = max((k for k, v in self.PIECES.items() if text.startswith(v)), key=lambda k: len(self.PIECES[k]))
            out.append(i)
            text = text[len(self.PIECES[i]):]
        return out


class PiecePkg:
    tok = PieceTok()
    cfg = {}
    ids = staticmethod(PieceTok().encode)


@unittest.skipIf(sc is None, "sampling_check needs requests")
class SplitToken(unittest.TestCase):
    def test_a_token_that_only_starts_looms_goes_one_back(self):
        # the reference writes "a", " ", then "b"; Loom writes "a a": its second token is ' a', not the reference's ' '
        bodies = []

        def fake(url, body, pkg=None, salt=""):
            bodies.append(body)
            return {"completion_probabilities": [{"top_probs": [{"id": 12, "prob": 0.5}, {"id": 11, "prob": 0.3}]}]}
        old, sc.llama_completion = sc.llama_completion, fake
        try:
            gap, pending = sc.penalized_tie(Args(), PiecePkg(), [7], "a a", [10, 12, 13], 2, 2.0)
        finally:
            sc.llama_completion = old
        self.assertEqual(bodies[0]["prompt"], [7, 10])
        self.assertFalse(pending)
        self.assertAlmostEqual(gap, 0.5108, places=3)


class ByteTok:
    """Byte-fallback tokens: 1 = ' apple', 2 and 3 = the first two and last two bytes of an emoji, 9 = end of turn."""
    BYTES = {1: b" apple", 2: "🍎".encode()[:2], 3: "🍎".encode()[2:], 4: b" ok"}

    def decode(self, ids, skip_special_tokens=False):
        text = b"".join(self.BYTES.get(i, b"") for i in ids).decode("utf-8", errors="replace")
        return text + ("" if skip_special_tokens else "<e>" * ids.count(9))


class BytePkg:
    tok = ByteTok()


@unittest.skipIf(sc is None, "sampling_check needs requests")
class PartialCharacter(unittest.TestCase):
    def test_a_split_emoji_matches(self):   # the reference's prefix ends inside the emoji after token 2
        self.assertEqual(sc.penalized_divergence(BytePkg(), [], " apple🍎 ok", [1, 2, 3, 4], [], 0.0, 0.0), (4, None))
        self.assertEqual(sc.penalized_divergence(BytePkg(), [], " apple🍎", [1, 2, 3, 9], [], 0.0, 0.0), (4, None))

    def test_another_character_still_diverges(self):
        self.assertEqual(sc.penalized_divergence(BytePkg(), [], " apple🍐 ok", [1, 2, 3, 4], [], 0.0, 0.0)[0], 2)


if __name__ == "__main__":
    unittest.main()

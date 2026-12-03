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
    def run_with(self, repeated, plain, loom_repeat, loom_plain, prompt=20, top=None):
        seen = []

        def fake(url, ids, n, pkg, n_probs=5, **extra):
            seen.append((n, extra))
            if extra.get("repeat_penalty"):
                cp = [{"top_logprobs": [{"id": t, "logprob": lp} for t, lp in (top or {}).get(i, [])]} for i in range(len(repeated))]
                return {}, list(repeated), cp
            return {}, list(plain), []
        old, sc.llama_greedy = sc.llama_greedy, fake
        try:
            checks = sc.repeat_reference(Args(), Pkg(), list(range(prompt)), loom_repeat, loom_plain)
        finally:
            sc.llama_greedy = old
        self.assertEqual({n for n, _ in seen}, {64 - prompt})
        return dict(checks)

    def test_agrees_and_changes(self):
        c = self.run_with([1, 2, 9], [1, 1, 1], "w1 w2 ", "w1 w1 w1 ")
        self.assertEqual(list(c.values()), [True, True])

    def test_reference_unchanged_skips_the_change_check(self):
        c = self.run_with([1, 1, 1], [1, 1, 1], "w1 w1 w1 w1 ", "w1 w1 w1 w1 ")
        self.assertEqual(list(c.values()), [True])

    def test_divergence_fails(self):
        c = self.run_with([1, 2, 3], [1, 1, 1], "w1 w3 w3 ", "w1 w1 w1 ")
        self.assertIn(False, c.values())

    def test_near_tie_outside_the_window_passes(self):
        # step 1: the reference takes 50, Loom 51; neither is in the window (prompt 0..19 and token 1), 0.1 nats apart
        c = self.run_with([1, 50, 2], [1, 1, 1], "w1 w51 w2 ", "w1 w1 w1 ", top={1: [(50, -3.3), (51, -3.4), (1, -1.0)]})
        self.assertNotIn("repeat_penalty greedy == reference", " ".join(c))
        self.assertTrue(all(c.values()))

    def test_wide_gap_outside_the_window_fails(self):
        c = self.run_with([1, 50, 2], [1, 1, 1], "w1 w51 w2 ", "w1 w1 w1 ", top={1: [(50, -1.0), (51, -3.4)]})
        self.assertIn(False, c.values())

    def test_penalized_token_gets_no_allowance(self):
        # Loom's token 5 is in the window (a prompt token): its penalized logit is unknown
        c = self.run_with([1, 50, 2], [1, 1, 1], "w1 w5 w2 ", "w1 w1 w1 ", top={1: [(50, -3.3), (5, -3.31)]})
        self.assertIn(False, c.values())

    def test_listed_prefix_is_not_looms_token(self):
        # Loom's token 512 is not listed; listed 51 decodes to a prefix of it ("w51" of "w512"): no allowance
        c = self.run_with([1, 50, 2], [1, 1, 1], "w1 w512 w2 ", "w1 w1 w1 ", top={1: [(50, -3.3), (51, -3.4)]})
        self.assertIn(False, c.values())

    def test_truncated_lists_get_no_allowance(self):
        c = self.run_with([1, 50, 2], [1, 1, 1], "w1 w51 w2 ", "w1 w1 w1 ", top={})
        self.assertIn(False, c.values())

    def test_long_prompt_falls_back_to_the_property(self):
        c = sc.repeat_reference(Args(), Pkg(), list(range(60)), "a", "b")
        self.assertEqual([ok for _, ok in c], [True])


if __name__ == "__main__":
    unittest.main()

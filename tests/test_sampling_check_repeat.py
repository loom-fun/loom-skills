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


class Args:
    llama = "http://reference"


@unittest.skipIf(sc is None, "sampling_check needs requests")
class RepeatReference(unittest.TestCase):
    def run_with(self, repeated, plain, loom_repeat, loom_plain, prompt=20):
        seen = []

        def fake(url, ids, n, pkg, n_probs=5, **extra):
            seen.append((n, extra))
            return {}, list(repeated if extra.get("repeat_penalty") else plain), []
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

    def test_long_prompt_falls_back_to_the_property(self):
        c = sc.repeat_reference(Args(), Pkg(), list(range(60)), "a", "b")
        self.assertEqual([ok for _, ok in c], [True])


if __name__ == "__main__":
    unittest.main()

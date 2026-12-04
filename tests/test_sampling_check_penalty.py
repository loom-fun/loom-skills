"""sampling_check.penalty_reference: presence / frequency penalties step up PENALTY_LADDER until llama.cpp's repetitive greedy text
changes; Loom must match llama.cpp at every step up to that one and change its own text there. A too-weak Loom fails at the first
step where llama.cpp's text changes; no step changing llama.cpp's text fails. Fake reference, no server."""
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


PLAIN = [1, 1, 1, 1]   # llama.cpp's unpenalized "apple apple ..."


@unittest.skipIf(sc is None, "sampling_check needs requests")
class PenaltyReference(unittest.TestCase):
    def run_with(self, ref_by_step, loom_by_step, pending=False):
        """ref_by_step / loom_by_step: {(presence, frequency): llama.cpp tokens / Loom text}; a missing step = the unpenalized output."""
        sent, asked = [], []

        def fake(url, ids, n, pkg, n_probs=5, **pen):
            key = (pen.get("presence_penalty"), pen.get("frequency_penalty")) if pen else None
            sent.append(key)
            if pending:
                return {"_pending": True}, [], []
            toks = list(PLAIN if key is None else ref_by_step.get(key, PLAIN))
            return {}, toks, [{"top_logprobs": []} for _ in toks]

        def ask(presence_penalty, frequency_penalty):
            asked.append((presence_penalty, frequency_penalty))
            return loom_by_step.get((presence_penalty, frequency_penalty), "w1 w1 w1 w1 ")
        old, sc.llama_greedy = sc.llama_greedy, fake
        try:
            checks = sc.penalty_reference(Args(), Pkg(), list(range(20)), ask, "w1 w1 w1 w1 ")
        finally:
            sc.llama_greedy = old
        self.sent, self.asked = sent, asked
        return checks

    def test_changes_at_the_first_step(self):
        c = self.run_with({(1.5, 0.5): [1, 2, 3]}, {(1.5, 0.5): "w1 w2 w3 "})
        self.assertTrue(c and all(ok for _, ok in c), c)
        self.assertEqual(self.sent, [None] + list(sc.PENALTY_LADDER))   # every request before any answer is read
        self.assertEqual(sorted(set(self.asked)), [(1.5, 0.5)])

    def test_steps_up_while_both_engines_repeat(self):
        c = self.run_with({(1.5, 1.0): [1, 2, 3]}, {(1.5, 1.0): "w1 w2 w3 "})
        self.assertTrue(c and all(ok for _, ok in c), c)
        self.assertEqual(sorted(set(self.asked)), [(1.5, 0.5), (1.5, 1.0)])
        self.assertIn("presence 1.5, frequency 1.0", " ".join(n for n, _ in c))

    def test_too_weak_loom_fails_where_llama_changes(self):
        c = self.run_with({(1.5, 0.5): [1, 2, 3], (1.5, 1.0): [1, 2, 3], (2.0, 2.0): [1, 2, 3]}, {(2.0, 2.0): "w1 w2 w3 "})
        self.assertFalse(all(ok for _, ok in c), c)
        self.assertEqual(sorted(set(self.asked)), [(1.5, 0.5)])   # never reaches the step where Loom's text would change

    def test_loom_changes_before_llama_fails(self):
        c = self.run_with({(1.5, 1.0): [1, 2, 3]}, {(1.5, 0.5): "w1 w4 ", (1.5, 1.0): "w1 w2 w3 "})
        self.assertFalse(all(ok for _, ok in c), c)

    def test_no_step_changes_llama_fails(self):
        c = self.run_with({}, {})
        self.assertFalse(all(ok for _, ok in c), c)

    def test_pending_reference_defers(self):
        self.assertEqual(self.run_with({}, {}, pending=True), [])
        self.assertEqual(self.asked, [])


if __name__ == "__main__":
    unittest.main()

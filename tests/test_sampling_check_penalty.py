"""sampling_check.penalty_step: presence/frequency penalties step up PENALTY_LADDER until Loom's repetitive greedy text changes
(a model can repeat through presence 1.5 / frequency 0.5, llama.cpp too); the llama.cpp comparison uses the step it stopped at."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts"))
try:
    import sampling_check as sc  # noqa: E402
except ImportError:   # requests / tokenizers: not on every CI image
    sc = None


@unittest.skipIf(sc is None, "sampling_check needs requests")
class PenaltyStep(unittest.TestCase):
    def run_with(self, changes_at):
        asked = []

        def ask(presence_penalty, frequency_penalty):
            asked.append((presence_penalty, frequency_penalty))
            return "changed" if (presence_penalty, frequency_penalty) in changes_at else "apple apple"
        pen, text = sc.penalty_step(ask, "apple apple")
        return pen, text, asked

    def test_first_step_changes(self):
        pen, text, asked = self.run_with({(1.5, 0.5), (1.5, 1.0), (2.0, 2.0)})
        self.assertEqual((pen, text, asked), ({"presence_penalty": 1.5, "frequency_penalty": 0.5}, "changed", [(1.5, 0.5)]))

    def test_steps_up_until_the_text_changes(self):
        pen, text, asked = self.run_with({(1.5, 1.0), (2.0, 2.0)})
        self.assertEqual(pen, {"presence_penalty": 1.5, "frequency_penalty": 1.0})
        self.assertEqual(text, "changed")
        self.assertEqual(asked, [(1.5, 0.5), (1.5, 1.0)])

    def test_never_changes_fails_on_the_last_step(self):
        pen, text, asked = self.run_with(set())
        self.assertEqual(pen, {"presence_penalty": 2.0, "frequency_penalty": 2.0})
        self.assertEqual(text, "apple apple")
        self.assertEqual(asked, list(sc.PENALTY_LADDER))


if __name__ == "__main__":
    unittest.main()

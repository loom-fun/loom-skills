import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts"))
from spec_check import invalid_text  # noqa: E402


def reply(reasoning="", content="", calls=(), finish="length", n=400):
    return {"reasoning": reasoning, "content": content, "calls": list(calls), "finish": finish, "n": n}


class InvalidText(unittest.TestCase):
    def test_empty_reply_cut_at_its_limit(self):
        self.assertEqual(invalid_text(reply()), 0)
        self.assertEqual(invalid_text(reply(reasoning=None)), 0)

    def test_valid_replies(self):
        self.assertIsNone(invalid_text(reply(reasoning="We need")))
        self.assertIsNone(invalid_text(reply(calls=[{"name": "f"}])))
        self.assertIsNone(invalid_text(reply(finish="stop", n=1)))
        self.assertIsNone(invalid_text(reply(n=4)))   # a few header tokens only

    def test_invalid_character(self):
        self.assertEqual(invalid_text(reply(content="ab\ufffdc")), 2)
        self.assertIsNone(invalid_text(reply(content="ab\ufffd")))   # a character the limit cut


if __name__ == "__main__":
    unittest.main()

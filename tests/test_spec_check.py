"""spec_check.py compare on recorded replies (no server), its long requests, and gates.sh's reuse of an earlier spec pass."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills/loom-benchmark/scripts"
sys.path.insert(0, str(SCRIPTS))
import spec_check  # noqa: E402

BAD = "\ufffd"


def reply(content="fine", reasoning="", finish="stop", long=True, i=0):
    return {"i": i, "long": long, "request": {"messages": [{"role": "user", "content": str(i)}], "temperature": 0}, "finish": finish, "n": 4,
            "content": content, "reasoning": reasoning, "calls": []}


class Compare(unittest.TestCase):
    def verdict(self, target, draft):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for name, rows in (("t", target), ("d", draft)):
                paths.append(os.path.join(d, name))
                Path(paths[-1]).write_text("".join(json.dumps(r) + "\n" for r in rows))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                rc = spec_check.compare(*paths)
        return rc, out.getvalue()

    def test_identical_replies_pass_and_a_difference_fails(self):
        rc, out = self.verdict([reply()], [reply()])
        self.assertEqual(rc, 0, out)
        self.assertIn("1 long-context replies", out)
        self.assertEqual(self.verdict([reply()], [reply("wrong")])[0], 1)
        self.assertEqual(self.verdict([reply(), reply(i=1)], [reply()])[0], 1)   # a missing reply

    def test_an_invalid_character_fails(self):
        self.assertEqual(self.verdict([reply()], [reply(f"a{BAD}b")])[0], 1)
        self.assertEqual(self.verdict([reply(f"a{BAD}b")], [reply(f"a{BAD}b")])[0], 1)               # in both, long: the same kernel bug
        self.assertEqual(self.verdict([reply(f"a{BAD}b", long=False)], [reply(f"a{BAD}b", long=False)])[0], 0)   # in both, short: the model's

    def test_only_the_last_character_of_a_cut_reply_may_be_half_a_character(self):
        for r, bad in ((reply(f"a{BAD}", finish="length"), False), (reply("", f"a{BAD}", finish="length"), False),
                       (reply("text", f"a{BAD}", finish="length"), True), (reply(f"a{BAD}"), True), (reply(f"{BAD}a", finish="length"), True)):
            with self.subTest(r=r):
                self.assertEqual(spec_check.invalid_text(r) is not None, bad)

    def test_long_requests_fit_the_context(self):
        try:
            count = [len(spec_check.long_set("m", c)) for c in (8192, 18000, 32768, 40960)]
        except ImportError:   # bench_common's requests: not on every CI image
            self.skipTest("needs requests")
        self.assertEqual(count, [0, 4, 4, 7])


class Reuse(unittest.TestCase):
    def test_a_pass_without_long_replies_is_not_reused_for_one_with_them(self):
        """gates.sh passed_before: qualify.sh's quick pass must not stand in for the full level's spec gate."""
        text = (SCRIPTS / "gates.sh").read_text()
        body = text[text.index("passed_before() {"):]
        code = body[body.index("<<'PY'\n") + 6:body.index("\nPY\n")]

        def reused(row, name, level, spec_long):
            with tempfile.TemporaryDirectory() as d:
                Path(d, "gates_runs.jsonl").write_text(json.dumps({"pkg_hash": "h", **row}) + "\n")
                return subprocess.run([sys.executable, "-c", code, "h", name, level, spec_long], cwd=d).returncode == 0
        old, new = ({"level": lv, "gates": {"spec": {"pass": True, **x}, "golden": {"pass": True}}} for lv, x in (("quick", {}), ("full", {"long": True})))
        self.assertFalse(reused(old, "spec", "full", "1"))
        self.assertFalse(reused(dict(old, level="full"), "spec", "full", "1"))   # a full pass from before the long replies
        self.assertTrue(reused(old, "spec", "quick", "0"))
        self.assertTrue(reused(old, "golden", "full", "1"))
        self.assertTrue(reused(new, "spec", "full", "1"))
        self.assertTrue(reused(new, "spec", "quick", "0"))


if __name__ == "__main__":
    unittest.main()

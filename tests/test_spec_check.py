"""spec_check.py compare on recorded replies (no server), its long requests, and gates.sh's reuse of an earlier spec pass."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock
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

    def test_an_empty_reply_cut_at_its_limit_fails(self):
        empty, cut = dict(reply("", finish="length"), n=400), dict(reply("text", finish="length"), n=400)
        self.assertEqual(self.verdict([cut], [empty])[0], 1)
        self.assertEqual(self.verdict([empty], [empty])[0], 1)                                                       # in both, long
        self.assertEqual(self.verdict([dict(empty, long=False)], [dict(empty, long=False)])[0], 0)   # in both, short: the model's

    def test_only_the_last_character_of_a_cut_reply_may_be_half_a_character(self):
        for r, bad in ((reply(f"a{BAD}", finish="length"), False), (reply("", f"a{BAD}", finish="length"), False),
                       (reply("text", f"a{BAD}", finish="length"), True), (reply(f"a{BAD}"), True), (reply(f"{BAD}a", finish="length"), True)):
            with self.subTest(r=r):
                self.assertEqual(spec_check.invalid_text(r) is not None, bad)

    def test_a_reference_without_log_probs_fails_and_the_check_goes_on(self):
        """Deferred references (gates.sh, one model at a time) are placeholders without log-probs: every comparison must still ask for its own."""
        class Package:   # bench_common.Package's calls in near_tie_divergence, on whitespace tokens
            class tok:
                decode = staticmethod(lambda ids: " ".join(map(str, ids)))

            def __init__(self, path): pass
            def render_messages(self, *a, **k): return "p"
            def raw_from_chat(self, message, *a): return message
            def ids(self, text): return [sum(map(ord, w)) for w in text.split()]
        asked = []
        for ref in ({}, {"error": "x"}, {"_pending": True, "content": "", "completion_probabilities": []}):
            def llama_greedy(url, ids, n, pkg, **k):
                asked.append(ids)
                return ref, [], []
            stub = types.SimpleNamespace(Package=Package, llama_greedy=llama_greedy, near_tie_at=None)
            target = [dict(reply("a b", i=i), message=f"a b{i}") for i in range(3)]
            draft = [dict(reply("a c", i=i), message=f"a c{i}") for i in range(3)]
            with self.subTest(ref=ref), unittest.mock.patch.dict(sys.modules, bench_common=stub), tempfile.TemporaryDirectory() as d:
                asked.clear()
                paths = [os.path.join(d, n) for n in "td"]
                for path, rows in zip(paths, (target, draft)):
                    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    rc = spec_check.compare(*paths, pkg="p", llama="http://x")
                self.assertEqual(rc, 1, out.getvalue())
                self.assertEqual(len(asked), 3)   # one round asks for all of them
                self.assertEqual(out.getvalue().count("no log-probs"), 3)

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

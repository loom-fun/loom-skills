"""spec_check.py compare --strict: drafted == undrafted with no near-tie path, and drafting must have been exercised."""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts"))
import spec_check  # noqa: E402

METRICS = 'loom_serve_draft{field="draft_proposed_tokens"} {p}\nloom_serve_draft{field="draft_accepted_inputs"} {a}\n'


def rec(i, content, temp=0):
    return {"i": i, "request": {"messages": [{"role": "user", "content": f"q{i}"}], "temperature": temp},
            "message": {"content": content}, "finish": "stop", "n": 5, "content": content, "reasoning": None, "calls": []}


class SpecStrictTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.near_tie = spec_check.near_tie_divergence
        # Strict mode must never consult llama.cpp: any call fails the test.
        spec_check.near_tie_divergence = lambda *a: self.fail("strict mode used the near-tie path")

    def tearDown(self):
        spec_check.near_tie_divergence = self.near_tie
        self.tmp.cleanup()

    def write(self, name, rows):
        p = os.path.join(self.tmp.name, name)
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        return p

    def metrics(self, proposed, accepted):
        p = os.path.join(self.tmp.name, "metrics.txt")
        with open(p, "w") as f:
            f.write(METRICS.replace("{p}", str(proposed)).replace("{a}", str(accepted)))
        return p

    def run_compare(self, target, draft, metrics, **kw):
        # compare() imports bench_common only for draft_counters; bench_common pulls requests and jinja2, which the CI
        # runners lack, so a stand-in parses the same `field="..."` lines.
        bench = types.ModuleType("bench_common")
        bench.draft_counters = lambda text: {ln.split('field="')[1].split('"')[0]: float(ln.split()[-1])
                                             for ln in text.splitlines() if 'field="' in ln}
        with patch.dict(sys.modules, bench_common=bench), contextlib.redirect_stdout(io.StringIO()) as out:
            code = spec_check.compare(target, draft, metrics, **kw)
        return code, out.getvalue()

    def test_identical_with_proposals_passes(self):
        t = self.write("t.jsonl", [rec(0, "Paris."), rec(1, "2 3 5", temp=0.7)])
        d = self.write("d.jsonl", [rec(0, "Paris."), rec(1, "2 3 5", temp=0.7)])
        code, out = self.run_compare(t, d, self.metrics(40, 31), strict=True)
        self.assertEqual(code, 0)
        self.assertIn("PASS (strict)", out)

    def test_any_difference_fails_even_with_a_reference_engine(self):
        t = self.write("t.jsonl", [rec(0, "Paris.")])
        d = self.write("d.jsonl", [rec(0, "Paris!")])
        code, out = self.run_compare(t, d, self.metrics(40, 31), pkg="PKG", llama="http://127.0.0.1:1", strict=True)
        self.assertEqual(code, 1)
        self.assertIn("FAIL (strict)", out)

    def test_no_proposals_or_no_metrics_is_cannot(self):
        t = self.write("t.jsonl", [rec(0, "Paris.")])
        d = self.write("d.jsonl", [rec(0, "Paris.")])
        self.assertEqual(self.run_compare(t, d, self.metrics(0, 0), strict=True)[0], 2)
        code, out = self.run_compare(t, d, None, strict=True)
        self.assertEqual(code, 2)
        self.assertIn("no drafting metrics", out)

    def test_empty_recordings_are_cannot_in_any_mode(self):
        # A crashed recording leaves an empty file; the default mode used to print PASS 0/0.
        t = self.write("t.jsonl", [])
        d = self.write("d.jsonl", [])
        self.assertEqual(self.run_compare(t, d, None)[0], 2)
        self.assertEqual(self.run_compare(t, d, self.metrics(40, 31), strict=True)[0], 2)

    def test_default_mode_unchanged(self):
        t = self.write("t.jsonl", [rec(0, "Paris.")])
        d = self.write("d.jsonl", [rec(0, "Paris.")])
        self.assertEqual(self.run_compare(t, d, None)[0], 0)
        d2 = self.write("d2.jsonl", [rec(0, "Paris!")])
        self.assertEqual(self.run_compare(t, d2, None)[0], 1)


if __name__ == "__main__":
    unittest.main()

"""perf.py's fixed decode prompt set (methodology rule 5): run K's own texts, the row's prompt_set and cached_tokens; a stored llama.cpp value
of another set is not copied beside a Loom row (make_info.py copy_baselines) and a cached row records the set its workload names."""
import contextlib
import copy
import io
import json
import os
import runpy
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS = os.path.join(ROOT, "skills", "loom-benchmark", "scripts")
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.join(SCRIPTS, "card"))
import make_info  # noqa: E402
from prompt_set import PERF_2K_PROMPTS, PERF_PROMPT_SET  # noqa: E402

FIXTURE = os.path.join(SCRIPTS, "card", "test", "r9700_preset", "expected", "info.json")


class PerfPrompts(unittest.TestCase):
    def run_perf(self, *extra):
        prompts = []
        bench = types.ModuleType("bench_common")
        bench.doc = lambda size: "x" * size
        bench.long_prompt = lambda metric, nonce: f"[{nonce}] long"
        bench.thinking_extra = lambda setting: {}
        bench.server_draft_counters = lambda url: {}
        bench.acceptance_between = bench.perf_metrics = lambda *args: None

        def stream(url, model, messages, max_tokens, extra):
            prompts.append(messages[0]["content"].split("]")[0] + "]")
            return {"status": 200, "prompt_tokens": 40, "cached_tokens": 3, "ttft": 1, "decode_tps": 50 + len(prompts), "tokens": max_tokens}
        bench.stream = stream
        with tempfile.TemporaryDirectory() as t:
            log = os.path.join(t, "p.jsonl")
            argv = [os.path.join(SCRIPTS, "perf.py"), "http://127.0.0.1:1", "t", "--log", log, "--no-campaign", "--repeats", "1", *extra]
            with patch.dict(sys.modules, bench_common=bench), patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(os.path.join(SCRIPTS, "perf.py"), run_name="__main__")
            return prompts, json.loads(open(log).read().splitlines()[-1])

    def test_fixed_paired_texts(self):
        p1, row = self.run_perf()
        again, _ = self.run_perf()
        dec = [p for p in p1 if "ctx" in p]
        self.assertEqual(len(dec), PERF_2K_PROMPTS)
        self.assertEqual(dec, [p for p in again if "ctx" in p])   # the same texts in every run 1
        self.assertNotEqual([p for p in p1 if "1000" in p], [p for p in again if "1000" in p])   # prefill: fresh nonces
        self.assertEqual(row["prompt_set"], PERF_PROMPT_SET)
        self.assertEqual(len(row["samples"]["decode_2k"]), PERF_2K_PROMPTS)
        self.assertIn("decode_2k", row["se"])
        self.assertIn("decode_2k", row["mean"])
        self.assertEqual(row["cached_tokens"]["decode_tps_2k"], [3] * PERF_2K_PROMPTS)

    def test_run_k_has_its_own_texts(self):
        p1, _ = self.run_perf()
        p2, row = self.run_perf("--run", "2")
        self.assertTrue(all(" r2 " in p for p in p2 if "ctx" in p), p2)
        self.assertFalse(set(p for p in p1 if "ctx" in p) & set(p for p in p2 if "ctx" in p))
        self.assertEqual(row["prompt_set"], PERF_PROMPT_SET)

    def test_clock_is_opt_in(self):
        _, row = self.run_perf("--seed", "clock")
        self.assertEqual(row["prompt_set"], "clock")


class CopyBaselines(unittest.TestCase):
    def test_another_sets_value_is_not_copied(self):
        old = make_info.load_info(FIXTURE)
        metrics = {"decode": {"loom": 1.0}, "decode_2k": {"loom": 1.0}}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            make_info.copy_baselines(metrics, old, "radeon-r9700", PERF_PROMPT_SET)   # the fixture's sessions decoded clock texts
        self.assertIsNotNone(metrics["decode"].get("baseline"))
        self.assertIsNone(metrics["decode_2k"].get("baseline"))
        self.assertIn("decode_2k not copied", out.getvalue())
        same = {"decode_2k": {"loom": 1.0}}
        make_info.copy_baselines(same, copy.deepcopy(old), "radeon-r9700", "clock")
        self.assertEqual(same["decode_2k"]["baseline_from"]["prompt_set"], "clock")

    def test_cached_row_names_its_set(self):
        with tempfile.TemporaryDirectory() as t:
            hits = os.path.join(t, "hits.json")
            key = {"engine": "llama.cpp-rocm", "workload": f"llama@rocm.np1:3:long;prompts={PERF_PROMPT_SET}", "sampling": "greedy"}
            json.dump([{"id": "x", "key": key, "run_id": "1", "runner": "r", "date": "2026-12-07", "repeats": 3}], open(hits, "w"))
            metrics = {"decode_32k": {"loom": 1.0, "baseline": 2.0}}
            make_info.cached_baseline_from(metrics, hits, "llama.cpp-rocm")
            self.assertEqual(metrics["decode_32k"]["baseline_from"]["prompt_set"], PERF_PROMPT_SET)   # a long hit still covers the long row


if __name__ == "__main__":
    unittest.main()

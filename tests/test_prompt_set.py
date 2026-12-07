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
    def run_perf(self, *extra, quiet=True, cache_n=0):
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
        requests = types.ModuleType("requests")   # llama.cpp: its server-side timings

        def post(url, headers, json):
            prompts.append(json["messages"][0]["content"].split("]")[0] + "]")
            t = {"prompt_n": 40, "prompt_per_second": 400.0, "predicted_per_second": 50.0, "cache_n": cache_n}
            return types.SimpleNamespace(status_code=200, text="", json=lambda: {"timings": t, "usage": {"completion_tokens": json["max_tokens"]}})
        requests.post = post
        with tempfile.TemporaryDirectory() as t:
            log = os.path.join(t, "p.jsonl")
            argv = [os.path.join(SCRIPTS, "perf.py"), "http://127.0.0.1:1", "t", "--log", log, "--no-campaign", "--repeats", "1", *extra]
            with patch.dict(sys.modules, bench_common=bench, requests=requests), patch.object(sys, "argv", argv), \
                    contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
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

    def test_every_engine_of_a_full_job_decodes_the_same_texts(self):
        """A generated full A/B job with baselines (ab_jobs.py): every perf step of every engine (Loom sessions, llama.cpp ROCm and
        Vulkan with several runs on one server) passes perf.py no prompt-varying argument, so each run decodes the same fixed texts."""
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import test_ab_jobs
        job = json.loads(test_ab_jobs.run_script("ab_jobs.py", ["--device", "strix-halo", "--baselines", test_ab_jobs.FAST]))["jobs"][0]
        self.assertFalse(job.get("uplift"))
        sh = open(os.path.join(ROOT, ".github", "scripts", "devlab_perf.sh")).read()
        runs = []
        for step in job["steps"]:
            head = step.split(":")[0]
            if head == "perf":
                runs += ["loom"] * int(step.split(":")[2])
            elif head.startswith("llama@"):
                runs += ["llama"] * int(step.split(":")[1])
        self.assertEqual({"loom", "llama"}, set(runs))
        self.assertGreater(len(runs), 4)
        for kind in ("--kind llama", "--kind vllm", "--kind gufo", "seedargs"):
            line = next(x for x in sh.splitlines() if '"$B/perf.py"' in x and kind in x)
            self.assertNotIn("--run", line, kind)
            self.assertNotIn("--seed", line, kind)
        self.assertIn("        seedargs=()\n", sh)   # outside an uplift, the Loom runs pass no seed
        decode = lambda prompts: tuple(p for p in prompts if "ctx" in p or p.startswith("Write a detailed"))
        texts = {decode(self.run_perf("--kind", "llama" if k == "llama" else "loom")[0]) for k in runs}
        self.assertEqual(len(texts), 1, texts)

    def test_llama_cache_warning_over_half_the_prompt(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _, row = self.run_perf("--kind", "llama", quiet=False, cache_n=30)
        self.assertEqual(row["cached_tokens"]["decode_tps_2k"], [30] * PERF_2K_PROMPTS)
        self.assertIn("llama.cpp served 30 of 40 prompt tokens from its cache", buf.getvalue())
        with contextlib.redirect_stdout(buf):
            self.run_perf("--kind", "llama", quiet=False, cache_n=10)
        self.assertEqual(buf.getvalue().count("from its cache"), PERF_2K_PROMPTS + 1)   # 10 of 40: no warning

    def test_clock_is_opt_in(self):
        _, row = self.run_perf("--seed", "clock")
        self.assertEqual(row["prompt_set"], "clock")


class CopyBaselines(unittest.TestCase):
    def test_another_sets_value_is_not_copied(self):
        old = make_info.load_info(FIXTURE)
        metrics = {"prefill_2k": {"loom": 1.0}, "decode_2k": {"loom": 1.0}}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            make_info.copy_baselines(metrics, old, "radeon-r9700", PERF_PROMPT_SET)   # the fixture's sessions decoded clock texts
        self.assertIsNotNone(metrics["prefill_2k"].get("baseline"))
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


class Margins(unittest.TestCase):
    def test_margin_uses_same_set_values_only(self):
        import render_card
        base = {"name": "llama.cpp"}
        extra = {"vulkan": {"session": {"metrics": {"decode_2k": {"baseline": 90.0}}, "prompt_set": PERF_PROMPT_SET}}}
        m = {"loom": 100.0, "baseline": 80.0}
        self.assertEqual(render_card.margin_baseline("decode_2k", m, base, extra, (PERF_PROMPT_SET, PERF_PROMPT_SET)), 90.0)
        self.assertEqual(render_card.margin_baseline("decode_2k", m, base, extra, (PERF_PROMPT_SET, "clock")), 90.0)   # ROCm of another set dropped
        extra["vulkan"]["session"]["prompt_set"] = "clock"
        self.assertIsNone(render_card.margin_baseline("decode_2k", m, base, extra, (PERF_PROMPT_SET, "clock")))
        self.assertEqual(render_card.margin_baseline("decode_2k", m, {"name": "vLLM"}, {}, ("clock", "clock")), 80.0)
        self.assertIsNone(render_card.margin_baseline("decode_2k", m, {"name": "vLLM"}, {}, ("mixed", "mixed")))   # a mixed session: no margin
        # the labelled-configuration and other-engine columns (Gufo) use the same check
        self.assertTrue(render_card.same_set({"prompt_set": PERF_PROMPT_SET}, (PERF_PROMPT_SET, PERF_PROMPT_SET)))
        self.assertFalse(render_card.same_set({}, (PERF_PROMPT_SET, PERF_PROMPT_SET)))
        self.assertFalse(render_card.same_set({"prompt_set": "mixed"}, ("mixed", "mixed")))
        self.assertTrue(render_card.same_set({}, None))   # a row whose text does not depend on the set


class FillConverges(unittest.TestCase):
    def test_a_dropped_baseline_is_measured_once(self):
        """A fill re-measures a baseline copy_baselines dropped for its prompt set (baseline_from.dropped) and stops once the row holds a
        value of the current set; a cell the engine itself could not run (no value, no mark) never asks for a measurement."""
        sys.path.insert(0, os.path.join(ROOT, ".github", "scripts"))
        import evidence_fill
        info = make_info.load_info(FIXTURE)
        view = info["devices"]["radeon-r9700"]
        sha = view["performance"]["sessions"][0]["programs_sha256"]
        for s in view["performance"]["sessions"]:
            s["prompt_set"] = PERF_PROMPT_SET
        row = next(s["metrics"]["decode_2k"] for s in reversed(view["performance"]["sessions"]) if "decode_2k" in s["metrics"])
        value, src = row["baseline"], view["performance"]["sessions"][0]["source"]
        have = lambda: "llama_rocm:b1374" in evidence_fill.from_info(info, "radeon-r9700", sha, 2)
        self.assertTrue(have())
        row["baseline"] = None   # the engine could not run the cell: stays as recorded
        self.assertTrue(have())
        row["baseline_from"] = {"date": "2026-01-01", "source": src, "prompt_set": "clock", "dropped": True}
        self.assertFalse(have())   # dropped for its set: the fill measures llama.cpp
        row.update(baseline=value, baseline_from={"date": "2026-12-07", "source": src, "prompt_set": PERF_PROMPT_SET, "cached": True})
        self.assertTrue(have())   # measured on the current set: the next fill has nothing to do


if __name__ == "__main__":
    unittest.main()

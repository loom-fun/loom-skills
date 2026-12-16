"""perf.py's fixed decode prompt set (methodology rule 5): run K's own texts, the row's prompt_set and cached_tokens; a stored llama.cpp value
of another set is not copied beside a Loom row (make_info.py copy_baselines) and a cached row records the set its workload names."""
import contextlib
import copy
import hashlib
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
import prompt_set  # noqa: E402
from prompt_set import (CODE_PROMPT_SET, DECODE_2K, DECODE_CODE, DECODE_MATH, DECODE_TOOL, MATH_PROMPT_SET,  # noqa: E402
                        PERF_2K_PROMPTS, PERF_CODE_PROMPTS, PERF_MATH_PROMPTS, PERF_PROMPT_SET, PERF_TOOL_PROMPTS, TOOL_PROMPT_SET)

FIXTURE = os.path.join(SCRIPTS, "card", "test", "r9700_preset", "expected", "info.json")
DATA = os.path.join(ROOT, "skills", "loom-benchmark", "data")


def real_doc(n):
    """bench_common.doc without importing it (the perf.py tests stub bench_common): the stored documents, a smaller size a prefix of 2k's."""
    path = os.path.join(DATA, f"doc_{n}.txt")
    return open(path, encoding="utf-8").read() if os.path.exists(path) else open(os.path.join(DATA, "doc_2000.txt"), encoding="utf-8").read()[:n * 4]


# PERF_PROMPT_SET -> sha256 of every decode text the set renders (prompt_set.decode_prompts under the set's nonce). A new entry goes with a
# new set name: change a text, an instruction, a document or the order and this fails until PERF_PROMPT_SET is bumped (and the entry added)
PINNED = {"p4": "91b3a9a144b31f1c25c7f45a032cf828d8e99050242e5cb7f5a3239023060503"}
PINNED_CODE = {"c4": "084f469e931438559f48d578ae2bcaa75da8c331f5621be51810ed38b436f842"}
PINNED_MATH = {"m4": "6068d185fa3f31396630c5f6690f938dfabbdcfcb370f4c0d7fa1fb1b81c24ef"}
PINNED_TOOL = {"t4": "2d14b6a2727bdc5b8442f87db9ddc5d16347d516b3713d50217cc5e6a8235018"}


def rendered_hash(nonce):
    import bench_common
    return hashlib.sha256("\x00".join(prompt_set.decode_prompts(nonce, bench_common.doc, bench_common.long_prompt)).encode()).hexdigest()


def rendered_code_hash(nonce):
    return hashlib.sha256("\x00".join(prompt_set.decode_code_prompts(nonce)).encode()).hexdigest()


def rendered_math_hash(nonce):
    return hashlib.sha256("\x00".join(prompt_set.decode_math_prompts(nonce)).encode()).hexdigest()


def rendered_tool_hash(nonce):
    return hashlib.sha256("\x00".join(prompt_set.decode_tool_prompts(nonce)).encode()).hexdigest()


class PromptTextPin(unittest.TestCase):
    def test_the_set_name_pins_its_texts(self):
        self.assertIn(PERF_PROMPT_SET, PINNED, "a new prompt set needs its PINNED entry")
        self.assertEqual(rendered_hash(f"seed {PERF_PROMPT_SET}"), PINNED[PERF_PROMPT_SET],
                         "the decode texts changed: bump prompt_set.PERF_PROMPT_SET and pin the new hash")

    def test_the_code_prompts_are_pinned_and_distinct(self):
        self.assertIn(CODE_PROMPT_SET, PINNED_CODE, "a new code prompt set needs its PINNED_CODE entry")
        self.assertEqual(rendered_code_hash(f"seed {PERF_PROMPT_SET}"), PINNED_CODE[CODE_PROMPT_SET],
                         "the code decode texts changed: bump prompt_set.CODE_PROMPT_SET and pin the new hash")
        self.assertGreaterEqual(len(DECODE_CODE), PERF_CODE_PROMPTS)
        self.assertEqual(len(set(DECODE_CODE)), len(DECODE_CODE))

    def test_the_math_and_tool_prompts_are_pinned_and_distinct(self):
        self.assertIn(MATH_PROMPT_SET, PINNED_MATH, "a new math prompt set needs its PINNED_MATH entry")
        self.assertEqual(rendered_math_hash(f"seed {PERF_PROMPT_SET}"), PINNED_MATH[MATH_PROMPT_SET],
                         "the math decode texts changed: bump prompt_set.MATH_PROMPT_SET and pin the new hash")
        self.assertGreaterEqual(len(DECODE_MATH), PERF_MATH_PROMPTS)
        self.assertEqual(len(set(DECODE_MATH)), len(DECODE_MATH))
        self.assertIn(TOOL_PROMPT_SET, PINNED_TOOL, "a new tool prompt set needs its PINNED_TOOL entry")
        self.assertEqual(rendered_tool_hash(f"seed {PERF_PROMPT_SET}"), PINNED_TOOL[TOOL_PROMPT_SET],
                         "the tool decode texts changed: bump prompt_set.TOOL_PROMPT_SET and pin the new hash")
        self.assertGreaterEqual(len(DECODE_TOOL), PERF_TOOL_PROMPTS)
        self.assertEqual(len({p for p, _ in DECODE_TOOL}), len(DECODE_TOOL))
        self.assertEqual(len({t[0]["function"]["name"] for _, t in DECODE_TOOL}), len(DECODE_TOOL))

    def test_the_2k_prompts_are_different_documents_and_instructions(self):
        import bench_common
        texts = [prompt_set.decode_2k_text(i, bench_common.doc) for i in range(len(DECODE_2K))]
        self.assertGreaterEqual(len(DECODE_2K), PERF_2K_PROMPTS)
        self.assertEqual(len({t[:200] for t in texts}), len(texts))   # different documents, not one text behind several nonces
        self.assertEqual(len({i for i, _ in DECODE_2K}), len(DECODE_2K))   # and different instructions
        size = len(bench_common.doc(2000))
        for t in texts:
            self.assertTrue(0.9 * size <= len(t) <= size, len(t))   # each ~2k tokens


class PerfPrompts(unittest.TestCase):
    def run_perf(self, *extra, quiet=True, cache_n=0, cached=3):
        prompts, self.texts, self.extras = [], [], []
        bench = types.ModuleType("bench_common")
        bench.doc = real_doc
        bench.long_prompt = lambda metric, nonce: f"[{nonce}] long"
        bench.thinking_extra = lambda setting: {}
        bench.server_draft_counters = lambda url: {}
        bench.acceptance_between = bench.perf_metrics = lambda *args: None

        def stream(url, model, messages, max_tokens, extra):
            prompts.append(messages[0]["content"].split("]")[0] + "]")
            self.texts.append(messages[0]["content"])
            self.extras.append(extra)
            return {"status": 200, "prompt_tokens": 40, "cached_tokens": cached, "ttft": 1, "total": 3.0,
                    "finish": "tool_calls" if (extra or {}).get("tools") else "stop",
                    "decode_tps": 50 + len(prompts), "tokens": max_tokens}
        bench.stream = stream
        requests = types.ModuleType("requests")   # llama.cpp: its server-side timings

        def post(url, headers, json):
            prompts.append(json["messages"][0]["content"].split("]")[0] + "]")
            self.texts.append(json["messages"][0]["content"])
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

    def test_a_cache_served_decode_is_not_a_sample(self):
        _, row = self.run_perf(cached=30)   # 30 of 40 prompt tokens: a resumed prompt
        self.assertIsNone(row["decode_tps"])
        self.assertIsNone(row["decode_tps_2k"])
        self.assertEqual(row["cache_hits"]["decode_tps_2k"], [30] * PERF_2K_PROMPTS)
        _, row = self.run_perf(cached=3)   # a short shared prefix: counted, logged
        self.assertIsNotNone(row["decode_tps_2k"])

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
        for kind in ("--kind llama", "--kind vllm", "--kind gufo", '"$url" "$p1" --model "$cardid"'):
            line = next(x for x in sh.splitlines() if '"$B/perf.py"' in x and kind in x)
            self.assertNotIn("--run", line, kind)
            self.assertNotIn("--seed", line, kind)
        # each run of a multi-run step gets a fresh server (no state of run 1's identical texts: a prefix cache, ngram-mod's pool)
        for restart in ('serve_alone "$p1"', 'LSPEC=; llama_up "${p3:-}"', 'VLLM_MODE=; vllm_up on', 'GUFO_MODE=; gufo_up on'):
            self.assertIn(f'if [ "$i" -gt 1 ]; then {restart} || {{ rf=$i; break; }}; fi', sh)   # a failed restart: an ERROR, no cache entry
        self.assertEqual(sh.count('step_failed "$out/'), 4)   # and the step's log loses the partial session
        for line in (x for x in sh.splitlines() if '"$B/perf.py"' in x and "--repeat-rows" in x):
            self.assertIn('${p2k:+--prompts-2k "$p2k"}', line)   # a slow model's prompt count, every engine alike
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
        self.assertEqual(buf.getvalue().count("from its cache"),
                         2 * (PERF_2K_PROMPTS + PERF_CODE_PROMPTS + PERF_MATH_PROMPTS + PERF_TOOL_PROMPTS + 1))

    def test_code_math_tool_prompts_greedy_sampled_and_modes(self):
        _, g_row = self.run_perf()
        self.assertEqual(len(g_row["samples"]["decode_code"]), PERF_CODE_PROMPTS)
        self.assertEqual(len(g_row["samples"]["decode_math"]), PERF_MATH_PROMPTS)
        self.assertEqual(len(g_row["samples"]["decode_tool"]), PERF_TOOL_PROMPTS)
        self.assertEqual([t for t in self.texts if "code-" in t], prompt_set.decode_code_prompts(f"seed {PERF_PROMPT_SET}"))
        self.assertEqual([t for t in self.texts if "math-" in t], prompt_set.decode_math_prompts(f"seed {PERF_PROMPT_SET}"))
        tool_extras = [e for e in self.extras if (e or {}).get("tools")]
        self.assertEqual(len(tool_extras), PERF_TOOL_PROMPTS)
        _, s_row = self.run_perf("--sampling", "t1_p0.95_k20")
        self.assertEqual(s_row["sampling"], "t1_p0.95_k20")
        self.assertEqual(len(s_row["samples"]["decode_code"]), PERF_CODE_PROMPTS)
        self.assertEqual(len(s_row["samples"]["decode_math"]), PERF_MATH_PROMPTS)
        self.assertEqual(len(s_row["samples"]["decode_tool"]), PERF_TOOL_PROMPTS)
        self.assertNotIn("prefill", s_row)
        _, d_row = self.run_perf("--decode-only")
        self.assertNotIn("prefill", d_row)
        for k in ("decode_tps", "decode_tps_code", "decode_tps_math", "decode_tps_tool", "decode_tps_2k"):
            self.assertIsNotNone(d_row[k], k)
        _, c_row = self.run_perf("--code-only")
        self.assertEqual(set(c_row["samples"]), {"decode_code"})
        self.assertNotIn("decode_tps", c_row)
        _, m_row = self.run_perf("--math-only")
        self.assertEqual(set(m_row["samples"]), {"decode_math"})
        self.assertNotIn("decode_tps_code", m_row)
        _, t_row = self.run_perf("--tool-only")
        self.assertEqual(set(t_row["samples"]), {"decode_tool"})
        self.assertNotIn("decode_tps_math", t_row)
        _, st_row = self.run_perf("--structured-only")
        self.assertEqual(set(st_row["samples"]), {"decode_code", "decode_math", "decode_tool"})
        self.assertNotIn("decode_tps", st_row)
        self.assertNotIn("decode_tps_2k", st_row)
        self.assertNotIn("prefill", st_row)

    def test_distinct_2k_prompts_and_the_slow_count(self):
        self.run_perf()
        dec = [t for t in self.texts if "ctx2k" in t]
        self.assertEqual(len(set(dec)), PERF_2K_PROMPTS)
        self.assertEqual(len({t.split("\n\n", 1)[1][:200] for t in dec}), PERF_2K_PROMPTS)   # different documents
        _, row = self.run_perf("--prompts-2k", "2")
        self.assertEqual(len(row["samples"]["decode_2k"]), 2)
        self.assertEqual(row["prompt_set"], f"{PERF_PROMPT_SET}-2k2")   # another count, another label: pairs only with its own
        self.assertEqual([t for t in self.texts if "ctx2k" in t], dec[:2])   # the set's first two: a prefix of the full set

    def test_perf_sends_the_pinned_texts(self):
        """perf.py renders every decode text through prompt_set (what PromptTextPin hashes), not a copy of its own."""
        self.run_perf()
        short = [t for t in self.texts if t == prompt_set.ESSAY or "ctx2k" in t]
        self.run_perf("--long", "--repeat-rows", "3")
        long = [t for t in self.texts if t.endswith("] long") and t.startswith("[seed")]   # not the prefill rows (fresh nonces)
        stub = lambda metric, nonce: f"[{nonce}] long"   # run_perf's bench_common.long_prompt
        self.assertEqual(short + long, prompt_set.decode_prompts(f"seed {PERF_PROMPT_SET}", real_doc, stub))

    def test_seed_keeps_prefill_fresh(self):
        self.run_perf("--seed", "x")
        a = [t for t in self.texts if "Summarize" in t]
        self.run_perf("--seed", "x")
        self.assertFalse(set(a) & {t for t in self.texts if "Summarize" in t})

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
        self.assertNotIn("prompt_set", same["decode_2k"]["baseline_from"])   # absent = clock (one convention)
        self.assertTrue(metrics["decode_2k"]["baseline_from"]["dropped"])
        self.assertNotIn("prompt_set", metrics["decode_2k"]["baseline_from"])   # dropped: its value decoded clock texts
        # a Loom-only regen of a card whose row is still to re-measure keeps the mark (fills retry until measured)
        card = copy.deepcopy(old)
        view = card["devices"]["radeon-r9700"]
        for sess in view["performance"]["sessions"]:
            if "decode_2k" in sess["metrics"]:
                sess["metrics"]["decode_2k"].update(baseline=None, baseline_from={"date": sess["date"], "source": sess["source"], "dropped": True})
        again = {"decode_2k": {"loom": 1.0}, "prefill_2k": {"loom": 1.0}}
        with contextlib.redirect_stdout(io.StringIO()):
            make_info.copy_baselines(again, card, "radeon-r9700", PERF_PROMPT_SET)
        self.assertTrue(again["decode_2k"]["baseline_from"]["dropped"])
        self.assertIsNone(again["decode_2k"].get("baseline"))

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


class ABCompareCardValues(unittest.TestCase):
    def test_no_card_value_for_a_row_of_another_set(self):
        """strix_ab_compare.py: a decode row the card measured on another prompt set gets no card value (its runner guard would read a
        drafted 2k row's text difference as a degraded runner); the other rows keep theirs."""
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            row = {"label": "x", "kind": "loom", "prompt_set": PERF_PROMPT_SET, "decode_tps": 50.0, "decode_tps_2k": 40.0,
                   "prefill": [{"prompt_tokens": 2000, "prefill_tps": 900.0}]}
            for v in ("fun", "staging"):
                open(os.path.join(d, f"perf_{v}.jsonl"), "w").write(json.dumps(row) + "\n" + json.dumps({"session_end": v}) + "\n")
            out = os.path.join(d, "r.json")
            subprocess.run([sys.executable, os.path.join(ROOT, ".github", "scripts", "strix_ab_compare.py"), d, "--json", out,
                            "--fun-info", FIXTURE, "--gpu", "radeon-r9700"], check=True, capture_output=True)
            m = json.load(open(out))["metrics"]
        self.assertIn("card", m["decode"])   # the short decode prompt is the same in every set
        self.assertNotIn("card", m["decode_2k"])   # the fixture card decoded clock texts

    def test_card_value_pairs_only_with_the_jobs_label(self):
        """A card measured with 4 decode_2k prompts and a slow model's job of 2 ("p4-2k2"): no card value for the 2k row."""
        import subprocess
        info = make_info.load_info(FIXTURE)
        for sess in info["devices"]["radeon-r9700"]["performance"]["sessions"]:
            sess["prompt_set"] = PERF_PROMPT_SET
        with tempfile.TemporaryDirectory() as d:
            card = os.path.join(d, "info.json")
            json.dump(info, open(card, "w"))
            for label, has in ((PERF_PROMPT_SET, True), (prompt_set.row_label(prompts_2k=2), False)):
                row = {"label": "x", "kind": "loom", "prompt_set": label, "decode_tps": 50.0, "decode_tps_2k": 40.0}
                for v in ("fun", "staging"):
                    open(os.path.join(d, f"perf_{v}.jsonl"), "w").write(json.dumps(row) + "\n" + json.dumps({"session_end": v}) + "\n")
                out = os.path.join(d, "r.json")
                subprocess.run([sys.executable, os.path.join(ROOT, ".github", "scripts", "strix_ab_compare.py"), d, "--json", out,
                                "--fun-info", card, "--gpu", "radeon-r9700"], check=True, capture_output=True)
                self.assertEqual("card" in json.load(open(out))["metrics"]["decode_2k"], has, label)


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

    def test_a_model_crossing_the_slow_threshold_converges(self):
        """A card measured as a slow model ("p4-2k2" rows) whose decode is now fast: the fill job logs "p4", so the rows and the baseline
        are re-measured once; once the card holds the label the fill's job logs, nothing is asked again (and the same the other way)."""
        sys.path.insert(0, os.path.join(ROOT, ".github", "scripts"))
        import evidence_fill
        info = make_info.load_info(FIXTURE)
        view = info["devices"]["radeon-r9700"]
        sha = view["performance"]["sessions"][0]["programs_sha256"]
        fill = lambda: evidence_fill.from_info(info, "radeon-r9700", sha, 2)
        two = prompt_set.row_label(prompts_2k=2)
        for label, want in ((two, False), (PERF_PROMPT_SET, True)):   # the fixture's decode is fast (> 20 tok/s): its jobs log "p4"
            for sess in view["performance"]["sessions"]:
                sess["prompt_set"] = label
            self.assertEqual("perf" in fill() and "llama_rocm:b1374" in fill(), want, label)
        for sess in view["performance"]["sessions"]:   # now slow: its jobs log "p4-2k2"
            if "decode" in sess["metrics"]:
                sess["metrics"]["decode"]["loom"] = 10.0
        self.assertNotIn("perf", fill())
        for sess in view["performance"]["sessions"]:
            sess["prompt_set"] = two
        self.assertIn("perf", fill())
        self.assertIn("llama_rocm:b1374", fill())


if __name__ == "__main__":
    unittest.main()

"""Sampled card rows (methodology rule 19): the sampling NAME syntax, perf.py --sampling (request fields, row tag, no prefill),
devlab_perf.sh's default setting from the card, and regen.py giving make_info.py perf the sampled twins of a job's files."""
import contextlib
import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills/loom-benchmark/scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "fleet"))
import sampling_setting as ss  # noqa: E402


class Names(unittest.TestCase):
    def test_parse_and_name(self):
        self.assertEqual(ss.sampling("t1_p0.95_k20"), {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": ss.SAMPLING_SEED})
        self.assertEqual(ss.sampling("t0"), {"temperature": 0.0})   # greedy: no seed
        self.assertEqual(ss.sampling("t0.7_pp1.5", seed=9)["seed"], 9)
        self.assertEqual(ss.sampling_name({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 3}), "t1_p0.95_k20")
        self.assertIsNone(ss.sampling_name({}))
        self.assertEqual(ss.sampling_text("t1_p0.95_k20"), "temperature 1.0, top_p 0.95, top_k 20")
        for bad in ("x1", "t", "t1_q2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ss.sampling(bad)


class PerfSampling(unittest.TestCase):
    def run_perf(self, extra_args, log):
        bodies = []
        bench = types.ModuleType("bench_common")
        bench.doc = lambda size: "x" * size
        bench.long_prompt = lambda metric, nonce: f"[{nonce}] long"
        bench.thinking_extra = lambda setting: {"chat_template_kwargs": {"enable_thinking": setting == "on"}}
        bench.server_draft_counters = lambda url: {}
        bench.acceptance_between = bench.perf_metrics = lambda *args: None

        def stream(url, model, messages, max_tokens, extra):
            bodies.append(dict(extra))
            return {"status": 200, "prompt_tokens": 40, "ttft": 1, "decode_tps": 50, "tokens": max_tokens}

        bench.stream = stream
        argv = [str(SCRIPTS / "perf.py"), "http://127.0.0.1:1", "t", "--log", str(log), "--no-campaign", "--thinking", "on", *extra_args]
        with patch.dict(sys.modules, bench_common=bench, requests=types.ModuleType("requests")), patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            runpy.run_path(str(SCRIPTS / "perf.py"), run_name="__main__")
        return bodies, json.loads(Path(log).read_text().splitlines()[-1])

    def test_sampled_run(self):
        with tempfile.TemporaryDirectory() as t:
            bodies, row = self.run_perf(["--sampling", "t1_p0.95_k20"], Path(t, "p.jsonl"))
            self.assertEqual(row["sampling"], "t1_p0.95_k20")
            self.assertNotIn("prefill", row)   # prefill does not sample: one (greedy) row
            self.assertIsNotNone(row["decode_tps"])
            self.assertIsNotNone(row["decode_tps_2k"])
            self.assertTrue(all(b["temperature"] == 1.0 and b["top_k"] == 20 and b["seed"] == ss.SAMPLING_SEED
                                and b["chat_template_kwargs"] == {"enable_thinking": True} for b in bodies), bodies)

    def test_greedy_run_unchanged(self):
        with tempfile.TemporaryDirectory() as t:
            bodies, row = self.run_perf([], Path(t, "p.jsonl"))
            self.assertNotIn("sampling", row)
            self.assertEqual(len(row["prefill"]), 2)
            self.assertFalse(any("temperature" in b for b in bodies))   # stream()'s greedy default


@unittest.skipIf(os.name == "nt", "devlab_perf.sh runs on the Linux DevLab runners only")
class DevlabDefault(unittest.TestCase):
    SCRIPT = ROOT / ".github/scripts/devlab_perf.sh"

    def samp_name(self, samp, presets):
        text = self.SCRIPT.read_text()
        fn = "samp_name() {" + text.split("samp_name() {", 1)[1].split("\n}", 1)[0] + "\n}\n"
        with tempfile.TemporaryDirectory() as t:
            Path(t, "model_card.json").write_text(json.dumps({"presets": presets}))
            r = subprocess.run(["bash", "-c", fn + "samp_name"], capture_output=True, text=True,
                               env=dict(os.environ, SAMP=samp, T=sys.executable, B=str(SCRIPTS), out=t))
        return r.stdout.strip()

    def test_card_then_job_field_then_none(self):
        card = {"chat": {"options": {"sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}}}, "chat-r9700": {}}
        self.assertEqual(self.samp_name("t0.6_p0.95_k20", card), "t1_p0.95_k20")   # the card's own recommended sampling first
        self.assertEqual(self.samp_name("t0.6_p0.95_k20", {"chat": {}}), "t0.6_p0.95_k20")
        self.assertEqual(self.samp_name("", {"chat": {}}), "")

    def test_steps_take_the_modifier(self):
        s = self.SCRIPT.read_text()
        for k in ('if [[ $kind == *+s* ]]; then', 'SD=sampled/', '--log "${SD}perf_$p1.jsonl"', 'tee -a "${SD}c4_gufo.txt"',
                  'lf=${SD}perf_llamacpp${bkt}_n$nm.jsonl', 'tee -a "${SD}c4_llamacpp${bkt}_n$nm.txt"', '"${SD}perf_vllm_n$p1.jsonl"'):
            self.assertIn(k, s)


class RegenTwins(unittest.TestCase):
    def test_with_sampled(self):
        import regen
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "sampled"))
            for f in ("perf_card.jsonl", "c4_gufo.txt"):
                Path(d, "sampled", f).write_text("{}\n")
            args = ["make_info.py", "perf", "--loom-jsonl", f"{d}/perf_card.jsonl", "--c4-loom", f"{d}/c4_card.txt",
                    "--c4-llama", f"{d}/c4_gufo.txt", "--c4-llama-drafted", "unsupported:no", "-o", "ev.json"]
            got = regen.with_sampled(args)
            self.assertEqual(got[len(args):], ["--loom-jsonl-sampled", os.path.join(d, "sampled", "perf_card.jsonl"),
                                               "--c4-llama-sampled", os.path.join(d, "sampled", "c4_gufo.txt")])
            self.assertEqual(regen.with_sampled(args + ["--merge-rows"]), args + ["--merge-rows"])   # a merged row stays greedy


if __name__ == "__main__":
    unittest.main()

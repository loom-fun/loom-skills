"""Sampled card rows (methodology rule 19): the sampling NAME syntax, perf.py --sampling on every engine (request fields under the
engine's names, row tag, no prefill), c4_steady.py's per-stream seeds, make_info.py refusing a sampled run in a greedy 4-stream log,
devlab_perf.sh's default setting from the card, regen.py giving make_info.py perf the sampled twins of a job's files, and the GGUF
quant rule 20 reads from a file name."""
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
        self.assertEqual(ss.sampling("t1_rp1.1", engine="vllm"), {"temperature": 1.0, "repetition_penalty": 1.1, "seed": ss.SAMPLING_SEED})
        for engine in (None, "loom", "llama", "gufo"):   # llama.cpp, Loom and Gufo read repeat_penalty
            self.assertEqual(ss.sampling("t1_rp1.1", engine=engine)["repeat_penalty"], 1.1)
        for bad in ("x1", "t", "t1_q2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ss.sampling(bad)


class Quants(unittest.TestCase):
    def test_quant_of(self):   # methodology rule 20 reads an engine's quant from its file name when none was recorded
        sys.path.insert(0, str(SCRIPTS / "card"))
        import card_lib
        for name, quant in (("gpt-oss-20b-MXFP4.gguf", "MXFP4"), ("Qwen3-30B-A3B-MXFP4_MOE.gguf", "MXFP4_MOE"), ("m-mxfp4.gguf", "MXFP4"),
                            ("Q-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL"), ("q.gguf", None)):
            self.assertEqual(card_lib.quant_of(name), quant, name)


class PerfSampling(unittest.TestCase):
    def run_perf(self, extra_args, log, kind="loom"):
        bodies = []
        bench = types.ModuleType("bench_common")
        data = ROOT / "skills/loom-benchmark/data"   # the stored documents (decode_2k's prompts are sections of the 32k one)
        bench.doc = lambda size: (data / f"doc_{size}.txt").read_text(encoding="utf-8") if (data / f"doc_{size}.txt").exists() else "x" * size
        bench.long_prompt = lambda metric, nonce: f"[{nonce}] long"
        bench.thinking_extra = lambda setting: {"chat_template_kwargs": {"enable_thinking": setting == "on"}}
        bench.server_draft_counters = lambda url: {}
        bench.acceptance_between = bench.perf_metrics = lambda *args: None

        def stream(url, model, messages, max_tokens, extra):
            bodies.append(dict(extra))
            return {"status": 200, "prompt_tokens": 40, "ttft": 1, "decode_tps": 50, "tokens": max_tokens}

        bench.stream = stream
        requests = types.ModuleType("requests")

        def post(url, headers, json):   # llama.cpp: its server-side timings
            bodies.append(dict(json))
            timings = {"prompt_n": 40, "prompt_per_second": 400.0, "predicted_per_second": 50.0}
            return types.SimpleNamespace(status_code=200, text="", json=lambda: {"timings": timings, "usage": {"completion_tokens": json["max_tokens"]}})

        requests.post = post
        argv = [str(SCRIPTS / "perf.py"), "http://127.0.0.1:1", "t", "--log", str(log), "--no-campaign", "--thinking", "on", "--kind", kind,
                *extra_args]
        with patch.dict(sys.modules, bench_common=bench, requests=requests), patch.object(sys, "argv", argv), \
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

    def test_every_engine_gets_the_setting(self):   # each engine's requests carry the sampled fields, under its own names
        want = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": ss.SAMPLING_SEED}
        for kind, penalty in (("llama", "repeat_penalty"), ("vllm", "repetition_penalty"), ("gufo", "repeat_penalty")):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as t:
                bodies, row = self.run_perf(["--sampling", "t1_p0.95_k20_rp1.1"], Path(t, "p.jsonl"), kind)
                self.assertEqual((row["sampling"], row["kind"]), ("t1_p0.95_k20_rp1.1", kind))
                self.assertTrue(bodies)
                for b in bodies:
                    self.assertEqual({k: b.get(k) for k in [*want, penalty]}, {**want, penalty: 1.1})
                    self.assertEqual(b["chat_template_kwargs"], {"enable_thinking": True})
                    if kind == "vllm":
                        self.assertNotIn("repeat_penalty", b)

    def test_greedy_run_unchanged(self):
        with tempfile.TemporaryDirectory() as t:
            bodies, row = self.run_perf([], Path(t, "p.jsonl"))
            self.assertNotIn("sampling", row)
            self.assertEqual(len(row["prefill"]), 2)
            self.assertFalse(any("temperature" in b for b in bodies))   # stream()'s greedy default


class C4Sampling(unittest.TestCase):
    def run_c4(self, *args):
        """c4_steady.py 4 streams with a stubbed bench_common: (each timed stream's request fields by stream index, the JSON lines)."""
        fields = {}
        bench = types.ModuleType("bench_common")
        bench.thinking_extra = lambda setting: {"chat_template_kwargs": {"enable_thinking": setting == "on"}}
        bench.server_draft_counters = lambda url: {}
        bench.acceptance_between = lambda *a: None

        def stream(url, model, messages, max_tokens, extra=None, on_token=None):
            text = messages[0]["content"]
            if on_token:   # a timed stream: "[time i] ..."
                fields.setdefault(int(text.split("]")[0].split()[-1]), []).append(dict(extra))
                for k in range(5):
                    on_token(float(k))
            return {"status": 200, "tokens": 5}

        bench.stream = stream
        argv = [str(SCRIPTS / "c4_steady.py"), "http://127.0.0.1:1", "4", "--model", "m", "--warmup-passes", "0", "--thinking", "on", *args]
        out = io.StringIO()
        with patch.dict(sys.modules, bench_common=bench), patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
            runpy.run_path(str(SCRIPTS / "c4_steady.py"), run_name="__main__")
        return fields, [json.loads(x) for x in out.getvalue().splitlines() if x.startswith("{")]

    def test_stream_seeds(self):   # stream i decodes with the fixed seed SAMPLING_SEED + i, every run
        fields, lines = self.run_c4("--sampling", "t1_p0.95_k20_rp1.1", "--runs", "2", "--kind", "vllm")
        self.assertEqual(sorted(fields), [0, 1, 2, 3])
        for i, reqs in fields.items():
            self.assertEqual(len(reqs), 2)
            for b in reqs:
                self.assertEqual(b, {"chat_template_kwargs": {"enable_thinking": True}, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                                     "repetition_penalty": 1.1, "seed": ss.SAMPLING_SEED + i})
        self.assertEqual([x["sampling"] for x in lines], ["t1_p0.95_k20_rp1.1"] * 2)

    def test_greedy_streams(self):
        fields, lines = self.run_c4()
        self.assertTrue(all(b == {"chat_template_kwargs": {"enable_thinking": True}} for reqs in fields.values() for b in reqs))
        self.assertNotIn("sampling", lines[0])


class GreedyC4Refuses(unittest.TestCase):
    """make_info.py perf: a sampled c4_steady.py run inside a greedy 4-stream log is refused, not dropped from the greedy row."""

    def test_refused(self):
        sys.path.insert(0, str(SCRIPTS / "card"))
        import make_info
        with tempfile.TemporaryDirectory() as t:
            greedy = Path(t, "c4.txt")
            greedy.write_text(json.dumps({"agg_tps": 100.0, "window_s": 5}) + "\n" + json.dumps({"agg_tps": 90.0, "window_s": 5, "sampling": "t1"}) + "\n")
            for flag in ("c4_loom", "c4_llama", "c4_llama_drafted"):
                a = types.SimpleNamespace(loom_jsonl_sampled=None, llama_jsonl_sampled=None, loom_jsonl=None, llama_jsonl=None, perf_log=None,
                                          c4_loom_sampled=None, c4_llama_sampled=None, c4_llama_drafted_sampled=None, c4_loom=None,
                                          c4_llama=None, c4_llama_drafted=None)
                setattr(a, flag, str(greedy))
                with self.subTest(flag=flag), self.assertRaises(SystemExit) as e:
                    make_info.sampled_inputs(a)
                self.assertIn("greedy 4-stream log", str(e.exception))
            greedy.write_text(json.dumps({"agg_tps": 100.0, "window_s": 5}) + "\n")
            a.c4_llama_drafted = str(greedy)
            self.assertIsNone(make_info.sampled_inputs(a)["name"])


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

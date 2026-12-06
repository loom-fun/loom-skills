"""res_probe.py (loom-optimize): the resource verdict over an A/B's sessions, the power sensor pick and the per-model counters."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-optimize"))
import res_probe  # noqa: E402


def session(d, name, rows, joules):
    p = os.path.join(d, name)
    json.dump({"dec": {"rows_per_step": rows, "tok_per_step": 2.0, "j_per_tok": joules, "tps": 80.0}}, open(p, "w"))
    return p


def profile(d, prefix, busy_ms, epochs):
    """A profile_stats.py --json output and its profile_requests.py output beside it."""
    json.dump({"scenario": "dec", "busy_ms": busy_ms, "steps": 1.0}, open(os.path.join(d, prefix + ".json"), "w"))
    open(os.path.join(d, prefix + ".req.json"), "w").write(json.dumps({"scenario": "dec", "completed_epochs": epochs}) + "\n")
    return os.path.join(d, prefix + ".json")


class Judge(unittest.TestCase):
    def verdicts(self, base, var, prof_base=(), prof_var=()):
        with tempfile.TemporaryDirectory() as d:
            b = [session(d, f"b{i}.json", r, j) for i, (r, j) in enumerate(base)]
            v = [session(d, f"v{i}.json", r, j) for i, (r, j) in enumerate(var)]
            pb = [profile(d, f"pb{i}", ms, n) for i, (ms, n) in enumerate(prof_base)]
            pv = [profile(d, f"pv{i}", ms, n) for i, (ms, n) in enumerate(prof_var)]
            with redirect_stdout(io.StringIO()):
                return res_probe.judge(b, v, pb, pv)

    def test_identical_sessions_tie(self):
        s = [(4.0, 1.6 + 0.01 * i) for i in range(6)]
        v = self.verdicts(s, s)
        self.assertTrue(all(r["verdict"] in ("TIE", "info") for r in v.values()))

    def test_freed_beyond_band_and_spread_with_six_sessions(self):
        v = self.verdicts([(4.0, 1.70)] * 6, [(3.7, 1.55)] * 6)
        self.assertEqual(v["dec.rows_per_step"]["verdict"], "info")
        self.assertEqual(v["dec.j_per_tok"]["verdict"], "FREED")

    def test_inside_the_base_spread_is_a_tie(self):
        base = [(4.0, j) for j in (1.5, 1.6, 1.7, 1.8, 1.9, 1.6)]
        v = self.verdicts(base, [(4.0, 1.55)] * 6)
        self.assertEqual(v["dec.j_per_tok"]["verdict"], "TIE")

    def test_the_larger_spread_of_the_two_builds_counts(self):
        var = [(4.0, j) for j in (1.3, 1.4, 1.5, 1.6, 1.7, 1.5)]
        v = self.verdicts([(4.0, 1.70)] * 6, var)
        self.assertEqual(v["dec.j_per_tok"]["verdict"], "TIE")

    def test_speed_is_info_only(self):
        v = self.verdicts([(4.0, 1.6)] * 6, [(4.0, 1.6)] * 6)
        self.assertEqual(v["dec.tps"]["verdict"], "info")
        self.assertNotIn("threshold", v["dec.tps"])

    def test_gpu_ms_per_step_from_profiles(self):
        v = self.verdicts([(4.0, 1.6)] * 6, [(4.0, 1.6)] * 6, [(1000.0, 100)] * 6, [(900.0, 100)] * 6)
        self.assertAlmostEqual(v["dec.device_ms_per_step"]["base_median"], 10.0)
        self.assertEqual(v["dec.device_ms_per_step"]["verdict"], "FREED")

    def test_a_profile_without_epochs_is_an_error(self):
        with self.assertRaises(SystemExit):
            self.verdicts([(4.0, 1.6)], [(4.0, 1.6)], [(1000.0, 0)], [(900.0, 100)])

    def test_too_few_sessions_never_frees(self):
        v = self.verdicts([(4.0, 1.70)] * 2, [(3.7, 1.55)] * 2)
        self.assertTrue(v["dec.j_per_tok"]["verdict"].startswith("TIE ("))

    def test_a_cost_is_reported(self):
        v = self.verdicts([(4.0, 1.60)] * 6, [(4.0, 1.80)] * 6)
        self.assertEqual(v["dec.j_per_tok"]["verdict"], "COSTS")


class Counters(unittest.TestCase):
    def test_only_the_named_models_lines(self):
        text = "\n".join(
            f'loom_serve_model_observation_total{{model="{m}",kind="text",field="{f}",unit="x"}} {v}'
            for m, f, v in (("A", "decode_tokens", 100), ("B", "decode_tokens", 0), ("A", "completed_epochs", 50),
                            ("B", "completed_epochs", 7)))
        text += '\nloom_serve_model_observation_other{model="A",kind="text",field="completed_epochs",unit="x"} 3'
        resp = mock.Mock(text=text, status_code=200)
        with mock.patch("requests.get", return_value=resp):
            self.assertEqual(res_probe.counters("http://x", "A"), {"decode_tokens": 100.0, "completed_epochs": 50.0})


class Probe(unittest.TestCase):
    def test_counters_span_all_first_tokens_to_the_first_finish(self):
        import threading
        import time
        import types
        import bench_common
        reads, lock = [], threading.Lock()

        def counters(url, model):
            with lock:
                reads.append(threading.current_thread() is threading.main_thread())
                k = len(reads)
            return {"decode_tokens": 100.0 * k, "completed_epochs": 40.0 * k, "draft_proposed_tokens": 80.0 * k}

        def stream(url, model, messages, tokens, extra=None, on_token=None):
            lag = 0.01 * (hash(messages[0]["content"]) % 3)
            for _ in range(5):
                time.sleep(0.01 + lag)
                on_token(time.perf_counter())
            return {"status": 200, "tokens": 5, "decode_tps": 50.0}

        with tempfile.TemporaryDirectory() as d:
            power = os.path.join(d, "power1_input")
            open(power, "w").write("50000000\n")
            a = types.SimpleNamespace(url="http://x", model="A", nonce="n", power=power, pci=None, tokens=5,
                                      scenarios="c4", out=os.path.join(d, "res.json"))
            with mock.patch.object(res_probe, "counters", counters), mock.patch.object(bench_common, "stream", stream), \
                    mock.patch("time.sleep", side_effect=lambda s: None if s >= 1 else threading.Event().wait(s)), \
                    redirect_stdout(io.StringIO()):
                res_probe.probe(a)
            r = json.load(open(a.out))["c4"]
        self.assertTrue(all(reads))                      # snapshots on the main thread, not in a token callback
        self.assertEqual(r["steps"], 40)                 # one delta: last first token to first finish
        self.assertEqual(r["rows_per_step"], 1.5)        # 1 + 80 drafted / 40 steps / 4 streams


@unittest.skipUnless(sys.platform.startswith("linux"), "the amdgpu hwmon sensor is a Linux sysfs path (PCI addresses hold colons)")
class Sensor(unittest.TestCase):
    def test_several_gpus_need_a_pci_address(self):
        with tempfile.TemporaryDirectory() as d:
            for i, addr in enumerate(("0000:03:00.0", "0000:c5:00.0")):
                h = os.path.join(d, f"hwmon{i}")
                dev = os.path.join(d, addr)
                os.makedirs(h)
                os.makedirs(dev)
                open(os.path.join(h, "name"), "w").write("amdgpu\n")
                open(os.path.join(h, "power1_input"), "w").write("1000000\n")
                os.symlink(dev, os.path.join(h, "device"))
            with mock.patch("glob.glob", return_value=sorted(os.path.join(d, f"hwmon{i}") for i in range(2))):
                with self.assertRaises(SystemExit):
                    res_probe.power_sensor()
                self.assertEqual(res_probe.power_sensor("0000:c5:00.0"), os.path.join(d, "hwmon1", "power1_input"))


if __name__ == "__main__":
    unittest.main()

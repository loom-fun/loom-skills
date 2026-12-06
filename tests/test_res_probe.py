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


class Judge(unittest.TestCase):
    def verdicts(self, base, var):
        with tempfile.TemporaryDirectory() as d:
            b = [session(d, f"b{i}.json", r, j) for i, (r, j) in enumerate(base)]
            v = [session(d, f"v{i}.json", r, j) for i, (r, j) in enumerate(var)]
            with redirect_stdout(io.StringIO()):
                return res_probe.judge(b, v)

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
        resp = mock.Mock(text=text)
        with mock.patch("requests.get", return_value=resp):
            self.assertEqual(res_probe.counters("http://x", "A"), {"decode_tokens": 100.0, "completed_epochs": 50.0})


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

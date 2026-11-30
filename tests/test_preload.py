"""--parameter_mode=preload on a card's serve line (device.json card.preload_max_weight_bytes): a GPU without the field is unchanged, the R9700
preloads every package, Strix Halo preloads packages up to 40 GB of weights and says how to start on a stock host above that."""
import json
from copy import deepcopy
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CARD = os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card")
sys.path.insert(0, CARD)
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-kb"))
import card_lib  # noqa: E402

FLINT = os.path.join(CARD, "test", "flint")
PRE = "--parameter_mode=preload"
STOCK = "systemd-run --user --pty --same-dir -p SystemCallFilter=~io_uring_setup -p SystemCallErrorNumber=ENOSYS loom-serve ..."


class PreloadRule(unittest.TestCase):
    def test_rule_per_gpu(self):
        self.assertEqual(card_lib.card_serve_args("radeon-r9700", 200_000_000_000), ["--pool_backing=fixed", PRE])
        self.assertEqual(card_lib.card_serve_args("radeon-r9700", None), ["--pool_backing=fixed", PRE])
        self.assertEqual(card_lib.card_serve_args("strix-halo", 40_000_000_000), ["--pool_backing=fixed", PRE])
        self.assertEqual(card_lib.card_serve_args("strix-halo", 40_000_000_001), ["--pool_backing=fixed"])
        self.assertEqual(card_lib.card_serve_args("strix-halo", None), ["--pool_backing=fixed"])   # unknown weights: unchanged
        self.assertEqual(card_lib.preload_mode("strix-halo", 70_000_000_000), "default")
        self.assertEqual(card_lib.preload_mode("gfx1201-16gb", 1), "preload")   # the 16 GB class: no weight limit, like the R9700
        self.assertEqual(card_lib.card_serve_args("gfx1201-16gb", 14_000_000_000),
                         ["--memory_bytes=15000000000", "--state_slab_bytes=4mib", "--weight_slab_bytes=64mib", PRE])
        for g in ("gfx1150", "radeon-rx7900xtx"):   # no field: unchanged
            self.assertIsNone(card_lib.preload_mode(g, 1), g)
            self.assertEqual(card_lib.card_serve_args(g, 1), card_lib.gpu_serve_args(g))

    def test_data_file_serve_args_win(self):
        info = {"devices": {"gfx1150": {"serve_args": ["--memory_bytes=1"]}}}
        self.assertEqual(card_lib.info_serve_args(info, "gfx1150", 1), ["--memory_bytes=1"])

    def test_03_quick_starts_remove_stale_preload_on_both_gpus(self):
        for gpu in ("strix-halo", "radeon-r9700"):
            with self.subTest(gpu=gpu):
                stale = {"preset": "chat", "device": card_lib.QUICK_START_DEVICE,
                         "args": ["--pool_backing=fixed", PRE]}
                info = {"devices": {gpu: {"serve_args": ["--pool_backing=fixed", PRE], "quick_start": stale}}}
                facts = {"sdk": {"hrx_loom": "0.3.0"}, "weight_bytes": 12, "memory_bytes": None,
                         "presets": ["chat"], "serve": {"args": [PRE, "--workers=8"]}}
                self.assertEqual(card_lib.quick_start(info, facts, gpu)["args"], ["--pool_backing=fixed", "--workers=8"])
                self.assertEqual(card_lib.recorded_quick_start(info, facts, gpu)["args"], ["--pool_backing=fixed"])
                self.assertEqual(stale["args"], ["--pool_backing=fixed", PRE])

    def test_weight_bytes_sums_every_parameter_file_once(self):
        pf = card_lib.load_package(os.path.join(FLINT, "pkg"))
        self.assertEqual(card_lib.package_weight_bytes(pf["model"], pf["lock"]), 23387911136 + 239808192)   # not the tokenizer
        self.assertIsNone(card_lib.package_weight_bytes(pf["model"], {}))


class Render(unittest.TestCase):
    def render(self, weights, sdk=None, recorded=False, both=False):
        with tempfile.TemporaryDirectory() as w:
            shutil.copytree(os.path.join(FLINT, "pkg"), w, dirs_exist_ok=True)
            info = json.load(open(os.path.join(FLINT, "expected", "info.json")))
            if both:
                info["devices"]["radeon-r9700"] = deepcopy(info["devices"]["strix-halo"])
            if not recorded:
                for d in info["devices"].values():
                    d.pop("quick_start", None)   # use the flag choice for these weights
            json.dump(info, open(os.path.join(w, "info.json"), "w"))
            if sdk:
                path = os.path.join(w, "llm_config.json")
                with open(path, encoding="utf-8") as f:
                    cfg = json.load(f)
                cfg["sdk"] = sdk
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(cfg, f)
            lock = json.load(open(os.path.join(w, "model.json.lock")))
            lock["files"][0]["size"] = weights
            json.dump(lock, open(os.path.join(w, "model.json.lock"), "w"))
            subprocess.run([sys.executable, "-I", os.path.join(CARD, "render_card.py"), w], check=True, capture_output=True)
            return open(os.path.join(w, "README.md"), encoding="utf-8").read()

    def test_fitting_strix_card_preloads(self):
        md = self.render(30_000_000_000)
        self.assertIn("--pool_backing=fixed " + PRE, md)
        self.assertIn("performance rows were measured without it unless their job served with it", md)
        self.assertNotIn(STOCK, md)

    def test_big_strix_card_keeps_default_and_says_how_to_start(self):
        md = self.render(70_000_000_000)
        self.assertNotIn(PRE + "\n", md)
        self.assertIn(STOCK, md)
        self.assertEqual(md.count("performance rows were measured without it"), 0)

    def test_sdk03_render_omits_the_legacy_flag_and_stock_host_workaround(self):
        for weights, recorded in ((30_000_000_000, True), (70_000_000_000, False)):
            with self.subTest(weights=weights, recorded=recorded):
                md = self.render(weights, sdk={"hrx_loom": "0.3.0", "source": "pypi"}, both=True, recorded=recorded)
                quick_start = md.split("## Quick start", 1)[1].split("\n## ", 1)[0]
                self.assertEqual(sum(line.startswith("loom-serve ") for line in quick_start.splitlines()), 2)
                self.assertEqual(quick_start.count("--pool_backing=fixed"), 4)
                self.assertNotIn(PRE, quick_start)
                self.assertNotIn(STOCK, quick_start)
                self.assertNotIn("memlock", quick_start)

    def test_fetch_auto_default_for_pypi_sdk03_and_copy_for_legacy_and_other_sources(self):
        cases = (
            ({"hrx_loom": "0.1.0", "source": "pypi"}, True),
            ({"hrx_loom": "0.2.0", "source": "pypi"}, True),
            ({"hrx_loom": "0.3.0", "source": "pypi"}, False),
            ({"hrx_loom": "0.3.0"}, False),
            ({"hrx_loom": "0.3.0rc1", "source": "release", "wheel_sha256": "a" * 64}, True),
            ({"hrx_loom": "0.3.0.dev0", "source": "ci", "artifact_id": 123}, True),
        )
        for sdk, copy in cases:
            with self.subTest(sdk=sdk):
                text = self.render(30_000_000_000, sdk=sdk, both=True, recorded=True)
                quick_start = text.split("## Quick start", 1)[1].split("\n## ", 1)[0]
                commands = [line for line in quick_start.splitlines() if line.startswith("loom-fetch ")]
                self.assertEqual(len(commands), 2)
                for command in commands:
                    self.assertEqual("--materialize=copy" in command, copy)
                    self.assertIn("--output=", command)
                    self.assertIn("resolve/main/model.json" if sdk["hrx_loom"] == "0.1.0" else "huggingface:", command)
                self.assertEqual("puts copies of the fetched package files" in quick_start, copy)

if __name__ == "__main__":
    unittest.main()

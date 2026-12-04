"""The Features table's context row: when the GPUs serve different contexts, one line per GPU the package serves,
and none for a GPU the package does not fit."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CARD = os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card")
FIX = os.path.join(CARD, "test")


def context_row(info):
    with tempfile.TemporaryDirectory() as d:
        shutil.copytree(os.path.join(FIX, "r9700", "pkg"), d, dirs_exist_ok=True)
        json.dump(info, open(os.path.join(d, "info.json"), "w"))
        env = dict(os.environ, LOOM_CARD_UPSTREAM="none", LOOM_DEVICE_RESULTS="none")
        subprocess.run([sys.executable, os.path.join(CARD, "render_card.py"), d], check=True, capture_output=True, env=env)
        return next(ln for ln in open(os.path.join(d, "README.md"), encoding="utf-8") if ln.startswith("| context size |"))


class ContextPerGpu(unittest.TestCase):
    def setUp(self):
        self.info = json.load(open(os.path.join(FIX, "r9700_staging", "expected", "info.json")))

    def test_each_served_gpu_on_its_own_line(self):
        row = context_row(self.info)
        self.assertIn("Strix Halo: 40,960 tokens per request<br>", row)
        self.assertIn("Radeon AI PRO R9700: 20,480 tokens per request (limited by its 32 GB of memory)", row)

    def test_gpu_the_package_does_not_fit_gets_no_line(self):
        self.info["devices"]["gfx1201-16gb"] = {"state": "unsupported", "required_bytes": 99000000000}
        row = context_row(self.info)
        self.assertNotIn("16 GB:", row)
        self.assertIn("Radeon AI PRO R9700: 20,480", row)


if __name__ == "__main__":
    unittest.main()

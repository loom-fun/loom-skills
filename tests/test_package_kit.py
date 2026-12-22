"""bench_common.Package refuses to render a package whose chat format only its kit renders when LOOM_KIT is unset (the starter's chat_probe
would render a generic prompt, not control.loom's), and devlab_perf.sh runs every Package-using step with the variant's kit."""
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "loom-benchmark" / "scripts"

PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import bench_common
try:
    P = bench_common.Package(sys.argv[2])
    print("LOADED", P.ids("a"))
    P.render("a")
    print("OK")
except bench_common.KitRequired as e:
    print("KITREQUIRED", e)
except Exception as e:   # past the check (a stub package's chat block has only its call format)
    print("OK", type(e).__name__)
"""


@unittest.skipUnless(importlib.util.find_spec("tokenizers"), "needs tokenizers")
class PackageKit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_probe(self, call_format, kit=None):
        pkg = os.path.join(self.tmp.name, f"pkg_{call_format}")
        os.makedirs(pkg, exist_ok=True)
        json.dump({"model_id": "m", "chat": {"call_format": call_format}, "generator": {"kit": {"example": "glimmer"}}},
                  open(os.path.join(pkg, "llm_config.json"), "w"))
        json.dump({"version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None, "pre_tokenizer": None,
                   "post_processor": None, "decoder": None, "model": {"type": "WordLevel", "vocab": {"a": 0}, "unk_token": "a"}},
                  open(os.path.join(pkg, "tokenizer.json"), "w"))
        env = {k: v for k, v in os.environ.items() if k != "LOOM_KIT"}
        if kit:
            env["LOOM_KIT"] = kit
        r = subprocess.run([sys.executable, "-c", PROBE, str(SCRIPTS), pkg], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        loaded, _, out = r.stdout.strip().partition("\n")
        self.assertEqual(loaded, "LOADED [0]", r.stdout)   # the tokenizer alone needs no kit
        return out

    def test_a_kit_format_without_its_kit_is_refused(self):
        out = self.run_probe("atem15")
        self.assertTrue(out.startswith("KITREQUIRED"), out)
        self.assertIn("LOOM_KIT", out)
        self.assertIn("glimmer", out)

    def test_a_starter_format_needs_no_kit(self):
        self.assertTrue(self.run_probe("hermes").startswith("OK"))

    def test_a_kit_renders_its_format(self):
        kit = os.path.join(self.tmp.name, "kit")
        os.makedirs(kit)
        Path(kit, "chat_probe.py").write_text("def simulate(*a, **k):\n    return ''\n")
        self.assertTrue(self.run_probe("atem15", kit).startswith("OK"))


class DevlabPerfKit(unittest.TestCase):
    def test_every_package_rendering_step_gets_the_kit(self):
        """A step that renders the package's prompt (bench_common.Package) passes LOOM_KIT=$(probe_kit V); gates export it."""
        lines = (ROOT / ".github" / "scripts" / "devlab_perf.sh").read_text().splitlines()
        users = re.compile(r'/(consistency|logits_check|ctx_admit|cancel_reuse|golden)\.py"|kl_job\.sh" short-ref')
        bad = []
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith("#") or not users.search(ln):
                continue
            if "probe_kit" not in ln and "probe_kit" not in lines[i - 1]:
                bad.append(f"{i + 1}: {ln.strip()[:120]}")
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()

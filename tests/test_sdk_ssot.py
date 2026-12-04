"""skills/loom-setup/sdk.json is the one place that names the SDK these skills target: no other file restates its version,
commit or wheel, except recorded data (ALLOW).

python3 tests/test_sdk_ssot.py [ROOT]   checks another checkout against its own sdk.json."""
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-port-llm", "starter"))
import kit_source  # noqa: E402

ALLOW = [   # (path pattern, line regex): why the SDK named there is data, not the target
    ("skills/loom-setup/sdk.json", ""),                       # the pin itself
    ("fleet/*/llm_config.json", ""), ("fleet/devices/*", ""),  # what a card was published / a device measured on
    (".github/devlab/*.json", ""),                            # experiment inputs: the SDK an experiment ran on
    ("skills/loom-migrate/*", ""),                            # version entries name both sides of a migration
    ("skills/loom-kb/arch/*", ""), ("skills/loom-kb/model/*", ""),   # knowledge-base measurements on a named SDK
    ("skills/loom-benchmark/scripts/card/test/*", ""),        # card renderer fixtures
    ("tests/test_uplift_*", ""), ("tests/test_preload.py", ""), ("tests/test_sdk_pin.py", ""),
    ("tests/test_devlab_perf_serve.py", ""), ("tests/test_sdk_ssot.py", ""),   # per-release fixtures
    ("*", r"SDK v?{v}\b|hrx-loom {v} (spills|compiles)|spills .* on hrx-loom {v}|\d -> {v} "),   # evidence on that SDK; a migration pair
    (".github/scripts/devlab_perf.sh", r"sdk030_proposal_counts|v\.get\('sdk'"),       # the 0.3.0-only uplift migration
    ("skills/loom-port-image/SKILL.md", r"v{v} catalog\]"),   # a catalog revision of that release
]


def violations(root):
    sdk = json.load(open(os.path.join(root, "skills", "loom-setup", "sdk.json")))["sdk"]
    v = re.escape(sdk["hrx_loom"])
    pats = [rf"(^|[^0-9.]){v}($|[^0-9.a-z])"] + [sdk[k] for k in ("wheel_sha256", "hrx_system_sha") if sdk.get(k)]
    out = subprocess.run(["git", "-C", root, "grep", "-nE", *sum((["-e", p] for p in pats), [])], capture_output=True, text=True).stdout
    allow = [(g, re.compile(r.format(v=v) if r else "")) for g, r in ALLOW]
    return [ln for ln in out.splitlines() if not any(fnmatch.fnmatch(ln.split(":", 1)[0], g) and r.search(ln.split(":", 2)[2])
                                                     for g, r in allow)]


class SsotTests(unittest.TestCase):
    def test_no_restated_current_sdk(self):
        self.assertEqual(violations(ROOT), [], "read skills/loom-setup/sdk.json (sdk_pin.py current) instead of restating the SDK")

    def test_kit_reads_the_pin(self):
        pin = json.load(open(os.path.join(ROOT, "skills", "loom-setup", "sdk.json")))["sdk"]
        self.assertEqual(kit_source.sdk_pin(), pin)   # the starter in place
        skills = os.path.join(ROOT, "skills", "loom-port-llm")
        with tempfile.TemporaryDirectory() as t:
            kit = os.path.join(t, "kit")
            shutil.copytree(os.path.join(skills, "starter"), kit)
            kit_source.main(["write", kit, "--skills-dir", skills])   # a copied kit: KIT_SOURCE records skills_root
            self.assertEqual(kit_source.sdk_pin(kit), pin)
            ks = json.load(open(os.path.join(kit, "KIT_SOURCE")))
            ks.pop("skills_root")   # a KIT_SOURCE written before skills_root: loom-kb's parent
            json.dump(ks, open(os.path.join(kit, "KIT_SOURCE"), "w"))
            self.assertEqual(kit_source.sdk_pin(kit), pin)
            json.dump({**ks, "kb_root": None}, open(os.path.join(kit, "KIT_SOURCE"), "w"))
            with self.assertRaises(SystemExit):   # nothing to read: a loud exit, no search
                kit_source.sdk_pin(kit)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        bad = violations(sys.argv[1])
        print("\n".join(bad) + f"\n{len(bad)} violation(s)")
        sys.exit(1 if bad else 0)
    unittest.main()

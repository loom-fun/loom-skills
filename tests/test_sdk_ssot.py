"""One source of truth for the hrx-loom SDK the skills target: skills/loom-setup/sdk.json.

The guard (GuardTests) fails when a file outside the allowlist hardcodes the current SDK version (read from sdk.json), or when code
defines its own SDK pin literal. The allowlist holds what is legitimately version-specific (a migration entry, a compatibility
branch at a version boundary, a pin recorded as data, history), each entry with its reason. The reader tests check every place
that reads the pin (sdk_pin.py current, install_loom.sh, the kit, the qwen4exp generator, the fleet and DevLab tools) and the
0.3 consequences for what the starter emits (no preload on the Quick start, proposal counts on drafted packages).

Run the guard against another checkout (e.g. origin/main): python3 tests/test_sdk_ssot.py --check ROOT [--version X.Y.Z]
"""
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "skills/loom-setup/scripts"
STARTER = ROOT / "skills/loom-port-llm/starter"
SSOT = "skills/loom-setup/sdk.json"
sys.path.insert(0, str(SETUP))
import sdk_pin  # noqa: E402

# Files that may name the current SDK version. glob -> reason. Keep it short: a file that only uses the current version as an
# example or a default reads sdk.json (or `sdk_pin.py current`) instead.
ALLOW = {
    # (b) version-pair migrations
    "skills/loom-migrate/versions/*": "a migration entry is written for one adjacent SDK pair",
    "skills/loom-migrate/SKILL.md": "lists the migration entries by version pair",
    "skills/loom-migrate/scripts/*": "a migration script is written for one adjacent SDK pair",
    "tests/test_sdk_ssot.py": "this guard: its allowlist reasons name the version pair they are specific to",
    ".github/scripts/devlab_perf.sh": "compatibility branch: the 0.2.0 -> 0.3.0 program migration runs only for a variant served on exactly that SDK",
    "skills/loom-port-llm/starter/draft/publish_epoch_pc.loom": "program text kept byte-identical to the 0.3.0 uplift's migration (its comment is in every drafted package)",
    # (b) pins and decisions recorded as data
    "fleet/*/llm_config.json": "fleet input: the pin each published card was built on (data, not the target)",
    "fleet/gpu_scope.json": "owner decisions that name the SDK the failure was seen on",
    "fleet/uplift_exclude.json": "owner decisions that name the SDK the failure was seen on",
    "skills/loom-port-llm/starter/qwen4exp/SOURCE.json": "provenance record: the SDK the template source was qualified on",
    ".github/devlab/experiment.json": "a past experiment's job record",
    # (b) history: measurements and evidence that name the SDK they were taken on
    "skills/loom-kb/arch/**": "knowledge-base evidence names the SDK it was measured on",
    "skills/loom-kb/model/**": "knowledge-base evidence names the SDK it was measured on",
    "skills/loom-kb/device/**": "knowledge-base evidence names the SDK it was measured on",
    "skills/loom-kb/quant/**": "knowledge-base evidence names the SDK it was measured on",
    "skills/loom-kb/choices.py": "a registered choice's evidence names the SDK it was measured on",
    "fleet/uplift_qualify.py": "comments recording what the 0.3.0 uplift measured",
    "skills/loom-benchmark/scripts/perf.py": "a comment recording what the 0.3.0 uplift measured",
    "skills/loom-benchmark/scripts/sampling_check.py": "a comment recording the card the rule was found on",
    "skills/loom-port-llm/starter/attn_rules.py": "a comment recording a spill measured on a named SDK",
    "skills/loom-port-llm/starter/make_kernel_tests.py": "a comment naming the published program a layout came from",
    "skills/loom-port-llm/starter/vt_pages.py": "a docstring naming the published program a layout came from",
    "skills/loom-port-image/SKILL.md": "names the catalog release whose immutable revision the image port starts from",
    "skills/loom-benchmark/scripts/card/test/**": "card renderer fixtures: recorded cards and pins",
    # (b) tests of version-specific behaviour (fixtures at a version boundary, records of one uplift pair)
    "tests/test_uplift_*.py": "uplift records of one SDK pair",
    "tests/test_preload.py": "the preload rule at the 0.3 boundary",
    "tests/test_sdk_pin.py": "the preload rule at the 0.3 boundary",
    "tests/test_devlab_perf_serve.py": "the preload rule at the 0.3 boundary",
    "tests/test_sdk030_proposal_counts.py": "the 0.2.0 -> 0.3.0 program migration",
    "tests/test_choices.py": "pins a registered choice's measured evidence",
    "tests/test_run_kernel_tests.py": "a docstring naming the uplift the fault was found on",
}
# Code that may define an SDK pin literal ({"hrx_loom": "X.Y.Z", ...}) other than sdk.json.
PIN_ALLOW = {
    "skills/loom-setup/scripts/sdk_pin.py": "DEFAULT_PIN: a package without a pin means 0.1.0 (the published v0.1.0 cards)",
    "tests/*": "test fixtures",
    "skills/loom-benchmark/scripts/card/test/**": "card renderer fixtures",
}
ENTRY_NAME = re.compile(r"v\d+\.\d+\.\d+-to-v\d+\.\d+\.\d+")   # a migration entry's file name names its pair, never "the current SDK"
PIN_LITERAL = re.compile(r"""["']hrx_loom["']\s*:\s*["']\d+\.\d+\.\d+""")


def version_re(version):
    return re.compile(r"(?<![\d.])" + re.escape(version) + r"(?![\w])")


def allowed(path, table):
    return next((reason for glob, reason in table.items() if fnmatch.fnmatch(path, glob)), None)


def files(root):
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard"],
                             capture_output=True, text=True, check=True).stdout
        return sorted(set(out.split("\n")) - {""})
    except (OSError, subprocess.CalledProcessError):
        return sorted(str(p.relative_to(root)).replace(os.sep, "/") for p in Path(root).rglob("*") if p.is_file() and ".git" not in p.parts)


def violations(root, version):
    """[(path, line, kind, text)]: the current version outside sdk.json and the allowlist, and SDK pin literals in code."""
    root, cur, out = Path(root), version_re(version), []
    for rel in files(root):
        p = root / rel
        if rel == SSOT or not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if not allowed(rel, ALLOW) and cur.search(ENTRY_NAME.sub("", line)):
                out.append((rel, n, "current-version", line.strip()[:160]))
            if rel.endswith((".py", ".sh")) and not allowed(rel, PIN_ALLOW) and PIN_LITERAL.search(line):
                out.append((rel, n, "pin-literal", line.strip()[:160]))
    return out


class GuardTests(unittest.TestCase):
    def test_no_file_hardcodes_the_current_sdk_outside_the_ssot(self):
        found = violations(ROOT, sdk_pin.current()["hrx_loom"])
        self.assertEqual(found, [], "read skills/loom-setup/sdk.json (sdk_pin.current() / `sdk_pin.py current`) instead, or add the "
                         "file to ALLOW with its reason when it is version-specific:\n" + "\n".join(f"{p}:{n}: [{k}] {t}" for p, n, k, t in found))

    def test_every_allowlist_entry_has_a_reason_and_a_file(self):
        tracked = files(ROOT)
        for table in (ALLOW, PIN_ALLOW):
            for glob, reason in table.items():
                with self.subTest(glob=glob):
                    self.assertGreater(len(reason), 10)
                    self.assertTrue(any(fnmatch.fnmatch(f, glob) for f in tracked), f"stale allowlist entry {glob}")

    def test_guard_catches_a_hardcoded_version_and_a_pin_literal(self):
        with tempfile.TemporaryDirectory() as t:
            tree = Path(t)
            (tree / "skills/loom-setup").mkdir(parents=True)
            shutil.copy(ROOT / SSOT, tree / SSOT)
            (tree / "kit.py").write_text('PIN = {"hrx_loom": "0.0.9", "source": "pypi"}\n')
            (tree / "doc.md").write_text("install hrx-loom 7.8.9 (tag v7.8.9), not 7.8.90 or 17.8.9; versions/v7.8.8-to-v7.8.9.md\n")
            found = violations(tree, "7.8.9")
            self.assertEqual([(p, k) for p, _, k, _ in found], [("doc.md", "current-version"), ("kit.py", "pin-literal")])


class ReaderTests(unittest.TestCase):
    def test_ssot_is_a_complete_pypi_pin(self):
        pin = sdk_pin.current()
        self.assertEqual(set(pin), {"hrx_loom", "source", "wheel_sha256", "hrx_system_sha"})
        self.assertEqual(pin["source"], "pypi")
        self.assertRegex(pin["hrx_loom"], r"^\d+\.\d+\.\d+$")
        self.assertRegex(pin["wheel_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(pin["hrx_system_sha"], r"^[0-9a-f]{40}$")
        self.assertEqual(sdk_pin.pin(str(ROOT / SSOT)), pin)   # the package pin schema: `sdk_pin.py show sdk.json` works too
        pin["hrx_loom"] = "x"
        self.assertNotEqual(sdk_pin.current()["hrx_loom"], "x")   # a fresh copy each call

    def test_current_rejects_a_malformed_file(self):
        with tempfile.TemporaryDirectory() as t:
            for bad in ({}, {"sdk": {"hrx_loom": "1.0.0"}}, {"sdk": {"hrx_loom": "1.0.0", "source": "pypi"}},
                        {"sdk": {"hrx_loom": "1.0.0", "source": "pypi", "wheel_sha256": "a" * 64, "extra": 1}}):
                with self.subTest(bad=bad):
                    p = Path(t) / "sdk.json"
                    p.write_text(json.dumps(bad))
                    with self.assertRaises(ValueError):
                        sdk_pin.current(str(p))

    def test_cli_current(self):
        def run(*a):
            return subprocess.run([sys.executable, str(SETUP / "sdk_pin.py"), "current", *a], capture_output=True, text=True)
        pin = sdk_pin.current()
        self.assertEqual(run().stdout.strip(), sdk_pin.which(pin))
        self.assertEqual(run("hrx_loom").stdout.strip(), pin["hrx_loom"])
        self.assertEqual(run("wheel_sha256").stdout.strip(), pin["wheel_sha256"])
        self.assertEqual(json.loads(run("--json").stdout), pin)
        self.assertNotEqual(run("nope").returncode, 0)

    def test_install_loom_default_reads_the_ssot(self):
        text = (SETUP / "install_loom.sh").read_text()
        self.assertIn('which=$($py "$here/sdk_pin.py" current', text)
        self.assertIn('want_sha=$($py "$here/sdk_pin.py" current wheel_sha256', text)
        self.assertNotRegex(text, r"which=\$\{2:-\d")   # no version literal as the default
        # the default resolves to sdk.json's install argument: run the script's head (everything before it installs anything)
        head = text.split('mkdir -p "$root"')[0]
        self.assertIn('here=$(cd "$(dirname "$0")" && pwd)', head)
        head = head.replace('here=$(cd "$(dirname "$0")" && pwd)', f"here='{SETUP}'")
        pin = sdk_pin.current()
        for args, want in (([], f"{sdk_pin.which(pin)}|{pin['wheel_sha256']}"), (["ROOT", "0.1.0"], "0.1.0|")):
            with self.subTest(args=args):
                r = subprocess.run(["bash", "-c", head + '\necho "$which|$want_sha"', "install_loom.sh", *args],
                                   capture_output=True, text=True, env={**os.environ, "PYTHON": sys.executable})
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(r.stdout.strip(), want)

    def test_kit_pin_is_the_ssot_in_place_and_from_a_copied_kit(self):
        sys.path.insert(0, str(STARTER))
        import kit_source
        self.assertEqual(kit_source.sdk_pin(), sdk_pin.current())
        with tempfile.TemporaryDirectory() as t:
            kit = Path(t) / "kit"
            shutil.copytree(STARTER, kit, ignore=shutil.ignore_patterns("__pycache__", "qwen4exp", "vision"))
            env = {k: v for k, v in os.environ.items() if k not in ("LOOM_SKILLS", "LOOM_KB_ROOT")}
            code = "import kit_source, json; print(json.dumps(kit_source.sdk_pin()))"

            def pin_of(**extra):
                return subprocess.run([sys.executable, "-c", code], cwd=kit, capture_output=True, text=True, env={**env, **extra})
            r = pin_of()   # a copy without KIT_SOURCE and no environment: refuses, never guesses a version
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("LOOM_SKILLS", r.stderr + r.stdout)
            for extra in ({"LOOM_SKILLS": str(ROOT / "skills")}, {"LOOM_KB_ROOT": str(ROOT / "skills/loom-kb")}):
                with self.subTest(env=extra):
                    r = pin_of(**extra)
                    self.assertEqual(json.loads(r.stdout), sdk_pin.current(), r.stderr)
            # apply_example.sh / build_fleet.py: KIT_SOURCE records the skills tree
            subprocess.run([sys.executable, str(kit / "kit_source.py"), "write", str(kit), "--skills-dir", str(ROOT / "skills/loom-port-llm")],
                           check=True, capture_output=True)
            self.assertEqual(json.loads((kit / "KIT_SOURCE").read_text())["skills_root"], str(ROOT / "skills"))
            r = pin_of()
            self.assertEqual(json.loads(r.stdout), sdk_pin.current(), r.stderr)

    def test_family_generator_and_ple_stream_take_the_ssot(self):
        text = (STARTER / "qwen4exp/gen_qwen4exp.py").read_text() + (STARTER / "ple_stream.py").read_text()
        self.assertNotIn("SDK_PIN", text)
        sys.path.insert(0, str(STARTER))
        from qwen4exp import gen_qwen4exp
        self.assertEqual(gen_qwen4exp.sdk(), sdk_pin.current())
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "pin.json"
            r = subprocess.run([sys.executable, "-I", str(STARTER / "qwen4exp/gen_qwen4exp.py"), "pin", str(out)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(out.read_text()), {"sdk": sdk_pin.current()})
        build = (STARTER / "build.py").read_text()
        self.assertIn('bench["sdk"] = dict(SDK)', build)
        self.assertIn("SDK = SDK_PINS.current()", build)

    def test_fleet_and_devlab_tools_target_the_ssot(self):
        cur = sdk_pin.current()["hrx_loom"]
        for p in (ROOT / "fleet", ROOT / ".github/scripts"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        import regen
        self.assertEqual(regen.SDK_NEW, cur)
        self.assertTrue(regen.new_sdk_pin(cur) and regen.new_sdk_pin(cur + "rc1"))
        import ab_jobs
        import argparse
        src = (ROOT / ".github/scripts/ab_jobs.py").read_text()
        self.assertIn('default=sdk_pin.current()["hrx_loom"]', src)
        self.assertIn('ap.add_argument("--old-sdk", default="card"', src)
        self.assertTrue(isinstance(ab_jobs.sdk_ab, type(argparse.ArgumentParser.parse_args)))
        r = subprocess.run([sys.executable, str(ROOT / "fleet/uplift_dispatch.py"), "--help"], capture_output=True, text=True)
        self.assertIn("loom-setup/sdk.json", r.stdout)


class StarterOn03Tests(unittest.TestCase):
    """What the 0.2.0 -> 0.3.0 entry changes for a package the starter builds (loom-migrate versions/v0.2.0-to-v0.3.0.md)."""

    def test_quick_start_and_serve_drop_preload_for_the_kit_pin(self):
        sys.path.insert(0, str(ROOT / "skills/loom-benchmark/scripts/card"))
        sys.path.insert(0, str(ROOT / "skills/loom-kb"))
        import card_lib
        pin = sdk_pin.current()
        self.assertFalse(sdk_pin.uses_legacy_preload(pin))
        for gpu in ("strix-halo", "radeon-r9700", "gfx1201-16gb"):
            with self.subTest(gpu=gpu):
                self.assertNotIn(sdk_pin.PRELOAD_FLAG, card_lib.card_serve_args(gpu, 1_000_000_000, pin))
                self.assertIsNone(card_lib.preload_mode(gpu, 1_000_000_000, pin))
        self.assertEqual(sdk_pin.compatible_serve_args(["--pool_backing=fixed", sdk_pin.PRELOAD_FLAG], pin), ["--pool_backing=fixed"])

    def test_drafted_packages_get_proposal_counts_on_a_03_pin(self):
        build = (STARTER / "build.py").read_text()
        self.assertIn('if DRAFT and DRAFT["kind"] in proposal_counts.DRAFT_KINDS and SDK_PINS.sdk_at_least(SDK, (0, 3)):', build)
        sys.path.insert(0, str(STARTER / "draft"))
        import proposal_counts
        sys.path.insert(0, str(ROOT / "skills/loom-migrate/scripts"))
        import sdk030_proposal_counts
        self.assertIs(sdk030_proposal_counts.apply, proposal_counts.apply)   # one transform: the kit's emission is the uplift's migration
        self.assertTrue(sdk_pin.sdk_at_least(sdk_pin.current(), (0, 3)))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        root = Path(sys.argv[2])
        version = sys.argv[4] if sys.argv[3:4] == ["--version"] else sdk_pin.current()["hrx_loom"]
        found = violations(root, version)
        for p, n, k, t in found:
            print(f"{p}:{n}: [{k}] {t}")
        print(f"{len(found)} violation(s) of the SDK single source of truth ({version}) in {root}")
        sys.exit(1 if found else 0)
    unittest.main()

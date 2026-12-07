import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fleet"))
import uplift_qualify as uplift


class QualificationTests(unittest.TestCase):
    def test_each_metric_is_checked_at_the_inclusive_threshold(self):
        cases = [(100, 90, "regression"), (10.2, 9.18, "regression"),
                 (100, 90.01, "pass"), (100, 130, "pass"),
                 (100, None, "missing"), (100, float("nan"), "missing"),
                 (100, 0, "missing")]
        for old, new, status in cases:
            with self.subTest(old=old, new=new):
                self.assertEqual(uplift.metric_row(old, new)["status"], status)
        self.assertEqual(uplift.metric_row(0.5, 0, acceptance=True)["status"], "regression")
        self.assertEqual(uplift.metric_row(0, 0, acceptance=True)["status"], "pass")
        # No drafting on either SDK (Ornith-1.5-35B-A3B at 32k): 0.0 under 0.2.0's accounting, no proposals in 0.3.0.
        self.assertEqual(uplift.metric_row(0.0, None, acceptance=True)["status"], "pass")
        self.assertEqual(uplift.metric_row(0.4, None, acceptance=True)["status"], "missing")
        self.assertEqual(uplift.metric_row(0.0, None)["status"], "missing")
        # The absolute floor: tiny acceptance values move by more than 10 % without meaning anything.
        self.assertEqual(uplift.metric_row(0.007, 0.005, acceptance=True)["status"], "pass")
        self.assertEqual(uplift.metric_row(0.45, 0.43, acceptance=True)["status"], "pass")
        self.assertEqual(uplift.metric_row(0.45, 0.40, acceptance=True)["status"], "regression")

    def test_preexisting_gate_failure_is_distinguished_from_regression_and_missing(self):
        cases = [("fail", "fail", "preexisting_failure"), ("fail", "pass", "pass"),
                 ("pass", "fail", "regression"), ("pass", "skip", "regression"),
                 ("pass", None, "missing"), (None, None, "missing")]
        for old, new, status in cases:
            with self.subTest(old=old, new=new):
                self.assertEqual(uplift.gate_row(old, new)["status"], status)

    def test_pinned_job_runs_both_sides_and_preserves_device_preset(self):
        repo = "loom-fun/unsloth-Qwen3-0.6B-loom"
        revision = "b" * 40
        request = {"device": "radeon-r9700", "baseline_repo": repo, "baseline_revision": revision,
                   "candidate_sdk_selector": "0.3.0"}
        fixture = ROOT / "skills/loom-benchmark/scripts/card/test/r9700/pkg"
        model = uplift.load(fixture / "model.json")
        model["presets"]["chat-r9700"] = {**model["presets"]["chat"],
            "execution": {**model["presets"]["chat"]["execution"], "prefill_capacity": 2048}}
        cfg = uplift.load(fixture / "llm_config.json")
        lock = uplift.load(fixture / "model.json.lock")
        view = {"gates": {"compare": {"status": "pass"}},
                "performance": {"sessions": [{"metrics": {"decode": {"loom": 200}}}]}}
        info = {"devices": {"radeon-r9700": view}}
        document = uplift.job_document(request, model, cfg, info, lock)
        [job] = document["jobs"]
        self.assertEqual(job["card"], f"{repo}@{revision}")
        self.assertEqual(job["sdk"], "0.3.0")
        variants = {entry["name"]: entry for entry in job["variants"]}
        self.assertEqual(variants["fun"]["sdk"], "card")
        self.assertEqual(variants["staging"]["sdk"], "0.3.0")
        self.assertEqual(variants["staging"]["preset_execution"][request["preset"]],
                         model["presets"][request["preset"]]["execution"])
        self.assertEqual(request["preset"], "chat-r9700")
        self.assertEqual(job["steps"][:4], ["perf:fun:1", "perf:staging:1", "perf:staging:1", "perf:fun:1"])
        self.assertIn("gates:fun:full", job["steps"])
        self.assertIn("gates:staging:full", job["steps"])
        # the baseline's checks run only when the candidate's same check failed, and after it
        for base, cand in job["base_if_fail"].items():
            if base in job["steps"]:
                self.assertLess(job["steps"].index(cand), job["steps"].index(base))
        self.assertIn("compare", request["historical_passing_gates"])
        self.assertEqual(request["metric_sessions"], 6)
        self.assertEqual(request["streams4_sessions"], 4)
        # Fresh paired measurements are possible on a device without old card rows.
        new_device_request = {**request, "device": "strix-halo"}
        strix = uplift.job_document(new_device_request, model, cfg, info, lock)
        self.assertEqual(new_device_request["historical_passing_gates"], [])
        self.assertIn("decode", new_device_request["expected_metrics"])
        strix_built = [v for v in strix["jobs"][0]["variants"] if "build" in v]
        r9700_built = [v for v in job["variants"] if "build" in v]
        self.assertEqual(strix_built, r9700_built)

    def test_published_candidate_programs_replace_the_rebuild(self):
        fixture = ROOT / "skills/loom-benchmark/scripts/card/test/r9700/pkg"
        model, cfg, lock = [uplift.load(fixture / f) for f in ("model.json", "llm_config.json", "model.json.lock")]
        ref = "loom-fun-staging/unlisted@" + "c" * 40
        request = {"device": "radeon-r9700", "baseline_repo": "loom-fun/unlisted", "baseline_revision": "a" * 40,
                   "candidate_sdk_selector": "0.3.0", "candidate_programs": ref}
        info = {"devices": {"radeon-r9700": {"memory_bytes": 23_000_000_000}}}
        [job] = uplift.job_document(request, model, cfg, info, lock)["jobs"]
        variants = {v["name"]: v for v in job["variants"]}
        for name in ("staging", "stagingnd"):
            self.assertNotIn("build", variants[name])
            self.assertNotIn("build_args", variants[name])
            self.assertEqual((variants[name]["card"], variants[name]["program_fixes"], variants[name]["sdk"]), (ref, True, "0.3.0"))
            self.assertEqual(variants[name]["preset_execution"][request["preset"]], request["baseline_execution"])
        self.assertNotIn("program_fixes", variants["fun"])
        args = type("A", (), {"repo": "loom-fun/unlisted", "revision": "a" * 40, "generator_revision": "b" * 40,
                              "candidate_sdk": "0.3.0", "candidate_programs": "loom-fun-staging/other@" + "c" * 40})
        with self.assertRaisesRegex(ValueError, "candidate programs"):
            uplift.model_request(args)

    def test_missing_fit_row_uses_only_a_published_budget_within_the_device(self):
        fixture = ROOT / "skills/loom-benchmark/scripts/card/test/r9700/pkg"
        model, cfg, lock = [uplift.load(fixture / f) for f in ("model.json", "llm_config.json", "model.json.lock")]
        request = {"device": "radeon-r9700", "baseline_repo": "loom-fun/unlisted", "baseline_revision": "a" * 40,
                   "candidate_sdk_selector": "0.3.0"}
        view = {"memory_bytes": 23_000_000_000}
        info = {"devices": {"radeon-r9700": view}}
        [job] = uplift.job_document(request, model, cfg, info, lock)["jobs"]
        self.assertEqual(job["memory_bytes_r9700"], view["memory_bytes"])
        self.assertEqual(request["baseline_execution"], model["presets"][request["preset"]]["execution"])
        view["memory_bytes"] = 50_000_000_000
        with self.assertRaisesRegex(ValueError, "no radeon-r9700 fit row"):
            uplift.job_document(request, model, cfg, info, lock)

    def test_comparison_requires_complete_same_runner_measurements(self):
        request = {"expected_gates": ["compare", "golden"], "historical_passing_gates": ["compare"],
                   "expected_metrics": ["decode", "prefill_1k", "prefill_2k"], "expected_acceptance": [],
                   "metric_sessions": 2, "streams4_sessions": 2}
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            uplift.write(out / "summary.json", {"job": uplift.JOB, "runner": "devlab-test", "results": {}})
            for variant in ("fun", "staging"):
                uplift.write(out / f"gates_{variant}/gates.json", {"level": "full", "gates": {
                    "compare": {"pass": False}, "golden": {"pass": False},
                }, "context_admit": {"admitted": True}})
            before = {"decode": [100, 100], "prefill_1k": [100, 100], "prefill_2k": [100, 100]}
            after = {"decode": [90, 90], "prefill_1k": [180, 200], "prefill_2k": [103]}
            with patch.object(uplift, "read_metrics", side_effect=[(before, {}), (after, {})]):
                runner, gates, metrics = uplift.compare(request, out)
        self.assertEqual(runner, "devlab-test")
        self.assertEqual(gates["compare"]["status"], "preexisting_failure")
        self.assertEqual(gates["golden"]["status"], "preexisting_failure")
        self.assertEqual(metrics["decode"]["status"], "regression")
        self.assertEqual(metrics["prefill_1k"]["status"], "pass")
        self.assertEqual(metrics["prefill_2k"]["status"], "missing")

    def test_portable_package_uses_tested_programs_and_immutable_asset_lock(self):
        fixture = ROOT / "skills/loom-benchmark/scripts/card/test/r9700/pkg"
        model = uplift.load(fixture / "model.json")
        lock = uplift.load(fixture / "model.json.lock")
        revision = "a" * 40
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            local, output = work / "candidate", work / "portable"
            install = {"hrx_loom": "0.3.0", "source": "pypi", "wheel_sha256": "a" * 64}
            uplift.write(local / "model.json", model, sort_keys=False)
            uplift.write(local / "llm_config.json", {"gguf": "/local/parameter/weights.gguf",
                                                     "generator": {"skills_commit": revision, "hrx_loom": install}})
            (local / "program").mkdir()
            (local / "program/llm.loom").write_text("// Generated by gen_llm.py from /local/cfg.json.\nIR\n", encoding="utf-8")
            (local / "gen").mkdir()
            (local / "gen/flash.loom").write_text("flash IR\n", encoding="utf-8")
            (local / "tokenizer.json").write_text("{}", encoding="utf-8")
            (local / "parameter").mkdir()
            (local / "parameter/weights.gguf").write_text("weights", encoding="utf-8")
            uplift.stage_package(local, output, model, lock, install, {"generator_revision": revision})
            self.assertFalse((output / "parameter").exists())
            self.assertTrue((output / "gen/flash.loom").exists())
            self.assertEqual(uplift.load(output / "llm_config.json")["sdk"], install)
            self.assertEqual(uplift.load(output / "llm_config.json")["gguf"], "weights.gguf")
            self.assertEqual(uplift.card_lib.programs_sha256(local), uplift.card_lib.programs_sha256(output))
            digest = uplift.package_sha256(output)
            uplift.write(output / "info.json", {"ignored": True})
            self.assertEqual(uplift.package_sha256(output), digest)
            uplift.write(output / "model.json", model)
            self.assertNotEqual(uplift.package_sha256(output), digest)

            other = work / "other-runner"
            installed_elsewhere = {**install, "hrx_system_sha": "d" * 40, "branch": "v0.3.0"}
            uplift.write(local / "llm_config.json", {"gguf": "/elsewhere/checkpoint/weights.gguf",
                "generator": {"skills_commit": revision, "hrx_loom": installed_elsewhere}})
            (local / "program/llm.loom").write_text("// Generated by gen_llm.py from /elsewhere/cfg.json.\nIR\n", encoding="utf-8")
            uplift.stage_package(local, other, model, lock, installed_elsewhere, {"generator_revision": revision})
            self.assertEqual(uplift.package_sha256(other), digest)
            (other / "program/llm.loom").write_text("changed program\n", encoding="utf-8")
            self.assertNotEqual(uplift.package_sha256(other), digest)

    def test_catalog_baseline_kernel_tests_are_the_candidates_own(self):
        # a hand-written catalog baseline has no generated kernel tests: the regenerated candidate's result decides
        for catalog, ktest, status in ((True, "PASS (76/76 passed; qwen4exp templates)", "pass"),
                                       (True, "FAIL (75/76 passed; qwen4exp templates)", "regression"),
                                       (False, "PASS (76/76 passed)", "missing")):
            request = {"expected_gates": ["kernel_tests"], "historical_passing_gates": [], "expected_metrics": [],
                       "expected_acceptance": [], "metric_sessions": 1, "streams4_sessions": 1, "baseline_catalog": catalog}
            with tempfile.TemporaryDirectory() as folder:
                out = Path(folder)
                uplift.write(out / "summary.json", {"job": uplift.JOB, "runner": "devlab-test", "results": {
                    "ktest:fun": "SKIP (catalog package: no generated kernel tests)", "ktest:staging": ktest}})
                with patch.object(uplift, "read_metrics", side_effect=[({}, {}), ({}, {})]):
                    _, gates, _ = uplift.compare(request, out)
            self.assertEqual(gates["kernel_tests"]["status"], status, (catalog, ktest))

    def test_baseline_checks_not_rerun_when_the_candidate_passes(self):
        # devlab_perf.sh base_if_fail: the baseline's gates and kernel tests were skipped because the candidate's passed; the
        # published spec acceptance stands in for the baseline's. A candidate failure with no baseline run stays missing evidence.
        skip = "SKIP (baseline not needed: {} passed)"
        for cand_golden, status in (("pass", "pass"), ("fail", "regression")):
            request = {"expected_gates": ["golden", "spec", "kernel_tests"], "historical_passing_gates": ["golden"],
                       "expected_metrics": [], "expected_acceptance": [], "metric_sessions": 1, "streams4_sessions": 1,
                       "expected_spec_acceptance": True, "baseline_spec_acceptance": 0.7}
            with tempfile.TemporaryDirectory() as folder:
                out = Path(folder)
                uplift.write(out / "summary.json", {"job": uplift.JOB, "runner": "devlab-test", "results": {
                    "ktest:staging": "PASS (10/10 passed; 0 skipped)", "ktest:fun": skip.format("ktest:staging"),
                    "gates:staging:full": "GATES PASS", "gates:fun:full": skip.format("gates:staging:full")}})
                uplift.write(out / "gates_staging/gates.json", {"level": "full", "gates": {
                    "golden": {"pass": cand_golden == "pass"}, "spec": {"pass": True}}})
                (out / "gates_staging/gates_spec.log").write_text("acceptance 0.71\n", encoding="utf-8")
                with patch.object(uplift, "read_metrics", side_effect=[({}, {}), ({}, {})]), \
                        patch.object(uplift, "gate_acceptance", side_effect=[None, 0.71]):
                    _, gates, metrics = uplift.compare(request, out)
            self.assertEqual(gates["golden"]["status"], status)
            self.assertEqual(gates["spec"]["status"], "pass")
            self.assertEqual(gates["kernel_tests"]["status"], "pass")
            self.assertEqual(metrics["spec_acceptance"]["old"], 0.7)
            self.assertEqual(metrics["spec_acceptance"]["status"], "pass")
            self.assertEqual(metrics["spec_acceptance"]["baseline"], "published")

    def test_asset_origin_tokenizer_must_match_the_lock(self):
        # a catalog card (Qwen3.8-Flash-Next) locks its tokenizer as "@checkpoint/tokenizer.json", not a package-local file
        fixture = ROOT / "skills/loom-benchmark/scripts/card/test/r9700/pkg"
        model = uplift.load(fixture / "model.json")
        revision = "a" * 40
        install = {"hrx_loom": "0.3.0", "source": "pypi", "wheel_sha256": "a" * 64}
        text = b"{}"
        lock = {"scope": "assets", "origins": {}, "files": [
            {"origin": "@checkpoint/tokenizer.json", "size": len(text), "sha256": __import__("hashlib").sha256(text).hexdigest()}]}
        with tempfile.TemporaryDirectory() as folder:
            local = Path(folder) / "candidate"
            uplift.write(local / "model.json", model, sort_keys=False)
            uplift.write(local / "llm_config.json", {"gguf": "/local/w.gguf", "generator": {"skills_commit": revision, "hrx_loom": install}})
            (local / "program").mkdir()
            (local / "program/llm.loom").write_text("IR\n", encoding="utf-8")
            (local / "tokenizer.json").write_bytes(text)
            uplift.stage_package(local, Path(folder) / "ok", model, lock, install, {"generator_revision": revision})
            self.assertEqual(uplift.load(Path(folder) / "ok/model.json.lock"), lock)
            (local / "tokenizer.json").write_bytes(b"{ }")
            with self.assertRaisesRegex(ValueError, "differs from the locked asset"):
                uplift.stage_package(local, Path(folder) / "bad", model, lock, install, {"generator_revision": revision})

    def test_failure_report_preserves_reviewed_staging_parent_without_candidate(self):
        request = {"baseline_repo": "loom-fun/Example", "staging_parent": "a" * 40}
        result = uplift.report(request, gates={"build": uplift.gate_row(None, "fail")}, error="build failed")
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(result["staging_parent"], "a" * 40)
        self.assertIsNone(result["candidate_package_sha256"])
        self.assertIsNone(result["candidate_programs_sha256"])
        json.dumps(result, allow_nan=False)

    def test_unsupported_catalog_records_a_failure_with_the_pinned_sdk(self):
        args = SimpleNamespace(repo="loom-fun/Example", revision="b" * 40, candidate_sdk="0.3.0",
                               generator_revision="a" * 40, device="strix-halo", gufo_bundle_run=None)
        with tempfile.TemporaryDirectory() as folder:
            args.output = Path(folder)
            files = {"llm_config.json": None, "catalog.json": {"sdk": {"hrx_loom": "0.2.0"}, "catalog": True},
                     "model.json": {}, "info.json": {"schema": "loom-card/3", "devices": {}}}
            with patch.object(uplift, "hub_json", return_value=None), patch.object(
                uplift, "pinned_card", side_effect=lambda repo, revision, name, **kwargs: files[name],
            ):
                self.assertEqual(uplift.cmd_plan(args), 1)
            record = uplift.load(args.output / "qualification.json")
        self.assertEqual(record["baseline_sdk"], "0.2.0")
        self.assertEqual(record["verdict"], "fail")
        self.assertIn("no compatible LLM regeneration path", record["summary"])
        self.assertIsNone(record["candidate_package_sha256"])

    def test_collection_reports_compiler_setup_error_without_a_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(plan=root / "plan", job_dir=root / "job", output=root / "result",
                                   failure_summary="DevLab bundle setup failed")
            uplift.write(args.plan / "request.json", {"baseline_repo": "loom-fun/Example", "staging_parent": None})
            self.assertEqual(uplift.cmd_collect(args), 1)
            record = uplift.load(args.output / "qualification.json")
            self.assertFalse((args.output / "package").exists())
        self.assertEqual(record["summary"], "DevLab bundle setup failed")
        self.assertEqual(record["gates"]["build"]["status"], "regression")

    def test_collection_preserves_terminal_registration_diagnostics_without_later_evidence(self):
        for variant, step, before, after in (
            ("fun", "perf:fun:1", "fail", None),
            ("stagingnd", "c4:stagingnd", "pass", "fail"),
        ):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                args = SimpleNamespace(plan=root / "plan", job_dir=root / "job", output=root / "result",
                                       failure_summary=None)
                uplift.write(args.plan / "request.json", {"baseline_repo": "loom-fun/Example", "staging_parent": None})
                out = args.job_dir / "out"
                out.mkdir(parents=True)
                (out / "runner.txt").write_text("devlab-test\n", encoding="utf-8")
                (out / "serve_fun.out").write_text("READY perf-fun on :8161 (ready)\n", encoding="utf-8")
                diagnostic = 'example {"code":"LINK/MATERIALIZE","message":"missing reachable symbol"}'
                (out / f"serve_{variant}.out").write_text(f"FAILED perf-{variant}\n{diagnostic}\n", encoding="utf-8")
                (out / "uplift_registration_failure.tsv").write_text(f"{variant}\t{step}\n", encoding="utf-8")
                self.assertEqual(uplift.cmd_collect(args), 1)
                record = uplift.load(args.output / "qualification.json")
                self.assertIn(diagnostic, record["summary"])
                self.assertEqual(record["runner"], "devlab-test")
                self.assertEqual(record["registration_failure"]["variant"], variant)
                self.assertEqual(record["registration_failure"]["step"], step)
                self.assertEqual(record["gates"]["compile"]["old"], before)
                self.assertEqual(record["gates"]["compile"]["new"], after)
                self.assertIsNone(record["candidate_package_sha256"])

    @unittest.skipUnless(shutil.which("bash") and sys.platform != "win32", "requires a Linux-compatible Bash")
    def test_registration_fail_fast_is_uplift_only_and_requires_terminal_status(self):
        source = (ROOT / ".github/scripts/devlab_perf.sh").read_text(encoding="utf-8")
        check_registration = re.search(r"^check_registration\(\) \{.*?^\}", source, re.M | re.S).group()
        program = check_registration + """
out=$1; uplift=$2; RUNNER=strix; s=perf:staging:1
check_registration staging || echo retry
echo later
"""
        for uplift_mode, status, exit_code, later in (
            ("1", "FAILED perf-staging", 2, False),
            ("0", "FAILED perf-staging", 0, True),
            ("1", "DIED perf-staging", 0, True),
        ):
            with self.subTest(uplift=uplift_mode, status=status), tempfile.TemporaryDirectory() as folder:
                out = Path(folder)
                (out / "serve_staging.out").write_text(status + "\nerror from compiler\n", encoding="utf-8")
                result = subprocess.run(["bash", "-c", program, "--", folder, uplift_mode], capture_output=True, text=True)
                self.assertEqual(result.returncode, exit_code, result.stderr)
                self.assertEqual("later" in result.stdout, later)
                marker = out / "uplift_registration_failure.tsv"
                self.assertEqual(marker.is_file(), not later)
                if marker.is_file():
                    self.assertEqual(marker.read_text(encoding="utf-8"), "staging\tperf:staging:1\n")

    def test_shared_plan_attempts_both_devices_when_one_cannot_run(self):
        args = SimpleNamespace(repo="loom-fun/Example", revision="b" * 40, candidate_sdk="0.3.0",
                               generator_revision="a" * 40, device=None, gufo_bundle_run=None)
        fixture = ROOT / "skills/loom-benchmark/scripts/card/test/r9700/pkg"
        files = {"llm_config.json": uplift.load(fixture / "llm_config.json"),
                 "model.json": uplift.load(fixture / "model.json"),
                 "model.json.lock": uplift.load(fixture / "model.json.lock"),
                 "info.json": {"schema": "loom-card/3", "devices": {}}}

        def job(request, *_args):
            if request["device"] == "radeon-r9700":
                raise ValueError("model exceeds device capacity")
            return {"jobs": [{"steps": ["gates:staging:full"]}]}

        with tempfile.TemporaryDirectory() as folder:
            args.output = Path(folder)
            with patch.object(uplift, "hub_json", return_value={"sha": "c" * 40}) as hub, patch.object(
                uplift, "pinned_card", side_effect=lambda repo, revision, name, **kwargs: files[name],
            ) as card, patch.object(uplift, "job_document", side_effect=job):
                self.assertEqual(uplift.cmd_plan(args), 0)
            self.assertEqual(hub.call_count, 1)
            self.assertEqual(card.call_count, 4)
            self.assertEqual([row["device"] for row in uplift.load(args.output / "matrix.json")["include"]],
                             ["strix-halo"])
            passed_plan = uplift.load(args.output / "strix-halo/request.json")
            failed_plan = uplift.load(args.output / "radeon-r9700/qualification.json")
            for key in ("baseline_revision", "baseline_sdk", "generator_revision", "staging_parent"):
                self.assertEqual(passed_plan[key], failed_plan[key])
            self.assertEqual(failed_plan["verdict"], "fail")

    def test_prepare_results_records_a_missing_runner_alongside_plan_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan = root / "plan"
            args = SimpleNamespace(plan=plan, artifacts=root / "downloaded", output=root / "per-device")
            request = {"baseline_repo": "loom-fun/Example", "staging_parent": None, "device": "strix-halo"}
            uplift.write(plan / "strix-halo/request.json", request)
            radeon = {**request, "device": "radeon-r9700", "verdict": "fail", "summary": "does not fit"}
            uplift.write(plan / "radeon-r9700/qualification.json", radeon)
            self.assertEqual(uplift.cmd_prepare_results(args), 0)
            self.assertEqual(uplift.load(args.output / "radeon-r9700/qualification.json"), radeon)
            strix = uplift.load(args.output / "strix-halo/qualification.json")
        self.assertEqual(strix["verdict"], "fail")
        self.assertIn("produced no result", strix["summary"])

    def test_prepare_results_requires_the_downstream_candidate_to_match_its_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = SimpleNamespace(plan=root / "plan", artifacts=root / "downloaded", output=root / "per-device")
            for device in uplift.DEVICES:
                current = args.artifacts / f"uplift-device-{device}"
                request = {"baseline_repo": "loom-fun/Example", "staging_parent": None, "device": device}
                uplift.write(args.plan / device / "request.json", request)
                package = current / "package"
                (package / "program").mkdir(parents=True)
                (package / "program/llm.loom").write_bytes(b"program\n")
                uplift.write(current / "qualification.json", {**request, "verdict": "pass",
                    "candidate_package_sha256": uplift.package_sha256(package),
                    "candidate_programs_sha256": uplift.card_lib.programs_sha256(package)})
                if device == "radeon-r9700":
                    (package / "program/llm.loom").unlink()
            self.assertEqual(uplift.cmd_prepare_results(args), 0)
            radeon = uplift.load(args.output / "radeon-r9700/qualification.json")
            strix = uplift.load(args.output / "strix-halo/qualification.json")
            self.assertEqual(strix["verdict"], "pass")
            self.assertTrue((args.output / "strix-halo/package/program/llm.loom").is_file())
            self.assertEqual(radeon["verdict"], "fail")
            self.assertIsNone(radeon["candidate_package_sha256"])
            self.assertFalse((args.output / "radeon-r9700/package").exists())

class GpuCoverageTests(unittest.TestCase):
    """A GPU the baseline card never covered is added when the model fits it and skipped when it does not."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        table = self.root / uplift.card_lib.registry.fit_table("radeon-r9700")
        table.parent.mkdir(parents=True)
        table.write_text(json.dumps([
            {"slug": "small-loom", "w": 9e9, "kv": 1e9, "ctx": 32768, "need": 12e9, "verdict": "fits (native ctx)"},
            {"slug": "huge-loom", "w": 70e9, "kv": 1e9, "ctx": 32768, "need": 75e9, "verdict": "does not fit"},
        ]))

    def mode(self, slug, device, devices):
        return uplift.device_mode({"devices": devices}, slug, device, self.root)

    def test_covered_gpu_is_an_uplift(self):
        self.assertEqual(self.mode("huge-loom", "radeon-r9700", {"radeon-r9700": {"gates": {}}}), ("uplift", None))

    def test_uncovered_gpu_that_fits_is_added(self):
        self.assertEqual(self.mode("small-loom", "radeon-r9700", {"strix-halo": {}}), ("new", None))
        self.assertEqual(self.mode("small-loom", "strix-halo", {"radeon-r9700": {}}), ("new", None))

    def test_uncovered_gpu_that_does_not_fit_is_skipped(self):
        self.assertEqual(self.mode("huge-loom", "radeon-r9700", {"radeon-r9700": {"state": "unsupported"}}),
                         ("skip", 75_000_000_000))

    def test_out_of_scope_gpu_is_skipped(self):
        devices = {"radeon-r9700": {"state": "not_a_target", "reason": "owner: low priority"}}
        self.assertEqual(self.mode("small-loom", "radeon-r9700", devices), ("out_of_scope", "owner: low priority"))
        (self.root / "fleet").mkdir()
        (self.root / "fleet/gpu_scope.json").write_text(json.dumps({"models": {"small-loom": {"strix-halo": "R9700 only"}}}))
        self.assertEqual(self.mode("small-loom", "strix-halo", {}), ("out_of_scope", "R9700 only"))

    def test_scope_entry_false_brings_a_gpu_back(self):
        (self.root / "fleet").mkdir()
        (self.root / "fleet/gpu_scope.json").write_text(json.dumps({"models": {"small-loom": {"radeon-r9700": False}}}))
        devices = {"radeon-r9700": {"state": "not_a_target", "reason": "was low priority"}}
        self.assertEqual(self.mode("small-loom", "radeon-r9700", devices), ("new", None))

    def test_unified_memory_gpu_keeps_a_published_does_not_fit(self):
        devices = {"strix-halo": {"state": "unsupported", "required_bytes": 140_000_000_000}}
        self.assertEqual(self.mode("huge-loom", "strix-halo", devices), ("skip", 140_000_000_000))

    def test_acceptance_floor_leaves_tiny_acceptance_to_the_throughput_gate(self):
        # Below 0.03 no acceptance drop is a regression; decode throughput still gates a drafter that stops working.
        self.assertEqual(uplift.metric_row(0.025, 0.0, acceptance=True)["status"], "pass")
        # A candidate that proposes nothing there (its drafter stops past its context limit) loses no acceptance either.
        self.assertEqual(uplift.metric_row(0.0, None, acceptance=True)["status"], "pass")
        self.assertEqual(uplift.metric_row(0.4, None, acceptance=True)["status"], "missing")
        self.assertEqual(uplift.metric_row(0.0, None, acceptance=True, floor=False)["status"], "missing")

    def test_published_candidate_drops_only_cases_of_kernels_it_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            (job / "fun/ktest").mkdir(parents=True)
            (job / "staging/pkg/program/rdna4").mkdir(parents=True)
            (job / "fun/ktest/cases_used.loom-test").write_text(
                "check.case public @old_only {\n  kernel.launch @g_mv_old[%t](%t)\n  kernel.launch @test_copy_rows[%t](%t)\n}\n"
                "check.case public @kept {\n  kernel.launch @g_same[%t](%t)\n}\n")
            (job / "staging/pkg/program/llm.loom").write_text("kernel.def export(\"g_mv_old\") @g_mv_old(%t: index) {\n"
                                                               "command.def @run() {\n  kernel.launch @g_same[%t](%t)\n")
            self.assertEqual(uplift.replaced_kernel_cases(job), {"old_only"})

    def test_unsized_model_names_the_fix(self):
        with self.assertRaisesRegex(ValueError, "fit.py --device radeon-r9700 other-loom"):
            self.mode("other-loom", "radeon-r9700", {})

    def test_new_gpu_metrics_are_evidence_not_comparisons(self):
        self.assertEqual(uplift.metric_row(None, 50.0, baseline=False)["status"], "new")
        self.assertEqual(uplift.metric_row(None, None, baseline=False)["status"], "missing")

    def test_serving_memory_never_borrows_another_gpus_budget(self):
        info = {"card": {}, "devices": {"radeon-r9700": {"memory_bytes": 34_000_000_000}}}
        self.assertIsNone(uplift.serving_memory(info, None, "strix-halo"))
        self.assertEqual(uplift.serving_memory(info, None, "radeon-r9700"), 34_000_000_000)

    def test_out_of_scope_entry_never_erases_measured_results(self):
        (self.root / "fleet").mkdir()
        (self.root / "fleet/gpu_scope.json").write_text(json.dumps({"models": {"small-loom": {"radeon-r9700": "x"}}}))
        with self.assertRaisesRegex(ValueError, "card has results"):
            self.mode("small-loom", "radeon-r9700", {"radeon-r9700": {"gates": {}}})

    def fixture(self):
        pkg = ROOT / "skills/loom-benchmark/scripts/card/test/r9700/pkg"
        return (uplift.load(pkg / "model.json"), uplift.load(pkg / "llm_config.json"), uplift.load(pkg / "model.json.lock"))

    def test_new_pool_gpu_measures_the_candidate_alone_on_its_device_preset(self):
        model, cfg, lock = self.fixture()
        self.assertNotIn("chat-r9700", model["presets"])
        request = {"device": "radeon-r9700", "mode": "new", "baseline_repo": "loom-fun/unsloth-Qwen3-0.6B-loom",
                   "baseline_revision": "b" * 40, "candidate_sdk_selector": "0.3.0"}
        info = {"devices": {"strix-halo": {"gates": {"compare": {"status": "pass"}}}}}
        [job] = uplift.job_document(request, model, cfg, info, lock)["jobs"]
        self.assertEqual(request["preset"], "chat-r9700")
        self.assertEqual({v["name"] for v in job["variants"]}, {"staging", "stagingnd"})
        self.assertFalse([step for step in job["steps"] if step.split(":")[1] in ("fun", "funnd")])
        self.assertEqual(request["historical_passing_gates"], [])
        self.assertGreater(request["metric_sessions"], 0)
        built = next(v for v in job["variants"] if v["name"] == "staging")
        self.assertEqual(built["preset_execution"]["chat-r9700"], request["baseline_execution"])

    def test_every_gpu_builds_the_preset_a_newly_covered_gpu_adds(self):
        model, cfg, lock = self.fixture()
        shared = {"chat-r9700": {**model["presets"]["chat"]["execution"], "context_capacity": 17408}}
        request = {"device": "strix-halo", "mode": "uplift", "baseline_repo": "loom-fun/unsloth-Qwen3-0.6B-loom",
                   "baseline_revision": "b" * 40, "candidate_sdk_selector": "0.3.0"}
        info = {"devices": {"strix-halo": {"gates": {"compare": {"status": "pass"}}}}}
        [job] = uplift.job_document(request, model, cfg, info, lock, shared_presets=shared)["jobs"]
        built = next(v for v in job["variants"] if v["name"] == "staging")
        self.assertEqual(built["preset_execution"]["chat-r9700"], shared["chat-r9700"])
        self.assertEqual(request["preset"], "chat")

    def test_new_gpu_comparison_needs_the_candidate_alone(self):
        request = {"mode": "new", "expected_gates": ["compare", "kernel_tests"], "historical_passing_gates": [],
                   "expected_metrics": ["decode", "prefill_1k"], "expected_acceptance": [],
                   "metric_sessions": 2, "streams4_sessions": 2}
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            uplift.write(out / "summary.json", {"job": uplift.JOB, "runner": "devlab-test", "results": {}})
            uplift.write(out / "gates_staging/gates.json", {"level": "full", "gates": {"compare": {"pass": True}}})
            after = {"decode": [90, 91], "prefill_1k": [180]}
            with patch.object(uplift, "read_metrics", side_effect=[({}, {}), (after, {})]), \
                    patch.object(uplift, "read_gates", side_effect=lambda out, variant, results: (
                        {} if variant == "fun" else {"compare": "pass", "kernel_tests": "skip", "vision": "skip"})):
                _, gates, metrics = uplift.compare(request, out)
        self.assertEqual(gates["compare"]["status"], "pass")
        self.assertEqual(gates["kernel_tests"]["status"], "missing")   # expected: a skip is no evidence
        self.assertEqual(gates["vision"]["status"], "skip")            # optional: a skip is a skip
        self.assertEqual(metrics["decode"]["status"], "new")
        self.assertEqual(metrics["prefill_1k"]["status"], "missing")   # fewer sessions than planned

    def test_pool_gpu_card_settings_are_the_served_ones(self):
        import uplift_publish
        model = {"presets": {"chat": {"execution": {"context_capacity": 131072}}}}
        record = {"device_results": {
            "strix-halo": {"verdict": "pass", "baseline_execution": {"context_capacity": 131072}},
            "radeon-r9700": {"verdict": "pass", "baseline_execution": {"context_capacity": 17408},
                             "served_memory_bytes": 34_000_000_000}}}
        self.assertEqual(uplift_publish.pool_gpu_settings(record, model),
                         ["--served-context", "radeon-r9700=17408", "--gpu-memory", "radeon-r9700=34000000000"])
        record["device_results"]["radeon-r9700"]["baseline_execution"]["context_capacity"] = 131072
        self.assertEqual(uplift_publish.pool_gpu_settings(record, model), ["--gpu-memory", "radeon-r9700=34000000000"])

    def test_plan_builds_a_new_pool_gpus_preset_on_every_gpu(self):
        args = SimpleNamespace(repo="loom-fun/Example", revision="b" * 40, candidate_sdk="0.3.0",
                               generator_revision="a" * 40, device=None, gufo_bundle_run=None)
        fixture = ROOT / "skills/loom-benchmark/scripts/card/test/r9700/pkg"
        files = {"llm_config.json": uplift.load(fixture / "llm_config.json"),
                 "model.json": uplift.load(fixture / "model.json"),
                 "model.json.lock": uplift.load(fixture / "model.json.lock"),
                 "info.json": {"schema": "loom-card/3", "devices": {"strix-halo": {"gates": {}}}}}
        seen = []

        def job(request, *_args):
            shared = _args[-1]
            seen.append((request["device"], dict(shared)))
            if request["device"] == "radeon-r9700":
                request.update(preset="chat-r9700", baseline_execution={"context_capacity": 17408})
            else:
                request.update(preset="chat", baseline_execution={"context_capacity": 131072})
            return {"jobs": [{"steps": ["gates:staging:full"]}]}

        modes = {"strix-halo": ("uplift", None), "radeon-r9700": ("new", None)}
        with tempfile.TemporaryDirectory() as folder:
            args.output = Path(folder)
            with patch.object(uplift, "hub_json", return_value={"sha": "c" * 40}), patch.object(
                uplift, "pinned_card", side_effect=lambda repo, revision, name, **kwargs: files[name],
            ), patch.object(uplift, "job_document", side_effect=job), patch.object(
                uplift, "device_mode", side_effect=lambda info, slug, device, *a: modes[device],
            ):
                self.assertEqual(uplift.cmd_plan(args), 0)
        # The new pool GPU is planned first; the covered GPU then builds its preset too (one package).
        self.assertEqual(seen, [("radeon-r9700", {}), ("strix-halo", {"chat-r9700": {"context_capacity": 17408}})])

    def test_perf_seed_fixes_the_prompts(self):
        text = (ROOT / "skills/loom-benchmark/scripts/perf.py").read_text()
        self.assertIn('nonce = str(time.time()) if CLOCK else f"seed {a.seed or PERF_PROMPT_SET}"', text)
        script = (ROOT / ".github/scripts/devlab_perf.sh").read_text()
        self.assertNotIn("--seed", script.split("    perf)", 1)[1].split(";;", 1)[0])   # an uplift decodes the fixed prompt set too
        self.assertNotIn("--decode-32k-tokens 512", script)
        # Seeded prefill prompts of different sizes must not share a prefix (doc(1000) is a prefix of doc(2000)).
        self.assertIn('f"[{pnonce} {n} {i} ', text)

class CarriedCandidateTests(unittest.TestCase):
    """A package the kit of this commit cannot regenerate is uplifted with its own published programs."""

    def document(self, carried, generator=None):
        fixture = ROOT / "skills/loom-benchmark/scripts/card/test/r9700/pkg"
        model, lock = (uplift.load(fixture / name) for name in ("model.json", "model.json.lock"))
        cfg = {**uplift.load(fixture / "llm_config.json"), **({"generator": generator} if generator else {})}
        request = {"device": "strix-halo", "baseline_repo": "loom-fun/unsloth-Qwen3-0.6B-loom",
                   "baseline_revision": "c" * 40, "candidate_sdk_selector": "0.3.0"}
        info = {"devices": {"strix-halo": {"gates": {"compare": {"status": "pass"}},
                                           "performance": {"sessions": [{"metrics": {"decode": {"loom": 90}}}]}}}}
        with patch.object(uplift, "carried", return_value="hand-written kit" if carried else None):
            return request, uplift.job_document(request, model, cfg, info, lock)["jobs"][0]

    def test_listed_package_carries_the_published_programs(self):
        request, job = self.document(True)
        self.assertEqual(request["candidate_source"], "carried")
        self.assertTrue(job["carried"])
        self.assertNotIn("kernel_tests", request["expected_gates"])
        staging = {v["name"]: v for v in job["variants"]}["staging"]
        self.assertTrue(staging["carry"])
        self.assertEqual(staging["card"], f"{request['baseline_repo']}@{request['baseline_revision']}")
        self.assertEqual(staging["sdk"], "0.3.0")
        self.assertNotIn("build", staging)

    def test_a_modified_kit_stamp_alone_is_still_rebuilt(self):
        # unsloth-Qwen3.5-35B-A3B-loom says "modified": true but is built from this repo (fleet/manifest.json, CI)
        request, job = self.document(False, {"skills_commit": "9df25ce9" + "0" * 32, "kit": {"example": None, "modified": True}})
        self.assertNotIn("candidate_source", request)
        self.assertNotIn("carried", job)
        self.assertIn("kernel_tests", request["expected_gates"])
        self.assertIn("build", {v["name"]: v for v in job["variants"]}["staging"])

    def test_carried_list_names_only_packages_this_repo_cannot_build(self):
        listed = set(uplift.load(ROOT / "fleet/carried.json")["models"])
        self.assertEqual(listed, {"unsloth-Inkling-2-Mini-loom"})
        built = set(uplift.load(ROOT / "fleet/manifest.json")["models"]) | {
            e["repo"].split("/")[-1] for e in uplift.load(ROOT / ".github/nightly-models.json")["models"]}
        self.assertFalse(listed & built)
        self.assertIsNone(uplift.carried("unsloth-Qwen3.5-35B-A3B-loom"))
        self.assertTrue(uplift.carried("unsloth-Inkling-2-Mini-loom"))

    def test_measurement_stop_names_the_failing_step(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "measurement.log"
            log.write_text("== build staging: env ; build.py --draft dflash\n--draft dflash needs the drafter GGUF\n"
                           "FAIL: build staging\ndevlab_perf.sh: servers stopped\n")
            self.assertEqual(uplift.measurement_stop(log),
                             "DevLab measurement stopped: build staging. --draft dflash needs the drafter GGUF")
            self.assertIn("stopped before", uplift.measurement_stop(Path(folder) / "absent.log"))
            log.write_text("Traceback (most recent call last):\nAssertionError: preset chat-p1 needs another variant\n")
            self.assertEqual(uplift.measurement_stop(log),
                             "DevLab measurement stopped: AssertionError: preset chat-p1 needs another variant")


class PromptSetTests(unittest.TestCase):
    def test_rows_prompt_set(self):
        with tempfile.TemporaryDirectory() as t:
            perf = Path(t) / "perf_staging.jsonl"
            self.assertIsNone(uplift.rows_prompt_set(perf))
            perf.write_text('{"label": "a", "prompt_set": "p4"}\n{"session_end": "a"}\n{"label": "a", "prompt_set": "p4"}\n')
            self.assertEqual(uplift.rows_prompt_set(perf), "p4")
            perf.write_text('{"label": "a", "prompt_set": "p4"}\n{"label": "a"}\n')   # a clock row beside a p4 row
            self.assertEqual(uplift.rows_prompt_set(perf), "mixed")


if __name__ == "__main__":
    unittest.main()

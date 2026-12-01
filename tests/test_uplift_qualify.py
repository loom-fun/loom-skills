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
    def test_historical_stress_reproduces_device_geometry_and_keeps_normal_variants(self):
        for gpu, geometry, stress in (
            ("strix-halo", (262144, 4096), "final_cross_mode_determinism"),
            ("radeon-r9700", (36864, 4096), "final_strict_consistency"),
        ):
            job = {"steps": [], "variants": [{"name": "fun", "card": "org/ref"},
                                              {"name": "staging", "build": {}}]}
            uplift.add_historical_stress(job, {"cold_capacity", "feature_smoke", stress},
                                        "unsloth-gemma-4-26B-A4B-it-qat-loom", gpu)
            for base in ("fun", "staging"):
                name = base + "stress"
                entries = {v["name"]: v for v in job["variants"]}
                self.assertNotIn("execution", entries[base])
                self.assertEqual(entries[name]["execution"], {
                    "draft_depth": 0, "context_capacity": geometry[0], "prefill_capacity": geometry[1]})
                steps = [f"coldcapacity:{name}", f"func:{name}"]
                steps += ([f"determinism:{name}:1:5", f"determinism:{name}:4:5"] if gpu == "strix-halo"
                          else [f"consistency:{name}:5"])
                self.assertTrue(set(steps) <= set(job["steps"]))

    def test_stress_requires_every_prompt_and_same_program(self):
        rows = [{"rep": r, "prompt": p, "text": f"answer{p}"} for r in range(5) for p in range(4)]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for variant in ("fun", "funstress"):
                (out / f"programs_sha256_{variant}.txt").write_text("a" * 64)
                (out / f"sdk_{variant}.json").write_text('{"hrx_loom":"0.2.0"}')
            paths = [out / f"determinism_funstress_c{n}.jsonl" for n in (1, 4)]
            for path in paths:
                path.write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(uplift.historical_stress_gates(out, "fun")["final_cross_mode_determinism"], "pass")
            paths[0].write_text("\n".join(map(json.dumps, rows[:-1])))
            self.assertEqual(uplift.historical_stress_gates(out, "fun")["final_cross_mode_determinism"], "fail")
            (out / "programs_sha256_funstress.txt").write_text("b" * 64)
            with self.assertRaisesRegex(ValueError, "identity differs"):
                uplift.historical_stress_gates(out, "fun")

    def test_gated_long_decode_requires_counts_for_every_sample(self):
        request = {"draft_context_limit": 3500, "metric_sessions": 2}
        count = {"prompt_tokens": 32000, "accepted": 0, "proposed": 0}
        row = {"decode_tps_32k": 70, "samples": {"decode_32k": [70, 70]},
               "draft_counts": {"decode_tps_32k": [count, count]}}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            path = out / "perf_staging.jsonl"
            for samples, expected in (([count, count], True), ([count], False),
                                      ([count, dict(count, proposed=1)], False),
                                      ([count, dict(count, prompt_tokens=3000)], False)):
                row["draft_counts"]["decode_tps_32k"] = samples
                path.write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
                self.assertEqual(uplift.gated_long_decode(request, out), expected)
            path.write_text(json.dumps(row), encoding="utf-8")
            self.assertFalse(uplift.gated_long_decode(request, out))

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


if __name__ == "__main__":
    unittest.main()

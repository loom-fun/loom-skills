"""SDK uplift publication routes, immutable parents, and retry receipts."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

FLEET = Path(__file__).resolve().parents[1] / "fleet"
sys.path.insert(0, str(FLEET))
import uplift_publish as publish
from uplift_qualify import package_sha256

PROD = "loom-fun/unsloth-Example-UD-Q4_K_XL"
STAGE = PROD.replace("loom-fun", "loom-fun-staging")
BASELINE, STAGING, UPLOADED = "a" * 40, "b" * 40, "c" * 40
ENDPOINT = "https://huggingface.co"


def qualification(passed=True, available=True, **overrides):
    individual = overrides.pop("device_overrides", {})
    common = {
        "schema": 1,
        "baseline_repo": PROD,
        "baseline_revision": BASELINE,
        "baseline_sdk": "0.2.0.dev0",
        "candidate_sdk": "0.3.0",
        "generator_revision": "d" * 40,
        "staging_parent": STAGING,
        "candidate_programs_sha256": "e" * 64 if available else None,
        "candidate_package_sha256": "f" * 64 if available else None,
        "qualified_at": "2026-11-30T16:20:00Z",
        "run": "123",
        **overrides,
    }
    reports = {}
    for gpu, speed in zip(publish.QUALIFICATION_DEVICES, (135.0, 142.0)):
        failed = not passed and (gpu == "radeon-r9700" or not available)
        reports[gpu] = {
            **common,
            "verdict": "fail" if failed else "pass",
            "device": gpu,
            "gates": {"sampling": {"old": "pass", "new": "fail" if failed else "pass",
                                   "status": "regression" if failed else "pass"}},
            "metrics": {"decode": {"old": 140.0, "new": speed, "status": "pass"}},
            **individual.get(gpu, {}),
        }
    flat = {group: {f"{gpu}/{name}": row for gpu, report in reports.items() for name, row in report[group].items()}
            for group in ("gates", "metrics")}
    return {**common, **flat, "verdict": "pass" if passed else "fail", "device_results": reports}


class BenchmarkCardTests(unittest.TestCase):
    def test_compare_candidate_to_original_engine_sessions(self):
        source = {"kind": "devlab"}
        old_session = {"date": "2026-11-13", "source": "prior",
                       "metrics": {"decode": {"loom": 95, "baseline": 80}}}
        before = {"performance": {"sessions": [old_session], "baseline": {"name": "llama.cpp"},
                                  "baselines": {"vulkan": {"session": old_session}}},
                  "roofline": {"metrics": {"decode": {"ceiling": 120}}}}
        session = {"metrics": {"decode": {"loom": 100}}}
        dev = {"performance": {"sessions": [session]}}
        gpu = "strix-halo"
        record = {"verdict": "pass", "device_results": {gpu: {"metrics": {"decode": {"new": 100}}}}}
        old = {"devices": {gpu: before}, "sources": {"prior": source}}
        info = {"devices": {gpu: dev}, "sources": {}}
        publish.restore_comparisons(old, info, record)
        self.assertEqual(session["metrics"]["decode"], {"loom": 100, "baseline": 80,
                         "baseline_from": {"date": "2026-11-13", "source": "prior"}})
        self.assertEqual(dev["roofline"], before["roofline"])
        self.assertEqual(dev["performance"]["baselines"], before["performance"]["baselines"])
        self.assertEqual(info["sources"]["prior"], source)
        session["metrics"].clear()
        with self.assertRaises(publish.CardEvidenceError):
            publish.restore_comparisons(old, info, record)


class PublishTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.api = Mock(endpoint=ENDPOINT)
        self.head = self.enterContext(patch.object(publish, "head"))
        self.check = self.enterContext(patch.object(publish, "check_baseline"))
        self.verified = self.enterContext(patch.object(publish, "remote_files", return_value=(UPLOADED, {})))
        self.same = self.enterContext(patch.object(publish, "same_upload", side_effect=[False, True]))
        self.command = self.enterContext(patch.object(publish, "run_card"))
        self.issue = self.enterContext(patch.object(publish, "staging_issue", return_value={"number": 17}))
        self.close = self.enterContext(patch.object(publish, "close_issue", return_value=None))

    def upload_receipt(self, repo, parent):
        url = f"{ENDPOINT}/{repo}/commit/{UPLOADED}"
        self.api.upload_file.return_value = SimpleNamespace(oid=UPLOADED, commit_url=url)
        self.command.return_value = json.dumps({"repo": repo, "parent_commit": parent, "commit": UPLOADED, "url": url})

    def test_pass_tags_reviewed_baseline_before_direct_upload(self):
        self.head.side_effect = [(BASELINE, {}), (UPLOADED, {})]
        self.upload_receipt(PROD, BASELINE)
        refs = [SimpleNamespace(tags=[]), SimpleNamespace(tags=[SimpleNamespace(name="v0.2.0.dev0")])]
        self.api.list_repo_refs.side_effect = refs
        self.api.model_info.return_value = SimpleNamespace(sha=BASELINE)
        record = publish.qualification_record(qualification())
        result = {}
        publish.publish(self.api, self.temp, record, result)
        self.api.create_tag.assert_called_once_with(PROD, tag="v0.2.0.dev0", revision=BASELINE,
                                                    tag_message="Last card on Loom SDK v0.2.0.dev0")
        self.assertIn(BASELINE, self.command.call_args.args)
        self.assertIn("loom-fun", self.command.call_args.args)
        self.assertNotIn("loom-fun-staging", self.command.call_args.args)
        self.assertEqual(result["upload"]["commit"], UPLOADED)
        self.issue.assert_not_called()
        self.close.assert_called_once_with(record)

    def test_moved_production_does_not_tag_or_upload(self):
        self.head.return_value = UPLOADED, {}
        self.api.list_repo_refs.return_value.tags = []   # no prior-SDK tag on the baseline: not a promoted card's fix
        record = publish.qualification_record(qualification())
        with self.assertRaisesRegex(ValueError, "moved from reviewed parent"):
            publish.publish(self.api, self.temp, record, {})
        self.api.create_tag.assert_not_called()
        self.command.assert_not_called()

    def test_concurrent_staging_write_does_not_create_an_issue(self):
        self.head.side_effect = [(STAGING, {}), (BASELINE, {}), (BASELINE, {})]
        self.command.side_effect = RuntimeError("parent precondition failed")
        record = publish.qualification_record(qualification(passed=False))
        with self.assertRaisesRegex(RuntimeError, "parent precondition failed"):
            publish.publish(self.api, self.temp, record, {})
        self.issue.assert_not_called()
        self.api.create_tag.assert_not_called()

    def test_compile_failure_only_uploads_evidence_then_opens_issue(self):
        self.head.side_effect = [(STAGING, {}), (BASELINE, {}), (BASELINE, {}), (UPLOADED, {}), (BASELINE, {})]
        self.upload_receipt(STAGE, STAGING)
        record = publish.qualification_record(qualification(passed=False, available=False))
        publish.compose(None, self.temp / "card", self.temp / "published", record)
        result = {}
        publish.publish(self.api, self.temp / "published", record, result)
        self.api.upload_file.assert_called_once_with(
            repo_id=STAGE, path_or_fileobj=self.temp / "published/uplift.json", path_in_repo="uplift.json",
            commit_message="Qualify Loom SDK v0.3.0 (fail)", parent_commit=STAGING)
        self.assertEqual(result["issue"]["number"], 17)
        self.issue.assert_called_once_with(record, UPLOADED, ENDPOINT)
        self.api.create_tag.assert_not_called()
        self.command.assert_not_called()

    def test_retry_resumes_issue_after_a_staging_upload_without_reuploading(self):
        self.head.side_effect = [(UPLOADED, {}), (BASELINE, {}), (UPLOADED, {}), (BASELINE, {})]
        self.same.side_effect = [True]
        record = publish.qualification_record(qualification(passed=False, available=False))
        result = {}
        publish.publish(self.api, self.temp, record, result)
        self.assertTrue(result["upload"]["reconciled"])
        self.assertEqual(result["upload"]["commit"], UPLOADED)
        self.issue.assert_called_once_with(record, UPLOADED, ENDPOINT)
        self.api.upload_file.assert_not_called()
        self.command.assert_not_called()

    def test_failure_with_unexpected_remote_files_does_not_tag(self):
        self.head.return_value = BASELINE, {"README-extra.md": ("git", "x")}
        record = publish.qualification_record(qualification())
        with self.assertRaisesRegex(ValueError, "remote assets absent"):
            publish.publish(self.api, self.temp, record, {})
        self.api.create_tag.assert_not_called()

    def test_obsolete_generated_files_are_removed_in_the_same_cas_commit(self):
        self.head.side_effect = [(BASELINE, {"gen/old.loom": ("git", "x")}), (UPLOADED, {})]
        self.upload_receipt(PROD, BASELINE)
        self.api.list_repo_refs.return_value = SimpleNamespace(tags=[SimpleNamespace(name="v0.2.0.dev0")])
        self.api.model_info.return_value = SimpleNamespace(sha=BASELINE)
        (self.temp / "uplift.json").write_text("{}", encoding="utf-8")
        with patch.object(publish, "commit_bundle", return_value=self.api.upload_file.return_value) as bundle:
            publish.publish(self.api, self.temp, publish.qualification_record(qualification()), {})
        bundle.assert_called_once_with(self.api, PROD, self.temp, BASELINE, "Qualify Loom SDK v0.3.0 (pass)",
                                       ["gen/old.loom"])
        self.command.assert_not_called()


class ComposeTests(unittest.TestCase):
    def test_generated_card_keeps_only_measured_candidate_evidence(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            pkg = root / "package"
            shutil.copytree(publish.CARD / "test/r9700/pkg", pkg)
            (pkg / "tokenizer.json").write_text("{}", encoding="utf-8")
            cfg = publish.card_lib.load_json(pkg / "llm_config.json")
            cfg["sdk"] = {"hrx_loom": "0.3.0"}
            publish.card_lib.write_json(pkg / "llm_config.json", cfg)
            baseline = root / "old.json"
            publish.card_lib.write_json(baseline, {
                "schema": "loom-card/3",
                "repo": PROD,
                "card": {"license": "apache-2.0"},
                "sources": {"old": {"kind": "devlab", "run": "1", "url": None, "device": None, "hrx_loom": None}},
                "devices": {"strix-halo": {}, "gfx1152": {"gates": {"sampling": {
                    "status": "pass", "level": "full", "date": None, "source": "old", "detail": None}}}},
                "versions": {"card_generator": BASELINE},
            })
            api = Mock()
            asset = root / "asset.txt"
            asset.write_text("published companion asset\n", encoding="utf-8")
            api.hf_hub_download.side_effect = lambda _repo, name, **_kw: str(baseline if name == "info.json" else asset)
            record = publish.qualification_record(qualification(
                passed=False, candidate_programs_sha256=publish.card_lib.programs_sha256(pkg),
                candidate_package_sha256=package_sha256(pkg), memory_bytes=34_000_000_000,
            ))
            out = root / "out"
            files = {"docs/asset.txt": ("git", "a"), "gen/retired.loom": ("git", "b")}
            with patch.object(publish, "remote_files", return_value=(STAGING, files)):
                publish.compose(api, pkg, out, record)
            info = publish.card_lib.load_json(out / "info.json")
            self.assertEqual(info["repo"], STAGE)
            self.assertEqual(info["devices"]["gfx1152"], {"state": "not_measured"})
            self.assertEqual(info["devices"]["strix-halo"]["gates"]["sampling"]["status"], "pass")
            self.assertEqual(info["devices"]["strix-halo"]["performance"]["sessions"][0]["metrics"]["decode"]["loom"], 135)
            self.assertEqual(info["devices"]["radeon-r9700"]["gates"]["sampling"]["status"], "fail")
            self.assertEqual(info["devices"]["radeon-r9700"]["performance"]["sessions"][0]["metrics"]["decode"]["loom"], 142)
            self.assertEqual(publish.card_lib.load_json(out / "uplift.json"), record)
            self.assertEqual((out / "docs/asset.txt").read_bytes(), asset.read_bytes())
            self.assertFalse((out / "gen/retired.loom").exists())
            self.assertEqual((out / "model.json").read_bytes(), (pkg / "model.json").read_bytes())

    def test_missing_package_digests_cannot_pass(self):
        with self.assertRaises(ValueError):
            publish.qualification_record(qualification(available=False))

    def test_single_device_cannot_publish(self):
        evidence = qualification()
        del evidence["device_results"]["radeon-r9700"]
        with self.assertRaisesRegex(ValueError, "requires qualification reports"):
            publish.qualification_record(evidence)

    def test_production_requires_matching_candidate_on_both_devices(self):
        evidence = qualification(device_overrides={"radeon-r9700": {"candidate_package_sha256": "0" * 64}})
        with self.assertRaisesRegex(ValueError, "both devices to pass the same candidate"):
            publish.qualification_record(evidence)

    def test_one_successful_build_can_stage_a_package(self):
        evidence = qualification(passed=False, device_overrides={"radeon-r9700": {
            "candidate_programs_sha256": None, "candidate_package_sha256": None}})
        record = publish.qualification_record(evidence)
        self.assertTrue(record["candidate_available"])
        self.assertEqual(record["target_repo"], STAGE)


class IssueTests(unittest.TestCase):
    def test_existing_issue_survives_retry(self):
        record = publish.qualification_record(qualification(passed=False, available=False))
        marker = f"<!-- loom-uplift {PROD} v0.3.0 -->\n<!-- qualification {record['qualification_sha256']} -->"
        issue = {"number": 17, "html_url": "https://github.com/loom-fun/loom-skills/issues/17", "body": marker}
        with patch.object(publish, "gh_api", side_effect=[
            [{"number": 3, "title": "Uplift to SDK v0.3.0"}],
            [issue],
        ]) as gh:
            receipt = publish.staging_issue(record, UPLOADED, ENDPOINT)
        self.assertEqual(gh.call_count, 2)
        self.assertEqual(receipt, {"number": 17, "url": issue["html_url"], "milestone": 3})

    def test_production_pass_closes_only_matching_issue(self):
        record = publish.qualification_record(qualification())
        issue = {"number": 17, "state": "open", "body": publish.issue_marker(record),
                 "html_url": "https://github.com/loom-fun/loom-skills/issues/17"}
        with patch.object(publish, "gh_api", side_effect=[
            [{"number": 3, "title": "Uplift to SDK v0.3.0"}],
            [{"number": 16, "state": "open", "body": "unrelated"}, issue],
            {**issue, "state": "closed"},
        ]) as gh:
            receipt = publish.close_issue(record)
        gh.assert_called_with("repos/loom-fun/loom-skills/issues/17", {"state": "closed", "state_reason": "completed"},
                              "PATCH")
        self.assertEqual(receipt["state"], "closed")


try:
    import huggingface_hub  # noqa: F401
except ImportError:
    huggingface_hub = None


@unittest.skipUnless(huggingface_hub, "huggingface_hub not installed (the publish job installs it)")
class PriorTagTests(unittest.TestCase):
    """An existing prior-SDK tag on an earlier same-SDK commit of the baseline's history is accepted."""

    def api(self, tag_sha, history, sdk_at):
        from types import SimpleNamespace
        return SimpleNamespace(
            list_repo_refs=lambda repo: SimpleNamespace(tags=[SimpleNamespace(name="v0.2.0")]),
            model_info=lambda repo, revision: SimpleNamespace(sha=tag_sha),
            list_repo_commits=lambda repo, revision: [SimpleNamespace(commit_id=c) for c in history],
            create_tag=lambda *a, **k: None)

    def run_tag(self, api, sdk_at, files=("llm_config.json",)):
        from huggingface_hub.errors import EntryNotFoundError
        record = {"baseline_repo": "loom-fun/m", "baseline_revision": "b" * 40, "baseline_sdk": "0.2.0"}

        def read(api, repo, name, rev):
            if name not in files:
                raise EntryNotFoundError(name)
            return {"sdk": {"hrx_loom": sdk_at}} if sdk_at else {}
        with patch.object(publish, "read_remote", read):
            return publish.ensure_tag(api, record, create=True)

    def test_tag_on_an_earlier_same_sdk_commit_is_kept(self):
        api = self.api("a" * 40, ["b" * 40, "a" * 40], "0.2.0")
        self.assertEqual(self.run_tag(api, "0.2.0"), "v0.2.0")

    def test_catalog_package_and_pinless_config_are_read_like_the_baseline(self):
        api = self.api("a" * 40, ["b" * 40, "a" * 40], "0.2.0")
        self.assertEqual(self.run_tag(api, "0.2.0", files=("catalog.json",)), "v0.2.0")
        with patch.object(publish.sdk_pin, "DEFAULT_PIN", {"hrx_loom": "0.2.0"}):
            self.assertEqual(self.run_tag(api, None), "v0.2.0")

    def test_tag_without_a_package_config_is_refused(self):
        with self.assertRaisesRegex(ValueError, "points to"):
            self.run_tag(self.api("a" * 40, ["b" * 40, "a" * 40], "0.2.0"), "0.2.0", files=())

    def test_tag_outside_the_history_or_on_another_sdk_is_refused(self):
        with self.assertRaisesRegex(ValueError, "points to"):
            self.run_tag(self.api("c" * 40, ["b" * 40, "a" * 40], "0.2.0"), "0.2.0")
        with self.assertRaisesRegex(ValueError, "points to"):
            self.run_tag(self.api("a" * 40, ["b" * 40, "a" * 40], "0.1.0"), "0.1.0")



@unittest.skipUnless(huggingface_hub, "huggingface_hub not installed (the publish job installs it)")
class PromotedFixTests(unittest.TestCase):
    """A card already promoted to the candidate SDK is replaced by a package qualified against the tagged prior card."""

    record = {"baseline_repo": "loom-fun/m", "baseline_revision": "a" * 40, "baseline_sdk": "0.2.0", "candidate_sdk": "0.3.0"}

    def api(self, tag_sha="a" * 40, history=("c" * 40, "a" * 40)):
        return SimpleNamespace(
            list_repo_refs=lambda repo: SimpleNamespace(tags=[SimpleNamespace(name="v0.2.0")]),
            model_info=lambda repo, revision: SimpleNamespace(sha=tag_sha),
            list_repo_commits=lambda repo, revision: [SimpleNamespace(commit_id=c) for c in history])

    def check(self, api, current_sdk):
        with patch.object(publish, "read_remote", lambda api, repo, name, rev: {"sdk": {"hrx_loom": current_sdk}}):
            return publish.promoted_fix(api, self.record, "c" * 40)

    def test_promoted_card_on_the_candidate_sdk_is_replaced(self):
        self.assertTrue(self.check(self.api(), "0.3.0"))

    def test_anything_else_is_not_a_promoted_fix(self):
        self.assertFalse(self.check(self.api(), "0.2.0"))                      # production still on the old SDK
        self.assertFalse(self.check(self.api(tag_sha="b" * 40), "0.3.0"))      # baseline is not the tagged card
        self.assertFalse(self.check(self.api(history=("c" * 40,)), "0.3.0"))   # baseline not in production's history


if __name__ == "__main__":
    unittest.main()

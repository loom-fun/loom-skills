"""Run the outstanding R9700 check on the two published revisions of Qwen3.5 35B."""
import os
from pathlib import Path
import sys

import uplift_qualify as uplift

REPO = "loom-fun/unsloth-Qwen3.5-35B-A3B-loom"
OLD = "89e9db91429a851ccf55e5f31f3c81d1c3b7bea4"
STAGED = REPO.replace("loom-fun/", "loom-fun-staging/")
NEW = "8850e12e8441e965d265b6977ad36ce67ff58cc9"


def prepare():
    matrix = uplift.load(Path("plan/matrix.json"))
    assert {r["device"] for r in matrix["include"]} == {"strix-halo", "radeon-r9700"}
    matrix["include"] = [row for row in matrix["include"] if row["device"] == "radeon-r9700"]
    uplift.write(Path("plan/matrix.json"), matrix)
    config = uplift.pinned_card(STAGED, NEW, "llm_config.json")
    for row in matrix["include"]:
        plan = Path("plan") / row["device"]
        uplift.write(plan / "candidate_pin.json", config["sdk"])
        document = uplift.load(plan / "experiment.json")
        # Check the failing capability before spending GPU time on performance.
        job = document["jobs"][0]
        job["steps"].remove("func:staging")
        job["steps"] = [s for s in job["steps"] if s not in ("ktest:fun", "ktest:staging")]
        job["steps"] = ["func:staging", "ktest:fun", "ktest:staging", *job["steps"]]
        for variant in document["jobs"][0]["variants"]:
            before = variant["name"].startswith("fun")
            for key in ("build", "build_args", "preset_execution"):
                variant.pop(key, None)
            variant["card"] = f"{REPO}@{OLD}" if before else f"{STAGED}@{NEW}"
            variant["sdk"] = "card" if before else "0.3.0"
        if row["device"] == "radeon-r9700":
            for original in ("fun", "staging"):
                oracle = next(v.copy() for v in job["variants"] if v["name"] == original)
                oracle["name"] = original + "oracle"
                oracle["execution"] = {"context_capacity": 8192, "prefill_capacity": 512, "max_tokens": 256}
                job["variants"].append(oracle)
                job["steps"] = ["logits:" + oracle["name"] if s == "logits:" + original else s for s in job["steps"]]
        uplift.write(plan / "experiment.json", document)


def collect(out):
    gpu = os.environ["UPLIFT_DEVICE"]
    plan = Path("plan") / gpu
    request = uplift.load(plan / "request.json")
    failure = uplift.registration_failure(out)
    if failure:
        result = {**request, "candidate_revision": NEW, "registration_failure": failure, "verdict": "fail"}
        uplift.write(out.parent / "production-comparison.json", result)
        print(failure)
        return True
    for variant, revision in (("fun", OLD), ("funnd", OLD), ("staging", NEW), ("stagingnd", NEW)):
        repo = REPO if revision == OLD else STAGED
        if (out / f"card_revision_{variant}.txt").read_text().strip() != f"{repo}@{revision}":
            raise ValueError(f"{variant} did not use its pinned production revision")
        pin = "baseline_pin" if revision == OLD else "candidate_pin"
        uplift.validate_install(uplift.load(out / f"sdk_{variant}.json"), uplift.load(plan / f"{pin}.json"))
    for variant, revision in (("fun", OLD), ("staging", NEW)):
        served = uplift.load(out / f"model_{variant}.json")
        production = uplift.pinned_card(REPO if revision == OLD else STAGED, revision, "model.json")
        preset = uplift.preset_name(production, gpu)
        if uplift.preset_name(served, gpu) != preset or served["presets"][preset]["execution"] != production["presets"][preset]["execution"]:
            raise ValueError(f"{variant} differs from the pinned {gpu} preset")
    runner, gates, metrics = uplift.compare(request, out)
    acceptance = metrics.get("acceptance:decode_32k", {})
    if acceptance.get("status") == "missing" and acceptance.get("old") == 0 and acceptance.get("new") is None:
        long_rows = [row for row in uplift.read_rows(out / "perf_staging.jsonl") if row.get("decode_tps_32k", 0) > 0]
        measured = []
        for row in long_rows:
            snaps = row.get("draft_counter_snapshots", {}).get("decode_tps_32k", [])
            measured.append(bool(snaps) and all(sample["completion_tokens"] >= 64 and all(
                field in sample["before"] and field in sample["after"]
                and sample["before"][field] == sample["after"][field]
                for field in ("draft_proposed_tokens", "draft_accepted_inputs")) for sample in snaps))
        if len(measured) >= request["metric_sessions"] and all(measured):
            acceptance.update(status="no_proposals", note="Verified zero candidate proposals in every measured long decode.")
    if gpu == "radeon-r9700":
        checks = []
        for original, revision, repo in (("fun", OLD, REPO), ("staging", NEW, STAGED)):
            oracle = original + "oracle"
            path = out / f"logits_{oracle}.json"
            observed = uplift.load(path).get("verdict") if path.is_file() else None
            if (out / f"card_revision_{oracle}.txt").read_text().strip() != f"{repo}@{revision}":
                raise ValueError("Logits fixture used the wrong card")
            actual = uplift.load(out / f"model_{oracle}.json")["presets"][request["preset"]]["execution"]
            cardinal = uplift.pinned_card(repo, revision, "model.json")["presets"][request["preset"]]["execution"]
            if actual != {**cardinal, "context_capacity": 8192, "prefill_capacity": 512, "max_tokens": 256}:
                raise ValueError("Invalid logits fixture")
            checks.append({"PASS":"pass","FAIL":"fail"}.get(observed))
        gates["logits"] = {**uplift.gate_row(*checks), "fixture_context":8192, "native_context":56320}
    failures = [k for group in (gates, metrics) for k, row in group.items() if row["status"] in ("missing", "regression")]
    result = {**request, "candidate_revision": NEW, "runner": runner, "gates": gates, "metrics": metrics,
              "candidate_programs_sha256": (out / "programs_sha256_staging.txt").read_text().strip(),
              "qualified_at": uplift.datetime.now(uplift.timezone.utc).isoformat(timespec="seconds"),
              "verdict": "fail" if failures else "pass"}
    uplift.write(out.parent / "production-comparison.json", result)
    print(result["verdict"], failures)
    return bool(failures)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        sys.exit(collect(Path(sys.argv[1])))

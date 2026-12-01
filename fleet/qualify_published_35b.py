"""Run the outstanding R9700 check on the two published revisions of Qwen3.5 35B."""
import os
from pathlib import Path
import sys

import uplift_qualify as uplift

REPO = "loom-fun/unsloth-Qwen3.5-35B-A3B-loom"
OLD = "89e9db91429a851ccf55e5f31f3c81d1c3b7bea4"
STAGED = REPO.replace("loom-fun/", "loom-fun-staging/")
NEW = "195b246bcada22b9372aa3ff735dda4af77c69c4"


def prepare():
    matrix = uplift.load(Path("plan/matrix.json"))
    assert {r["device"] for r in matrix["include"]} == {"strix-halo", "radeon-r9700"}
    config = uplift.pinned_card(STAGED, NEW, "llm_config.json")
    for row in matrix["include"]:
        plan = Path("plan") / row["device"]
        uplift.write(plan / "candidate_pin.json", config["sdk"])
        document = uplift.load(plan / "experiment.json")
        job = document["jobs"][0]
        job["steps"] = ["sampling-contract:fun", "sampling-contract:staging"] + [
            step for _ in range(3) for step in ("perf:fun:1:long", "perf:staging:1:long")]
        for variant in document["jobs"][0]["variants"]:
            before = variant["name"].startswith("fun")
            for key in ("build", "build_args", "preset_execution"):
                variant.pop(key, None)
            variant["card"] = f"{REPO}@{OLD}" if before else f"{STAGED}@{NEW}"
            variant["sdk"] = "card" if before else "0.3.0"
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
    summary = uplift.load(out / "summary.json")
    result = {**request, "candidate_revision": NEW, "runner": summary["runner"], "variants": {}}
    ok = True
    for variant in ("fun", "staging"):
        samples = []
        for row in uplift.read_rows(out / f"perf_{variant}.jsonl"):
            for sample in row.get("draft_counter_snapshots", {}).get("decode_tps_32k", []):
                required = {"draft_proposed_tokens", "draft_accepted_inputs"}
                if any(not required.issubset(sample[endpoint]) for endpoint in ("before", "after")):
                    samples.append({"unavailable": sample})
                    ok = False
                    continue
                counters = {key: sample["after"][key] - sample["before"][key] for key in
                            ("draft_proposed_tokens", "draft_accepted_inputs")}
                proposed, accepted = counters["draft_proposed_tokens"], counters["draft_accepted_inputs"]
                assert 0 <= accepted <= proposed and sample["completion_tokens"] >= 64
                samples.append({**counters, "acceptance": accepted / proposed if proposed else None})
        sampling = summary["results"][f"sampling-contract:{variant}"]
        result["variants"][variant] = {"sampling": sampling, "32k_draft_counters": samples}
        ok &= sampling == "PASS" and len(samples) >= 3
    uplift.write(out.parent / "supplemental-results.json", result)
    print(result["variants"])
    return not ok


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        sys.exit(collect(Path(sys.argv[1])))

"""Run the outstanding R9700 check on the two published revisions of Qwen3.5 35B."""
from pathlib import Path
import sys

import uplift_qualify as uplift

REPO = "loom-fun/unsloth-Qwen3.5-35B-A3B-loom"
OLD = "89e9db91429a851ccf55e5f31f3c81d1c3b7bea4"
NEW = "8409f1120b1f45df5e060d2b86859287f4039c0c"
GPU = "radeon-r9700"
PLAN = Path("plan") / GPU


def prepare():
    matrix = uplift.load(Path("plan/matrix.json"))
    matrix["include"] = [r for r in matrix["include"] if r["device"] == GPU]
    if len(matrix["include"]) != 1:
        raise ValueError(f"{GPU} qualification could not be planned")
    uplift.write(Path("plan/matrix.json"), matrix)
    config = uplift.pinned_card(REPO, NEW, "llm_config.json")
    uplift.write(PLAN / "candidate_pin.json", config["sdk"])
    document = uplift.load(PLAN / "experiment.json")
    for variant in document["jobs"][0]["variants"]:
        before = variant["name"].startswith("fun")
        for key in ("build", "build_args", "preset_execution"):
            variant.pop(key, None)
        variant["card"] = f"{REPO}@{OLD if before else NEW}"
        variant["sdk"] = "card" if before else "0.3.0"
    uplift.write(PLAN / "experiment.json", document)


def collect(out):
    request = uplift.load(PLAN / "request.json")
    for variant, revision in (("fun", OLD), ("funnd", OLD), ("staging", NEW), ("stagingnd", NEW)):
        if (out / f"card_revision_{variant}.txt").read_text().strip() != f"{REPO}@{revision}":
            raise ValueError(f"{variant} did not use its pinned production revision")
        pin = "baseline_pin" if revision == OLD else "candidate_pin"
        uplift.validate_install(uplift.load(out / f"sdk_{variant}.json"), uplift.load(PLAN / f"{pin}.json"))
    for variant, revision in (("fun", OLD), ("staging", NEW)):
        served = uplift.load(out / f"model_{variant}.json")
        production = uplift.pinned_card(REPO, revision, "model.json")
        if uplift.preset_name(served, GPU) != "chat-r9700" or served["presets"]["chat-r9700"]["execution"] != production["presets"]["chat-r9700"]["execution"]:
            raise ValueError(f"{variant} differs from the production R9700 preset")
    runner, gates, metrics = uplift.compare(request, out)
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

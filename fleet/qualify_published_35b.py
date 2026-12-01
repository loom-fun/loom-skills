"""Run the outstanding R9700 check on the two published revisions of Qwen3.5 35B."""
import os
from pathlib import Path
import sys

import uplift_qualify as uplift

REPO = "loom-fun/unsloth-Qwen3.5-35B-A3B-loom"
OLD = "89e9db91429a851ccf55e5f31f3c81d1c3b7bea4"
STAGED = REPO.replace("loom-fun/", "loom-fun-staging/")
NEW = "f3f683ce9ca2edbbe65477ab388cbaf69f7cb000"


def prepare():
    matrix = uplift.load(Path("plan/matrix.json"))
    assert {r["device"] for r in matrix["include"]} == {"strix-halo", "radeon-r9700"}
    matrix["include"] = [r for r in matrix["include"] if r["device"] == "radeon-r9700"]
    uplift.write(Path("plan/matrix.json"), matrix)
    config = uplift.pinned_card(STAGED, NEW, "llm_config.json")
    for row in matrix["include"]:
        plan = Path("plan") / row["device"]
        uplift.write(plan / "candidate_pin.json", config["sdk"])
        document = uplift.load(plan / "experiment.json")
        job = document["jobs"][0]
        job["steps"] = ["logits:fun", "logits:staging"]
        job["variants"] = [v for v in job["variants"] if v["name"] in ("fun", "staging")]
        for variant in document["jobs"][0]["variants"]:
            before = variant["name"].startswith("fun")
            for key in ("build", "build_args", "preset_execution"):
                variant.pop(key, None)
            variant["card"] = f"{REPO}@{OLD}" if before else f"{STAGED}@{NEW}"
            variant["sdk"] = "card" if before else "0.3.0"
            variant["execution"] = {"context_capacity": 8192, "prefill_capacity": 512, "max_tokens": 256}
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
    result = {"device": gpu, "candidate_revision": NEW, "baseline_revision": OLD, "variants": {},
              "fixture": "Gufo host logits, six prompts and 32 generated tokens; both native 56320-token presets were tested separately."}
    for variant, revision in (("fun", OLD), ("staging", NEW)):
        repo = REPO if revision == OLD else STAGED
        if (out / f"card_revision_{variant}.txt").read_text().strip() != f"{repo}@{revision}":
            raise ValueError(f"{variant} did not use its pinned production revision")
        served = uplift.load(out / f"model_{variant}.json")
        production = uplift.pinned_card(REPO if revision == OLD else STAGED, revision, "model.json")
        preset = uplift.preset_name(production, gpu)
        expected = {**production["presets"][preset]["execution"], "context_capacity": 8192, "prefill_capacity": 512, "max_tokens": 256}
        if uplift.preset_name(served, gpu) != preset or served["presets"][preset]["execution"] != expected:
            raise ValueError(f"{variant} differs from the pinned {gpu} preset")
        path = out / f"logits_{variant}.json"
        result["variants"][variant] = {"execution": expected, "result": uplift.load(path) if path.is_file() else {"verdict": "MISSING"}}
    uplift.write(out.parent / "logits-fixture.json", result)
    return any(v["result"]["verdict"] != "PASS" for v in result["variants"].values())


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        sys.exit(collect(Path(sys.argv[1])))

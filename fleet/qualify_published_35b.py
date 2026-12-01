"""Run the outstanding R9700 check on the two published revisions of Qwen3.5 35B."""
import os
import re
from pathlib import Path
import sys

import uplift_qualify as uplift

REPO = "loom-fun/unsloth-Qwen3.5-35B-A3B-loom"
OLD = "89e9db91429a851ccf55e5f31f3c81d1c3b7bea4"
STAGED = REPO.replace("loom-fun/", "loom-fun-staging/")
NEW = "e0c5da71da9a585c98829f15bba0616d9ad42d67"


def prepare():
    matrix = uplift.load(Path("plan/matrix.json"))
    assert {r["device"] for r in matrix["include"]} == {"strix-halo", "radeon-r9700"}
    matrix["include"] = [row for row in matrix["include"] if row["device"] == "strix-halo"]
    uplift.write(Path("plan/matrix.json"), matrix)
    config = uplift.pinned_card(STAGED, NEW, "llm_config.json")
    for row in matrix["include"]:
        plan = Path("plan") / row["device"]
        uplift.write(plan / "candidate_pin.json", config["sdk"])
        document = uplift.load(plan / "experiment.json")
        job = document["jobs"][0]
        job["steps"] = ["ktest:fun", "ktest:staging"]
        job["variants"] = [v for v in job["variants"] if v["name"] in ("fun", "staging")]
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
    result = {"device": gpu, "candidate_revision": NEW, "baseline_revision": OLD, "variants": {},
              "fixture": "Historical kernel test kit dc0c41f0d9891c22906116c497dacb9616095def"}
    for variant, revision in (("fun", OLD), ("staging", NEW)):
        repo = REPO if revision == OLD else STAGED
        if (out / f"card_revision_{variant}.txt").read_text().strip() != f"{repo}@{revision}":
            raise ValueError(f"{variant} did not use its pinned production revision")
        served = uplift.load(out / f"model_{variant}.json")
        production = uplift.pinned_card(REPO if revision == OLD else STAGED, revision, "model.json")
        preset = uplift.preset_name(production, gpu)
        if served["presets"][preset] != production["presets"][preset]:
            raise ValueError(f"{variant} differs from its pinned preset")
        path = out / f"ktest_{variant}.log"
        logs = path.read_text() if path.is_file() else ""
        totals = re.findall(r"^(\d+)/(\d+) passed", logs, re.M)
        result["variants"][variant] = {"counts": totals, "preset": preset}
    uplift.write(out.parent / "kernel-fixture.json", result)
    return any(not v["counts"] or any(int(a) != int(b) or int(a) < 1 for a, b in v["counts"]) for v in result["variants"].values())


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        sys.exit(collect(Path(sys.argv[1])))

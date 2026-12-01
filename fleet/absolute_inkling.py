"""Collect absolute qualification of the original SDK 0.3 Inkling package on both GPUs."""
import json
import os
from pathlib import Path
import sys
import statistics

import uplift_qualify as uplift

REPO = "loom-fun/unsloth-Inkling-2-Mini-loom-r9700"
REV = "661b934ab4b065350837a91e47db2a2591d83e3b"


def plan():
    cfg, model, info, lock = (uplift.pinned_card(REPO, REV, n) for n in (
        "llm_config.json", "model.json", "info.json", "model.json.lock"))
    assert cfg["sdk"]["hrx_loom"] == "0.3.0"
    card = uplift.card_lib
    info = card.normalize(info)
    facts = card.package_facts({"model": model, "cfg": cfg, "lock": lock})
    matrix = []
    for gpu in uplift.DEVICES:
        req = {"baseline_repo": REPO, "baseline_revision": REV, "baseline_sdk": "0.3.0",
               "candidate_sdk_selector": "0.3.0", "device": gpu}
        view = card.gpu_view(info, gpu)
        metrics = card.card_metrics(view)
        req["expected_metrics"] = sorted(k for k, (v, _) in metrics.items() if v.get("loom") is not None and k != "spec_acceptance")
        req["expected_gates"] = sorted(uplift.CORE_GATES | {k for k, v in view["gates"].items() if v.get("status") == "pass"})
        pin = f"{REPO}@{REV}"
        runner = "r9700" if gpu == "radeon-r9700" else "strix"
        mem = card.gpu_memory(info, facts["memory_bytes"], gpu)
        assert mem and mem > 0
        steps = ["sampling-contract:fun"]
        job = {"name": uplift.JOB, "card": pin, "runner": runner, "memory_bytes": mem, "sdk": "0.3.0",
               "steps": steps, "variants": [{"name": "fun", "card": pin, "sdk": "card"},
                                            {"name": "funnd", "card": pin, "sdk": "card", "execution": {"draft_depth": 0}}]}
        d = {"runner": runner, "memory_bytes": mem, "card": pin, "kit": None,
             "llamacpp": "b1384", "llama_spec": "--jinja", "jobs": [job]}
        root = Path("plan") / gpu
        uplift.write(root / "experiment.json", d)
        uplift.write(root / "request.json", req)
        matrix.append({"device": gpu, "labels": json.dumps(uplift.card_lib.registry.device(gpu)["runner"]["labels"]), "needs_bundle": False})
    uplift.write(Path("plan/matrix.json"), {"include": matrix})


def collect(out):
    gpu = os.environ["UPLIFT_DEVICE"]
    assert (out / "card_revision.txt").read_text().strip() == f"{REPO}@{REV}"
    summary = uplift.load(out / "summary.json")
    report = {"device": gpu, "repo": REPO, "revision": REV, "runner": summary["runner"],
              "sdk": "0.3.0", "explicit_sampling_contract": summary["results"]["sampling-contract:fun"],
              "checks": (out / "sampling_contract_fun.log").read_text().splitlines()}
    uplift.write(out.parent / "sampling-contract.json", report)
    print(json.dumps(report))
    return report["explicit_sampling_contract"] != "PASS"


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        plan()
    else:
        sys.exit(collect(Path(sys.argv[1])))

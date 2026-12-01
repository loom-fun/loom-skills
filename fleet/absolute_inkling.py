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
        n, reps = card.sampling_plan(metrics["decode"][0]["loom"], 120)
        streams = 4 if reps > 1 else 2
        steps = [f"perf:fun:{reps}"] * n + [f"perf:fun:{reps}:long"] * n + ["c4:funnd"] * streams
        steps += ["func:fun", "ktest:fun", "gates:fun:full"]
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
    req = uplift.load(Path("plan") / gpu / "request.json")
    report = {"device": gpu, "repo": REPO, "revision": REV,
              "sdk": "0.3.0", "comparison_available": False, "absolute_pass": False}
    try:
        assert (out / "card_revision.txt").read_text().strip() == f"{REPO}@{REV}"
        summary = uplift.load(out / "summary.json")
        gates = uplift.read_gates(out, "fun", summary["results"])
        metrics, _ = uplift.read_metrics(out, "fun")
        report["gates"] = gates
        report["metrics"] = {k: statistics.median(v) for k, v in metrics.items() if v}
        required = set(req["expected_gates"])
        report["missing_or_failed_gates"] = sorted(k for k in required if gates.get(k) != "pass")
        report["missing_metrics"] = sorted(k for k in req["expected_metrics"] if not metrics.get(k))
        report["absolute_pass"] = not (report["missing_or_failed_gates"] or report["missing_metrics"])
    except (KeyError, ValueError, OSError, AssertionError) as exc:
        report["error"] = repr(exc)
    uplift.write(out.parent / "absolute-qualification.json", report)
    print(json.dumps(report))
    return not report["absolute_pass"]


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        plan()
    else:
        sys.exit(collect(Path(sys.argv[1])))

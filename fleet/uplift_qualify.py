#!/usr/bin/env python3
"""Plan and read a single published-model SDK uplift on AMD DevLab Dispatch."""

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
for directory in (
    ROOT / ".github/scripts",
    ROOT / "skills/loom-benchmark/scripts/card",
    ROOT / "skills/loom-setup/scripts",
):
    sys.path.insert(0, str(directory))

import ab_jobs
import card_lib
from build_fleet import normalize as normalize_program
from make_info import acceptance as gate_acceptance, loom_sessions, read_rows
from publish_package import portable_config
import sdk_package
import sdk_pin


SHA = re.compile(r"[0-9a-f]{40}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
SDK = re.compile(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\Z")
THRESHOLD = 10
JOB = "sdk-uplift"
DEVICES = ("strix-halo", "radeon-r9700")
CARD_FILES = {"README.md", "info.json", "REPORT.md", ".gitattributes", "uplift.json"}
CORE_GATES = {"compile", "golden", "compare", "sampling", "consistency", "context_admit", "functional:chat", "kernel_tests"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value, *, sort_keys=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=sort_keys, allow_nan=False) + "\n", encoding="utf-8")


def hub_json(path, allow_absent=False):
    # Authentication distinguishes absent staging repositories (404) from anonymous 401s.
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        with urlopen(Request("https://huggingface.co/" + path, headers=headers), timeout=60) as response:
            return json.load(response)
    except HTTPError as error:
        if allow_absent and error.code == 404:
            return None
        raise


def pinned_card(repo, revision, name, allow_absent=False):
    return hub_json(f"{repo}/resolve/{revision}/{name}", allow_absent=allow_absent)


def environment_identity():
    repository = os.environ.get("GITHUB_REPOSITORY")
    run_id = os.environ.get("GITHUB_RUN_ID")
    if repository and run_id:
        return {"run": run_id, "run_url": f"https://github.com/{repository}/actions/runs/{run_id}"}
    return {"run": None, "run_url": None}


def model_request(args):
    if not REPO.fullmatch(args.repo) or not args.repo.startswith("loom-fun/") or ".." in args.repo or "--" in args.repo:
        raise ValueError("baseline repo must be a production loom-fun model")
    if not SHA.fullmatch(args.revision):
        raise ValueError("baseline revision must be a full 40-character Git commit")
    if not SHA.fullmatch(args.generator_revision):
        raise ValueError("generator revision must be a full 40-character Git commit")
    if not SDK.fullmatch(args.candidate_sdk):
        raise ValueError("candidate SDK must be a released PyPI version X.Y.Z")
    staging_repo = "loom-fun-staging/" + args.repo.split("/")[-1]
    head = hub_json(f"api/models/{staging_repo}", allow_absent=True)
    parent = head["sha"] if head is not None else None
    if parent is not None and not SHA.fullmatch(parent):
        raise ValueError(f"{staging_repo}: missing immutable staging HEAD")
    return {
        "schema": 1,
        "baseline_repo": args.repo,
        "baseline_revision": args.revision,
        "baseline_sdk": None,
        "baseline_sdk_selector": None,
        "candidate_sdk": args.candidate_sdk.split(":")[-1],
        "candidate_sdk_selector": args.candidate_sdk,
        "generator_revision": args.generator_revision,
        "staging_repo": staging_repo,
        "staging_parent": parent,
        "job": JOB,
        **environment_identity(),
    }


def preset_name(model, device):
    default = next(iter(model["presets"]))
    suffix = card_lib.registry.device(device).get("preset_suffix")
    # The perf runner uses the device's registered alternate when the card carries one.
    alternate = f"{default}{suffix}" if suffix else default
    return alternate if alternate in model["presets"] else default


def job_document(request, model, cfg, info, lock, bundle_run=None):
    gpu = request["device"]
    org, slug = request["baseline_repo"].split("/")
    revision = request["baseline_revision"]
    view = card_lib.gpu_view(info, gpu)
    metrics = card_lib.card_metrics(view)
    decode = metrics.get("decode", ({}, {}))[0].get("loom")
    previous = {name for name, evidence in view["gates"].items()
                if (evidence if isinstance(evidence, str) else evidence.get("status", "")).lower() == "pass"}
    test_logits = "logits" in previous or bool(bundle_run and card_lib.declares_logits(model))
    if test_logits and not (bundle_run and bundle_run.isdigit()):
        raise ValueError("the pinned card passed logits; provide --gufo-bundle-run to qualify that gate")
    pinned_ref = f"{request['baseline_repo']}@{revision}"
    facts = card_lib.package_facts({"model": model, "cfg": cfg, "lock": lock})
    args = ab_jobs.parser().parse_args([
        slug, "--device", gpu, "--old-org", org, "--old-rev", revision,
        "--new-org", org, "--new-rev", revision, "--gates", "full",
    ])
    nightly = load(ROOT / ".github/nightly-models.json")["models"]
    extra = {}
    if not any(entry["repo"].endswith(f"/{slug}") for entry in nightly):
        manifest = load(ROOT / "fleet/manifest.json")["models"].get(slug, {})
        mem = card_lib.gpu_memory(info, facts["memory_bytes"], gpu) or card_lib.GPUS[gpu]["memory_bytes"]
        if type(mem) is not int or mem < 1:
            raise ValueError(f"{slug}: the pinned card does not record its serving memory on {gpu}")
        extra[slug] = {"memory_bytes": mem, "kit": manifest.get("kit")}
    document = ab_jobs.build(args, sampling_decode=lambda *_args, **_kw: decode, extra_models=extra)
    document = ab_jobs.sdk_ab(document, "card", request["candidate_sdk_selector"], document["runner"])
    job = document["jobs"][0]
    job["name"] = JOB
    job["card"] = pinned_ref
    job["uplift"] = True
    for key in list(job):
        if key.startswith("require_preset_"):
            del job[key]
    # Preserve the package's actual published execution on this runner. The migration
    # removes only legacy pool_capacity when the rebuild uses the new execution ABI.
    presets = {name: p["execution"] for name, p in model["presets"].items()}
    request["preset"] = preset_name(model, gpu)
    request["baseline_execution"] = presets[request["preset"]]
    context = request["baseline_execution"]["context_capacity"]
    request["expected_metrics"] = [key for key in card_lib.METRIC_KEYS if key != "spec_acceptance" and (
        metrics.get(key, ({}, {}))[0].get("loom") is not None or
        card_lib.metric_applies(key, facts.get("kind", "llm"), facts["features"], view, context)
    )]
    request["expected_acceptance"] = [
        key for key, (measurement, _) in metrics.items() if measurement.get("acceptance") is not None
    ]
    request["expected_spec_acceptance"] = metrics.get("spec_acceptance", ({}, None))[0].get("loom") is not None
    request["draft_context_limit"] = int((cfg.get("resolved") or {}).get("env", {}).get(
        "SPEC_CTX_MAX", (cfg.get("drafter") or {}).get("ctx_max", 0)) or 0)
    request["expected_gates"] = sorted(CORE_GATES | previous | {
        key for key in ("vision", "spec", "agent", "agent_think_off")
        if card_lib.gate_applies(key, facts.get("kind", "llm"), facts["features"])
    })
    request["historical_passing_gates"] = sorted(previous)
    for variant in job["variants"]:
        nodraft = variant["name"].endswith("nd")
        variant.pop("cap_pool", None)
        variant.pop("context", None)
        for key in list(variant):
            if key.startswith("require_preset_"):
                del variant[key]
        variant["execution"] = {"draft_depth": 0} if nodraft else {}
        if "build" in variant:
            variant["preset_execution"] = presets
    job["steps"] = [step for step in job["steps"] if not step.startswith("textmatch:")]
    job["steps"] += ["func:fun", "ktest:fun", "gates:fun:full"]
    if "over_capacity" in previous:
        job["steps"] += ["overcapacity:fun", "overcapacity:staging"]
    if test_logits:
        job["steps"] += ["logits:fun", "logits:staging"]
    add_historical_stress(job, previous, slug, gpu)
    request["metric_sessions"] = sum(step == "perf:fun:1" for step in job["steps"])
    request["streams4_sessions"] = sum(step == "c4:funnd" for step in job["steps"])
    return document


COLD_GATES = {"cold_capacity", "cold_fixed_storage", "cold_gpu_samples", "cold_host_samples"}
STRESS_GATES = COLD_GATES | {"feature_smoke", "final_strict_consistency", "final_cross_mode_determinism"}
# Upper-limit runs 44208046899, 44211022674 and 44214639897 used these
# undrafted geometries independently of each package's normal serving preset.
STRESS_GEOMETRIES = {
    "unsloth-gemma-4-26B-A4B-it-qat-loom": {"strix-halo": (262144, 4096), "radeon-r9700": (36864, 4096)},
    "unsloth-gemma-4-31B-it-qat-loom": {"strix-halo": (65536, 1024), "radeon-r9700": (10240, 1024)},
}


def add_historical_stress(job, previous, slug, gpu):
    if not STRESS_GATES.intersection(previous):
        return
    context, prefill = STRESS_GEOMETRIES[slug][gpu]
    for base in ("fun", "staging"):
        name = base + "stress"
        source = next(v for v in job["variants"] if v["name"] == base)
        job["variants"].append({**source, "name": name, "execution": {
            "draft_depth": 0, "context_capacity": context, "prefill_capacity": prefill}})
        if COLD_GATES.intersection(previous):
            job["steps"].append(f"coldcapacity:{name}")
        if "feature_smoke" in previous:
            job["steps"].append(f"func:{name}")
        if "final_strict_consistency" in previous:
            job["steps"].append(f"consistency:{name}:5")
        if "final_cross_mode_determinism" in previous:
            job["steps"].extend(f"determinism:{name}:{conc}:5" for conc in (1, 4))


def historical_stress_gates(out, variant):
    name = variant + "stress"
    found = {}
    path = out / f"func_{name}.json"
    if path.exists():
        checks = load(path)["checks"]
        values = [checks.get(key, {}).get("ok") for key in ("chat", "tool_calling")]
        if all(type(value) is bool for value in values):
            found["feature_smoke"] = pass_value(all(values))
    directory = out / f"coldcapacity_{name}"
    path = directory / "summary.json"
    if path.exists():
        probe = load(path)
        found["cold_capacity"] = pass_value(probe.get("passed"))
        states = [probe.get(key) for key in ("active", "active_after")]
        if all(isinstance(state, dict) for state in states):
            found["cold_fixed_storage"] = pass_value(all(
                0 < state.get("workspace_subset_bytes", 0) <= state.get("fixed_storage_total_bytes", 0)
                for state in states))
    path = directory / "memory_summary.json"
    if path.exists():
        sample = load(path)
        valid = sample.get("samples", 0) > 1 and sample.get("identity_ok") and sample.get("stopped_by_marker")
        peaks = sample.get("maxima_by_phase", {}).get("full_context", {})
        minima = sample.get("minima_by_phase", {}).get("full_context", {})
        found["cold_gpu_samples"] = pass_value(bool(valid and sample.get("amd_cards_observed")
            and sample.get("driver_used_counters_observed") and any(
                k.endswith((".mem_info_vram_used", ".mem_info_gtt_used")) and value > 0 for k, value in peaks.items())))
        found["cold_host_samples"] = pass_value(bool(valid and minima.get("host.MemAvailable", 0) > 0
            and any(k.endswith(".VmHWM") and value > 0 for k, value in peaks.items())))
    trials = [out / f"consistency_{name}_{i}.log" for i in range(1, 6)]
    if all(path.exists() for path in trials):
        logs = [path.read_text(encoding="utf-8", errors="replace") for path in trials]
        found["final_strict_consistency"] = pass_value(all(
            "PASS" in log.splitlines() and "identical when concurrent: [True, True, True, True]" in log
            and "identical when repeated alone (same path): [True, True, True, True]" in log
            and "determinism unchecked" not in log and "near-tie divergences only" not in log for log in logs))
    modes = [out / f"determinism_{name}_c{concurrency}.jsonl" for concurrency in (1, 4)]
    if all(path.exists() for path in modes):
        expected = {(rep, prompt) for rep in range(5) for prompt in range(4)}
        outputs = {}
        exact = True
        for path in modes:
            rows = read_rows(path)
            exact &= len(rows) == len(expected) and {(r["rep"], r["prompt"]) for r in rows} == expected
            for row in rows:
                value = row["text"]
                exact &= bool(value.strip("|")) and outputs.setdefault(row["prompt"], value) == value
        found["final_cross_mode_determinism"] = pass_value(exact)
    if found:
        for field in ("programs_sha256", "sdk"):
            suffix = "txt" if field == "programs_sha256" else "json"
            original, stress = [out / f"{field}_{v}.{suffix}" for v in (variant, name)]
            if not (original.exists() and stress.exists()) or original.read_bytes() != stress.read_bytes():
                raise ValueError(f"{name}: {field} identity differs from {variant}")
    return found


def gate_row(old, new):
    if new == "pass":
        status = "pass"
    elif old == new == "fail":
        status = "preexisting_failure"
    elif old == new == "skip":
        status = "skip"
    elif new == "fail" or old == "pass" and new == "skip":
        status = "regression"
    else:
        status = "missing"
    return {"old": old, "new": new, "status": status}


def metric_row(old, new, *, acceptance=False, required=True):
    valid = lambda value: type(value) in (int, float) and math.isfinite(value) and (
        0 <= value <= 1 if acceptance else value > 0
    )
    old = old if valid(old) else None
    new = new if valid(new) else None
    change = None
    if old is None or new is None:
        status = "skip" if old is new is None and not required else "missing"
    elif old == 0:
        status = "pass"
    else:
        ratio = Decimal(str(new)) / Decimal(str(old))
        change = float((ratio - 1) * 100)
        status = "regression" if ratio <= Decimal(100 - THRESHOLD) / 100 else "pass"
    return {"old": old, "new": new, "change_pct": change, "status": status}


def package_sha256(package):
    package = Path(package)
    if not package.is_dir() or package.is_symlink():
        raise ValueError(f"{package}: expected a package directory")
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*"), key=lambda entry: entry.relative_to(package).as_posix()):
        if path.is_symlink():
            raise ValueError(f"{path}: symlinks are forbidden in the portable package")
        if path.is_file() and path.relative_to(package).as_posix() not in CARD_FILES:
            digest.update(path.relative_to(package).as_posix().encode("utf-8") + b"\0")
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def pass_value(value):
    return {True: "pass", False: "fail"}.get(value) if type(value) is bool else None


def serve_lines(out, variant):
    path = out / f"serve_{variant}.out"
    return path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []


def compile_status(out, variant):
    lines = serve_lines(out, variant)
    if f"FAILED perf-{variant}" in lines:
        return "fail"
    if any(line.startswith(f"READY perf-{variant} ") for line in lines):
        return "pass"
    return None


def registration_failure(out):
    marker = out / "uplift_registration_failure.tsv"
    if not marker.is_file():
        return None
    variant, step = marker.read_text(encoding="utf-8").rstrip("\r\n").split("\t", 1)
    if variant not in ("fun", "funnd", "staging", "stagingnd", "funstress", "stagingstress"):
        raise ValueError("invalid variant in the DevLab registration failure marker")
    lines = serve_lines(out, variant)
    failed = f"FAILED perf-{variant}"
    if failed not in lines:
        raise ValueError("DevLab registration failure marker has no matching terminal status")
    diagnostic = " ".join(line.strip() for line in lines[lines.index(failed) + 1:] if line.strip())
    return {"variant": variant, "step": step, "diagnostic": diagnostic[:4096], "log": f"serve_{variant}.out"}


def read_gates(out, variant, results):
    found = historical_stress_gates(out, variant)
    compile_gate = compile_status(out, variant)
    if compile_gate is not None:
        found["compile"] = compile_gate
    path = out / f"gates_{variant}/gates.json"
    if path.exists():
        data = load(path)
        if data.get("level") != "full":
            raise ValueError(f"{variant}: expected full gate evidence")
        found.update({key: pass_value(value.get("pass")) for key, value in data["gates"].items()})
        found["context_admit"] = pass_value(data.get("context_admit", {}).get("admitted"))
    path = out / f"func_{variant}.json"
    if path.exists():
        found.update({f"functional:{key}": pass_value(value.get("ok")) for key, value in load(path)["checks"].items()})
    outcome = results.get(f"ktest:{variant}", "")
    for prefix, status in (("PASS", "pass"), ("FAIL", "fail"), ("SKIP", "skip")):
        if outcome.startswith(prefix + " "):
            found["kernel_tests"] = status
            path = out / f"ktest_{variant}.log"
            if path.exists():
                for case, name in re.findall(r"^(PASS|FAIL|SKIP|COMPILE) ([\w.\-]+)", path.read_text(encoding="utf-8"), re.M):
                    found[f"kernel:{name}"] = {"PASS": "pass", "FAIL": "fail", "SKIP": "skip", "COMPILE": "fail"}[case]
            break
    over_capacity = out / f"overcapacity_{variant}.json"
    if over_capacity.exists():
        found["over_capacity"] = pass_value(load(over_capacity).get("pass"))
    path = out / f"logits_{variant}.json"
    if path.exists():
        found["logits"] = {"PASS": "pass", "FAIL": "fail"}.get(load(path).get("verdict"))
    return found


def read_metrics(out, variant):
    perf = out / f"perf_{variant}.jsonl"
    c4 = out / f"c4_{variant}nd.txt"
    throughput, _, acceptance = loom_sessions(read_rows(perf) if perf.exists() else [], str(c4) if c4.exists() else None)
    return throughput, acceptance


def gated_long_decode(request, out):
    """Confirm the published context gate excluded every measured long decode from drafting."""
    limit = request.get("draft_context_limit", 0)
    path = out / "perf_staging.jsonl"
    if limit <= 0 or not path.exists():
        return False
    rows = [row for row in read_rows(path) if row.get("decode_tps_32k")]
    if len(rows) != request["metric_sessions"]:
        return False
    for row in rows:
        counts = row.get("draft_counts", {}).get("decode_tps_32k", [])
        samples = row.get("samples", {}).get("decode_32k", [row["decode_tps_32k"]])
        if not counts or len(samples) != len(counts):
            return False
        if any(c["prompt_tokens"] < limit or c["proposed"] != 0 or c["accepted"] != 0 for c in counts):
            return False
    return True


def compare(request, out):
    summary = load(out / "summary.json")
    if summary["job"] != JOB or not summary.get("runner"):
        raise ValueError("results are missing the expected DevLab job or runner identity")
    old, new = (read_gates(out, variant, summary["results"]) for variant in ("fun", "staging"))
    # A generator may replace kernel cases. A formerly passing case still needs
    # corresponding evidence, while a newly added failing case remains a regression.
    gates = {
        key: gate_row(old.get(key), new.get(key))
        for key in sorted(set(request["expected_gates"]) | old.keys() | new.keys())
        if not (key.startswith("kernel:") and key not in old and new[key] in {"pass", "skip"})
    }
    for key in request["expected_gates"]:
        if old.get(key) in {None, "skip"} or new.get(key) is None:
            gates[key]["status"] = "missing"
    for key in request["historical_passing_gates"]:
        if old.get(key) != "fail" and new.get(key) in {"fail", "skip"}:
            gates[key]["status"] = "regression"
    for key in list(gates):
        if key.startswith("kernel:") and old.get(key) in {"skip", "fail"} and key not in new:
            del gates[key]
    (old_perf, old_acc), (new_perf, new_acc) = (read_metrics(out, variant) for variant in ("fun", "staging"))
    metrics = {}
    for old_values, new_values, expected, prefix in (
        (old_perf, new_perf, set(request["expected_metrics"]), ""),
        (old_acc, new_acc, set(request["expected_acceptance"]), "acceptance:"),
    ):
        for key in sorted(set(old_values) | set(new_values) | expected):
            before, after = old_values.get(key), new_values.get(key)
            metrics[prefix + key] = metric_row(
                statistics.median(before) if before else None,
                statistics.median(after) if after else None,
                acceptance=bool(prefix),
            )
            if not prefix:
                sessions = request["streams4_sessions"] if key == "streams4" else request["metric_sessions"]
                if min(len(before or ()), len(after or ())) < sessions:
                    metrics[key]["status"] = "missing"
    long_acceptance = metrics.get("acceptance:decode_32k", {})
    if long_acceptance.get("old") == 0 and long_acceptance.get("new") is None and gated_long_decode(request, out):
        long_acceptance.update(status="skip", reason="No proposals above the published draft context limit")
    spec = [gate_acceptance([out / f"gates_{variant}/gates_spec.log", out / f"gates_{variant}.out"])
            for variant in ("fun", "staging")]
    if request.get("expected_spec_acceptance") or any(value is not None for value in spec):
        metrics["spec_acceptance"] = metric_row(*spec, acceptance=True)
    return summary["runner"], gates, metrics


def stage_package(local, out, baseline_model, baseline_lock, candidate_install, request):
    model = sdk_package.carry_over(baseline_model, load(local / "model.json"))
    cfg = portable_config(load(local / "llm_config.json"))
    generator = cfg["generator"]
    if generator["skills_commit"] != request["generator_revision"] or generator.get("dirty") or generator.get("dirty_choices"):
        raise ValueError("candidate generator provenance does not match the clean dispatched commit")
    # The wheel pins the toolchain. Optional branch and commit lookups can differ
    # between runners even when the installed wheel matches byte for byte.
    sdk = {key: candidate_install[key] for key in ("hrx_loom", "source", "wheel_sha256")}
    if not DIGEST.fullmatch(sdk["wheel_sha256"]):
        raise ValueError("candidate SDK did not record the installed wheel fingerprint")
    validate_install(generator.get("hrx_loom", {}), sdk)
    generator["hrx_loom"] = dict(sdk)
    cfg["sdk"] = sdk
    if baseline_lock.get("scope", "assets") != "assets":
        raise ValueError("the pinned card does not have an asset-only lock")
    out.mkdir(parents=True)
    shutil.copytree(local / "program", out / "program")
    for path in [*sorted(local.glob("*.loom")), local / "tokenizer.json"]:
        shutil.copyfile(path, out / path.name)
    if (local / "gen").is_dir():
        shutil.copytree(local / "gen", out / "gen")
        for path in sorted((out / "gen").glob("*cfg.json")):
            write(path, portable_config(load(path)))
    for path in out.rglob("*.loom"):
        header, lf, body = path.read_bytes().partition(b"\n")
        if header.startswith(b"// Generated by ") and lf:
            ending = b"\r" if header.endswith(b"\r") else b""
            filename = header.removesuffix(ending) if ending else header
            path.write_bytes(normalize_program(filename.decode("utf-8")).encode("utf-8") + ending + lf + body)
    locked = {entry["origin"]: entry for entry in baseline_lock["files"]}
    tokenizer = out / "tokenizer.json"
    locked["tokenizer.json"].update(size=tokenizer.stat().st_size,
                                    sha256=hashlib.sha256(tokenizer.read_bytes()).hexdigest())
    write(out / "model.json", model, sort_keys=False)
    write(out / "llm_config.json", cfg)
    write(out / "model.json.lock", baseline_lock)


def validate_install(install, pin):
    if any(install.get(key) != pin[key] for key in (
        "hrx_loom", "source", "wheel_sha256", "artifact_id"
    ) if pin.get(key)):
        raise ValueError("measured SDK does not match the requested package pin")
    if pin.get("hrx_system_sha") and install.get("hrx_system_sha") not in {None, pin["hrx_system_sha"]}:
        raise ValueError("measured SDK reports a different hrx-system commit")


def validate_preset(out, request):
    variants = (load(out / f"model_{name}.json") for name in ("fun", "staging"))
    expected = request["baseline_execution"]
    for name, model in zip(("baseline", "candidate"), variants):
        preset = preset_name(model, request["device"])
        execution = model["presets"][preset]["execution"]
        if preset != request["preset"] or any(
            execution.get(key) != value
            for key, value in expected.items()
            if name == "baseline" or key != "pool_capacity" or key in execution
        ):
            raise ValueError(f"{name} did not use the published execution on the selected device")


def report(request, *, runner=None, gates=None, metrics=None, package=None, memory=None, error=None):
    gates, metrics = gates or {}, metrics or {}
    rejected = not gates or not metrics or any(
        row["status"] in {"regression", "missing"} for row in (*gates.values(), *metrics.values())
    )
    return {
        **request,
        "runner": runner,
        "memory_bytes": memory,
        "qualified_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "verdict": "fail" if rejected or package is None or error else "pass",
        "threshold_pct": THRESHOLD,
        "gates": gates,
        "metrics": metrics,
        "summary": error or ("A correctness gate or performance metric regressed or lacked evidence."
                             if rejected else "All measured checks are within the uplift limits."),
        "candidate_programs_sha256": card_lib.programs_sha256(package) if package else None,
        "candidate_package_sha256": package_sha256(package) if package else None,
    }


def read_baseline(request):
    repo, revision = request["baseline_repo"], request["baseline_revision"]
    cfg = pinned_card(repo, revision, "llm_config.json", allow_absent=True)
    if cfg is None:
        cfg = pinned_card(repo, revision, "catalog.json")
    pin = cfg.get("sdk") or dict(sdk_pin.DEFAULT_PIN)
    request.update(baseline_sdk=pin["hrx_loom"], baseline_sdk_selector=sdk_pin.which(pin))
    model = pinned_card(repo, revision, "model.json")
    if cfg.get("catalog") or not model.get("presets"):
        raise ValueError("the pinned catalog package has no compatible LLM regeneration path")
    info = pinned_card(repo, revision, "info.json")
    lock = pinned_card(repo, revision, "model.json.lock")
    return cfg, pin, model, info, lock


def record_plan_failure(request, output, error):
    print(f"{request['baseline_repo']} on {request['device']}: {error}", file=sys.stderr)
    write(output / "qualification.json", report(
        request, gates={"build": gate_row(None, "fail")}, error=str(error)
    ))


def plan_device(request, output, baseline, bundle_run):
    cfg, pin, model, raw_info, lock = baseline
    document = job_document(request, model, cfg, card_lib.normalize(raw_info), lock, bundle_run)
    write(output / "baseline_model.json", model, sort_keys=False)
    write(output / "baseline_info.json", raw_info)
    write(output / "baseline_lock.json", lock)
    write(output / "baseline_pin.json", pin)
    write(output / "experiment.json", document)
    write(output / "request.json", request)
    return any(step.startswith("logits:") for step in document["jobs"][0]["steps"])


def cmd_plan(args):
    request = model_request(args)
    devices = (args.device,) if args.device else DEVICES
    matrix = []
    baseline_error = None
    try:
        baseline = read_baseline(request)
    except (KeyError, OSError, TypeError, ValueError, SystemExit) as error:
        baseline_error = error
    for device in devices:
        device_request = {**request, "device": device}
        output = args.output if args.device else args.output / device
        try:
            if baseline_error is not None:
                raise baseline_error
            needs_bundle = plan_device(device_request, output, baseline, args.gufo_bundle_run)
        except (KeyError, OSError, TypeError, ValueError, SystemExit) as error:
            record_plan_failure(device_request, output, error)
        else:
            matrix.append({"device": device, "labels": json.dumps(card_lib.registry.device(device)["runner"]["labels"]),
                           "needs_bundle": needs_bundle})
    if args.device:
        return int(not matrix)
    write(args.output / "matrix.json", {"include": matrix})
    return 0


def cmd_prepare_results(args):
    """Collect available device reports, falling back to each device's pinned plan."""
    for device in DEVICES:
        measured = args.artifacts / f"uplift-device-{device}"
        planned = args.plan / device
        output = args.output / device
        if (planned / "qualification.json").is_file():
            write(output / "qualification.json", load(planned / "qualification.json"))
            continue
        request = load(planned / "request.json")
        if not (measured / "qualification.json").is_file():
            record_plan_failure(request, output, "DevLab produced no result for the pinned plan. See the device job in this run.")
            continue
        try:
            document = load(measured / "qualification.json")
            if any(document.get(key) != value for key, value in request.items()):
                raise ValueError("returned qualification differs from the pinned device plan")
            programs, package_hash = (document[key] for key in ("candidate_programs_sha256", "candidate_package_sha256"))
            if programs is not None or package_hash is not None:
                source = measured / "package"
                if package_sha256(source) != package_hash or card_lib.programs_sha256(source) != programs:
                    raise ValueError("downloaded candidate package differs from the DevLab fingerprints")
                output.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=output) as scratch:
                    package = Path(scratch) / "package"
                    shutil.copytree(source, package)
                    package.rename(output / "package")
            elif document.get("verdict") != "fail":
                raise ValueError("passing device report does not identify a candidate package")
        except (AttributeError, KeyError, OSError, ValueError) as error:
            record_plan_failure(request, output, f"DevLab result could not be read: {error}")
        else:
            write(output / "qualification.json", document)
    return 0


def cmd_collect(args):
    request = load(args.plan / "request.json")
    if args.failure_summary:
        write(args.output / "qualification.json", report(
            request, gates={"build": gate_row(None, "fail")}, error=args.failure_summary,
        ))
        return 1
    out = args.job_dir / "out"
    package, runner, gates, metrics, memory, error = None, None, {}, {}, None, None
    try:
        host = out / "runner.txt"
        runner = host.read_text(encoding="utf-8").strip() if host.exists() else None
        failure = registration_failure(out)
        if failure:
            old, new = (compile_status(out, variant) for variant in ("fun", "staging"))
            if failure["variant"].startswith("fun"):
                role, old = "Baseline", "fail"
            else:
                role, new = "Candidate", "fail"
            where = f" during {failure['step']}" if failure["step"] else ""
            detail = failure["diagnostic"] or f"See {failure['log']} in the DevLab artifact."
            result = report(request, runner=runner, gates={"compile": gate_row(old, new)},
                            error=f"{role} registration failed{where}. {detail}")
            result["registration_failure"] = failure
            write(args.output / "qualification.json", result)
            print(result["summary"])
            return 1
        pinned = f"{request['baseline_repo']}@{request['baseline_revision']}"
        if (out / "card_revision.txt").read_text(encoding="utf-8").strip() != pinned:
            raise ValueError("DevLab did not fetch the requested baseline commit")
        baseline_programs = (out / "programs_sha256.txt").read_text(encoding="utf-8").strip()
        if not DIGEST.fullmatch(baseline_programs) or (
            out / "programs_sha256_fun.txt"
        ).read_text(encoding="utf-8").strip() != baseline_programs:
            raise ValueError("measured baseline programs differ from the pinned card")
        request["baseline_programs_sha256"] = baseline_programs
        old_install = load(out / "sdk_fun.json")
        validate_install(old_install, load(args.plan / "baseline_pin.json"))
        new_install = load(out / "sdk_staging.json")
        validate_install(new_install, {"hrx_loom": request["candidate_sdk"], "source": "pypi"})
        validate_preset(out, request)
        runner, gates, metrics = compare(request, out)
        candidate = args.job_dir / "staging/pkg"
        candidate_programs = (out / "programs_sha256_staging.txt").read_text(encoding="utf-8").strip()
        if card_lib.programs_sha256(candidate) != candidate_programs or not candidate_programs:
            raise ValueError("candidate programs differ from those recorded on DevLab")
        log = (out / "build_staging.log").read_text(encoding="utf-8")
        needs = re.findall(r"serve with --memory_bytes=(\d+)", log)
        memory = int(needs[-1]) if needs else None
        dest = args.output / "package"
        args.output.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise ValueError(f"{dest} already exists; use a new output directory")
        with tempfile.TemporaryDirectory(dir=args.output) as scratch:
            portable = Path(scratch) / "package"
            stage_package(candidate, portable, load(args.plan / "baseline_model.json"),
                          load(args.plan / "baseline_lock.json"), new_install, request)
            if card_lib.programs_sha256(portable) != candidate_programs:
                raise ValueError("portable package programs differ from those measured on DevLab")
            portable.rename(dest)
        package = dest
        gates["build"] = gate_row("pass", "pass")
    except (KeyError, OSError, ValueError) as exc:
        error = f"Candidate qualification could not complete: {exc}"
        gates["build"] = gate_row("pass", "fail")
    result = report(request, runner=runner, gates=gates, metrics=metrics, package=package, memory=memory, error=error)
    write(args.output / "qualification.json", result)
    print(f"{request['baseline_repo']}: {result['verdict']}. {result['summary']}")
    return int(result["verdict"] != "pass")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    plan = actions.add_parser("plan")
    plan.add_argument("--repo", required=True)
    plan.add_argument("--revision", required=True)
    plan.add_argument("--candidate-sdk", required=True)
    plan.add_argument("--generator-revision", required=True)
    plan.add_argument("--device", choices=DEVICES, help="run one device for local diagnostics; by default plans both")
    plan.add_argument("--gufo-bundle-run")
    plan.add_argument("--output", required=True, type=Path)
    collect = actions.add_parser("collect")
    collect.add_argument("--plan", required=True, type=Path)
    collect.add_argument("--job-dir", required=True, type=Path)
    collect.add_argument("--output", required=True, type=Path)
    collect.add_argument("--failure-summary", help="record a runner setup failure before measurement started")
    prepare = actions.add_parser("prepare-results")
    prepare.add_argument("--plan", required=True, type=Path)
    prepare.add_argument("--artifacts", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        return {"plan": cmd_plan, "collect": cmd_collect, "prepare-results": cmd_prepare_results}[args.action](args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())

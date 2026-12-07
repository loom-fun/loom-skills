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
    ROOT / "skills/loom-benchmark/scripts",
    ROOT / "skills/loom-setup/scripts",
):
    sys.path.insert(0, str(directory))

import ab_jobs
import card_lib
import reference_model
from build_fleet import normalize as normalize_program
from make_info import acceptance as gate_acceptance, loom_sessions, read_rows
from prompt_set import row_set
from publish_package import portable_config
import sdk_package
import sdk_pin


def rows_prompt_set(perf):
    """The prompt set the perf.py rows at PERF decoded (prompt_set.row_set): "mixed" for several (make_info.py's label for such a session:
    its rows pair with no single set); None without rows."""
    sets = {row_set(r) for r in read_rows(perf) if "session_end" not in r} if perf.exists() else set()
    return None if not sets else sets.pop() if len(sets) == 1 else "mixed"


SHA = re.compile(r"[0-9a-f]{40}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
SDK = re.compile(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\Z")
THRESHOLD = 10
# Drafting acceptance regresses only when it also falls by this many points: a relative threshold alone
# flagged 0.007 -> 0.005 on a model whose drafter barely predicts anything (SDK 0.3.0 uplift, Laguna-XS-2.1).
# A smaller drop (e.g. 0.25 -> 0.222) passes this row; decode throughput, gated separately, is the backstop. The spec
# gate's own acceptance has no throughput row behind it and keeps the plain relative threshold.
ACCEPTANCE_FLOOR = Decimal("0.03")
JOB = "sdk-uplift"
# Architectures a starter family generator builds (skills/loom-port-llm/starter/qwen4exp/gen_qwen4exp.py): their catalog cards regenerate.
FAMILY_GENERATORS = frozenset({"qwen4exp"})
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
    programs = getattr(args, "candidate_programs", None) or None
    if programs is not None:
        org, _, rest = programs.partition("/")
        name, _, revision = rest.partition("@")
        if org not in ("loom-fun", "loom-fun-staging") or name != args.repo.split("/")[-1] or not SHA.fullmatch(revision):
            raise ValueError("candidate programs must be ORG/NAME@SHA of this model in loom-fun or loom-fun-staging")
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
        # A published package the kit cannot regenerate (its generator is outside this repository): its programs, with the
        # kit's fixes of such programs (starter/vt_pages.py), are the candidate instead of a rebuild.
        **({"candidate_programs": programs} if programs else {}),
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


BASELINE_VARIANTS = {"fun", "funnd"}


def out_of_scope(info, slug, device, root=ROOT):
    """The owner's reason a GPU is not a target of this model: fleet/gpu_scope.json (a string: out of scope; false: back in
    scope, which overrides a published not_a_target), else the card's not_a_target state."""
    path = root / "fleet/gpu_scope.json"
    entry = (load(path)["models"].get(slug) or {}).get(device) if path.exists() else None
    if entry is False:
        return None
    if entry:
        return entry
    dev = (info.get("devices") or {}).get(device) or {}
    if dev.get("state") == "not_a_target":
        return dev.get("reason") or "Not a target GPU of this model."
    return None


def device_mode(info, slug, device, root=ROOT):
    """How a GPU takes part in the uplift: ("uplift", None) when the baseline card has results on it (A/B against
    them), ("new", None) when it has none but the model fits (qualify the candidate alone and add the GPU to the
    card), ("skip", required_bytes) when the model does not fit (not a failure: the card keeps saying so)."""
    reason = out_of_scope(info, slug, device, root)
    if card_lib.has_results((info.get("devices") or {}).get(device)):
        if reason:   # skipping would replace measured results with not_a_target for good
            raise ValueError(f"{slug}: fleet/gpu_scope.json takes {device} out of scope, but the card has results there; "
                             "remove the entry, or retire the GPU on the card deliberately")
        return "uplift", None
    if reason:
        return "out_of_scope", reason
    dev = (info.get("devices") or {}).get(device) or {}
    if dev.get("state") == "unsupported" and type(dev.get("required_bytes")) is int and card_lib.GPUS[device]["memory_bytes"] is None:
        return "skip", dev["required_bytes"]   # the card already says it does not fit (no fit table to re-check)
    if card_lib.GPUS[device]["memory_bytes"] is None:
        return "new", None   # unified memory (Strix Halo): no pool to outgrow
    table = root / card_lib.registry.fit_table(device)
    row = card_lib.fit_rows(table, device, root).get(slug)
    if row is None:
        raise ValueError(f"{slug} has no row in {table.relative_to(root)}: run "
                         f".github/scripts/fit.py --device {device} {slug} to size it")
    if row["verdict"] == "does not fit":
        return "skip", int(row["need"])
    return "new", None


def serving_memory(info, facts_memory, gpu):
    """loom-serve --memory_bytes for GPU: its own or the package's budget, else the GPU's pool. Another GPU's budget is
    never borrowed: it was sized for that GPU's preset (an R9700 budget holds the reduced-context preset only)."""
    return card_lib.gpu_memory(info, facts_memory, gpu) or card_lib.GPUS[gpu]["memory_bytes"]


def carried(slug, root=ROOT):
    """Why the published package is carried instead of rebuilt (fleet/carried.json), else None: its programs come from a
    kit that is not in this repo, so no checkout can regenerate them (a generator stamp is no guide: a fleet package
    rebuilt here can say "modified": true)."""
    path = root / "fleet/carried.json"
    return load(path)["models"].get(slug) if path.exists() else None


def job_document(request, model, cfg, info, lock, bundle_run=None, shared_presets=None):
    gpu = request["device"]
    org, slug = request["baseline_repo"].split("/")
    revision = request["baseline_revision"]
    new_gpu = request.get("mode") == "new"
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
        mem = serving_memory(info, facts["memory_bytes"], gpu)
        if type(mem) is not int or mem < 1:
            raise ValueError(f"{slug}: the pinned card does not record its serving memory on {gpu}")
        extra[slug] = {"memory_bytes": mem, "kit": manifest.get("kit")}
    published_budget = ((info.get("devices") or {}).get(gpu) or {}).get("memory_bytes")
    published_budget = published_budget or facts["memory_bytes"] or (info.get("card") or {}).get("memory_bytes")
    document = ab_jobs.build(args, sampling_decode=lambda *_args, **_kw: decode, extra_models=extra,
                             published_memory={slug: published_budget})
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
    suffix = card_lib.registry.device(gpu).get("preset_suffix")
    alternate = f"{next(iter(presets))}{suffix}" if suffix else None
    if new_gpu and alternate and alternate not in presets:
        # A GPU with its own memory pool serves the package from a device preset: the default preset's execution
        # with the fit table's settings and served context (what device_jobs.py measures and make_info.py publishes).
        row = card_lib.fit_rows(ROOT / card_lib.registry.fit_table(gpu), gpu, ROOT)[slug]
        served = job.get("served_context")
        override = card_lib.gpu_preset_execution(row, served, gpu) or ({"context_capacity": served} if served else {})
        execution = {**next(iter(presets.values())), **override}
        if execution != next(iter(presets.values())):   # at native context with no device settings: the default serves it
            presets[alternate] = execution
            model = {**model, "presets": {**model["presets"], alternate: {**next(iter(model["presets"].values())),
                                                                           "execution": execution}}}
    # The budget a pool GPU is served (and published) with: the job's device budget, not build.py's native-context need.
    request["served_memory_bytes"] = next((v for k, v in job.items() if k.startswith("memory_bytes_")), None)
    # A device preset another GPU of this uplift adds (a newly covered R9700): every GPU builds the same package.
    for name, execution in (shared_presets or {}).items():
        presets.setdefault(name, execution)
    request["preset"] = preset_name(model, gpu)
    request["baseline_execution"] = presets[request["preset"]]
    context = request["baseline_execution"]["context_capacity"]
    request["expected_metrics"] = [key for key in card_lib.METRIC_KEYS if key != "spec_acceptance" and (
        metrics.get(key, ({}, {}))[0].get("loom") is not None or
        card_lib.metric_applies(key, facts.get("kind", "llm"), facts["features"], view, context)
    )]
    # the card template's rows only: a hand-written card's own rows (Inkling's streams4_drafted) are not measured by this job
    request["expected_acceptance"] = [] if new_gpu else [
        key for key, (measurement, _) in metrics.items()
        if key in card_lib.METRIC_KEYS and measurement.get("acceptance") is not None
    ]
    request["expected_spec_acceptance"] = metrics.get("spec_acceptance", ({}, None))[0].get("loom") is not None
    # the published spec-gate acceptance: the baseline side of that row when the baseline's gates are not re-run (base_if_fail below)
    request["baseline_spec_acceptance"] = metrics.get("spec_acceptance", ({}, None))[0].get("loom")
    request["expected_gates"] = sorted(CORE_GATES | previous | {
        key for key in ("vision", "spec", "agent", "agent_think_off")
        if card_lib.gate_applies(key, facts.get("kind", "llm"), facts["features"])
    })
    request["historical_passing_gates"] = [] if new_gpu else sorted(previous)
    carry = carried(slug)
    if carry:
        # the kernel tests are generated by this repo's kit from the package's config: a package from another kit has none
        # (devlab_perf.sh ktest: SKIP), as a catalog package has none
        request["expected_gates"] = [g for g in request["expected_gates"] if g != "kernel_tests"]
    for variant in job["variants"]:
        nodraft = variant["name"].endswith("nd")
        variant.pop("cap_pool", None)
        variant.pop("context", None)
        for key in list(variant):
            if key.startswith("require_preset_"):
                del variant[key]
        variant["execution"] = {"draft_depth": 0} if nodraft else {}
        if "build" in variant and request.get("candidate_programs"):
            del variant["build"]
            variant.pop("build_args", None)
            variant.update(card=request["candidate_programs"], program_fixes=True)
        if "build" in variant or variant.get("program_fixes"):
            variant["preset_execution"] = presets
    if carry:
        # The candidate is the published package itself on the new SDK, with the SDK version's mechanical program migration
        # (skills/loom-migrate/versions: 0.2.0 -> 0.3.0 keeps text-service-v1 programs, weights and tokenizer). The job flag
        # tells DevLab that no variant has a kit here: no kernel tests, and the gates render with the package's renderer.
        request["candidate_source"] = "carried"
        job["carried"] = True
        for variant in job["variants"]:
            if "build" in variant:
                for key in ("build", "build_args", "ref"):
                    variant.pop(key, None)
                variant.update(card=pinned_ref, carry=True)
    # the gates' llama.cpp: a package whose GGUF architecture needs a newer release (reference_models.json) runs that one
    job["llamacpp"] = reference_model.llamacpp_floor(job.get("llamacpp") or document.get("llamacpp"), model, cfg)
    job["steps"] = [step for step in job["steps"] if not step.startswith("textmatch:")]
    job["steps"] += ["func:fun", "ktest:fun", "gates:fun:full"]
    if "over_capacity" in previous:
        job["steps"] += ["overcapacity:fun", "overcapacity:staging"]
    if test_logits:
        job["steps"] += ["logits:staging", "logits:fun"]
    # The pinned baseline's correctness evidence is published (its programs and SDK are unchanged): its checks re-run in this job only
    # when the candidate's same check fails, to tell a regression from a pre-existing failure (decisions.md section 5;
    # devlab_perf.sh "base_if_fail"). Its performance sessions stay: they are the same-runner ABBA of the comparison.
    job["base_if_fail"] = {"func:fun": "func:staging", "ktest:fun": "ktest:staging", "gates:fun:full": "gates:staging:full",
                           "logits:fun": "logits:staging"}
    request["metric_sessions"] = sum(step == "perf:staging:1" for step in job["steps"])
    request["streams4_sessions"] = sum(step == "c4:staging" for step in job["steps"])   # 4 streams as shipped (methodology rule 4)
    if new_gpu:
        # No baseline on this GPU: measure the candidate alone (its own variants and steps).
        job["variants"] = [v for v in job["variants"] if v["name"] not in BASELINE_VARIANTS]
        job["steps"] = [step for step in job["steps"] if not set(step.split(":")[1:2]) & BASELINE_VARIANTS]
    return document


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


def metric_row(old, new, *, acceptance=False, required=True, baseline=True, floor=True):
    valid = lambda value: type(value) in (int, float) and math.isfinite(value) and (
        0 <= value <= 1 if acceptance else value > 0
    )
    old = old if valid(old) else None
    new = new if valid(new) else None
    change = None
    if not baseline:
        # A GPU the baseline card never covered: the candidate's value is new evidence, not a comparison.
        status = "new" if new is not None else "missing"
    elif acceptance and floor and new is None and old is not None and Decimal(str(old)) < ACCEPTANCE_FLOOR:
        # The baseline's drafts were (almost) never accepted there and the candidate proposes none (e.g. its drafter stops
        # past its context limit): no acceptance is lost; that row's throughput is the gate.
        status = "pass"
    elif old is None or new is None:
        status = "skip" if old is new is None and not required else "missing"
    elif old == 0:
        status = "pass"
    else:
        ratio = Decimal(str(new)) / Decimal(str(old))
        change = float((ratio - 1) * 100)
        status = "regression" if ratio <= Decimal(100 - THRESHOLD) / 100 else "pass"
        if acceptance and floor and Decimal(str(old)) - Decimal(str(new)) < ACCEPTANCE_FLOOR:
            status = "pass"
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
    if variant not in ("fun", "funnd", "staging", "stagingnd"):
        raise ValueError("invalid variant in the DevLab registration failure marker")
    lines = serve_lines(out, variant)
    failed = f"FAILED perf-{variant}"
    if failed not in lines:
        raise ValueError("DevLab registration failure marker has no matching terminal status")
    diagnostic = " ".join(line.strip() for line in lines[lines.index(failed) + 1:] if line.strip())
    return {"variant": variant, "step": step, "diagnostic": diagnostic[:4096], "log": f"serve_{variant}.out"}


def read_gates(out, variant, results):
    found = {}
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
    """The variant's throughput and acceptance per row; streams4 from the package as shipped (c4_V.txt, methodology rule 4), or the
    undrafted variant's run (c4_Vnd.txt) of a job written before the rule."""
    perf = out / f"perf_{variant}.jsonl"
    c4 = out / f"c4_{variant}.txt"
    if not c4.exists():
        c4 = out / f"c4_{variant}nd.txt"
    throughput, _, acceptance = loom_sessions(read_rows(perf) if perf.exists() else [], str(c4) if c4.exists() else None)
    return throughput, acceptance


def replaced_kernel_cases(job_dir):
    """Baseline kernel cases that launch a kernel the candidate's programs never launch: a published candidate
    (candidate_programs) generated by another kit replaced (or no longer uses) those kernels, so the old case has no
    counterpart to run."""
    import glob
    launches = {}
    for path in glob.glob(str(job_dir / "fun" / "ktest" / "cases_used*.loom-test")):
        for block in re.split(r"(?m)^(?=check\.case )", Path(path).read_text(encoding="utf-8")):
            m = re.match(r"check\.case public @([\w.]+)", block)
            if m:
                launches[m.group(1)] = set(re.findall(r"kernel\.launch @([\w.]+)", block))
    defined = set()
    for path in glob.glob(str(job_dir / "staging" / "pkg" / "program" / "**" / "*.loom"), recursive=True):
        defined |= set(re.findall(r"kernel\.launch @([\w.]+)\[", Path(path).read_text(encoding="utf-8")))
    return {case for case, used in launches.items() if defined and used - defined - {k for k in used if k.startswith(("test_", "kt_"))}}


def compare(request, out, job_dir=None):
    summary = load(out / "summary.json")
    if summary["job"] != JOB or not summary.get("runner"):
        raise ValueError("results are missing the expected DevLab job or runner identity")
    old, new = (read_gates(out, variant, summary["results"]) for variant in ("fun", "staging"))
    # baseline checks not re-run because the candidate's passed (devlab_perf.sh base_if_fail): no old evidence is needed for them
    not_needed = {step.split(":")[0] for step, result in summary["results"].items()
                  if step.split(":")[1:2] == ["fun"] and str(result).startswith("SKIP (baseline not needed")}

    def base_not_needed(key):
        if key == "kernel_tests" or key.startswith("kernel:"):
            return "ktest" in not_needed
        if key.startswith("functional:"):
            return "func" in not_needed
        if key == "logits":
            return "logits" in not_needed
        return key not in ("compile", "over_capacity") and "gates" in not_needed
    # A generator may replace kernel cases. A formerly passing case still needs
    # corresponding evidence, while a newly added failing case remains a regression.
    gates = {
        key: gate_row(old.get(key), new.get(key))
        for key in sorted(set(request["expected_gates"]) | old.keys() | new.keys())
        if not (key.startswith("kernel:") and key not in old and new[key] in {"pass", "skip"})
    }
    baseline = request.get("mode") != "new"
    if not baseline:   # no baseline: an optional check that skipped is a skip; an expected one stays missing evidence
        for key, row in gates.items():
            if row["new"] == "skip" and key not in request["expected_gates"]:
                row["status"] = "skip"
    for key in request["expected_gates"]:
        if key == "kernel_tests" and request.get("baseline_catalog") and old.get(key) == "skip" and new.get(key) is not None:
            continue   # a catalog baseline has no kernel tests to compare: the candidate's own result decides (gate_row)
        if (baseline and old.get(key) in {None, "skip"} and not (new.get(key) == "pass" and base_not_needed(key))) or new.get(key) is None:
            gates[key]["status"] = "missing"
    for key in request["historical_passing_gates"]:
        if old.get(key) != "fail" and new.get(key) in {"fail", "skip"}:
            gates[key]["status"] = "regression"
    replaced = replaced_kernel_cases(job_dir) if job_dir is not None and request.get("candidate_programs") else set()
    for key in list(gates):
        if key.startswith("kernel:") and key not in new and (old.get(key) in {"skip", "fail"} or key[len("kernel:"):] in replaced):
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
                acceptance=bool(prefix), baseline=baseline,
            )
            if not prefix:
                sessions = request["streams4_sessions"] if key == "streams4" else request["metric_sessions"]
                if min(len(before or ()) if baseline else sessions, len(after or ())) < sessions:
                    metrics[key]["status"] = "missing"
    spec = [gate_acceptance([out / f"gates_{variant}/gates_spec.log", out / f"gates_{variant}.out"])
            for variant in ("fun", "staging")]
    published = spec[0] is None and "gates" in not_needed
    if published:
        spec[0] = request.get("baseline_spec_acceptance")   # the published value: the baseline's gates were not re-run
    if request.get("expected_spec_acceptance") or any(value is not None for value in spec):
        metrics["spec_acceptance"] = metric_row(*spec, acceptance=True, baseline=baseline, floor=False)
        if published:
            # not a same-runner A/B: the old value is the card's; a regression here is re-checked by running the baseline gates
            metrics["spec_acceptance"]["baseline"] = "published"
    return summary["runner"], gates, metrics


def hub_file(repo, revision, path):
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with urlopen(Request(f"https://huggingface.co/{repo}/resolve/{revision}/{path}", headers=headers), timeout=120) as response:
        return response.read()


def published_candidate(request, measured, dest):
    """The whole published package of request["candidate_programs"] (every program set, not only the one this GPU's
    preset installed) with the kit's program fixes, in DEST; every program file this GPU measured must be in it
    byte for byte. Both GPUs stage the same package from it."""
    sys.path.insert(0, str(ROOT / "skills/loom-port-llm/starter"))
    import vt_pages
    repo, _, revision = request["candidate_programs"].partition("@")
    tree = hub_json(f"api/models/{repo}/tree/{revision}?recursive=1")
    names = [entry["path"] for entry in tree if entry.get("type") == "file" and (
        entry["path"].startswith(("program/", "gen/")) or "/" not in entry["path"] and (
            entry["path"].endswith(".loom") or entry["path"] in ("tokenizer.json", "model.json", "llm_config.json")))]
    for name in names:
        data = hub_file(repo, revision, name)
        if name.startswith("program/") and name.endswith("/llm.loom") or name == "program/llm.loom":
            data = vt_pages.fix_listed(data.decode("utf-8")).encode("utf-8")
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        (dest / name).write_bytes(data)
    for path in sorted((measured / "program").rglob("*")):
        if path.is_file() and (dest / path.relative_to(measured)).read_bytes() != path.read_bytes():
            raise ValueError(f"measured {path.relative_to(measured)} differs from the published candidate's")


def stage_package(local, out, baseline_model, baseline_lock, candidate_install, request):
    carried = request.get("candidate_source") == "carried"
    if carried:
        # The published model.json (the fetched one names the old revision as its document origin), with the presets as measured.
        model = {**baseline_model, "presets": {**baseline_model["presets"], **load(local / "model.json")["presets"]}}
    else:
        model = sdk_package.carry_over(baseline_model, load(local / "model.json"))
    cfg = portable_config(load(local / "llm_config.json"))
    generator = cfg["generator"]
    if request.get("candidate_programs"):
        # Published programs: their generator stays as recorded; the dispatched commit applied its program fixes.
        generator["program_fixes"] = {"skills_commit": request["generator_revision"], "programs": request["candidate_programs"]}
    elif carried:
        # The published programs, migrated by the dispatched commit: the generator stamp stays the programs' own.
        generator["sdk_migration"] = {"skills_commit": request["generator_revision"], "from_sdk": request["baseline_sdk"],
                                      "from": f"{request['baseline_repo']}@{request['baseline_revision']}"}
    elif generator["skills_commit"] != request["generator_revision"] or generator.get("dirty") or generator.get("dirty_choices"):
        raise ValueError("candidate generator provenance does not match the clean dispatched commit")
    # The wheel pins the toolchain. Optional branch and commit lookups can differ
    # between runners even when the installed wheel matches byte for byte.
    sdk = {key: candidate_install[key] for key in ("hrx_loom", "source", "wheel_sha256")}
    if not DIGEST.fullmatch(sdk["wheel_sha256"]):
        raise ValueError("candidate SDK did not record the installed wheel fingerprint")
    if not carried and not request.get("candidate_programs"):   # published or carried programs record their own toolchain
        validate_install(generator.get("hrx_loom", {}), sdk)
    if not carried:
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
    size, digest = tokenizer.stat().st_size, hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    if "tokenizer.json" in locked:   # a package-local tokenizer: the lock follows the candidate's file
        locked["tokenizer.json"].update(size=size, sha256=digest)
    else:   # an asset origin (a catalog card's "@checkpoint/tokenizer.json"): fetched from the source, so it must not change
        origins = [o for o in locked if o.rsplit("/", 1)[-1] == "tokenizer.json"]
        if len(origins) != 1:
            raise ValueError(f"the pinned card's lock has no single tokenizer entry ({origins})")
        origin = origins[0]
        entry = locked[origin]
        if (entry.get("sha256"), entry.get("size")) != (digest, size):
            raise ValueError(f"candidate tokenizer differs from the locked asset {origin}")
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
    names = ("staging",) if request.get("mode") == "new" else ("fun", "staging")
    variants = (load(out / f"model_{name}.json") for name in names)
    expected = request["baseline_execution"]
    for name, model in zip(("candidate",) if len(names) == 1 else ("baseline", "candidate"), variants):
        preset = preset_name(model, request["device"])
        execution = model["presets"][preset]["execution"]
        if preset != request["preset"] or any(
            execution.get(key) != value
            for key, value in expected.items()
            if name == "baseline" or key != "pool_capacity" or key in execution
        ):
            raise ValueError(f"{name} did not use the published execution on the selected device")


def skip_report(request, required_bytes=None, reason=None):
    """A GPU the model does not fit (required_bytes) or that is out of scope (reason): no job, and not a failure. The card
    keeps the GPU as unsupported or not_a_target."""
    gpu = card_lib.GPUS[request["device"]]["short"]
    summary = reason or f"Does not fit the {gpu} (needs {required_bytes / 1e9:.1f} GB); not qualified on this GPU."
    extra = {"required_bytes": required_bytes} if reason is None else {"skip_reason": reason}
    return {**report(request), "verdict": "skip", **extra, "summary": summary}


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
    # A catalog card regenerates only when a starter family generator builds its architecture (qwen4exp): the candidate is then
    # build.py's package from this config, as for any generated card.
    if (cfg.get("catalog") and cfg.get("arch") not in FAMILY_GENERATORS) or not model.get("presets"):
        raise ValueError("the pinned catalog package has no compatible LLM regeneration path")
    # a hand-written catalog baseline has no generated kernel tests (ktest SKIP): the regenerated candidate's own kernel tests
    # are then the evidence (compare)
    request["baseline_catalog"] = bool(cfg.get("catalog"))
    info = pinned_card(repo, revision, "info.json")
    lock = pinned_card(repo, revision, "model.json.lock")
    return cfg, pin, model, info, lock


def record_plan_failure(request, output, error):
    print(f"{request['baseline_repo']} on {request['device']}: {error}", file=sys.stderr)
    write(output / "qualification.json", report(
        request, gates={"build": gate_row(None, "fail")}, error=str(error)
    ))


def plan_device(request, output, baseline, bundle_run, shared_presets=None):
    """The device's job, or None when the model does not fit it (a skip report is written instead)."""
    cfg, pin, model, raw_info, lock = baseline
    info = card_lib.normalize(raw_info)
    mode, required = device_mode(info, request["baseline_repo"].split("/")[1], request["device"])
    request["mode"] = mode
    if mode in ("skip", "out_of_scope"):
        write(output / "qualification.json", skip_report(request, required if mode == "skip" else None,
                                                          reason=required if mode == "out_of_scope" else None))
        return None
    document = job_document(request, model, cfg, info, lock, bundle_run, shared_presets)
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
    shared = {}   # device presets a newly covered pool GPU adds; the other GPUs build them too (one package)
    if baseline_error is None and not args.device:
        info, slug = card_lib.normalize(baseline[3]), request["baseline_repo"].split("/")[1]

        def adds_preset(device):
            try:
                return device_mode(info, slug, device)[0] == "new" and card_lib.GPUS[device]["memory_bytes"] is not None
            except ValueError:
                return False
        devices = sorted(devices, key=lambda device: not adds_preset(device))
    for device in devices:
        device_request = {**request, "device": device}
        output = args.output if args.device else args.output / device
        try:
            if baseline_error is not None:
                raise baseline_error
            needs_bundle = plan_device(device_request, output, baseline, args.gufo_bundle_run, shared)
            if device_request.get("mode") == "new" and card_lib.GPUS[device]["memory_bytes"] is not None:
                shared[device_request["preset"]] = device_request["baseline_execution"]
        except (KeyError, OSError, TypeError, ValueError, SystemExit) as error:
            record_plan_failure(device_request, output, error)
        else:
            if needs_bundle is None:
                continue
            matrix.append({"device": device, "labels": json.dumps(card_lib.registry.device(device)["runner"]["labels"]),
                           "needs_bundle": needs_bundle})
    if args.device:   # a skipped GPU (does not fit, out of scope) is not a failure
        return int(not matrix and load(output / "qualification.json").get("verdict") != "skip")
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


def measurement_stop(path):
    """Why DevLab stopped before it wrote its results: the measurement's last FAIL line and the line before it (the failing
    command's own message, e.g. a build error), from the captured measurement output."""
    lines = [line.strip() for line in (path.read_text(encoding="utf-8", errors="replace").splitlines()
                                       if path and path.is_file() else []) if line.strip()]
    fails = [i for i, line in enumerate(lines) if line.startswith("FAIL")]
    if not fails:   # a step that stopped without its FAIL line: the last exception it raised
        errors = [line for line in lines if re.match(r"\w+(Error|Exception)\b.*:", line)]
        return (f"DevLab measurement stopped: {errors[-1]}"[:4096] if errors
                else "DevLab stopped before it recorded results. See the device job's measurement step.")
    i = fails[-1]
    cause = f" {lines[i - 1]}" if i and not lines[i - 1].startswith(("==", "FAIL")) else ""
    return f"DevLab measurement stopped: {lines[i].removeprefix('FAIL: ')}.{cause}"[:4096]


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
        if not (out / "summary.json").is_file():
            raise ValueError(measurement_stop(args.measurement_log))
        pinned = f"{request['baseline_repo']}@{request['baseline_revision']}"
        if (out / "card_revision.txt").read_text(encoding="utf-8").strip() != pinned:
            raise ValueError("DevLab did not fetch the requested baseline commit")
        baseline_programs = (out / "programs_sha256.txt").read_text(encoding="utf-8").strip()
        if not DIGEST.fullmatch(baseline_programs):
            raise ValueError("DevLab did not record the pinned card's programs")
        if request.get("mode") != "new":   # a new GPU has no baseline variant to check
            if (out / "programs_sha256_fun.txt").read_text(encoding="utf-8").strip() != baseline_programs:
                raise ValueError("measured baseline programs differ from the pinned card")
            validate_install(load(out / "sdk_fun.json"), load(args.plan / "baseline_pin.json"))
        request["baseline_programs_sha256"] = baseline_programs
        new_install = load(out / "sdk_staging.json")
        validate_install(new_install, {"hrx_loom": request["candidate_sdk"], "source": "pypi"})
        validate_preset(out, request)
        runner, gates, metrics = compare(request, out, args.job_dir)
        perf = out / "perf_staging.jsonl"   # the decode texts the candidate's rows decoded (prompt_set.py; a set uplift_publish.py records)
        if (pset := rows_prompt_set(perf)) is not None:
            request["prompt_set"] = pset
        candidate = args.job_dir / "staging/pkg"
        candidate_programs = (out / "programs_sha256_staging.txt").read_text(encoding="utf-8").strip()
        if card_lib.programs_sha256(candidate) != candidate_programs or not candidate_programs:
            raise ValueError("candidate programs differ from those recorded on DevLab")
        if request.get("candidate_programs"):
            fetched = (out / "card_revision_staging.txt").read_text(encoding="utf-8").strip()
            if fetched != request["candidate_programs"]:
                raise ValueError(f"DevLab measured {fetched} instead of the candidate programs {request['candidate_programs']}")
        build_log = out / "build_staging.log"   # a carried or published candidate is not built
        log = build_log.read_text(encoding="utf-8") if build_log.is_file() and not request.get("candidate_programs") else ""
        needs = re.findall(r"serve with --memory_bytes=(\d+)", log)
        memory = int(needs[-1]) if needs else None
        dest = args.output / "package"
        args.output.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise ValueError(f"{dest} already exists; use a new output directory")
        with tempfile.TemporaryDirectory(dir=args.output) as scratch:
            portable = Path(scratch) / "package"
            source = candidate
            if request.get("candidate_programs"):   # the published package, every program set (this GPU measured one of them)
                source = Path(scratch) / "published"
                published_candidate(request, candidate, source)
            stage_package(source, portable, load(args.plan / "baseline_model.json"),
                          load(args.plan / "baseline_lock.json"), new_install, request)
            if not request.get("candidate_programs") and card_lib.programs_sha256(portable) != candidate_programs:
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
    plan.add_argument("--candidate-programs",
                      help="ORG/NAME@SHA: qualify these published programs (with the kit's program fixes) instead of a rebuild")
    plan.add_argument("--output", required=True, type=Path)
    collect = actions.add_parser("collect")
    collect.add_argument("--plan", required=True, type=Path)
    collect.add_argument("--job-dir", required=True, type=Path)
    collect.add_argument("--output", required=True, type=Path)
    collect.add_argument("--failure-summary", help="record a runner setup failure before measurement started")
    collect.add_argument("--measurement-log", type=Path, help="the captured DevLab measurement output (why it stopped early)")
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

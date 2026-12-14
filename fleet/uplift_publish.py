#!/usr/bin/env python3
"""Publish one qualified SDK uplift to the Hub and track a staged failure in GitHub."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile

CARD = Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts/card"
sys.path.insert(0, str(CARD))
sys.path.insert(0, str(CARD.parents[2] / "loom-setup/scripts"))
sys.path.insert(0, str(CARD.parents[2] / "loom-port-llm/starter"))
import card_lib  # noqa: E402
import policy_names  # noqa: E402
from sdk_package import PROGRAM_FILES  # noqa: E402
import sdk_pin  # noqa: E402
from promote_staging import git_blob, remote_files, sha256  # noqa: E402
from publish_package import parse_upload_receipt, refuse_dirty  # noqa: E402

PRODUCTION = "loom-fun"
STAGING = "loom-fun-staging"
GITHUB_REPO = "loom-fun/loom-skills"
RECORD = "uplift.json"
QUALIFICATION_DEVICES = ("strix-halo", "radeon-r9700")
PACKAGE_DIGESTS = ("candidate_programs_sha256", "candidate_package_sha256")


def matches(pattern, value):
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def is_commit(value):
    return matches(r"[0-9a-f]{40}", value)


def qualification_record(qualification, same_sdk=False):
    """same_sdk: an optimized rebuild on the baseline's own SDK (a passing qualification only; no SDK move, so no card tag)."""
    if not isinstance(qualification, dict) or type(qualification.get("schema")) is not int or qualification["schema"] != 1:
        raise ValueError("expected qualification schema 1")
    repo = qualification.get("baseline_repo")
    if not matches(r"loom-fun/[A-Za-z0-9][A-Za-z0-9._-]*", repo) or ".." in repo or "--" in repo:
        raise ValueError("qualification requires a canonical loom-fun model card")
    for name in ("baseline_revision", "generator_revision"):
        if not is_commit(qualification.get(name)):
            raise ValueError(f"{name}: expected an immutable Git commit")
    version = r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"
    baseline, candidate = (qualification.get(name) for name in ("baseline_sdk", "candidate_sdk"))
    if not matches(version + r"(?:(?:a|b|rc|\.dev)\d+)?", baseline):
        raise ValueError("baseline_sdk: expected an exact SDK version")
    if not matches(version, candidate):
        raise ValueError("candidate_sdk: expected a released SDK version X.Y.Z")
    base_release = re.match(version, baseline)[0]
    verdict = qualification.get("verdict")
    if same_sdk:
        if candidate != baseline or verdict != "pass":
            raise ValueError("--same-sdk needs a passing qualification on the baseline's own SDK")
    elif tuple(map(int, candidate.split("."))) < tuple(map(int, base_release.split("."))) or candidate == baseline:
        raise ValueError("candidate SDK must be newer than the baseline SDK (an optimized rebuild on the same SDK: --same-sdk)")
    if verdict not in ("pass", "fail"):
        raise ValueError("qualification needs a conclusive pass or fail")
    for name in ("gates", "metrics"):
        if not isinstance(qualification.get(name), dict):
            raise ValueError(f"{name}: expected an evidence object")
    digests = [qualification.get(name) for name in PACKAGE_DIGESTS]
    candidate_available = all(matches(r"[0-9a-f]{64}", digest) for digest in digests)
    if not candidate_available and (verdict != "fail" or digests != [None, None]):
        raise ValueError("qualification requires both candidate digests, or neither for a failed build")
    if verdict == "fail" and "staging_parent" not in qualification:
        raise ValueError("staging requires the reviewed staging parent or null for an absent repository")
    staging_parent = qualification.get("staging_parent")
    if staging_parent is not None and not is_commit(staging_parent):
        raise ValueError("staging_parent must be an immutable commit or null")
    validate_devices(qualification, digests)
    digest = hashlib.sha256(json.dumps(qualification, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode("utf-8")).hexdigest()
    slug = repo.split("/")[1]
    record = {**qualification, "target_repo": repo if verdict == "pass" else f"{STAGING}/{slug}",
              "candidate_available": candidate_available,
              "qualification_sha256": digest}
    if verdict == "fail":
        record["issue_milestone"] = f"Uplift to SDK v{qualification['candidate_sdk']}"
    return record


def validate_devices(qualification, digests):
    reports = qualification.get("device_results")
    if not isinstance(reports, dict) or set(reports) != set(QUALIFICATION_DEVICES):
        raise ValueError("publication requires qualification reports from strix-halo and radeon-r9700")
    pins = ("schema", "baseline_repo", "baseline_revision", "baseline_sdk", "baseline_sdk_selector",
            "candidate_sdk", "candidate_sdk_selector", "generator_revision", "staging_parent")
    package_options = []
    all_pass = True
    for gpu in QUALIFICATION_DEVICES:
        report = reports[gpu]
        if not isinstance(report, dict) or report.get("device") != gpu:
            raise ValueError(f"{gpu}: device report does not match its identity")
        if any(report.get(pin) != qualification.get(pin) for pin in pins):
            raise ValueError(f"{gpu}: device report does not match the combined qualification pins")
        state = report.get("verdict")
        if state not in ("pass", "fail", "skip"):
            raise ValueError(f"{gpu}: device report needs a conclusive pass, fail or skip")
        if state == "skip":   # the model does not fit this GPU (uplift_qualify.device_mode): no evidence, not a failure
            if report.get("gates") or report.get("metrics") or any(report.get(name) for name in PACKAGE_DIGESTS) \
                    or (type(report.get("required_bytes")) is not int) == (not report.get("skip_reason")):
                raise ValueError(f"{gpu}: a skipped GPU must carry only its required memory or its out-of-scope reason")
            continue
        all_pass &= state == "pass"
        pair = [report.get(name) for name in PACKAGE_DIGESTS]
        if all(matches(r"[0-9a-f]{64}", digest) for digest in pair):
            package_options.append(pair)
        elif state != "fail" or pair != [None, None]:
            raise ValueError(f"{gpu}: device report has invalid candidate digests")
        for group in ("gates", "metrics"):
            rows = report.get(group)
            if not isinstance(rows, dict) or (state == "pass" and not rows):
                raise ValueError(f"{gpu}: device report is missing {group} evidence")
            if state == "pass" and any(row["status"] in ("missing", "regression") for row in rows.values()):
                raise ValueError(f"{gpu}: a passing report contains a regression or missing evidence")
    for group in ("gates", "metrics"):
        expected = {f"{gpu}/{name}": row for gpu, report in reports.items() for name, row in report[group].items()}
        if qualification[group] != expected:
            raise ValueError(f"combined {group} does not match the device reports")
    if digests != (package_options[0] if package_options else [None, None]):
        raise ValueError("combined candidate must match the first available qualified package")
    measured = sum(reports[gpu].get("verdict") != "skip" for gpu in QUALIFICATION_DEVICES)
    common_pass = all_pass and measured > 0 and len(package_options) == measured and len(set(map(tuple, package_options))) == 1
    if (qualification["verdict"] == "pass") != common_pass:
        raise ValueError("publication requires both devices to pass the same candidate package")


def sdk_version(config):
    return (config.get("sdk") or sdk_pin.DEFAULT_PIN)["hrx_loom"]


def run_card(script, *args):
    command = [sys.executable, str(CARD / script), *map(str, args)]
    result = subprocess.run(command, capture_output=True, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{script}: {(result.stderr or result.stdout).strip()[-1300:]}")
    return result.stdout


def candidate_evidence(record):
    timestamp = record.get("qualified_at")
    digest = record["candidate_programs_sha256"]
    gpu = record["device"]
    if gpu not in card_lib.GPUS:
        raise ValueError(f"unrecognized qualification device {gpu}")
    if card_lib.xsj_enabled(gpu):
        raise ValueError(f"{gpu} requires qualified XSJ evidence for a generated card")
    source = {"kind": "devlab", "run": record.get("run"), "url": record.get("run_url"),
              "device": None, "hrx_loom": {"hrx_loom": record["candidate_sdk"]}}
    gates = [{"name": name, "status": row["new"], "level": None if name == "kernel_tests" else "full",
              "time": timestamp, "source": source, "programs_sha256": digest}
             for name, row in record["gates"].items() if row["new"] in ("pass", "fail")]
    evidence = {"evidence": card_lib.EVIDENCE_ID, "gpu": gpu, "gates": gates}
    metrics = {name: {"loom": row["new"]} for name, row in record["metrics"].items()
               if name in card_lib.METRIC_KEYS and row["new"] is not None}
    for name, row in metrics.items():
        acceptance = (record["metrics"].get(f"acceptance:{name}") or {}).get("new")
        if acceptance is not None:
            row["acceptance"] = acceptance
    if metrics:
        evidence["performance"] = {"session": {"date": timestamp[:10] if timestamp else None,
                                                "source": source, "programs_sha256": digest,
                                                "aggregate": "median", "metrics": metrics,
                                                # the decode texts of the job's rows (uplift_qualify.py; absent: clock)
                                                **({"prompt_set": record["prompt_set"]} if record.get("prompt_set") not in (None, "clock") else {}),
                                                "runs": {"decode_prefill": record.get("metric_sessions"),
                                                         "streams4": record.get("streams4_sessions")}}}
    return evidence


class CardEvidenceError(ValueError):
    def __init__(self, gpu, detail):
        self.gpu = gpu
        super().__init__(f"{gpu}: {detail}")


def restore_comparisons(old, info, record):
    """Keep independent engine measurements under the original run and date."""
    for gpu, report in record["device_results"].items():
        if report.get("verdict") == "skip":
            continue
        dev = info["devices"].get(gpu, {})
        prior = old["devices"].get(gpu, {})
        perf = dev.get("performance")
        if not perf:
            if record["verdict"] == "pass":
                raise CardEvidenceError(gpu, "missing card performance session")
            continue
        before = prior.get("performance") or {}
        metrics = card_lib.card_metrics(card_lib.gpu_view(old, gpu))
        current = card_lib.card_metrics(card_lib.gpu_view(info, gpu))
        for key, result in report["metrics"].items():
            if key not in card_lib.METRIC_KEYS or result["new"] is None:
                continue
            row = current.get(key, ({}, None))[0]
            if row.get("loom") != result["new"]:
                if record["verdict"] == "pass":
                    raise CardEvidenceError(gpu, f"{key}: card differs from the qualified throughput")
                continue
            previous, index = metrics.get(key, ({}, None))
            if previous.get("baseline") is None:
                continue
            session = before["sessions"][index]
            row["baseline"] = previous["baseline"]
            row["baseline_from"] = previous.get("baseline_from") or {
                "source": session["source"], "date": session["date"], **({"prompt_set": session["prompt_set"]} if session.get("prompt_set") else {})}
            if "baseline_runs" in previous:
                row["baseline_runs"] = previous["baseline_runs"]
        for key in ("baseline", "baselines"):
            if key in before:
                perf[key] = before[key]
        roof = prior.get("roofline")
        if roof:
            if roof.get("drafting"):
                if not dev.get("roofline") and record["verdict"] == "pass":
                    raise CardEvidenceError(gpu, "recompute drafted roofline using candidate acceptance")
            else:
                dev["roofline"] = roof
    for source, metadata in old["sources"].items():
        if info["sources"].setdefault(source, metadata) != metadata:
            raise ValueError(f"conflicting provenance for {source}")


def pool_gpu_settings(record, model):
    """make_info.py arguments for each qualified GPU with its own memory pool (the R9700): the context it served when its
    preset holds less than the default preset's, and the budget it was served with."""
    native = next(iter(model["presets"].values()))["execution"]["context_capacity"]
    args = []
    for gpu in QUALIFICATION_DEVICES:
        report = record["device_results"][gpu]
        if report.get("verdict") == "skip" or not card_lib.GPUS[gpu]["memory_bytes"]:
            continue
        context = (report.get("baseline_execution") or {}).get("context_capacity")
        if context and context < native:
            args.extend(["--served-context", f"{gpu}={context}"])
        if report.get("served_memory_bytes"):
            args.extend(["--gpu-memory", f"{gpu}={report['served_memory_bytes']}"])
    return args


def generate_info(api, out, record):
    old = card_lib.normalize(read_remote(api, record["baseline_repo"], "info.json", record["baseline_revision"]))
    # Keep device entries without attributing the baseline SDK's measurements to the new package.
    references = dict(old)
    old["devices"] = {gpu: {"state": "not_measured"} for gpu in old["devices"].keys() | set(QUALIFICATION_DEVICES)}
    for gpu, report in record["device_results"].items():
        if report.get("verdict") == "skip":   # the card says why: does not fit, or out of scope (later uplifts keep skipping it)
            old["devices"][gpu] = ({"state": "not_a_target", "reason": report["skip_reason"]} if report.get("skip_reason")
                                   else {"state": "unsupported", "required_bytes": report["required_bytes"]})
    old["sources"] = {}
    old["versions"].pop("package", None)
    old["card"].pop("features", None)
    base = out.parent / "baseline-info.json"
    card_lib.write_json(base, old)
    org, _ = record["target_repo"].split("/")
    args = ["build", out, "--from-info", base, "--org", org, "--upstream", "none", "--device-results",
            "none", "--generator-commit", record["generator_revision"], "--report", "generated"]
    evidence_files, memory = [], []
    for gpu in QUALIFICATION_DEVICES:
        report = record["device_results"][gpu]
        if report.get("verdict") == "skip" or any(report[name] != record[name] for name in PACKAGE_DIGESTS):
            continue
        evidence = out.parent / f"evidence-{gpu}.json"
        card_lib.write_json(evidence, candidate_evidence(report))
        evidence_files.append(evidence)
        if report.get("memory_bytes"):
            memory.append(report["memory_bytes"])
    if memory:
        args.extend(["--memory-bytes", max(memory)])
    args.extend(pool_gpu_settings(record, card_lib.load_json(out / "model.json")))
    args.extend(["--evidence", *evidence_files])
    for gpu in QUALIFICATION_DEVICES:
        roof = references["devices"].get(gpu, {}).get("roofline") or {}
        evidence = out.parent / f"evidence-{gpu}.json"
        if roof.get("drafting") and evidence in evidence_files:
            try:
                roof_path = candidate_roofline(out, record, gpu, evidence)
            except (KeyError, ValueError, RuntimeError, OSError) as error:
                if record["verdict"] == "pass":
                    raise CardEvidenceError(gpu, f"candidate roofline: {error}") from error
            else:
                args.append(roof_path)
    run_card("make_info.py", *args)
    info = card_lib.load_json(out / "info.json")
    restore_comparisons(references, info, record)
    card_lib.write_json(out / "info.json", info)


def candidate_roofline(out, record, gpu, evidence):
    """Calculate drafted ceilings from the locked checkpoint headers and candidate session acceptance."""
    import gguf_stub
    from formats import split_parts

    files = card_lib.load_package(out)
    ck = card_lib.package_facts(files)["checkpoint"]
    dest = out.parent / f"roofline-{gpu}.json"
    args = ["roofline", "--package", out, "--gpu", gpu, "--evidence", evidence, "-o", dest]
    context = record["device_results"][gpu]["baseline_execution"]["context_capacity"]
    args.extend(["--served-context", context])
    if (files["cfg"].get("source") or {}).get("kind") != "safetensors":
        fleet = Path(__file__).parent
        slug = record["baseline_repo"].split("/")[1]
        models = card_lib.load_json(fleet / "manifest.json")["models"]
        manifest = (models.get(slug) or {}).get("files")
        for part in split_parts(ck["file"]):
            name = PurePosixPath(part).name
            header = out.parent / name
            if manifest is None:
                # A carried model (fleet/carried.json) has no fleet header dump: read the header of the pinned
                # checkpoint revision from the Hub (range requests, no weights downloaded).
                if not header.exists():
                    blobs = out.parent / "header-blobs"
                    url = f"https://huggingface.co/{ck['repo']}/resolve/{ck['revision']}/{part}"
                    gguf_stub.write_stub(gguf_stub.dump(url, blobs=str(blobs)), header, blobs=str(blobs))
                continue
            entry = manifest[name]
            if (entry["repo"], entry["revision"], entry["path"]) != (ck["repo"], ck["revision"], part):
                raise ValueError(f"checkpoint header differs from the qualified revision: {name}")
            if not header.exists():
                gguf_stub.write_stub(gguf_stub.load(fleet / entry["dump"]), header)
        args.extend(["--gguf", out.parent / PurePosixPath(ck["file"]).name])
    run_card("make_info.py", *args)
    return dest


def generated_path(name):
    path = PurePosixPath(name)
    return (len(path.parts) > 1 and path.parts[0] in PROGRAM_FILES
            or len(path.parts) == 1 and path.suffix == ".loom")


def preserve_assets(api, out, record):
    pins = [(record["baseline_repo"], record["baseline_revision"])]
    if record["verdict"] == "fail" and record["staging_parent"] is not None:
        pins.insert(0, (record["target_repo"], record["staging_parent"]))
    for repo, revision in pins:
        _, files = remote_files(api, repo, revision)
        for name in files:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                raise ValueError(f"{repo}: invalid remote path {name!r}")
            dest = out / path
            if name in (".gitattributes", RECORD) or generated_path(name) or dest.is_file():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(api.hf_hub_download(repo, name, revision=revision), dest)


def compose(api, source, out, record):
    if not record["candidate_available"]:
        out.mkdir()
        card_lib.write_json(out / RECORD, record)
        return
    from uplift_qualify import package_sha256

    if not source.is_dir():
        raise ValueError(f"qualified package directory is missing: {source}")
    if source.is_symlink() or any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError("qualified package must contain regular files and directories")
    shutil.copytree(source, out)
    for name in ("model.json", "model.json.lock", "llm_config.json", "tokenizer.json"):
        if not (out / name).is_file():
            raise ValueError(f"qualified package is missing {name}")
    unresolved = policy_names.unresolved(str(out))
    if unresolved:   # the loader resolves a program's policy name against its set's data: such a component fails to load
        raise ValueError(f"qualified package: programs name policy files outside their set's data: {unresolved}")
    if card_lib.programs_sha256(out) != record["candidate_programs_sha256"]:
        raise ValueError("qualified program digest does not match the candidate")
    if package_sha256(out) != record["candidate_package_sha256"]:
        raise ValueError("qualified package digest does not match the candidate")
    config = card_lib.load_json(out / "llm_config.json")
    if sdk_version(config) != record["candidate_sdk"]:
        raise ValueError("qualified package SDK pin does not match the candidate")
    if record.get("candidate_sdk_selector") and sdk_pin.which(config["sdk"]) != record["candidate_sdk_selector"]:
        raise ValueError("qualified package SDK source does not match the candidate")
    refuse_dirty(out / "llm_config.json")
    (out / ".gitattributes").unlink(missing_ok=True)
    generate_info(api, out, record)
    if package_sha256(out) != record["candidate_package_sha256"]:
        raise ValueError("card generation changed the qualified package")
    preserve_assets(api, out, record)
    card_lib.write_json(out / RECORD, record)
    run_card("render_card.py", out)
    run_card("render_card.py", "--check", out, out / "README.md")
    org, slug = record["target_repo"].split("/")
    run_card("publish_package.py", "upload", out, "--org", org, "--repo", slug, "--dry-run")


def head(api, repo, allow_missing=False):
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        revision, files = remote_files(api, repo)
    except RepositoryNotFoundError as error:
        if allow_missing and getattr(error.response, "status_code", None) == 404:
            return None, {}
        raise
    if not is_commit(revision):
        raise ValueError(f"{repo} has no immutable HEAD")
    return revision, files


def read_remote(api, repo, name, revision):
    return card_lib.load_json(api.hf_hub_download(repo, name, revision=revision))


def package_config(api, repo, revision):
    """The package's SDK-bearing config at REVISION: llm_config.json, else catalog.json (a catalog package)."""
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return read_remote(api, repo, "llm_config.json", revision)
    except EntryNotFoundError:
        return read_remote(api, repo, "catalog.json", revision)


def check_baseline(api, record, current):
    repo, expected = record["baseline_repo"], record["baseline_revision"]
    if current != expected:
        raise ValueError(f"{repo} moved from qualified baseline {expected} to {current}; rerun qualification")
    config = package_config(api, repo, expected)
    if sdk_version(config) != record["baseline_sdk"]:
        raise ValueError(f"{repo}@{expected} SDK pin differs from the qualified baseline")
    if record.get("baseline_sdk_selector") and sdk_pin.which(config.get("sdk") or sdk_pin.DEFAULT_PIN) != record["baseline_sdk_selector"]:
        raise ValueError(f"{repo}@{expected} SDK source differs from the qualified baseline")


def same_sdk_ancestor(api, repo, tagged, revision, sdk):
    """True when TAGGED is an earlier commit of REVISION's history that pins the same SDK: an existing prior-SDK tag made
    before a later non-SDK commit (e.g. the Hub's config.json download marker) still marks a card on that SDK."""
    history = {c.commit_id for c in api.list_repo_commits(repo, revision=revision)}
    if tagged not in history:
        return False
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return sdk_version(package_config(api, repo, tagged)) == sdk
    except EntryNotFoundError:
        return False   # no package config at the tagged commit: not a card on that SDK


def ensure_tag(api, record, create):
    repo, revision = record["baseline_repo"], record["baseline_revision"]
    tag = f"v{record['baseline_sdk']}"

    def exists():
        if tag not in {ref.name for ref in api.list_repo_refs(repo).tags}:
            return False
        tagged = api.model_info(repo, revision=tag).sha
        if tagged != revision and not same_sdk_ancestor(api, repo, tagged, revision, record["baseline_sdk"]):
            raise ValueError(f"{repo} tag {tag} points to {tagged}, expected {revision}")
        return True

    if not exists():
        if not create:
            raise ValueError(f"{repo} is missing the prior SDK tag {tag}")
        try:
            api.create_tag(repo, tag=tag, revision=revision, tag_message=f"Last card on Loom SDK {tag}")
        except Exception:
            if not exists():
                raise
        if not exists():
            raise RuntimeError(f"{repo} tag {tag} could not be verified")
    return tag


def same_upload(api, repo, revision, files, out, record):
    if RECORD not in files or read_remote(api, repo, RECORD, revision) != record:
        return False
    if not record["candidate_available"]:
        return True
    local = {path.relative_to(out).as_posix(): path for path in out.rglob("*") if path.is_file()}
    if set(local) - {".gitattributes"} != set(files) - {".gitattributes"}:
        return False
    return all((sha256(local[name]) if kind == "lfs" else git_blob(local[name])) == digest
               for name, (kind, digest) in files.items() if name != ".gitattributes")


def stage_seed(api, repo, current, files):
    if current is None:
        # An interrupted repo creation can be resumed only from a verified empty seed.
        api.create_repo(repo, repo_type="model", exist_ok=True)
        current, files = head(api, repo)
    if set(files) - {".gitattributes"}:
        raise ValueError(f"{repo} was created after target selection and is already populated")
    commits = api.list_repo_commits(repo)
    if len(commits) != 1 or commits[0].commit_id != current:
        raise ValueError(f"{repo} has no verifiable seed-only parent")
    return current


def gh_api(path, payload=None, method=None):
    command = ["gh", "api", path]
    data = None
    if payload is None:
        command.extend(["--paginate", "--slurp"])
    else:
        command.extend(["-X", method, "--input", "-"])
        data = json.dumps(payload)
    result = subprocess.run(command, input=data, capture_output=True, encoding="utf-8", timeout=60)
    if result.returncode:
        raise RuntimeError(f"GitHub {path}: {result.stderr.strip()[-1000:]}")
    value = json.loads(result.stdout)
    return [entry for page in value for entry in page] if payload is None else value


def issue_milestone(record, create):
    title = f"Uplift to SDK v{record['candidate_sdk']}"
    milestones = f"repos/{GITHUB_REPO}/milestones"

    def find_milestone():
        return next((m for m in gh_api(f"{milestones}?state=all&per_page=100") if m["title"] == title), None)

    milestone = find_milestone()
    if milestone is None and create:
        try:
            milestone = gh_api(milestones, {"title": title}, "POST")
        except (RuntimeError, subprocess.TimeoutExpired):
            # GitHub enforces unique milestone titles. A concurrent model may have created this one.
            milestone = find_milestone()
            if milestone is None:
                raise
    return milestone


def issue_marker(record):
    return f"<!-- loom-uplift {record['baseline_repo']} v{record['candidate_sdk']} -->"


def find_issue(milestone, marker, state):
    issues = f"repos/{GITHUB_REPO}/issues"
    return next((i for i in gh_api(f"{issues}?state={state}&milestone={milestone}&per_page=100")
                 if "pull_request" not in i and marker in (i.get("body") or "")), None)


def staging_issue(record, commit, endpoint):
    """The caller serializes publish jobs for each model, including GitHub issue creation."""
    title = record["issue_milestone"]
    number = issue_milestone(record, create=True)["number"]
    slug = record["baseline_repo"].split("/")[1]
    marker = issue_marker(record)
    qualification = f"<!-- qualification {record['qualification_sha256']} -->"
    candidate = (f"- [Staged candidate]({endpoint}/{record['target_repo']}/tree/{commit})\n"
                 if record["candidate_available"] else f"- Candidate package unavailable for `{record['target_repo']}`.\n")
    checks = [f"`{name}` ({row['status']})" for group in ("gates", "metrics")
              for name, row in sorted(record[group].items()) if row["status"] in ("regression", "missing")]
    details = f"\nChecks needing follow-up ({len(checks)})\n\n" + ", ".join(checks[:30]) + "\n" if checks else ""
    diagnostics = []
    for gpu, evidence in record["device_results"].items():
        if evidence["verdict"] == "fail" and evidence.get("summary"):
            diagnostics.append(f"- {gpu}: {evidence['summary']}")
    if diagnostics:
        details = "\nDevice failures\n\n" + "\n".join(diagnostics) + "\n" + details
    if record.get("run_url"):
        details += f"\n[DevLab logs and artifacts]({record['run_url']})\n"
    body = (
        f"SDK v{record['candidate_sdk']} qualification failed for `{record['baseline_repo']}`.\n\n"
        f"- [Production baseline on SDK v{record['baseline_sdk']}]"
        f"({endpoint}/{record['baseline_repo']}/tree/{record['baseline_revision']})\n"
        f"{candidate}"
        f"- [Gate and performance evidence]({endpoint}/{record['target_repo']}/blob/{commit}/{RECORD})\n"
        f"{details}\n"
        f"{marker}\n{qualification}"
    )
    issues = f"repos/{GITHUB_REPO}/issues"
    issue = find_issue(number, marker, "all")
    if issue is None:
        try:
            issue = gh_api(issues, {"title": f"{title} · {slug}", "body": body, "milestone": number}, "POST")
        except (RuntimeError, subprocess.TimeoutExpired):
            issue = find_issue(number, marker, "all")
            if issue is None:
                raise
    elif qualification not in issue["body"]:
        issue = gh_api(f"{issues}/{issue['number']}", {"body": body, "state": "open"}, "PATCH")
    return {"number": issue["number"], "url": issue["html_url"], "milestone": number}


def close_issue(record):
    milestone = issue_milestone(record, create=False)
    if milestone is None:
        return None
    issue = find_issue(milestone["number"], issue_marker(record), "all")
    if issue is None:
        return None
    if issue["state"] == "open":
        issue = gh_api(f"repos/{GITHUB_REPO}/issues/{issue['number']}",
                       {"state": "closed", "state_reason": "completed"}, "PATCH")
    return {"number": issue["number"], "url": issue["html_url"], "milestone": milestone["number"],
            "state": issue["state"]}


def commit_bundle(api, repo, out, parent, message, obsolete):
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete

    operations = [CommitOperationDelete(path_in_repo=name, is_folder=False) for name in obsolete]
    operations.extend(CommitOperationAdd(path_in_repo=path.relative_to(out).as_posix(), path_or_fileobj=str(path))
                      for path in sorted(out.rglob("*")) if path.is_file())
    return api.create_commit(repo_id=repo, operations=operations, parent_commit=parent, commit_message=message)


def publish(api, out, record, report, tag=True):
    repo = record["target_repo"]
    prod = record["baseline_repo"]
    passed = record["verdict"] == "pass"
    parent = record["baseline_revision"] if passed else record["staging_parent"]
    endpoint = api.endpoint.rstrip("/")
    current, files = head(api, repo, allow_missing=parent is None)
    if not passed or current == parent:
        check_baseline(api, record, current if passed else head(api, prod)[0])
    if same_upload(api, repo, current, files, out, record):
        commit = current
        report["upload"] = {"repo": repo, "commit": commit, "url": f"{endpoint}/{repo}/commit/{commit}",
                            "reconciled": True}
        if passed and tag:
            report["tag"] = ensure_tag(api, record, create=False)
    else:
        if parent is None:
            parent = stage_seed(api, repo, current, files)
        elif current != parent:
            raise ValueError(f"{repo} moved from reviewed parent {parent} to {current}; rerun qualification")
        obsolete = []
        if record["candidate_available"]:
            extra = [name for name in files if name != ".gitattributes" and not (out / name).is_file()]
            if any(not generated_path(name) for name in extra):
                raise ValueError(f"{repo}: remote assets absent from the qualified card: {sorted(extra)}")
            obsolete = sorted(extra)
        if passed and tag:
            report["tag"] = ensure_tag(api, record, create=True)
        elif not passed:
            check_baseline(api, record, head(api, prod)[0])
        message = (f"Optimized card on Loom SDK v{record['candidate_sdk']}" if not tag
                   else f"Qualify Loom SDK v{record['candidate_sdk']} ({record['verdict']})")
        if record["candidate_available"] and not obsolete:
            org, slug = repo.split("/")
            stdout = run_card("publish_package.py", "upload", out, "--org", org, "--repo", slug,
                              "--parent-commit", parent, "--message", message)
        else:
            if obsolete:
                result = commit_bundle(api, repo, out, parent, message, obsolete)
            else:
                result = api.upload_file(repo_id=repo, path_or_fileobj=out / RECORD, path_in_repo=RECORD,
                                         commit_message=message, parent_commit=parent)
            stdout = json.dumps({"repo": repo, "parent_commit": parent, "commit": result.oid, "url": result.commit_url})
        upload = parse_upload_receipt(stdout, repo, parent, endpoint)
        report["upload"] = upload
        commit = upload["commit"]
        verified, uploaded_files = remote_files(api, repo, commit)
        if not same_upload(api, repo, verified, uploaded_files, out, record):
            raise RuntimeError(f"{repo}@{commit}: uploaded package or qualification evidence differs")
    if head(api, repo)[0] != commit:
        raise RuntimeError(f"{repo} moved after publishing {commit}")
    if passed:
        issue = close_issue(record) if tag else None   # a same-SDK republish closes no SDK-uplift issue
        if issue is not None:
            report["issue"] = issue
    else:
        check_baseline(api, record, head(api, prod)[0])
        report["issue"] = staging_issue(record, commit, endpoint)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qualification", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("--report", type=Path, required=True, help="write a local publication receipt")
    parser.add_argument("--execute", action="store_true", help="publish the verified bundle and file a staged issue")
    parser.add_argument("--same-sdk", action="store_true",
                        help="publish a passing optimized rebuild on the baseline's own SDK (no prior-SDK card tag)")
    args = parser.parse_args(argv)
    report = {"schema": 1, "status": "failed"}
    try:
        qualification = card_lib.load_json(args.qualification)
        record = qualification_record(qualification, args.same_sdk)
        report.update({key: record[key] for key in ("baseline_repo", "baseline_revision", "baseline_sdk",
                                                    "candidate_sdk", "target_repo", "verdict", "qualification_sha256",
                                                    "candidate_available")})
        if record["verdict"] == "fail":
            report["staging_parent"] = record["staging_parent"]
        api = None
        if args.execute or record["candidate_available"]:
            from huggingface_hub import HfApi

            api = HfApi()
        with tempfile.TemporaryDirectory(prefix="loom-uplift-publish-") as directory:
            out = Path(directory) / "card"
            try:
                compose(api, args.package, out, record)
            except CardEvidenceError as error:
                device = qualification["device_results"][error.gpu]
                device.update(verdict="fail", summary=str(error))
                gate = {"old": "pass", "new": "fail", "status": "regression"}
                device["gates"]["card_benchmarks"] = gate
                qualification["gates"][f"{error.gpu}/card_benchmarks"] = gate
                qualification.update(verdict="fail", summary=str(error))
                record = qualification_record(qualification)
                report.update({key: record[key] for key in ("target_repo", "verdict", "qualification_sha256",
                                                             "staging_parent")})
                out = Path(directory) / "staged-card"
                compose(api, args.package, out, record)
            if args.execute:
                publish(api, out, record, report, tag=not args.same_sdk)
                report["status"] = "published" if record["verdict"] == "pass" else "staged"
            else:
                report["status"] = "dry-run"
    except (Exception, SystemExit) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        print(report["error"], file=sys.stderr)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    card_lib.write_json(args.report, report)
    print(json.dumps(report, sort_keys=True))
    return int(report["status"] == "failed")


if __name__ == "__main__":
    sys.exit(main())

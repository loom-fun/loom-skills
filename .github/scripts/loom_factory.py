"""Helpers for the loom-factory workflow.

  select   rank the trending GGUF chat LLMs from the approved publishers that fit a
           Strix Halo, and pick the first one that has no Loom package on the target org yet
  publish  upload a finished Loom package to the target org, with its card (README.md, info.json:
           skills/loom-benchmark/scripts/card, schema loom-card/2) and the run's REPORT.md

Only `publish` needs huggingface_hub; `select` uses the HTTP API with the standard library.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request

HF = "https://huggingface.co"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "skills", "loom-kb"))
import registry  # noqa: E402
# Quant files the loom-port-llm starter has dequant helpers for, in order of preference.
QUANTS = registry.file_quants()   # skills/loom-kb/quant/file_quants.json
SHARD = re.compile(r"-\d{5}-of-\d{5}(?=\.gguf$)", re.I)
GIB = 2**30
# Hugging Face organizations whose GGUF repositories scheduled runs may convert: original model
# developers and established quantization providers (organization accounts, not individuals).
PUBLISHERS = [
    "unsloth", "ggml-org", "lmstudio-community",
    "Qwen", "google", "microsoft", "amd", "nvidia", "meta-llama", "mistralai", "deepseek-ai", "openai",
    "ibm-granite", "Intel", "tencent", "LiquidAI", "allenai", "HuggingFaceTB", "tiiuae", "CohereLabs",
    "LGAI-EXAONE", "zai-org", "openbmb", "internlm", "JetBrains",
]
# The card generator (README.md and info.json are rendered from data, never written by hand).
CARD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "skills", "loom-benchmark", "scripts", "card")


def get(url, token=None):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        nxt = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
        return json.load(r), nxt.group(1) if nxt else None


def ranked_gguf_repos(publishers, token, per_publisher):
    """GGUF repos of `publishers`, highest Hugging Face trending score first."""
    repos = []
    for author in publishers:
        q = urllib.parse.urlencode([("author", author), ("filter", "gguf"), ("sort", "trendingScore"),
                                    ("direction", "-1"), ("limit", str(per_publisher)),
                                    ("expand[]", "trendingScore"), ("expand[]", "downloads"),
                                    ("expand[]", "gated"), ("expand[]", "private"), ("expand[]", "disabled"),
                                    ("expand[]", "gguf"), ("expand[]", "pipeline_tag")])
        repos += get(f"{HF}/api/models?{q}", token)[0]
    return sorted(repos, key=lambda m: -(m.get("trendingScore") or 0))


def is_sidecar(path):
    """Vision projectors, imatrix files and speculative-decoding draft heads are not the model."""
    name = os.path.basename(path).lower()
    return "mmproj" in name or "imatrix" in name or name.startswith("mtp") or "fastmtp" in name


def pick_weights(repo, params, token):
    """The preferred quant of `repo` as (quant, [files], total_bytes, labels), or None. Shards are summed.

    labels: the distinct quant labels (quant_labels) of the repo's model files; the card name carries the quant when there are several."""
    files, url = [], f"{HF}/api/models/{repo}/tree/main?recursive=true"
    while url:
        page, url = get(url, token)
        files += [f for f in page if f.get("type") == "file" and f["path"].lower().endswith(".gguf")]
    groups = {}
    for f in files:
        if is_sidecar(f["path"]):
            continue
        groups.setdefault(SHARD.sub("", f["path"]), []).append(f)
    labels = quant_labels([f["path"] for f in files], source_name(repo))
    # Below ~3.2 bits/param the file can't hold the whole model at any of QUANTS.
    floor = 0.4 * (params or 0)
    for quant in QUANTS:
        pat = re.compile(rf"(^|[-_./]){quant}([-.]|$)", re.I)
        # Plain quants before vendor variants (e.g. unsloth's UD-Q4_K_M), then the smallest.
        hits = sorted(((not re.search(r"(^|[-_./])UD-", k, re.I), -sum(f["size"] for f in g), k, g)
                       for k, g in groups.items() if pat.search(k) and sum(f["size"] for f in g) >= floor),
                      reverse=True)
        if hits:
            _, neg, _, g = hits[0]
            return quant, sorted(f["path"] for f in g), -neg, labels
    return None


SUFFIX = "-loom"   # every card's repo name ends so; a new card just carries no publisher prefix
QUANT_TAIL = re.compile(r"(?i)(?<![A-Za-z0-9])((?:UD-)?(?:i?q\d\w*|bf16|f16|f32|mxfp4\w*))$")


def source_name(source):
    """The model name of a source repo `owner/name`: the name without a -GGUF suffix."""
    return re.sub(r"[-_.]?gguf$", "", source.split("/")[-1], flags=re.I)


def quant_label(path, name):
    """The quant of a GGUF file: its name beyond the model name (`Qwen4-35B-A3B-UD-Q4_K_XL.gguf` -> `UD-Q4_K_XL`); a file name that
    does not start with the model name falls back to the quant it ends in (`gemma-4-31B-it-Q4_0.gguf` -> `Q4_0`), else its whole stem."""
    stem = re.sub(r"(?i)\.gguf$", "", SHARD.sub("", os.path.basename(path)))
    m = re.match(r"(?i)" + re.escape(name) + r"[-_.]+(.+)$", stem)
    if m:
        return m.group(1)
    t = QUANT_TAIL.search(stem)
    return t.group(1) if t else stem


def quant_labels(paths, name):
    """The distinct quant labels (case-insensitive) of the model files among PATHS (shards are one file; mmproj and MTP sidecars are not models)."""
    return sorted({quant_label(p, name).lower() for p in paths if p.lower().endswith(".gguf") and not is_sidecar(p)})


def old_style_name(source):
    """The repo name a card of SOURCE had before the rule: `<owner>-<model>-loom`, cut to 96 characters as then."""
    return f"{source.split('/')[0]}-{source_name(source)}{SUFFIX}"[:96]


def old_quants(source, org, bases, picked, labels, token):
    """{repo: quant label (lower case) or None if unreadable} of the old-style cards of SOURCE, read from each card's model.json.lock
    (`files[].origin` is `@checkpoint/<file>.gguf`; one fetch per card). Empty unless the source offers several quants (a single-quant
    source reuses its old-style card whatever the lock says, no fetch) and a file is picked."""
    if not picked or len(set(labels)) < 2:
        return {}
    name, out = source_name(source), {}
    for repo, b in sorted(bases.items()):
        if repo.split("/", 1)[-1].lower() != old_style_name(source).lower() or source.lower() not in {x.lower() for x in b}:
            continue
        try:
            lock = get(f"{HF}/{repo}/resolve/main/model.json.lock", token)[0]
            held = {quant_label(f["origin"], name).lower() for f in lock["files"]
                    if f["origin"].lower().endswith(".gguf") and not is_sidecar(f["origin"])}
        except Exception:
            held = set()
        out[repo] = next(iter(held)) if len(held) == 1 else None
    return out


def target_name(source, org, bases, picked=None, labels=(), held=None):
    """(`org/<model>-loom`, problem): the repo a new card of SOURCE is published to, and why it must not be, if so.

    No publisher prefix. The quant joins the name (`org/<model>-<quant>-loom`) when the source repo offers several quants, that is when
    LABELS (quant_labels of its .gguf files, mmproj and MTP sidecars excluded) holds more than one; PICKED is the chosen file.
    A source with one quant gives `<model>-loom`. A name over Hugging Face's 96 characters cuts the model name, never the quant or the suffix.
    Cards named before the rule (`<publisher>-<model>-loom`) keep their names: the old-style card of SOURCE, or the card already at the
    new name, is the target (the card updates in place instead of being duplicated); both existing is refused, so is another source at
    the final name (publishing there would replace that package). For a source with several quants the old-style card is reused only when
    it holds the picked quant: HELD is {old-style repo: its quant label} (old_quants, read from the card's model.json.lock); another quant
    gets the new name, and a card whose quant is unknown (None) is refused.
    """
    name = source_name(source)
    quant = quant_label(picked, name) if picked and len(set(labels)) > 1 else ""
    tail = f"-{quant}" if quant else ""
    final = f"{name[:96 - len(SUFFIX) - len(tail)]}{tail}{SUFFIX}"
    old = old_style_name(source)
    mine = sorted(r for r, b in bases.items() if r.split("/", 1)[-1].lower() in (final.lower(), old.lower())
                  and source.lower() in {x.lower() for x in b})
    if quant:
        keep = []
        for r in mine:
            if r.split("/", 1)[-1].lower() != old.lower():
                keep.append(r)
                continue
            q = (held or {}).get(r)
            if q is None:
                return f"{org}/{final}", f"{r}: its model.json.lock does not say which quant it holds, so it is neither reused nor left beside a new card; check the card"
            if q == quant.lower():
                keep.append(r)
        mine = keep
    if len(mine) > 1:
        return f"{org}/{final}", f"{', '.join(mine)} all hold the Loom package of {source}; name the one to update"
    target = mine[0] if mine else f"{org}/{final}"
    # Hugging Face repo names are case-insensitive.
    taken = [s for repo, b in bases.items() if repo.lower() == target.lower() for s in b]
    clash = next((s for s in taken if s.lower() != source.lower()), None)
    return target, (f"{target} already holds the Loom package of {clash}; publishing {source} there would replace it" if clash else None)


def published(org, token):
    """The source GGUF repos each repo on `org` declares as base_model, by repo id."""
    bases, url = {}, f"{HF}/api/models?author={org}&limit=100&expand[]=cardData"
    while url:
        page, url = get(url, token)
        for m in page:
            base = (m.get("cardData") or {}).get("base_model") or []
            bases[m["id"]] = [base] if isinstance(base, str) else base
    return bases


def slug(repo):
    return repo.replace("/", "__")


def explicit(a, token):
    """The pick for a user-named checkpoint `org/repo` or `org/repo:path/in/repo.gguf`."""
    rid, _, path = a.checkpoint.strip().partition(":")
    q = urllib.parse.urlencode([("expand[]", "gguf"), ("expand[]", "gated"), ("expand[]", "downloads"),
                                ("expand[]", "trendingScore")])
    m, _ = get(f"{HF}/api/models/{rid}?{q}", token)
    g = m.get("gguf") or {}
    if path:
        files, url = [], f"{HF}/api/models/{rid}/tree/main?recursive=true"
        while url:
            page, url = get(url, token)
            files += [f for f in page if f.get("type") == "file"]
        group = [f for f in files if SHARD.sub("", f["path"]) == SHARD.sub("", path)]
        if not group:
            sys.exit(f"{path} not found in {rid}")
        quant = next((q for q in QUANTS if re.search(rf"(^|[-_./]){q}([-.]|$)", path, re.I)), "custom")
        w = quant, sorted(f["path"] for f in group), sum(f["size"] for f in group), quant_labels([f["path"] for f in files], source_name(rid))
    else:
        w = pick_weights(rid, g.get("total"), token)
        if not w:
            sys.exit(f"{rid} has no {'/'.join(QUANTS)} file; name one with {rid}:<file.gguf>")
    if w[2] > a.max_gib * GIB:
        sys.exit(f"{rid} {w[0]} is {w[2] / GIB:.1f} GiB, over the {a.max_gib} GiB Strix Halo budget")
    if m.get("gated"):
        print(f"warning: {rid} is gated; the HF_LOOM_FACTORY account must have accepted its license")
    approved = rid.split("/")[0].lower() in {p.lower() for p in PUBLISHERS}
    bases = published(a.org, token)
    target, problem = target_name(rid, a.org, bases, w[1][0], w[3], old_quants(rid, a.org, bases, w[1][0], w[3], token))
    if problem:
        sys.exit(problem)
    sources = {s.lower() for b in bases.values() for s in b}
    note = "" if approved else ", publisher not on the approved list"
    return {"rank": 0, "repo": rid, "trending": m.get("trendingScore"), "downloads": m.get("downloads"),
            "architecture": g.get("architecture"),
            "params_b": round((g.get("total") or 0) / 1e9, 1), "quant": w[0], "files": w[1],
            "gib": round(w[2] / GIB, 1), "target": target,
            "status": f"todo (requested; already published, will update{note})" if rid.lower() in sources
            else f"todo (requested{note})"}


def cmd_select(a):
    token = os.environ.get("HF_TOKEN") or None
    if a.checkpoint:
        pick = explicit(a, token)
        json.dump({"org": a.org, "max_gib": a.max_gib, "top": [pick], "skipped": [], "pick": pick},
                  open(a.out, "w", encoding="utf-8"), indent=1)
        return report(a, [pick], [], pick, f"### Requested checkpoint (fits in {a.max_gib} GiB)")

    attempts = {}
    if a.attempts_file and os.path.exists(a.attempts_file):
        for line in open(a.attempts_file, encoding="utf-8"):
            m = re.match(r"loom-factory-attempt-(.+)-\d+$", line.strip())
            if m:
                attempts[m.group(1)] = attempts.get(m.group(1), 0) + 1
    bases = published(a.org, token)
    sources = {s.lower() for b in bases.values() for s in b}

    top, skipped = [], []
    for m in ranked_gguf_repos(PUBLISHERS, token, a.per_publisher):
        if len(top) >= a.top:
            break
        rid, g = m["id"], m.get("gguf") or {}
        why = None
        if m.get("private") or m.get("disabled"):
            why = "private/disabled"
        elif m.get("gated"):
            why = f"gated ({m['gated']})"
        elif not g.get("chat_template") or m.get("pipeline_tag") in ("feature-extraction", "sentence-similarity"):
            why = f"not a chat LLM (arch {g.get('architecture', '?')}, {m.get('pipeline_tag') or 'no pipeline tag'})"
        if not why:
            w = pick_weights(rid, g.get("total"), token)
            if not w:
                why = "no " + "/".join(QUANTS) + " file"
            elif w[2] > a.max_gib * GIB:
                why = f"{w[0]} is {w[2] / GIB:.1f} GiB > {a.max_gib} GiB"
        if not why:
            target, why = target_name(rid, a.org, bases, w[1][0], w[3], old_quants(rid, a.org, bases, w[1][0], w[3], token))
        if why:
            skipped.append({"repo": rid, "trending": m.get("trendingScore"), "reason": why})
            continue
        done = rid.lower() in sources
        tries = attempts.get(slug(rid), 0)
        top.append({"rank": len(top) + 1, "repo": rid, "trending": m.get("trendingScore"),
                    "downloads": m.get("downloads"),
                    "architecture": g.get("architecture"), "params_b": round((g.get("total") or 0) / 1e9, 1),
                    "quant": w[0], "files": w[1], "gib": round(w[2] / GIB, 1), "target": target,
                    "status": "published" if done else (f"failed {tries}x, skipped" if tries >= a.max_attempts
                                                        else "todo" + (f" (failed {tries}x)" if tries else ""))})
    pick = next((t for t in top if t["status"].startswith("todo")), None)
    result = {"org": a.org, "max_gib": a.max_gib, "top": top, "skipped": skipped, "pick": pick}
    json.dump(result, open(a.out, "w", encoding="utf-8"), indent=1)
    report(a, top, skipped, pick,
           f"### Top {len(top)} GGUF chat LLMs from the {len(PUBLISHERS)} approved publishers "
           f"(by Hugging Face trending score) that fit in {a.max_gib} GiB")


def report(a, top, skipped, pick, title):
    lines = [title, "", "| # | Source repo | Trending | Downloads (30d) | Arch | Params | Quant | Size | Status |",
             "|---|---|---|---|---|---|---|---|---|"]
    for t in top:
        mark = " **← this run**" if pick and t["repo"] == pick["repo"] else ""
        lines.append(f"| {t['rank'] or '-'} | [{t['repo']}]({HF}/{t['repo']}) | {t['trending'] or 0} | "
                     f"{t['downloads'] or 0:,} | "
                     f"{t['architecture']} | {t['params_b']}B | {t['quant']} | {t['gib']} GiB | {t['status']}{mark} |")
    if skipped:
        lines += ["", f"<details><summary>{len(skipped)} higher-ranked GGUF repos skipped</summary>", "",
                  *[f"- {s['repo']} (trending {s['trending'] or 0}): {s['reason']}" for s in skipped], "", "</details>"]
    lines += ["", f"Selected: `{pick['repo']}` ({', '.join(pick['files'])}) → `{pick['target']}`" if pick
              else "Nothing to do: every model in the list is published or out of attempts."]
    summary = "\n".join(lines) + "\n"
    sys.stdout.write(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8").write(summary)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"found={'true' if pick else 'false'}\n")
            if pick:
                f.write(f"source={pick['repo']}\ntarget={pick['target']}\nslug={slug(pick['repo'])}\n"
                        f"quant={pick['quant']}\nfiles={json.dumps(pick['files'])}\ngib={pick['gib']}\n")


def cmd_publish(a):
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    pkg = os.path.join(a.work, "pkg")
    for need in ("model.json", "program"):
        if not os.path.exists(os.path.join(pkg, need)):
            sys.exit(f"package incomplete: {need} missing in {pkg}")
    if not any(f.endswith(".loom") for _, _, fs in os.walk(pkg) for f in fs):
        sys.exit(f"no .loom files in {pkg}")
    src = api.model_info(a.source, expand=["cardData"])
    license_ = (src.card_data or {}).get("license") if src.card_data else None
    files = json.loads(a.files)

    def read(name, parse=False):
        p = os.path.join(a.work, name)
        if not os.path.isfile(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f) if parse else f.read()

    # loom-fetch takes the GGUF from the source repo at the revision the port was validated on.
    revision = (read("source.json", True) or {}).get("revision") or src.sha
    card_path = os.path.join(pkg, "model.json")
    with open(card_path, encoding="utf-8") as f:
        model = json.load(f)
    by_name = {os.path.basename(f): f for f in files}
    model["origins"] = {"checkpoint": {"kind": "hf", "repository": a.source, "revision": revision}}
    for variant in model.get("variants", {}).values():
        for service in variant.get("services", {}).values():
            for param in service.get("parameters", {}).values():
                for entry in param.get("files", []):
                    upstream = by_name.get(os.path.basename(entry["path"]))
                    if not upstream:
                        sys.exit(f"{entry['path']} in model.json is not a file of {a.source}; "
                                 "loom-fetch could not acquire it")
                    entry["origin"] = f"@checkpoint/{upstream}"
    with open(card_path, "w", encoding="utf-8") as f:
        json.dump(model, f, indent=1)
        f.write("\n")
    subprocess.run([a.loom_fetch, card_path, "--update-lock", "--all-variants", "--no-input", "--quiet"],
                   check=True)
    # Always name the preset (a preset added later must not break this command: loom-fetch refuses a multi-preset card without one).
    # Shared materialization fails on Windows; copy works everywhere.
    presets = list(model.get("presets", {}))
    install = model["model"]["id"].split("/")[-1]
    fetch_args = [f"{HF}/{a.target}/resolve/main/model.json",
                  f"--preset={presets[0]}", "--materialize=copy"]
    # No --memory_bytes: the default elastic pool has no limit, and any fixed value is a guess per machine.
    serve_args = ["'--device=amdgpu://?completion_spin_ns=4294967295'"]  # active wait keeps the fabric clocks up (loom-setup serve.sh)
    fetch = " ".join(["loom-fetch", *fetch_args, f"--output={install}"])
    serve = " ".join(["loom-serve", f"--model={install}/model.json", *serve_args])

    api.create_repo(a.target, repo_type="model", private=a.private, exist_ok=True)
    write_card(a, pkg, install, license_)
    # REPORT.md (the run's narrative and methodology) is uploaded as its own file; the card links to it.
    api.upload_folder(repo_id=a.target, folder_path=pkg,
                      ignore_patterns=["parameter/*", "*.gguf", ".loom-fetch.lock", ".cache/*"],
                      delete_patterns=["bench/**"],
                      commit_message=f"Loom package for {a.source} ({a.quant})")
    print(f"published {HF}/{a.target}")
    # Run the card's commands on the published copy, unmodified apart from paths and the port.
    check = os.path.join(a.work, "fetch-check")
    shutil.rmtree(check, ignore_errors=True)
    try:
        subprocess.run([a.loom_fetch, *fetch_args, f"--output={check}", "--no-input", "--quiet"], check=True)
        print(f"verified: {fetch}")
        serve_check(a, os.path.join(check, "model.json"), serve_args)
        print(f"verified: {serve}")
    finally:
        shutil.rmtree(check, ignore_errors=True)


def write_card(a, pkg, install, license_):
    """README.md, info.json and REPORT.md (skills/loom-benchmark/scripts/card). make_info.py collects the
    measurements (bench/gates.json, bench/perf_log.jsonl, the spec gate's acceptance) with this machine's
    device and Loom SDK; render_card.py renders the card from them and the package's own files. The run's
    REPORT.md is attached as written. A measurement the run did not produce shows as not measured."""
    py = sys.executable
    bench, ev_dir = os.path.join(a.work, "bench"), os.path.join(a.work, "card-evidence")
    os.makedirs(ev_dir, exist_ok=True)
    skills = os.path.normpath(os.path.join(CARD, "..", "..", "..", ".."))
    head = subprocess.run(["git", "-C", skills, "rev-parse", "HEAD"], capture_output=True, text=True)
    generator = head.stdout.strip() if head.returncode == 0 else "unknown"
    stamp_generator(pkg, generator)
    run = os.environ.get("GITHUB_RUN_ID")
    src = ["--source-kind", "factory", "--package", pkg] + (
        ["--run", run, "--url", f"{os.environ.get('GITHUB_SERVER_URL', 'https://github.com')}/"
         f"{os.environ.get('GITHUB_REPOSITORY', 'loom-fun/loom-skills')}/actions/runs/{run}"] if run else [])
    evidence = []

    def jload(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    log = os.path.join(bench, "perf_log.jsonl")
    pick = jload(os.path.join(bench, "llamacpp_pick.json")).get("ranked") or [{}]
    build = re.search(r"b1[0-9]{3,}", pick[0].get("dir") or "")
    if os.path.isfile(log) and build:
        args_file = os.path.join(bench, "llamacpp_args.txt")   # finalize.sh: the llama-server's exact arguments
        args = open(args_file, encoding="utf-8").read().strip() if os.path.isfile(args_file) else None
        out = os.path.join(ev_dir, "perf.json")
        if subprocess.run([py, os.path.join(CARD, "make_info.py"), "perf", "--perf-log", log,
                           "--baseline-version", f"llamacpp-rocm/{build.group(0)}",
                           *(["--baseline-args", args] if args else []), *src, "-o", out]).returncode == 0:
            evidence.append(out)
    if os.path.isfile(os.path.join(bench, "gates.json")):
        out = os.path.join(ev_dir, "gates.json")
        if subprocess.run([py, os.path.join(CARD, "make_info.py"), "gates", os.path.join(bench, "gates.json"), *src,
                           "-o", out]).returncode == 0:
            evidence.append(out)
    report = os.path.join(a.work, "REPORT.md")
    if os.path.isfile(report):
        shutil.copyfile(report, os.path.join(pkg, "REPORT.md"))
    build_args = [py, os.path.join(CARD, "make_info.py"), "build", pkg, "--repo", a.target, "--output", install,
                  "--generator-commit", generator, *(["--license", license_] if license_ else []),
                  *(["--report", "attached"] if os.path.isfile(report) else []), "-o", os.path.join(pkg, "info.json")]
    if evidence:
        build_args += ["--evidence", *evidence]
    subprocess.run(build_args, check=True)
    subprocess.run([py, os.path.join(CARD, "render_card.py"), pkg], check=True)


def stamp_generator(pkg, skills_commit):
    """llm_config.json "generator" for a package whose build.py predates the stamp (or a kit copied without
    apply_example.sh): this checkout's commit, marked as stamped at publish time (the agent's kit edits, if any,
    are not known), and the Loom SDK under $LOOM_ROOT."""
    path = os.path.join(pkg, "llm_config.json")
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("generator"):
        return
    sys.path.insert(0, os.path.dirname(CARD))
    from machine_info import hrx_loom_identity
    cfg["generator"] = {"skills_commit": skills_commit, "dirty": None, "stamped_by": "loom_factory.py publish",
                        "hrx_loom": hrx_loom_identity() or "unknown"}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)


def serve_check(a, card, serve_args):
    """Start loom-serve on the card, wait until it is ready, and require one chat completion."""
    import socket
    import time

    bindir = os.path.dirname(a.loom_fetch)
    exe = os.path.join(bindir, "loom-serve") if bindir else "loom-serve"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log = open(os.path.join(a.work, "serve-check.log"), "w", encoding="utf-8")
    proc = subprocess.Popen([exe, f"--model={card}", *serve_args, f"--listen=127.0.0.1:{port}"],
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline, models = time.time() + 1800, None
        while time.time() < deadline:
            if proc.poll() is not None:
                sys.exit(f"loom-serve exited with {proc.returncode}; see serve-check.log")
            try:
                data = json.load(urllib.request.urlopen(f"{url}/v1/status", timeout=5))["data"]
            except OSError:
                data = []
            states = [m["loom"]["registration"] for m in data]
            if any("fail" in s for s in states):
                sys.exit(f"loom-serve registration failed: {json.dumps(data)[:3000]}")
            if states and all(s == "ready" for s in states):
                models = [m["id"] for m in data]
                break
            time.sleep(5)
        if not models:
            sys.exit("loom-serve did not become ready within 30 minutes")
        body = json.dumps({"model": models[0], "messages": [{"role": "user", "content": "Say hello."}],
                           "max_tokens": 16}).encode()
        req = urllib.request.Request(f"{url}/v1/chat/completions", body, {"Content-Type": "application/json"})
        reply = json.load(urllib.request.urlopen(req, timeout=1800))
        msg = reply["choices"][0]["message"]
        print("chat check:", json.dumps(msg.get("content") or msg.get("reasoning_content"))[:200])
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--org", default="loom-fun")
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--max-gib", type=float, default=48)
    s.add_argument("--per-publisher", type=int, default=50, help="most-downloaded GGUF repos to consider per publisher")
    s.add_argument("--max-attempts", type=int, default=2)
    s.add_argument("--attempts-file", help="artifact names of previous attempts, one per line")
    s.add_argument("--checkpoint", help="convert this org/repo[:file.gguf] instead of ranking")
    s.add_argument("--out", default="selection.json")
    p = sub.add_parser("publish")
    p.add_argument("--work", required=True, help="directory with pkg/, bench/, attempt.json, result.json and REPORT.md")
    p.add_argument("--source", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--quant", required=True)
    p.add_argument("--files", required=True, help="JSON list of the GGUF file paths in the source repo")
    p.add_argument("--private", action="store_true")
    p.add_argument("--loom-fetch", default="loom-fetch", help="loom-fetch executable that writes model.json.lock; loom-serve is taken from the same directory")
    a = ap.parse_args()
    {"select": cmd_select, "publish": cmd_publish}[a.cmd](a)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""What a card update still has to measure on one GPU: the evidence already bound to the package's programs, from the card and from DevLab
jobs that measured the same programs before staging, so a publish job runs only the rest (job_presets.py `fill`).

usage: evidence_fill.py --package PKG --gpu GPU [--info INFO.json] [--job JOBDIR ...] [--sessions N] [--slug SLUG] [-o HAVE.json]
  PKG      the package to publish (model.json with the GPU's preset, program/): its programs_sha256 and served settings are the key
  INFO     the card's evidence so far (default PKG/info.json): gates and sessions whose programs_sha256 is the package's count; stored
           llama.cpp and Gufo rows count for the build they were measured with (methodology rule 17)
  JOBDIR   a downloaded devlab-perf job artifact (gh run download RUN -D DIR; DIR/devlab-perf-JOB) run on GPU: every variant whose
           programs_sha256_<V>.txt is the package's, served with the same settings and SDK, gives the evidence its files hold
           (func_V.json, ktest_V.log, gates_V/gates.json, perf_V.jsonl, c4_V.txt of the shipped preset, profile_V_*.md)
  -o       merged into HAVE.json as {SLUG: {GPU: {"programs_sha256", "have": [...], "add": [...], "sources": {...}}}}, which
           device_jobs.py / ab_jobs.py --preset fill --have read

Same settings: the GPU's served preset (`<first><suffix>` when the package has it, else the first) has the same execution in both,
except a max_tokens the package raised: no measured request depends on it (every perf, gate and func request sets its own, far
below), so the evidence stands and the check of the new cap is added (`longout`, devlab_perf.sh). Any other difference, another SDK
or a failed functional check leaves the item missing. A job's evidence is ingested with make_info.py ... --fetched-programs
"$(cat JOBDIR/programs_sha256_<V>.txt)" (the printed lines).
"""
import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
NIGHTLY = os.path.join(ROOT, ".github", "nightly-models.json")   # each card's Gufo pin (job_presets.gufo_version)
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card"))
import card_lib  # noqa: E402
from prompt_set import PERF_PROMPT_SET, PROMPT_METRICS, row_label  # noqa: E402 (card_lib puts skills/loom-benchmark/scripts on the path)
import matched_spec  # noqa: E402
sys.path.insert(0, HERE)
import job_presets  # noqa: E402

SHORT = ("decode", "decode_2k", "prefill_1k", "prefill_2k")
LONG = ("decode_32k", "prefill_8k", "prefill_16k", "prefill_32k")
BEHAVIOUR_ONLY = ("max_tokens",)   # execution fields no measured request depends on (raised only)


def served_execution(model, gpu):
    """The execution of the preset GPU serves (card_lib.gpu_preset_name when the package carries it, else the first)."""
    presets = model["presets"]
    name = card_lib.gpu_preset_name(model, gpu) if card_lib.GPUS[gpu].get("preset_suffix") else None
    return dict(presets[name if name in presets else next(iter(presets))]["execution"])


def compare(pkg_ex, got_ex, ignore=()):
    """(same, add): whether evidence served with GOT_EX stands for a package serving PKG_EX, and the checks the difference needs."""
    diff = {k for k in set(pkg_ex) | set(got_ex) if k not in ignore and pkg_ex.get(k) != got_ex.get(k)}
    if not diff:
        return True, []
    if diff <= set(BEHAVIOUR_ONLY) and (pkg_ex.get("max_tokens") or 0) >= (got_ex.get("max_tokens") or 0):
        return True, ["longout"]
    return False, sorted(diff)


def from_info(info, gpu, programs, need_sessions, drafts=True, gufo_drafts=True, slug=None):
    """{class: why} the card's evidence covers on GPU for PROGRAMS. DRAFTS: the package drafts (llm_config.json draft): its 4-stream
    row measures the shipped preset (methodology rule 4), so a stored row of the draft_depth 0 variant does not stand for it."""
    view = card_lib.gpu_view(info, gpu)
    out = {}
    gates = view.get("gates") or {}
    if (gates.get("kernel_tests") or {}).get("programs_sha256") == programs:
        out["ktest"] = f"card: kernel_tests {gates['kernel_tests']['status']}"
    golden = gates.get("golden") or {}
    if golden.get("programs_sha256") == programs and golden.get("level") in job_presets.GATE_LEVELS:   # the gates run as one set: golden stands for it
        out[f"gates:{golden['level']}"] = f"card: gates at {golden['level']} ({golden['status']})"
    perf = view.get("performance") or {}
    sessions = perf.get("sessions") or []
    shown = card_lib.card_metrics(view)
    stale = card_lib.stale_metrics(view, programs)
    # a decode row of another perf.py prompt set (prompt_set.py) is re-measured: its texts pair with nothing this job decodes
    sets = card_lib.row_prompt_sets(view)
    # the label a fill job of this card logs (prompt_set.row_label: the job generators' sampling plan from the card's published decode, which
    # is this view's decode row): a row of another label, an older set or another decode_2k count (the model crossed the slow threshold), is
    # re-measured, and the baselines pair with that label, so a fill converges
    dec = (shown.get("decode") or ({}, None))[0].get("loom")
    want = row_label(prompts_2k=card_lib.prompts_2k(dec, slug=slug, gpu=gpu), repeat_rows=card_lib.sampling_plan(dec)[1])
    stale.update({k: f"prompt set {own}" for k, (own, _) in sets.items() if own != want})
    # the main baseline (llama.cpp ROCm or vLLM) stands only when every such row with a Loom value has a value of its own label (the current set,
    # the same decode_2k count: prompt_set.row_label): a value
    # of another set is measured, and so is a value copy_baselines dropped for its set (baseline_from.dropped: the mark carries over
    # Loom-only regens, so fills retry until measured); a cell the baseline engine itself could not run (beyond its context, out of
    # memory) has no value and no such mark: it stays as recorded
    main_ok = all(b == want if b is not None else not (shown[k][0].get("baseline_from") or {}).get("dropped")
                  for k, (_, b) in sets.items() if shown[k][0].get("loom") is not None)

    def set_ok(session):   # an additional backend's stored session (Vulkan, Gufo): its decode rows decoded the current set
        return (session.get("prompt_set") or "clock") == want or not any(k in PROMPT_METRICS for k in session.get("metrics") or {})
    over = {k for s in sessions for k in (s.get("over_context") or {})}   # refused by the server at this GPU's context: nothing to measure

    def rows(keys):
        ok = [k for k in keys if k in shown and k not in stale and shown[k][0].get("loom") is not None
              and (sessions[shown[k][1]].get("runs") or {}).get("decode_prefill", need_sessions) >= need_sessions]
        return len([k for k in keys if k in ok or k in over]) == len(keys)
    if rows(SHORT):
        out["perf"] = "card: short rows on these programs"
    if rows(LONG):
        out["perf_long"] = "card: long rows on these programs"
    s4 = shown.get("streams4", ({}, None))[0]
    if "streams4" not in stale and s4.get("loom") is not None and (s4.get("loom_load") == "preset" or not drafts):
        out["c4"] = "card: streams4 on these programs (the shipped preset)"
    base = perf.get("baseline") or {}
    # a stored baseline session stands for every row it ran (a cell it could not run, e.g. beyond llama.cpp's context, stays as recorded)
    if base.get("name") == "llama.cpp" and base.get("version") and main_ok and any(m.get("baseline") is not None for m, _ in shown.values()):
        out["llama_rocm:" + base["version"].split("/")[-1]] = f"card: llama.cpp {base['version']} rows (rule 17)"
    if base.get("name") == "llama.cpp" and base.get("version") and (s4.get("baseline_drafting") or not drafts):   # 4 streams both ways (rule 4)
        out["llama_rocm_c4:" + base["version"].split("/")[-1]] = f"card: llama.cpp {base['version']} 4 streams (rule 4)"
    if base.get("name") == "vLLM" and base.get("version") and main_ok and any(m.get("baseline") is not None for m, _ in shown.values()):
        # a safetensors card's vLLM rows (1-stream and its undrafted 4 streams, methodology rule 15) stand for the vLLM release they ran
        out["vllm:" + base["version"].split("/")[-1]] = f"card: vLLM {base['version']} rows (rule 17)"
    vk = (perf.get("baselines") or {}).get("vulkan") or {}
    if (vk.get("baseline") or {}).get("version") and vk.get("session", {}).get("metrics") and set_ok(vk["session"]):
        out["llama_vulkan:" + vk["baseline"]["version"].split("/")[-1]] = f"card: llama.cpp {vk['baseline']['version']} rows (rule 17)"
        if vk["session"]["metrics"].get("streams4", {}).get("baseline_drafting") or not drafts:
            out["llama_vulkan_c4:" + vk["baseline"]["version"].split("/")[-1]] = f"card: llama.cpp {vk['baseline']['version']} 4 streams (rule 4)"
    for b, x in (perf.get("baselines") or {}).items():   # a labelled llama.cpp configuration (its own column): no fill step measures it
        if b not in ("vulkan", "gufo") and not set_ok(x.get("session") or {}):
            print(f"evidence_fill: {gpu}: the {b} column's decode rows decoded another prompt set: its margins are not shown until it is "
                  "measured again by hand", file=sys.stderr)
    gf = (perf.get("baselines") or {}).get("gufo") or {}   # the Gufo column: its rows stand for the Gufo release they were measured with
    if (gf.get("baseline") or {}).get("version") and (gf.get("session") or {}).get("metrics") and set_ok(gf["session"]):
        out["gufoperf:" + gf["baseline"]["version"]] = f"card: Gufo {gf['baseline']['version']} rows (rule 17)"
        if gf["session"]["metrics"].get("streams4", {}).get("baseline_drafting") or not gufo_drafts:   # 4 streams both ways (rule 4)
            out["gufo_c4:" + gf["baseline"]["version"]] = f"card: Gufo {gf['baseline']['version']} 4 streams (rule 4)"
    return out


def read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def perf_sessions(path):
    """(short sessions, long sessions) of a perf_V.jsonl: sessions end at {"session_end": V}."""
    text = read(path)
    if text is None:
        return 0, 0
    short = long_ = 0
    cur = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "session_end" in r:
            short += "s" in cur
            long_ += "l" in cur
            cur = set()
        elif r.get("kind", "loom") == "loom":
            if r.get("decode_tps") is not None:
                cur.add("s")
            if r.get("decode_tps_32k") is not None or r.get("prefill_long"):
                cur.add("l")
    return short, long_


def from_job(job, gpu, programs, pkg_ex, pkg_sdk, need_sessions, drafts=True):
    """({class: why}, add, notes) a job artifact directory covers for the package (same programs, settings and SDK)."""
    out, add, notes = {}, [], []
    for f in sorted(glob.glob(os.path.join(job, "programs_sha256_*.txt"))):
        v = os.path.basename(f)[len("programs_sha256_"):-4]
        # a built variant's file hashes the whole built package; a fetched one installs only the served program set, so the job's own card
        # (no build_V.log, no card_revision_V.txt) is identified by programs_sha256.txt, every set of the published revision
        own_card = not os.path.exists(os.path.join(job, f"build_{v}.log")) and not os.path.exists(os.path.join(job, f"card_revision_{v}.txt"))
        stamp = f if (read(f) or "").strip() == programs else os.path.join(job, "programs_sha256.txt") if own_card else None
        if not stamp or (read(stamp) or "").strip() != programs:
            continue
        mpath = os.path.join(job, f"model_{v}.json")
        if not os.path.exists(mpath):
            notes.append(f"{job}: variant {v} has the programs but no model_{v}.json: skipped")
            continue
        got_ex = served_execution(json.load(open(mpath)), gpu)
        sdk = json.load(open(os.path.join(job, f"sdk_{v}.json"))) if os.path.exists(os.path.join(job, f"sdk_{v}.json")) else {}
        if pkg_sdk and sdk and (sdk.get("hrx_loom"), sdk.get("wheel_sha256")) != (pkg_sdk.get("hrx_loom"), pkg_sdk.get("wheel_sha256")):
            notes.append(f"{job}: variant {v} served on hrx-loom {sdk.get('hrx_loom')}, the package pins {pkg_sdk.get('hrx_loom')}: skipped")
            continue
        tag = f"job {os.path.basename(os.path.normpath(job))} variant {v}"
        notes.append(f"{job}: variant {v} measured these programs: ingest with make_info.py ... --fetched-programs \"$(cat {stamp})\"")
        # 4 streams measure the shipped preset (methodology rule 4): a variant serving the package's settings; the draft_depth 0 variant
        # only for a package that does not draft (the same load)
        same, extra = compare(pkg_ex, got_ex, ignore=() if drafts else ("draft_depth",))
        if same and read(os.path.join(job, f"c4_{v}.txt")):
            out["c4"] = f"{tag}: c4_{v}.txt (the shipped preset)"
            add += extra
        same, extra = compare(pkg_ex, got_ex)
        if not same:
            notes.append(f"{job}: variant {v} has the programs but serves other settings ({', '.join(extra)}): its rows and checks do not count")
            continue
        add += extra
        func = os.path.join(job, f"func_{v}.json")
        if os.path.exists(func):
            verdict = json.load(open(func)).get("verdict")
            if verdict == "pass":
                out["func"] = f"{tag}: func pass"
            else:
                notes.append(f"{job}: func_{v}.json {verdict}: a feature the card claims failed (fix before publishing)")
        m = re.search(r"^(\d+)/(\d+) passed", read(os.path.join(job, f"ktest_{v}.log")) or "", re.M)
        if m:
            out["ktest"] = f"{tag}: kernel tests {m.group(0)}"
        g = os.path.join(job, f"gates_{v}", "gates.json")
        if os.path.exists(g):
            gj = json.load(open(g))
            out[f"gates:{gj.get('level')}"] = f"{tag}: gates {gj.get('verdict')} at {gj.get('level')}"
        short, long_ = perf_sessions(os.path.join(job, f"perf_{v}.jsonl"))
        if short >= need_sessions:
            out["perf"] = f"{tag}: {short} sessions of the short rows"
        if long_ >= need_sessions:
            out["perf_long"] = f"{tag}: {long_} sessions of the long rows"
        if glob.glob(os.path.join(job, f"profile_{v}_*.md")):
            out["profile"] = f"{tag}: profile"
    return out, add, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--package", required=True)
    ap.add_argument("--gpu", required=True, choices=sorted(card_lib.GPUS))
    ap.add_argument("--info", help="the card's info.json (default PKG/info.json, when present)")
    ap.add_argument("--job", action="append", default=[], help="a downloaded devlab-perf job directory run on GPU (repeat)")
    ap.add_argument("--sessions", type=int, default=card_lib.SESSIONS, help="sessions a perf row needs to count (methodology rule 5; a fast model: 6)")
    ap.add_argument("--slug", help="the card repo name (default: info.json's repo, else the package directory's name)")
    ap.add_argument("-o", help="HAVE.json to merge this entry into")
    a = ap.parse_args(argv)
    programs = card_lib.programs_sha256(a.package)
    if not programs:
        sys.exit(f"{a.package}: no programs")
    model = json.load(open(os.path.join(a.package, "model.json")))
    pkg_ex = served_execution(model, a.gpu)
    cfg = os.path.join(a.package, "llm_config.json")
    pkg_cfg = json.load(open(cfg)) if os.path.exists(cfg) else {}
    pkg_sdk = pkg_cfg.get("sdk") or {}
    info_path = a.info or os.path.join(a.package, "info.json")
    info = card_lib.load_info(info_path) if os.path.exists(info_path) else None
    slug = a.slug or (info or {}).get("repo", "").split("/")[-1] or os.path.basename(os.path.normpath(a.package))
    drafts = matched_spec.drafts(slug)   # the card's drafting choice (the one definition the job generators use)

    have, add, notes = {}, [], []
    card = next((m for m in json.load(open(NIGHTLY))["models"] if m["repo"].split("/")[-1] == slug), None)
    gufo = job_presets.gufo_version(card, a.gpu)
    gufo_drafts = (job_presets.gufo_setup(card, a.gpu) or {}).get("speculative", "off") != "off"   # Gufo's 4 streams both ways (rule 4)
    if info:
        have.update(from_info(info, a.gpu, programs, a.sessions, drafts, gufo_drafts, slug))
    for job in a.job:
        got, extra, n = from_job(job, a.gpu, programs, pkg_ex, pkg_sdk, a.sessions, drafts)
        for k, why in got.items():
            have.setdefault(k, why)
        add += extra
        notes += n
    add = sorted(set(add))
    entry = {"programs_sha256": programs, "have": sorted(have), "add": add, "sources": dict(sorted(have.items()))}
    print(f"{slug} on {a.gpu}, programs {programs[:12]}:", file=sys.stderr)
    for k in ("func", "ktest", "gates", "profile", "perf", "perf_long", "c4", "llama_rocm", "llama_vulkan", "llama_rocm_c4", "llama_vulkan_c4", "vllm") \
            + (("gufoperf", "gufo_c4") if gufo else ()):
        got = [h for h in have if h == k or h.startswith(k + ":")]
        line = "; ".join(have[h] for h in got) if got else "MISSING"
        if k in ("gufoperf", "gufo_c4") and f"{k}:{gufo}" not in have:   # rows of another release do not count (job_presets.have_for)
            line = (line + "; " if got else "") + f"MISSING for the pinned Gufo {gufo}"
        print(f"  {k:13} {line}", file=sys.stderr)
    for k in add:
        print(f"  {k:13} ADD (a changed setting: {', '.join(BEHAVIOUR_ONLY)})", file=sys.stderr)
    for n in notes:
        print(f"  note: {n}", file=sys.stderr)
    if a.o:
        doc = json.load(open(a.o)) if os.path.exists(a.o) else {}
        doc.setdefault(slug, {})[a.gpu] = entry
        with open(a.o, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
            f.write("\n")
    else:
        json.dump({slug: {a.gpu: entry}}, sys.stdout, indent=1)
        print()


if __name__ == "__main__":
    main()

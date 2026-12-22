#!/usr/bin/env python3
"""Same-runner A/B jobs for the devlab-perf workflow, on any registered device: write .github/devlab/perf.json for some models.

usage: ab_jobs.py --device DEVICE (any registry device with a runner: strix-halo, radeon-r9700, ...) [--old-org ORG] [--new-org ORG] [--old-rev REV] [--new-rev REV] [--refs MAP.json]
                  [--base-ref GITREF --head-ref GITREF [--build]] [--baselines] [--preset full|iterate|final] [--gates dev] [--reps N] [--suffix -r2] SLUG... > .github/devlab/perf.json

One job per model on ONE runner of the device: the old package (variant "fun") and the new package (variant "staging") served one
after the other with the same prompts and settings, in an ABBA order so a runner's drift cancels:
  perf:fun:1 perf:staging:1 perf:staging:1 perf:fun:1 ... (N serve sessions each, ABBA), the same with :long
                                                                     decode, decode_2k, decode_32k, prefill 1k/2k/8k/16k/32k (+ acceptance)
  c4:fun c4:staging c4:staging c4:fun c4:stagingnd                   4 streams as each package ships (methodology rule 4: its preset's
                                                                     drafting gate decides), then the new package undrafted (diagnostic)
  textmatch:fun, textmatch:staging                                   greedy text of both (text_fun.json vs text_staging.json)
  func:staging, ktest:staging, gates:staging:LEVEL                  the new package's functional checks, kernel tests and gates
  (--baselines) llama@rocm.np1 (+long), llamac4@rocm.nodraft, @vulkan  the card's llama.cpp baselines on the same runner, matched drafting
  (--baselines, a "gufo" block for the device in nightly-models.json) gufoperf:1 after each perf:staging:1 (and :long), gufoc4 and gufoc4d
                                                                     (undrafted, drafted) after the c4 rounds, job field "gufo": the card's Gufo column (job_presets.gufo_setup)
Variant names stay fun (old) and staging (new), so strix_ab_compare.py reads every job unchanged.

Which package is "old" / "new": ORG/SLUG at main, or pinned to a card revision ORG/SLUG@REV (devlab_perf.sh fetches that commit and
writes card_revision.txt / card_revision_fun.txt). --old-rev / --new-rev pin every slug; --refs MAP.json pins per slug:
  {"SLUG": {"old": "org/repo@rev", "new": "org/repo@rev"}}   (either key may be missing: the --old-org / --new-org default applies)
--base-ref GITREF --head-ref GITREF: "old setting vs new setting" of a change to the repo. Each side's serving settings (the exec.* scope
rules: model nodes, family and device nodes; the fit table's sizing) come from that git ref's own knowledge base and fit table, so a change
that only moves a setting (a larger prefill chunk of one model on one device) is A/B'd as the two variants a real run would serve: the
same card (--refs / --old-rev / --new-rev still pick it) with the base ref's execution on `fun` and the head ref's on `staging`, instead of
both sides read from one table. --build also rebuilds each variant's programs from its ref (variant "build" + "ref": that commit's starter and
its skills/loom-kb), for a change that moves programs as well. Without --build neither side needs the card to carry a device preset
(require_preset_* is dropped: both variants carry their execution explicitly).

--sdk-ab [--old-sdk 0.1.0 --new-sdk VERSION (default: skills/loom-setup/sdk.json)]: the SDK A/B of a migration (fleet/regen.py plan --mode sdk-ab). Same jobs, steps and
ABBA order, but the variants differ in the SDK too: `fun` / `funnd` = the published card (--refs "old"; the staging revision of fleet/manifest.json)
served on --old-sdk (variant "sdk"); `staging` / `stagingnd` = the package BUILT in the job from this checkout (variant "build": {}, the job's
branch) and served on --new-sdk, which is also the job's tools SDK (job "sdk"). The new variants take the old ones' device settings (served
context, preset execution, cap_pool) because a rebuilt package carries no device preset. Needs devlab_perf.sh's per-variant SDK roots; the
variant names stay fun / staging so strix_ab_compare.py and make_info.py read the job unchanged.

--loom-only (with --sdk-ab): the Loom-only sweep job (fleet/regen.py plan --mode sdk-loom): the old variants (fun, funnd) and every step that serves or compares
them (the fun half of perf / c4, textmatch) are dropped, so the job serves the package built in the job on --new-sdk alone: perf short and long (the
card job's session count), c4 on stagingnd, func, ktest and gates. No llama.cpp steps (run without --baselines). The deltas against the old card are taken
from the card's published Loom rows by the caller; a targeted ABBA confirmation is this tool's normal --sdk-ab job.

--preset (job_presets.py): full (default; what regen.py and a card regeneration need) | iterate (build + ktest + perf + c4 + text match, NO gates, one
smoke request instead of func: the loop of an optimization) | final (func + ktest + gates:LEVEL once on `staging`, plus profile on the R9700; no perf, the unchanged base not built)
| fill --have HAVE.json (a card update: only the steps whose evidence the card lacks on the package's programs, evidence_fill.py; the old side only with the perf rows it pairs with).

An A/A run (a package against itself, e.g. old = staging@REV, new = staging at main) measures the runner's own noise.

--device strix-halo: the Strix Halo runner (strix_ab_jobs.py is a wrapper with these defaults). perf/c4/probe serve BOTH variants with the device's
  --pool_backing=fixed (devlab_perf.sh serve_alone; the single-server `ab` step stays elastic with the old card's --memory_bytes); an old-card baseline
  that must reproduce an elastic-era measurement sets "elastic": true on that variant.
--device with a memory pool (radeon-r9700): the device's runner, both variants served as the NEW card's Quick start for it serves it
  (device_jobs.py, r9700_jobs.py): the fit row (--fit, default the device's fit table, device.json "fit_table") gives the <first>-r9700 preset (job "require_preset_r9700"), the served context of a
  reduced-context model and the llama.cpp ROCm KV size; the old package, which may carry no such preset, is served with the same
  execution settings (variant "execution" + "cap_pool" = what the fixed pool backing can hold); --pool_backing=fixed and the memory clamp are
  devlab_perf.sh's. A model whose weights do not fit gets no job.

Ingest the NEW package's card rows from one job (JOB = the downloaded artifact dir, OUT = the package dir holding the card to update, RUN/URL = the
run and the job page; the new variant's files are perf_staging.jsonl / c4_staging.txt, the baselines' the same as device_jobs.py's):
  S=skills/loom-benchmark/scripts/card
  pull_devlab.py --identity $JOB --gpu GPU --device-out dev.json --hrx-out hrx.json
  make_info.py perf --gpu GPU --loom-jsonl $JOB/perf_staging.jsonl --llama-jsonl $JOB/perf_llamacpp-rocm.np1_n*.jsonl --c4-loom $JOB/c4_staging.txt \
      --c4-llama $JOB/c4_llamacpp-rocm.nodraft_n0.txt --c4-llama-drafted $JOB/c4_llamacpp-rocm_n*.txt --package $OUT --source-kind devlab --run RUN --url URL --device dev.json --hrx-loom hrx.json \
      --baseline-version llamacpp-rocm/b1375 --baseline-args "$(cat $JOB/llamacpp_args-rocm.np1.txt)" --fetched-programs "$(cat $JOB/programs_sha256.txt)" -o ev_perf.json
  make_info.py perf --gpu GPU --backend vulkan --llama-jsonl $JOB/perf_llamacpp-vulkan.np1_n*.jsonl --c4-llama $JOB/c4_llamacpp-vulkan.perslot.nodraft_n0.txt \
      --c4-llama-drafted $JOB/c4_llamacpp-vulkan_n*.txt \
      --baseline-version b12211 --baseline-args "$(cat $JOB/llamacpp_args-vulkan.np1.txt)" --baseline-sha256 "$(cat $JOB/llamacpp_release-vulkan.np1.sha256)" \
      --fetched-programs "$(cat $JOB/programs_sha256.txt)" --package $OUT --source-kind devlab --run RUN --url URL --device none --hrx-loom none -o ev_vulkan.json
  make_info.py gates --gpu GPU --time JOB_END_UTC $JOB/gates_staging/gates.json $JOB/ktest_staging.log --package $OUT --source-kind devlab --run RUN --url URL \
      --device dev.json --hrx-loom hrx.json -o ev_gates.json
  make_info.py roofline --gpu GPU --device ROOFLINE_PRESET --package $OUT --evidence ev_perf.json -o ev_roof.json
  make_info.py build $OUT --org ORG --gpus strix-halo,radeon-r9700 --fit .github/devlab/r9700_fit.json --memory-bytes N --from-info info_prev.json \
      --evidence ev_perf.json ev_vulkan.json ev_gates.json ev_roof.json -o info_new.json      (then cp to $OUT/info.json; render_card.py $OUT; --check)
  The job's card_revision.txt names the new package's commit the run measured (the --package dir must hold that revision: --fetched-programs refuses a mismatch).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
NIGHTLY = os.path.join(ROOT, ".github", "nightly-models.json")   # the cards and their measurement settings
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card"))
import card_lib  # noqa: E402
import matched_spec  # noqa: E402
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-setup", "scripts"))
import sdk_pin  # noqa: E402
import device_jobs  # noqa: E402
import job_presets  # noqa: E402

# the devices an A/B can run on: the device registry's devices with a DevLab runner (skills/loom-kb: device.json runner, methodology.json
# baselines per device); a device without a runner or baselines cannot be measured
DEVICES = {}
for _k, _dv in card_lib.registry.devices().items():
    _b = card_lib.registry.methodology()["baselines"].get(_k)
    if _dv["runner"]["labels"] and _b and "rocm" in _b:
        DEVICES[_k] = {"runner": _dv["runner"]["key"], "baselines": _b,
                       "prefix": _dv["runner"].get("ab_prefix") or _dv["runner"]["key"] + "ab-",   # job names: sab-<slug> (strix), rab-<slug> (r9700)
                       "llamacpp": _b["rocm"].get("fallback") or _b["rocm"]["build"],   # the ROCm build when nightly-models.json names none
                       "vulkan": _b["vulkan"]["build"]}


def abba(k, start=0):
    """fun, staging, staging, fun, fun, staging ... (k sessions each), from the start-th pair's order"""
    out = []
    for i in range(k):
        out += ["fun", "staging"] if (i + start) % 2 == 0 else ["staging", "fun"]
    return out


def kl_gate(slug, device):
    """The KL accuracy gate of an A/B on SLUG's card (job_presets.with_kl): {"base": "fun", "short": bool} when the card has an f32
    reference calibrated on DEVICE (.github/devlab/kl/SLUG/reference.json "device": llama.cpp's own spread is measured per GPU),
    else None (no reference on this GPU, no KL gate)."""
    d = os.path.join(ROOT, ".github", "devlab", "kl", slug or "")
    try:
        meta = json.load(open(os.path.join(d, "reference.json")))
    except (OSError, ValueError):
        return None
    if not slug or meta.get("device") != device:
        return None
    return {"base": "fun", "short": os.path.exists(os.path.join(d, "short", "SHA256SUMS"))}


def with_kl_bundle(job):
    """A job with KL steps gets the pinned Gufo bundle (kl_dump reads Loom's logits through it), built in the run once per pin."""
    if any(s.split(":")[0] in job_presets.KL_KINDS for s in job.get("steps", [])) and not job.get("bundle"):
        pins = json.load(open(os.path.join(ROOT, ".github", "devlab", "gufo_bundle.json")))
        job["bundle"] = {"build": {"extension": pins["extension"], "gufo": pins["gufo"]}}
    return job


def ref(org, slug, rev=None):
    return f"{org}/{slug}" + (f"@{rev}" if rev else "")


def r9700_fields(slug, f, m, pool, gpu="radeon-r9700"):
    """What device_jobs.py derives from the fit row f of a model on a device with the memory POOL: (job fields, new-variant execution,
    old-variant fields, served context) or None when the weights do not fit. The new variants are exactly device_jobs' card / nodraft."""
    got = device_jobs.device_fields(gpu, f, m, pool)
    return got and got[:4]


def snapshot(ref, slugs, dest):
    """Export REF's skills/loom-kb, .github/devlab and the fleet configs of SLUGS into DEST (a git archive: no checkout, nothing of the
    working tree); returns DEST. A slug the ref does not have has no config there (its serving settings are then the table's alone)."""
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--verify", "-q", ref + "^{commit}"], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{ref}: not a git revision of {ROOT}")
    paths = ["skills/loom-kb", ".github/devlab"]
    have = set(subprocess.run(["git", "-C", ROOT, "ls-tree", "--name-only", "-r", ref, "--", "fleet"], capture_output=True, text=True).stdout.split())
    paths += [f"fleet/{s}/llm_config.json" for s in slugs if f"fleet/{s}/llm_config.json" in have]
    tar = subprocess.run(["git", "-C", ROOT, "archive", ref, "--", *paths], capture_output=True)
    if tar.returncode:
        sys.exit(f"git archive {ref}: {tar.stderr.decode()[-300:]}")
    subprocess.run(["tar", "-x", "-C", dest], input=tar.stdout, check=True)
    return dest


def settings_from_root(device, slug, root, models=None, fit_path=None):
    """(job fields, new-variant execution, old-variant fields, served context) of SLUG on DEVICE from the checkout ROOT: its fit table's sizing
    and its scope rules' serving settings (r9700_fields of that root's row), or None when the weights do not fit."""
    models = models or {m["repo"].split("/")[-1]: m for m in json.load(open(NIGHTLY))["models"]}
    pool = card_lib.GPUS[device]["memory_bytes"]
    fit = card_lib.fit_rows(fit_path or os.path.join(root, card_lib.registry.fit_table(device)), device, root)
    return r9700_fields(slug, fit[slug], models[slug], pool, device)


def build_refs(a, dev, models, refs, steps_of):
    """The jobs of --base-ref / --head-ref (see the module docstring): per slug, the two variants' serving settings from each ref."""
    pool = card_lib.GPUS[a.device]["memory_bytes"]
    key = card_lib.registry.device(a.device)["runner"]["key"]
    NAME = card_lib.GPUS[a.device]["runner"]
    jobs, skipped = [], []
    work = tempfile.mkdtemp(prefix="ab_refs_", dir=os.environ.get("LOOM_WORK_DIR") or None)
    try:
        roots = {}
        for side, gitref in (("base", a.base_ref), ("head", a.head_ref)):
            os.makedirs(os.path.join(work, side))
            roots[side] = snapshot(gitref, a.slugs, os.path.join(work, side))
        for slug in a.slugs:
            m = models[slug]
            old = (refs.get(slug) or {}).get("old") or ref(a.old_org, slug, a.old_rev)
            new = (refs.get(slug) or {}).get("new") or ref(a.new_org, slug, a.new_rev)
            dec = card_lib.published_decode(slug, a.old_org, gpu=a.device)
            n, rr = card_lib.sampling_plan(dec, a.fast_tps)
            p2 = card_lib.prompts_2k(dec, slug=slug, root=roots["head"], gpu=a.device)   # the model node's count, or a slow model's (rule 5); both sides alike
            n = a.reps or n
            nc = 4 if rr > 1 else 2
            lr = a.llama_reps or (n if pool is not None or a.sdk_ab else 2)
            seq = a.sequential and rr == 1 and not a.reps   # as in build(): a normal-speed model starts at 2+2 sessions and extends itself
            if seq:
                n = card_lib.registry.methodology()["sequential"]["start_sessions_per_side"]
            replica = getattr(a, "replica", 1)
            rot = replica - 1
            sfx = a.suffix + (f"-r{replica}" if replica > 1 else "")
            name = (dev["prefix"] + slug.lower().replace(".", "-"))[:40 - len(sfx)] + sfx
            ext = [f"extend:{card_lib.registry.methodology()['sequential']['extend_to']}:{n}:{rot}"] if seq else []
            steps = steps_of(n, nc, lr, rot, ext, slug)

            def variant(vname, card, execution, ref_, extra=None, o=None):
                return {"name": vname, **({} if a.build else {"card": card}), **({"build": {}, "ref": ref_} if a.build else {}),
                        **{k: v for k, v in (o or {}).items() if k != "execution"}, **({"execution": {**execution, **(extra or {})}} if (execution or extra) else {})}
            if pool is None:   # Strix Halo: the package's own memory; only the scope rules' serving settings differ per ref
                eb = {k: v for k, v in card_lib.scope_execution(slug, a.device, roots["base"]).items() if k in card_lib.EXEC_KEYS}
                eh = {k: v for k, v in card_lib.scope_execution(slug, a.device, roots["head"]).items() if k in card_lib.EXEC_KEYS}
                variants = [variant("fun", old, eb, a.base_ref), variant("staging", new, eh, a.head_ref),
                            variant("funnd", old, eb, a.base_ref, {"draft_depth": 0}), variant("stagingnd", new, eh, a.head_ref, {"draft_depth": 0})]
                jobs.append({"name": name, "runner": dev["runner"], **({"replica": replica} if replica > 1 else {}),
                             **({"repeat_rows": rr} if rr > 1 else {}), **({"prompts_2k": p2} if p2 else {}), "card": new, "memory_bytes": m["memory_bytes"],
                             "kit": m["kit"], "llamacpp": m.get("llamacpp") or dev["llamacpp"], "llamacpp_vulkan": dev["vulkan"],
                             "variants": variants, "steps": steps})
                continue
            sb = settings_from_root(a.device, slug, roots["base"], models, a.fit)
            sh = settings_from_root(a.device, slug, roots["head"], models, a.fit)
            if not sb or not sh:
                skipped.append(slug)
                continue
            jf, _, o_h, _ = sh
            o_b = sb[2]
            variants = [variant("fun", old, o_b["execution"], a.base_ref, None, o_b), variant("staging", new, o_h["execution"], a.head_ref, None, o_h),
                        variant("funnd", old, o_b["execution"], a.base_ref, {"draft_depth": 0}, o_b),
                        variant("stagingnd", new, o_h["execution"], a.head_ref, {"draft_depth": 0}, o_h)]
            jobs.append({**{k: v for k, v in jf.items() if k == "llama_kv_rocm"}, "name": name, "runner": dev["runner"],
                         **({"replica": replica} if replica > 1 else {}), **({"repeat_rows": rr} if rr > 1 else {}), **({"prompts_2k": p2} if p2 else {}), "card": new,
                         **{k: v for k, v in jf.items() if k != "llama_kv_rocm" and k != f"require_preset_{key}"},
                         "kit": m["kit"], "llamacpp": dev["llamacpp"], "llamacpp_vulkan": dev["vulkan"], "variants": variants, "steps": steps})
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return jobs, skipped, NAME


def build(a, sampling_decode=None, extra_models=None, published_memory=None):
    dev = DEVICES[a.device]
    refs = json.load(open(a.refs)) if a.refs else {}
    models = {m["repo"].split("/")[-1]: m for m in json.load(open(NIGHTLY))["models"]}
    models.update(extra_models or {})

    def steps_of(n, nc, lr, rot=0, ext=(), slug=None):
        # fill: the full list here; fill_jobs() drops what each model's card already has (it needs the slug)
        full = full_steps(n, nc, lr, rot, ext)
        if slug and not matched_spec.drafts(f"loom-fun/{slug}"):   # no drafting: the undrafted run and llama.cpp's drafted load are the same loads
            full = [s for s in full if s not in ("c4:stagingnd", "llamac4@rocm", "llamac4@vulkan")]
        return job_presets.apply("full" if a.preset == "fill" else a.preset, full, "staging", a.gates, dev["runner"], kl=kl_gate(slug, a.device))

    def full_steps(n, nc, lr, rot=0, ext=()):
        return ([f"perf:{v}:1" for v in abba(n, start=rot)] + [f"perf:{v}:1:long" for v in abba(n, start=1 + rot)]
                + [f"c4:{v}" for v in abba(nc, start=rot)] + ["c4:stagingnd"] + list(ext) + ["textmatch:fun", "textmatch:staging",
                 "func:staging", "ktest:staging", *([f"gates:staging:{a.gates}"] if a.gates else []),
                 *([] if not a.baselines else [f"llama@rocm.np1:{lr}", f"llama@rocm.np1:{lr}:long", "llamac4@rocm.nodraft", "llamac4@rocm",
                                              f"llama@vulkan.np1:{lr}", f"llama@vulkan.np1:{lr}:long", "llamac4@vulkan.perslot.nodraft",
                                              "llamac4@vulkan"])])
    if a.base_ref or a.head_ref:
        if not (a.base_ref and a.head_ref):
            sys.exit("--base-ref and --head-ref go together")
        jobs, skipped, NAME = build_refs(a, dev, models, refs, steps_of)
        if not jobs:
            sys.exit("no job: " + (", ".join(skipped) + f" do not fit the {NAME}" if skipped else "no model given"))
        pool = card_lib.GPUS[a.device]["memory_bytes"]
        note = f"{NAME} A/B of {a.base_ref} (fun) against {a.head_ref} (staging) (ab_jobs.py --base-ref/--head-ref): each variant carries its ref's serving settings"
        if pool is None:
            return {"_comment": note, "runner": dev["runner"], "memory_bytes": jobs[0]["memory_bytes"], "llama_spec": "matched", "jobs": jobs,
                    "card": jobs[0]["card"], "kit": None, "llamacpp": jobs[0]["llamacpp"]}
        return {"_comment": note + f". Does not fit: {', '.join(skipped) or 'none'}", "runner": dev["runner"], "memory_bytes": pool, "llama_spec": "matched",
                "jobs": jobs, "card": jobs[0]["card"], "kit": None, "llamacpp": dev["llamacpp"], "llamacpp_vulkan": dev["vulkan"]}
    pool = card_lib.GPUS[a.device]["memory_bytes"]
    r9700 = pool is not None   # a device with its own memory pool (the R9700's path: fit table, device preset); Strix Halo takes the package's
    NAME = card_lib.GPUS[a.device]["runner"]
    if r9700:
        fit_path = a.fit or os.path.join(ROOT, card_lib.registry.fit_table(a.device))
        if not os.path.exists(fit_path):
            sys.exit(f"{fit_path}: no fit table for {a.device} (fit.py --device {a.device} writes it)")
        fit = card_lib.fit_rows(fit_path, a.device, ROOT)   # sizing + verdict from the table, the serving settings from the scope rules (exec.*)
    jobs, skipped = [], []
    for slug in a.slugs:
        m = models[slug]
        old = (refs.get(slug) or {}).get("old") or ref(a.old_org, slug, a.old_rev)
        new = (refs.get(slug) or {}).get("new") or ref(a.new_org, slug, a.new_rev)
        # a fast model's decode rate is bimodal per serve session (Qwen3-0.6B: ~297 or ~330 tok/s, both packages): more sessions per side
        dec = (sampling_decode if sampling_decode is not None else card_lib.published_decode)(slug, a.old_org, gpu=a.device)
        n, rr = card_lib.sampling_plan(dec, a.fast_tps)   # the sampling rule (methodology rule 5): fast: 6 sessions, 3 samples per session
        p2 = card_lib.prompts_2k(dec, slug=slug, gpu=a.device)   # the model node's count, or a slow model's: fewer decode_2k prompts per run (rule 5)
        n = a.reps or n
        nc = 4 if rr > 1 else 2
        lr = a.llama_reps or (n if r9700 or a.sdk_ab else 2)   # llama.cpp runs follow the full session count, not the sequential start
        # --sequential (methodology.json "sequential"): a normal-speed model starts at 2+2 sessions and the job extends itself to 6+6 where a
        # row's ratio lands within 2 points of its reject threshold (the "extend" step below); a fast model keeps its fixed 6 sessions
        seq = a.sequential and rr == 1 and not a.reps
        if seq:
            n = card_lib.registry.methodology()["sequential"]["start_sessions_per_side"]
        # --replica R (1-based): the R-th of --replicas independent runs of the same A/B, a job of its own (name suffix -rR from R=2) that a
        # second runner takes; the ABBA order is rotated by R-1 pairs so the two replicas do not share a session order
        replica = getattr(a, "replica", 1)   # set by build_replicas
        rot = replica - 1
        sfx = a.suffix + (f"-r{replica}" if replica > 1 else "")
        name = (dev["prefix"] + slug.lower().replace(".", "-"))[:40 - len(sfx)] + sfx
        ext = [f"extend:{card_lib.registry.methodology()['sequential']['extend_to']}:{n}:{rot}"] if seq else []
        steps = steps_of(n, nc, lr, rot, ext, slug)
        if not r9700:
            jobs.append({
                "name": name, "runner": dev["runner"], **({"replica": replica} if replica > 1 else {}), **({"repeat_rows": rr} if rr > 1 else {}), **({"prompts_2k": p2} if p2 else {}),
                "card": new, "memory_bytes": m["memory_bytes"],
                "kit": m["kit"], "llamacpp": m.get("llamacpp") or dev["llamacpp"], "llamacpp_vulkan": dev["vulkan"],
                "variants": [{"name": "fun", "card": old}, {"name": "staging"},
                             {"name": "funnd", "card": old, "execution": {"draft_depth": 0}},
                             {"name": "stagingnd", "execution": {"draft_depth": 0}}],
                # every run in its own serve session, interleaved (ABBAAB...): a small model's decode rate is a property of the serve
                # session (Qwen3-0.6B: 297 or 345 tok/s for the same package in two sessions on one runner), so each side's median
                # spans n sessions and neither side gets all the slow ones
                # fast models: "repeat_rows" 3 (perf.py --repeat-rows: decode_2k, decode_32k, prefill_8k measured 3 times per session; a
                # session's value is the median of its samples), 6 sessions of each kind
                "steps": steps})
            continue
        if slug in fit:
            got = r9700_fields(slug, fit[slug], m, pool, a.device)
        else:
            budget = (published_memory or {}).get(slug)
            if type(budget) is not int or not 0 < budget <= pool:
                raise ValueError(f"{slug}: no {a.device} fit row or published serving budget within its {pool}-byte pool")
            # Uplift serves both immutable presets unchanged. The actual paired run
            # verifies admission at the published budget when there is no sizing row.
            got = ({f"memory_bytes_{dev['runner']}": budget}, {}, {"execution": {}}, None)
        if not got:
            skipped.append(slug)   # the weights do not fit: no run (the card says "doesn't fit")
            continue
        jf, ex_ctx, o, ctx = got
        nv = lambda vname, ex: {"name": vname, **({"context": ctx} if ctx else {}), **({"execution": ex} if ex else {})}
        ov = lambda vname, extra: {"name": vname, "card": old, **{k: v for k, v in o.items() if k != "execution"},
                                   "execution": {**o["execution"], **extra}}
        jobs.append({
            **{k: v for k, v in jf.items() if k == "llama_kv_rocm"},
            "name": name, "runner": dev["runner"], **({"replica": replica} if replica > 1 else {}), **({"repeat_rows": rr} if rr > 1 else {}), **({"prompts_2k": p2} if p2 else {}), "card": new,
            **{k: v for k, v in jf.items() if k != "llama_kv_rocm"}, "kit": m["kit"], "llamacpp": dev["llamacpp"], "llamacpp_vulkan": dev["vulkan"],
            "variants": [ov("fun", {}), nv("staging", ex_ctx), ov("funnd", {"draft_depth": 0}), nv("stagingnd", {**ex_ctx, "draft_depth": 0})],
            "steps": steps})
    if not jobs:
        sys.exit("no job: " + (", ".join(skipped) + f" do not fit the {NAME}" if skipped else "no model given"))
    if r9700:
        return {"_comment": f"{NAME} A/B (ab_jobs.py): per model one job on one {NAME} runner, old package (fun) vs new package (staging), served as the new "
                            f"card's {NAME} Quick start, same prompts and settings; compare with strix_ab_compare.py. Does not fit: {', '.join(skipped) or 'none'}",
                "runner": dev["runner"], "memory_bytes": pool, "llama_spec": "matched", "jobs": jobs,
                "card": jobs[0]["card"], "kit": None, "llamacpp": dev["llamacpp"], "llamacpp_vulkan": dev["vulkan"]}
    return {"_comment": "Strix Halo A/B of the staging cards (strix_ab_jobs.py): per model one job on one Strix runner, "
                        f"{a.old_org} package (fun) vs {a.new_org} package (staging), same prompts and settings; compare with strix_ab_compare.py",
            "runner": dev["runner"], "memory_bytes": jobs[0]["memory_bytes"], "llama_spec": "matched", "jobs": jobs,
            "card": jobs[0]["card"], "kit": None, "llamacpp": jobs[0]["llamacpp"]}


def parser(device=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("slugs", nargs="+")
    if device is None:
        ap.add_argument("--device", choices=sorted(DEVICES), required=True)
    else:
        ap.set_defaults(device=device)
    ap.add_argument("--gates", default="dev")
    ap.add_argument("--preset", choices=job_presets.PRESETS, default="full",
                    help="step list: full (func, ktest, gates, perf, c4: the default), iterate (no gates, smoke instead of func), final (func + ktest + gates once, new variant only; plus profile on the R9700), fill (only what --have says the card lacks)")
    ap.add_argument("--have", help="evidence_fill.py output (SLUG -> GPU -> have/add): with --preset fill, the steps whose evidence the card already has are left out")
    ap.add_argument("--reps", type=int, default=None, help="serve sessions per side for the 1-stream rows (default: 3; 6 for a fast model, which also gets --repeat-rows 3)")
    ap.add_argument("--fast-tps", type=float, default=100, help="a model whose published target-GPU decode is above this gets 6 short-row sessions and 4 c4 sessions per side")
    ap.add_argument("--old-org", default="loom-fun")
    ap.add_argument("--new-org", default="loom-fun-staging")
    ap.add_argument("--old-rev", help="pin the old card of every slug to this revision (ORG/SLUG@REV)")
    ap.add_argument("--new-rev", help="pin the new card of every slug to this revision")
    ap.add_argument("--refs", help='JSON {"SLUG": {"old": "org/repo@rev", "new": "org/repo@rev"}}: per-slug card references (win over the org/rev options)')
    ap.add_argument("--base-ref", help="git revision of the old setting: its skills/loom-kb scope rules and fit table give the `fun` variants' serving settings (with --head-ref)")
    ap.add_argument("--head-ref", help="git revision of the new setting (the `staging` variants'); e.g. HEAD of a branch whose rules moved a setting")
    ap.add_argument("--build", action="store_true", help="with --base-ref/--head-ref: rebuild each variant's programs from its ref (variant build + ref) instead of serving the card")
    ap.add_argument("--fit", default=None, help="a device with a memory pool (radeon-r9700): its fit table (default: device.json fit_table)")
    ap.add_argument("--baselines", action="store_true", help="also run the llama.cpp ROCm + Vulkan rows (off: the A/B compares Loom with Loom; no llama.cpp re-measure)")
    ap.add_argument("--llama-reps", type=int, default=None, help="llama.cpp runs per 1-stream row (default: 2 on Strix Halo; on the R9700 the Loom session count, as r9700_jobs.py)")
    ap.add_argument("--sdk-ab", action="store_true", help="the SDK A/B of a migration: old = the published card on --old-sdk, new = the package built in the job on --new-sdk (see above)")
    ap.add_argument("--loom-only", action="store_true", help="with --sdk-ab: only the new package on --new-sdk (no old-card variant, no llama.cpp, no textmatch); see above")
    ap.add_argument("--old-sdk", default="0.1.0")
    ap.add_argument("--new-sdk", default=sdk_pin.current()["hrx_loom"])
    ap.add_argument("--suffix", default="", help="appended to the job name (a confirming re-run: -r2)")
    ap.add_argument("--replicas", type=int, default=1, help="independent runs of the A/B per model, all in this one perf.json: replica 1 is the job as before, "
                    "replica R>1 the same job named ...-rR with its ABBA order rotated; a workflow run takes the jobs in parallel on different runners, "
                    "so the ratchet's confirming run (promote_check.py, first = replica 1) costs no second queue wait. A targeted change: --replicas 2")
    ap.add_argument("--sequential", action="store_true", help="methodology.json 'sequential': start at 2+2 sessions, the job extends itself to 6+6 where a "
                    "row's ratio is within 2 points of its reject threshold (a step 'extend:TO:HAVE:ROT', devlab_perf.sh + ab_extend.py); a fast model keeps its 6")
    return ap


def sdk_ab(doc, old_sdk, new_sdk, key):
    """The SDK A/B of a job document (see --sdk-ab): old variants on old_sdk serving the published card, new variants built from the checkout on new_sdk."""
    for j in doc["jobs"]:
        j["sdk"] = new_sdk
        by = {v["name"]: v for v in j["variants"]}
        for old, new in (("fun", "staging"), ("funnd", "stagingnd")):
            if old not in by or new not in by:   # a job that serves no undrafted pair (job_presets.trim_variants)
                continue
            o, n = by[old], by[new]
            n.update({k: v for k, v in o.items() if k not in ("name", "card", "execution")})   # context, cap_pool, ...: the same serving
            n["execution"] = dict(o.get("execution") or {})
            if not n["execution"]:
                del n["execution"]
            n.pop("card", None)
            n["build"] = {}
            # the new package is the one that gets published: build it as fleet/build_fleet.py does (the card's own context, prefill and draft,
            # --memory-gib 4096 so the budget never refits them), so every device's job builds the same programs. The device's served context
            # stays an execution override (context_capacity above), never a build flag: a build at the R9700's fit context or its 34 GiB budget
            # changed prepare()'s context bound (and the programs hash), and refit the context on Strix when the weights are large (122B: 4096).
            n.pop("context", None)
            n["build_args"] = list(n.get("build_args") or []) + ["--memory-gib", "4096"]
            n["sdk"] = new_sdk
            o["sdk"] = old_sdk
            if j.get(f"require_preset_{key}"):
                n[f"require_preset_{key}"] = False   # the rebuilt package has no <first>-device preset: its execution carries the preset's settings
    if doc.get("_comment"):
        doc["_comment"] += f" SDK A/B (--sdk-ab): fun = the published card on hrx-loom {old_sdk}, staging = the package built in the job on {new_sdk}."
    return doc


def loom_only(doc):
    """The Loom-only form of an --sdk-ab document: the old variants and the steps that need them are removed, the new ones stay (their order is the ABBA's
    staging half). Step kinds: perf:V / c4:V name their variant; textmatch compares two packages; extend extends an A/B's sessions; llama* are baselines."""
    gone = {"fun", "funnd"}
    for j in doc["jobs"]:
        j["variants"] = [v for v in j["variants"] if v["name"] not in gone]
        j["steps"] = [x for x in j["steps"] if x.split(":")[0] not in ("textmatch", "extend") and not x.startswith("llama")
                      and not (x.split(":")[0] in ("perf", "c4") and x.split(":")[1] in gone)]
    if doc.get("_comment"):
        doc["_comment"] += " Loom only (--loom-only): the new package alone, no old-card variant, no llama.cpp."
    return doc


def gufo_jobs(doc, a):
    """--baselines with the full or fill preset: a model whose nightly-models.json entry has a "gufo" block for the device also measures Gufo
    in its job (job field "gufo", the steps interleaved with the new package's rows: job_presets.with_gufo). Runs before fill_jobs, which
    drops the Gufo steps when the card already shows Gufo rows (evidence_fill.py "gufoperf:VERSION", and "gufo_c4:VERSION" for its
    4 streams measured both ways)."""
    if not a.baselines or a.preset not in ("full", "fill"):
        return doc
    models = {m["repo"].split("/")[-1]: m for m in json.load(open(NIGHTLY))["models"]}
    for j in doc["jobs"]:
        g = job_presets.gufo_setup(models.get(j["card"].split("/")[-1].split("@")[0]), a.device)
        if g:
            j["gufo"] = g
            j["steps"] = job_presets.with_gufo(j["steps"], "staging")
    return doc


def local_setup_jobs(doc, a):
    """A card whose .github/nightly-models.json "bench" puts the device's rows on a local machine (card_lib.bench_setup): its DevLab jobs measure
    no baseline engine (the card's baselines come from that machine's job, methodology rule 18), and a fill job no rows at all; an A/B's Loom
    rows still compare old and new within the job. A job with nothing left is dropped."""
    bench = {m["repo"].split("/")[-1]: m.get("bench") or {} for m in json.load(open(NIGHTLY))["models"]}
    keep = []
    for j in doc["jobs"]:
        slug = j["card"].split("/")[-1].split("@")[0]
        setup = card_lib.bench_setup(bench.get(slug, {}).get(a.device), a.device)
        if setup and setup["where"] == "local":
            drop = job_presets.ROW_CLASSES if a.preset == "fill" else ("llama_rocm", "llama_vulkan", "vllm", "gufoperf", "gufo_c4")
            j["steps"] = [x for x in j["steps"] if job_presets.step_class(x) not in drop]
            print(f"{slug}: the card's {a.device} rows come from {setup['machine']} at {card_lib.power_limit_text(setup['power_mode'])} "
                  "(nightly-models.json bench; loom-fleet publish.md), not from this job", file=sys.stderr)
            if not j["steps"]:
                continue
            job_presets.trim_variants(j)
        keep.append(job_presets.drop_unused_gufo(j))
    doc["jobs"] = keep
    return doc


def fill_jobs(doc, a):
    """--preset fill: each job keeps only the steps whose evidence its model's card lacks on the device (--have, evidence_fill.py), plus the
    checks of a changed setting; the A/B's old side goes with the perf rows it pairs with. A job with nothing left is dropped."""
    if a.preset != "fill":
        return doc
    if not a.have:
        sys.exit("--preset fill needs --have HAVE.json (evidence_fill.py)")
    have_doc = json.load(open(a.have))
    models = {m["repo"].split("/")[-1]: m for m in json.load(open(NIGHTLY))["models"]}
    keep = []
    for j in doc["jobs"]:
        slug = j["card"].split("/")[-1].split("@")[0]
        entry = (have_doc.get(slug) or {}).get(a.device)
        if entry is None:
            sys.exit(f"{slug}: no {a.device} entry in {a.have} (evidence_fill.py --package PKG --gpu {a.device} ... -o {a.have})")
        have, add = job_presets.have_for(entry, job_presets.gufo_version(models.get(slug), a.device))
        j["steps"] = job_presets.apply("fill", j["steps"], "staging", a.gates, j.get("runner"), have, add, kl=kl_gate(slug, a.device))
        if j["steps"]:
            keep.append(job_presets.trim_variants(j))
        else:
            print(f"{slug}: every step's evidence is on the card already: no job", file=sys.stderr)
    doc["jobs"] = keep
    if not keep:
        sys.exit("no job: every step's evidence is on the cards already")
    return doc


def build_replicas(a):
    """build(a) for replica 1 alone (--replicas 1: the document as before, byte for byte); more replicas append the other replicas' jobs
    (same runner, perf.json order: all replica 1 jobs, then replica 2, ...) to the one document."""
    a.replica = 1
    doc = build(a)
    if a.preset == "final":
        for j in doc["jobs"]:
            job_presets.trim_variants(j)
    local_setup_jobs(fill_jobs(gufo_jobs(doc, a), a), a)
    for r in range(2, a.replicas + 1):
        a.replica = r
        more = build(a)["jobs"]
        if a.preset == "final":
            more = [job_presets.trim_variants(j) for j in more]
        doc["jobs"] += local_setup_jobs(fill_jobs(gufo_jobs({"jobs": more}, a), a), a)["jobs"]
    if not doc["jobs"]:
        sys.exit("no job: nothing left to measure on DevLab")
    if a.sdk_ab:
        sdk_ab(doc, a.old_sdk, a.new_sdk, card_lib.registry.device(a.device)["runner"]["key"])
        if a.loom_only:
            loom_only(doc)
    elif a.loom_only:
        sys.exit("--loom-only is a form of --sdk-ab")
    for j in doc["jobs"]:   # a variant no step serves (the old package undrafted: the 4-stream rows serve each package as shipped) is not installed
        job_presets.trim_variants(with_kl_bundle(j))
    if a.replicas > 1:
        doc["_comment"] += f" {a.replicas} replicas per model (jobs ...-r2 ...): independent runs on different runners (the ratchet's confirming run)."
    return doc


def main(argv=None, device=None):
    a = parser(device).parse_args(argv)
    try:
        document = build_replicas(a)
    except card_lib.SamplingMetadataError as exc:
        raise SystemExit(str(exc)) from None
    json.dump(document, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()

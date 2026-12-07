"""Step-list presets of a DevLab job (ab_jobs.py, device_jobs.py --preset): what an experiment job runs at each stage.

  full     (the default of the generators: a card's first measurement needs every step; regen.py always uses it)
           func, ktest, [gates], perf rows, c4, [baselines]: the lists the generators always wrote.
  iterate  the loop of an optimization: build + ktest + perf + c4 (+ the A/B text match), NO gates, and no func beyond `smoke:V`
           (one served chat request). Measured on a typical 95-minute job (skills/loom-fleet/reference/campaign.md, DevLab): gates 72 %,
           func 16 %, perf 10 %, setup + builds 3 %, ktest 1 %.
  final    the winner only: func + ktest + gates:LEVEL (default dev) once, on the new variant; no perf (iterate measured it), and the
           unchanged base variant is not even built (a base that is already gated is never gated again). On a runner in
           PROFILE_RUNNERS it also takes profile:NEW (HAL per-kernel device time of prefill and one drafted decode step), so every
           card on that GPU carries a profile.
  fill     a card update: the final preset's steps plus the full list's rows and baselines, minus every step whose evidence the card
           already has on the package's programs (HAVE: evidence_fill.py), plus the checks of a changed setting (ADD, e.g. longout).
           Nothing covered: the same as full with the gates. Everything covered: an empty job (do not submit it).

Gufo: a card whose .github/nightly-models.json entry has a "gufo" block for the job's GPU (gufo_setup) shows a Gufo column there; the
generators add the job field "gufo" (devlab_perf.sh) and interleave the Gufo steps with the new variant's rows (with_gufo) in the full
list, so full and fill jobs measure it; it is a baseline engine like llama.cpp (iterate drops it, final has no rows).
"""
PRESETS = ("full", "iterate", "final", "fill")
PROFILE_RUNNERS = ("r9700",)   # runner keys whose final jobs carry profile:NEW
GATE_LEVELS = ("dev", "fast", "quick", "full")   # gates.sh LEVEL, weakest first (make_info.py GATE_LEVELS)
ROW_CLASSES = ("perf", "perf_long", "c4", "llama_rocm", "llama_vulkan", "llama_rocm_c4", "llama_vulkan_c4", "vllm", "gufoperf", "gufo_c4")   # step classes that produce a card's performance rows
GUFO_STEPS = ("gufoperf", "gufoc4", "gufoc4d")   # devlab_perf.sh's Gufo engine steps (not `gufo:V`, the conformance check of a Loom package)
GUFO_KEYS = ("image", "model", "draft", "speculative", "projector", "context")   # the job field "gufo" devlab_perf.sh reads


def step_class(step):
    """The evidence a step produces, as evidence_fill.py names it: func, ktest, gates, profile, perf (the short rows; an A/B's text match and
    extension go with them), perf_long, c4, llama_rocm, llama_vulkan (the 1-stream rows), llama_rocm_c4, llama_vulkan_c4 (4 streams, with
    and without drafting: methodology rule 4), vllm, gufoperf (Gufo's 1-stream rows, gufoperf short and long), gufo_c4 (Gufo's 4 streams,
    gufoc4 and gufoc4d: with and without drafting); any other step kind is its own class (smoke, coldrepeat, longout ...)."""
    kind = step.split(":")[0]
    if kind in ("gufoc4", "gufoc4d"):
        return "gufo_c4"
    if kind in GUFO_STEPS:
        return "gufoperf"
    if kind == "perf":
        return "perf_long" if step.endswith(":long") else "perf"
    if kind in ("textmatch", "extend"):
        return "perf"
    if kind.startswith("llama"):
        return ("llama_vulkan" if "@vulkan" in kind else "llama_rocm") + ("_c4" if kind.startswith("llamac4") else "")
    if kind.startswith("vllm"):
        return "vllm"
    return kind


def covered(step, have):
    """Whether HAVE (classes; a gates entry is "gates:LEVEL") already holds the evidence STEP would produce. A gates step is covered by
    gates at its level or a stronger one."""
    cls = step_class(step)
    if cls == "gates":
        want = step.split(":")[2] if step.count(":") >= 2 else "dev"
        got = [h.split(":", 1)[1] for h in have if h.startswith("gates:")]
        rank = lambda lv: GATE_LEVELS.index(lv) if lv in GATE_LEVELS else -1
        return any(rank(g) >= rank(want) for g in got)
    return cls in have


KL_KINDS = ("kl", "klverdict")


def kl_steps(new, base, short):
    """The KL accuracy gate (loom-kb topic benchmark) of NEW against BASE (the live card): both builds' decode, prefill and (SHORT: the
    reference has a short-prompt set) short-prompt scores, then the verdict, which the gates step after it runs as the gate `kl`.
    A build whose scores are committed next to the reference is not scored again (devlab_perf.sh kl)."""
    paths = ["decode", "prefill"] + (["short"] if short else [])
    return [f"kl:{v}:{p}" for v in (base, new) for p in paths] + [f"klverdict:{new}:{base}"]


def with_kl(steps, new, kl):
    """STEPS with the KL gate's steps (kl_steps; KL = {"base": B, "short": bool}, or None for a card without a reference) right before
    NEW's gates step: the KL gate runs whenever the gates do, never on its own and never twice."""
    steps = [s for s in steps if s.split(":")[0] not in KL_KINDS]
    if not kl:
        return steps
    out = []
    for s in steps:
        if s.startswith(f"gates:{new}"):
            out += kl_steps(new, kl["base"], kl.get("short"))
        out.append(s)
    return out


def apply(preset, steps, new, gates="dev", runner=None, have=(), add=(), kl=None):
    """with_kl(the step list of PRESET from the FULL list STEPS); NEW is the variant the change is in ("staging" for an A/B, "card"
    for a per-model job); GATES the level of the final preset's gates step; RUNNER the job's runner key (PROFILE_RUNNERS); HAVE and
    ADD the fill preset's covered classes and extra step kinds (evidence_fill.py); KL the KL gate's base variant and short set."""
    return with_kl(_apply(preset, steps, new, gates, runner, have, add), new, kl)


def _apply(preset, steps, new, gates="dev", runner=None, have=(), add=()):
    if preset == "full":
        return list(steps)
    if preset == "iterate":
        out = []
        for s in steps:
            if s == f"func:{new}":
                out.append(f"smoke:{new}")
            elif s.startswith("gates:") or s.startswith("vllm") or s.startswith("llama") or s.split(":")[0] in GUFO_STEPS:
                continue   # gates and the baseline engines are not part of an iteration (a baseline is measured once, on the final job)
            else:
                out.append(s)
        return out
    final = [f"func:{new}", f"ktest:{new}", f"gates:{new}:{gates or 'dev'}", *([f"profile:{new}"] if runner in PROFILE_RUNNERS else [])]
    if preset == "final":
        return final
    if preset == "fill":
        rest = [s for s in steps if step_class(s) not in ("func", "ktest", "gates", "profile", "smoke")]
        out = [s for s in final + rest if not covered(s, have)]
        return out + [f"{k}:{new}" for k in add if f"{k}:{new}" not in out]
    raise ValueError(f"unknown preset {preset!r}: {', '.join(PRESETS)}")


def gufo_setup(entry, gpu):
    """The job field "gufo" of a .github/nightly-models.json ENTRY on GPU, or None: its "gufo" block for GPU pins the Gufo release container
    (image@sha256), Gufo's model file and drafting, projector and context (devlab_perf.sh header); its "version" (the make_info.py perf
    --baseline-version the card shows), "label" and "differs" are the card column's and stay out of the job."""
    g = ((entry or {}).get("gufo") or {}).get(gpu)
    return {k: g[k] for k in GUFO_KEYS if k in g} if g else None


def gufo_version(entry, gpu):
    """The Gufo release the ENTRY's "gufo" block for GPU pins ("version", e.g. "0.40.0 (37f2000)"), or None."""
    return (((entry or {}).get("gufo") or {}).get(gpu) or {}).get("version")


def with_gufo(steps, new):
    """The full list STEPS with Gufo interleaved into the NEW variant's rows: gufoperf:1 after every perf:NEW:1, gufoperf:1:long after
    every perf:NEW:1:long (one Gufo session per Loom session), gufoc4 and gufoc4d (its drafted 4-stream load: methodology rule 4) after the
    last c4 step (at the end without one)."""
    out = []
    for s in steps:
        out.append(s)
        if s == f"perf:{new}:1":
            out.append("gufoperf:1")
        elif s == f"perf:{new}:1:long":
            out.append("gufoperf:1:long")
    c4 = [i for i, s in enumerate(out) if s.split(":")[0] == "c4"]
    at = c4[-1] + 1 if c4 else len(out)
    out[at:at] = ["gufoc4", "gufoc4d"]
    return out


def have_for(entry, gufo=None):
    """(have, add) of one evidence_fill.py entry ({"have": [...], "add": [...]}). A stored llama.cpp row ("llama_rocm:BUILD"; vLLM's,
    "vllm:VERSION", likewise) stays valid for
    the build it was measured with (methodology rule 17), so a fill job never re-measures it (its 4 streams, "llama_rocm_c4:BUILD", only
    once measured with and without drafting, methodology rule 4), even when the device's pinned build is newer:
    moving a card to another baseline build is its own decision, made with the full preset. Stored Gufo rows ("gufoperf:VERSION") count
    only for the Gufo release GUFO the card's nightly-models.json entry pins (gufo_version): a changed pin re-measures the column; its
    4 streams ("gufo_c4:VERSION") likewise, once measured with and without Gufo's drafting (methodology rule 4)."""
    have = set()
    for h in (entry or {}).get("have") or []:
        if h.startswith(("llama_rocm:", "llama_vulkan:", "llama_rocm_c4:", "llama_vulkan_c4:", "vllm:")):
            have.add(h.split(":", 1)[0])
        elif h.startswith(("gufoperf:", "gufo_c4:")):
            if gufo is not None and h.split(":", 1)[1] == gufo:
                have.add(h.split(":", 1)[0])
        else:
            have.add(h)
    return have, list((entry or {}).get("add") or [])


def trim_variants(job):
    """Drop the variants no step uses (the final preset serves only the new variant: the unchanged base is not built), and the "gufo"
    field when no Gufo step is left."""
    used = {s.split(":")[1] for s in job["steps"] if s.count(":") >= 1 and s.split(":")[0] not in GUFO_STEPS}
    job["variants"] = [v for v in job["variants"] if v["name"] in used]
    return drop_unused_gufo(job)


def drop_unused_gufo(job):
    """JOB without its "gufo" field when no Gufo step (class gufoperf or gufo_c4) is left in it."""
    if not any(step_class(s) in ("gufoperf", "gufo_c4") for s in job["steps"]):
        job.pop("gufo", None)
    return job

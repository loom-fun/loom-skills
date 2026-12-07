#!/usr/bin/env python3
"""ETA estimator for campaign work: every estimate comes from the measured duration of past DevLab jobs, never a guess.

usage: eta.py history [--days N] [--refresh] [--json]            median / p80 run time and queue wait per job type and device
       eta.py --plan FILE [--days N] [--refresh] [--json]       ETA per card of a plan, plus a one-line pool summary
       eta.py [--days N] [--refresh] [--json]                   the pool summary alone
       --offline: cache only, no gh calls. gh failures fall back to the cache; auth failures say `gh auth login`.

Data. `gh api` over loom-fun/loom-skills Actions: the runs of the DevLab workflows (devlab-*, nightly-gates) of the last N days
(default 7) and their self-hosted jobs. Per job: name, device (runner label strix-halo | radeon-r9700), queued time (created ->
started), run time (started -> completed) and conclusion. Finished runs never change, so they are cached in
~/.cache/loom-eta/jobs.json ($LOOM_ETA_CACHE overrides) and only runs not yet cached are fetched; --refresh drops the cache.
Run time statistics use jobs that concluded success or failure (a cancelled job's time says nothing about a full run).

Job types (classify(): the job name, then the workflow, then the step names): tbg (Terminal-Bench), kl, fullctx, ktest, profile,
final (full card job: gates + perf + full context), gates, ab (perf A/B and every other perf experiment job), other. Matrix job names
are chosen by whoever dispatches (`ud-q6xl-wmma68`, `std-strix-gates`, `udkl-r9700`), so the classifier reads name tokens.

Plan (YAML or JSON): {"cards": {NAME: [STEP, ...]}}. A STEP, run in sequence per card, is either
  {type: ab, device: strix, count: 1, in_flight: [RUN_ID, ...]}     GPU jobs, `count` of them in parallel (default 1);
                                                                    device: [strix, r9700] runs the job on both, in parallel
  {type: agent | owner_review | <any non-job name>, minutes: M, note: ...}   a fixed human or agent step (minutes required)
A step with in_flight run ids is already running: its remaining time comes from those runs' real jobs. Devices: strix, r9700.

Estimate (all durations in minutes; "likely" uses the median, "late" the p80 of the same (type, device) history; with fewer than
3 samples of that device the type's history over both devices is used; still under 3, the few samples are used and flagged "thin";
with only cancelled runs (a floor, not a duration) or nothing the step is "unknown").
  in-flight job, running : stat - elapsed while elapsed <= median; FLOOR (5 min) while median < elapsed <= p80 (late: p80 - elapsed);
                           past the p80 it is "overdue": printed ">=", and the card ETA reads "at least"
  in-flight job, queued  : (its place in the queue, counting only jobs queued longer than it, minus the time it already waited) + stat
  each in-flight job is costed by its own job type and device (the plan's type is used only when the name classifies "other")
  a step or card with no measured duration (no data, or only cancelled runs) prints "unknown", never a number
  a step finishes when its slowest job finishes; steps run back to back, so a card's ETA = now + sum of its steps.
  not-started step       : queue wait + stat (jobs of one step run in parallel)
Queue wait for a step of n jobs on a device with R runners online (ephemeral runners: R = max(online, busy, 1)), Q jobs queued
ahead, free = online - busy:
  waves = max(Q + n - free, 0) / R                the pool finishes R jobs per device_run, so this many device_runs
                                                  pass before the step's last job gets a runner (a continuous rate, no rounding)
  wait  = hist_queue + waves * device_run         hist_queue = median queued time of the device's jobs in the window (the
                                                  provisioning and dispatch latency that remains even on an idle pool);
                                                  device_run = median run time of all that device's jobs
The queue depth term applies only while the step starts before the present queue has drained (start offset < Q / R *
device_run); later steps pay hist_queue only. Critical path = the step with the longest likely time in the card.
Times print in US Eastern (America/New_York).
"""
import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

REPO = "loom-fun/loom-skills"
CACHE = os.environ.get("LOOM_ETA_CACHE", os.path.expanduser("~/.cache/loom-eta/jobs.json"))
DEVLAB_WORKFLOWS = re.compile(r"\.github/workflows/(devlab-[a-z]+|nightly-gates)\.yml$")
DEVICES = {"strix-halo": "strix-halo", "strix": "strix-halo", "radeon-r9700": "radeon-r9700", "r9700": "radeon-r9700"}
SHORT = {"strix-halo": "strix", "radeon-r9700": "r9700"}
FLOOR_MIN = 5.0
MIN_SAMPLES = 3
ET = ZoneInfo("America/New_York")
TYPES = ("final", "ab", "gates", "ktest", "profile", "kl", "tbg", "fullctx", "ev", "hostcheck", "other")
FIXED_TYPES = ("agent", "owner_review", "human")
STEP_KEYS = {"type", "device", "count", "in_flight", "minutes", "note"}


# ---------------------------------------------------------------- classifier

def classify(name, workflow="", steps=()):
    """Job type from the matrix job name (token rules), then the workflow, then the step names."""
    toks = set(re.split(r"[^a-z0-9]+", name.lower()))
    low = name.lower()
    if toks & {"tbg", "tb", "terminalbench"} or "terminal-bench" in low:
        return "tbg"
    if "hostcheck" in toks:
        return "hostcheck"
    if "ev" in toks:
        return "ev"
    if any(re.match(r"^(ud)?kl(\d|ref|smoke|$)", t) for t in toks):
        return "kl"
    if toks & {"fullctx", "longctx", "ctx"} or "full-ctx" in low or "fullcontext" in low:
        return "fullctx"
    if toks & {"ktest", "kbench"} or "kernel-bench" in low:
        return "ktest"
    if toks & {"profile", "prof", "profiling"}:
        return "profile"
    if toks & {"final", "full"}:
        return "final"
    if any(re.fullmatch(r"gates?\d*m?", t) for t in toks):
        return "gates"
    if toks & {"ab", "wmma", "dd", "round", "exp", "perf"} or any(re.fullmatch(r"(mv|ab)\d+|r\d{1,2}", t) for t in toks) \
            or re.search(r"(wmma|ab)\d+$", low):
        return "ab"
    wf = workflow.lower()
    if "kbench" in wf:
        return "ktest"
    if "nightly-gates" in wf:
        return "gates"
    stext = " ".join(steps).lower()
    if "terminal-bench" in stext:
        return "tbg"
    if "profile" in stext:
        return "profile"
    return "other"  # unknown names stay out of the A/B statistics


def device_of(labels):
    for lab in labels:
        if lab in ("strix-halo", "radeon-r9700"):
            return lab
    return None


# ---------------------------------------------------------------- statistics

def percentile(vals, p):
    """Linear-interpolated percentile (p in 0..100) of a non-empty list."""
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def build_stats(jobs):
    """{(type, device): {"n", "median", "p80"}} in minutes plus device-wide queue and run medians.

    Keys: (type, device), (type, None) for both devices pooled, (None, device) for every type of one device."""
    runs = {}
    queues = {}
    for j in jobs:
        if j.get("conclusion") == "cancelled" and j.get("run_min") is not None:
            runs.setdefault(("cancelled:" + j["type"], None), []).append(j["run_min"])  # lower bounds, the last resort
        if j.get("conclusion") not in ("success", "failure") or j.get("run_min") is None:
            continue
        for key in ((j["type"], j["device"]), (j["type"], None), (None, j["device"])):
            runs.setdefault(key, []).append(j["run_min"])
        if j.get("queue_min") is not None:
            queues.setdefault(j["device"], []).append(j["queue_min"])
    stats = {k: {"n": len(v), "median": statistics.median(v), "p80": percentile(v, 80)} for k, v in runs.items()}
    qmed = {d: statistics.median(v) for d, v in queues.items()}
    return stats, qmed


def lookup(stats, typ, device):
    """(median, p80, note) for a step. Preference: the device's own history with >= MIN_SAMPLES, the type pooled over both devices
    with >= MIN_SAMPLES, whatever fewer samples exist ("thin"), then cancelled runs ("lower bound": their time is a floor, not a
    duration), else (None, None, "no data"). Notes starting "lower bound" or "no data" mean the duration is unknown (is_unknown)."""
    for key, note in (((typ, device), ""), ((typ, None), "both devices pooled")):
        s = stats.get(key)
        if s and s["n"] >= MIN_SAMPLES:
            return s["median"], s["p80"], note
    for key in ((typ, device), (typ, None)):
        s = stats.get(key)
        if s:
            return s["median"], s["p80"], "thin: %d sample%s" % (s["n"], "" if s["n"] == 1 else "s")
    s = stats.get(("cancelled:" + typ, None))
    if s:
        return s["median"], s["p80"], "lower bound: only cancelled runs (%d, >= %s)" % (s["n"], fmt_min(s["median"]))
    return None, None, "no data"


def is_unknown(note):
    return note.startswith("no data") or note.startswith("lower bound")


# ---------------------------------------------------------------- pool

class Pool:
    """Snapshot of the runner pool: per device online / busy runners and queued / running jobs with elapsed time."""

    def __init__(self, now, online=None, busy=None, queued=None, running=None):
        self.now = now
        self.online = online or {}
        self.busy = busy or {}
        self.queued = queued or {}      # device -> [{"name","type","wait_min"}]
        self.running = running or {}    # device -> [{"name","type","elapsed_min"}]

    def runners(self, dev):
        return max(self.online.get(dev, 0), self.busy.get(dev, 0), 1)

    def depth(self, dev):
        return len(self.queued.get(dev, []))

    def free(self, dev):
        return max(self.online.get(dev, 0) - self.busy.get(dev, 0), 0)

    def summary(self):
        parts = []
        for dev in ("strix-halo", "radeon-r9700"):
            parts.append("%s %d online, %d busy, %d running, %d queued" % (
                SHORT[dev], self.online.get(dev, 0), self.busy.get(dev, 0), len(self.running.get(dev, [])), self.depth(dev)))
            el = [r["elapsed_min"] for r in self.running.get(dev, [])]
            w = [q["wait_min"] for q in self.queued.get(dev, [])]
            if el:
                parts[-1] += " (longest running %s)" % fmt_min(max(el))
            if w:
                parts[-1] += " (longest queued %s)" % fmt_min(max(w))
        return "Pool: " + "; ".join(parts)


def queue_wait(pool, qmed, stats, dev, n, start_offset_min):
    """Expected minutes from now until the last of n jobs of a step starts on dev (docstring: Estimate)."""
    hist = qmed.get(dev, 0.0)
    dev_run = stats.get((None, dev), {}).get("median", 0.0)
    if dev_run <= 0:
        return hist
    R, Q = pool.runners(dev), pool.depth(dev)
    drain = Q / R * dev_run
    if start_offset_min >= drain:
        return hist
    return hist + max(Q + n - pool.free(dev), 0) / R * dev_run


def queued_job_wait(pool, qmed, stats, dev, waited_min):
    """Minutes still to wait for an in-flight queued job that has waited `waited_min`: the model wait for its place (only the jobs
    queued longer than it are ahead; itself is not counted) minus the time it has already waited."""
    hist = qmed.get(dev, 0.0)
    dev_run = stats.get((None, dev), {}).get("median", 0.0)
    ahead = sum(1 for q in pool.queued.get(dev, []) if q["wait_min"] > waited_min)
    total = hist + max(ahead + 1 - pool.free(dev), 0) / pool.runners(dev) * dev_run
    return max(total - waited_min, 0.0)


# ---------------------------------------------------------------- estimator

def job_remaining(job, stats, pool, qmed, fallback_type):
    """(likely, late, flag, note) minutes until one in-flight job finishes, by the job's own type and device.
    flag: "ok" | "overdue" (running past its p80: the value is the FLOOR_MIN, a lower bound) | "unknown" (no measured duration)."""
    if job["status"] == "completed":
        return 0.0, 0.0, "ok", ""
    typ = job.get("type") if job.get("type") not in (None, "other") else fallback_type
    dev = job["device"]
    med, p80, note = lookup(stats, typ, dev)
    tag = "%s %s" % (typ, SHORT[dev])
    if med is None or is_unknown(note):
        return 0.0, 0.0, "unknown", "%s: %s" % (tag, note)
    wait = 0.0
    el = 0.0
    if job["status"] == "queued":
        wait = queued_job_wait(pool, qmed, stats, dev, job.get("wait_min", 0.0))
    else:
        el = job["elapsed_min"]
        if el > p80:
            return FLOOR_MIN, FLOOR_MIN, "overdue", "overdue (%s elapsed, past p80 %s)" % (fmt_min(el), fmt_min(p80))
    return wait + max(med - el, FLOOR_MIN if el > med else 0.0), wait + max(p80 - el, FLOOR_MIN), "ok", note


def estimate_card(steps, pool, stats, qmed, flight):
    """Walk a card's steps in sequence. flight: run id -> [job dicts of that run] (None when the pool is unavailable).
    Result: likely_min / late_min (the sum over steps whose duration is known), steps, critical, and "bound": "exact" | "at_least"
    (a step is overdue) | "unknown" (a step has no measured duration)."""
    t_med = t_p80 = 0.0
    rows = []
    for st in steps:
        typ = st["type"]
        if "minutes" in st:
            m = float(st["minutes"])
            rows.append({"step": st.get("note") and "%s (%s)" % (typ, st["note"]) or typ, "flag": "ok", "likely": m, "late": m, "note": ""})
            t_med += m
            t_p80 += m
            continue
        lk = lt = 0.0
        flags, notes = set(), []
        if st.get("in_flight"):
            label = "%s in flight (%s)" % (typ, ",".join(str(r) for r in st["in_flight"]))
            for rid in st["in_flight"]:
                jobs = (flight or {}).get(int(rid))
                if jobs is None:
                    flags.add("unknown")
                    notes.append("run %s state unavailable" % rid)
                    continue
                for j in jobs:
                    a, b, flag, note = job_remaining(j, stats, pool, qmed, typ)
                    lk, lt = max(lk, a), max(lt, b)
                    flags.add(flag)
                    if note:
                        notes.append(note)
        else:
            devs = st["device"] if isinstance(st["device"], list) else [st["device"]]   # a list: the same job on each, in parallel
            n = int(st.get("count", 1))
            label = "%s %s x%d" % (typ, "+".join(SHORT[DEVICES[d]] for d in devs), n)
            for d in devs:
                dev = DEVICES[d]
                med, p80, note = lookup(stats, typ, dev)
                if med is None or is_unknown(note):
                    flags.add("unknown")
                    notes.append(note)
                    continue
                wait = queue_wait(pool, qmed, stats, dev, n, t_med)
                lk, lt = max(lk, wait + med), max(lt, wait + p80)
                if note:
                    notes.append(note)
        flag = "unknown" if "unknown" in flags else "overdue" if "overdue" in flags else "ok"
        rows.append({"step": label, "flag": flag, "likely": lk, "late": lt, "note": "; ".join(sorted(set(notes)))})
        t_med += lk
        t_p80 += lt
    known = [r for r in rows if r["flag"] != "unknown"]
    crit = max(known, key=lambda r: r["likely"]) if known else None
    flags = {r["flag"] for r in rows}
    bound = "unknown" if "unknown" in flags else "at_least" if "overdue" in flags else "exact"
    return {"likely_min": t_med, "late_min": t_p80, "steps": rows, "critical": crit["step"] if crit else None, "bound": bound,
            "unknown_steps": [r["step"] for r in rows if r["flag"] == "unknown"]}


# ---------------------------------------------------------------- formatting

def fmt_min(m):
    m = int(round(m))
    return "%dh%02dm" % (m // 60, m % 60) if m >= 60 else "%dm" % m


def clock(now, minutes):
    t = (now + timedelta(minutes=minutes)).astimezone(ET)
    d = (t.date() - now.astimezone(ET).date()).days
    return t.strftime("%H:%M ET") + (" +%dd" % d if d else "")


# ---------------------------------------------------------------- gh data

class GhError(RuntimeError):
    """A failed `gh api` call; str() is a one-line message fit to print."""


def gh(args):
    """`gh api ARGS` stdout; a 5xx is retried three times. Raises GhError (auth failures say to run `gh auth login`)."""
    for attempt in range(3):
        try:
            r = subprocess.run(["gh", "api"] + args, capture_output=True, text=True)
        except FileNotFoundError:
            raise GhError("the gh CLI is not installed (https://cli.github.com), then run `gh auth login`")
        if not r.returncode:
            return r.stdout
        err = r.stderr.strip()
        if re.search(r"gh auth login|HTTP 401|not logged|authentication", err, re.I):
            raise GhError("gh is not authenticated: run `gh auth login`")
        if "HTTP 5" not in err:
            break
        time.sleep(2 * (attempt + 1))
    raise GhError("gh api %s failed: %s" % (args[0] if args else "", " ".join(err.split())[:200]))


def gh_lines(args, jq):
    out = gh(["--paginate"] + args + ["--jq", jq])
    return [json.loads(l) for l in out.splitlines() if l.strip()]


def parse_ts(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) if s else None


def job_record(j, run):
    """Cacheable record of one self-hosted job, or None for CPU jobs and jobs that never started."""
    dev = device_of(j.get("labels", []))
    if dev is None or "self-hosted" not in j.get("labels", []) or not j.get("started_at") \
            or j.get("conclusion") == "skipped" or "${{" in j["name"] or j["name"].startswith("matrix."):
        return None  # CPU job, never ran, or a matrix placeholder name of a job that was skipped
    created, started, done = parse_ts(j["created_at"]), parse_ts(j["started_at"]), parse_ts(j.get("completed_at"))
    steps = [s["name"] for s in j.get("steps", []) if s.get("conclusion") != "skipped"]
    return {"id": j["id"], "run": run["id"], "workflow": run["path"].split("/")[-1], "name": j["name"], "device": dev,
            "type": classify(j["name"], run["path"], steps), "conclusion": j.get("conclusion"), "status": j["status"],
            "created": j["created_at"], "started": j["started_at"], "completed": j.get("completed_at"),
            "queue_min": (started - created).total_seconds() / 60, "run_min": (done - started).total_seconds() / 60 if done else None}


def run_jobs(run):
    raw = gh_lines(["repos/%s/actions/runs/%d/jobs?per_page=100" % (REPO, run["id"])], ".jobs[]")
    return [r for r in (job_record(j, run) for j in raw) if r]


def read_cache():
    """The cache dict, or an empty one when the file is missing or corrupt (a corrupt cache is refetched)."""
    try:
        with open(CACHE) as fh:
            cache = json.load(fh)
        if isinstance(cache.get("runs"), dict):
            for v in cache["runs"].values():
                parse_ts(v["created"]), v["jobs"][0:0]
            return cache
        raise ValueError("no runs mapping")
    except FileNotFoundError:
        pass
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        print("cache %s is corrupt (%s): refetching" % (CACHE, e), file=sys.stderr)
    return {"runs": {}}


def cached_jobs(cache, cutoff):
    return [j for v in cache["runs"].values() if parse_ts(v["created"]) >= cutoff for j in v["jobs"]]


def load_history(days, refresh, offline=False):
    """Completed-run jobs of the last `days` days, incrementally cached. Returns a list of job records.
    --offline reads the cache only; when gh fails (not logged in, no network) the cache is used with a warning."""
    cache = {"runs": {}} if refresh else read_cache()
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    if offline:
        print("history: offline, %d cached runs" % len(cache["runs"]), file=sys.stderr)
        return cached_jobs(cache, cutoff)
    since = cutoff.strftime("%Y-%m-%d")
    try:
        runs = gh_lines(["repos/%s/actions/runs?per_page=100&status=completed&created=>=%s" % (REPO, since)],
                        ".workflow_runs[]|{id,path,created_at}")
    except GhError as e:
        if not cache["runs"]:
            raise
        print("%s; using the cache of %d runs" % (e, len(cache["runs"])), file=sys.stderr)
        return cached_jobs(cache, cutoff)
    todo = [r for r in runs if DEVLAB_WORKFLOWS.search(r["path"]) and str(r["id"]) not in cache["runs"]]

    def fetch(r):
        try:
            return r, run_jobs(r)
        except GhError as e:
            print("skipped run %d: %s" % (r["id"], e), file=sys.stderr)
            return r, None

    fresh = 0
    with ThreadPoolExecutor(8) as pool:
        for r, js in pool.map(fetch, todo):
            if js is not None:
                cache["runs"][str(r["id"])] = {"created": r["created_at"], "jobs": js}
                fresh += 1
    cache["runs"] = {k: v for k, v in cache["runs"].items() if parse_ts(v["created"]) >= cutoff}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    tmp = CACHE + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(cache, fh)
    os.replace(tmp, CACHE)
    print("history: %d runs cached, %d fetched" % (len(cache["runs"]), fresh), file=sys.stderr)
    return cached_jobs(cache, cutoff)


def live_pool(now, extra_runs=()):
    """Pool snapshot plus the jobs of every queued / in-progress run (and extra_runs ids) keyed by run id."""
    online, busy = {}, {}
    for r in _runners():
        dev = device_of([l["name"] for l in r["labels"]])
        if dev and r["status"] == "online":
            online[dev] = online.get(dev, 0) + 1
            busy[dev] = busy.get(dev, 0) + (1 if r["busy"] else 0)
    runs = {}
    for status in ("queued", "in_progress"):
        for r in gh_lines(["repos/%s/actions/runs?per_page=100&status=%s" % (REPO, status)], ".workflow_runs[]|{id,path,created_at}"):
            if DEVLAB_WORKFLOWS.search(r["path"]):
                runs[r["id"]] = r
    flight = {}
    queued, running = {}, {}
    for rid in set(runs) | {int(x) for x in extra_runs}:
        run = runs.get(rid)
        if run is None:
            run = gh_lines(["repos/%s/actions/runs/%d" % (REPO, rid)], "{id,path,created_at}")[0]
        raw = gh_lines(["repos/%s/actions/runs/%d/jobs?per_page=100" % (REPO, rid)], ".jobs[]")
        jobs = []
        for j in raw:
            dev = device_of(j.get("labels", []))
            if dev is None or j.get("conclusion") == "skipped":
                continue
            if j["status"] == "in_progress" and j.get("started_at"):
                el = (now - parse_ts(j["started_at"])).total_seconds() / 60
                typ = classify(j["name"], run["path"])
                jobs.append({"status": "in_progress", "device": dev, "type": typ, "name": j["name"], "elapsed_min": el})
                running.setdefault(dev, []).append({"name": j["name"], "type": typ, "elapsed_min": el})
            elif j["status"] in ("queued", "waiting", "pending"):
                w = (now - parse_ts(j["created_at"])).total_seconds() / 60
                typ = classify(j["name"], run["path"])
                jobs.append({"status": "queued", "device": dev, "type": typ, "name": j["name"], "wait_min": w, "elapsed_min": 0.0})
                queued.setdefault(dev, []).append({"name": j["name"], "type": typ, "wait_min": w})
            elif j["status"] == "completed":
                jobs.append({"status": "completed", "device": dev, "type": classify(j["name"], run["path"]), "name": j["name"], "elapsed_min": 0.0})
        flight[rid] = jobs
    return Pool(now, online, busy, queued, running), flight


def _runners():
    return json.loads(gh(["repos/%s/actions/runners?per_page=100" % REPO]))["runners"]


# ---------------------------------------------------------------- plan

def validate_plan(cards):
    """Raise ValueError with a clear message for the first malformed step."""
    if not cards:
        raise ValueError("the plan has no cards")
    for card, steps in cards.items():
        if not isinstance(steps, list) or not steps:
            raise ValueError("card %s: expected a non-empty list of steps" % card)
        for i, st in enumerate(steps, 1):
            at = "card %s step %d" % (card, i)
            if not isinstance(st, dict) or not isinstance(st.get("type"), str):
                raise ValueError("%s: a step is a mapping with a string `type`" % at)
            extra = set(st) - STEP_KEYS
            if extra:
                raise ValueError("%s: unknown key(s) %s (allowed: %s)" % (at, ", ".join(sorted(extra)), ", ".join(sorted(STEP_KEYS))))
            typ = st["type"]
            if "minutes" in st:
                m = st["minutes"]
                if isinstance(m, bool) or not isinstance(m, (int, float)) or m <= 0:
                    raise ValueError("%s: minutes must be a positive number, got %r" % (at, m))
                if {"device", "count", "in_flight"} & set(st):
                    raise ValueError("%s: a fixed step (minutes) takes no device, count or in_flight" % at)
                continue
            if typ in FIXED_TYPES:
                raise ValueError("%s: %s needs minutes" % (at, typ))
            if typ not in TYPES:
                raise ValueError("%s: unknown type %r (job types: %s; a fixed step needs minutes)" % (at, typ, ", ".join(TYPES)))
            if "in_flight" in st:
                if "count" in st:
                    raise ValueError("%s: in_flight and count are exclusive (the run's own jobs are the count)" % at)
                ids = st["in_flight"]
                if not isinstance(ids, list) or not ids or not all(isinstance(x, int) and not isinstance(x, bool) for x in ids):
                    raise ValueError("%s: in_flight is a list of integer run ids" % at)
                continue
            devs = st.get("device")
            devs = devs if isinstance(devs, list) else [devs]
            if not devs or any(d not in DEVICES for d in devs):
                raise ValueError("%s: device must be one of %s (or a list of them), got %r" % (at, ", ".join(sorted(DEVICES)), st.get("device")))
            c = st.get("count", 1)
            if isinstance(c, bool) or not isinstance(c, int) or c < 1:
                raise ValueError("%s: count must be an integer >= 1, got %r" % (at, c))


def load_plan(path):
    try:
        with open(path) as fh:
            text = fh.read()
    except OSError as e:
        raise ValueError("cannot read the plan: %s" % e)
    try:
        plan = json.loads(text)
    except ValueError:
        try:
            import yaml
            plan = yaml.safe_load(text)
        except ImportError:
            raise ValueError("%s is not JSON and PyYAML is not installed" % path)
        except Exception as e:
            raise ValueError("%s: invalid YAML: %s" % (path, e))
    if not isinstance(plan, dict) or not isinstance(plan.get("cards"), dict):
        raise ValueError("plan %s: expected a top-level 'cards' mapping" % path)
    validate_plan(plan["cards"])
    return plan["cards"]


def plan_runs(cards):
    return [int(r) for steps in cards.values() for st in steps for r in st.get("in_flight", [])]


# ---------------------------------------------------------------- commands

def history_table(stats, qmed):
    rows = []
    for (typ, dev), s in sorted((k, v) for k, v in stats.items() if k[0] and k[1]):
        rows.append({"type": typ, "device": dev, "n": s["n"], "median_min": round(s["median"], 1), "p80_min": round(s["p80"], 1),
                     "queue_median_min": round(qmed.get(dev, 0), 1)})
    rows.sort(key=lambda r: (-r["n"], r["type"]))
    return rows


def print_history(rows):
    print("%-8s %-13s %4s %9s %9s %12s" % ("type", "device", "n", "median", "p80", "queue med"))
    for r in rows:
        print("%-8s %-13s %4d %9s %9s %12s" % (r["type"], r["device"], r["n"], fmt_min(r["median_min"]), fmt_min(r["p80_min"]),
                                              fmt_min(r["queue_median_min"])))


def print_card(now, name, r):
    unk = "; ".join(r["unknown_steps"])
    if r["bound"] == "unknown":
        head = "unknown (no measured duration for: %s); at least %s counting the rest" % (unk, clock(now, r["likely_min"]))
    elif r["bound"] == "at_least":
        head = "at least %s likely, at least %s late (a running job is overdue)" % (clock(now, r["likely_min"]), clock(now, r["late_min"]))
    else:
        head = "likely %s (%s), late %s (%s)" % (clock(now, r["likely_min"]), fmt_min(r["likely_min"]), clock(now, r["late_min"]), fmt_min(r["late_min"]))
    print("%s: %s; critical path: %s" % (name, head, r["critical"] or "unknown"))
    for s in r["steps"]:
        if s["flag"] == "unknown":
            cols = "likely %8s  late %8s" % ("unknown", "unknown")
        else:
            pre = ">=" if s["flag"] == "overdue" else ""
            cols = "likely %8s  late %8s" % (pre + fmt_min(s["likely"]), pre + fmt_min(s["late"]))
        print("    %-52s %s %s" % (s["step"], cols, "[%s]" % s["note"] if s["note"] else ""))


def run(a):
    now = datetime.now(timezone.utc)
    jobs = load_history(a.days, a.refresh, a.offline)
    stats, qmed = build_stats(jobs)
    if not any(k[0] and k[1] for k in stats):
        raise SystemExit("no samples: no completed DevLab job in the last %d day(s)%s; try --days with a larger N%s" % (
            a.days, " in the cache" if a.offline else "", "" if a.offline else " or check `gh auth status`"))
    if a.cmd == "history":
        rows = history_table(stats, qmed)
        print(json.dumps(rows, indent=1)) if a.json else print_history(rows)
        return 0
    cards = load_plan(a.plan) if a.plan else {}
    pool, flight = Pool(now), None
    if a.offline:
        print("offline: the live pool is not read; in-flight steps are unknown", file=sys.stderr)
    else:
        try:
            pool, flight = live_pool(now, plan_runs(cards))
        except GhError as e:
            print("live pool unavailable (%s); in-flight steps are unknown" % e, file=sys.stderr)
    results = {name: estimate_card(steps, pool, stats, qmed, flight) for name, steps in cards.items()}
    summary = pool.summary() if flight is not None else "Pool: unavailable"
    if a.json:
        print(json.dumps({"now": now.isoformat(), "pool": summary, "cards": {
            n: dict(r, eta_likely=clock(now, r["likely_min"]), eta_late=clock(now, r["late_min"])) for n, r in results.items()}}, indent=1))
        return 0
    print(summary)
    for name, r in results.items():
        print_card(now, name, r)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", nargs="?", choices=["history"])
    ap.add_argument("--plan")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--refresh", action="store_true", help="drop the cache and refetch the window")
    ap.add_argument("--offline", action="store_true", help="use the cache only; no gh calls (in-flight steps become unknown)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        return run(a)
    except GhError as e:
        print("eta.py: %s" % e, file=sys.stderr)
        return 2
    except ValueError as e:
        print("eta.py: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

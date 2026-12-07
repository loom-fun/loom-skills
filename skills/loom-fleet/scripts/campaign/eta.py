#!/usr/bin/env python3
"""ETA estimator for campaign work: every estimate comes from the measured duration of past DevLab jobs, never a guess.

usage: eta.py history [--days N] [--refresh] [--json]            median / p80 run time and queue wait per job type and device
       eta.py --plan FILE [--days N] [--refresh] [--json]       ETA per card of a plan, plus a one-line pool summary
       eta.py [--days N] [--refresh] [--json]                   the pool summary alone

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
with only cancelled runs their time is used as a lower bound; with nothing the step is flagged "no data" and costs 30).
  in-flight job, running : max(stat - elapsed, FLOOR)             FLOOR = 5 min; elapsed = now - started_at
  in-flight job, queued  : queue wait + stat
  a step finishes when its slowest job finishes; steps run back to back, so a card's ETA = now + sum of its steps.
  not-started step       : queue wait + stat (jobs of one step run in parallel)
Queue wait for a step of n jobs on a device with R runners online (ephemeral runners: R = max(online, busy jobs, 1)), B jobs running
there, Q jobs queued ahead, free = max(R - B, 0):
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
NO_DATA_MIN = 30.0
MIN_SAMPLES = 3
ET = ZoneInfo("America/New_York")
TYPES = ("final", "ab", "gates", "ktest", "profile", "kl", "tbg", "fullctx", "other")


# ---------------------------------------------------------------- classifier

def classify(name, workflow="", steps=()):
    """Job type from the matrix job name (token rules), then the workflow, then the step names."""
    toks = set(re.split(r"[^a-z0-9]+", name.lower()))
    low = name.lower()
    if toks & {"tbg", "tb", "terminalbench"} or "terminal-bench" in low:
        return "tbg"
    if any(re.match(r"^(ud)?kl(\d|ref|$)", t) for t in toks):
        return "kl"
    if toks & {"fullctx", "longctx", "ctx"} or "full-ctx" in low or "fullcontext" in low:
        return "fullctx"
    if toks & {"ktest", "kbench"} or "kernel-bench" in low:
        return "ktest"
    if toks & {"profile", "prof", "profiling"}:
        return "profile"
    if toks & {"final", "full"}:
        return "final"
    if toks & {"gates", "gate"}:
        return "gates"
    if toks & {"ab", "wmma", "dd", "round", "exp", "perf"} or any(re.fullmatch(r"(mv|ab|r)\d+", t) for t in toks) \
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
    if "devlab-perf" in wf or "devlab-experiment" in wf:
        return "ab"
    return "other"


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
    with >= MIN_SAMPLES, whatever fewer samples exist ("thin"), cancelled runs as a lower bound, else NO_DATA_MIN ("no data")."""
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
        return s["median"], s["p80"], "lower bound: only cancelled runs (%d)" % s["n"]
    return NO_DATA_MIN, NO_DATA_MIN, "no data"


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
        return max(self.online.get(dev, 0), len(self.running.get(dev, [])), 1)

    def depth(self, dev):
        return len(self.queued.get(dev, []))

    def free(self, dev):
        return max(self.runners(dev) - len(self.running.get(dev, [])), 0)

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


# ---------------------------------------------------------------- estimator

def job_remaining(job, med, p80, wait):
    """(likely, late) minutes until one in-flight job finishes."""
    if job["status"] == "completed":
        return 0.0, 0.0
    if job["status"] == "in_progress":
        el = job["elapsed_min"]
        return max(med - el, FLOOR_MIN), max(p80 - el, FLOOR_MIN)
    return wait + med, wait + p80


def estimate_card(steps, pool, stats, qmed, flight):
    """Walk a card's steps in sequence. flight: run id -> [job dicts of that run]. Returns a result dict."""
    t_med = t_p80 = 0.0
    rows = []
    for st in steps:
        typ = st["type"]
        if "minutes" in st or typ in ("agent", "owner_review", "human"):
            if "minutes" not in st:
                raise ValueError("step %r needs minutes" % (typ,))
            m = float(st["minutes"])
            rows.append({"step": st.get("note") and "%s (%s)" % (typ, st["note"]) or typ, "kind": "fixed",
                         "likely": m, "late": m, "note": ""})
            t_med += m
            t_p80 += m
            continue
        devs = st.get("device")
        devs = devs if isinstance(devs, list) else [devs]   # a list of devices: the same job on each, in parallel
        lk = lt = 0.0
        notes = []
        for d in devs:
            dev = DEVICES.get(d or "")
            if dev is None:
                raise ValueError("step %r needs device strix or r9700" % (typ,))
            med, p80, note = lookup(stats, typ, dev)
            if note:
                notes.append(note)
            if st.get("in_flight"):
                for rid in st["in_flight"]:
                    jobs = flight.get(int(rid))
                    if jobs is None:
                        raise ValueError("run %s not found" % rid)
                    wait = queue_wait(pool, qmed, stats, dev, 1, t_med)
                    for j in jobs:
                        a, b = job_remaining(j, med, p80, wait)
                        lk, lt = max(lk, a), max(lt, b)
            else:
                wait = queue_wait(pool, qmed, stats, dev, int(st.get("count", 1)), t_med)
                lk, lt = max(lk, wait + med), max(lt, wait + p80)
        where = "+".join(SHORT[DEVICES[d]] for d in devs)
        if st.get("in_flight"):
            label = "%s %s in flight (%s)" % (typ, where, ",".join(str(r) for r in st["in_flight"]))
        else:
            label = "%s %s x%d" % (typ, where, int(st.get("count", 1)))
        note = "no data" if "no data" in notes else "; ".join(sorted(set(notes)))
        rows.append({"step": label, "kind": "job", "likely": lk, "late": lt, "note": note})
        t_med += lk
        t_p80 += lt
    crit = max(rows, key=lambda r: r["likely"]) if rows else None
    return {"likely_min": t_med, "late_min": t_p80, "steps": rows, "critical": crit["step"] if crit else None,
            "no_data": [r["step"] for r in rows if r["note"] == "no data"]}


# ---------------------------------------------------------------- formatting

def fmt_min(m):
    m = int(round(m))
    return "%dh%02dm" % (m // 60, m % 60) if m >= 60 else "%dm" % m


def clock(now, minutes):
    t = (now + timedelta(minutes=minutes)).astimezone(ET)
    d = (t.date() - now.astimezone(ET).date()).days
    return t.strftime("%H:%M ET") + (" +%dd" % d if d else "")


# ---------------------------------------------------------------- gh data

def gh(args):
    """`gh api ARGS` stdout; a 5xx or a rate hiccup is retried three times."""
    for attempt in range(3):
        r = subprocess.run(["gh", "api"] + args, capture_output=True, text=True)
        if not r.returncode:
            return r.stdout
        if "HTTP 5" not in r.stderr:
            break
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("gh api %s failed: %s" % (" ".join(args), r.stderr.strip()))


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


def load_history(days, refresh):
    """Completed-run jobs of the last `days` days, incrementally cached. Returns a list of job records."""
    cache = {"runs": {}}
    if not refresh and os.path.exists(CACHE):
        with open(CACHE) as fh:
            cache = json.load(fh)
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    since = cutoff.strftime("%Y-%m-%d")
    runs = gh_lines(["repos/%s/actions/runs?per_page=100&status=completed&created=>=%s" % (REPO, since)],
                    ".workflow_runs[]|{id,path,created_at}")
    todo = [r for r in runs if DEVLAB_WORKFLOWS.search(r["path"]) and str(r["id"]) not in cache["runs"]]

    def fetch(r):
        try:
            return r, run_jobs(r)
        except RuntimeError as e:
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
    with open(CACHE, "w") as fh:
        json.dump(cache, fh)
    print("history: %d runs cached, %d fetched" % (len(cache["runs"]), fresh), file=sys.stderr)
    return [j for v in cache["runs"].values() for j in v["jobs"]]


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
                jobs.append({"status": "in_progress", "device": dev, "elapsed_min": el})
                running.setdefault(dev, []).append({"name": j["name"], "type": classify(j["name"], run["path"]), "elapsed_min": el})
            elif j["status"] in ("queued", "waiting", "pending"):
                w = (now - parse_ts(j["created_at"])).total_seconds() / 60
                jobs.append({"status": "queued", "device": dev, "elapsed_min": 0.0})
                queued.setdefault(dev, []).append({"name": j["name"], "type": classify(j["name"], run["path"]), "wait_min": w})
            elif j["status"] == "completed":
                jobs.append({"status": "completed", "device": dev, "elapsed_min": 0.0})
        flight[rid] = jobs
    return Pool(now, online, busy, queued, running), flight


def _runners():
    return json.loads(gh(["repos/%s/actions/runners?per_page=100" % REPO]))["runners"]


# ---------------------------------------------------------------- plan

def load_plan(path):
    with open(path) as fh:
        text = fh.read()
    try:
        plan = json.loads(text)
    except ValueError:
        import yaml
        plan = yaml.safe_load(text)
    if not isinstance(plan, dict) or not isinstance(plan.get("cards"), dict):
        raise SystemExit("plan %s: expected a top-level 'cards' mapping" % path)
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", nargs="?", choices=["history"])
    ap.add_argument("--plan")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--refresh", action="store_true", help="drop the cache and refetch the window")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    now = datetime.now(timezone.utc)
    jobs = load_history(a.days, a.refresh)
    stats, qmed = build_stats(jobs)
    if a.cmd == "history":
        rows = history_table(stats, qmed)
        print(json.dumps(rows, indent=1)) if a.json else print_history(rows)
        return 0
    cards = load_plan(a.plan) if a.plan else {}
    pool, flight = live_pool(now, plan_runs(cards))
    results = {name: estimate_card(steps, pool, stats, qmed, flight) for name, steps in cards.items()}
    if a.json:
        print(json.dumps({"now": now.isoformat(), "pool": pool.summary(), "cards": {
            n: dict(r, eta_likely=clock(now, r["likely_min"]), eta_late=clock(now, r["late_min"])) for n, r in results.items()}}, indent=1))
        return 0
    print(pool.summary())
    for name, r in results.items():
        print("%s: likely %s (%s), late %s (%s); critical path: %s" % (
            name, clock(now, r["likely_min"]), fmt_min(r["likely_min"]), clock(now, r["late_min"]), fmt_min(r["late_min"]), r["critical"]))
        for s in r["steps"]:
            print("    %-52s likely %6s  late %6s %s" % (s["step"], fmt_min(s["likely"]), fmt_min(s["late"]), "[%s]" % s["note"] if s["note"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

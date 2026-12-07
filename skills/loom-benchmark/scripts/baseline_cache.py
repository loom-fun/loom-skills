#!/usr/bin/env python3
"""The committed baseline perf cache: llama.cpp and Gufo rows are recorded once and reused by every job (owner ruling, 2026-12-06).

A baseline engine's numbers do not depend on the Loom build, so a job that measures Loom never re-measures them. One entry holds the rows
(the step's perf / 4-stream file lines) of one key:

  engine     llama.cpp-rocm | llama.cpp-vulkan | gufo
  build      the exact engine build: llama.cpp release tag, or the Gufo container image digest
  model      the GGUF: every .gguf of the card's model.json.lock with its sha256 (llama.cpp); HF repo@revision/file (Gufo)
  device     the runner's device class (devlab_perf.sh RUNNER: strix, r9700, ...)
  workload   the step (llama@rocm.np1:3:long, gufoperf:1, gufoc4 ...), a perf.py step with its prompt set (";prompts=p4", prompt_set.PERF_PROMPT_SET; a slow model's job adds ";prompts_2k=N"),
             with the thinking mode and the server arguments (config)
  sampling   greedy, or the sampling setting's name

and its provenance: run id, runner, date, number of repeats (sessions). A different build, GGUF, device, workload or sampling is another key
(a miss: nothing stale is served). Store: .github/devlab/baseline_cache/<engine>/<key hash>.json.

  get   KEY... --into OUT        hit: writes the rows into OUT (once per job) and records the hit in OUT/baseline_cache_hits.json, exit 0; miss: prints a MISS line, exit 1;
                                 an empty or corrupt entry: exit 3 (the step is an ERROR); an unidentified key: exit 2
  put   KEY... --out OUT --file NAME --rows FILE   miss: adds the rows (a step's new lines) to OUT/baseline_cache_new/ (the job's artifact: commit it)
  lock-model CARD_DIR            the card's GGUFs with their sha256 (model.json.lock): the llama.cpp key's model
  merge DIR...                   adds the entries of artifact dirs (OUT/baseline_cache_new) to the store; a refreshed key replaces its entry
  KEY = --engine E --build B --model M --device D --workload W [--config C] [--sampling S]
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
STORE = os.path.join(ROOT, ".github", "devlab", "baseline_cache")
FIELDS = ("engine", "build", "model", "device", "workload", "config", "sampling")
HITS, NEW = "baseline_cache_hits.json", "baseline_cache_new"
EXIT_CORRUPT = 3   # get: a stored entry is empty or corrupt (a miss is 1, an uncacheable key 2)


def make_key(engine, build, model, device, workload, config="", sampling="greedy"):
    key = dict(engine=engine, build=build, model=model, device=device, workload=workload, config=config or "", sampling=sampling or "greedy")
    for k, v in key.items():
        if k != "config" and (not v or v == "-"):
            raise ValueError(f"baseline cache key: {k} is empty (an unidentified engine build or GGUF is never cached)")
    return key


def key_id(key):
    return hashlib.sha256(json.dumps({f: key[f] for f in FIELDS}, sort_keys=True).encode()).hexdigest()[:20]


def entry_path(key, store=STORE):
    return os.path.join(store, key["engine"], key_id(key) + ".json")


def _load(p):
    with open(p) as f:
        return json.load(f)


def repeats(rows):
    """Sessions in a rows dict: its session_end lines (a 4-stream file ends each session the same way)."""
    return sum(t.count('"session_end"') for t in rows.values())


class CorruptEntry(Exception):
    """A stored entry that cannot stand for its key (unreadable, no rows, no repeats, a row file missing): a hard failure, never a miss."""


def _row_prefix(workload):
    """The file-name prefix of the rows a workload's step writes (perf.py rows or c4_steady.py rows)."""
    return "c4_" if workload.startswith(("llamac4", "gufoc4")) else "perf_"


def validate(e, path="entry"):
    try:
        rows, pv, key = e["rows"], e["provenance"], e["key"]
        problems = []
        if not isinstance(rows, dict) or not rows or not all(isinstance(v, str) and v.strip() for v in rows.values()):
            problems.append("no rows (an empty row file)")
        elif not any(os.path.basename(n).startswith(_row_prefix(key["workload"])) for n in rows):
            problems.append(f"no {_row_prefix(key['workload'])}* row file for workload {key['workload']}")
        if not (isinstance(pv.get("repeats"), int) and pv["repeats"] > 0) or pv["repeats"] != repeats(rows if isinstance(rows, dict) else {}):
            problems.append(f"repeats {pv.get('repeats')!r} (must be > 0 and the rows' sessions)")
        if not (pv.get("run_id") and pv.get("runner") and pv.get("date")):
            problems.append("provenance incomplete")
    except (KeyError, TypeError, AttributeError) as x:
        problems = [f"malformed ({x!r})"]
    if problems:
        raise CorruptEntry(f"{path}: {'; '.join(problems)}")


def lookup(key, store=STORE):
    """The entry of KEY, None on a plain miss; CorruptEntry when a stored entry exists but cannot be used (never served, never silently re-measured)."""
    p = entry_path(key, store)
    if not os.path.exists(p):
        return None
    try:
        e = _load(p)
    except (ValueError, OSError) as x:
        raise CorruptEntry(f"{p}: unreadable ({x})")
    validate(e, p)
    return e if {f: e["key"].get(f) for f in FIELDS} == {f: key[f] for f in FIELDS} else None   # the hash names the file; the key is compared whole


def _hits(out):
    p = os.path.join(out, HITS)
    return _load(p) if os.path.exists(p) else []


def get(key, out, store=STORE):
    """Restores a hit's rows into OUT: once per job (a step listed several times reuses what the first hit wrote). True on a hit."""
    e = lookup(key, store)
    if e is None:
        return False
    hits = _hits(out)
    if not any(h["id"] == key_id(key) for h in hits):
        for name, text in e["rows"].items():
            p = os.path.join(out, name)
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            with open(p, "a") as f:
                f.write(text)
        pv = e["provenance"]
        hits.append(dict(id=key_id(key), key=e["key"], run_id=pv["run_id"], runner=pv["runner"], date=pv["date"], repeats=pv["repeats"],
                         files=sorted(e["rows"])))
        with open(os.path.join(out, HITS), "w") as f:
            json.dump(hits, f, indent=1)
    return True


def put(key, out, name, rows_text, run_id, runner, date=None, replace=False):
    """Adds a step's new rows (file NAME) to this job's pending entry of KEY; the steps of one key accumulate (a step listed three times is three sessions)."""
    p = entry_path(key, os.path.join(out, NEW))
    e = _load(p) if os.path.exists(p) else dict(key=key, provenance={}, rows={})
    e["rows"][name] = rows_text if replace else e["rows"].get(name, "") + rows_text
    e["provenance"] = dict(run_id=str(run_id), runner=runner, date=date or datetime.date.today().isoformat(), repeats=repeats(e["rows"]))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(e, f, indent=1, sort_keys=True)
    return p


def merge(dirs, store=STORE):
    n = 0
    for d in dirs:
        d = d if os.path.basename(d.rstrip("/")) == NEW or not os.path.isdir(os.path.join(d, NEW)) else os.path.join(d, NEW)
        for dp, _, fs in os.walk(d):
            for f in fs:
                if f.endswith(".json"):
                    e = _load(os.path.join(dp, f))
                    p = entry_path(e["key"], store)
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    with open(p, "w") as g:
                        json.dump(e, g, indent=1, sort_keys=True)
                    n += 1
    return n


def lock_model(card_dir):
    """The GGUFs of a card as one key string: every .gguf file of its model.json.lock as NAME:SHA256 (sorted); '' when the lock names none."""
    p = os.path.join(card_dir, "model.json.lock")
    if not os.path.exists(p):
        return ""
    fs = _load(p).get("files") or []
    return ",".join(sorted(f"{os.path.basename(f['origin'])}:{f['sha256']}" for f in fs if f["origin"].endswith(".gguf") and f.get("sha256")))


def _keyargs(s):
    for f in FIELDS:
        s.add_argument("--" + f, default="" if f in ("config",) else ("greedy" if f == "sampling" else None), required=f not in ("config", "sampling"))
    s.add_argument("--store", default=STORE)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("get"); _keyargs(g); g.add_argument("--into", required=True)
    p = sub.add_parser("put"); _keyargs(p)
    p.add_argument("--replace", action="store_true"); p.add_argument("--out", required=True); p.add_argument("--file", required=True); p.add_argument("--rows", required=True)
    p.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local")); p.add_argument("--runner", default=os.environ.get("RUNNER_NAME", "local"))
    sub.add_parser("lock-model").add_argument("card_dir")
    m = sub.add_parser("merge"); m.add_argument("dir", nargs="+"); m.add_argument("--store", default=STORE)
    a = ap.parse_args(argv)
    if a.cmd == "lock-model":
        print(lock_model(a.card_dir))
        return 0
    if a.cmd == "merge":
        print(f"{merge(a.dir, a.store)} entries merged into {a.store}")
        return 0
    try:
        key = make_key(*(getattr(a, f) for f in FIELDS))
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2   # not cacheable: the caller measures and records nothing
    if a.cmd == "get":
        try:
            if not get(key, a.into, a.store):
                print(f"baseline cache MISS: {a.engine} {a.workload} ({a.sampling}, {a.device}, build {a.build}): measuring")
                return 1
        except CorruptEntry as x:
            print(f"baseline cache ERROR: {x}", file=sys.stderr)
            return EXIT_CORRUPT
        h = lookup(key, a.store)["provenance"]
        print(f"baseline cache hit: {a.engine} {a.workload} ({h['repeats']} sessions) measured in run {h['run_id']} on {h['runner']}, {h['date']}")
        return 0
    with open(a.rows) as f:
        txt = f.read()
    if txt:
        put(key, a.out, a.file, txt, a.run_id, a.runner, replace=a.replace)
    return 0


if __name__ == "__main__":
    sys.exit(main())

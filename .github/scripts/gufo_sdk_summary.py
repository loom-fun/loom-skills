#!/usr/bin/env python3
"""Markdown table of devlab_gufo_sdk.sh results (one or more results.jsonl): per model and device, base vs cand.

usage: gufo_sdk_summary.py RESULTS.jsonl [...]"""
import json
import sys

rows = [json.loads(line) for p in sys.argv[1:] for line in open(p) if line.strip()]
cache = [r for r in rows if r["variant"] == "cand-cachedisk"]
rows = [r for r in rows if r["variant"] != "cand-cachedisk"]
by = {}
for r in rows:
    by.setdefault((r["device"], r["model"]), {})[r["variant"]] = r


def tps(r, k):
    try:
        return r["bench"][k]["tok_s"]
    except (KeyError, TypeError):
        return None


def cell(b, c, k):
    x, y = tps(b, k), tps(c, k)
    if y is None:
        return "-"
    return f"{y:.1f}" + (f" ({100 * (y / x - 1):+.0f} %)" if x else "")


print("| device | model | serve args | base | cand | base conformance | cand conformance | decode tok/s (vs base) | prefill tok/s | 4 streams tok/s | same greedy text | penalties+logits probe |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")


def conf(r):
    c = r.get("conformance")
    return "-" if not c else f"{c['pass']}/{sum(c.values())}" + (f" ({', '.join(r['conformance_bad'][:3])})" if r.get("conformance_bad") else "")


def probe(r):
    p = r.get("probe")
    return "-" if not p else ("BUG (penalties dropped)" if p["bug"] else "ok" if p["fixed"] else "unclear") + ("" if p["logits_exported"] else ", no logits")


for (dev, m), v in sorted(by.items()):
    b, c = v.get("base", {}), v.get("cand", {})
    args = c.get("args") or b.get("args") or ""
    if c.get("status_note"):
        args += f" (cand: {c['status_note']})"
    bt, ct = (b.get("bench") or {}).get("correctness"), (c.get("bench") or {}).get("correctness")
    same = "-" if not (bt and ct) else f"{sum(x == y for x, y in zip(bt, ct))}/{len(ct)}"
    print(f"| {dev} | {m.split('/')[-1]} | {args} | {b.get('status', '-')} {b.get('rev', '')} | {c.get('status', '-')} {c.get('rev', '')} | {conf(b)} | {conf(c)} | "
          f"{cell(b, c, 'decode')} | {cell(b, c, 'prefill')} | {cell(b, c, 'c4')} | {same} | base {probe(b)}; cand {probe(c)} |")

if cache:
    print("\n| device | model | --cache-disk restart | same text | first request s | after restart s |\n|---|---|---|---|---|---|")
    for r in sorted(cache, key=lambda r: (r["device"], r["model"])):
        print(f"| {r['device']} | {r['model'].split('/')[-1]} | {r['status']} | {r.get('same_text', '-')} | {r.get('first_s', '-')} | {r.get('restart_s', '-')} |")

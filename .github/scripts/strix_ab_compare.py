#!/usr/bin/env python3
"""Compare the two packages of a Strix A/B job (strix_ab_jobs.py): new (staging) / old (fun) per card metric.

usage: strix_ab_compare.py JOB_OUT_DIR [--band X] [--fun-info loom-fun info.json] [--json out.json]

Per metric (card_lib.METRIC_KEYS) and per drafted metric's acceptance, decided on the MEDIAN of the serve sessions per side, a
session's value being the median of its samples (user rule, 2026-11-14 10:38): old, new, new/old, PASS inside +-band of that row, else OUT (a re-run decides). The band is per row
(skills/loom-kb/method/methodology.json: prefill_8k..32k 2 %, prefill_1k/2k 3 %, decode and decode_32k 3 %, decode_2k and streams4 4 %);
--band X forces one flat band for every row. The result's "band" is the widest band applied (what "within +-band" on a card states), "bands" the per-row ones. Plus: greedy text (text_fun.json vs
text_staging.json, per prompt), func / ktest / gates of the staging package (summary.json), and new vs the published loom-fun card value.
Runner guard: an old-side decode/prefill row > 10 % off the card value (needs --fun-info) = degraded runner, verdict rerun.
Exit 0 always; the verdict is in the JSON ("verdict": pass | rerun | gate_fail; with --prev FIRST.json: pass | out_of_margin | gate_fail).
A missing metric (a step failed) counts as out of band: re-run.
"""
import argparse
import json
import os
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card"))
import card_lib  # noqa: E402
from card_lib import registry  # noqa: E402
from prompt_set import is_current, row_set  # noqa: E402 (card_lib puts skills/loom-benchmark/scripts on the path)
from make_info import c4_drafted, gate_finding, loom_sessions, read_rows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--band", type=float, default=None, help="one flat band for every row (default: the per-row bands of methodology.json)")
ap.add_argument("--fun-info", help="the published loom-fun info.json (card values)")
ap.add_argument("--gpu", default="strix-halo", help="the GPU whose card values --fun-info is read for (R9700: the staging card)")
ap.add_argument("--json")
ap.add_argument("--prev", help="the first run's --json (this run is the confirming re-run): verdict out_of_margin when a metric is "
                "outside the band in both runs in the same direction, else pass")
ap.add_argument("--gates-from", help="a gates-only job dir of the same package (func / ktest / gates) whose results replace the A/B job's: "
                "for a run whose kernel-test step failed on a tooling fault and only that step was re-run (the verdict names it: gates_from)")
a = ap.parse_args()
o = a.out
bands = {}   # row -> the band its verdict used


def band_of(row):
    bands[row] = a.band if a.band is not None else registry.band(row)
    return bands[row]



def side(v, nd):
    """{metric: [per-session median]} and {metric: [per-session median acceptance]} of one package (user rule 2026-11-14 10:38:
    each metric is decided on the median of the sessions; a session's value is the median of its samples). The same function
    builds the cards' values (make_info.py perf)."""
    p, c4 = os.path.join(o, f"perf_{v}.jsonl"), os.path.join(o, f"c4_{v}.txt")   # 4 streams as shipped (methodology rule 4)
    if not os.path.exists(c4):   # a job written before the rule: the undrafted variant's run
        c4 = os.path.join(o, f"c4_{nd}.txt")
    out, _, acc = loom_sessions(read_rows(p) if os.path.exists(p) else [], c4 if os.path.exists(c4) else None)
    return out, acc


old, oacc = side("fun", "funnd")
new, nacc = side("staging", "stagingnd")
card = {}
if a.fun_info:
    info = card_lib.load_info(a.fun_info)
    card = {k: m.get("loom") for k, (m, _) in card_lib.card_metrics(card_lib.gpu_view(info, a.gpu)).items()}
    # a decode row of another perf.py prompt set decoded other texts (prompt_set.py): no like-for-like card value (a drafted 2k / 32k row
    # differs with its text, and sample_lib.degraded_rows would read that as a degraded runner)
    # the label this job's rows logged (prompt_set.row_label: a slow model's "p4-2k2"): the card value pairs only with that label
    job_sets = {row_set(r) for v in ("staging", "fun") if os.path.exists(f := os.path.join(o, f"perf_{v}.jsonl"))
                for r in read_rows(f) if "session_end" not in r}
    # several: no card value pairs; none (the job measured no decode row): a card value of the current set stands
    keep = (lambda own: own in job_sets) if len(job_sets) == 1 else (lambda own: False) if job_sets else is_current
    for k, (own, _) in card_lib.row_prompt_sets(card_lib.gpu_view(info, a.gpu)).items():
        if not keep(own):
            card.pop(k, None)
    s4 = (card_lib.card_metrics(card_lib.gpu_view(info, a.gpu)).get("streams4") or ({}, None))[0]
    nc4 = os.path.join(o, "c4_staging.txt")
    if card.get("streams4") and s4.get("loom_load") != "preset" and os.path.exists(nc4) and c4_drafted(nc4):
        card.pop("streams4")   # the card's row is an undrafted load, the new one drafted (methodology rule 4): no like-for-like card value

metrics = {}
for k in card_lib.METRIC_KEYS:
    if k == "spec_acceptance":
        continue
    med = lambda x: round(statistics.median(x), 1) if x else None
    ov, nv = med(old.get(k)), med(new.get(k))
    if ov is None and nv is None and not card.get(k):   # a row the card has stays (a Loom-only job has no old side: "card value, not measured")
        continue
    r = round(nv / ov, 4) if ov and nv else None
    st = "PASS" if r is not None and abs(r - 1) <= band_of(k) else ("MISSING" if r is None else "OUT")
    e = {"old": ov, "new": nv, "ratio": r, "status": st, "old_sessions": old.get(k), "new_sessions": new.get(k)}
    if card.get(k):
        e["card"] = card[k]
        e["new_vs_card"] = round(nv / card[k], 4) if nv else None
        e["old_vs_card"] = round(ov / card[k], 4) if ov else None
    metrics[k] = e
acc = {}
for k in sorted(set(oacc) | set(nacc)):
    ov = round(statistics.median(oacc[k]), 4) if oacc.get(k) else None
    nv = round(statistics.median(nacc[k]), 4) if nacc.get(k) else None
    r = round(nv / ov, 4) if ov and nv else None
    acc[k] = {"old": ov, "new": nv, "ratio": r,
              "status": "PASS" if (r is not None and abs(r - 1) <= band_of("spec_acceptance")) or (ov == 0 and nv == 0) else ("MISSING" if r is None else "OUT")}

# greedy text: the Loom texts of both packages, prompt by prompt
text = {"status": "MISSING"}
tf, ts = os.path.join(o, "text_fun.json"), os.path.join(o, "text_staging.json")
if os.path.exists(tf) and os.path.exists(ts):
    A, B = json.load(open(tf)), json.load(open(ts))
    ta, tb = A.get("texts") or [], B.get("texts") or []
    same = [x == y for x, y in zip(ta, tb)]
    def lead(x, y):
        x, y = json.dumps(x), json.dumps(y)
        n = 0
        while n < min(len(x), len(y)) and x[n] == y[n]:
            n += 1
        return n
    text = {"status": "MATCH" if same and all(same) and len(ta) == len(tb) else "DIFF", "prompts": len(ta),
            "identical": sum(same), "common_prefix_chars": [lead(x, y) for x, y in zip(ta, tb)]}

summ = json.load(open(os.path.join(o, "summary.json")))["results"] if os.path.exists(os.path.join(o, "summary.json")) else {}
gsumm = json.load(open(os.path.join(a.gates_from, "summary.json")))["results"] if a.gates_from else summ
gates = {k: v for k, v in gsumm.items() if k.split(":")[0] in ("func", "ktest", "gates")}
def gate_ok(k, v):
    t = k.split(":")[0]
    if t == "func":
        return v.strip().lower().startswith("pass")
    if t == "ktest":
        return v.startswith("PASS") or v.startswith("SKIP")
    return v.startswith("GATES PASS")
gate_status = {k: ("PASS" if gate_ok(k, v) else "FAIL") for k, v in gates.items()}

# runner-health guard (methodology rule 13): the OLD side of a decode/prefill row more than 10 % off the published card value = a degraded
# runner; both sides are unreliable, so the verdict is a rerun (never a pass, never a regression)
guard = registry.methodology().get("runner_guard", {}).get("max_old_vs_card", 0.10)
degraded = {k: e["old_vs_card"] for k, e in metrics.items() if k != "streams4" and e.get("old_vs_card") and abs(e["old_vs_card"] - 1) > guard}
outs = [k for k, e in metrics.items() if e["status"] != "PASS"] + [f"acceptance:{k}" for k, e in acc.items() if e["status"] != "PASS"]
fails = [k for k, s in gate_status.items() if s != "PASS"]
worst = min(((abs(e["ratio"] - 1), k, e["ratio"]) for k, e in metrics.items() if e["ratio"]), default=None, key=lambda x: -x[0])
res = {"job": summ and json.load(open(os.path.join(o, "summary.json")))["job"], "runner": open(os.path.join(o, "runner.txt")).read().strip() if os.path.exists(os.path.join(o, "runner.txt")) else None,
       "band": max(bands.values(), default=a.band if a.band is not None else registry.methodology()["default_band"]), "bands": bands, "metrics": metrics, "acceptance": acc, "text": text, "gates": gates, "gate_status": gate_status,
       "out_of_band": outs, "gate_failures": fails, "degraded_runner": degraded, "runner_guard": guard, "gates_from": (json.load(open(os.path.join(a.gates_from, "summary.json")))["job"] if a.gates_from else None),
       "worst_metric": worst[1] if worst else None, "worst_ratio": worst[2] if worst else None,
       # acceptance rows are informational (techlead 17:02, methodology): reported in out_of_band, never a reason to re-run
       "verdict": "gate_fail" if fails else ("rerun" if degraded else "rerun" if any(not k.startswith("acceptance:") for k in outs) else "pass")}
findings = [f for f in (gate_finding(os.path.join(o, f"c4_{v}.txt"), os.path.join(o, f"c4_{v}nd.txt"), band_of("streams4")) for v in ("staging",)) if f]
if findings:   # reported, never a verdict (methodology rule 4: the preset's gate is what has to be right)
    res["findings"] = findings
if a.prev:   # the stop rule: re-run once; still outside the band in the same direction = OUT OF MARGIN
    p = json.load(open(a.prev))
    def sides(x):
        out = {}
        for k, e in x["metrics"].items():
            if e["status"] == "OUT":
                out[k] = 1 if e["ratio"] > 1 else -1
        for k, e in x["acceptance"].items():
            if e["status"] == "OUT":
                out[f"acceptance:{k}"] = 1 if e["ratio"] > 1 else -1
        return out
    sp, sn = sides(p), sides(res)
    res["first_run"] = {"job": p["job"], "runner": p["runner"], "out_of_band": p["out_of_band"]}
    res["out_of_margin"] = sorted(k for k in sn if sp.get(k) == sn[k])
    res["verdict"] = "gate_fail" if fails else ("rerun" if degraded else "out_of_margin" if any(not k.startswith("acceptance:") for k in res["out_of_margin"]) else "pass")
if a.json:
    json.dump(res, open(a.json, "w"), indent=1)
print(f"{res['job']} on {res['runner']}: verdict {res['verdict']}  worst {res['worst_metric']} {res['worst_ratio']}")
if degraded:
    print(f"DEGRADED RUNNER: old side vs published card {', '.join(f'{k} {v}' for k, v in degraded.items())} (> {guard:.0%} off): rerun, no regression or promotion verdict from this run")
print(f"{'metric':14} {'old':>9} {'new':>9} {'new/old':>8} {'status':7} {'card':>9} {'new/card':>8}")
for k, e in metrics.items():
    print(f"{k:14} {e['old'] or '-':>9} {e['new'] or '-':>9} {e['ratio'] or '-':>8} {e['status']:7} {e.get('card') or '-':>9} {e.get('new_vs_card') or '-':>8}")
for k, e in acc.items():
    print(f"{'acc ' + k:14} {e['old']!s:>9} {e['new']!s:>9} {e['ratio'] or '-':>8} {e['status']}")
print("text:", text)
for f in res.get("findings") or []:
    print("FINDING:", f)
for k, v in gates.items():
    print(f"{gate_status[k]:5} {k}: {v[:160]}")

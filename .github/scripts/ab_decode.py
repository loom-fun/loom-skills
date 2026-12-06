"""Interleaved A/B of short-prompt decode on one loom-serve that serves several packages (one model id each):
perf.py's decode request (300-token essay from a one-sentence prompt, greedy, the template's default thinking
unless --think), ROUNDS rounds in alternating order. Per run: decode tok/s (perf.py's formula), streamed events
(= epochs), tokens per event, ms per event, the draft counters' change in /metrics (proposed / accepted) and a
hash of the text, so every variant can be checked to decode the same output.
--sampling NAME,NAME,...: the same rounds once per sampling setting (seed 7), e.g. t0 (greedy), t0.7 (temperature 0.7),
t0.7_p0.95 (top_p), t0.7_k20 (top_k), t0.7_m0.05 (min_p), t0.7_pp1.5 / _fp1 / _rp1.1 (presence / frequency / repeat penalty);
a seeded setting decodes the same text on every variant whose sampler is unchanged.

usage: python ab_decode.py URL MODEL [MODEL...] [--rounds 3] [--think on|off] [--sampling t0,t0.7] [--log ab.jsonl]
"""
import argparse
import hashlib
import json
import os
import statistics as st
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "skills", "loom-benchmark", "scripts"))
from bench_common import stream  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("models", nargs="+")
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--think", choices=["on", "off"])
ap.add_argument("--max-tokens", type=int, default=300)
ap.add_argument("--sampling", default="")
ap.add_argument("--log")
a = ap.parse_args()
FIELDS = {"t": "temperature", "p": "top_p", "k": "top_k", "m": "min_p", "pp": "presence_penalty", "fp": "frequency_penalty",
          "rp": "repeat_penalty"}


def sampling(name):
    """t0.7_k20 -> {"temperature": 0.7, "top_k": 20, "seed": 7}."""
    out = {}
    for part in name.split("_"):
        key = part.rstrip("0123456789.-")
        out[FIELDS[key]] = (int if key == "k" else float)(part[len(key):])
    if out.get("temperature", 0) > 0:
        out["seed"] = 7
    return out
VARY = os.environ.get("AB_VARY_SEED") == "1"   # seeded settings: round r uses seed 7 + r (both variants), for a tokens/step mean over trajectories
P = "Write a detailed 300-word essay about the history of the printing press."


def counters():
    try:
        text = urllib.request.urlopen(a.url + "/metrics", timeout=30).read().decode()
    except Exception:
        return {}
    v = {}
    for line in text.splitlines():
        for k in ("draft_proposed_tokens", "draft_accepted_inputs"):
            if f'field="{k}"' in line:
                v[k] = v.get(k, 0.0) + float(line.split()[-1])
    return v


def one(m, samp=None):
    ev = []
    ex = dict({"chat_template_kwargs": {"enable_thinking": a.think == "on"}} if a.think else {}, **(samp or {})) or None
    c0 = counters()
    s = stream(a.url, m, [{"role": "user", "content": P}], a.max_tokens, extra=ex, on_token=ev.append)
    c1 = counters()
    n, e = s["tokens"], len(ev)
    d = {k: c1.get(k, 0) - c0.get(k, 0) for k in c1}
    return dict(tps=s["decode_tps"], ev=e, tpe=(n - 1) / max(1, e - 1), ms=(ev[-1] - ev[0]) * 1000 / max(1, e - 1), n=n,
                proposed=d.get("draft_proposed_tokens"), accepted=d.get("draft_accepted_inputs"),
                h=hashlib.sha1(s["text"].encode()).hexdigest()[:8])


for m in a.models:   # warm-up: weights load lazily on the first request
    stream(a.url, m, [{"role": "user", "content": "Say hi."}], 8)
for name in a.sampling.split(",") if a.sampling else [""]:
    samp = sampling(name) if name else None
    tag = f" [{name}]" if name else ""
    res = {m: [] for m in a.models}
    for r in range(a.rounds):
        for m in (a.models if r % 2 == 0 else a.models[::-1]):
            x = one(m, dict(samp, seed=7 + r) if VARY and samp and "seed" in samp else samp)
            res[m].append(x)
            print(f"r{r} {m}{tag}: {x['tps']:.1f} tok/s  {x['ev']} ev  {x['tpe']:.2f} tok/ev  {x['ms']:.2f} ms/ev  n={x['n']} "
                  f"proposed={x['proposed']} accepted={x['accepted']} h={x['h']}", flush=True)
    base = None
    for m in a.models:
        t = st.mean(x["tps"] for x in res[m])
        ms = st.median(x["ms"] for x in res[m])
        p = st.median(x["tpe"] for x in res[m])
        base = base or t
        hs = sorted({x["h"] for x in res[m]})
        print(f"SUMMARY {m}{tag}: {t:.1f} tok/s ({t / base:.3f}x)  {ms:.2f} ms/ev  {p:.2f} tok/ev  text {','.join(hs)}", flush=True)
        if a.log:
            with open(a.log, "a") as f:
                f.write(json.dumps({"model": m, "think": a.think, "sampling": name or None, "tps": t, "ms": ms, "tpe": p, "texts": hs,
                                    "raw": res[m]}) + "\n")

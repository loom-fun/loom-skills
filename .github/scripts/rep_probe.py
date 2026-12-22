"""Repeated greedy requests on a running loom-serve: which request path (cached tokens, previous request) gives which text.

run URL --model ID[,ID2] --tag T --log F.jsonl [--reps 8] [--think off] [--max-tokens 300] [--plans rep,pair,mid,long,abba]
  rep:  the essay prompt 2 x reps times in a row          pair: (a new filler prompt, essay, essay) x reps
  mid / long: pair with a ~300 / ~1500-token prompt       abba: two models, ab_decode.py's order
gap PKG LLAMA_URL F.jsonl [--think off]
  per prompt: every distinct text's first divergence from the first text, with llama.cpp's top-5 there.
"""
import argparse
import collections
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "skills", "loom-benchmark", "scripts"))
ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
r = sub.add_parser("run")
r.add_argument("url"); r.add_argument("--model", required=True); r.add_argument("--tag", required=True); r.add_argument("--log", required=True)
r.add_argument("--reps", type=int, default=8); r.add_argument("--think", default="off"); r.add_argument("--max-tokens", type=int, default=300)
r.add_argument("--plans", default="rep,pair,mid,long")
g = sub.add_parser("gap")
g.add_argument("pkg"); g.add_argument("url"); g.add_argument("log"); g.add_argument("--think", default="off")
a = ap.parse_args()
from bench_common import doc, server_draft_counters, stream  # noqa: E402

D = doc(4000)
PROMPTS = {"essay": "Write a detailed 300-word essay about the history of the printing press.",
           "mid": "Summarize this text in detail.\n\n" + D[1000:2200],
           "long": "Summarize this text in detail.\n\n" + D[3000:9000]}
think = {"chat_template_kwargs": {"enable_thinking": a.think == "on"}}


def run():
    models = a.model.split(",")
    recs, prev = [], None
    for m in models:
        stream(a.url, m, [{"role": "user", "content": "Say hi."}], 8)

    def send(plan, m, name, text, n, i):
        nonlocal prev
        c0 = server_draft_counters(a.url, m)
        s = stream(a.url, m, [{"role": "user", "content": text}], n, extra=think)
        c1 = server_draft_counters(a.url, m)
        rec = {"tag": a.tag, "plan": plan, "i": i, "model": m, "prompt": name, "repeat": prev == (m, name), "cached": s.get("cached_tokens"),
               "prompt_tokens": s["prompt_tokens"], "tokens": s["tokens"], "tps": s["decode_tps"], "finish": s["finish"],
               "proposed": c1.get("draft_proposed_tokens", 0) - c0.get("draft_proposed_tokens", 0),
               "accepted": c1.get("draft_accepted_inputs", 0) - c0.get("draft_accepted_inputs", 0),
               "h": hashlib.sha1(s["text"].encode()).hexdigest()[:8], "text": s["text"], "error": s.get("error")}
        prev = (m, name)
        recs.append(rec)
        with open(a.log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if not name.startswith("filler"):
            print(f"{a.tag} {plan} {i} {m[-12:]} {name}: repeat={rec['repeat']} cached={rec['cached']}/{rec['prompt_tokens']} h={rec['h']} n={rec['tokens']} "
                  f"prop={rec['proposed']:.0f} acc={rec['accepted']:.0f} {rec['error'] or ''}", flush=True)

    k = 0
    for plan in a.plans.split(","):
        if plan == "rep":
            for i in range(2 * a.reps):
                send(plan, models[0], "essay", PROMPTS["essay"], a.max_tokens, i)
        elif plan == "abba":
            for i in range(a.reps):
                for m in (models if i % 2 == 0 else models[::-1]):
                    send(plan, m, "essay", PROMPTS["essay"], a.max_tokens, i)
        else:
            name = "essay" if plan == "pair" else plan
            for i in range(a.reps):
                k += 1
                send(plan, models[0], f"filler{k}", f"List {k + 3} facts about the number {k * 37}.", 60, i)
                for _ in range(2):
                    send(plan, models[0], name, PROMPTS[name], a.max_tokens, i)
    by = collections.defaultdict(collections.Counter)
    for x in recs:
        if not x["prompt"].startswith("filler"):
            by[(x["plan"], x["prompt"], "repeat" if x["repeat"] else "first", x["cached"])][x["h"]] += 1
    for key, c in by.items():
        print(f"REP {a.tag} {key}: {sum(c.values())} runs, {len(c)} distinct: {dict(c)}")


def gap():
    from bench_common import Package, llama_greedy
    P = Package(a.pkg)
    rows = [json.loads(ln) for ln in open(a.log)]
    ref, seen = {}, set()
    for x in rows:
        n = x["prompt"]
        if n.startswith("filler") or x["error"]:
            continue
        r0 = ref.setdefault(n, x)
        if x["h"] == r0["h"] or (n, x["h"]) in seen:
            continue
        seen.add((n, x["h"]))
        t1, t2 = P.ids(r0["text"]), P.ids(x["text"])
        k = next((j for j, (p, q) in enumerate(zip(t1, t2)) if p != q), min(len(t1), len(t2)))
        ids = P.ids(P.render_messages([{"role": "user", "content": PROMPTS[n]}], enable_thinking=a.think == "on")) + t1[:k]
        out, _, cp = llama_greedy(a.url, ids, 1, P, n_probs=10)
        top = [(t.get("token"), round(t.get("logprob", 0), 3)) for t in (cp[0].get("top_logprobs") or [])[:5]] if cp else out
        print(f"GAP {x['tag']} {n} {x['h']} vs {r0['h']} (cached {x['cached']}): token {k}, {P.tok.decode(t1[k:k + 1])!r} -> "
              f"{P.tok.decode(t2[k:k + 1])!r}; llama.cpp top5 {top}", flush=True)


run() if a.cmd == "run" else gap()

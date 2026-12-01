#!/usr/bin/env python3
"""History and timing independence of a served package: the same request with the same seed must give the same output
on a fresh server, right after unrelated traffic, with the prefix cache off, and under perturbed timing.

Why: a race between two kernels (an unordered pair in a command.concurrent region), or state left behind by an earlier
request, shows up only when the timing of an epoch changes. Earlier requests, prefix-cache capture work and other
streams change that timing, so a gate that only ever sends requests to a freshly started server can pass a build whose
long-context output depends on what the server did before. Seen in practice: a 32k-token request diverged right after an
unrelated 8k request, and also on a fresh server with the prefix cache off, while a fresh server with the cache on
matched itself every time.

usage:
  history_check.py card PKG
      writes PKG/model_nocache.json: model.json with prefix_cache_capacity 0 in every preset's execution (serve it
      for the nocache arm). The key name is the SDK's deployment setting; if the server ignores it, `compare` sees prefix
      hits in that arm and reports it INCONCLUSIVE instead of passing.
  history_check.py record URL OUT.jsonl --arm fresh|dirty|nocache|gaps [--model ID] [--long-tokens 32000]
                                        [--max-tokens 64] [--seed 42] [--gap-rounds 3] [--gap-seed 7]
      sends the probe set to a running server. Start a NEW server for `fresh` and `nocache`; `dirty` and `gaps` may
      reuse the `fresh` server right after it (that is the point). Arms:
        fresh    the probes once;
        dirty    unrelated traffic (a long unrelated prompt, a request cancelled mid-prefill, a burst of 4 mixed
                 requests), then the probes with no pause, then one more unrelated request and the probes again;
        nocache  the probes once (serve model_nocache.json);
        gaps     --gap-rounds rounds of the probes with seeded random pauses (0-2 s) and nothing else in flight;
        batch    --gap-rounds rounds while a background thread keeps sending unrelated requests, so probes share
                 batches with them. This tests batch invariance, which not every package promises: compare reports it
                 separately and fails on it only with --batch-invariant.
  history_check.py compare FRESH.jsonl OTHER.jsonl [OTHER.jsonl ...] [--json OUT.json]
      every probe of every arm and round must equal the fresh arm's output for the same probe, temperature and seed
      (the batch arm only with --batch-invariant).
      PASS (exit 0) / FAIL (exit 1, the first divergence per probe) / CANNOT (exit 2: a request failed, a probe is
      missing, a non-nocache arm never hit the prefix cache, or the nocache arm did).

Probes (model-agnostic, built from loom-benchmark/data): a short prompt; a prompt longer than a typical prefill chunk
(~8k tokens); a long prompt (--long-tokens, the longest context you guard); a ~2k-token question and a follow-up turn
on its own answer (multi-turn; whether it is a prefix-cache hit depends on the package: a thinking model's reasoning is
not part of the next turn's history). Each at T=0, then at T=1 with --seed (a repeat of the same prompt, which
the prefix cache serves in part), the package's own sampler defaults otherwise. Assistant turns are sent back
as content only (a thinking model's reasoning is not part of the history).
A typical run (one server at a time; Windows, Linux):
  serve PKG/model.json -> record fresh; record dirty; (gaps) -> stop
  serve PKG/model_nocache.json -> record nocache -> stop
  compare fresh.jsonl dirty.jsonl nocache.jsonl
Stdlib only.
"""
import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
ARMS = ("fresh", "dirty", "nocache", "gaps", "batch")
BATCH_ARMS = ("batch",)  # probes share batches with other requests: batch invariance, not history


def _doc(n_chars):
    """Real text from the shipped corpus, repeated if needed, cut to n_chars (about 4 characters a token)."""
    with open(os.path.join(DATA, "doc_32000.txt"), "rb") as f:
        t = f.read().decode("utf-8", "replace")
    while len(t) < n_chars:
        t += "\n\n" + t
    return t[:n_chars]


def probes(long_tokens):
    base = _doc(4 * max(long_tokens, 10000) + 20000)
    shared = base[:8000]
    return {
        "short": "In two sentences, what is a GPU kernel?",
        "chunk": "Summarize the main idea of this text in three sentences.\n\n" + base[: 4 * 8000],
        "long": "List the five most important points of this documentation.\n\n" + base[: 4 * long_tokens],
        "turn1": shared + "\n\nQuestion: what is the first topic this text covers?",
        "turn2": "And what is the last topic it covers?",  # a follow-up turn on turn1's answer: an exact extension
    }


def unrelated(i):
    """Traffic that is not a probe: other text, other lengths."""
    t = _doc(200000)[60000:]
    return ["Translate the following text into French, line by line.\n\n" + t[: 4 * 8000],
            "Write Python code that parses this text into sections.\n\n" + t[40000: 40000 + 4 * 2000],
            "Count the headings in this text.\n\n" + t[80000: 80000 + 4 * 500],
            "Explain this text to a child.\n\n" + t[90000: 90000 + 4 * 1200]][i % 4]


def chat(url, model, content, max_tokens, temp, seed, timeout=3600):
    msgs = content if isinstance(content, list) else [{"role": "user", "content": content}]
    body = {"messages": msgs, "max_tokens": max_tokens, "temperature": temp}
    if seed is not None:
        body["seed"] = seed
    if model:
        body["model"] = model
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}"}
    except (urllib.error.URLError, OSError, ValueError) as e:
        return {"error": str(e)[:300]}
    c = d["choices"][0]
    m = c.get("message", {})
    u = d.get("usage", {})
    return {"text": (m.get("reasoning_content") or "") + "|" + (m.get("content") or ""), "finish": c.get("finish_reason"),
            "prompt_tokens": u.get("prompt_tokens"), "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)}


def cancelled(url, model, content, after_s=1.0):
    """A streaming request dropped after its first bytes or after_s seconds: the server must abandon it mid-prefill."""
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": 64, "stream": True}
    if model:
        body["model"] = model
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=after_s)
        r.read(1)
        r.close()
    except (urllib.error.URLError, OSError, ValueError):
        pass  # a timeout is the cancellation


def run_probes(url, model, ps, max_tokens, seed, arm, rnd, out, pause=None):
    turn1 = {}
    for name, content in ps.items():
        for temp, sd in ((0.0, None), (1.0, seed)):
            if pause:
                pause()
            if name == "turn2":  # the conversation continues from this arm's own turn1 answer (content only)
                prev = turn1.get(temp, {})
                answer = (prev.get("text") or "|").split("|", 1)[1]
                content = [{"role": "user", "content": ps["turn1"]}, {"role": "assistant", "content": answer},
                           {"role": "user", "content": ps["turn2"]}]
            r = chat(url, model, content, max_tokens, temp, sd)
            if name == "turn1":
                turn1[temp] = r
            r.update({"arm": arm, "round": rnd, "probe": name, "temp": temp, "seed": sd})
            out.append(r)


def served_model(url):
    """The first model id the server lists (loom-serve requires `model` in every request)."""
    with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=60) as r:
        return json.loads(r.read().decode())["data"][0]["id"]


def record(a):
    if not a.model:
        a.model = served_model(a.url)
    ps = probes(a.long_tokens)
    out = []
    if a.arm in ("fresh", "nocache"):
        run_probes(a.url, a.model, ps, a.max_tokens, a.seed, a.arm, 0, out)
    elif a.arm == "dirty":
        chat(a.url, a.model, unrelated(0), 32, 0.0, None)
        cancelled(a.url, a.model, unrelated(0) + unrelated(1))
        burst = [threading.Thread(target=chat, args=(a.url, a.model, unrelated(i), 48, 0.0, None)) for i in range(4)]
        for t in burst:
            t.start()
        for t in burst:
            t.join()
        run_probes(a.url, a.model, ps, a.max_tokens, a.seed, a.arm, 0, out)  # no pause after the traffic
        chat(a.url, a.model, unrelated(3), 48, 0.0, None)
        run_probes(a.url, a.model, ps, a.max_tokens, a.seed, a.arm, 1, out)
    elif a.arm == "gaps":  # timing only: seeded pauses, nothing else in flight while a probe runs
        rng = random.Random(a.gap_seed)
        for rnd in range(a.gap_rounds):
            run_probes(a.url, a.model, ps, a.max_tokens, a.seed, a.arm, rnd, out, pause=lambda: time.sleep(rng.uniform(0, 2)))
    else:  # batch: probes share batches with unrelated requests
        rng = random.Random(a.gap_seed)
        stop = threading.Event()

        def background():
            i = 0
            while not stop.is_set():
                chat(a.url, a.model, unrelated(i), 32, 0.0, None)
                i += 1

        bg = threading.Thread(target=background, daemon=True)
        bg.start()
        for rnd in range(a.gap_rounds):
            run_probes(a.url, a.model, ps, a.max_tokens, a.seed, a.arm, rnd, out, pause=lambda: time.sleep(rng.uniform(0, 0.5)))
        stop.set()
        bg.join(timeout=600)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    errs = sum(1 for r in out if "error" in r)
    print(f"history_check record {a.arm}: {len(out)} requests, {errs} errors -> {a.out}")
    return 0 if not errs else 2


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def first_diff(x, y):
    n = min(len(x), len(y))
    return next((i for i in range(n) if x[i] != y[i]), n)


def compare(paths, batch_invariant=False):
    rows = [r for p in paths for r in load(p)]
    ref = {(r["probe"], r["temp"], r["seed"]): r for r in rows if r.get("arm") == "fresh"}
    fails, cannot, batch_div = [], [], []
    if not ref:
        cannot.append("no fresh arm to compare against")
    for r in rows:
        if "error" in r:
            cannot.append(f"{r.get('arm')} round {r.get('round')} {r.get('probe')}: request failed ({r['error'][:80]})")
    for r in rows:
        if r.get("arm") == "fresh" or "error" in r:
            continue
        k = (r["probe"], r["temp"], r["seed"])
        f = ref.get(k)
        if f is None or "error" in f:
            cannot.append(f"{r['arm']}: no fresh reference for {k}")
        elif r["text"] != f["text"]:
            (fails if (r["arm"] not in BATCH_ARMS or batch_invariant) else batch_div).append({"arm": r["arm"], "round": r["round"], "probe": r["probe"], "temp": r["temp"], "seed": r["seed"],
                          "at_char": first_diff(r["text"], f["text"]),
                          "fresh": f["text"][:120], "got": r["text"][:120]})
    arms = {r.get("arm") for r in rows}
    for arm in arms:
        hits = [r.get("cached") or 0 for r in rows if r.get("arm") == arm and "error" not in r]
        if not hits:
            continue
        # Each probe runs at T=0 then at T=1: the second is a repeat of the same prompt, which a working prefix cache
        # serves in part. (A follow-up turn of a thinking model may not hit: reasoning is not part of the history.)
        if arm == "nocache" and max(hits) > 0:
            cannot.append("nocache arm: the server still reported prefix-cache hits (prefix_cache_capacity not applied)")
        if arm != "nocache" and max(hits) == 0:
            cannot.append(f"{arm} arm: no request hit the prefix cache, so the cached path was not exercised")
    seen, first = set(), []
    for f in fails:
        key = (f["arm"], f["probe"])
        if key not in seen:
            seen.add(key)
            first.append(f)
    verdict = "FAIL" if fails else ("CANNOT" if cannot else "PASS")
    return {"verdict": verdict, "arms": sorted(a for a in arms if a), "divergences": first, "n_divergent": len(fails),
            "batch_variant": sorted({(d["probe"], d["temp"]) for d in batch_div}),
            "cannot": sorted(set(cannot)),
            "repro": (f"{first[0]['arm']} round {first[0]['round']} probe {first[0]['probe']} T={first[0]['temp']} "
                      f"seed={first[0]['seed']} differs from fresh at char {first[0]['at_char']}") if first else None}


def card(pkg):
    with open(os.path.join(pkg, "model.json"), encoding="utf-8-sig") as f:  # PowerShell 5 writes a BOM
        m = json.load(f)
    for p in m.get("presets", {}).values():
        p.setdefault("execution", {})["prefix_cache_capacity"] = 0
    out = os.path.join(pkg, "model_nocache.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1)
    print(out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("card")
    c.add_argument("pkg")
    r = sub.add_parser("record")
    r.add_argument("url")
    r.add_argument("out")
    r.add_argument("--arm", choices=ARMS, required=True)
    r.add_argument("--model", help="model id (default: the first one /v1/models lists)")
    r.add_argument("--long-tokens", type=int, default=32000)
    r.add_argument("--max-tokens", type=int, default=64)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--gap-rounds", type=int, default=3)
    r.add_argument("--gap-seed", type=int, default=7)
    k = sub.add_parser("compare")
    k.add_argument("files", nargs="+")
    k.add_argument("--json")
    k.add_argument("--batch-invariant", action="store_true",
                   help="also fail when the batch arm differs (only for packages that promise batch invariance)")
    a = ap.parse_args(argv)
    if a.cmd == "card":
        return card(a.pkg)
    if a.cmd == "record":
        return record(a)
    rep = compare(a.files, a.batch_invariant)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
    for d in rep["divergences"]:
        print(f"DIVERGE {d['arm']} round {d['round']} {d['probe']} T={d['temp']} seed={d['seed']} at char {d['at_char']}")
    if rep["batch_variant"]:
        print(f"NOTE batch arm differs from fresh on {len(rep['batch_variant'])} probe(s) (not batch invariant; "
              f"a failure only with --batch-invariant): " + ", ".join(f"{p} T={t}" for p, t in rep["batch_variant"]))
    for x in rep["cannot"]:
        print(f"CANNOT {x}")
    print(f"history_check: arms {', '.join(rep['arms'])}: {rep['n_divergent']} divergent -> {rep['verdict']}"
          + (f" ({rep['repro']})" if rep["repro"] else ""))
    return {"PASS": 0, "FAIL": 1, "CANNOT": 2}[rep["verdict"]]


if __name__ == "__main__":
    sys.exit(main())

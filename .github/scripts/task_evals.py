#!/usr/bin/env python3
"""Task evals through an OpenAI chat endpoint at a fixed sampling (experiment: the KL gate's end-to-end capability check).

  task_evals.py URL DATA_DIR OUT.json --seed S [--suites math,tools,long] [--conc 4] [--model ID]

Suites (DATA_DIR holds the data; every request carries the sampling below and its own seed S*1e6 + i):
  math   AIME 2025 (30 problems, aime2025-I/II.jsonl): the last \\boxed{} of the answer == the integer answer
  tools  BFCL v3 simple + multiple (bfcl_*.json, possible_answer bfcl_*_ans.json): one call, the right function, every
         argument the model gives allowed by the ground truth, every required one given (BFCL's AST rule, simplified)
  long   synthetic multi-key needle retrieval (RULER niah_multikey style) at 32k and 64k tokens of real text (doc_32000.txt,
         repeated): 4 keys at random depths, the asked key's 7-digit value in the answer
OUT.json: per item {suite, id, ok, seconds, completion_tokens} and per suite {n, correct, accuracy}."""
import argparse
import json
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--suites", default="math,tools,long")
ap.add_argument("--conc", type=int, default=4)
ap.add_argument("--model")
ap.add_argument("--sampling", default='{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}')
ap.add_argument("--long-tokens", default="32000,64000")
ap.add_argument("--long-n", type=int, default=16)
a = ap.parse_args()
SAMP = json.loads(a.sampling)
model = a.model or json.load(urllib.request.urlopen(a.url + "/v1/models", timeout=60))["data"][0]["id"]


def chat(i, messages, max_tokens, tools=None):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "seed": a.seed * 1000000 + i, **SAMP}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    for attempt in range(3):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=3 * 3600))
            return r["choices"][0]["message"], r.get("usage", {}), time.time() - t, None
        except Exception as e:   # noqa: BLE001  (a failed request is a wrong answer, recorded with its error)
            err = repr(e)[:200]
            time.sleep(5)
    return {}, {}, time.time() - t, err


# ---------------------------------------------------------------- math
def math_items():
    out = []
    for f in ("aime2025-I.jsonl", "aime2025-II.jsonl"):
        for k, line in enumerate(open(os.path.join(a.data, f))):
            q = json.loads(line)
            out.append((f"{f[:-6]}-{k + 1}", q["question"], q["answer"]))
    return out


def boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i + 7:j - 1]


def norm_int(s):
    s = re.sub(r"\\[a-z]+\{([^}]*)\}", r"\1", s or "").replace(",", "").replace("$", "").strip()
    m = re.fullmatch(r"0*(\d+)(\.0*)?", s)
    return m.group(1) if m else s


def run_math(i, item):
    iid, q, ans = item
    m, u, sec, err = chat(i, [{"role": "user", "content": q + "\nPlease reason step by step, and put your final answer within \\boxed{}."}], 32768)
    got = norm_int(boxed(m.get("content") or ""))
    return {"suite": "math", "id": iid, "ok": got == norm_int(ans), "got": got, "want": ans, "seconds": round(sec, 1),
            "completion_tokens": u.get("completion_tokens"), "error": err}


# ---------------------------------------------------------------- tools
TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def oa_schema(p):
    p = dict(p)
    if p.get("type") in TYPES:
        p["type"] = TYPES[p["type"]]
    if "properties" in p:
        p["properties"] = {k: oa_schema(v) for k, v in p["properties"].items()}
    if "items" in p:
        p["items"] = oa_schema(p["items"])
    return p


def tool_items():
    out = []
    for kind in ("simple", "multiple"):
        ans = {json.loads(l)["id"]: json.loads(l)["ground_truth"] for l in open(os.path.join(a.data, f"bfcl_{kind}_ans.json"))}
        for line in open(os.path.join(a.data, f"bfcl_{kind}.json")):
            q = json.loads(line)
            out.append((q["id"], q["question"][0], q["function"], ans[q["id"]]))
    return out


def same(v, allowed):
    for w in allowed:
        if isinstance(w, str) and isinstance(v, str):
            if v.strip().lower() == w.strip().lower():
                return True
        elif isinstance(w, (int, float)) and isinstance(v, (int, float)) and not isinstance(v, bool):
            if abs(v - w) < 1e-9:
                return True
        elif isinstance(w, list) and isinstance(v, list):
            if len(v) == len(w) and all(same(x, [y]) for x, y in zip(v, w)):
                return True
        elif isinstance(w, dict) and isinstance(v, dict):
            if set(v) <= set(w) and all(same(v[k], w[k] if isinstance(w[k], list) else [w[k]]) for k in v):
                return True
        elif v == w:
            return True
    return False


def run_tool(i, item):
    iid, msgs, funcs, truth = item
    names = {f["name"].replace(".", "_"): f["name"] for f in funcs}
    tools = [{"type": "function", "function": {"name": f["name"].replace(".", "_"), "description": f.get("description", ""),
                                               "parameters": oa_schema(f["parameters"])}} for f in funcs]
    m, u, sec, err = chat(i, msgs, 8192, tools)
    calls = m.get("tool_calls") or []
    ok, why = False, ""
    if len(calls) != 1:
        why = f"{len(calls)} calls"
    else:
        fn = names.get(calls[0]["function"]["name"], calls[0]["function"]["name"])
        try:
            args = json.loads(calls[0]["function"]["arguments"] or "{}")
        except ValueError:
            args, why = None, "arguments not JSON"
        want = truth[0]
        wname = next(iter(want))
        if args is not None:
            if fn != wname:
                why = f"function {fn} != {wname}"
            else:
                allowed = want[wname]
                extra = [k for k in args if k not in allowed]
                bad = [k for k in args if k in allowed and not same(args[k], allowed[k])]
                missing = [k for k, v in allowed.items() if "" not in v and k not in args]
                ok = not (extra or bad or missing)
                why = "" if ok else f"extra {extra} bad {bad} missing {missing}"
    return {"suite": "tools", "id": iid, "ok": ok, "why": why, "seconds": round(sec, 1), "completion_tokens": u.get("completion_tokens"), "error": err}


# ---------------------------------------------------------------- long
def long_items():
    text = open(os.path.join(a.data, "doc_32000.txt")).read()
    sents = re.split(r"(?<=[.!?])\s+", text)
    rng = random.Random(1234)   # the haystacks and keys are the same for every build and seed
    words = ["amber", "basil", "cobalt", "dune", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kestrel", "lagoon",
             "marble", "nectar", "onyx", "pepper", "quartz", "russet", "saffron", "tundra", "umber", "velvet", "willow", "zephyr"]
    out = []
    for toks in map(int, a.long_tokens.split(",")):
        for k in range(a.long_n):
            hay, n = [], 0
            while n < toks * 3.6:   # ~3.6 characters per token in this text
                s = sents[rng.randrange(len(sents))]
                hay.append(s)
                n += len(s) + 1
            keys = rng.sample(words, 4)
            vals = [str(rng.randrange(1000000, 9999999)) for _ in keys]
            for kk, vv in zip(keys, vals):
                hay.insert(rng.randrange(len(hay)), f"One of the special magic numbers for {kk} is: {vv}.")
            q = rng.randrange(4)
            prompt = (" ".join(hay) + f"\n\nWhat is the special magic number for {keys[q]} mentioned in the text above? "
                      "Answer with the number only.")
            out.append((f"{toks // 1000}k-{k}", prompt, vals[q]))
    return out


def run_long(i, item):
    iid, prompt, val = item
    m, u, sec, err = chat(i, [{"role": "user", "content": prompt}], 16384)
    got = m.get("content") or ""
    return {"suite": "long", "id": iid, "ok": val in got and len(re.findall(r"\d{7}", got)) <= 1, "seconds": round(sec, 1),
            "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"), "error": err}


SUITES = {"math": (math_items, run_math), "tools": (tool_items, run_tool), "long": (long_items, run_long)}
rows, summary, base = [], {}, 0
for name in a.suites.split(","):
    items_fn, run = SUITES[name]
    items = items_fn()
    t = time.time()
    with ThreadPoolExecutor(a.conc) as ex:
        res = list(ex.map(lambda p: run(base + p[0], p[1]), enumerate(items)))
    base += len(items)
    rows += res
    c = sum(r["ok"] for r in res)
    summary[name] = {"n": len(res), "correct": c, "accuracy": c / len(res), "errors": sum(bool(r.get("error")) for r in res),
                     "minutes": round((time.time() - t) / 60, 1)}
    print(f"EVAL {name}: {c}/{len(res)} ({100 * c / len(res):.1f} %), {summary[name]['errors']} errors, {summary[name]['minutes']} min", flush=True)
    json.dump({"model": model, "seed": a.seed, "sampling": SAMP, "summary": summary, "rows": rows}, open(a.out, "w"), indent=1)

#!/usr/bin/env python3
"""Diagnostic (probe-gap experiment, not for merge): the sampling gate's first-token probe prompts on every engine.

  probe_gap.py loom PKG URL STATE.json [--draws N]   the kit's rendering, Loom's served rendering (/v1/chat/completions/input_tokens)
                                                    and N served first-token draws per prompt (temperature 1, no truncation)
  probe_gap.py llama URL STATE.json LABEL           llama.cpp at URL: its own rendering (/apply-template + /tokenize) and its raw
                                                    first-token distribution (n_probs 256, pre-sampling) on every distinct sequence;
                                                    also the gate's request (post-sampling, n_probs 20) on the kit's ids
  probe_gap.py dumpin STATE.json OUT.bin            probe_dump's input: every distinct sequence
STATE.json accumulates: prompts, sequences (name -> ids), and per engine the results.
"""
import argparse
import collections
import json
import os
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_common import Package  # noqa: E402

PROMPTS = [f"Pick one and answer with just its name in lowercase:\n{x} or {y}"
           for pair in (("cherry", "banana"), ("blue", "green"), ("cat", "dog")) for x, y in (pair, pair[::-1])]


def load(p):
    return json.load(open(p)) if os.path.exists(p) else {}


def save(p, s):
    json.dump(s, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


def seqs(s):
    """distinct sequences: name -> ids (kit_i, loom_i, llama_i, deduplicated by content)."""
    out, seen = {}, {}
    for k, ids in s.get("sequences", {}).items():
        if not isinstance(ids, list) or not ids:
            continue
        t = tuple(ids)
        if t not in seen:
            seen[t] = k
            out[k] = ids
    return out


def loom(a):
    P = Package(a.pkg)
    thinking = False if P.chat.get("thinking") == "toggle" else None
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if thinking is False else {}
    s = load(a.state)
    s.update(prompts=PROMPTS, thinking=thinking, model=P.model_id)
    s.setdefault("sequences", {})
    s["loom_served"] = {}
    for i, text in enumerate(PROMPTS):
        msgs = [{"role": "user", "content": text}]
        rendered = P.render_messages(msgs, None, thinking)
        s["sequences"][f"kit_{i}"] = P.ids(rendered)
        s.setdefault("kit_text", {})[str(i)] = rendered
        body = {"model": P.model_id, "messages": msgs, **extra}
        try:
            r = requests.post(a.url + "/v1/chat/completions/input_tokens", json=body, timeout=120)
            raw = r.text
            j = r.json()
        except Exception as ex:   # noqa: BLE001
            raw, j = repr(ex), None
        s.setdefault("loom_input_tokens_raw", {})[str(i)] = raw[:20000]
        ids = None
        if isinstance(j, dict):
            for k in ("input_tokens", "tokens", "prompt_token_ids", "token_ids", "ids"):
                v = j.get(k)
                if isinstance(v, list) and v and all(isinstance(x, int) for x in v):
                    ids = v
                    break
        s["sequences"][f"loom_{i}"] = ids
        counts, texts, usage = collections.Counter(), collections.Counter(), None
        for k in range(a.draws):
            r = requests.post(a.url + "/v1/chat/completions", timeout=600,
                              json={**body, "max_tokens": 1, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "seed": 7000 + k}).json()
            if "error" in r:
                raise SystemExit(f"Loom error: {r['error']}")
            usage = r.get("usage")
            m = r["choices"][0]["message"]
            t = (m.get("reasoning_content") or "") + (m.get("content") or "")
            texts[t] += 1
            got = P.ids(t)
            counts[str(got[0]) if got else "none"] += 1
        g = requests.post(a.url + "/v1/chat/completions", timeout=600,
                          json={**body, "max_tokens": 8, "temperature": 0}).json()
        gm = g["choices"][0]["message"]
        s["loom_served"][str(i)] = {"draws": a.draws, "first_id_counts": dict(counts), "text_counts": dict(texts.most_common(20)),
                                    "usage": usage, "greedy8": (gm.get("reasoning_content") or "") + (gm.get("content") or "")}
        print(f"loom prompt {i}: kit {len(s['sequences'][f'kit_{i}'])} tokens, served {len(ids) if ids else None} "
              f"(usage {usage and usage.get('prompt_tokens')}); same={ids == s['sequences'][f'kit_{i}']}; top {texts.most_common(3)}", flush=True)
        save(a.state, s)


def llama(a):
    s = load(a.state)
    res = {}
    for i, text in enumerate(s["prompts"]):
        body = {"messages": [{"role": "user", "content": text}]}
        if s.get("thinking") is False:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        try:
            pr = requests.post(a.url + "/apply-template", json=body, timeout=120).json()["prompt"]
            tk = requests.post(a.url + "/tokenize", json={"content": pr, "add_special": True, "parse_special": True}, timeout=120).json()["tokens"]
            s.setdefault("llama_text", {})[str(i)] = pr
            s["sequences"].setdefault(f"llama_{i}", tk)
        except Exception as ex:   # noqa: BLE001
            print(f"llama rendering {i}: {ex!r}")
    for name, ids in seqs(s).items():
        r = requests.post(a.url + "/completion", timeout=7200, json=dict(
            prompt=ids, n_predict=1, n_probs=256, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, repeat_penalty=1.0, presence_penalty=0.0,
            frequency_penalty=0.0, post_sampling_probs=False, cache_prompt=False, return_tokens=True, seed=1)).json()
        cp = (r.get("completion_probabilities") or [{}])[0]
        top = cp.get("top_logprobs") or cp.get("top_probs") or []
        res[name] = {"top": [[t["id"], t.get("logprob", t.get("prob"))] for t in top], "key": "logprob" if "top_logprobs" in cp else "prob",
                     "n_prompt": (r.get("timings") or {}).get("prompt_n"), "tokens_evaluated": r.get("tokens_evaluated")}
        if name.startswith("kit_"):   # the gate's own request
            g = requests.post(a.url + "/completion", timeout=7200, json=dict(
                prompt=ids, n_predict=1, n_probs=20, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, repeat_penalty=1.0, presence_penalty=0.0,
                frequency_penalty=0.0, post_sampling_probs=True, cache_prompt=False, return_tokens=True)).json()
            res[name]["gate_post_sampling"] = [[t["id"], t["prob"]] for t in (g.get("completion_probabilities") or [{}])[0].get("top_probs", [])]
        print(f"{a.label} {name}: top {res[name]['top'][:3]}", flush=True)
    s[a.label] = res
    save(a.state, s)


def dumpin(a):
    import struct
    s = load(a.state)
    q = seqs(s)
    s["dump_order"] = list(q)
    save(a.state, s)
    with open(a.out, "wb") as f:
        f.write(struct.pack("<i", len(q)))
        for ids in q.values():
            f.write(struct.pack("<i", len(ids)) + struct.pack(f"<{len(ids)}i", *ids))
    print(f"dumpin: {len(q)} sequences: {list(q)}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("loom"); p.add_argument("pkg"); p.add_argument("url"); p.add_argument("state"); p.add_argument("--draws", type=int, default=1000)
    p = sp.add_parser("llama"); p.add_argument("url"); p.add_argument("state"); p.add_argument("label")
    p = sp.add_parser("dumpin"); p.add_argument("state"); p.add_argument("out")
    a = ap.parse_args()
    {"loom": loom, "llama": llama, "dumpin": dumpin}[a.cmd](a)


if __name__ == "__main__":
    main()

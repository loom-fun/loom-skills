#!/usr/bin/env python3
"""The KL gate's short-prompt set (loom-kb topic benchmark, "KL accuracy gate"): data/kl/short_prompts.json rendered with the
card's chat template, an f32 CPU reference at the first answer position and the next few, and llama.cpp scored there.

  kl_short.py render PKG PROMPTS.json OUT.json        the prompts' token ids under PKG's chat template (the kit's Python:
                                                     bench_common.Package; every prompt must render to 16..1,100 tokens)
  kl_short.py ref SERVER GGUF IDS.json OUT.npz [--n-pos 4] [--k 128] [-- SERVER_ARGS...]
                                                     llama-server on the CPU (f32 GGUF, f32 KV, no flash attention): per prompt
                                                     the greedy continuation's first N_POS distributions (top K of the raw
                                                     distribution) -> a reference npz in kl_ref.py's format (chunk = prompt)
  kl_short.py llama SERVER GGUF REF.npz OUT.npz [-- SERVER_ARGS...]
                                                     llama.cpp ROCm (all layers on the GPU, SERVER_ARGS: its other legitimate
                                                     numerics) at every reference position, each a fresh prompt -> a candidate npz

A reference position p of prompt c predicts tokens[c, p + 1]; the reference's token rows are padded with 0 past the
continuation. llama-server returns at most n_probs log-probs: a reference id outside a candidate's top N_PROBS takes the N-th
value (an upper bound of its true log-prob, so the KL can only be under-counted).
"""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import kl_ref  # noqa: E402

N_PROBS = 1000
CPU_ENV = {"LLAMA_HC_NORM_F16": "0", "LLAMA_HC_GATE_F16": "0", "LLAMA_HC_MIX_F16": "0", "LLAMA_MOE_F16": "0",
           "LLAMA_GDN_NORM_F16": "0", "LLAMA_BF16_TWINS": "0"}   # as kl_job.sh ref: the model's f16 storage options off


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=7200).read())


class Server:
    def __init__(self, binary, gguf, ctx, cpu, extra, log):
        self.port = 18741 + (0 if cpu else 1)
        args = [binary, "-m", gguf, "-c", str(ctx), "-np", "1", "--port", str(self.port), "--no-warmup"]
        if cpu:
            args += ["--device", "none", "-ngl", "0", "-ctk", "f32", "-ctv", "f32", "-fa", "off", "-b", "2048", "-ub", "2048",
                     "-t", str(os.cpu_count())]
        else:
            args += ["-ngl", "999"]
        args += list(extra)
        env = dict(os.environ, **(CPU_ENV if cpu else {}))
        self.p = subprocess.Popen(args, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
        t = time.time()
        while True:
            if self.p.poll() is not None:
                sys.exit(f"FAIL: llama-server exited rc {self.p.returncode} (see {log})")
            try:
                if json.loads(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5).read()).get("status") == "ok":
                    break
            except Exception:  # noqa: BLE001
                pass
            if time.time() - t > 3600:
                sys.exit("FAIL: llama-server not ready in 3600 s")
            time.sleep(3)

    def completion(self, ids, n_predict, n_probs):
        return post(f"http://127.0.0.1:{self.port}/completion", {"prompt": ids, "n_predict": n_predict, "n_probs": n_probs,
                                                                "temperature": 0, "samplers": [], "post_sampling_probs": False,
                                                                "cache_prompt": False})["completion_probabilities"]

    def close(self):
        os.killpg(self.p.pid, signal.SIGTERM)
        self.p.wait()


def render(a):
    sys.path.insert(0, os.path.dirname(here))
    from bench_common import Package
    P = Package(a[0])
    doc = json.load(open(a[1]))
    toggle = P.chat.get("thinking") == "toggle"
    out = []
    for q in doc["prompts"]:
        thinking = False if (toggle and q.get("thinking") is False) else None
        ids = P.ids(P.render_messages(q["messages"], doc["tools"] if q.get("tools") else None, thinking))
        if not 16 <= len(ids) <= 1100:
            sys.exit(f"FAIL: prompt {q['id']} renders to {len(ids)} tokens (16..1,100 expected)")
        out.append({"id": q["id"], "ids": ids})
    json.dump({"prompts": out}, open(a[2], "w"))
    n = sorted(len(x["ids"]) for x in out)
    print(f"render: {len(out)} prompts, {n[0]}..{n[-1]} tokens (median {n[len(n) // 2]})")


def split(a):
    return (a[:a.index("--")], a[a.index("--") + 1:]) if "--" in a else (a, [])


def ref(argv):
    a, extra = split(argv)
    opt = {"--n-pos": 4, "--k": 128}
    pos = []
    i = 0
    while i < len(a):
        if a[i] in opt:
            opt[a[i]] = int(a[i + 1]); i += 2
        else:
            pos.append(a[i]); i += 1
    binary, gguf, ids_json, out = pos
    prompts = json.load(open(ids_json))["prompts"]
    n_pos, K = opt["--n-pos"], opt["--k"]
    ctx = max(len(p["ids"]) for p in prompts) + n_pos + 8
    srv = Server(binary, gguf, ctx, True, extra, out + ".server.log")
    toks, ch, ps, ids_a, lps, lpn = [], [], [], [], [], []
    try:
        t0 = time.time()
        for c, p in enumerate(prompts):
            steps = srv.completion(p["ids"], n_pos, K)
            gen = [s["id"] for s in steps]
            for k, s in enumerate(steps):
                top = s["top_logprobs"][:K]
                if len(top) < K:
                    sys.exit(f"FAIL: {len(top)} log-probs at prompt {c} step {k}, expected {K}")
                ids_a.append([x["id"] for x in top]); lps.append([x["logprob"] for x in top])
                ch.append(c); ps.append(len(p["ids"]) - 1 + k)
                lpn.append(max(s["logprob"], top[0]["logprob"] - 16.0))
            toks.append(p["ids"] + gen)
            print(f"ref: prompt {c + 1}/{len(prompts)} ({len(p['ids'])} tokens), {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    finally:
        srv.close()
    width = max(len(t) for t in toks) + 1
    tokens = np.zeros((len(toks), width), np.int32)
    for c, t in enumerate(toks):
        tokens[c, :len(t)] = t
    lp = np.array(lps, np.float64)
    o = np.argsort(-lp, axis=1, kind="stable")
    np.savez_compressed(out, n_ctx=np.int32(width), first=np.int32(0), n_vocab=np.int32(0), tokens=tokens,
                        ids=np.take_along_axis(np.array(ids_a, np.int32), o, 1), lp=np.take_along_axis(lp, o, 1).astype(np.float32),
                        chunk=np.array(ch, np.int32), pos=np.array(ps, np.int32), lp_next=np.array(lpn, np.float32), kind=np.array("f32-cpu"))
    r = np.load(out)
    rest = 1 - np.exp(r["lp"].astype(np.float64)).sum(1)
    print(f"KLSHORT ref: {len(prompts)} prompts, {len(ch)} positions, K {K}; mass outside the top K: mean {rest.mean():.2e}, max {rest.max():.2e}")


def llama(argv):
    a, extra = split(argv)
    binary, gguf, refp, out = a
    r = np.load(refp)
    tokens = r["tokens"]
    srv = Server(binary, gguf, int(r["n_ctx"]) + 8, False, extra, out + ".server.log")
    lq, lr, am, ln, lm = [], [], [], [], []
    try:
        for i, (c, p) in enumerate(zip(r["chunk"], r["pos"])):
            s = srv.completion(tokens[c, :p + 1].tolist(), 1, N_PROBS)[0]
            m = {x["id"]: x["logprob"] for x in s["top_logprobs"]}
            floor = min(m.values())
            q = np.array([m.get(int(t), floor) for t in r["ids"][i]], np.float64)
            lq.append(q)
            lr.append(np.log(max(1 - np.exp(q).sum(), 1e-30)))
            am.append(s["top_logprobs"][0]["id"]); lm.append(s["top_logprobs"][0]["logprob"])
            ln.append(m.get(int(tokens[c, p + 1]), floor))
    finally:
        srv.close()
    np.savez_compressed(out, chunk=r["chunk"], pos=r["pos"], lq=np.array(lq, np.float32), lq_rest=np.array(lr, np.float32),
                        argmax=np.array(am, np.int32), lq_next=np.array(ln, np.float32), lq_max=np.array(lm, np.float32),
                        ref_id=np.array(kl_ref.ref_id(r)))
    print(f"KLSHORT llama: {len(lq)} positions")


if __name__ == "__main__":
    {"render": render, "ref": ref, "llama": llama}[sys.argv[1]](sys.argv[2:])

#!/usr/bin/env python3
"""KL at one served prompt position (experiment): the next-token distribution after PROMPT_IDS + GEN_IDS, scored against an f32 reference.

  kl_prompt.py server SERVER_BIN MODEL CASE.json OUT.json [--gpu]    llama-server (CPU f32 by default, --gpu: ROCm, all layers) on the
                                                                     prefix, top-N log-probs of the raw distribution (n_probs)
  kl_prompt.py loom-input CASE.json REF.json IN.bin                  kl_dump input: one chunk, the position after the prefix, the ref's ids
  kl_prompt.py score CASE.json REF.json OUT.json [--llama L.json] [--loom-decode D.bin] [--loom-prefill P.bin]
CASE.json: {"prompt_ids": [...], "gen_ids": [...], "llama_next": id}. KL(ref || cand) over the reference's top-N ids plus one rest bucket.
"""
import json
import math
import os
import signal
import struct
import subprocess
import sys
import time
import urllib.request

import numpy as np

N = 1000


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=3600).read())


def server(a):
    srv, model, case, out = a[:4]
    gpu = "--gpu" in a
    c = json.load(open(case))
    ids = c["prompt_ids"] + c["gen_ids"]
    port = 18731 + (1 if gpu else 0)
    args = [srv, "-m", model, "-c", "512", "-np", "1", "--port", str(port), "--no-warmup"]
    args += ["-ngl", "999"] if gpu else ["--device", "none", "-ngl", "0", "-ctk", "f32", "-ctv", "f32", "-fa", "off", "-t", str(os.cpu_count())]
    env = dict(os.environ)
    if not gpu:
        env.update(LLAMA_HC_NORM_F16="0", LLAMA_HC_GATE_F16="0", LLAMA_HC_MIX_F16="0", LLAMA_MOE_F16="0", LLAMA_GDN_NORM_F16="0", LLAMA_BF16_TWINS="0")
    log = open(out + ".server.log", "w")
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        t = time.time()
        while True:
            if p.poll() is not None:
                sys.exit(f"FAIL: llama-server exited rc {p.returncode}")
            try:
                if json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read()).get("status") == "ok":
                    break
            except Exception:  # noqa: BLE001
                pass
            if time.time() - t > 3600:
                sys.exit("FAIL: llama-server not ready in 3600 s")
            time.sleep(5)
        r = post(f"http://127.0.0.1:{port}/completion", {"prompt": ids, "n_predict": 1, "n_probs": N, "temperature": 0, "cache_prompt": False,
                                                         "post_sampling_probs": False, "samplers": []})
        json.dump(r, open(out, "w"))
        top = r["completion_probabilities"][0]["top_logprobs"]
        print(f"server {'gpu' if gpu else 'cpu-f32'}: {len(top)} ids; top " + ", ".join(f"{x['id']}:{x['logprob']:.3f}" for x in top[:5]))
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait()


def ref_top(path):
    top = json.load(open(path))["completion_probabilities"][0]["top_logprobs"]
    return [x["id"] for x in top], np.array([x["logprob"] for x in top], dtype=np.float64)


def loom_input(a):
    case, ref, out = a[:3]
    c = json.load(open(case))
    ids, _ = ref_top(ref)
    K = min(len(ids), 1024)
    tok = c["prompt_ids"] + c["gen_ids"] + [c["llama_next"]]
    pos = len(tok) - 2           # the logits at pos predict tok[pos + 1]
    first = len(c["prompt_ids"]) - 1   # decode mode: prefill the prompt, decode the generated tokens (the served path, one row)
    with open(out, "wb") as f:
        f.write(struct.pack("<5i", 1, len(tok), first, K, 1))
        f.write(np.array(tok, dtype=np.int32).tobytes())
        f.write(np.array([0, pos] + ids[:K], dtype=np.int32).tobytes())
    print(f"loom-input: {len(tok)} tokens, position {pos}, K {K}")


def kl(lp, lq):
    """KL(p || q) over the reference ids plus one rest bucket; lq at those ids (natural log)."""
    p = np.exp(lp)
    pr = max(1.0 - p.sum(), 1e-12)
    q = np.exp(np.maximum(lq, -80.0))
    qr = max(1.0 - q.sum(), 1e-12)
    return float((p * (lp - np.log(np.maximum(q, 1e-35)))).sum() + pr * math.log(pr / qr))


def score(a):
    case, ref, out = a[:3]
    rest = a[3:]
    c = json.load(open(case))
    ids, lp = ref_top(ref)
    tok = {i: k for k, i in enumerate(ids)}
    res = {"position": len(c["prompt_ids"]) + len(c["gen_ids"]), "ref_top": [[i, round(float(x), 4)] for i, x in zip(ids[:5], lp[:5])],
           "ref_mass_in_top": round(float(np.exp(lp).sum()), 6)}
    for flag, path in zip(rest[::2], rest[1::2]):
        if flag == "--llama":
            top = json.load(open(path))["completion_probabilities"][0]["top_logprobs"]
            m = {x["id"]: x["logprob"] for x in top}
            floor = min(m.values())
            lq = np.array([m.get(i, floor) for i in ids])   # an id outside the candidate's top-N gets at most its N-th log-prob
            name, am = "llama", top[0]["id"]
        else:
            K = min(len(ids), 1024)
            d = np.fromfile(path, dtype=np.float32).reshape(-1, K + 4)[0]
            lq = np.full(len(ids), -80.0)
            lq[:K] = d[:K]
            name, am = "loom_" + flag.split("-")[-1], int(d[K + 1:K + 2].view(np.int32)[0])
        res[name] = {"kl": round(kl(lp, lq), 6), "argmax": am, "top1_agrees": am == ids[0],
                     "lq_top": [[i, round(float(lq[tok[i]]), 4)] for i in ids[:5]]}
    json.dump(res, open(out, "w"), indent=1)
    print("KLPROMPT " + json.dumps(res))


if __name__ == "__main__":
    {"server": server, "loom-input": loom_input, "score": score}[sys.argv[1]](sys.argv[2:])

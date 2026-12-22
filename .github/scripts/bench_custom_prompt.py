#!/usr/bin/env python3
"""Benchmark a custom user prompt on Loom (or llama.cpp) using exact loom-benchmark client-side timing + /metrics draft acceptance."""
import argparse
import json
import sys
import time

import requests
from bench_common import acceptance_between, server_draft_counters, stream, thinking_extra

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("label")
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--kind", default="loom", choices=["loom", "llama"])
ap.add_argument("--max-tokens", type=int, default=4096)
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--reasoning-effort", default=None)
ap.add_argument("--thinking", default="template", choices=["off", "on", "template"])
ap.add_argument("--warmup", action="store_true", help="run an untimed short warm-up essay first (same shape as perf.py)")
ap.add_argument("--save-text", default=None, help="optional path to save full response text")
ap.add_argument("--log", required=True)
a = ap.parse_args()

prompt = open(a.prompt_file).read().strip()
extra = dict(thinking_extra(a.thinking))
extra["temperature"] = a.temperature
if a.reasoning_effort:
    extra["reasoning_effort"] = a.reasoning_effort

if a.warmup:
    w_msgs = [{"role": "user", "content": f"[warm-up {time.time()}] Write a detailed 300-word essay about the history of the printing press."}]
    stream(a.url, a.model if a.kind == "loom" else None, w_msgs, 300, extra=thinking_extra(a.thinking))

msgs = [{"role": "user", "content": prompt}]
before = server_draft_counters(a.url) if a.kind == "loom" else {}
t_wall0 = time.perf_counter()
if a.kind == "loom":
    s = stream(a.url, a.model, msgs, a.max_tokens, extra=extra, timeout=600)
    if s["status"] != 200:
        raise RuntimeError(f"HTTP {s['status']}: {s.get('error')}")
    after = server_draft_counters(a.url) if before else {}
    acc = acceptance_between(before, after) if before else None
    if a.save_text:
        open(a.save_text, "w").write(s.get("text", ""))
    out = {
        "label": a.label,
        "kind": a.kind,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "max_tokens": a.max_tokens,
        "temperature": a.temperature,
        "reasoning_effort": a.reasoning_effort,
        "thinking": a.thinking,
        "prompt_tokens": s["prompt_tokens"],
        "completion_tokens": s["tokens"],
        "cached_tokens": s.get("cached_tokens"),
        "ttft_s": round(s["ttft"], 4) if s["ttft"] else None,
        "total_s": round(s["total"], 4),
        "prefill_tps": round(s["prompt_tokens"] / s["ttft"], 2) if s["ttft"] else None,
        "decode_tps": round(s["decode_tps"], 2) if s["decode_tps"] else None,
        "overall_tps": round(s["tokens"] / s["total"], 2) if s["total"] else None,
        "finish_reason": s["finish"],
        "acceptance": acc,
        "draft_proposed": after.get("draft_proposed_tokens", 0) - before.get("draft_proposed_tokens", 0) if before else None,
        "draft_accepted": after.get("draft_accepted_inputs", 0) - before.get("draft_accepted_inputs", 0) if before else None,
    }
else:
    r = requests.post(
        a.url + "/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        json={"messages": msgs, "max_tokens": a.max_tokens, "cache_prompt": False, **extra},
        timeout=600,
    )
    r.raise_for_status()
    d = r.json()
    t = d["timings"]
    out = {
        "label": a.label,
        "kind": a.kind,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "max_tokens": a.max_tokens,
        "temperature": a.temperature,
        "reasoning_effort": a.reasoning_effort,
        "thinking": a.thinking,
        "prompt_tokens": t["prompt_n"],
        "completion_tokens": d["usage"]["completion_tokens"],
        "cached_tokens": t.get("cache_n"),
        "prefill_tps": round(t["prompt_per_second"], 2),
        "decode_tps": round(t["predicted_per_second"], 2),
        "total_s": round(time.perf_counter() - t_wall0, 4),
        "finish_reason": d["choices"][0].get("finish_reason"),
    }

print(json.dumps(out))
with open(a.log, "a") as f:
    f.write(json.dumps(out) + "\n")

#!/usr/bin/env python3
"""Structured (code/math/tool) + forced-dflash2 2k/32k decode micro-suite for DevLab ABBA."""
import argparse, json, statistics, time, urllib.request

FILLER = (
    "In modern distributed systems engineering, deterministic state machine replication requires careful "
    "coordination of log compaction, snapshot isolation, quorum intersection, and lease renewal across "
    "heterogeneous failure domains while maintaining bounded tail latency under bursty workloads. "
)
P2K = " ".join(f"[Section {i:03d}] {FILLER}" for i in range(48)) + "\n\nWrite a complete Python B-tree implementation with split, merge, and unit tests."
P32K = " ".join(f"[Section {i:04d}] {FILLER}" for i in range(820)) + "\n\nImplement a complete Python Raft consensus node with leader election and log replication."

PROMPTS = [
    ("code", "Write a complete Python implementation of a Red-Black Tree with insert, left/right rotate, fixup, search, and unit tests.", None),
    ("code_b", "Write a clean Python function for binary search returning the leftmost insertion index, plus docstring and edge-case tests.", None),
    ("math", "Prove step by step that the sum of the first n odd cubes is n^2(2n^2 - 1), and verify for n=1,2,3,4.", None),
    ("tool", "Output a JSON array of 8 structured API tool call objects (each with tool_name, arguments, retry_policy, timeout_ms) to diagnose and mitigate a Kubernetes pod crashloop.", None),
    ("dfl_2k_code", P2K, {"drafter": "dflash2"}),
    ("dfl_32k_code", P32K, {"drafter": "dflash2"}),
]

def run_one(url, mid, prompt, temp, seed, extra, max_tok=256):
    body = {
        "model": mid,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tok,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temp > 0:
        body["top_p"] = 0.95; body["top_k"] = 20; body["seed"] = seed
    if extra:
        body.update(extra)
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    tf = tl = None; ctok = 0; chunks = 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            ln = raw.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data:"): continue
            b = ln[5:].strip()
            if b == "[DONE]": break
            ev = json.loads(b)
            if ev.get("usage"): ctok = ev["usage"].get("completion_tokens", ctok)
            chs = ev.get("choices") or []
            if chs and (chs[0].get("delta") or {}).get("content"):
                now = time.perf_counter()
                if tf is None: tf = now
                tl = now; chunks += 1
    te = time.perf_counter()
    tf = tf or te; tl = tl or te; ctok = ctok or max(1, chunks)
    return round(max(ctok - 1, 1) / max(tl - tf, 1e-6), 2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("model"); ap.add_argument("label")
    ap.add_argument("--sampling", default="")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    temp = 1.0 if a.sampling else 0.0
    row = {"label": a.label, "sampling": a.sampling or "greedy", "ts": time.time()}
    for i, (nm, pr, ex) in enumerate(PROMPTS):
        tps = run_one(a.url, a.model, pr, temp, 42 + i, ex)
        row[f"decode_tps_{nm}"] = tps
        print(f"  struct {a.label} ({row['sampling']}) {nm:14s}: {tps:6.2f} tok/s", flush=True)
    with open(a.log, "a") as f:
        f.write(json.dumps(row) + "\n")

if __name__ == "__main__":
    main()

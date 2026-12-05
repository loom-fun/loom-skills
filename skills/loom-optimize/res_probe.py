#!/usr/bin/env python3
"""Resource probe of one served package: the measurements beside tok/s that decide a tie (loom-kb method/decisions.md
section 3, "What an end-to-end A/B measures").

usage: res_probe.py URL MODEL [--scenarios dec,dec2k,c4] [--tokens 400] [--nonce TEXT] [--out res.json] [--power PATH]
  dec    one essay request (short prompt), N tokens
  dec2k  one request after the ~2000-token benchmark document, N tokens
  c4     four concurrent essays, N tokens each
Per scenario: tok/s, tokens per verify step and rows per step (loom-serve /metrics deltas: decode_tokens, completed_epochs,
draft_proposed_tokens), and package power integrated over the steady decode window (from the last stream's first token + 0.5 s,
past the power sensor's smoothing, to the first stream's last token): mean W and J per committed token. The power sensor is the
amdgpu hwmon power1_input (power1_average when there is no input), in microwatts; on an APU (Strix Halo) it is the package (PPT),
on a discrete card the board. Without one, energy is null. Idle power is sampled for 3 s first.

Run it once per session of the same interleaved ABBA job as the tok/s rows (one loom-serve per package, or one serving both with
--model naming each); device ms per step by bucket comes from a HAL profile per side (topic optimize-loop, "Profiling") and DRAM
bytes per token from the bucket byte model (`loom-roofline` roofline.py --buckets) at the rows and tokens per step printed here.
Give every session of one A/B the same --nonce: tokens per step and energy per token depend on the generated text, so both sides
must decode the same prompts (each session's fresh loom-serve has no prefix cache to defeat). Default: the time, a fresh prompt.
Prints one JSON line per scenario and writes all of them to --out.
"""
import argparse
import glob
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "loom-benchmark", "scripts"))
import requests  # noqa: E402
from bench_common import doc, stream, thinking_extra  # noqa: E402

ESSAY = "Write a detailed 300-word essay about the history of the printing press."
FIELDS = ("decode_tokens", "completed_epochs", "draft_proposed_tokens", "draft_accepted_inputs")


def power_sensor():
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            if open(os.path.join(d, "name")).read().strip() != "amdgpu":
                continue
        except OSError:
            continue
        for f in ("power1_input", "power1_average"):
            if os.path.exists(os.path.join(d, f)):
                return os.path.join(d, f)
    return None


def counters(url):
    """loom-serve's cumulative counters from /metrics (the last line of each field, as bench_common.draft_counters reads them)."""
    vals = {}
    for line in requests.get(url + "/metrics", timeout=30).text.splitlines():
        for k in FIELDS:
            if f'field="{k}"' in line:
                vals[k] = float(line.split()[-1])
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("model")
    ap.add_argument("--scenarios", default="dec,dec2k,c4")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--out", default="res.json")
    ap.add_argument("--nonce", default=None, help="prompt prefix shared by the sessions of one A/B (default: the time)")
    ap.add_argument("--power", default=None, help="power sensor file in microwatts (default: the amdgpu hwmon)")
    a = ap.parse_args()
    th = thinking_extra("off")
    nonce = a.nonce or str(time.time())
    sensor = a.power or power_sensor()
    samples, stop = [], threading.Event()

    def sampler():
        while sensor and not stop.is_set():
            samples.append((time.perf_counter(), int(open(sensor).read()) / 1e6))
            time.sleep(0.02)

    def one(content):
        arrivals = []
        s = stream(a.url, a.model, [{"role": "user", "content": content}], a.tokens, extra=th, on_token=arrivals.append)
        if s["status"] != 200 or not arrivals:
            raise SystemExit(f"HTTP {s['status']}: {s.get('error')}")
        return s, arrivals

    threading.Thread(target=sampler, daemon=True).start()
    time.sleep(3.0)
    res = {"model": a.model, "sensor": sensor, "idle_w": round(sum(w for _, w in samples) / len(samples), 2) if samples else None}
    one(f"[warm-up {nonce}] Say hi.")
    for sc in a.scenarios.split(","):
        before = counters(a.url)
        if sc == "c4":
            with ThreadPoolExecutor(4) as ex:
                out = list(ex.map(lambda i: one(f"[{nonce} {i}] {ESSAY}"), range(4)))
        elif sc == "dec":
            out = [one(f"[{nonce}] {ESSAY}")]
        elif sc == "dec2k":
            out = [one(f"[{nonce}] Write a long, detailed essay discussing this documentation.\n\n" + doc(2000))]
        else:
            raise SystemExit(f"unknown scenario {sc}")
        after = counters(a.url)
        d = {k: after.get(k, 0) - before.get(k, 0) for k in after}
        steps = max(d.get("completed_epochs", 0) - len(out), 1)   # minus each request's prefill epoch (prompts fit one chunk)
        tokens = sum(s["tokens"] for s, _ in out)
        w0, w1 = max(arr[0] for _, arr in out) + 0.5, min(arr[-1] for _, arr in out)
        win = [(t, w) for t, w in samples if w0 <= t <= w1]
        joules = sum((q[0] - p[0]) * (p[1] + q[1]) / 2 for p, q in zip(win, win[1:]))
        in_win = sum(s["tokens"] * sum(1 for t in arr if w0 <= t <= w1) / len(arr) for s, arr in out)
        r = {"scenario": sc, "tokens": tokens,
             "tps": round(tokens / max(arr[-1] - arr[0] for _, arr in out), 2),
             "steps": int(steps), "tok_per_step": round(d.get("decode_tokens", 0) / steps, 3),
             "rows_per_step": round(len(out) + d.get("draft_proposed_tokens", 0) / steps, 3),
             "window_s": round(w1 - w0, 3),
             "mean_w": round(joules / (win[-1][0] - win[0][0]), 2) if len(win) > 1 else None,
             "j_per_tok": round(joules / in_win, 4) if len(win) > 1 and in_win else None}
        res[sc] = r
        print(json.dumps(r), flush=True)
    stop.set()
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

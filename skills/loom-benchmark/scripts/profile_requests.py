#!/usr/bin/env python3
"""The requests of one profiled serve session (devlab_perf.sh step profile:V): the server runs with --print_device_statistics,
so its per-kernel statistics cover exactly this script's requests (plus one tiny warm-up, which loads weights and runs first-use work).

usage: profile_requests.py URL MODEL SCENARIO [--reps K] [--tokens N] [--streams N]
                           [--sampling-preset P] [--temperature T] [--top-p P] [--top-k K] [--seed S] [--thinking off|on|template]
  probe               one tiny request (is the statistics output there at all?)
  pf1k / pf2k / pf8k / pf16k / pf32k / pf64k / pf128k / pf256k
                      K fresh-nonce prompts of ~1k..~256k tokens (256k fits within 262,144 max context),
                      max_tokens 2 (prefill only; default reps: 3 for short, 1 for pf32k..pf256k)
  dec                 one essay request (short prompt), N (default 400) tokens: a drafted decode, the counters give its verify steps
  dec2k / dec32k / dec64k / dec128k / dec256k
                      one request after a ~2k..~256k-token document, N tokens: long-context decode (the table also holds that
                      one prefill; decode kernels are told apart by family or by subtracting the matching pf* profile)
  streams4_32k        4 concurrent streams (configurable via --streams) each with a fresh ~32k-token document, decoding N tokens
                      (records steady-state concurrent agg_tps + window_s alongside per-stream stats)
  c4                  4 concurrent short-prompt decode streams
  img / img_chart / img_photo
                      K one-image chat requests (the vision gate's shapes / chart / photo image, a fresh pixel nonce each),
                      max_tokens 2: the image encoder and the image prefill
Prints one JSON line: scenario, sampling, requests (prompt/completion tokens, ttft, prefill/decode tok/s), draft counter deltas,
and the model's completed_epochs delta (every epoch of the requests, prefill included; loom-optimize res_probe.py --judge divides busy ms by it)."""
import argparse
import json
import os
from pathlib import Path
import threading
import time

from bench_common import doc, server_draft_counters, stream, thinking_extra

# Nominal doc lengths sized to stay within standard power-of-two context limits (64k=65536, 128k=131072,
# 256k=262144) with room for chat template + generated tokens across ~1.04x tokenizers (e.g. Qwen3.8/Qwen4).
PREFILL_NOMINAL = {
    "pf1k": 1000,
    "pf2k": 2000,
    "pf8k": 8000,
    "pf16k": 16000,
    "pf32k": 32000,
    "pf64k": 62000,
    "pf128k": 124000,
    "pf256k": 246000,
}
DECODE_CTX_NOMINAL = {
    "dec2k": 2000,
    "dec32k": 32000,
    "dec64k": 62000,
    "dec128k": 124000,
    "dec256k": 246000,
}
DEFAULT_TIMEOUT = {
    "pf32k": 600.0,
    "dec32k": 600.0,
    "streams4_32k": 600.0,
    "pf64k": 900.0,
    "dec64k": 900.0,
    "pf128k": 1200.0,
    "dec128k": 1200.0,
    "pf256k": 1800.0,
    "dec256k": 1800.0,
}
SCENARIOS = [
    "probe",
    "pf1k", "pf2k", "pf8k", "pf16k", "pf32k", "pf64k", "pf128k", "pf256k",
    "dec", "dec2k", "dec32k", "dec64k", "dec128k", "dec256k",
    "streams4_32k",
    "img", "img_chart", "img_photo",
    "c4",
]

SAMPLING_PRESETS = {
    "unsloth-think": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "thinking": "on",
                      "unsupported": ["min_p=0"]},
    "unsloth-nothink": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "thinking": "off",
                        "unsupported": ["presence_penalty=1.5"]},
    "greedy": {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "thinking": "off",
               "unsupported": []},
}


def _env(key):
    return os.environ.get(f"LOOM_PROFILE_{key}") or os.environ.get(f"LOOM_PERF_{key}") or None


ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("model")
ap.add_argument("scenario", choices=SCENARIOS)
ap.add_argument("--reps", type=int, default=None,
                help="number of measured requests for pf*/img (default: 3 for short/img, 1 for pf32k..pf256k)")
ap.add_argument("--tokens", type=int, default=int(os.environ.get("LOOM_PROFILE_TOKENS") or "400"))
ap.add_argument("--streams", type=int, default=int(os.environ.get("LOOM_PROFILE_STREAMS") or "4"),
                help="number of concurrent streams for streams4_32k (default 4)")
ap.add_argument("--sampling-preset",
                default=(os.environ.get("LOOM_PROFILE_SAMPLING_PRESET") or os.environ.get("LOOM_PERF_SAMPLING_PROFILE") or None),
                choices=sorted(SAMPLING_PRESETS),
                help="explicit sampling preset (e.g. unsloth-think, unsloth-nothink, greedy); explicit flags override")
ap.add_argument("--temperature", type=float, default=(float(_env("TEMPERATURE")) if _env("TEMPERATURE") else None))
ap.add_argument("--top-p", type=float, default=(float(_env("TOP_P")) if _env("TOP_P") else None))
ap.add_argument("--top-k", type=int, default=(int(_env("TOP_K")) if _env("TOP_K") else None))
ap.add_argument("--seed", type=int, default=(int(_env("SEED")) if _env("SEED") else None))
ap.add_argument("--thinking", default=(os.environ.get("LOOM_PROFILE_THINKING") or None), choices=["off", "on", "template"])
ap.add_argument("--literal-decode", action="store_true", default=os.environ.get("LOOM_PROFILE_LITERAL_DECODE") == "1",
                help="profile perf.py's exact short-decode prompt without a nonce (diagnostic only)")
ap.add_argument("--perf-warmup", action="store_true", default=os.environ.get("LOOM_PROFILE_PERF_WARMUP") == "1",
                help="use perf.py's nonced 300-token essay warmup")
ap.add_argument("--process-io", action="store_true", default=os.environ.get("LOOM_PROFILE_PROCESS_IO") == "1")
ap.add_argument("--trace-gaps", action="store_true", default=os.environ.get("LOOM_PROFILE_TRACE_GAPS") == "1")
ap.add_argument("--timeout", type=float,
                default=(float(os.environ["LOOM_PROFILE_TIMEOUT"]) if os.environ.get("LOOM_PROFILE_TIMEOUT") else None),
                help="per-request connect/read timeout in seconds (default: 300s short, 600-1800s long)")
a = ap.parse_args()
if a.perf_warmup and a.scenario != "dec":
    ap.error("--perf-warmup is a decode-only diagnostic")
if a.reps is None:
    a.reps = 1 if a.scenario in ("pf32k", "pf64k", "pf128k", "pf256k") else 3
if a.timeout is None:
    a.timeout = DEFAULT_TIMEOUT.get(a.scenario, 300.0)

preset = SAMPLING_PRESETS[a.sampling_preset] if a.sampling_preset else SAMPLING_PRESETS["greedy"]
temp = preset["temperature"] if a.temperature is None else a.temperature
top_p = preset["top_p"] if a.top_p is None else a.top_p
top_k = preset["top_k"] if a.top_k is None else a.top_k
thinking = preset["thinking"] if a.thinking is None else a.thinking
seed = a.seed
if a.sampling_preset in ("unsloth-think", "unsloth-nothink") and seed is None:
    seed = 42

SAMPLING = {"temperature": temp, "top_p": top_p, "top_k": top_k, "thinking": thinking}
if seed is not None:
    SAMPLING["seed"] = seed
if a.sampling_preset:
    SAMPLING["preset"] = a.sampling_preset
    if preset["unsupported"]:
        SAMPLING["unsupported_params"] = list(preset["unsupported"])
EXTRA = {**thinking_extra(thinking), "temperature": temp, "top_p": top_p, "top_k": top_k}
if seed is not None:
    EXTRA["seed"] = seed
nonce = str(time.time())


def long_doc(n):
    """Build a ~n-token document; sizes > 32000 concatenate numbered copies of doc(32000) like perf.py."""
    if n in (1000, 2000, 8000, 16000, 32000):
        return doc(n)
    d32 = doc(32000)
    full, rest = divmod(n, 32000)
    parts = [f"[part {i + 1}]\n" + d32 for i in range(full)]
    if rest:
        parts.append(f"[part {full + 1}]\n" + d32[:len(d32) * rest // 32000])
    return "\n\n".join(parts)


def process_snapshot():
    """Best-effort counters of the one served process; diagnostic evidence, never a timing filter."""
    snapshots = {}
    state = os.environ.get("LOOM_SERVE_STATE")
    if not a.process_io or not state:
        return snapshots
    for pid_file in Path(state).glob("perf-*.pid"):
        try:
            pid = int(pid_file.read_text().strip())
            proc = Path("/proc") / str(pid)
            counters = {key: int(value) for key, value in
                        (line.split(":", 1) for line in (proc / "io").read_text().splitlines())}
            # The executable name in parentheses may contain spaces.
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            counters.update(minor_faults=int(fields[7]), major_faults=int(fields[9]))
            snapshots[str(pid)] = counters
        except (OSError, ValueError, IndexError):
            continue
    return snapshots


def counter_delta(before, after):
    return {pid: {key: value - before[pid].get(key, 0) for key, value in counters.items()}
            for pid, counters in after.items() if pid in before}


def go(content, n, on_token=None):
    arrivals = []
    process_before = process_snapshot()

    def _on_token(ts):
        if a.trace_gaps:
            arrivals.append(ts)
        if on_token is not None:
            on_token(ts)

    cb = _on_token if (a.trace_gaps or on_token is not None) else None
    s = stream(a.url, a.model, [{"role": "user", "content": content}], n, extra=EXTRA, timeout=a.timeout,
               on_token=cb)
    if s["status"] != 200:
        raise SystemExit(f"HTTP {s['status']}: {s.get('error')}")
    ttft = s["ttft"]
    pf_tps = round(s["prompt_tokens"] / ttft, 2) if (ttft and s["prompt_tokens"]) else None
    result = {"prompt_tokens": s["prompt_tokens"], "completion_tokens": s["tokens"],
              "ttft_s": round(ttft, 4) if ttft is not None else None,
              "prefill_tps": pf_tps,
              "decode_tps": s["decode_tps"] and round(s["decode_tps"], 2), "total_s": round(s["total"], 3)}
    if a.process_io:
        result["process_counter_delta"] = counter_delta(process_before, process_snapshot())
    if a.trace_gaps:
        gaps = [round(right - left, 6) for left, right in zip(arrivals, arrivals[1:])]
        result["stream_chunk_arrivals_monotonic_ns"] = [round(value * 1e9) for value in arrivals]
        result["stream_chunk_gaps_s"] = gaps
        result["max_stream_chunk_gap_s"] = max(gaps, default=0)
    return result


def run_streams_32k(n_streams):
    """Run n_streams concurrent requests each with a fresh ~32k-token document and measure steady-state decode."""
    d32 = long_doc(32000)
    events = [[] for _ in range(n_streams)]
    results = [None] * n_streams
    errors = [None] * n_streams

    def worker(idx):
        try:
            prompt = f"[{nonce} s{idx}] Write a long, detailed essay discussing this documentation.\n\n" + d32
            results[idx] = go(prompt, a.tokens, on_token=events[idx].append)
        except BaseException as exc:  # noqa: BLE001
            errors[idx] = f"{type(exc).__name__}: {exc}"[:300]

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_streams)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall_s = time.perf_counter() - t0
    bad = [f"stream {i}: {err}" for i, err in enumerate(errors) if err]
    bad += [f"stream {i}: no tokens" for i in range(n_streams)
            if not errors[i] and (results[i] is None or not results[i]["completion_tokens"] or not events[i])]
    if bad:
        raise SystemExit("streams4_32k failed: " + "; ".join(bad))
    start = max(e[0] for e in events)
    end = min(e[-1] for e in events)
    if end <= start:
        agg_tps, window_s = None, round(end - start, 3)
    else:
        count = sum(sum(1 for x in e if start <= x <= end) * (results[i]["completion_tokens"] / max(1, len(e)))
                    for i, e in enumerate(events))
        window_s = round(end - start, 3)
        agg_tps = round(count / (end - start), 2) if count > 0 else None
    return results, {
        "streams": n_streams,
        "wall_s": round(wall_s, 3),
        "window_s": window_s,
        "agg_tps": agg_tps,
        "per_stream_events": [len(e) for e in events],
        "per_stream_tokens": [r["completion_tokens"] for r in results],
    }


ESSAY = "Write a detailed 300-word essay about the history of the printing press."
warmup = f"[warm-up {nonce}] " + (ESSAY if a.perf_warmup else "Say hi.")
before_warmup = server_draft_counters(a.url) if a.perf_warmup else {}
out = {"scenario": a.scenario, "sampling": SAMPLING,
       "warmup_mode": "perf-essay" if a.perf_warmup else "tiny",
       "warmup": go(warmup, 300 if a.perf_warmup else 2)}
if a.scenario != "probe":
    before = server_draft_counters(a.url)
    epochs_before = server_draft_counters(a.url, a.model, ("completed_epochs",)).get("completed_epochs")
    if a.perf_warmup:
        out["warmup_draft"] = {k: before.get(k, 0) - before_warmup.get(k, 0) for k in before}
    reqs = []
    if a.scenario in PREFILL_NOMINAL:
        n = PREFILL_NOMINAL[a.scenario]
        document = long_doc(n)
        for i in range(a.reps):
            reqs.append(go(f"[{nonce} {i}] Summarize this documentation in one sentence.\n\n" + document, 2))
    elif a.scenario.startswith("img"):
        import base64, io, random
        from vision_golden import builtin_images
        im0, question = builtin_images()[a.scenario[4:] or "shapes"]
        for i in range(a.reps):
            im = im0.copy(); im.putpixel((0, 0), (random.randrange(256), random.randrange(256), random.randrange(256)))
            buf = io.BytesIO(); im.save(buf, format="PNG")
            durl = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            reqs.append(go([{"type": "image_url", "image_url": {"url": durl}}, {"type": "text", "text": question}], 2))
    elif a.scenario in DECODE_CTX_NOMINAL:
        n = DECODE_CTX_NOMINAL[a.scenario]
        reqs.append(go(f"[{nonce}] Write a long, detailed essay discussing this documentation.\n\n" + long_doc(n), a.tokens))
    elif a.scenario == "streams4_32k":
        reqs, stream_meta = run_streams_32k(a.streams)
        out.update(stream_meta)
    elif a.scenario == "c4":
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as ex:
            reqs += list(ex.map(lambda i: go(f"[{nonce} {i}] {ESSAY}", a.tokens), range(4)))
    else:
        content = ESSAY if a.literal_decode else f"[{nonce}] {ESSAY}"
        out["prompt_mode"] = "literal-perf" if a.literal_decode else "nonce"
        reqs.append(go(content, a.tokens))
    after = server_draft_counters(a.url)
    epochs_after = server_draft_counters(a.url, a.model, ("completed_epochs",)).get("completed_epochs")
    if epochs_before is not None and epochs_after is not None:   # every epoch of the scenario's requests, prefill included
        out["completed_epochs"] = epochs_after - epochs_before
    out["requests"] = reqs
    draft = {k: after.get(k, 0) - before.get(k, 0) for k in after}
    out["draft"] = draft
    prop = draft.get("draft_proposed_tokens", 0)
    if prop > 0:
        out["acceptance"] = round(draft.get("draft_accepted_inputs", 0) / prop, 4)
print(json.dumps(out), flush=True)

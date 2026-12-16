"""Throughput on fixed workloads, for Loom or llama.cpp (same prompts both sides).

usage: python perf.py URL LABEL [--kind loom|llama|vllm|gufo] [--model MODEL_ID] [--long] [--log perf_log.jsonl] [--reverted]
                     [--no-campaign] [--repeat-rows N] [--prompts-2k N] [--seed S] [--decode-32k-tokens N] [--sampling NAME]
Every run appends one row to --log (also with --no-campaign, which only skips the optimization campaign's
requirements and tracking: make_info.py perf and devlab_perf.sh read those rows).

Metrics (greedy unless --sampling, real-text documents). Decode prompts are FIXED by default (prompt_set.py, methodology rule 5):
every run, session, engine, build and sampling mode decodes the same texts, so drafting acceptance compares like for like.
out["cached_tokens"] logs the prompt tokens a server reported reusing; a Loom / vLLM / Gufo decode request whose prompt the
server served mostly from its cache (a second run on one server resends the same texts) is not counted (out["cache_hits"]):
a resumed tail is recomputed with other kernels and can change the continuation. Prefill prompts always carry a fresh clock nonce
(also under --seed S), so no cache serves them:
  decode_tps        300-token essay from a short prompt
  prefill[]         ~1k and ~2k-token documents, max_tokens=4: prompt_tokens / TTFT,
                    median (and min/max) of --repeats runs; single samples vary up to 2x
  decode_tps_2k     256-token generation after a 2k document (decode with KV in use), on --prompts-2k (default PERF_2K_PROMPTS, 4)
                    fixed prompts per run, each a different document under a different instruction (prompt_set.DECODE_2K; at least
                    --repeat-rows): the row is their median (rule 5); out["samples"]["decode_2k"]
                    holds each, out["mean"] / out["se"]["decode_2k"] the mean across the prompts and the standard error of that
                    mean, out["acceptance_samples"] each prompt's acceptance
  --long: prefill 8k/16k/32k documents and decode_tps_32k (128 tokens after 32k). A long request the server
                    refuses with HTTP 400 (its answer to a prompt over its context) is
                    skipped and logged in out["over_context"] (roofline.json metric names; out["nonce"] lets
                    make_info.py perf re-render and count it); the other sizes are kept. A tokenizer can make the
                    "32k" document longer than a 32768-token native context (34.9k tokens for Gemma 3).
  acceptance        Loom with speculative decoding: per decode metric, accepted / proposed drafted tokens of that
                    very request (loom-serve's /metrics counters before and after it), so the roofline of a drafted
                    row uses the acceptance of the text it decoded (make_info.py roofline), not the spec gate's
--repeat-rows N   fast models (published/expected decode > ~100 tok/s; methodology rule 5): decode_2k (short run), decode_32k and
                    prefill_8k (--long) are measured N times in this run (each repeat its own prompt). The row keeps their median
                    as its value and logs every repeat in out["samples"] {card metric: [values]}: make_info.py perf takes a
                    session's value as the median of its samples (a session's repeats and perf.py runs pool alike).
Completion tokens: every timed decode request logs the tokens it generated (out["completion_tokens"][metric]:
                    one entry per attempt, from the usage block on both engines). A request that stopped before half its
                    max_tokens is not a decode measurement: the rate is (n-1)/time over a few tokens, and with drafting
                    those arrive in bursts (a 32k decode that stopped early read 164 tok/s, 2.6x its KV-bandwidth
                    ceiling). It is re-requested once with another nonce; still short, the metric is logged as null
                    (missing), never as the inflated rate. Half max_tokens: every decode prompt asks for a long essay,
                    so an early stop is the anomaly, and the timed span stays >= 64 tokens even at max_tokens 128.
--seed S          the decode prompts' nonce (default PERF_PROMPT_SET; also for retries): two servers given the same S decode the
                    same prompts, so an A/B of two builds of one model program compares the same texts. Greedy drafting
                    acceptance depends on the text: with clock nonces, 32k acceptance of one package spread 0.30-0.51 across
                    sessions on BOTH SDKs (SDK 0.3.0 uplift, Dec 2026) and a median of 3 flagged noise as a regression.
                    `--seed clock`: every prompt with a fresh clock nonce (opt-in;
                    its rows pair with nothing). A row logs its set in out["prompt_set"].
--prompts-2k N    decode_2k prompts per run (default PERF_2K_PROMPTS): a slow model's job runs fewer (methodology rule 5, job
                    "prompts_2k" from card_lib.prompts_2k), every engine of the job alike; the row's prompt_set
                    names the count ("p4-2k2"): it pairs only with rows of that count
--decode-32k-tokens N  tokens generated after the 32k document (default 128, the workload every card row and its
                    llama.cpp baseline use: a diagnostic only, a card row must keep 128)
Warm-up (untimed, logged as warmup_decode_tps): the timed decode request itself with another nonce, so every path
the first timed request takes (prefill, decode, drafting, lazily loaded weights, first-use kernels) has run once.
A trivial "Say hi." left the short-prompt decode paying first-use costs (DevLab sweeps measured it 51-60 % below
another session while decode at 2k agreed). Both engines and every caller (qualify, finalize, devlab_perf)
get the same warm-up.
Loom numbers are client-side (streaming TTFT and token arrival). llama.cpp
numbers come from its server-side `timings` (excludes HTTP and tokenization),
which slightly favours llama.cpp.
--sampling NAME   the decode rows under a sampling setting instead of greedy (methodology rule 19: the model's recommended sampling,
                    e.g. t1_p0.95_k20 = temperature 1.0, top_p 0.95, top_k 20; sampling_setting.sampling's syntax, also ab_decode.py's),
                    every request with the fixed seed sampling_setting.SAMPLING_SEED, the same setting on every engine (each under the
                    engine's own field names: vLLM's repetition_penalty). The row is tagged
                    "sampling": NAME (make_info.py perf ingests its decode rows as decode_sampled, decode_2k_sampled, decode_32k_sampled)
                    and measures no prefill (sampling does not change it). Needs --no-campaign (a card row, not a campaign target).
--thinking off|on|template (default off): every request sends the same chat_template_kwargs.enable_thinking to
both engines, so they decode the same kind of text. llama-server turns thinking on by default while a Loom
package follows its chat template (off for Nemotron-3.5-Bolt): with nothing sent, the two engines decoded
different texts (a reasoning trace vs the answer) and drafting accepted very different amounts. `template` sends
nothing (each engine's default: the behaviour before this flag). The setting is recorded in every log row.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import requests

from bench_common import acceptance_between, doc, long_prompt, perf_metrics, server_draft_counters, stream, thinking_extra
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # prompt_set.py beside this script, also when run by path (runpy)
from prompt_set import (DECODE_2K, DECODE_CODE, DECODE_MATH, DECODE_TOOL, ESSAY, PERF_2K_PROMPTS, PERF_CODE_PROMPTS,  # noqa: E402
                        PERF_MATH_PROMPTS, PERF_TOOL_PROMPTS, PERF_PROMPT_SET, decode_2k_prompt, decode_code_prompt,
                        decode_math_prompt, decode_tool_prompt, count_2k, decode_32k_prompt, row_label)


def decode_context_sizes(value):
    try:
        sizes = tuple(int(item) for item in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected a comma-separated list of positive token counts") from None
    if min(sizes) <= 0 or len(set(sizes)) != len(sizes):
        raise argparse.ArgumentTypeError("token counts must be positive and unique")
    return sizes


ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("label")
ap.add_argument("--kind", default="loom", choices=["loom", "llama", "vllm", "gufo"],
                help="the engine: loom, llama (llama.cpp's server-side timings), vllm or gufo (an OpenAI server timed by the client like Loom, "
                     "no drafted-token counters read per request)")
ap.add_argument("--model", default=None, help="Loom model id (model.json model.id), or the vLLM server's served model name")
ap.add_argument("--long", action="store_true")
ap.add_argument("--decode-ctx", type=decode_context_sizes, default=(), help="comma-separated positive, unique nominal document lengths; "
                "generate 128 tokens after each document and log actual prompt tokens (e.g. 16000,128000; over-context rows are skipped)")
ap.add_argument("--log", default="perf_log.jsonl")
ap.add_argument("--reverted", action="store_true", help="this build is not kept (still logged: its time counts)")
ap.add_argument("--no-campaign", action="store_true",
                help="ad-hoc/ablation measurement: skip the roofline/baseline requirement and the campaign's tracking "
                     "(targets.jsonl, rate-of-approach verdict); the row still goes to --log")
ap.add_argument("--repeats", type=int, default=5, help="samples per short-prefill size (median reported)")
ap.add_argument("--repeat-rows", type=int, default=1,
                help="measure decode_2k, decode_32k and prefill_8k this many times in one run (fast models: 3); the median is the "
                     "row's value, every repeat is logged in out['samples']")
ap.add_argument("--thinking", default="off", choices=["off", "on", "template"],
                help="chat_template_kwargs.enable_thinking sent to BOTH engines (template: send nothing)")
ap.add_argument("--prompts-2k", type=int, default=PERF_2K_PROMPTS, help="decode_2k prompts per run (default: prompt_set.PERF_2K_PROMPTS; "
                "a slow model's job: fewer, methodology rule 5)")
ap.add_argument("--prompts-code", type=int, default=PERF_CODE_PROMPTS, help="decode_code prompts per run (default: prompt_set.PERF_CODE_PROMPTS; 0 disables)")
ap.add_argument("--prompts-math", type=int, default=PERF_MATH_PROMPTS, help="decode_math prompts per run (default: prompt_set.PERF_MATH_PROMPTS; 0 disables)")
ap.add_argument("--prompts-tool", type=int, default=PERF_TOOL_PROMPTS, help="decode_tool prompts per run (default: prompt_set.PERF_TOOL_PROMPTS; 0 disables)")
ap.add_argument("--decode-only", action="store_true", help="skip prefill rows (measure decode rows only, greedy or --sampling)")
ap.add_argument("--code-only", action="store_true", help="measure decode_tps_code only (skip short essay, prefill, and other decode rows)")
ap.add_argument("--math-only", action="store_true", help="measure decode_tps_math only (skip short essay, prefill, and other decode rows)")
ap.add_argument("--tool-only", action="store_true", help="measure decode_tps_tool only (skip short essay, prefill, and other decode rows)")
ap.add_argument("--structured-only", action="store_true", help="measure decode_tps_code, decode_tps_math, and decode_tps_tool only (no essay, prefill, or 2k)")
ap.add_argument("--seed", default=None, help="the decode prompts' nonce (default: prompt_set.PERF_PROMPT_SET; clock: a fresh "
                "clock nonce for every prompt); prefill prompts always carry a fresh clock nonce")
ap.add_argument("--decode-32k-tokens", type=int, default=128, help="tokens generated after the 32k document (default 128)")
ap.add_argument("--sampling", default=None, help="decode under this sampling setting (t1_p0.95_k20), fixed seed; default greedy")
a = ap.parse_args()
if a.prompts_2k < 1:
    ap.error("--prompts-2k must be at least 1")
if a.prompts_code < 0 or a.prompts_math < 0 or a.prompts_tool < 0:
    ap.error("--prompts-code, --prompts-math and --prompts-tool must be non-negative")
ONLY_FLAGS = [a.code_only, a.math_only, a.tool_only, a.structured_only]
if sum(bool(x) for x in ONLY_FLAGS) > 1:
    ap.error("choose at most one of --code-only, --math-only, --tool-only, --structured-only")
if a.code_only and a.prompts_code < 1:
    ap.error("--code-only requires --prompts-code >= 1")
if a.math_only and a.prompts_math < 1:
    ap.error("--math-only requires --prompts-math >= 1")
if a.tool_only and a.prompts_tool < 1:
    ap.error("--tool-only requires --prompts-tool >= 1")
if any(ONLY_FLAGS) and (a.long or a.decode_ctx):
    ap.error("--code-only/--math-only/--tool-only/--structured-only cannot be combined with --long or --decode-ctx")
if a.sampling and not a.no_campaign:
    ap.error("--sampling measures card rows (decode_sampled ...), not campaign targets: add --no-campaign")
SAMP = {}
if a.sampling:
    from sampling_setting import sampling
    try:
        SAMP = sampling(a.sampling, engine=a.kind)
    except ValueError as e:
        ap.error(str(e))
TH = {**thinking_extra(a.thinking), **SAMP}   # every request's extra fields: thinking, and the sampling setting when given
U, M = a.url, a.model
if not a.no_campaign:  # required steps fail loudly instead of warning (warnings get ignored)
    from campaign import require
    require(a.kind, a.log)
H = {"Content-Type": "application/json"}
CLIENT_TIMED = ("loom", "vllm", "gufo")   # streaming TTFT and token arrival measured here; llama.cpp: its server-side timings


class OverContext(Exception):
    """The server refused the prompt with HTTP 400: longer than its context."""


LAST_CACHED = [None]   # the last request's reused prompt tokens: usage.prompt_tokens_details.cached_tokens, llama.cpp timings.cache_n (None: not reported)


def run(content, max_tokens, tools=None):
    """-> (prompt_tokens, prefill_tps, decode_tps, completion_tokens); raises OverContext on HTTP 400"""
    msgs = [{"role": "user", "content": content}]
    extra = {**TH, "tools": tools} if tools else TH
    if a.kind in CLIENT_TIMED:
        s = stream(U, M, msgs, max_tokens, extra=extra)
        status, error = s["status"], s.get("error")
    else:
        r = requests.post(U + "/v1/chat/completions", headers=H, json={"messages": msgs, "max_tokens": max_tokens, "temperature": 0, "cache_prompt": False, **extra})
        status, error = r.status_code, r.text[:300]
    if status == 400:
        raise OverContext(error)
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {error}")
    if a.kind in CLIENT_TIMED:
        LAST_CACHED[0] = s.get("cached_tokens")
        dtps = s["decode_tps"]
        # Pure tool-only completions have no leading text TTFT: fall back conservatively to tokens / total wall time (never an inflated rate).
        if tools and dtps is None and s.get("finish") == "tool_calls" and s["tokens"] > 1 and (s.get("total") or 0) > 0:
            dtps = s["tokens"] / s["total"]
        pf_tps = s["prompt_tokens"] / s["ttft"] if s.get("ttft") else None
        return s["prompt_tokens"], pf_tps, dtps, s["tokens"]
    d = r.json()
    t = d["timings"]
    LAST_CACHED[0] = t.get("cache_n")   # llama.cpp: the prompt tokens its cache served
    return t["prompt_n"], t["prompt_per_second"], t["predicted_per_second"], d["usage"]["completion_tokens"]


out = {"label": a.label, "kind": a.kind, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "thinking": a.thinking}
if a.sampling:
    out["sampling"] = a.sampling
CLOCK = a.seed == "clock"
nonce = str(time.time()) if CLOCK else f"seed {a.seed or PERF_PROMPT_SET}"   # the decode prompts' nonce
pnonce = str(time.time())   # the prefill prompts': always fresh (a fixed prefill text would be served from a prefix cache)
N2K = count_2k(a.prompts_2k, a.repeat_rows)   # decode_2k prompts of this run
out["prompt_set"] = "clock" if CLOCK else row_label(a.seed or PERF_PROMPT_SET, a.prompts_2k, a.repeat_rows)   # "p4", or "p4-2k2" (2 prompts)
# warm-up (untimed): the first timed request's own shape, another nonce (no prefix-cache hit on the timed prompt)
out["warmup_decode_tps"] = round(run(f"[warm-up {nonce}] " + ESSAY, 300)[2], 2)


def decode(key, content, max_tokens, tools=None):
    """A timed decode request -> its decode tok/s, or None when it generated fewer than max_tokens // 2 tokens twice
    (the second time with another nonce); out["completion_tokens"][key]: the tokens of each attempt;
    out["acceptance"][key]: the drafted-token acceptance of the request that counted (Loom)."""
    for attempt in range(2):
        prompt = content if attempt == 0 else f"[retry {time.time() if CLOCK else nonce}] " + content
        before = server_draft_counters(U) if a.kind == "loom" else {}
        prompt_tokens, _, dtps, n = run(prompt, max_tokens, tools=tools)
        cached = LAST_CACHED[0]
        if cached is not None:
            out.setdefault("cached_tokens", {}).setdefault(key, []).append(cached)
            if a.kind == "llama" and cached > 0:   # perf.py sends cache_prompt false: a server that cached anyway
                print(f"WARNING: {key}: llama.cpp served {cached} of {prompt_tokens} prompt tokens from its cache", flush=True)
            elif a.kind != "llama" and cached > prompt_tokens / 2:
                # the server resumed an earlier run's identical prompt (a retained conversation or the prefix cache): its tail was recomputed
                # with other kernels, so the continuation (and drafting acceptance) may differ from a fresh prefill's. Not a sample.
                out.setdefault("cache_hits", {}).setdefault(key, []).append(cached)
                print(f"WARNING: {key}: the server reused {cached} of {prompt_tokens} prompt tokens: not counted (serve each perf.py run "
                      "on a fresh server, as devlab_perf.sh's perf:V:1 sessions do)", flush=True)
                return None
        after = server_draft_counters(U) if before else {}
        out.setdefault("completion_tokens", {}).setdefault(key, []).append(n)
        if a.decode_ctx:
            out.setdefault("decode_ctx_prompt_tokens", {}).setdefault(key, []).append(prompt_tokens)
        print(f"{key}: {n}/{max_tokens} completion tokens, {dtps if dtps is None else round(dtps, 2)} tok/s", flush=True)
        if dtps and n >= max_tokens // 2:
            acc = acceptance_between(before, after) if before else None
            if acc is not None:
                out.setdefault("acceptance", {})[key] = acc
            return round(dtps, 2)
    print(f"WARNING: {key} generated {out['completion_tokens'][key]} tokens (< {max_tokens // 2}) twice: "
          "logged as missing, not as the rate of a short request", flush=True)
    return None


def long_request(key, f, *args):
    """f(*args), or None with key logged in out["over_context"] when the server refuses the prompt as over its context."""
    try:
        return f(*args)
    except OverContext as e:
        out.setdefault("over_context", []).append(key)
        print(f"{key}: refused as over the server's context, skipped ({e})", flush=True)
        return None


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2


def repeats(key, metric, make, f, count=None):
    """f(make(i)) for i in range(count, default --repeat-rows) (repeat 0 is the plain run); the successful values' median, with
    all of them in out["samples"][metric] and their mean and the standard error of that mean in out["mean"] / out["se"][metric]
    when there are several. The drafted-token acceptance of the repeats is averaged (each in out["acceptance_samples"][key])."""
    vals, accs = [], []
    for i in range(max(1, count or a.repeat_rows)):
        out.get("acceptance", {}).pop(key, None)
        v = f(make(i))
        if v is not None:
            vals.append(v)
            if key in out.get("acceptance", {}):
                accs.append(out["acceptance"][key])
    if accs:
        out["acceptance"][key] = round(sum(accs) / len(accs), 4)
        if len(accs) > 1:
            out.setdefault("acceptance_samples", {})[key] = accs
    if len(vals) > 1:
        out.setdefault("samples", {})[metric] = vals
        mean = sum(vals) / len(vals)
        out.setdefault("mean", {})[metric] = round(mean, 2)
        out.setdefault("se", {})[metric] = round(math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1) / len(vals)), 2)
    return median(vals) if vals else None


if a.decode_ctx:
    out["nonce"] = nonce
    for n in a.decode_ctx:
        k = f"decode_tps_{n // 1000}k" if n % 1000 == 0 else f"decode_tps_{n}"
        full, rest = divmod(n, 32000)   # beyond the stored 32k document: copies of it (and a byte-proportional prefix), each part numbered
        d32 = doc(32000)
        parts = [doc(n)] if n in (1000, 2000, 8000, 16000, 32000) else \
            [f"[part {i + 1}]\n" + d32 for i in range(full)] + ([f"[part {full + 1}]\n" + d32[:len(d32) * rest // 32000]] if rest else [])
        content = f"[{nonce} dctx{n}] Read this documentation, then write a long essay about it.\n\n" + "\n\n".join(parts)
        v = long_request(k, decode, k, content, 128)
        out[k] = round(v, 2) if v is not None else None
        print(k, out[k], flush=True)
elif a.long:
    out["prefill_long"], out["nonce"], out["prefill_nonce"] = [], nonce, pnonce
    for n in () if (a.sampling or a.decode_only) else (8000, 16000, 32000):   # a sampled/decode-only row: decode only (prefill does not sample)
        k = f"prefill_{n}"
        tag = lambda i: pnonce if i == 0 else f"{pnonce}.{i}"
        reps = a.repeat_rows if n == 8000 else 1
        rs = []
        for i in range(max(1, reps)):
            r = long_request(k, run, long_prompt(k, tag(i)), 4)
            if r:
                rs.append(r)
        if rs:
            tps = [x[1] for x in rs]
            out["prefill_long"].append({"prompt_tokens": rs[0][0], "prefill_tps": round(median(tps), 1)})
            if reps > 1:
                out.setdefault("samples", {})["prefill_8k"] = [round(x, 1) for x in tps]
            print(out["prefill_long"][-1], flush=True)
    out["decode_tps_32k"] = long_request("decode_tps_32k", repeats, "decode_tps_32k", "decode_32k",
                                         lambda i: decode_32k_prompt(i, nonce, long_prompt),
                                         lambda c: decode("decode_tps_32k", c, a.decode_32k_tokens))
    if out["decode_tps_32k"] is not None:
        out["decode_tps_32k"] = round(out["decode_tps_32k"], 2)
elif any(ONLY_FLAGS):
    if (a.code_only or a.structured_only) and a.prompts_code > 0:
        out["decode_tps_code"] = repeats("decode_tps_code", "decode_code",
                                         lambda i: decode_code_prompt(i % len(DECODE_CODE), nonce if i < len(DECODE_CODE) else f"{nonce}.{i // len(DECODE_CODE)}"),
                                         lambda c: decode("decode_tps_code", c, 300), a.prompts_code)
        if out["decode_tps_code"] is not None:
            out["decode_tps_code"] = round(out["decode_tps_code"], 2)
    if (a.math_only or a.structured_only) and a.prompts_math > 0:
        out["decode_tps_math"] = repeats("decode_tps_math", "decode_math",
                                         lambda i: decode_math_prompt(i % len(DECODE_MATH), nonce if i < len(DECODE_MATH) else f"{nonce}.{i // len(DECODE_MATH)}"),
                                         lambda c: decode("decode_tps_math", c, 300), a.prompts_math)
        if out["decode_tps_math"] is not None:
            out["decode_tps_math"] = round(out["decode_tps_math"], 2)
    if (a.tool_only or a.structured_only) and a.prompts_tool > 0:
        out["decode_tps_tool"] = repeats("decode_tps_tool", "decode_tool",
                                         lambda i: decode_tool_prompt(i % len(DECODE_TOOL), nonce if i < len(DECODE_TOOL) else f"{nonce}.{i // len(DECODE_TOOL)}"),
                                         lambda ct: decode("decode_tps_tool", ct[0], 300, tools=ct[1]), a.prompts_tool)
        if out["decode_tps_tool"] is not None:
            out["decode_tps_tool"] = round(out["decode_tps_tool"], 2)
else:
    out["decode_tps"] = decode("decode_tps", ESSAY, 300)
    if a.prompts_code > 0:
        out["decode_tps_code"] = repeats("decode_tps_code", "decode_code",
                                         lambda i: decode_code_prompt(i % len(DECODE_CODE), nonce if i < len(DECODE_CODE) else f"{nonce}.{i // len(DECODE_CODE)}"),
                                         lambda c: decode("decode_tps_code", c, 300), a.prompts_code)
        if out["decode_tps_code"] is not None:
            out["decode_tps_code"] = round(out["decode_tps_code"], 2)
    if a.prompts_math > 0:
        out["decode_tps_math"] = repeats("decode_tps_math", "decode_math",
                                         lambda i: decode_math_prompt(i % len(DECODE_MATH), nonce if i < len(DECODE_MATH) else f"{nonce}.{i // len(DECODE_MATH)}"),
                                         lambda c: decode("decode_tps_math", c, 300), a.prompts_math)
        if out["decode_tps_math"] is not None:
            out["decode_tps_math"] = round(out["decode_tps_math"], 2)
    if a.prompts_tool > 0:
        out["decode_tps_tool"] = repeats("decode_tps_tool", "decode_tool",
                                         lambda i: decode_tool_prompt(i % len(DECODE_TOOL), nonce if i < len(DECODE_TOOL) else f"{nonce}.{i // len(DECODE_TOOL)}"),
                                         lambda ct: decode("decode_tps_tool", ct[0], 300, tools=ct[1]), a.prompts_tool)
        if out["decode_tps_tool"] is not None:
            out["decode_tps_tool"] = round(out["decode_tps_tool"], 2)
    if not (a.sampling or a.decode_only):
        out["prefill"] = []
    for n in () if (a.sampling or a.decode_only) else (1000, 2000):  # short prefills are noisy (scheduling, clocks): median of a.repeats fresh-nonce runs
        # n and a random number in the tag: doc(1000) is a byte prefix of doc(2000), so no two prompts share a cacheable prefix
        samples = [run(f"[{pnonce} {n} {i} {random.random()}] Summarize this documentation in one sentence.\n\n" + doc(n), 4) for i in range(a.repeats)]
        pps = sorted(x[1] for x in samples)
        out["prefill"].append({"prompt_tokens": samples[0][0], "prefill_tps": round(pps[len(pps) // 2], 1),
                               "min": round(pps[0], 1), "max": round(pps[-1], 1), "n": len(pps)})
    out["decode_tps_2k"] = repeats("decode_tps_2k", "decode_2k",
                                   lambda i: decode_2k_prompt(i % len(DECODE_2K), nonce if i < len(DECODE_2K) else f"{nonce}.{i // len(DECODE_2K)}", doc),
                                   lambda c: decode("decode_tps_2k", c, 256), N2K)
    if out["decode_tps_2k"] is not None:
        out["decode_tps_2k"] = round(out["decode_tps_2k"], 2)
for k, v in list(out.items()):
    if isinstance(v, float):
        out[k] = round(v, 2)
print(json.dumps(out))
with open(a.log, "a") as f:
    f.write(json.dumps(out) + "\n")
if a.kind == "loom" and not a.no_campaign:  # campaign tracking: targets.jsonl + rate-of-approach verdict (needs roofline.json)
    from campaign import log_metrics
    log_metrics(perf_metrics(out), a.label, a.reverted, a.log)

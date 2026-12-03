#!/usr/bin/env python3
"""Qwen3.8-Flash-Next prefix-reuse, multi-turn idle_row, and chunking/split-invariance gate.

Designed for reference-vs-reference control first, then candidate gating (halo3 or DevLab).
Uses workspace hrx-loom 0.3.0 venv (never 0.2.0), vision-mtp preset with --pool_backing=fixed,
chat_template_kwargs: {"enable_thinking": false}, and EXPLICIT sampling on every request.

Checks:
  1. Plain prefix-cache / idle-row reuse (cold cached_tokens==0 vs hit cached_tokens==P):
     P in {27, 64, 1023, 1024, 2048, 4096}, S in {1, 7, 16, 64, 128, 904}.
     Tests greedy (T=0, top_p=1.0, top_k=0) and seeded sampling (T=1.0, top_p=1.0, top_k=0).
  2. Multi-turn idle_row control (turn-1 decode KV/GDN retained in idle row vs cold prefill of
     the exact rendered 2-turn conversation [user1, asst1, user2]), greedy + seeded T=1.0.
  3. Chunking / split-invariance quantification at 2048, 4096, and 5000 tokens:
     - 2048: cold 1x2048 vs 1024+1024 vs 64+1984
     - 4096: cold 1x4096 vs 2048+2048 vs 1024+1024+1024+1024
     - 5000: cold (4096+904) vs warm-at-4096 + 904 vs warm-at-2048 + 2048 + 904

Supports --dry-run (CPU-only: builds exact token-length prompts with pkg/tokenizer.json and prints
the test matrix without starting loom-serve or touching any GPU).
"""
import argparse
import json
import os
import sys
import time
import urllib.request

from tokenizers import Tokenizer

EXPLICIT_GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": 0}
EXPLICIT_SAMPLED = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}

# Real prose filler (never synthetic repeated single tokens)
FILLER_SENTENCES = [
    "In coastal observatories, barometric instruments record pressure changes across hourly tides and seasonal storms.",
    "Shipbuilders inspect oak ribs and bronze fasteners before launching vessels into cold northern channels.",
    "Astronomers calibrate spectrographs against iron-argon lamps to measure radial velocities in binary stars.",
    "Archivists transcribe parish ledgers carefully, preserving marginal dates, weights, and regional spellings.",
    "Botanists press alpine specimens between linen sheets and note elevation, slope aspect, and soil moisture.",
    "Geologists sample basalt columns along river gorges to trace ancient lava flows and cooling fractures.",
    "Cartographers reconcile soundings from multiple voyages before engraving updated harbor charts on copper plates.",
    "Clockmakers regulate pendulum escapements inside temperature-controlled rooms to keep sidereal drift below one second.",
]


def load_tokenizer(pkg_dir):
    tok_path = os.path.join(pkg_dir, "tokenizer.json")
    return Tokenizer.from_file(tok_path)


def build_exact_token_text(tok, target_tokens, salt=0):
    """Build deterministic real-prose text whose Qwen3.8 token length is exactly target_tokens."""
    chunks = []
    idx = salt
    while True:
        chunks.append(FILLER_SENTENCES[idx % len(FILLER_SENTENCES)])
        idx += 1
        text = " ".join(chunks)
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) >= target_tokens:
            trimmed = tok.decode(ids[:target_tokens], skip_special_tokens=False)
            # Re-encode to confirm exact length (adjust +-1 if BPE boundary merged)
            cur = tok.encode(trimmed, add_special_tokens=False).ids
            while len(cur) > target_tokens:
                cur = cur[:-1]
                trimmed = tok.decode(cur, skip_special_tokens=False)
                cur = tok.encode(trimmed, add_special_tokens=False).ids
            while len(cur) < target_tokens:
                trimmed += " and"
                cur = tok.encode(trimmed, add_special_tokens=False).ids
                if len(cur) > target_tokens:
                    trimmed = tok.decode(cur[:target_tokens], skip_special_tokens=False)
                    cur = tok.encode(trimmed, add_special_tokens=False).ids
                    break
            return trimmed, len(cur)


def post_chat(url, model, messages, max_tokens, sampling, seed=None):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        **NOTHINK,
        **sampling,
    }
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    ch = data["choices"][0]
    msg = ch["message"]
    usage = data.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    return {
        "text": text,
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": ch.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": cached,
        "completion_tokens": usage.get("completion_tokens", 0),
        "elapsed_s": round(dt, 3),
    }


def first_diff(tok, a_text, b_text):
    a_ids = tok.encode(a_text, add_special_tokens=False).ids
    b_ids = tok.encode(b_text, add_special_tokens=False).ids
    for i, (x, y) in enumerate(zip(a_ids, b_ids)):
        if x != y:
            return {"pos": i, "a_id": x, "b_id": y, "a_tok": tok.decode([x]), "b_tok": tok.decode([y]), "a_len": len(a_ids), "b_len": len(b_ids)}
    if len(a_ids) != len(b_ids):
        return {"pos": min(len(a_ids), len(b_ids)), "a_len": len(a_ids), "b_len": len(b_ids)}
    return None


def flush_cache(url, model, tag):
    """Send 5 distinct short requests (> rows=4) to evict idle rows before a cold measurement."""
    for i in range(5):
        post_chat(url, model, [{"role": "user", "content": f"Eviction probe {tag}-{i}: reply with OK."}], 2, EXPLICIT_GREEDY)


def run_suite(args):
    tok = load_tokenizer(args.pkg)
    cfg = json.load(open(os.path.join(args.pkg, "llm_config.json")))
    model = args.model or cfg["model_id"]

    # Build deterministic prompt bank
    prefix_specs = [(p, s) for p in args.p_list for s in args.s_list]
    chunk_specs = [
        ("chunk_2048", 2048, [[2048], [1024, 1024], [1024, 1017, 7], [64, 1984]]),
        ("chunk_4096", 4096, [[4096], [2048, 2048], [1024, 1024, 1024, 1024]]),
        ("chunk_5000", 5000, [[5000], [4096, 904], [2048, 2048, 904]]),
    ]

    plan = {
        "model": model,
        "pkg": os.path.abspath(args.pkg),
        "sampling": {"greedy": EXPLICIT_GREEDY, "sampled": EXPLICIT_SAMPLED, "seeds": args.seeds},
        "prefix_cases": [{"P": p, "S": s} for p, s in prefix_specs],
        "multiturn_idle_row": True,
        "chunk_cases": [{"name": n, "total_tokens": tot, "splits": sp} for n, tot, sp in chunk_specs],
    }

    if args.dry_run:
        # Verify exact token generation on CPU for all boundary sizes
        verified = {}
        for sz in sorted({27, 64, 1023, 1024, 2048, 4096, 5000} | set(args.p_list) | set(args.s_list)):
            _, n = build_exact_token_text(tok, sz, salt=sz)
            verified[sz] = n
            assert n == sz, f"Exact token length mismatch: wanted {sz}, got {n}"
        plan["dry_run_token_lengths_verified"] = verified
        print(json.dumps(plan, indent=2))
        return 0

    if not args.url:
        raise SystemExit("--url is required unless --dry-run is set")

    report = {"plan": plan, "prefix_results": [], "multiturn_idle_row": {}, "chunk_results": [], "passed": True}

    # 1. Plain prefix-reuse checks (cold vs warm hit at P, remainder S)
    for idx, (p_len, s_len) in enumerate(prefix_specs):
        prefix_text, _ = build_exact_token_text(tok, p_len, salt=100 + idx)
        suffix_text, _ = build_exact_token_text(tok, s_len, salt=500 + idx)
        full_prompt = prefix_text + " " + suffix_text + "\nSummarize the final sentence in one line."
        # Cold measurement (evict rows first)
        flush_cache(args.url, model, f"pre-{idx}")
        cold_g = post_chat(args.url, model, [{"role": "user", "content": full_prompt}], args.max_tokens, EXPLICIT_GREEDY)
        # Warm prefix only, then run full prompt
        flush_cache(args.url, model, f"warm-{idx}")
        warm_p = post_chat(args.url, model, [{"role": "user", "content": prefix_text}], 1, EXPLICIT_GREEDY)
        hit_g = post_chat(args.url, model, [{"role": "user", "content": full_prompt}], args.max_tokens, EXPLICIT_GREEDY)
        g_diff = first_diff(tok, cold_g["text"], hit_g["text"])
        seed_diffs = []
        for sd in args.seeds:
            flush_cache(args.url, model, f"sc-{idx}-{sd}")
            c_s = post_chat(args.url, model, [{"role": "user", "content": full_prompt}], args.max_tokens, EXPLICIT_SAMPLED, seed=sd)
            flush_cache(args.url, model, f"sw-{idx}-{sd}")
            post_chat(args.url, model, [{"role": "user", "content": prefix_text}], 1, EXPLICIT_GREEDY)
            h_s = post_chat(args.url, model, [{"role": "user", "content": full_prompt}], args.max_tokens, EXPLICIT_SAMPLED, seed=sd)
            d = first_diff(tok, c_s["text"], h_s["text"])
            if d:
                seed_diffs.append({"seed": sd, "diff": d, "hit_cached": h_s["cached_tokens"]})
        ok = (g_diff is None) and (len(seed_diffs) == 0) and (hit_g["cached_tokens"] > 0)
        if not ok:
            report["passed"] = False
        rec = {
            "P": p_len, "S": s_len, "ok": ok,
            "cold_cached": cold_g["cached_tokens"], "hit_cached": hit_g["cached_tokens"],
            "warm_prefix_tokens": warm_p["prompt_tokens"],
            "greedy_match": g_diff is None, "greedy_diff": g_diff,
            "seed_mismatches": seed_diffs,
        }
        report["prefix_results"].append(rec)
        print(f"[{'PASS' if ok else 'FAIL'}] prefix P={p_len} S={s_len} cached={hit_g['cached_tokens']} greedy={'OK' if g_diff is None else g_diff} seeds_bad={len(seed_diffs)}", flush=True)

    # 2. Multi-turn idle_row control (turn-1 retained decode KV/GDN vs cold prefill of 2-turn history)
    flush_cache(args.url, model, "mt-start")
    u1 = "Explain in three short sentences why tides occur twice per day."
    u2 = "Now list two coastal phenomena affected by those tides."
    t1 = post_chat(args.url, model, [{"role": "user", "content": u1}], 96, EXPLICIT_GREEDY)
    msgs_t2 = [
        {"role": "user", "content": u1},
        {"role": "assistant", "content": t1["content"]},
        {"role": "user", "content": u2},
    ]
    # Immediately send turn 2 while turn 1 is retained in the idle row
    mt_warm = post_chat(args.url, model, msgs_t2, args.max_tokens, EXPLICIT_GREEDY)
    # Evict and send exact same turn-2 conversation cold
    flush_cache(args.url, model, "mt-cold")
    mt_cold = post_chat(args.url, model, msgs_t2, args.max_tokens, EXPLICIT_GREEDY)
    mt_diff = first_diff(tok, mt_cold["text"], mt_warm["text"])
    mt_ok = (mt_diff is None) and (mt_warm["cached_tokens"] > 0) and (mt_cold["cached_tokens"] == 0)
    if not mt_ok:
        report["passed"] = False
    report["multiturn_idle_row"] = {
        "ok": mt_ok,
        "t1_completion_tokens": t1["completion_tokens"],
        "warm_cached": mt_warm["cached_tokens"],
        "cold_cached": mt_cold["cached_tokens"],
        "greedy_match": mt_diff is None,
        "greedy_diff": mt_diff,
    }
    print(f"[{'PASS' if mt_ok else 'FAIL'}] multiturn_idle_row warm_cached={mt_warm['cached_tokens']} cold_cached={mt_cold['cached_tokens']} diff={mt_diff}", flush=True)

    # 3. Chunking / split-invariance checks (2048, 4096, 5000 tokens)
    for cname, total_toks, splits in chunk_specs:
        full_text, _ = build_exact_token_text(tok, total_toks, salt=900 + total_toks)
        full_ids = tok.encode(full_text, add_special_tokens=False).ids
        prompt_suffix = "\nState the primary subject of the final sentence in five words."
        # Reference: cold 1-pass (no warm prefixes)
        flush_cache(args.url, model, f"{cname}-ref")
        ref = post_chat(args.url, model, [{"role": "user", "content": full_text + prompt_suffix}], args.max_tokens, EXPLICIT_GREEDY)
        split_recs = []
        for sp in splits:
            if len(sp) == 1:
                continue
            flush_cache(args.url, model, f"{cname}-{'+'.join(map(str, sp))}")
            cum = 0
            for part in sp[:-1]:
                cum += part
                part_text = tok.decode(full_ids[:cum], skip_special_tokens=False)
                post_chat(args.url, model, [{"role": "user", "content": part_text}], 1, EXPLICIT_GREEDY)
            cand = post_chat(args.url, model, [{"role": "user", "content": full_text + prompt_suffix}], args.max_tokens, EXPLICIT_GREEDY)
            d = first_diff(tok, ref["text"], cand["text"])
            ok = (d is None)
            if not ok:
                report["passed"] = False
            split_recs.append({
                "split": sp, "ok": ok, "cached_tokens": cand["cached_tokens"],
                "greedy_match": d is None, "greedy_diff": d,
            })
            print(f"[{'PASS' if ok else 'FAIL'}] {cname} split={sp} cached={cand['cached_tokens']} diff={d}", flush=True)
        report["chunk_results"].append({"name": cname, "total_tokens": total_toks, "ref_cached": ref["cached_tokens"], "splits": split_recs})

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        open(args.out_json, "w").write(json.dumps(report, indent=2) + "\n")
    print(f"SUMMARY passed={report['passed']} prefix={len(report['prefix_results'])} mt_ok={mt_ok} chunks={len(report['chunk_results'])}", flush=True)
    return 0 if report["passed"] else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg", help="Path to Qwen3.8 Loom package directory")
    ap.add_argument("--url", default=None, help="Running loom-serve base URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--model", default=None, help="Override served model id")
    ap.add_argument("--p-list", type=lambda s: [int(x) for x in s.split(",")], default=[27, 64, 1024, 2048, 4096])
    ap.add_argument("--s-list", type=lambda s: [int(x) for x in s.split(",")], default=[16, 128])
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[101, 202, 303, 404, 505])
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--dry-run", action="store_true")
    sys.exit(run_suite(ap.parse_args()))


if __name__ == "__main__":
    main()

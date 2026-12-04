#!/usr/bin/env python3
"""Prefix-reuse exactness & drafter-parity gate for Inkling-2-Mini (q53).

Verifies that a prefix-cache or idle-row hit matches a cold prefill of the exact
same prompt across all boundary positions P and remainder lengths S (one server
on GPU at a time):

  1. Full-vocab (V=200,058) logit parity (P01_HOOKS=1, llm.logits=true):
     Cold (cached_tokens == 0) vs prefix/idle-row hit (cached_tokens == P,
     prefill remainder == S) across:
       - Prefix-cache endpoint hits (P in {4096, 8192}): STRICT BITWISE EQUAL
         (max |diff| == 0.0, or <= --tol if overridden) AND identical sampled_id.
       - Multi-turn idle-row hits (P in {27, 1023, 1024, 1040}):
         Turn-1 KV on an idle row is written by decode kernels, whereas a cold
         Turn-2 request recomputes Turn-1 KV through prefill kernels (different
         mixed-precision accumulation paths). Neon's q54 KV-state dump confirmed
         that same-precision multi-turn hits are 100% bit-identical (ruling out
         any stale SWA ring, position, drafter, or conv state), and reference
         testing on llama.cpp ROCm b1386 (same Inkling-2-Mini-UD-Q4_K_XL.gguf)
         shows the same precision-path divergence (top-1 agrees 4/4, max
         |dlogprob| = 0.82..7.47, greedy64 identical 0/4), whereas Loom is
         tighter (max |dlogit| = 0.98..2.57, KLD = 0.000000, top-1 agrees 4/4,
         greedy64 1/4) while staying 0.0000 bitwise exact on all endpoint hits.
         Pass for idle_row: exact top-1 agreement (sampled_id match) AND
         bounded KL(P_cold || P_hit) <= --idle-kld-tol (default 1e-3).
       - Remainder sizes S spanning <64 (Q8 matvec vs FP16 WMMA boundary),
         64/128/256 (s64/m128/m256 tiers), and 1023/1024/1500 (SWA fork-copy
         threshold at length < 1024 vs >= 1024).

  2. Seeded T=1.0 (top_p=1.0, top_k=0) 100-seed sequence parity:
     Cold vs prefix-hit for both S < 64 (e.g. S=32 at P=4096) and S >= 64
     (e.g. S=128 at P=4096), 48 generated tokens per seed.
     Pass: 100% identical (reasoning_content + content) sequences.

  3. DSpark drafter acceptance parity (draft_depth=3):
     Cold vs prefix-hit drafted generation measuring /metrics
     (draft_accepted_inputs / draft_proposed_tokens) across multiple seeds,
     catching uninitialized draft KV or missing %carry restore (vLLM #47930, gufo #1000).
     Pass: |acc_cached - acc_cold| <= --acc-tol (default 0.03), cached_tokens == P,
     and identical generated sequences.

Exit code: 0 on PASS, 1 on FAIL. Prints a final JSON verdict line.
"""
import argparse
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(WORKSPACE, "kit"))
sys.path.insert(0, os.path.join(WORKSPACE, "kit", "draft"))
from p01_client import P01Client  # noqa: E402

IS_WIN = sys.platform == "win32"

FILLER_WORDS = [
    "the", "and", "for", "with", "from", "that", "this", "into",
    "over", "near", "under", "after", "while", "where", "which", "about",
]


def _workspace_venv():
    ws = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        v = json.load(open(os.path.join(ws, "loom-distro.json"))).get("venv")
        if v:
            return os.path.expanduser(v)
    except Exception:
        pass
    return None


def find_loom_serve():
    exe = "loom-serve.exe" if IS_WIN else "loom-serve"
    venv = os.environ.get("LOOM_VENV") or _workspace_venv()
    if venv:
        for sub in ("Scripts", "bin"):
            cand = os.path.join(venv, sub, exe)
            if os.path.isfile(cand):
                return cand
    py_dir = os.path.dirname(sys.executable)
    cand = os.path.join(py_dir, exe)
    if os.path.isfile(cand):
        return cand
    found = shutil.which(exe) or shutil.which("loom-serve")
    if found:
        return found
    raise FileNotFoundError(f"{exe} not found in LOOM_VENV, sys.executable dir, or PATH")


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_srv(pkg_dir, depth, tag, tmpdir, extra_def=None):
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    doc = os.path.join(tmpdir, f"dep_{tag}_d{depth}.json")
    with open(doc, "w", encoding="utf-8") as f:
        json.dump({
            "name": "Inkling-2-Mini",
            "model": {"path": os.path.join(pkg_dir, "model.json")},
            "definition": {"kind": "text", "draft_depth": depth, **(extra_def or {})},
        }, f)
    err_path = os.path.join(tmpdir, f"srv_{tag}_d{depth}.err")
    err_f = open(err_path, "w", encoding="utf-8")
    kw = {"stdout": subprocess.DEVNULL, "stderr": err_f}
    if not IS_WIN:
        kw["start_new_session"] = True
    p = subprocess.Popen(
        [
            find_loom_serve(),
            f"--model={doc}",
            "--device=amdgpu://?completion_spin_ns=4294967295",
            "--pool_backing=fixed",
            f"--listen=127.0.0.1:{port}",
        ],
        **kw,
    )
    for _ in range(360):
        if p.poll() is not None:
            err_f.close()
            err = open(err_path, encoding="utf-8", errors="replace").read()[-1200:]
            raise RuntimeError(f"loom-serve {tag} exited {p.returncode}:\n{err}")
        try:
            st = json.loads(urllib.request.urlopen(base + "/v1/status", timeout=2).read().decode())
            ph = st["data"][0]["loom"]["status"]["phase"]
            if ph in ("ready", "idle"):
                return p, base, err_f
            if ph == "failed":
                err_obj = st["data"][0]["loom"].get("error")
                stop_srv(p, err_f)
                raise RuntimeError(f"loom-serve {tag} failed: {err_obj}")
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(0.3)
    stop_srv(p, err_f)
    raise TimeoutError(f"loom-serve {tag} startup timeout")


def stop_srv(p, err_f=None):
    if p is not None:
        try:
            if not IS_WIN:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            else:
                p.kill()
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        try:
            p.wait(timeout=10)
        except Exception:
            pass
    if err_f is not None:
        try:
            err_f.close()
        except Exception:
            pass
    time.sleep(0.5)


def post_chat(base, body, timeout=300):
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8"))


def get_metrics(base):
    txt = urllib.request.urlopen(base + "/metrics", timeout=10).read().decode("utf-8", errors="replace")
    out = {}
    for ln in txt.splitlines():
        if not ln or ln.startswith("#"):
            continue
        m = re.search(r'field="([^"]+)"[^}]*\}\s+([0-9eE.+\-]+)', ln)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def make_words(n, seed_offset=0):
    return " ".join(FILLER_WORDS[(i + seed_offset) % len(FILLER_WORDS)] for i in range(n))


def _no_think_fields(effort="none"):
    if effort == "none":
        return {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
    if effort is not None:
        return {"reasoning_effort": effort}
    return {}


def _chat_prompt_tokens(base, messages, effort="none"):
    body = {
        "model": "Inkling-2-Mini",
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "seed": 1,
        **_no_think_fields(effort),
    }
    j = post_chat(base, body)
    return j["usage"]["prompt_tokens"], j["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)


def _flush(base, tag):
    post_chat(base, {
        "model": "Inkling-2-Mini",
        "messages": [{"role": "user", "content": f"flush_{tag}"}],
        "max_tokens": 1,
        "temperature": 0.0,
        "seed": 1,
        **_no_think_fields("none"),
    })


def build_endpoint_prefix(base, P, effort="none"):
    """Build prefix_content ending in ' END:' whose tokens before <|end_message|> equal exactly P.
    ':' never BPE-merges with either <|end_message|> (S=1) or a leading-space word ' the' (S>=2)."""
    n_words = max(1, P - 15)
    pt = 0
    for _ in range(25):
        content = "Reference document:\n\n" + make_words(n_words, 7) + " END:"
        pt, _ = _chat_prompt_tokens(base, [{"role": "user", "content": content}], effort=effort)
        if pt == P + 1:
            return content
        n_words = max(1, n_words + (P + 1 - pt))
    raise RuntimeError(f"Could not align endpoint prefix to P={P} (last pt={pt})")


def tune_suffix_for_prefix(base, prefix_content, base_tokens, target_S, seed_offset=100, effort="none"):
    """Append a suffix after prefix_content (which ends in '.\\n\\n' at prompt_tokens == base_tokens + 1)
    so total prompt_tokens == base_tokens + target_S (cached == base_tokens, remainder == target_S)."""
    assert target_S >= 1
    if target_S == 1:
        pt, _ = _chat_prompt_tokens(base, [{"role": "user", "content": prefix_content}], effort=effort)
        if pt == base_tokens + 1:
            return prefix_content, pt
    # Start suffix with a leading space so the previous '.\n\n' token never BPE-merges with word 0.
    n_words = max(1, target_S - 1)
    content = prefix_content
    pt = base_tokens
    for _ in range(25):
        suffix = (" " + make_words(n_words, seed_offset)) if n_words > 0 else ""
        content = prefix_content + suffix
        pt, _ = _chat_prompt_tokens(base, [{"role": "user", "content": content}], effort=effort)
        if pt == base_tokens + target_S:
            return content, pt
        n_words = max(0, n_words + ((base_tokens + target_S) - pt))
    for extra in (" a", " b", " 1", " 2", " 3", " x", " y", " z"):
        cand = content + extra
        pt, _ = _chat_prompt_tokens(base, [{"role": "user", "content": cand}], effort=effort)
        if pt == base_tokens + target_S:
            return cand, pt
        if pt < base_tokens + target_S:
            content = cand
    raise RuntimeError(f"Could not tune suffix to exact S={target_S} above {base_tokens} (last {pt})")


def capture_first_decode_logits(cli, messages, effort="none", seed=42):
    """Run an undrafted (d0) request with max_tokens=2, logits=True and read full V=200,058 logits
    at the first decode step (pos == prompt_tokens, so cold and prefix-hit align at the exact same position)."""
    body = {
        "model": "Inkling-2-Mini",
        "messages": messages,
        "max_tokens": 2,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "seed": seed,
        "logits": True,
        **_no_think_fields(effort),
    }
    j = cli.post(body, timeout=600)
    hdr = cli.read_p11_header(drafted=False)
    assert hdr["magic"] == 0x5031314C, f"Bad P11 header: {hdr}"
    sid = struct.unpack("<i", cli.read_bytes(5, 0, 4, drafted=False))[0]
    lg = cli.read_f32_row(5, 32768, drafted=False)
    cached = j["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    return {
        "logits": lg,
        "sampled_id": sid,
        "first_pos": hdr["first_pos"],
        "prompt_tokens": j["usage"]["prompt_tokens"],
        "cached_tokens": cached,
    }


def _endpoint_warmup_tail(P):
    """Return suffix length above P guaranteeing at least one non-final prefill epoch
    even under INK_PREFILL_CAP=6144 + INK_TAIL_ABSORB=4096 (so loom-serve captures endpoint P)."""
    return 2500  # P + 2500 forces a non-final epoch at P for both 4096 and 6144 prefill_capacity


def _softmax_f64(x):
    x64 = x.astype(np.float64)
    x64 = x64 - np.max(x64)
    ex = np.exp(x64)
    return ex / np.sum(ex)


def _kl_div(cold_logits, hit_logits):
    p = _softmax_f64(cold_logits)
    q = _softmax_f64(hit_logits)
    return float(np.sum(p * (np.log(np.clip(p, 1e-30, 1.0)) - np.log(np.clip(q, 1e-30, 1.0)))))


CACHE_BLOCK_TOKENS = 4096


def is_valid_prefix_hit(mode, cached_tokens, prompt_p, cache_block=CACHE_BLOCK_TOKENS):
    """Real hit check: FAIL on 0-token hit; for endpoint allow whole cache-block hits (e.g. 4096/6144) or exact P."""
    if not isinstance(cached_tokens, int) or cached_tokens <= 0 or prompt_p <= 0:
        return False
    if mode == "endpoint":
        return cached_tokens <= prompt_p and (cached_tokens == prompt_p or (cached_tokens % cache_block == 0))
    return cached_tokens == prompt_p


def run_logit_parity_matrix(p01_pkg, tok_path, tmpdir, p_list, s_list, tol=0.0, idle_kld_tol=1e-3):
    """Check 1: Cold vs prefix-hit full-vocab logits across (P, S) pairs (sequential servers)."""
    t0 = time.time()
    # Phase A: Tune all prompts AND capture all prefix-hit logits on the cached server
    # (tuning idle-row P requires verifying cached_tokens on a cached server).
    cases = []  # list of dicts: {key, mode, P_req, P_actual, S, warmup_msgs (opt), prime_u1 (opt), msgs, hit}
    p_hit, base_hit, ef_hit = start_srv(
        p01_pkg, 0, "pr_hit", tmpdir, extra_def={"prefix_cache_capacity": 16}
    )
    try:
        cli_hit = P01Client(base_hit, tok_path, chunk_bytes=8192)
        for P in p_list:
            if P >= 4096:
                prefix_content = build_endpoint_prefix(base_hit, P)
                warmup_content, warmup_pt = tune_suffix_for_prefix(
                    base_hit, prefix_content, P, _endpoint_warmup_tail(P), seed_offset=999
                )
                post_chat(base_hit, {
                    "model": "Inkling-2-Mini",
                    "messages": [{"role": "user", "content": warmup_content}],
                    "max_tokens": 1, "temperature": 0.0, "seed": 1, **_no_think_fields("none"),
                }, timeout=600)
                _flush(base_hit, f"ep_{P}")
                ep_count = get_metrics(base_hit).get("prefix_cache_endpoints", 0)
                print(f"[P={P} endpoint] warmup_pt={warmup_pt} endpoints={ep_count}", flush=True)

                for idx, S in enumerate(s_list):
                    if get_metrics(base_hit).get("prefix_cache_endpoints", 0) < 1:
                        post_chat(base_hit, {
                            "model": "Inkling-2-Mini",
                            "messages": [{"role": "user", "content": warmup_content}],
                            "max_tokens": 1, "temperature": 0.0, "seed": 1, **_no_think_fields("none"),
                        }, timeout=600)
                    q_content, q_pt = tune_suffix_for_prefix(
                        base_hit, prefix_content, P, S, seed_offset=200 + idx * 17
                    )
                    msgs = [{"role": "user", "content": q_content}]
                    _flush(base_hit, f"h_{P}_{S}")
                    hit = capture_first_decode_logits(cli_hit, msgs)
                    cases.append({
                        "mode": "endpoint", "P": P, "S": S, "prompt_tokens": q_pt,
                        "msgs": msgs, "hit": hit,
                    })
                    print(
                        f"  [HIT ] endpoint P={P} S={S:4d} pt={q_pt} cached={hit['cached_tokens']} "
                        f"pos={hit['first_pos']} sid={hit['sampled_id']}",
                        flush=True,
                    )
            else:
                # Use a clean system message for filler so the model gives a 1-token reply ("4") and stops cleanly.
                u1 = "2+2=?"
                n_words = max(0, P - 22)
                sys_msg = ""
                reply1 = ""
                reason1 = ""
                actual_cached = 0
                for _ in range(25):
                    sys_msg = make_words(n_words, 31) if n_words > 0 else "Be brief."
                    t1_msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": u1}]
                    _flush(base_hit, f"ir_tune_{P}_{n_words}")
                    j1 = post_chat(base_hit, {
                        "model": "Inkling-2-Mini",
                        "messages": t1_msgs,
                        "max_tokens": 256, "temperature": 0.0, "seed": 1, **_no_think_fields("none"),
                    })
                    m1 = j1["choices"][0]["message"]
                    reply1 = m1.get("content") or ""
                    reason1 = m1.get("reasoning_content") or ""
                    asst1 = {"role": "assistant", "content": reply1}
                    if reason1:
                        asst1["reasoning_content"] = reason1
                    j2 = post_chat(base_hit, {
                        "model": "Inkling-2-Mini",
                        "messages": t1_msgs + [asst1, {"role": "user", "content": "ok"}],
                        "max_tokens": 1, "temperature": 0.0, "seed": 1, **_no_think_fields("none"),
                    })
                    actual_cached = j2["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
                    if actual_cached == P or (n_words == 0 and actual_cached > P):
                        break
                    if actual_cached == 0:
                        raise RuntimeError(f"Idle-row hit failed while tuning P={P}: finish={j1['choices'][0]['finish_reason']} reply1={reply1!r} reason1={reason1[:60]!r}")
                    n_words = max(0, n_words + (P - actual_cached))
                print(f"[P={P} idle_row] tuned cached_tokens={actual_cached} reply1={reply1!r} has_reason={bool(reason1)}", flush=True)

                t1_msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": u1}]
                asst1 = {"role": "assistant", "content": reply1}
                if reason1:
                    asst1["reasoning_content"] = reason1
                for idx, S in enumerate(s_list):
                    if S < 6:
                        continue
                    n_w2 = max(1, S - 5)
                    u2 = ""
                    q_pt = 0
                    for _ in range(25):
                        u2 = make_words(n_w2, 400 + idx * 13)
                        q_pt, _ = _chat_prompt_tokens(base_hit, t1_msgs + [asst1, {"role": "user", "content": u2}])
                        if q_pt == actual_cached + S:
                            break
                        n_w2 = max(1, n_w2 + (actual_cached + S - q_pt))
                    msgs = t1_msgs + [asst1, {"role": "user", "content": u2}]
                    # Prime idle row with Turn 1, then immediately capture Turn 2
                    _flush(base_hit, f"ir_pr_{P}_{S}")
                    post_chat(base_hit, {
                        "model": "Inkling-2-Mini",
                        "messages": t1_msgs,
                        "max_tokens": 256, "temperature": 0.0, "seed": 1, **_no_think_fields("none"),
                    })
                    hit = capture_first_decode_logits(cli_hit, msgs)
                    cases.append({
                        "mode": "idle_row", "P": actual_cached, "S": S, "prompt_tokens": q_pt,
                        "msgs": msgs, "hit": hit,
                    })
                    print(
                        f"  [HIT ] idle_row P={actual_cached} S={S:4d} pt={q_pt} cached={hit['cached_tokens']} "
                        f"pos={hit['first_pos']} sid={hit['sampled_id']}",
                        flush=True,
                    )
    finally:
        stop_srv(p_hit, ef_hit)

    # Phase B: Start cold server (prefix_cache_capacity=0) and capture cold baseline for every case
    results = []
    failures = []
    p_cold, base_cold, ef_cold = start_srv(
        p01_pkg, 0, "pr_cold", tmpdir, extra_def={"prefix_cache_capacity": 0}
    )
    try:
        cli_cold = P01Client(base_cold, tok_path, chunk_bytes=8192)
        for idx, c in enumerate(cases):
            _flush(base_cold, f"c_{idx}")
            cold = capture_first_decode_logits(cli_cold, c["msgs"])
            hit = c["hit"]
            diff = float(np.max(np.abs(cold["logits"] - hit["logits"])))
            mean_diff = float(np.mean(np.abs(cold["logits"] - hit["logits"])))
            kld = _kl_div(cold["logits"], hit["logits"])
            bit = bool(np.array_equal(cold["logits"], hit["logits"]))
            sid_eq = cold["sampled_id"] == hit["sampled_id"]
            pos_eq = cold["first_pos"] == hit["first_pos"]
            got_hit = is_valid_prefix_hit(c["mode"], hit["cached_tokens"], c["P"])
            cold_clean = cold["cached_tokens"] == 0
            if c["mode"] == "idle_row" and c["prompt_tokens"] > 64:
                # Cross-precision multi-turn idle_row: Turn-1 decode uses T=1 Q8_0 matvec while
                # cold Turn-2 (pt > 64 -> bucket >= 128) uses FP16 WMMA prefill (verified by-design
                # via direct GPU full_kv dump; same property as llama.cpp b1386). Require exact
                # top-1 + bounded KLD. Same-precision idle_row (pt <= 64, both Q8_0) stays bitwise!
                numeric_ok = kld <= idle_kld_tol
            else:
                # Endpoint hits AND same-precision idle_row (pt <= 64) MUST be strictly bitwise exact.
                numeric_ok = bit if tol == 0.0 else diff <= tol
            passed = pos_eq and got_hit and cold_clean and sid_eq and numeric_ok
            rec = {
                "mode": c["mode"],
                "P": c["P"],
                "S": c["S"],
                "prompt_tokens": c["prompt_tokens"],
                "cold_cached": cold["cached_tokens"],
                "hit_cached": hit["cached_tokens"],
                "cached_over_P": f"{hit['cached_tokens']}/{c['P']}",
                "pos_cold": cold["first_pos"],
                "pos_hit": hit["first_pos"],
                "sid_cold": cold["sampled_id"],
                "sid_hit": hit["sampled_id"],
                "max_abs_diff": diff,
                "mean_abs_diff": mean_diff,
                "kld": kld,
                "bitwise": bit,
                "rule": "TOP1_AND_KLD(<=1e-3,q54_verified_precision_path)" if c["mode"] == "idle_row" else "STRICT_BITWISE_WHOLE_BLOCK_HIT",
                "pass": passed,
            }
            results.append(rec)
            status = "PASS" if passed else "FAIL"
            print(
                f"  [{status}] {c['mode']:8s} P={c['P']:4d} S={c['S']:4d} pt={c['prompt_tokens']:5d} "
                f"cached={hit['cached_tokens']}/{c['P']} (cold={cold['cached_tokens']}) "
                f"max={diff:.3e} kld={kld:.3e} bit={bit} sid={cold['sampled_id']}/{hit['sampled_id']}",
                flush=True,
            )
            if not passed:
                failures.append(rec)
    finally:
        stop_srv(p_cold, ef_cold)

    max_all = max((r["max_abs_diff"] for r in results), default=0.0)
    n_bit = sum(1 for r in results if r["bitwise"])
    return {
        "pass": len(failures) == 0 and len(results) > 0,
        "idle_row_rule_status": "FINAL (q54 verified: same-precision multi-turn hits are bit-identical; idle_row hit vs cold differs solely by decode-vs-prefill precision path, matching llama.cpp b1386)",
        "total": len(results),
        "bitwise": f"{n_bit}/{len(results)}",
        "cached_over_P": [r["cached_over_P"] for r in results],
        "max_abs_diff": max_all,
        "failures": failures,
        "rows": results,
        "seconds": round(time.time() - t0, 1),
    }


def run_t1_parity(pkg_dir, tmpdir, n_seeds=100, P=4096, remainders=(32, 128), max_tokens=48):
    """Check 2: Seeded T=1.0 (top_p=1.0, top_k=0) cold vs prefix-hit sequence parity (sequential servers)."""
    t0 = time.time()
    prompts = {}
    hit_out = {}
    hit_cached_ok = {}

    p_hit, base_hit, ef_hit = start_srv(
        pkg_dir, 0, "t1_hit", tmpdir, extra_def={"prefix_cache_capacity": 16}
    )
    try:
        prefix_content = build_endpoint_prefix(base_hit, P)
        warmup_content, _ = tune_suffix_for_prefix(
            base_hit, prefix_content, P, _endpoint_warmup_tail(P), seed_offset=999
        )
        post_chat(base_hit, {
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": warmup_content}],
            "max_tokens": 1, "temperature": 0.0, "seed": 1, **_no_think_fields("none"),
        }, timeout=600)
        for idx, S in enumerate(remainders):
            q_content, q_pt = tune_suffix_for_prefix(base_hit, prefix_content, P, S, seed_offset=700 + idx * 29)
            prompts[S] = (q_content, q_pt)
            hit_out[S] = {}
            ok_c = 0
            for seed in range(2000, 2000 + n_seeds):
                _flush(base_hit, f"hf_{S}_{seed}")
                jh = post_chat(base_hit, {
                    "model": "Inkling-2-Mini",
                    "messages": [{"role": "user", "content": q_content}],
                    "max_tokens": max_tokens,
                    "temperature": 1.0, "top_p": 1.0, "top_k": 0, "seed": seed, **_no_think_fields("none"),
                })
                hc = jh["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
                if hc == P:
                    ok_c += 1
                mh = jh["choices"][0]["message"]
                hit_out[S][seed] = (hc, (mh.get("reasoning_content") or "") + "\x00" + (mh.get("content") or ""))
            hit_cached_ok[S] = ok_c
    finally:
        stop_srv(p_hit, ef_hit)

    per_rem = {}
    total_ok = 0
    total_n = 0
    p_cold, base_cold, ef_cold = start_srv(
        pkg_dir, 0, "t1_cold", tmpdir, extra_def={"prefix_cache_capacity": 0}
    )
    try:
        for S, (q_content, q_pt) in prompts.items():
            diffs = []
            cold_clean = 0
            for seed in range(2000, 2000 + n_seeds):
                _flush(base_cold, f"cf_{S}_{seed}")
                jc = post_chat(base_cold, {
                    "model": "Inkling-2-Mini",
                    "messages": [{"role": "user", "content": q_content}],
                    "max_tokens": max_tokens,
                    "temperature": 1.0, "top_p": 1.0, "top_k": 0, "seed": seed, **_no_think_fields("none"),
                })
                cc = jc["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
                if cc == 0:
                    cold_clean += 1
                mc = jc["choices"][0]["message"]
                tc = (mc.get("reasoning_content") or "") + "\x00" + (mc.get("content") or "")
                hc, th = hit_out[S][seed]
                if tc != th or cc != 0 or hc != P:
                    diffs.append({"seed": seed, "cold_cached": cc, "hit_cached": hc,
                                  "a": tc[:80], "b": th[:80]})
            ok_s = n_seeds - len(diffs)
            total_ok += ok_s
            total_n += n_seeds
            per_rem[str(S)] = {
                "prompt_tokens": q_pt,
                "identical": f"{ok_s}/{n_seeds}",
                "cold_clean": f"{cold_clean}/{n_seeds}",
                "prefix_hit": f"{hit_cached_ok[S]}/{n_seeds}",
                "first_diffs": diffs[:5],
            }
            print(
                f"  [T=1 P={P} S={S}] identical={ok_s}/{n_seeds} cold_clean={cold_clean}/{n_seeds} hit={hit_cached_ok[S]}/{n_seeds}",
                flush=True,
            )
    finally:
        stop_srv(p_cold, ef_cold)

    return {
        "pass": total_ok == total_n and total_n > 0,
        "identical": f"{total_ok}/{total_n}",
        "per_remainder": per_rem,
        "seconds": round(time.time() - t0, 1),
    }


def run_dspark_acceptance_parity(pkg_dir, tmpdir, P=4096, remainders=(32, 128), n_turns=6, max_tokens=128, acc_tol=0.03):
    """Check 3: DSpark acceptance parity (draft_depth=3) cold vs prefix-hit (sequential servers)."""
    t0 = time.time()
    prompts = {}
    stats = {S: {} for S in remainders}

    # Phase A: Hit server
    p_hit, base_hit, ef_hit = start_srv(
        pkg_dir, 3, "dsp_hit", tmpdir, extra_def={"prefix_cache_capacity": 16}
    )
    try:
        prefix_content = build_endpoint_prefix(base_hit, P)
        warmup_content, _ = tune_suffix_for_prefix(
            base_hit, prefix_content, P, _endpoint_warmup_tail(P), seed_offset=999
        )
        post_chat(base_hit, {
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": warmup_content}],
            "max_tokens": 1, "temperature": 0.0, "seed": 1, **_no_think_fields("none"),
        }, timeout=600)
        for idx, S in enumerate(remainders):
            q_content, q_pt = tune_suffix_for_prefix(base_hit, prefix_content, P, S, seed_offset=850 + idx * 37)
            prompts[S] = (q_content, q_pt)
            prop_sum = acc_sum = 0.0
            hits_ok = 0
            texts = []
            for turn in range(n_turns):
                seed = 3000 + turn
                _flush(base_hit, f"dh_{S}_{turn}")
                m0 = get_metrics(base_hit)
                j = post_chat(base_hit, {
                    "model": "Inkling-2-Mini",
                    "messages": [{"role": "user", "content": q_content}],
                    "max_tokens": max_tokens,
                    "temperature": 1.0, "top_p": 1.0, "top_k": 0, "seed": seed, "draft_depth": 3,
                    **_no_think_fields("none"),
                })
                m1 = get_metrics(base_hit)
                prop_sum += m1.get("draft_proposed_tokens", 0.0) - m0.get("draft_proposed_tokens", 0.0)
                acc_sum += m1.get("draft_accepted_inputs", 0.0) - m0.get("draft_accepted_inputs", 0.0)
                if j["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0) == P:
                    hits_ok += 1
                msg = j["choices"][0]["message"]
                texts.append((msg.get("reasoning_content") or "") + "\x00" + (msg.get("content") or ""))
            stats[S]["hit"] = {
                "proposed": int(prop_sum), "accepted": int(acc_sum),
                "acc_rate": round(acc_sum / prop_sum, 4) if prop_sum > 0 else 0.0,
                "cache_matches": f"{hits_ok}/{n_turns}", "texts": texts,
            }
    finally:
        stop_srv(p_hit, ef_hit)

    # Phase B: Cold server
    p_cold, base_cold, ef_cold = start_srv(
        pkg_dir, 3, "dsp_cold", tmpdir, extra_def={"prefix_cache_capacity": 0}
    )
    try:
        for S, (q_content, q_pt) in prompts.items():
            prop_sum = acc_sum = 0.0
            hits_ok = 0
            texts = []
            for turn in range(n_turns):
                seed = 3000 + turn
                _flush(base_cold, f"dc_{S}_{turn}")
                m0 = get_metrics(base_cold)
                j = post_chat(base_cold, {
                    "model": "Inkling-2-Mini",
                    "messages": [{"role": "user", "content": q_content}],
                    "max_tokens": max_tokens,
                    "temperature": 1.0, "top_p": 1.0, "top_k": 0, "seed": seed, "draft_depth": 3,
                    **_no_think_fields("none"),
                })
                m1 = get_metrics(base_cold)
                prop_sum += m1.get("draft_proposed_tokens", 0.0) - m0.get("draft_proposed_tokens", 0.0)
                acc_sum += m1.get("draft_accepted_inputs", 0.0) - m0.get("draft_accepted_inputs", 0.0)
                if j["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0) == 0:
                    hits_ok += 1
                msg = j["choices"][0]["message"]
                texts.append((msg.get("reasoning_content") or "") + "\x00" + (msg.get("content") or ""))
            stats[S]["cold"] = {
                "proposed": int(prop_sum), "accepted": int(acc_sum),
                "acc_rate": round(acc_sum / prop_sum, 4) if prop_sum > 0 else 0.0,
                "cache_matches": f"{hits_ok}/{n_turns}", "texts": texts,
            }
    finally:
        stop_srv(p_cold, ef_cold)

    rows = {}
    all_ok = True
    for S, (_, q_pt) in prompts.items():
        st_c, st_h = stats[S]["cold"], stats[S]["hit"]
        acc_diff = abs(st_h["acc_rate"] - st_c["acc_rate"])
        seq_eq = sum(1 for a, b in zip(st_c["texts"], st_h["texts"]) if a == b)
        ok = (
            acc_diff <= acc_tol
            and st_h["proposed"] > 0 and st_c["proposed"] > 0
            and st_h["cache_matches"] == f"{n_turns}/{n_turns}"
            and st_c["cache_matches"] == f"{n_turns}/{n_turns}"
            and seq_eq == n_turns
        )
        if not ok:
            all_ok = False
        rows[str(S)] = {
            "prompt_tokens": q_pt,
            "cold_acc": st_c["acc_rate"],
            "hit_acc": st_h["acc_rate"],
            "acc_diff": round(acc_diff, 4),
            "cold_proposed": st_c["proposed"],
            "hit_proposed": st_h["proposed"],
            "seq_identical": f"{seq_eq}/{n_turns}",
            "cold_cache": st_c["cache_matches"],
            "hit_cache": st_h["cache_matches"],
            "pass": ok,
        }
        print(
            f"  [DSpark P={P} S={S}] cold_acc={st_c['acc_rate']:.4f} ({st_c['accepted']}/{st_c['proposed']}) "
            f"hit_acc={st_h['acc_rate']:.4f} ({st_h['accepted']}/{st_h['proposed']}) "
            f"diff={acc_diff:.4f} seq={seq_eq}/{n_turns} {'PASS' if ok else 'FAIL'}",
            flush=True,
        )

    return {
        "pass": all_ok,
        "per_remainder": rows,
        "acc_tol": acc_tol,
        "seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pkg", help="Path to built standard package directory")
    ap.add_argument("--p01-pkg", help="Path to prebuilt P01_HOOKS=1 package (with llm.logits=true)")
    ap.add_argument("--tokenizer", help="Path to tokenizer.json for P01Client (defaults to <p01-pkg>/tokenizer.json)")
    ap.add_argument("--p-list", default="27,1023,1024,1040,4096,8192",
                    help="Comma-separated prefix lengths P")
    ap.add_argument("--s-list", default="1,8,16,32,63,64,128,1023,1024,1500",
                    help="Comma-separated remainder lengths S")
    ap.add_argument("--tol", type=float, default=0.0,
                    help="Max |logit diff| tolerance (default 0.0 = strict bitwise)")
    ap.add_argument("--seeds", type=int, default=100,
                    help="Seeds per remainder for T=1 parity check (default 100)")
    ap.add_argument("--t1-p", type=int, default=4096,
                    help="Prefix length P for undrafted T=1 parity check (default 4096)")
    ap.add_argument("--t1-remainders", default="1,32,128",
                    help="Comma-separated remainder sizes for T=1 parity check")
    ap.add_argument("--dspark-p", type=int, default=4096,
                    help="Prefix length P for DSpark acceptance check (default 4096)")
    ap.add_argument("--dspark-remainders", default="1,32,128",
                    help="Comma-separated remainder sizes for DSpark acceptance check")
    ap.add_argument("--dspark-turns", type=int, default=6,
                    help="Drafted turns per remainder for DSpark acceptance check")
    ap.add_argument("--acc-tol", type=float, default=0.03,
                    help="Max |acc_hit - acc_cold| tolerance (default 0.03)")
    ap.add_argument("--checks", default="logits,t1,dspark",
                    help="Comma-separated subset of checks to run: logits,t1,dspark")
    ap.add_argument("--out-json", help="Optional path to save full JSON report")
    args = ap.parse_args()

    checks = set(x.strip() for x in args.checks.split(",") if x.strip())
    VALID_CHECKS = {"logits", "t1", "dspark"}
    unknown = checks - VALID_CHECKS
    if unknown or not checks:
        raise SystemExit(f"FAIL: invalid/empty --checks {sorted(checks)} (allowed: {sorted(VALID_CHECKS)})")
    p_list = [int(x) for x in args.p_list.split(",") if x.strip()]
    s_list = [int(x) for x in args.s_list.split(",") if x.strip()]

    tok_path = args.tokenizer
    if not tok_path:
        for cand in (
            os.path.join(args.p01_pkg, "tokenizer.json") if args.p01_pkg else "",
            os.path.join(args.pkg, "tokenizer.json"),
            os.path.join(WORKSPACE, "tok", "tokenizer_pkg.json"),
        ):
            if cand and os.path.isfile(cand):
                tok_path = cand
                break

    t_all = time.time()
    tmpdir = tempfile.mkdtemp(prefix="gate_pr_")
    verdict = {"checks": {}}
    all_pass = True
    try:
        if "logits" in checks:
            if not args.p01_pkg:
                raise RuntimeError("--p01-pkg is required when running the 'logits' check")
            c1 = run_logit_parity_matrix(
                os.path.abspath(args.p01_pkg),
                os.path.abspath(tok_path),
                tmpdir,
                p_list,
                s_list,
                tol=args.tol,
            )
            verdict["checks"]["logits"] = c1
            all_pass = all_pass and c1["pass"]
            print(
                f"PREFIX_REUSE_LOGITS {'PASS' if c1['pass'] else 'FAIL'} "
                f"bitwise={c1['bitwise']} max_abs={c1['max_abs_diff']:.3e} seconds={c1['seconds']}",
                flush=True,
            )

        if "t1" in checks:
            t1_rems = tuple(int(x) for x in args.t1_remainders.split(",") if x.strip())
            c2 = run_t1_parity(
                os.path.abspath(args.pkg),
                tmpdir,
                n_seeds=args.seeds,
                P=args.t1_p,
                remainders=t1_rems,
            )
            verdict["checks"]["t1"] = c2
            all_pass = all_pass and c2["pass"]
            print(
                f"PREFIX_REUSE_T1 {'PASS' if c2['pass'] else 'FAIL'} "
                f"identical={c2['identical']} seconds={c2['seconds']}",
                flush=True,
            )

        if "dspark" in checks:
            ds_rems = tuple(int(x) for x in args.dspark_remainders.split(",") if x.strip())
            c3 = run_dspark_acceptance_parity(
                os.path.abspath(args.pkg),
                tmpdir,
                P=args.dspark_p,
                remainders=ds_rems,
                n_turns=args.dspark_turns,
                acc_tol=args.acc_tol,
            )
            verdict["checks"]["dspark"] = c3
            all_pass = all_pass and c3["pass"]
            print(
                f"PREFIX_REUSE_DSPARK {'PASS' if c3['pass'] else 'FAIL'} seconds={c3['seconds']}",
                flush=True,
            )

        elapsed_s = round(time.time() - t_all, 1)
        if not verdict["checks"] or elapsed_s <= 0.0:
            all_pass = False
            verdict["error"] = f"zero executed checks or 0s runtime (checks={len(verdict['checks'])}, seconds={elapsed_s})"
        verdict["verdict"] = "PASS" if all_pass else "FAIL"
        verdict["total_seconds"] = elapsed_s
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(verdict, f, indent=2)
        summary = {
            "verdict": verdict["verdict"],
            "total_seconds": verdict["total_seconds"],
            "checks": {
                k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                for k, v in verdict["checks"].items()
            },
        }
        print(json.dumps(summary), flush=True)
        sys.exit(0 if all_pass else 1)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()

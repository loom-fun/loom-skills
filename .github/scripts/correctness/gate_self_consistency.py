#!/usr/bin/env python3
"""Self-consistency correctness gate for Inkling-2-Mini (Option A, user decision 2026-11-24).

Runs two deterministic checks on a built package PKG (using --kit SRC_KIT for the P01_HOOKS build):
  Check 2 (Backstop, fast-fail on real PKG):
    Seeded T=1.0 (top_p=1.0, top_k=0) exact-sequence parity, 2 prompts x 50 seeds (1000..1049),
    48 tokens: true undrafted d0 (deployment draft_depth=0) vs drafted d3 (draft_depth=3).
    Pass = 100/100 identical sequences (0 divergences).
  Check 1 (Primary, full-vocab V=200,058 logit parity on P01_HOOKS=1 build of --kit):
    Builds a temporary P01_HOOKS=1 readback package from SRC_KIT with llm.logits=true, reads back
    full 200,058-vocab greedy logits for d0 vs d1 and d3 at all boundary positions:
      short (27, 31, 48), 1k FULL page boundary (1023, 1024), 1k SWA ring wrap (1039, 1040),
      4k decode crossing 4096 (4096), and 4k 2-chunk prefill 4096+6 (4103).
    Pass = bitwise equal or max |diff| <= 1e-5 AND identical sampled_id on every position.

  Check 3 (--dirty / --dirty-only, history independence, opt-in):
    One ~32k-token undrafted request (T=0 seed 7 and T=1 seed 42, 96 tokens) on a fresh server vs the same request
    right after an unrelated ~8k request on the same server vs a fresh server with prefix_cache_capacity=0.
    Pass = identical outputs in all three. A fresh-only gate cannot see races or stale reads that depend on what the
    server ran before or on epoch timing.

Exit code: 0 on PASS, 1 on FAIL. Prints a final JSON verdict line.
"""
import argparse
import concurrent.futures
import glob
import json
import os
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

# Import P01Client from workspace kit (works even when --kit is an older snapshot like t35)
sys.path.insert(0, os.path.join(WORKSPACE, "kit"))
sys.path.insert(0, os.path.join(WORKSPACE, "kit", "draft"))
from p01_client import P01Client  # noqa: E402
from gen_p01_hooks import VERIFY_DATA_OFF  # noqa: E402

UNIT = "The quick brown fox jumped over the lazy sleeping hound near the old stone bridge beside the river valley. "
P_SHORT = "Write a short paragraph about the history of the printing press."
P_CODE = "Write a Python function that checks whether a string is a palindrome."


def _workspace_venv():
    cfg_path = os.path.join(WORKSPACE, "loom-distro.json")
    try:
        v = json.load(open(cfg_path)).get("venv")
        if v:
            return os.path.expanduser(v)
    except Exception:
        pass
    v03 = os.path.expanduser("~/loom/.venv03")
    return v03 if os.path.isdir(v03) else os.path.expanduser("~/loom/.venv")


def find_loom_serve():
    venv = os.environ.get("LOOM_VENV") or _workspace_venv()
    cand = os.path.join(venv, "bin", "loom-serve")
    if os.path.isfile(cand):
        return cand
    found = shutil.which("loom-serve")
    if found:
        return found
    raise FileNotFoundError(f"loom-serve not found in LOOM_VENV ({venv}) or PATH")


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def shipped_draft_depth(pkg_dir, default=3):
    try:
        mj = json.load(open(os.path.join(pkg_dir, "model.json")))
        pr = (mj.get("presets") or {}).get("chat") or {}
        d = int((pr.get("execution") or {}).get("draft_depth") or default)
        return d if d > 0 else default
    except Exception:
        return default


def start_srv(pkg_dir, depth, tag, tmpdir, extra_def=None):
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    doc = os.path.join(tmpdir, f"dep_{tag}_d{depth}.json")
    with open(doc, "w") as f:
        json.dump({
            "name": "Inkling-2-Mini",
            "model": {"path": os.path.join(pkg_dir, "model.json")},
            "definition": {"kind": "text", "draft_depth": depth, **(extra_def or {})},
        }, f)
    err_path = os.path.join(tmpdir, f"srv_{tag}_d{depth}.err")
    p = subprocess.Popen(
        [find_loom_serve(), f"--model={doc}", "--device=amdgpu://?completion_spin_ns=4294967295",
         "--pool_backing=fixed", f"--listen=127.0.0.1:{port}"],
        stdout=subprocess.DEVNULL, stderr=open(err_path, "w"), start_new_session=True,
    )
    for _ in range(300):
        if p.poll() is not None:
            err = open(err_path).read()[-800:]
            raise RuntimeError(f"loom-serve {tag} exited {p.returncode}:\n{err}")
        try:
            st = json.loads(urllib.request.urlopen(base + "/v1/status", timeout=2).read().decode())
            ph = st["data"][0]["loom"]["status"]["phase"]
            if ph in ("ready", "idle"):
                return p, base
            if ph == "failed":
                err_obj = st["data"][0]["loom"].get("error")
                stop_srv(p)
                raise RuntimeError(f"loom-serve {tag} failed: {err_obj}")
        except RuntimeError:
            raise
        except Exception:
            pass
        time.sleep(0.3)
    stop_srv(p)
    raise TimeoutError(f"loom-serve {tag} startup timeout")


def stop_srv(p):
    if p is None:
        return
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass
    try:
        p.wait(timeout=10)
    except Exception:
        pass
    time.sleep(0.3)


def post_chat(base, body, timeout=300):
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode())


def run_t1_backstop(pkg_dir, tmpdir, n_seeds=50, concurrency=2):
    """Check 2: 2 prompts x n_seeds seeded T=1.0 exact-sequence check, d0 vs d3 on the real package.
    With concurrency=2, each pair is <=60 prompt tokens (<64 prefill threshold) so results stay identical to c=1 at ~1.8x speed."""
    t0 = time.time()
    prompts = [
        ("prose", P_SHORT, "none"),
        ("code", P_CODE, None),
    ]
    out = {}
    ship_d = shipped_draft_depth(pkg_dir, 3)
    for depth, tag in ((0, "d0"), (ship_d, "d3")):
        p, base = start_srv(pkg_dir, depth, f"t1_{tag}", tmpdir)
        try:
            def _one(args):
                cls, text, effort, seed = args
                body = {
                    "model": "Inkling-2-Mini",
                    "messages": [{"role": "user", "content": text}],
                    "max_tokens": 48,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": 0,
                    "seed": seed,
                }
                if effort:
                    body["reasoning_effort"] = effort
                if depth:
                    body["draft_depth"] = depth
                j = post_chat(base, body)
                m = j["choices"][0]["message"]
                return (cls, seed), (m.get("reasoning_content") or "", m.get("content") or "")

            rows = {}
            c1_rows = {}
            for cls, text, effort in prompts:
                tasks = [(cls, text, effort, seed) for seed in range(1000, 1000 + n_seeds)]
                if concurrency <= 1:
                    for t in tasks:
                        k, v = _one(t)
                        rows[k] = v
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                        for k, v in ex.map(_one, tasks):
                            rows[k] = v
                    if depth == 0:
                        # q50 c=1 vs c=2 invariance backstop: short pairs (<=60 tok) must match solo c=1 bitwise.
                        for seed in range(1000, min(1000 + n_seeds, 1008)):
                            k, v = _one((cls, text, effort, seed))
                            c1_rows[k] = v
            out[tag] = rows
            if depth == 0 and c1_rows:
                out["d0_c1"] = c1_rows
        finally:
            stop_srv(p)
    ks = sorted(out["d0"])
    diffs = [k for k in ks if out["d0"][k] != out["d3"][k]]
    c1_ref = out.get("d0_c1") or {}
    c1_diffs = [k for k in sorted(c1_ref) if out["d0"][k] != c1_ref[k] or out["d3"][k] != c1_ref[k]]
    dt = round(time.time() - t0, 1)
    ok = len(diffs) == 0 and len(c1_diffs) == 0
    return {
        "pass": ok,
        "identical": f"{len(ks) - len(diffs)}/{len(ks)}",
        "n_diffs": len(diffs),
        "first_diffs": diffs[:5],
        "c1_vs_c2_identical": f"{len(c1_ref) - len(c1_diffs)}/{len(c1_ref)}" if c1_ref else "n/a",
        "c1_vs_c2_diffs": c1_diffs[:5],
        "seconds": dt,
    }


def _corpus(globs, n_chars):
    text = ""
    for g in globs:
        for f in sorted(glob.glob(os.path.join(WORKSPACE, g))):
            text += open(f, encoding="utf-8", errors="replace").read() + "\n\n"
            if len(text) >= n_chars:
                return text[:n_chars]
    reps = n_chars // max(1, len(text)) + 1
    return (text * reps)[:n_chars] if text else (UNIT * (n_chars // len(UNIT) + 1))[:n_chars]


def run_dirty_server(pkg_dir, tmpdir, long_chars=110000, hist_chars=30000, max_tokens=96):
    """Check 3 (history independence): the same long undrafted request must give the same tokens on a fresh server,
    right after an unrelated long request on the same server (no pause), and on a fresh server with the prefix cache
    off (prefix_cache_capacity=0, which moves the timing of every epoch). Greedy T=0 and seeded T=1.
    Catches races and stale-workspace reads that a fresh server hides: 2026-11-30 claude_qualityT21, a 32k undrafted
    request diverged after an 8k request (seeds 42/43, 5 distinct texts in 7 runs) while a fresh server was 3/3 exact."""
    t0 = time.time()
    long_txt = _corpus(["*.md", "research_community/*.md"], long_chars) + "\n\nWrite a long, detailed essay discussing the documentation above."
    hist_txt = _corpus(["kit/gen_llm.py", "kit/build.py"], hist_chars) + "\n\nWrite a new Python helper function for the code above that validates its inputs."

    def ask(base, txt, temp, seed, think=False, mt=max_tokens):
        body = {"model": "Inkling-2-Mini", "messages": [{"role": "user", "content": txt}], "max_tokens": mt,
                "temperature": temp, "top_p": 1.0, "top_k": 0, "seed": seed,
                "chat_template_kwargs": {"enable_thinking": think}}
        j = post_chat(base, body, timeout=1800)
        m = j["choices"][0]["message"]
        return (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or ""), j["usage"]["prompt_tokens"]

    runs = {}
    plan = [
        ("fresh", None, False),            # reference: first request on a fresh server
        ("after_history", None, True),     # unrelated long request first, then the long request with no pause
        ("prefix_cache_off", {"prefix_cache_capacity": 0}, False),
    ]
    ptok = None
    for tag, extra, history in plan:
        p, base = start_srv(pkg_dir, 0, f"dirty_{tag}", tmpdir, extra_def=extra)
        try:
            if history:
                ask(base, hist_txt, 1.0, 44, think=True, mt=64)
            out = {}
            for temp, seed in ((0.0, 7), (1.0, 42)):
                out[(temp, seed)], ptok = ask(base, long_txt, temp, seed)
            runs[tag] = out
        finally:
            stop_srv(p)
    ref = runs["fresh"]
    diffs = [(tag, k) for tag in runs if tag != "fresh" for k in ref if runs[tag][k] != ref[k]]
    return {"pass": not diffs, "prompt_tokens": ptok, "diffs": [f"{t}:T={k[0]}:seed={k[1]}" for t, k in diffs],
            "seconds": round(time.time() - t0, 1)}


def find_drafter(pkg_dir):
    cands = sorted(glob.glob(os.path.join(pkg_dir, "parameter", "dspark*.gguf")))
    if cands:
        return os.path.realpath(cands[0])
    # Fallback relative to workspace
    fb = os.path.realpath(os.path.join(WORKSPACE, "..", "..", "models", "Inkling-2-Mini-GGUF-new", "dspark-Inkling-2-Mini-Q8_0.gguf"))
    if os.path.isfile(fb):
        return fb
    raise FileNotFoundError(f"Could not locate dspark drafter gguf from {pkg_dir}/parameter/")


def build_p01_pkg(kit_dir, ref_pkg, tmpdir):
    """Build a temporary P01_HOOKS=1 readback package from kit_dir with llm.logits=true."""
    if not os.path.isfile(os.path.join(kit_dir, "draft", "gen_p01_readback_ir.py")):
        raise RuntimeError(f"kit at {kit_dir} lacks draft/gen_p01_readback_ir.py (q32 readback)")
    p01_pkg = os.path.join(tmpdir, "pkg_p01")
    drafter = find_drafter(ref_pkg)
    tok = os.path.join(WORKSPACE, "tok", "tokenizer_pkg.json")
    cfg = os.path.join(WORKSPACE, "cfg.json")
    env = dict(os.environ, P01_HOOKS="1")
    cmd = [
        sys.executable, os.path.join(kit_dir, "build.py"),
        cfg, p01_pkg,
        "--tokenizer", tok,
        "--context", "262144", "--prefill", "4096",
        "--drafter", drafter, "--draft", "dflash", "--draft-depth", "3",
    ]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"P01_HOOKS=1 build failed:\n{r.stderr[-1200:]}\n{r.stdout[-800:]}")
    mj = os.path.join(p01_pkg, "model.json")
    txt = open(mj).read().replace('"llm.logits": false', '"llm.logits": true')
    open(mj, "w").write(txt)
    return p01_pkg


def make_prompt_near(target_tokens):
    return "Continue this story naturally in one sentence:\n" + (UNIT * max(1, (target_tokens - 25) // 21))


def tune_prompt(cli, txt, lo, hi):
    for _ in range(15):
        j = cli.post({
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": txt}],
            "reasoning_effort": "none",
            "max_tokens": 1,
            "temperature": 0.0,
            "seed": 1,
        })
        pt = j["usage"]["prompt_tokens"]
        if lo <= pt <= hi:
            return txt, pt
        d = (lo + hi) // 2 - pt
        txt = (txt + " word" * d) if d > 0 else " ".join(txt.split(" ")[:max(10, len(txt.split(" ")) + d)])
    return txt, pt


def capture_exact_pos(cli, depth, prompt_text, plen, target_pos):
    drafted = depth > 0
    m = max(2, (target_pos - plen) + (2 if not drafted else (depth + 2)))
    got = -1
    for _ in range(8):
        body = {
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": prompt_text}],
            "reasoning_effort": "none",
            "max_tokens": m,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "seed": 42,
            "logits": True,
        }
        if drafted:
            body["draft_depth"] = depth
            body["debug_proposals"] = [200057] * 512
        cli.post(body, timeout=300)
        if not drafted:
            hdr = cli.read_p11_header(drafted=False)
            assert hdr["magic"] == 0x5031314C, hdr
            got = hdr["first_pos"]
            if got == target_pos:
                sid = struct.unpack("<i", cli.read_bytes(5, 0, 4, drafted=False))[0]
                lg = cli.read_f32_row(5, 32768, drafted=False)
                return lg, sid
            m = max(2, m + (target_pos - got))
        else:
            vm = cli.read_verify_meta(width=4, drafted=True)
            assert vm[0]["valid"] == 1, (depth, m, vm)
            for r in range(4):
                if vm[r]["valid"] == 1 and vm[r]["abs_pos"] == target_pos:
                    sid = vm[r]["sampled_id"]
                    lg = cli.read_f32_row(8, VERIFY_DATA_OFF + r * cli.row_stride, drafted=True)
                    return lg, sid
            got = vm[0]["abs_pos"]
            m = max(depth + 2, m + (target_pos - got))
    raise RuntimeError(f"Could not align depth={depth} to target_pos={target_pos} (last got={got}, m={m})")


def run_logit_parity(kit_dir, ref_pkg, tmpdir, tol=1e-5):
    """Check 1: Full-vocab (V=200,058) greedy logit parity d0 vs d1 and d3 at all boundary positions."""
    t0 = time.time()
    p01_pkg = build_p01_pkg(kit_dir, ref_pkg, tmpdir)
    build_s = round(time.time() - t0, 1)
    tok = os.path.join(WORKSPACE, "tok", "tokenizer_pkg.json")

    data = {}
    p0, base0 = start_srv(p01_pkg, 0, "lg_d0", tmpdir)
    try:
        cli0 = P01Client(base0, tok, chunk_bytes=131072)
        p_1k, pt_1k = tune_prompt(cli0, make_prompt_near(1018), 1017, 1020)
        p_4k, pt_4k = tune_prompt(cli0, make_prompt_near(4090), 4089, 4092)
        p_4k2, pt_4k2 = tune_prompt(cli0, make_prompt_near(4102), 4100, 4105)
        pl_s = cli0.post({
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": P_SHORT}],
            "reasoning_effort": "none", "max_tokens": 1, "temperature": 0.0, "seed": 1,
        })["usage"]["prompt_tokens"]
        specs = [
            ("short", P_SHORT, pl_s, [27, 31, 48]),
            ("1k_page", p_1k, pt_1k, [1023, 1024]),
            ("1k_swa", p_1k, pt_1k, [1039, 1040]),
            ("4k_dec", p_4k, pt_4k, [4096]),
            ("4k_2chunk", p_4k2, pt_4k2, [pt_4k2 + 1]),
        ]
        data[0] = {}
        for rname, txt, pl, positions in specs:
            data[0][rname] = {pos: capture_exact_pos(cli0, 0, txt, pl, pos) for pos in positions}
    finally:
        stop_srv(p0)

    ship_d = shipped_draft_depth(p01_pkg, 3)
    for depth in sorted({1, 3, ship_d}):
        pd, based = start_srv(p01_pkg, depth, f"lg_d{depth}", tmpdir)
        try:
            clid = P01Client(based, tok, chunk_bytes=131072)
            data[depth] = {}
            for rname, txt, pl, positions in specs:
                data[depth][rname] = {pos: capture_exact_pos(clid, depth, txt, pl, pos) for pos in positions}
        finally:
            stop_srv(pd)

    max_diff_all = 0.0
    n_bit = 0
    n_tot = 0
    failures = []
    for rname, _, _, positions in specs:
        for tag, a, b in (("d0_vs_d1", 0, 1), ("d0_vs_d3", 0, 3)):
            for pos in positions:
                n_tot += 1
                lga, sida = data[a][rname][pos]
                lgb, sidb = data[b][rname][pos]
                diff = float(np.max(np.abs(lga - lgb)))
                bit = bool(np.array_equal(lga, lgb))
                max_diff_all = max(max_diff_all, diff)
                n_bit += int(bit)
                if diff > tol or sida != sidb:
                    failures.append({"range": rname, "cmp": tag, "pos": pos, "max_abs_diff": diff, "sida": sida, "sidb": sidb})
    dt = round(time.time() - t0, 1)
    return {
        "pass": len(failures) == 0,
        "max_abs_diff": max_diff_all,
        "bitwise": f"{n_bit}/{n_tot}",
        "tol": tol,
        "failures": failures[:5],
        "build_s": build_s,
        "seconds": dt,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pkg", help="Path to built package directory")
    ap.add_argument("--kit", required=True, help="Path to trial kit/ source directory")
    ap.add_argument("--seeds", type=int, default=50, help="Seeds per prompt for T=1 backstop (default 50 -> 2x50=100)")
    ap.add_argument("--tol", type=float, default=1e-5, help="Max |logit diff| tolerance (default 1e-5)")
    ap.add_argument("--no-fail-fast", action="store_true", help="Run remaining checks even if an earlier check fails")
    ap.add_argument("--dirty", dest="dirty", action="store_true", default=True, help="Run Check 3: history/timing independence of a ~32k undrafted request (default on)")
    ap.add_argument("--no-dirty", dest="dirty", action="store_false", help="Skip Check 3 (dirty-server / pc0 history independence)")
    ap.add_argument("--dirty-only", action="store_true", help="Run only Check 3")
    args = ap.parse_args()

    t_all = time.time()
    tmpdir = tempfile.mkdtemp(prefix="gate_sc_")
    try:
        if args.dirty_only:
            c3 = run_dirty_server(os.path.abspath(args.pkg), tmpdir)
            print(f"SELF_CONSISTENCY_DIRTY {'PASS' if c3['pass'] else 'FAIL'} prompt_tokens={c3['prompt_tokens']} diffs={c3['diffs']} seconds={c3['seconds']}", flush=True)
            print(json.dumps({"verdict": "PASS" if c3["pass"] else "FAIL", "dirty_server": c3, "total_seconds": round(time.time() - t_all, 1)}), flush=True)
            sys.exit(0 if c3["pass"] else 1)
        # Check 4 (q53: @complete_text canonical JSON + prefix-reuse S=32 DSpark parity) runs first (~1.5s fail-fast on chat_canon, ~45s full)
        c4 = None
        if not args.dirty_only:
            t4 = time.time()
            sdir = os.path.dirname(os.path.abspath(__file__))
            ctrl_path = os.path.join(os.path.abspath(args.pkg), "program", "control.loom")
            q53_env = {**os.environ, "LOOM_VENV": os.path.dirname(os.path.dirname(find_loom_serve()))}
            r_chat = subprocess.run(
                [sys.executable, os.path.join(sdir, "test_quality2_units.py"), "--chat-canon", ctrl_path],
                capture_output=True, text=True, env=q53_env,
            )
            chat_ok = (r_chat.returncode == 0)
            pr_ok = False
            pr_tail = ""
            if chat_ok:
                r_pr = subprocess.run(
                    [
                        sys.executable, os.path.join(sdir, "gate_prefix_reuse.py"),
                        os.path.abspath(args.pkg),
                        "--checks", "dspark", "--dspark-p", "4096", "--dspark-remainders", "32", "--dspark-turns", "4",
                    ],
                    capture_output=True, text=True, env=q53_env,
                )
                pr_ok = (r_pr.returncode == 0)
                pr_tail = (r_pr.stdout + "\n" + r_pr.stderr).strip()[-400:]
            c4 = {
                "pass": chat_ok and pr_ok,
                "chat_canon": chat_ok,
                "prefix_reuse_dspark_s32": pr_ok,
                "detail": pr_tail if chat_ok else (r_chat.stdout + "\n" + r_chat.stderr).strip()[-300:],
                "seconds": round(time.time() - t4, 1),
            }
            is_infra = (not c4["pass"]) and any(tok in (c4.get("detail") or "") for tok in ("loom-serve ", "RESOURCE_EXHAUSTED", "'code': 8", "'code': 3", "failed to start", "Connection refused"))
            c4["infra_error"] = is_infra
            tag4 = "PASS" if c4["pass"] else ("INFRA_ERROR" if is_infra else "FAIL")
            print(f"SELF_CONSISTENCY_Q53 {tag4} chat_canon={chat_ok} prefix_s32={pr_ok} seconds={c4['seconds']}", flush=True)
            if not c4["pass"] and not is_infra and not args.no_fail_fast:
                verdict = {
                    "verdict": "FAIL",
                    "reason": f"q53 check failed (chat_canon={chat_ok}, prefix_s32={pr_ok})",
                    "q53_prefix_chat": c4,
                    "dirty_server": {"skipped": True},
                    "t1_backstop": {"skipped": True},
                    "logit_parity": {"skipped": True},
                    "total_seconds": round(time.time() - t_all, 1),
                }
                print(json.dumps(verdict), flush=True)
                sys.exit(1)
        # Check 3 (q48 history/timing independence on real pkg, ~75s) runs first so race-broken champions fail fast
        c3 = None
        if args.dirty:
            c3 = run_dirty_server(os.path.abspath(args.pkg), tmpdir)
            print(f"SELF_CONSISTENCY_DIRTY {'PASS' if c3['pass'] else 'FAIL'} prompt_tokens={c3['prompt_tokens']} diffs={c3['diffs']} seconds={c3['seconds']}", flush=True)
            if not c3["pass"] and not args.no_fail_fast:
                verdict = {
                    "verdict": "FAIL",
                    "reason": f"dirty/pc0 32k history divergence ({c3['diffs']})",
                    "dirty_server": c3,
                    "t1_backstop": {"skipped": True},
                    "logit_parity": {"skipped": True},
                    "total_seconds": round(time.time() - t_all, 1),
                }
                print(json.dumps(verdict), flush=True)
                sys.exit(1)
        # Check 2 (backstop on real pkg) runs before Check 1 so broken champions fail fast (~90s)
        c2 = run_t1_backstop(os.path.abspath(args.pkg), tmpdir, n_seeds=args.seeds)
        print(f"SELF_CONSISTENCY_T1 {'PASS' if c2['pass'] else 'FAIL'} identical={c2['identical']} c1_vs_c2={c2.get('c1_vs_c2_identical', 'n/a')} seconds={c2['seconds']}", flush=True)
        if not c2["pass"] and not args.no_fail_fast:
            verdict = {
                "verdict": "FAIL",
                "reason": f"T=1 d0!=d3 ({c2['identical']}) or c1!=c2 ({c2.get('c1_vs_c2_identical', 'n/a')})",
                "t1_backstop": c2,
                "logit_parity": {"skipped": True},
                "dirty_server": c3 if c3 is not None else {"skipped": True},
                "total_seconds": round(time.time() - t_all, 1),
            }
            print(json.dumps(verdict), flush=True)
            sys.exit(1)

        # Check 1 (primary full-vocab logit parity on P01_HOOKS=1 build of --kit)
        c1 = run_logit_parity(os.path.abspath(args.kit), os.path.abspath(args.pkg), tmpdir, tol=args.tol)
        print(f"SELF_CONSISTENCY_LOGITS {'PASS' if c1['pass'] else 'FAIL'} max_abs={c1['max_abs_diff']:.3e} bitwise={c1['bitwise']} seconds={c1['seconds']}", flush=True)

        ok = c2["pass"] and c1["pass"] and (c3 is None or c3["pass"]) and (c4 is None or c4["pass"])
        verdict = {
            "verdict": "PASS" if ok else "FAIL",
            "q53_prefix_chat": c4 if c4 is not None else {"skipped": True},
            "t1_backstop": c2,
            "logit_parity": c1,
            "dirty_server": c3 if c3 is not None else {"skipped": True},
            "total_seconds": round(time.time() - t_all, 1),
        }
        print(json.dumps(verdict), flush=True)
        sys.exit(0 if ok else 1)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()

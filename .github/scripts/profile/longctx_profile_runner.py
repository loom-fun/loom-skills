#!/usr/bin/env python3
"""Per-kernel HAL dispatch-timestamp profiler for Inkling-2-Mini long contexts (64k, 128k, 200k, 256k).

For each context length N in --contexts:
  - Run A (fresh loom-serve + PROFILE_ARGS): N-token prompt, max_tokens=2  -> pure PREFILL HAL stats
  - Run B (fresh loom-serve + PROFILE_ARGS): exact same N-token prompt, max_tokens=130 -> PREFILL + 128-tok DECODE HAL stats
    Subtracting Run A from Run B yields exact pure-DECODE per-kernel HAL time & dispatch counts at context N!
Saves raw server logs + parsed per-kernel JSON into --out-dir.
"""
import argparse, json, os, re, socket, subprocess, sys, time, urllib.request

PROFILE_ARGS = [
    "--device_profiling_mode=dispatch-events,executable-metadata",
    "--device_profiling_flush_interval_ms=5",
    "--print_device_statistics",
]

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

def post(base, body, timeout=3600):
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def parse_hal_stats(log_text):
    """Parse loom-serve --print_device_statistics table into {kernel: {count, total_ms, mean_ms, max_ms}}."""
    kernels = {}
    dropped = 0
    for ln in log_text.splitlines():
        m_drop = re.search(r"dropped[_ ]records\s*[:=]\s*(\d+)", ln, re.I)
        if m_drop:
            dropped += int(m_drop.group(1))
        # Typical IREE/Loom stats row: <name>  <count>  <total>ms  <min>ms  <mean>ms  <max>ms (or us)
        m = re.match(
            r"^\s*([A-Za-z0-9_.:/@$-]+)\s+(\d+)\s+([0-9.]+)\s*(ms|us|s)\s+([0-9.]+)\s*(ms|us|s)\s+([0-9.]+)\s*(ms|us|s)\s+([0-9.]+)\s*(ms|us|s)",
            ln,
        )
        if m:
            name = m.group(1)
            cnt = int(m.group(2))
            def to_ms(v, u):
                f = float(v)
                return f / 1000.0 if u == "us" else (f * 1000.0 if u == "s" else f)
            tot = to_ms(m.group(3), m.group(4))
            mean = to_ms(m.group(7), m.group(8))
            mx = to_ms(m.group(9), m.group(10))
            if name in kernels:
                kernels[name]["count"] += cnt
                kernels[name]["total_ms"] += tot
                kernels[name]["max_ms"] = max(kernels[name]["max_ms"], mx)
            else:
                kernels[name] = {"count": cnt, "total_ms": tot, "mean_ms": mean, "max_ms": mx}
    return kernels, dropped

def run_one(loom_serve, pkg_dir, prompt, max_tokens, log_path, extra_args):
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        loom_serve,
        f"--model={os.path.join(pkg_dir, 'model.json')}",
        "--device=amdgpu://?completion_spin_ns=4294967295",
        f"--listen=127.0.0.1:{port}",
        "--request_body_bytes=33554432",
        *extra_args,
        *PROFILE_ARGS,
    ]
    lf = open(log_path, "w")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    meta = {"ok": False}
    try:
        t0 = time.time()
        while time.time() - t0 < 240:
            if p.poll() is not None:
                raise RuntimeError(f"loom-serve exited {p.returncode}")
            try:
                if urllib.request.urlopen(f"{base}/v1/models", timeout=2).status == 200:
                    break
            except Exception:
                pass
            time.sleep(0.5)
        # Warm-up
        post(base, {
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 2, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=120)
        ts0 = time.perf_counter()
        j = post(base, {
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "seed": 42,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=1800)
        wall_ms = (time.perf_counter() - ts0) * 1000.0
        meta = {
            "ok": True,
            "prompt_tokens": j["usage"]["prompt_tokens"],
            "completion_tokens": j["usage"]["completion_tokens"],
            "wall_ms": round(wall_ms, 1),
            "timings": j.get("timings"),
        }
    except Exception as e:
        meta["error"] = str(e)
    finally:
        try:
            p.terminate()
            p.wait(timeout=30)
        except Exception:
            try: p.kill()
            except Exception: pass
        lf.close()
        time.sleep(2)

    txt = open(log_path, errors="replace").read()
    kernels, dropped = parse_hal_stats(txt)
    meta["dropped_records"] = dropped
    meta["kernel_count"] = len(kernels)
    meta["total_gpu_ms"] = round(sum(v["total_ms"] for v in kernels.values()), 2)
    meta["kernels"] = kernels
    return meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--loom-serve", required=True)
    ap.add_argument("--contexts", default="64000,128000")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--decode-tokens", type=int, default=128)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Calibrate prompt unit length once with a quick probe (~25 tokens/unit)
    unit = "The northern lighthouse keeper recorded tide heights, barometer pressure, wind bearing, and visibility at dawn across the rocky headland. "
    tok_per_unit = 23.0
    extra = ["--pool_backing=fixed"]

    summary = {"pkg": args.pkg, "contexts": {}}
    for raw_c in args.contexts.split(","):
        ctx = int(raw_c.strip())
        # Leave small headroom under 262144 for 256k (target ~250k prompt + 130 gen < 262144)
        target_tok = min(ctx, 250000) if ctx >= 256000 else ctx
        prompt = (unit * int(target_tok / tok_per_unit)) + "\nSummarize the setting in detail."
        tag = f"{ctx // 1000}k"
        print(f"=== PROFILING {tag} PREFILL (max_tokens=2) ===", flush=True)
        pf = run_one(args.loom_serve, args.pkg, prompt, 2, os.path.join(args.out_dir, f"prof_{tag}_pf.log"), extra)
        print(f"  {tag} PF: ok={pf.get('ok')} pt={pf.get('prompt_tokens')} wall_ms={pf.get('wall_ms')} gpu_ms={pf.get('total_gpu_ms')} kernels={pf.get('kernel_count')} dropped={pf.get('dropped_records')}", flush=True)

        print(f"=== PROFILING {tag} PREFILL+{args.decode_tokens} DECODE ===", flush=True)
        both = run_one(args.loom_serve, args.pkg, prompt, 2 + args.decode_tokens, os.path.join(args.out_dir, f"prof_{tag}_dec.log"), extra)
        print(f"  {tag} PF+DEC: ok={both.get('ok')} pt={both.get('prompt_tokens')} ct={both.get('completion_tokens')} wall_ms={both.get('wall_ms')} gpu_ms={both.get('total_gpu_ms')} dropped={both.get('dropped_records')}", flush=True)

        # Compute pure decode delta (both - pf) per kernel!
        dec_kernels = {}
        if pf.get("ok") and both.get("ok"):
            for k, v in both["kernels"].items():
                base_ms = pf["kernels"].get(k, {}).get("total_ms", 0.0)
                base_cnt = pf["kernels"].get(k, {}).get("count", 0)
                dms = round(v["total_ms"] - base_ms, 3)
                dcnt = v["count"] - base_cnt
                if dms > 0.01 or dcnt > 0:
                    dec_kernels[k] = {"count": dcnt, "total_ms": max(0.0, dms)}
        summary["contexts"][tag] = {
            "target_tokens": target_tok,
            "prefill": {k: v for k, v in pf.items() if k != "kernels"},
            "prefill_kernels": pf.get("kernels", {}),
            "pf_plus_dec": {k: v for k, v in both.items() if k != "kernels"},
            "decode_delta_tokens": (both.get("completion_tokens") or 0) - (pf.get("completion_tokens") or 0),
            "decode_delta_gpu_ms": round(sum(v["total_ms"] for v in dec_kernels.values()), 2),
            "decode_kernels": dec_kernels,
        }
        open(os.path.join(args.out_dir, "longctx_profile_summary.json"), "w").write(json.dumps(summary, indent=2) + "\n")

    print("LONGCTX_PROFILE_DONE", flush=True)

if __name__ == "__main__":
    main()

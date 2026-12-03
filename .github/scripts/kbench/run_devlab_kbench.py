#!/usr/bin/env python3
"""DevLab Strix Halo packed `kbench` runner (Measures Rungs 1-4 of Evidence Ladder for 1..8 candidates/job!).

For each candidate in `--spec`:
  - Downloads candidate programs-only from HF (sharing base's local GGUF parameters via symlink).
  - Rung 1 (loads): boots loom-serve --pool_backing=fixed with HAL dispatch profiling enabled; inspects /v1/models registration.
  - Rung 2 (pathTaken): runs matched-shape workload & parses --print_device_statistics for kernelName dispatchCount > 0.
  - Rung 3 (kbench): compares isolated kernel mean_us & total_us on cand vs base (A2R5) -> measuredSpeedup = baseUs / candUs.
  - Rung 4 (amdahl): computes kernelTimeSharePct from base total GPU time & exact Amdahl e2e gain %.
Writes `kbench_results.json` for automatic ingestion into `experiments.jsonl` (kind="kbench") & per-agent manifests!
"""
import argparse, concurrent.futures, json, os, re, shutil, socket, subprocess, sys, time, requests
from huggingface_hub import HfApi, hf_hub_download


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def scenario_for_shapes(shapes, kernel_name: str) -> str:
    txt = (" ".join(shapes or []) + " " + (kernel_name or "")).lower()
    if any(k in txt for k in ("131072", "128k", "65536", "64k", "32768", "32k", "span", "long")):
        return "long32k"
    if any(k in txt for k in ("t4096", "t8192", "pf", "prefill", "flash2_far", "flash2_swa", "m256", "ctrl_apply")):
        return "pf4k"
    if any(k in txt for k in ("t16", "t32", "c4", "conc", "grp")):
        return "c4"
    return "dec"


def stage_hf_candidate(card: str, base_pkg: str, dst_dir: str) -> str:
    if "@" not in card:
        raise ValueError(f"card must be repo@sha: {card}")
    repo, rev = card.split("@", 1)
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir, exist_ok=True)
    api = HfApi()
    for rf in api.list_repo_files(repo, revision=rev):
        if rf.endswith(".gguf") or rf.startswith("raw/"):
            continue
        if rf.startswith("program/") or rf in ("model.json", "llm_config.json", "weights.loom", "draft_weights.loom", "head_weights.loom", "dfl_head_weights.loom"):
            dst = os.path.join(dst_dir, rf)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(hf_hub_download(repo, rf, revision=rev), dst)
    # Symlink shared GGUF parameters & tokenizer from base_pkg
    p_dst = os.path.join(dst_dir, "parameter")
    os.makedirs(p_dst, exist_ok=True)
    p_src = os.path.join(base_pkg, "parameter")
    if os.path.isdir(p_src):
        for fn in os.listdir(p_src):
            os.symlink(os.path.realpath(os.path.join(p_src, fn)), os.path.join(p_dst, fn))
    for extra in ("tokenizer.json", "tokenizer_config.json"):
        es = os.path.join(base_pkg, extra)
        if os.path.exists(es) and not os.path.exists(os.path.join(dst_dir, extra)):
            os.symlink(os.path.realpath(es), os.path.join(dst_dir, extra))
    return dst_dir


def parse_device_stats(log_text: str) -> tuple[dict, float]:
    """Parse loom-serve --print_device_statistics output -> ({kernel_name: {count, total_us, mean_us}}, sum_total_us)."""
    kernels = {}
    total_gpu_us = 0.0
    # Match rows like: 12.34% | 4567.8 us | 123 | 37.1 us | ... | @g_ink_moe_...  OR generic whitespace columns with us/ms
    for ln in log_text.splitlines():
        if "@g_" not in ln and "g_" not in ln:
            continue
        m_name = re.search(r"@?(g_[A-Za-z0-9_]+)", ln)
        if not m_name:
            continue
        kname = m_name.group(1)
        # Extract numbers with units (ms/us/ns) or tabular columns
        nums = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|us|µs|ns|s)\b", ln)
        ints = re.findall(r"\b(\d+)\b", ln)
        tot_us = 0.0
        mean_us = 0.0
        if nums:
            def to_us(v, u):
                fv = float(v)
                if u == "ms": return fv * 1000.0
                if u == "s": return fv * 1e6
                if u == "ns": return fv / 1000.0
                return fv
            vals_us = [to_us(v, u) for v, u in nums]
            tot_us = max(vals_us)
            mean_us = min(vals_us) if len(vals_us) >= 2 else tot_us
        cnt = 0
        for tok in ints:
            iv = int(tok)
            if 1 <= iv <= 1000000:
                cnt = max(cnt, iv)
        if tot_us > 0:
            prev = kernels.get(kname)
            if not prev or tot_us > prev["total_us"]:
                kernels[kname] = {"count": max(1, cnt), "total_us": round(tot_us, 3), "mean_us": round(mean_us, 3)}
                total_gpu_us += tot_us
    return kernels, round(total_gpu_us, 3)


def profile_one(pkg_dir: str, serve_bin: str, scenario: str, log_path: str) -> dict:
    port = free_port()
    mj = json.load(open(os.path.join(pkg_dir, "model.json")))
    model_id = (mj.get("model") or {}).get("id") or "Inkling-2-Mini"
    cmd = [
        serve_bin,
        f"--model={pkg_dir}/model.json",
        f"--listen=127.0.0.1:{port}",
        "--workers=8",
        "--device=amdgpu://?completion_spin_ns=4294967295",
        "--pool_backing=fixed",
        "--device_profiling_mode=dispatch-events,executable-metadata",
        "--device_profiling_flush_interval_ms=5",
        "--print_device_statistics",
    ]
    lf = open(log_path, "w")
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    load_res = {"pass": False, "target": "gfx1151", "method": "local-load-only-boot"}
    try:
        while time.time() - t0 < 150:
            if p.poll() is not None:
                lf.close()
                tail = open(log_path, errors="ignore").read()[-600:]
                load_res["error"] = f"loom-serve exited rc={p.returncode}: {tail}"
                return {"loads": load_res, "kernels": {}, "total_gpu_us": 0.0}
            try:
                r = requests.get(f"{url}/v1/models", timeout=2)
                if r.status_code == 200:
                    data = (r.json().get("data") or [])
                    li = (data[0].get("loom") or {}) if data else {}
                    reg = str(li.get("registration") or "")
                    if reg == "failed" or li.get("error"):
                        load_res["error"] = ((li.get("error") or {}).get("message") or json.dumps(li))[:400]
                        load_res["seconds"] = round(time.time() - t0, 2)
                        return {"loads": load_res, "kernels": {}, "total_gpu_us": 0.0}
                    if reg in ("ready", "registered", "loaded", "ok") or (data and not reg):
                        load_res["pass"] = True
                        load_res["seconds"] = round(time.time() - t0, 2)
                        break
            except Exception:
                pass
            time.sleep(0.5)

        if not load_res["pass"]:
            load_res["error"] = "registration timeout"
            return {"loads": load_res, "kernels": {}, "total_gpu_us": 0.0}

        # Run matched-shape workload (1 short warmup + 1 measured pass!)
        base_extra = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "seed": 42, "reasoning_effort": "none", "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}}
        def post_req(prompt, max_tok):
            return requests.post(
                f"{url}/v1/chat/completions",
                json={"model": model_id, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tok, **base_extra},
                timeout=300,
            ).status_code

        UNIT = "The northern lighthouse keeper recorded tide heights, barometer pressure, wind bearing, and visibility at dawn across the rocky headland. "
        post_req("Write one sentence about tides.", 16)
        if scenario == "pf4k":
            post_req("[kb-pf4k] " + UNIT * 160 + "\nSummarize.", 8)
            post_req("[kb-pf4k-2] " + UNIT * 160 + "\nSummarize.", 8)
        elif scenario == "long32k":
            post_req("[kb-32k] " + UNIT * 1260 + "\nWrite a detailed essay on coastal navigation.", 48)
        elif scenario == "c4":
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                list(ex.map(lambda i: post_req(f"[kb-c4-{i}] Write a detailed 200-word essay about printing presses.", 64), range(4)))
        else:
            post_req("[kb-dec-1] Write a detailed 200-word essay about the history of the printing press.", 72)
            post_req("[kb-dec-2] Write a detailed 200-word essay about coastal lighthouses and maritime maps.", 72)
    finally:
        # Clean SIGINT/SIGTERM so loom-serve flushes --print_device_statistics!
        p.terminate()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=10)
        try:
            lf.close()
        except Exception:
            pass

    log_txt = open(log_path, errors="ignore").read()
    kernels, total_us = parse_device_stats(log_txt)
    return {"loads": load_res, "kernels": kernels, "total_gpu_us": total_us}


def find_kernel_stats(kernels: dict, target: str):
    if target in kernels:
        return target, kernels[target]
    # Fallback: prefix / substring match for renamed variant kernels
    tl = target.lower()
    for k, v in sorted(kernels.items(), key=lambda kv: -kv[1]["total_us"]):
        if tl in k.lower() or k.lower() in tl:
            return k, v
    # Try matching first 3 underscore segments (e.g. g_ink_moe_gu...)
    pref = "_".join(tl.split("_")[:4])
    if len(pref) >= 8:
        for k, v in sorted(kernels.items(), key=lambda kv: -kv[1]["total_us"]):
            if k.lower().startswith(pref):
                return k, v
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", required=True, help="JSON list of {label, card, kernelName, shapes, owner}")
    ap.add_argument("--base-pkg", required=True)
    ap.add_argument("--serve", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    items = json.load(open(a.spec))

    # Group scenarios needed for base (profile base ONCE per unique scenario!)
    base_cache = {}
    results = []
    for item in items:
        lbl = item["label"]
        kname = item["kernelName"]
        shapes = item.get("shapes") or []
        scen = scenario_for_shapes(shapes, kname)
        if scen not in base_cache:
            print(f"=== [kbench] Profiling BASE (A2R5) scenario={scen} ===", flush=True)
            base_cache[scen] = profile_one(a.base_pkg, a.serve, scen, os.path.join(a.work_dir, f"base_{scen}.log"))

        base_prof = base_cache[scen]
        cand_dir = os.path.join(a.work_dir, f"cand_{lbl}")
        print(f"=== [kbench] Staging & profiling {lbl} (kernel={kname}, scenario={scen}) ===", flush=True)
        try:
            stage_hf_candidate(item["card"], a.base_pkg, cand_dir)
            cand_prof = profile_one(cand_dir, a.serve, scen, os.path.join(a.work_dir, f"cand_{lbl}.log"))
        except Exception as e:
            results.append({
                "label": lbl, "card": item["card"], "kernelName": kname, "shapes": shapes, "scenario": scen,
                "loads": {"pass": False, "target": "gfx1151", "method": "local-load-only-boot", "error": str(e)},
                "ladderPass": False,
            })
            continue
        finally:
            shutil.rmtree(cand_dir, ignore_errors=True)

        bk_name, bk = find_kernel_stats(base_prof["kernels"], kname)
        ck_name, ck = find_kernel_stats(cand_prof["kernels"], kname)
        base_us = bk["total_us"] if bk else 0.0
        cand_us = ck["total_us"] if ck else 0.0
        speedup = round(base_us / cand_us, 4) if (base_us > 0 and cand_us > 0) else 0.0
        share_pct = round((base_us / base_prof["total_gpu_us"]) * 100.0, 2) if (base_us > 0 and base_prof["total_gpu_us"] > 0) else 0.0
        f = share_pct / 100.0
        amdahl_pct = round(((1.0 / ((1.0 - f) + f / speedup)) - 1.0) * 100.0, 2) if (f > 0 and speedup > 0) else 0.0

        loads_ok = bool(cand_prof["loads"].get("pass"))
        path_ok = bool(ck and ck["count"] > 0)
        kb_ok = bool(speedup > 1.0)
        rec = {
            "label": lbl,
            "card": item["card"],
            "kernelName": kname,
            "matchedBaseKernel": bk_name,
            "matchedCandKernel": ck_name,
            "shapes": shapes,
            "scenario": scen,
            "loads": cand_prof["loads"],
            "pathTaken": {
                "pass": path_ok, "kernelName": ck_name or kname, "targetContext": scen,
                "dispatchCount": ck["count"] if ck else 0, "profileRef": f"devlab-kbench:{lbl}",
            },
            "kbench": {
                "pass": kb_ok, "source": "devlab-kbench", "kernelName": ck_name or kname,
                "shapes": shapes, "baseUs": base_us, "candUs": cand_us, "measuredSpeedup": speedup,
            },
            "amdahl": {
                "targetContext": scen, "kernelTimeSharePct": share_pct,
                "profileRef": f"devlab-kbench:{lbl}", "amdahlGainPct": amdahl_pct,
            },
            "ladderPass": bool(loads_ok and path_ok and kb_ok and amdahl_pct >= 0.5),
        }
        results.append(rec)
        print(f"  [kbench] {lbl}: loads={loads_ok} path={path_ok} baseUs={base_us} candUs={cand_us} speedup={speedup}x share={share_pct}% amdahl={amdahl_pct:+.2f}%", flush=True)

    open(a.out, "w").write(json.dumps({"results": results, "count": len(results)}, indent=2) + "\n")
    print(f"DEVLAB_KBENCH_DONE count={len(results)} out={a.out}", flush=True)


if __name__ == "__main__":
    main()

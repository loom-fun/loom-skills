#!/usr/bin/env python3
"""Gufo Loom SDK bump check on ONE DevLab Windows Strix Halo runner (.github/workflows/devlab-gufo-sdk-win.yml).

The Windows counterpart of devlab_gufo_sdk.sh. The two Gufo Windows bundles (base: Gufo main, cand: the PR) are the
`windows-gufo` artifacts of Gufo's own CI, unpacked under WORK/gufo-{base,cand}. For each model of this shard and each
variant: `gufo model install loom-fun/X` (the variant's SDK picks the package revision), `gufo serve llm`, conformance.py
and bench.py, then the model is removed. A model whose serve settings do not load on base is retried at
`fallback_args`, and cand then runs with whatever base loaded with. Finally the shard's first model is served by cand
with --cache-disk twice (a long prompt, a restart, the same prompt).

  python devlab_gufo_sdk_win.py EXPERIMENT.json SHARD WORK TOOLS_DIR DOC
Writes WORK/out/<model>/<variant>/*, WORK/out/results.jsonl, WORK/out/summary.md, WORK/out/runner.txt.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

exp_path, shard, work, tools, doc = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
exp = json.load(open(exp_path))
out = work / "out"
out.mkdir(parents=True, exist_ok=True)
here = Path(__file__).resolve().parent
PORT = 18741
URL = f"http://127.0.0.1:{PORT}"


def log(*a):
    print(*a, flush=True)


def ps(cmd):
    return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout


def background_cpu():
    """Total CPU % over 5 s and the top processes (DevLab Windows machines sometimes carry orphaned workers)."""
    total = ps("(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 5 -MaxSamples 1)"
               ".CounterSamples[0].CookedValue")
    top = ps("Get-Process | Sort-Object CPU -Descending | Select-Object -First 8 Name,Id,CPU | Format-Table -AutoSize | Out-String")
    return total.strip(), top


def gufo(v):
    return str(work / f"gufo-{v}" / "gufo.exe")


def kill_tree(p):
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pass
    # a server that outlived its parent still holds the port and the GPU memory
    ps("Get-Process gufo -ErrorAction SilentlyContinue | Stop-Process -Force")
    time.sleep(5)


def get(path, timeout=10):
    return urllib.request.urlopen(URL + path, timeout=timeout).read()


def serve(v, model, args, logf, extra=()):
    """Starts `gufo serve llm`; returns (process, up, load_s)."""
    cmd = [gufo(v), "serve", "llm", "--model", model, "--host", "127.0.0.1", "--port", str(PORT), *args.split(), *extra]
    f = open(logf, "w", encoding="utf-8", errors="replace")
    f.write(" ".join(cmd) + "\n")
    f.flush()
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    t = time.time()
    while time.time() - t < 1800:
        try:
            get("/health")
            return p, True, round(time.time() - t)
        except Exception:
            pass
        if p.poll() is not None:
            break
        time.sleep(2)
    return p, False, round(time.time() - t)


def install(v, model, d):
    for attempt in range(1, 5):
        with open(d / "install.log", "a", encoding="utf-8", errors="replace") as f:
            r = subprocess.run([gufo(v), "model", "install", model], stdout=f, stderr=subprocess.STDOUT, env=env)
        if r.returncode == 0:
            return True
        log(f"install attempt {attempt} failed")
        time.sleep(30)
    return False


def tail(p, n=15):
    try:
        return "".join(open(p, encoding="utf-8", errors="replace").readlines()[-n:])
    except OSError:
        return ""


def models_dir(v):
    d = work / f"models-{v}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    env["GUFO_MODELS_DIR"] = str(d)
    return d


env = dict(os.environ)
models = (list(exp["models"].items()) * exp.get("repeat", 1))[shard::exp["shards"]]   # repeat: the same models on more runners
reps = str(exp.get("bench_reps", 2))
fallback = exp.get("fallback_args", "--sessions 1 --context 32768")
results = open(out / "results.jsonl", "a", encoding="utf-8")

cpu, top = background_cpu()
(out / "runner.txt").write_text(
    f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\n{ps('(Get-CimInstance Win32_OperatingSystem).Caption')}"
    f"{ps('(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory')}"
    f"{ps('Get-PSDrive -PSProvider FileSystem | Format-Table -AutoSize | Out-String')}"
    f"HF_HOME={os.environ.get('HF_HOME', '')} HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '')}\n"
    f"background CPU % at start: {cpu}\n{top}")
log(f"shard {shard}: {len(models)} models; background CPU {cpu} %")

for model, args in models:
    slug = model.split("/")[-1]
    used = args
    for v in ("base", "cand"):
        d = out / slug / v
        d.mkdir(parents=True, exist_ok=True)
        mdir = models_dir(v)
        t0 = time.time()
        row = {"model": model, "variant": v, "device": "strix-halo-windows", "args": used}
        log(f"== {model} {v} [{used}] {time.strftime('%H:%M:%S')}")
        if not install(v, model, d):
            row["status"] = "install_failed"
        else:
            tries = [used] if v == "cand" or used == fallback else [used, fallback]
            for a in tries:
                p, up, load_s = serve(v, model, a, d / "serve.log")
                if up:
                    break
                log(f"serve failed at [{a}]:\n{tail(d / 'serve.log')}")
                shutil.copy(d / "serve.log", d / f"serve_failed_{tries.index(a)}.log")
                kill_tree(p)
            if v == "cand" and not up and used != fallback:   # cand alone failing at base's settings: try the fallback too
                p, up, load_s = serve(v, model, fallback, d / "serve.log")
                if up:
                    a, row["status_note"] = fallback, f"loaded only at [{fallback}]"
                else:
                    kill_tree(p)
            row.update(args=a, load_s=load_s)
            if v == "base" and up:
                used = a
            if not up:
                row["status"] = "serve_failed"
                row["error"] = tail(d / "serve.log", 4)
            else:
                row["status"] = "ok"
                mid = json.loads(get("/v1/models"))["data"][0]["id"]
                logits = "loom: logits on" in open(d / "serve.log", encoding="utf-8", errors="replace").read()
                row["logits"] = logits
                if v in exp.get("conformance_variants", ["base", "cand"]):
                    with open(d / "conformance.log", "w", encoding="utf-8", errors="replace") as f:
                        try:
                            subprocess.run([sys.executable, str(tools / "conformance.py"), URL, str(d / "conformance.json"),
                                            *(["--logits"] if logits else [])], stdout=f, stderr=subprocess.STDOUT, timeout=3600)
                        except subprocess.TimeoutExpired:
                            row["conformance_timeout"] = True
                with open(d / "bench.log", "w", encoding="utf-8", errors="replace") as f:
                    try:
                        r = subprocess.run([sys.executable, str(tools / "bench.py"), URL, mid, str(d / "bench.json"),
                                            "--doc", doc, "--reps", reps], stdout=f, stderr=subprocess.STDOUT, timeout=3600)
                        if r.returncode:
                            row["status"] = "bench_failed"
                    except subprocess.TimeoutExpired:
                        row["status"] = "bench_failed"
                kill_tree(p)
        m = re.search(r"@[0-9a-f]{8}", tail(d / "install.log", 200))
        row["rev"] = m.group(0) if m else ""
        row["wall_s"] = round(time.time() - t0)
        for name, key in (("bench.json", "bench"), ("conformance.json", "conformance")):
            try:
                j = json.load(open(d / name))
            except Exception:
                continue
            if key == "bench":
                row["bench"] = {k: j.get(k) for k in ("decode", "prefill", "c4", "correctness") if k in j}
            else:
                res = j.get("results", [])
                row["conformance"] = {s: sum(r.get("status") == s for r in res) for s in ("pass", "fail", "gap")}
                row["conformance_bad"] = [r.get("check") for r in res if r.get("status") != "pass"]
        results.write(json.dumps(row) + "\n")
        results.flush()
        log(json.dumps({k: v2 for k, v2 in row.items() if k not in ("bench",)}))
        shutil.rmtree(mdir, ignore_errors=True)

# ---- checkpoint images (cand, the shard's first model): --cache-disk, a long prompt, restart, the same prompt again
model, args = models[0]
d = out / model.split("/")[-1] / "cand-cachedisk"
d.mkdir(parents=True, exist_ok=True)
mdir = models_dir("cand")
cache = work / "cachedisk"
shutil.rmtree(cache, ignore_errors=True)
cache.mkdir()
row = {"model": model, "variant": "cand-cachedisk", "device": "strix-halo-windows", "status": "ok"}
try:   # the settings cand loaded with in the main pass
    row["args"] = args = [json.loads(l) for l in open(out / "results.jsonl") if '"cand"' in l and model in l][-1]["args"]
except Exception:
    pass
passes = []
if not install("cand", model, d):
    row["status"] = "install_failed"
for i in (1, 2):
    if row["status"] != "ok":
        break
    p, up, _ = serve("cand", model, args, d / f"serve_{i}.log", ("--cache-disk", str(cache)))
    if not up:
        row["status"] = "serve_failed"
        kill_tree(p)
        break
    try:
        mid = json.loads(get("/v1/models"))["data"][0]["id"]
        body = {"model": mid, "temperature": 0, "max_tokens": 32, "messages": [
            {"role": "user", "content": open(doc, encoding="utf-8").read() + "\n\nSummarize the document in one sentence."}]}
        t = time.perf_counter()
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1200))
        passes.append({"s": time.perf_counter() - t, "text": r["choices"][0]["message"].get("content"), "usage": r.get("usage")})
        time.sleep(5)   # let the checkpoint reach the disk
    except Exception as e:
        row["status"] = f"request_failed: {e}"
    kill_tree(p)
if len(passes) == 2:
    row.update(same_text=passes[0]["text"] == passes[1]["text"], first_s=round(passes[0]["s"], 2),
               restart_s=round(passes[1]["s"], 2), usage=passes[1]["usage"])
results.write(json.dumps(row) + "\n")
results.close()
log(json.dumps(row))
shutil.rmtree(mdir, ignore_errors=True)
shutil.rmtree(cache, ignore_errors=True)

cpu, top = background_cpu()
with open(out / "runner.txt", "a") as f:
    f.write(f"\nbackground CPU % at end: {cpu}\n{top}")
s = subprocess.run([sys.executable, str(here / "gufo_sdk_summary.py"), str(out / "results.jsonl")], capture_output=True, text=True)
(out / "summary.md").write_text(s.stdout + s.stderr, encoding="utf-8")
print(s.stdout)

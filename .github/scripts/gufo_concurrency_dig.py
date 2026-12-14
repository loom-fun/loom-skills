#!/usr/bin/env python3
"""Serial vs parallel greedy consistency of ONE model on a DevLab Windows runner, through three servers: Gufo base,
Gufo cand (WORK/gufo-{base,cand}) and the SDK's own loom-serve (hrx-loom from PyPI, the card's Quick start flags).

conformance.py's check "concurrency (greedy consistency)", repeated `reps` times per server, with every text saved:
4 prompts one at a time, then the same 4 at once; each parallel text must equal its serial one.

  python gufo_concurrency_dig.py EXPERIMENT.json SHARD WORK TOOLS_DIR DOC   (devlab-gufo-sdk-win.yml's arguments)
EXPERIMENT keys: dig.model, dig.gufo_args, dig.loom_pip, dig.loom_preset, dig.loom_args, dig.reps.
Writes WORK/out/dig.json and WORK/out/summary.md.
"""
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

exp = json.load(open(sys.argv[1]))["dig"]
work = Path(sys.argv[3])
out = work / "out"
out.mkdir(parents=True, exist_ok=True)
PORT = 18741
URL = f"http://127.0.0.1:{PORT}"
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}
PROMPTS = [f"Write two sentences about the number {i}." for i in range(4)]
env = dict(os.environ)
R = {"model": exp["model"], "servers": {}}


def log(*a):
    print(*a, flush=True)


def save():
    json.dump(R, open(out / "dig.json", "w"), indent=1)


def http(path, body=None, timeout=600):
    req = urllib.request.Request(URL + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def chat(mid, p):
    r = http("/v1/chat/completions", {"model": mid, "messages": [{"role": "user", "content": p}], "max_tokens": 60,
                                      "temperature": 0, "cache_prompt": False, **NOTHINK})
    return r["choices"][0]["message"]["content"]


def kill_tree(p):
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-Process gufo,loom-serve -ErrorAction SilentlyContinue | Stop-Process -Force"], capture_output=True)
    time.sleep(5)


def run_server(name, cmd, cwd):
    logf = out / f"{name}.serve.log"
    f = open(logf, "w", encoding="utf-8", errors="replace")
    f.write(" ".join(cmd) + "\n")
    f.flush()
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd)
    t, mid = time.time(), None
    while time.time() - t < 1800 and p.poll() is None:
        try:
            mid = http("/v1/models", timeout=10)["data"][0]["id"]
            break
        except Exception:
            time.sleep(3)
    res = {"cmd": cmd, "load_s": round(time.time() - t), "reps": []}
    R["servers"][name] = res
    if not mid:
        res["error"] = "".join(open(logf, encoding="utf-8", errors="replace").readlines()[-20:])
        log(f"{name}: did not start\n{res['error']}")
    else:
        for rep in range(exp.get("reps", 5)):
            serial = [chat(mid, p) for p in PROMPTS]
            with cf.ThreadPoolExecutor(4) as pool:
                parallel = list(pool.map(lambda q: chat(mid, q), PROMPTS))
            same = sum(a == b for a, b in zip(serial, parallel))
            res["reps"].append({"same": same, "serial": serial, "parallel": parallel})
            log(f"{name} rep {rep}: {same}/4 identical")
            save()
    kill_tree(p)
    save()


model = exp["model"]
servers = exp.get("servers", ["gufo-base", "gufo-cand", "loom-serve"])
for v in [x[5:] for x in servers if x.startswith("gufo-")]:
    mdir = work / f"models-{v}"
    shutil.rmtree(mdir, ignore_errors=True)
    mdir.mkdir(parents=True)
    env["GUFO_MODELS_DIR"] = str(mdir)
    gufo = str(work / f"gufo-{v}" / "gufo.exe")
    subprocess.run([gufo, "model", "install", model], env=env)
    run_server(f"gufo-{v}", [gufo, "serve", "llm", "--model", model, "--host", "127.0.0.1", "--port", str(PORT),
                             *exp.get("gufo_args", "").split()], work)
    shutil.rmtree(mdir, ignore_errors=True)

# loom-serve from PyPI, the card's Quick start
if "loom-serve" not in servers:
    sys.exit(0)
venv = work / "loomvenv"
subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
scripts = venv / "Scripts"
env["PATH"] = str(scripts) + os.pathsep + env["PATH"]
subprocess.run([str(scripts / "python.exe"), "-m", "pip", "install", "-q", exp["loom_pip"]], env=env, check=True)
pkg = work / "loom-pkg"
subprocess.run([str(scripts / "loom-fetch.exe"), f"huggingface:{model}:{exp['loom_preset']}", f"--output={pkg}"], env=env, check=True)
run_server("loom-serve", [str(scripts / "loom-serve.exe"), f"--model={pkg}", f"--listen=127.0.0.1:{PORT}", *exp.get("loom_args", [])], work)
shutil.rmtree(pkg, ignore_errors=True)

lines = [f"# serial vs parallel greedy consistency: {model}", "", "| server | reps 4/4 identical | per rep |", "|---|---|---|"]
for name, r in R["servers"].items():
    reps = r["reps"]
    lines.append(f"| {name} | {sum(x['same'] == 4 for x in reps)}/{len(reps)} | {' '.join(str(x['same']) for x in reps) or r.get('error', '')[:80]} |")
for name, r in R["servers"].items():
    for i, x in enumerate(r["reps"]):
        for j, (a, b) in enumerate(zip(x["serial"], x["parallel"])):
            if a != b:
                k = next((n for n in range(min(len(a), len(b))) if a[n] != b[n]), min(len(a), len(b)))
                lines += ["", f"**{name} rep {i} prompt {j}** diverges at char {k}:", f"- serial: `{a!r}`", f"- parallel: `{b!r}`"]
(out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))

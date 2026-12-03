"""Lemonade PR #4346 (embeddable Linux build) x Qwen3.8-Flash-Next on a Linux Strix Halo DevLab runner.

usage: python3 linuxcheck.py LEMONADE_TARBALL OUTDIR
For each of Qwen3.8-Flash-Next-Loom and Qwen3.8-Flash-Next-Gufo, with model filtering ON (stock config):
  is it listed (pull verdict), does it pull, load, answer a short chat and a ~6k-token prompt. GPU memory
  (amdgpu VRAM + GTT used, /sys) is sampled every 2 s; the loaded footprint minus the idle baseline is the model's
  resident working set (what min_resident_gb must cover).
"""
import glob
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile

ARCHIVE, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(OUT, exist_ok=True)
WORK = os.path.join(os.environ.get("RUNNER_TEMP", "/tmp"), "linuxcheck-work")
subprocess.run(["rm", "-rf", WORK])
os.makedirs(WORK)
PORT = 13399
URL = f"http://127.0.0.1:{PORT}/api/v1"
MODELS = ["Qwen3.8-Flash-Next-Loom", "Qwen3.8-Flash-Next-Gufo"]
R = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}, "models": {}}


def save():
    json.dump(R, open(os.path.join(OUT, "result.json"), "w"), indent=1)


def rec(name, **kw):
    R["steps"][name] = kw
    print(f"== {name}: {json.dumps(kw)[:1500]}", flush=True)
    save()


def gpu_gib():
    tot = {}
    for k in ("mem_info_vram_used", "mem_info_gtt_used"):
        v = 0
        for f in glob.glob(f"/sys/class/drm/card*/device/{k}"):
            try:
                v += int(open(f).read())
            except OSError:
                pass
        tot[k] = round(v / 2**30, 2)
    tot["total"] = round(tot["mem_info_vram_used"] + tot["mem_info_gtt_used"], 2)
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                tot["memavail"] = round(int(line.split()[1]) / 2**20, 2)
    except OSError:
        pass
    return tot


def post(path, body, timeout):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read())
        msg = (out.get("choices") or [{}])[0].get("message", {}) if isinstance(out, dict) else {}
        return {"ok": True, "s": round(time.time() - t, 1), "usage": out.get("usage") if isinstance(out, dict) else None,
                "text": (msg.get("content") or "")[-300:]}
    except urllib.error.HTTPError as e:
        return {"ok": False, "s": round(time.time() - t, 1), "err": f"HTTP {e.code} " + e.read().decode("utf-8", "replace")[-1000:]}
    except Exception as e:
        return {"ok": False, "s": round(time.time() - t, 1), "err": repr(e)}


# ---- unpack and start lemond (stock config: filtering on)
if ARCHIVE.endswith(".zip"):
    zipfile.ZipFile(ARCHIVE).extractall(WORK)
else:
    tarfile.open(ARCHIVE).extractall(WORK)
LEMOND = next(p for p in glob.glob(os.path.join(WORK, "**", "lemond"), recursive=True) if os.path.isfile(p))
BIN = os.path.dirname(LEMOND)
LEMONADE = os.path.join(BIN, "lemonade")
for p in (LEMOND, LEMONADE, os.path.join(BIN, "lemonade-hip-probe")):
    if os.path.exists(p):
        os.chmod(p, 0o755)
HOME = os.path.join(WORK, "home")
env = dict(os.environ, LEMONADE_PORT=str(PORT))
srv = None
n_start = 0


def restart():
    global srv, n_start
    if srv:
        srv.terminate()
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()
    n_start += 1
    srv = subprocess.Popen([LEMOND, HOME, "--port", str(PORT)], cwd=BIN,
                           stdout=open(os.path.join(OUT, f"lemond_{n_start}.log"), "w"), stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            urllib.request.urlopen(URL + "/health", timeout=5)
            return
        except Exception:
            time.sleep(1)


restart()


def cli(*args, timeout=600):
    t = time.time()
    try:
        p = subprocess.run([LEMONADE, *args], capture_output=True, text=True, env=env, timeout=timeout,
                           encoding="utf-8", errors="replace")
        return {"rc": p.returncode, "s": round(time.time() - t), "out": (p.stdout + p.stderr)[-1200:]}
    except subprocess.TimeoutExpired:
        return {"rc": "timeout", "s": round(time.time() - t), "out": ""}


with urllib.request.urlopen(URL + "/system-info", timeout=120) as r:
    si = json.loads(r.read())
R["system_info_devices"] = si.get("devices", si)
R["tools"] = {t: subprocess.run(["bash", "-lc", f"command -v {t} && {t} --version"], capture_output=True,
                                text=True).stdout.strip() for t in ("docker", "podman")}
save()
rec("install_gufo", **cli("backends", "install", "gufo:rocm", timeout=3600))

LONG = ("The history of the printing press shows how a single technology can reshape science, religion, politics "
        "and everyday life across centuries. ") * 240  # ~6k tokens
for name in MODELS:
    M = {}
    R["models"][name] = M
    r = cli("pull", name, timeout=5 * 3600)
    r["out"] = r["out"][-500:]
    M["pull"] = r
    M["filtered"] = "not available on this system" in r["out"]
    save()
    if M["filtered"]:  # still measure what it needs: pull and load with filtering off, then turn it back on
        M["config_off"] = cli("config", "set", "disable_model_filtering=true")
        restart()
        r = cli("pull", name, timeout=5 * 3600)
        r["out"] = r["out"][-500:]
        M["pull_unfiltered"] = r
        save()
    if r["rc"] != 0:
        print(f"== {name}: pull failed", flush=True)
        continue
    base = gpu_gib()
    samples, done = [], threading.Event()
    t0 = time.time()

    def sampler():
        while not done.is_set():
            samples.append((round(time.time() - t0), gpu_gib()))
            done.wait(2)

    threading.Thread(target=sampler, daemon=True).start()
    M["load"] = post("/load", {"model_name": name}, 3600)
    M["loaded_gpu"] = gpu_gib()
    if M["load"]["ok"]:
        M["chat"] = post("/chat/completions", {"model": name, "max_tokens": 64, "messages": [
            {"role": "user", "content": "What is the capital of France? One word."}]}, 900)
        M["long"] = post("/chat/completions", {"model": name, "max_tokens": 64, "messages": [
            {"role": "user", "content": LONG + "\nSummarize the text above in one sentence."}]}, 900)
        M["after_long_gpu"] = gpu_gib()
    done.set()
    M["baseline_gpu"] = base
    M["samples"] = samples
    M["peak_gpu_total_gib"] = max([s[1]["total"] for s in samples] + [M["loaded_gpu"]["total"]])
    M["resident_gib"] = round(M["peak_gpu_total_gib"] - base["total"], 2)
    M["resident_gb"] = round(M["resident_gib"] * 2**30 / 1e9, 1)
    print(f"== {name}: filtered={M['filtered']} load={M['load']['ok']} chat={M.get('chat', {}).get('ok')} "
          f"long={M.get('long', {}).get('ok')} resident={M['resident_gb']} GB", flush=True)
    save()
    post("/unload", {"model_name": name}, 300)
    if M["filtered"]:
        cli("config", "set", "disable_model_filtering=false")
        restart()
    time.sleep(20)
srv.terminate()
try:
    srv.wait(30)
except subprocess.TimeoutExpired:
    srv.kill()
R["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
save()

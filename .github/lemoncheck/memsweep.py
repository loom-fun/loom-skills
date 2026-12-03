"""Qwen3.8-Flash-Next-Loom on Windows Strix Halo: what memory does loom-serve commit, and which settings make it load?

usage: python memsweep.py OUTDIR
1. Pull loom-fun/unsloth-Qwen3.8-Flash-Next-loom with the PR #4312 embeddable lemond (filtering off) into the HF cache.
2. loom-serve.exe from the hrx-system v0.3.0 Windows wheel; amdf-info.exe output.
3. Each variant (VARIANTS): a model.json copy with changed preset execution fields and/or serve flags. Start loom-serve,
   sample its GPU memory every 2 s, wait for registration, send a short chat and a ~6k-token prompt, record peak memory.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

OUT = os.path.abspath(sys.argv[1])
os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(os.environ.get("RUNNER_TEMP", OUT), "lemoncheck-work")
REPO = "loom-fun/unsloth-Qwen3.8-Flash-Next-loom"
R = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}, "variants": {}}
SPIN = "--device=amdgpu://?completion_spin_ns=4294967295"
VARIANTS = [  # tag, preset execution overrides, extra serve flags
    ("fixed", {}, ["--pool_backing=fixed"]),
    ("fixed_ckpt1", {"checkpoint_capacity": 1}, ["--pool_backing=fixed"]),
    ("fixed_ctx131k", {"context_capacity": 131072}, ["--pool_backing=fixed"]),
    ("fixed_prefill2k", {"prefill_capacity": 2048}, ["--pool_backing=fixed"]),
    ("fixed_rows2", {"rows": 2}, ["--pool_backing=fixed"]),
    ("elastic_92e9", {}, ["--memory_bytes=92000000000"]),
    ("elastic_86e9", {}, ["--memory_bytes=86000000000"]),
]


def save():
    json.dump(R, open(os.path.join(OUT, "result.json"), "w"), indent=1)


def rec(name, **kw):
    R["steps"][name] = kw
    print(f"== {name}: {json.dumps(kw)[:1500]}", flush=True)
    save()


def ps(cmd, timeout=120):
    return subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                          capture_output=True, text=True, timeout=timeout).stdout.strip()


GPU_PS = r"""
$o = @{}
foreach ($c in (Get-Counter '\GPU Adapter Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples) { if ($c.CookedValue -gt 0) { $o['adapter_shared_gib'] = [math]::Round([math]::Max($o['adapter_shared_gib'], $c.CookedValue / 1GB), 2) } }
$p = Get-Process loom-serve -ErrorAction SilentlyContinue | Select -First 1
if ($p) {
  $o['private_gib'] = [math]::Round($p.PrivateMemorySize64 / 1GB, 2)
  foreach ($c in (Get-Counter "\GPU Process Memory(pid_$($p.Id)*)\Shared Usage","\GPU Process Memory(pid_$($p.Id)*)\Total Committed" -ErrorAction SilentlyContinue).CounterSamples) { $k = $c.Path.Split('\')[-1].Replace(' ', '_') + '_gib'; $o[$k] = [math]::Round(($o[$k] + $c.CookedValue / 1GB), 2) }
}
$o['free_ram_gib'] = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2)
$o | ConvertTo-Json -Compress
"""


def mem():
    try:
        return json.loads(ps(GPU_PS) or "{}")
    except Exception as e:
        return {"err": repr(e)}


def get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read())
        return {"ok": True, "s": round(time.time() - t, 1), "usage": out.get("usage"),
                "text": (out.get("choices") or [{}])[0].get("message", {}).get("content", "")[-300:]}
    except urllib.error.HTTPError as e:
        return {"ok": False, "s": round(time.time() - t, 1), "err": f"HTTP {e.code} " + e.read().decode("utf-8", "replace")[-800:]}
    except Exception as e:
        return {"ok": False, "s": round(time.time() - t, 1), "err": repr(e)}


if os.path.isdir(WORK):
    shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(WORK)

# ---- 1. pull with lemond (filtering off)
zipfile.ZipFile(os.path.join(HERE, "lemonade-embeddable-windows.zip")).extractall(WORK)
BIN = next(os.path.join(WORK, d) for d in os.listdir(WORK) if d.startswith("lemonade-embeddable"))
home = os.path.join(WORK, "home")
os.makedirs(home)
json.dump({"disable_model_filtering": True}, open(os.path.join(home, "config.json"), "w"))
srv = subprocess.Popen([os.path.join(BIN, "lemond.exe"), home, "--port", "13399"], cwd=BIN,
                       stdout=open(os.path.join(OUT, "lemond.log"), "w"), stderr=subprocess.STDOUT)
time.sleep(15)
env = dict(os.environ, LEMONADE_PORT="13399")
t = time.time()
p = subprocess.run([os.path.join(BIN, "lemonade.exe"), "config", "set", "disable_model_filtering=true"],
                   capture_output=True, text=True, env=env)
p = subprocess.run([os.path.join(BIN, "lemonade.exe"), "pull", "Qwen3.8-Flash-Next-Loom"], capture_output=True,
                   text=True, env=env, encoding="utf-8", errors="replace", timeout=4 * 3600)
rec("pull", rc=p.returncode, s=round(time.time() - t), tail=(p.stdout + p.stderr)[-400:])
srv.terminate()
srv.wait(30)

snaps = os.path.join(os.environ.get("HF_HUB_CACHE", r"C:\devlab-cache\huggingface\hub"),
                     "models--" + REPO.replace("/", "--"), "snapshots")
SNAP = os.path.join(snaps, max(os.listdir(snaps), key=lambda d: os.path.getmtime(os.path.join(snaps, d))))
rec("snapshot", path=SNAP)

# ---- 2. loom-serve from the v0.3.0 wheel
whl = os.path.join(WORK, "hrx_loom.whl")
urllib.request.urlretrieve("https://github.com/ROCm/hrx-system/releases/download/v0.3.0/hrx_loom-0.3.0-py3-none-win_amd64.whl", whl)
SDIR = os.path.join(WORK, "sdk")
with zipfile.ZipFile(whl) as z:
    for n in z.namelist():
        if n.startswith("hrx_loom-0.3.0.data/scripts/"):
            z.extract(n, SDIR)
SCRIPTS = os.path.join(SDIR, "hrx_loom-0.3.0.data", "scripts")
EXE = os.path.join(SCRIPTS, "loom-serve.exe")
p = subprocess.run([os.path.join(SCRIPTS, "amdf-info.exe")], capture_output=True, text=True, timeout=120)
open(os.path.join(OUT, "amdf-info.txt"), "w").write(p.stdout + p.stderr)
rec("baseline_mem", **mem())

LONG = ("The history of the printing press shows how a single technology can reshape science, religion, politics "
        "and everyday life across centuries. ") * 240  # ~6k tokens

# ---- 3. variants
card = json.load(open(os.path.join(SNAP, "model.json"), encoding="utf-8"))
for tag, execution, flags in VARIANTS:
    model_path = os.path.join(SNAP, "model.json")
    if execution:
        c = json.loads(json.dumps(card))
        for pr in c["presets"].values():
            pr["execution"].update(execution)
        model_path = os.path.join(SNAP, f"model_{tag}.json")
        json.dump(c, open(model_path, "w", encoding="utf-8"), indent=1)
    argv = [EXE, "--model=" + model_path, "--listen=127.0.0.1:8090", "--preset=vision-mtp", SPIN, *flags]
    log = open(os.path.join(OUT, f"{tag}.log"), "w", encoding="utf-8", errors="replace")
    t0 = time.time()
    proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, cwd=SCRIPTS)
    V = {"argv": argv[1:], "samples": []}
    R["variants"][tag] = V
    state, model_id = "timeout", None
    while time.time() - t0 < 900:
        V["samples"].append((round(time.time() - t0), mem()))
        if proc.poll() is not None:
            state = f"exited {proc.returncode}"
            break
        try:
            d = get("http://127.0.0.1:8090/v1/models").get("data") or []
            if d:
                state, model_id = "ready", d[0]["id"]
                break
            st = get("http://127.0.0.1:8090/v1/status").get("data") or []
            bad = [e["loom"].get("error") for e in st if e.get("loom", {}).get("registration") == "failed"]
            if bad:
                state, V["error"] = "failed", json.dumps(bad)[-1200:]
                break
        except Exception:
            pass
        time.sleep(2)
    V["state"], V["load_s"], V["loaded_mem"] = state, round(time.time() - t0), mem()
    if state == "ready":
        V["chat"] = post("http://127.0.0.1:8090/v1/chat/completions", {"model": model_id, "max_tokens": 64,
                         "messages": [{"role": "user", "content": "What is the capital of France? One word."}]}, 900)
        V["after_chat_mem"] = mem()
        V["long"] = post("http://127.0.0.1:8090/v1/chat/completions", {"model": model_id, "max_tokens": 64,
                         "messages": [{"role": "user", "content": LONG + "\nSummarize the text above in one sentence."}]}, 900)
        V["after_long_mem"] = mem()
        try:
            V["status"] = get("http://127.0.0.1:8090/v1/status", 30)
        except Exception as e:
            V["status"] = repr(e)
    peaks = [s[1].get("Total_Committed_gib", 0) or 0 for s in V["samples"]]
    for k in ("loaded_mem", "after_chat_mem", "after_long_mem"):
        if isinstance(V.get(k), dict):
            peaks.append(V[k].get("Total_Committed_gib", 0) or 0)
    V["peak_committed_gib"] = max(peaks or [0])
    print(f"== {tag}: {state} peak {V['peak_committed_gib']} GiB chat={V.get('chat', {}).get('ok')} "
          f"long={V.get('long', {}).get('ok')} {V.get('error', '')[:300]}", flush=True)
    save()
    proc.terminate()
    try:
        proc.wait(30)
    except subprocess.TimeoutExpired:
        proc.kill()
    subprocess.run(["taskkill", "/F", "/IM", "loom-serve.exe"], capture_output=True)
    if model_path != os.path.join(SNAP, "model.json"):
        os.remove(model_path)
    time.sleep(15)
R["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
save()

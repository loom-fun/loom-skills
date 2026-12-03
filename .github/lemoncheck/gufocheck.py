"""(gufo variant) Qwen3.8-Flash-Next-Gufo via Lemonade on Windows; memory helpers shared with the Loom sweep.

 Strix Halo: what memory does loom-serve commit, and which settings make it load?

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
$p = Get-Process gufo -ErrorAction SilentlyContinue | Select -First 1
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

# ---- gufo via Lemonade

zipfile.ZipFile(os.path.join(HERE, "lemonade-embeddable-windows.zip")).extractall(WORK)
BIN = next(os.path.join(WORK, d) for d in os.listdir(WORK) if d.startswith("lemonade-embeddable"))
home = os.path.join(WORK, "home")
os.makedirs(home)
srv = subprocess.Popen([os.path.join(BIN, "lemond.exe"), home, "--port", "13399"], cwd=BIN,
                       stdout=open(os.path.join(OUT, "lemond.log"), "w"), stderr=subprocess.STDOUT)
time.sleep(15)
env = dict(os.environ, LEMONADE_PORT="13399")


def cli(*args, timeout=600):
    t = time.time()
    p = subprocess.run([os.path.join(BIN, "lemonade.exe"), *args], capture_output=True, text=True, env=env,
                       encoding="utf-8", errors="replace", timeout=timeout)
    return {"rc": p.returncode, "s": round(time.time() - t), "out": (p.stdout + p.stderr)[-1500:]}


rec("install_gufo", **cli("backends", "install", "gufo:rocm", timeout=1800))
rec("config", **cli("config", "set", "disable_model_filtering=true"))
rec("restart", ok=True)
srv.terminate(); srv.wait(30)
srv = subprocess.Popen([os.path.join(BIN, "lemond.exe"), home, "--port", "13399"], cwd=BIN,
                       stdout=open(os.path.join(OUT, "lemond2.log"), "w"), stderr=subprocess.STDOUT)
time.sleep(15)
# The Loom package hosts the same Unsloth d96201 GGUF files Gufo's row names; reuse them (the HF mirror stalls on the
# unsloth repo's shards).
r = cli("pull", "Qwen3.8-Flash-Next-Loom", timeout=4 * 3600)
r["out"] = r["out"][-300:]
rec("pull_loom_package", **r)
srv.terminate(); srv.wait(30)
snaps = os.path.join(os.environ.get("HF_HUB_CACHE", r"C:\devlab-cache\huggingface\hub"),
                     "models--loom-fun--unsloth-Qwen3.8-Flash-Next-loom", "snapshots")
SNAP = os.path.join(snaps, max(os.listdir(snaps), key=lambda d: os.path.getmtime(os.path.join(snaps, d))))
PARAM = os.path.join(SNAP, "parameter")
GUFO = next(os.path.join(r_, f) for r_, _, fs in os.walk(os.path.join(home, "bin")) for f in fs if f.lower() == "gufo.exe")
rec("files", gufo=GUFO, param=sorted(os.listdir(PARAM)))
p = subprocess.run([GUFO, "serve", "llm", "--help"], capture_output=True, text=True, encoding="utf-8", errors="replace")
open(os.path.join(OUT, "gufo_help.txt"), "w", encoding="utf-8").write(p.stdout + p.stderr)
LONG = ("The history of the printing press shows how a single technology can reshape science, religion, politics "
        "and everyday life across centuries. ") * 240
import threading
for tag, ctx in (("native262k", ["--context", "262144"]), ("default", [])):
    argv = [GUFO, "serve", "llm", "--model", os.path.join(PARAM, "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"),
            "--served-model-name", "qfn", *ctx, "--host", "127.0.0.1", "--port", "8091",
            "--mmproj", os.path.join(PARAM, "mmproj-BF16.gguf"),
            "--speculative", "mtp", "--mtp-model", os.path.join(PARAM, "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf")]
    log = open(os.path.join(OUT, f"gufo_{tag}.log"), "w", encoding="utf-8", errors="replace")
    t0 = time.time()
    proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, cwd=os.path.dirname(GUFO))
    V = {"argv": argv[1:], "samples": []}
    R["variants"][tag] = V
    done = threading.Event()

    def sampler():
        while not done.is_set():
            V["samples"].append((round(time.time() - t0), mem()))
            done.wait(3)

    threading.Thread(target=sampler, daemon=True).start()
    state = "timeout"
    while time.time() - t0 < 1800:
        if proc.poll() is not None:
            state = f"exited {proc.returncode}"
            break
        try:
            if get("http://127.0.0.1:8091/v1/models").get("data"):
                state = "ready"
                break
        except Exception:
            pass
        time.sleep(3)
    V["state"], V["load_s"], V["loaded_mem"] = state, round(time.time() - t0), mem()
    if state == "ready":
        V["chat"] = post("http://127.0.0.1:8091/v1/chat/completions", {"model": "qfn", "max_tokens": 64,
                         "messages": [{"role": "user", "content": "What is the capital of France? One word."}]}, 900)
        V["after_chat_mem"] = mem()
        V["long"] = post("http://127.0.0.1:8091/v1/chat/completions", {"model": "qfn", "max_tokens": 64,
                         "messages": [{"role": "user", "content": LONG + "\nSummarize the text above in one sentence."}]}, 900)
        V["after_long_mem"] = mem()
    done.set()
    V["peak_committed_gib"] = max([x[1].get("total_committed_gib", 0) or 0 for x in V["samples"]] or [0])
    print(f"== {tag}: {state} peak {V['peak_committed_gib']} chat={V.get('chat', {}).get('ok')} long={V.get('long', {}).get('ok')}", flush=True)
    save()
    proc.terminate()
    try:
        proc.wait(30)
    except subprocess.TimeoutExpired:
        proc.kill()
    subprocess.run(["taskkill", "/F", "/IM", "gufo.exe"], capture_output=True)
    time.sleep(15)
R["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
save()

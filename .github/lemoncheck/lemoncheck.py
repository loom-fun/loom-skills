"""Lemonade (PR #4312 embeddable build) x Qwen3.8-Flash-Next-Loom on Windows Strix Halo.

usage: python lemoncheck.py OUTDIR
Phases (all recorded in OUTDIR/result.json, logs next to it):
  A. stock catalog, filtering on: system-info, `lemonade pull` of the Gufo and Loom rows (does the filter reject?)
  C. filtering off: pull, load and chat with Qwen3.8-Flash-Next-Loom; sample free RAM and GPU memory (adapter totals and
     loom-serve's own dedicated/shared GPU memory, Windows GPU perf counters) during load and after chat -> min_resident_gb
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile

OUT = os.path.abspath(sys.argv[1])
os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(os.environ.get("RUNNER_TEMP", OUT), "lemoncheck-work")
PORT = 13399
URL = f"http://127.0.0.1:{PORT}"
LOOM = "Qwen3.8-Flash-Next-Loom"
GUFO = "Qwen3.8-Flash-Next-Gufo"
R = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}}


def save():
    json.dump(R, open(os.path.join(OUT, "result.json"), "w"), indent=1)


def rec(name, **kw):
    R["steps"][name] = kw
    print(f"== {name}: {json.dumps(kw)[:1500]}", flush=True)
    save()


def http(path, body=None, timeout=60, method=None):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def ps(cmd):
    return subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                          capture_output=True, text=True, timeout=120).stdout.strip()


GPU_PS = r"""
$o = @{}
foreach ($c in (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples) { $o['adapter ' + $c.Path.Split('\')[-2] + ' ' + $c.Path.Split('\')[-1]] = [math]::Round($c.CookedValue / 1GB, 2) }
$p = Get-Process loom-serve -ErrorAction SilentlyContinue | Select -First 1
if ($p) {
  $o['loom_serve_private_gb'] = [math]::Round($p.PrivateMemorySize64 / 1GB, 2); $o['loom_serve_ws_gb'] = [math]::Round($p.WorkingSet64 / 1GB, 2)
  foreach ($c in (Get-Counter "\GPU Process Memory(pid_$($p.Id)*)\Dedicated Usage","\GPU Process Memory(pid_$($p.Id)*)\Shared Usage","\GPU Process Memory(pid_$($p.Id)*)\Total Committed" -ErrorAction SilentlyContinue).CounterSamples) { $k = 'loom_serve ' + $c.Path.Split('\')[-1]; $o[$k] = [math]::Round(($o[$k] + $c.CookedValue / 1GB), 2) }
}
$o | ConvertTo-Json -Compress
"""


def gpu_mem():
    try:
        return json.loads(ps(GPU_PS) or "{}")
    except Exception as e:
        return {"err": repr(e)}


def free_gb():
    try:
        return round(int(ps("(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory")) / 1048576, 1)
    except Exception:
        return None


# ---- unpack
if os.path.isdir(WORK):
    shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(WORK)
zipfile.ZipFile(os.path.join(HERE, "lemonade-embeddable-windows.zip")).extractall(WORK)
BIN = next(os.path.join(WORK, d) for d in os.listdir(WORK) if d.startswith("lemonade-embeddable"))
LEMOND, LEMONADE = os.path.join(BIN, "lemond.exe"), os.path.join(BIN, "lemonade.exe")
CATALOG = os.path.join(BIN, "resources", "server_models.json")
STOCK = open(CATALOG, encoding="utf-8").read()
R["build"] = os.path.basename(BIN)
R["stock_rows"] = {k: v for k, v in json.loads(STOCK).items() if k in (LOOM, GUFO)}
R["host"] = {"ram_total_gb": round(int(ps("(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory")) / 2**30, 1),
             "ram_free_gb": free_gb(),
             "gpu": ps("Get-CimInstance Win32_VideoController | Select Name,AdapterRAM,DriverVersion | ConvertTo-Json"),
             "os": ps("(Get-CimInstance Win32_OperatingSystem).Caption + ' ' + (Get-CimInstance Win32_OperatingSystem).BuildNumber"),
             "disk": ps("Get-PSDrive C | Select Used,Free | ConvertTo-Json")}
save()

srv = None
srv_n = 0


def start(tag):
    global srv, srv_n
    stop()
    srv_n += 1
    log = open(os.path.join(OUT, f"lemond_{srv_n}_{tag}.log"), "w", encoding="utf-8", errors="replace")
    srv = subprocess.Popen([LEMOND, os.path.join(WORK, "home"), "--port", str(PORT)], cwd=BIN,
                           stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):
        try:
            if http("/api/v1/health", timeout=5)[0] == 200:
                return True
        except Exception:
            pass
        time.sleep(1)
    rec(f"start_{tag}", ok=False)
    return False


def stop():
    global srv
    if srv:
        srv.terminate()
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()
        srv = None
    subprocess.run(["taskkill", "/F", "/IM", "loom-serve.exe"], capture_output=True)


def cli(args, timeout):
    env = dict(os.environ, LEMONADE_PORT=str(PORT))
    t = time.time()
    try:
        p = subprocess.run([LEMONADE, *args], capture_output=True, text=True, timeout=timeout, env=env,
                           encoding="utf-8", errors="replace")
        return {"rc": p.returncode, "s": round(time.time() - t), "out": (p.stdout + p.stderr)[-3000:]}
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"")
        out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
        return {"rc": "timeout", "s": round(time.time() - t), "out": out[-3000:]}


def catalog(rows):
    d = json.loads(STOCK)
    for name, patch in rows.items():
        d[name].update(patch)
    open(CATALOG, "w", encoding="utf-8").write(json.dumps(d, indent=4))


def filter_verdict(tag, model):
    """Does `lemonade pull` reject the model on size? A pull that starts downloading is cancelled after 120 s."""
    r = cli(["pull", model], timeout=120)
    r["filtered"] = "filtered out" in r["out"] or "not available on this system" in r["out"]
    rec(tag, **r)
    stop()  # cancel any download it started
    return r["filtered"]


# ---- D. loom-serve alone (hrx-loom 0.3.0 from PyPI, as the card's Quick start), on the HF snapshot lemond pulled
def phase_d(tag, extra):
    snaps = os.path.join(os.environ.get("HF_HUB_CACHE", r"C:\devlab-cache\huggingface\hub"),
                         "models--loom-fun--unsloth-Qwen3.8-Flash-Next-loom", "snapshots")
    if not os.path.isdir(snaps):
        rec(tag, ok=False, err="no snapshot at " + snaps)
        return
    snap = os.path.join(snaps, sorted(os.listdir(snaps), key=lambda d: os.path.getmtime(os.path.join(snaps, d)))[-1])
    sdir = os.path.join(WORK, "loom-serve-0.3.0")
    if not os.path.isdir(sdir):
        zp = os.path.join(WORK, "loom-serve.zip")
        urllib.request.urlretrieve("https://github.com/ROCm/hrx-system/releases/download/v0.3.0/loom-serve-0.3.0-win_amd64.zip", zp)
        zipfile.ZipFile(zp).extractall(sdir)
    exe = next(os.path.join(r, f) for r, _, fs in os.walk(sdir) for f in fs if f.lower() == "loom-serve.exe")
    rec("D_exe", exe=exe)
    argv = [exe, "--model=" + os.path.join(snap, "model.json"), "--listen=127.0.0.1:8090", "--preset=vision-mtp",
            "--device=amdgpu://?completion_spin_ns=4294967295", *extra]
    base = gpu_mem()
    log = open(os.path.join(OUT, f"{tag}_loom_serve.log"), "w", encoding="utf-8", errors="replace")
    t0 = time.time()
    proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
    samples, state, err = [], "timeout", ""
    while time.time() - t0 < 1800:
        samples.append((round(time.time() - t0), free_gb(), gpu_mem()))
        if proc.poll() is not None:
            state = f"exited {proc.returncode}"
            break
        try:
            with urllib.request.urlopen("http://127.0.0.1:8090/v1/models", timeout=5) as r:
                models = json.loads(r.read())
            if models.get("data"):
                state = "ready"
                break
            with urllib.request.urlopen("http://127.0.0.1:8090/v1/status", timeout=5) as r:
                st = json.loads(r.read())
            bad = [e for e in st.get("data", []) if e.get("loom", {}).get("registration") == "failed"]
            if bad:
                state, err = "failed", json.dumps(bad)[-1500:]
                break
        except Exception:
            pass
        time.sleep(5)
    R[tag + "_samples"] = samples
    rec(tag + "_load", argv=argv[1:], state=state, s=round(time.time() - t0), err=err, baseline=base,
        loaded=gpu_mem())
    if state == "ready":
        try:
            body = json.dumps({"model": models["data"][0]["id"], "max_tokens": 200, "messages": [{"role": "user", "content":
                               "What is the capital of France? One word."}]}).encode()
            req = urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=900) as r:
                out = r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            out = f"HTTP {e.code} " + e.read().decode("utf-8", "replace")
        except Exception as e:
            out = repr(e)
        rec(tag + "_chat", body=out[-1500:], after=gpu_mem(), free_gb=free_gb())
    proc.terminate()
    try:
        proc.wait(30)
    except subprocess.TimeoutExpired:
        proc.kill()
    time.sleep(10)


# ---- A. stock catalog
catalog({})
if start("stock"):
    st, si = http("/api/v1/system-info", timeout=120)
    R["system_info"] = json.loads(si) if st == 200 else si
    save()
    filter_verdict("A_pull_gufo_stock", GUFO)
    start("stock2")
    filter_verdict("A_pull_loom_stock", LOOM)

# ---- C. filtering off: pull, load, chat
if start("nofilter"):
    rec("C_config_set", **cli(["config", "set", "disable_model_filtering=true"], timeout=60))
    start("nofilter2")
    r = cli(["pull", LOOM], timeout=4 * 3600)
    rec("C_pull_loom", **r)
    stop()
    for tag, extra in (("D_fixed", ["--pool_backing=fixed"]), ("D_default", [])):
        try:
            phase_d(tag, extra)
        except Exception as e:
            rec(tag, ok=False, err=repr(e))
    start("nofilter3")
    samples = []
    done = threading.Event()

    def sampler():
        while not done.is_set():
            samples.append((round(time.time() - t0), free_gb(), gpu_mem()))
            done.wait(10)

    t0 = time.time()
    threading.Thread(target=sampler, daemon=True).start()
    try:
        st, body = http("/api/v1/load", {"model_name": LOOM}, timeout=3600)
    except Exception as e:
        st, body = "exc", repr(e)
    rec("C_gpu_mem_after_load", **gpu_mem())
    rec("C_load_loom", status=st, s=round(time.time() - t0), body=body[-3000:])
    if st == 200:
        t1 = time.time()
        try:
            st2, body2 = http("/api/v1/chat/completions", {"model": LOOM, "max_tokens": 200,
                              "messages": [{"role": "user", "content": "What is the capital of France? One word."}]},
                              timeout=900)
        except Exception as e:
            st2, body2 = "exc", repr(e)
        rec("C_chat_loom", status=st2, s=round(time.time() - t1), body=body2[-3000:])
        rec("C_gpu_mem_after_chat", **gpu_mem())
        rec("C_health_loaded", body=http("/api/v1/health", timeout=30)[1][-2000:])
    done.set()
    R["C_free_ram_gb_samples"] = samples
    R["C_min_free_ram_gb"] = min((s[1] for s in samples if s[1] is not None), default=None)
    save()
stop()
# keep the loom-serve logs lemond wrote, if any
for root, _, files in os.walk(os.path.join(WORK, "home")):
    for f in files:
        if f.endswith(".log") or f == "config.json":
            shutil.copy(os.path.join(root, f), os.path.join(OUT, "home_" + f))
R["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
save()

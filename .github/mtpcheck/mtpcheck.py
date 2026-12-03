"""Qwen3.8-27B Q4_K_M short decode on Windows Strix Halo: llama.cpp MTP (off / default / n-max 3) and Loom,
card prompt vs a thinking-on physics prompt (greedy and Qwen/Unsloth-Studio sampling). usage: python mtpcheck.py OUTDIR"""
import glob, json, os, shutil, subprocess, sys, time, urllib.request, zipfile

OUT = os.path.abspath(sys.argv[1]); os.makedirs(OUT, exist_ok=True)
WORK = os.path.join(os.environ.get("RUNNER_TEMP", OUT), "mtpcheck-work")
shutil.rmtree(WORK, ignore_errors=True); os.makedirs(WORK)
R = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "env": {}, "runs": []}
PORT = 8091
U = f"http://127.0.0.1:{PORT}"


def save():
    json.dump(R, open(os.path.join(OUT, "result.json"), "w"), indent=1)


def sh(cmd, timeout=600):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    return (p.stdout + p.stderr).strip()


R["env"]["powercfg"] = sh(["powercfg", "/getactivescheme"])
R["env"]["cpu"] = sh(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_VideoController | Select Name,DriverVersion | ConvertTo-Json -Compress)"])
save()

# ---- GGUF (Loom package + its checkpoint via loom-fetch; llama.cpp serves the same file)
VENV = os.path.join(WORK, "venv")
sh([sys.executable, "-m", "venv", VENV])
PY = os.path.join(VENV, "Scripts", "python.exe")
R["env"]["pip"] = sh([PY, "-m", "pip", "install", "-q", "hrx-loom[hf]==0.3.0"], 1800)[-500:]
PKG = os.path.join(WORK, "q38")
t = time.time()
R["env"]["fetch"] = sh([os.path.join(VENV, "Scripts", "loom-fetch.exe"), "huggingface:loom-fun/bartowski-Qwen3.8-27B-loom:chat", "--output=" + PKG], 4 * 3600)[-800:]
R["env"]["fetch_s"] = round(time.time() - t)
g = [p for p in glob.glob(os.path.join(PKG, "**", "Qwen3.8-27B-Q4_K_M.gguf"), recursive=True)]
if not g:
    from_hf = sh([PY, "-c", "from huggingface_hub import hf_hub_download as d;print(d('bartowski/Qwen3.8-27B-GGUF','Qwen3.8-27B-Q4_K_M.gguf',revision='87410e7b9a5c21e6ca70c0c9cc5237de909fe621'))"], 4 * 3600)
    g = [from_hf.splitlines()[-1]]
GGUF = os.path.realpath(g[0])
R["env"]["gguf"] = [GGUF, os.path.getsize(GGUF)]
save()


def fetch_zip(url, name):
    d = os.path.join(WORK, name); z = d + ".zip"
    urllib.request.urlretrieve(url, z)
    zipfile.ZipFile(z).extractall(d)
    return os.path.dirname(glob.glob(os.path.join(d, "**", "llama-server.exe"), recursive=True)[0])


ENGINES = {
    "rocm-b1396": fetch_zip("https://github.com/lemonade-sdk/llamacpp-rocm/releases/download/b1396/llama-b1396-windows-rocm-gfx1151-x64.zip", "rocm1396"),
    "rocm-b1374": fetch_zip("https://github.com/lemonade-sdk/llamacpp-rocm/releases/download/b1374/llama-b1374-windows-rocm-gfx1151-x64.zip", "rocm1374"),
    "vulkan-b12966": fetch_zip("https://github.com/ggml-org/llama.cpp/releases/download/b12966/llama-b12966-bin-win-vulkan-x64.zip", "vk12966"),
}

ESSAY = "Write a detailed 300-word essay about the history of the printing press."
BALL = "How long would it take for a ball dropped from 10 meter height to hit the ground?"
QWEN_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
REQUESTS = [  # name, prompt, max_tokens, thinking, sampling
    ("card_essay_nothink_greedy", ESSAY, 300, False, {"temperature": 0}),
    ("ball_think_greedy", BALL, 2048, True, {"temperature": 0}),
    ("ball_think_studio_sampling", BALL, 2048, True, QWEN_SAMPLING),
    ("ball_nothink_greedy", BALL, 512, False, {"temperature": 0}),
]
REPS = 2


def stream(body, timeout=1800):
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; n = 0; timings = None; text = ""; usage = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: {"):
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            timings = d.get("timings") or timings
            for ch in d.get("choices", []):
                dl = ch.get("delta", {})
                piece = (dl.get("reasoning_content") or "") + (dl.get("content") or "")
                if piece:
                    now = time.perf_counter(); first = first or now; last = now; text += piece
    toks = (usage or {}).get("completion_tokens", 0)
    out = {"tokens": toks, "ttft_s": round(first - t0, 3) if first else None,
           "client_decode_tps": round((toks - 1) / (last - first), 2) if first and last > first and toks > 1 else None,
           "tail": text[-160:]}
    if timings:
        out["server_decode_tps"] = round(timings.get("predicted_per_second", 0), 2)
        if timings.get("draft_n"):
            out["draft_n"], out["draft_accepted"] = timings["draft_n"], timings.get("draft_n_accepted")
            out["acceptance"] = round(timings.get("draft_n_accepted", 0) / timings["draft_n"], 3)
    return out


def wait_ready(proc, timeout=900):
    t = time.time()
    while time.time() - t < timeout:
        if proc.poll() is not None:
            return f"exited {proc.returncode}"
        try:
            with urllib.request.urlopen(U + "/v1/models", timeout=5) as r:
                d = json.loads(r.read()).get("data") or []
            if d:
                try:  # llama-server answers /v1/models while loading; /health says ok when ready
                    with urllib.request.urlopen(U + "/health", timeout=5) as h:
                        if h.status != 200:
                            raise RuntimeError
                except urllib.error.HTTPError:
                    time.sleep(2); continue
                except Exception:
                    pass
                return "ready:" + d[0]["id"]
        except Exception:
            pass
        time.sleep(2)
    return "timeout"


def kill_all():
    for im in ("llama-server.exe", "loom-serve.exe"):
        subprocess.run(["taskkill", "/F", "/IM", im], capture_output=True)
    time.sleep(10)


def measure(tag, argv, cwd, model_field):
    kill_all()
    log = open(os.path.join(OUT, tag + ".log"), "w", encoding="utf-8", errors="replace")
    t0 = time.time()
    proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, cwd=cwd)
    st = wait_ready(proc)
    run = {"tag": tag, "argv": argv[1:], "state": st, "load_s": round(time.time() - t0), "rows": {}}
    R["runs"].append(run); save()
    print(f"== {tag}: {st} in {run['load_s']} s", flush=True)
    if st.startswith("ready"):
        mid = st.split(":", 1)[1] if model_field else None
        for name, prompt, mt, think, samp in [("warmup",) + REQUESTS[0][1:]] + REQUESTS:
            reps = 1 if name == "warmup" else REPS
            for i in range(reps):
                body = {"messages": [{"role": "user", "content": f"{prompt}" if i == 0 else f"{prompt} "},
                                     ], "max_tokens": mt, "chat_template_kwargs": {"enable_thinking": think}, **samp}
                if mid: body["model"] = mid
                if "temperature" in samp and samp["temperature"] == 0 and i: body["messages"][0]["content"] = f"(take {i}) {prompt}"
                body["cache_prompt"] = False
                try:
                    res = stream(body)
                except Exception as e:
                    res = {"error": repr(e)[:400]}
                run["rows"].setdefault(name, []).append(res)
                print(f"   {name}[{i}]: {json.dumps({k: v for k, v in res.items() if k != 'tail'})}", flush=True)
                save()
    proc.terminate()
    try: proc.wait(30)
    except subprocess.TimeoutExpired: proc.kill()


SPEC = {"nospec": [], "mtp-default": ["--spec-type", "draft-mtp"], "mtp-n3": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]}
PLAN = [("rocm-b1396", s) for s in SPEC] + [("vulkan-b12966", s) for s in SPEC] + [("rocm-b1374", "mtp-default"), ("rocm-b1374", "mtp-n3")]
for eng, s in PLAN:
    d = ENGINES[eng]
    ctx = "36864" if eng.startswith("vulkan") else "65536"
    argv = [os.path.join(d, "llama-server.exe"), "-m", GGUF, "-ngl", "99", "-cram", "0", "-c", ctx, "-np", "1",
            "--host", "127.0.0.1", "--port", str(PORT), "--jinja", *SPEC[s]]
    measure(f"{eng}_{s}", argv, d, False)

# ---- Loom 0.3.0, card preset and flags
LS = os.path.join(VENV, "Scripts", "loom-serve.exe")
measure("loom-0.3.0_card", [LS, "--model=" + os.path.join(PKG, "model.json"), f"--listen=127.0.0.1:{PORT}", "--device=amdgpu://?completion_spin_ns=4294967295", "--pool_backing=fixed"], WORK, True)
kill_all()

# ---- summary: median decode tok/s per run x request
S = {}
for r in R["runs"]:
    for name, rows in r["rows"].items():
        if name == "warmup": continue
        vals = sorted(x.get("server_decode_tps") or x.get("client_decode_tps") or 0 for x in rows)
        acc = [x["acceptance"] for x in rows if "acceptance" in x]
        S.setdefault(r["tag"], {})[name] = {"tps": vals[len(vals) // 2] if vals else None, "all": vals,
                                             "acc": acc, "tokens": [x.get("tokens") for x in rows]}
R["summary"] = S
R["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
save()
print(json.dumps(S, indent=1))

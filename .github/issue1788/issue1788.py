"""Reproduce loom-skills issue #1788 (Qwen3.5-2B on Loom via Lemonade, Windows) on a DevLab Windows Strix Halo runner.

usage: python issue1788.py SDK REVISION OUTDIR [--only RUN[,RUN...]]
  SDK       hrx-loom version, e.g. 0.2.0 (what Lemonade 2026.49.0 ships) or 0.3.0
  REVISION  package revision on HF, e.g. v0.2.0 (the tag Lemonade fetches for 0.2.0) or main

Every Loom run serves the package with the args its info.json records for strix-halo (what Lemonade starts), with the
preset's execution edited per run. llama.cpp Vulkan b12633 (the issue's build) runs the same probes on the same runner.
Results: OUTDIR/result.json plus server logs. Every probe is independent: a failure is recorded and the job continues.
"""
import argparse
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile

ap = argparse.ArgumentParser()
ap.add_argument("sdk")
ap.add_argument("revision")
ap.add_argument("outdir")
ap.add_argument("--only", default="")
a = ap.parse_args()

REPO = "loom-fun/unsloth-Qwen3.5-2B-loom"
LLAMA_TAG = "b12633"
OUT = os.path.abspath(a.outdir)
os.makedirs(OUT, exist_ok=True)
WORK = os.path.join(os.environ.get("RUNNER_TEMP", OUT), "i1788-work")
os.makedirs(WORK, exist_ok=True)
PORT = 8080
URL = f"http://127.0.0.1:{PORT}"
R = {"sdk": a.sdk, "revision": a.revision, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "env": {}, "runs": {}}


def save():
    json.dump(R, open(os.path.join(OUT, "result.json"), "w"), indent=1)


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def psout(cmd, timeout=120):
    try:
        return subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True,
                              text=True, timeout=timeout).stdout.strip()
    except Exception as e:
        return f"error: {e}"


def http(path, body=None, timeout=900, raw=False):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            b = r.read()
            return b if raw else json.loads(b)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:600]}")


# -- environment ---------------------------------------------------------------------------------------------------
R["env"]["gpu"] = psout("(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + ' / driver ' + $_.DriverVersion }) -join '; '")
R["env"]["cpu"] = psout("(Get-CimInstance Win32_Processor).Name")
R["env"]["ram_gb"] = psout("[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)")
R["env"]["os"] = psout("(Get-CimInstance Win32_OperatingSystem).Caption + ' ' + (Get-CimInstance Win32_OperatingSystem).BuildNumber")
R["env"]["runner"] = os.environ.get("RUNNER_NAME")


def cpu_busy():
    v = psout("(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 1 -MaxSamples 3).CounterSamples | "
              "Measure-Object -Property CookedValue -Average | ForEach-Object { [math]::Round($_.Average,1) }")
    try:
        return float(v)
    except ValueError:
        return v


R["env"]["cpu_busy_pct_idle"] = cpu_busy()
R["env"]["top_cpu"] = psout("Get-Process | Sort-Object CPU -Descending | Select-Object -First 8 Name,CPU,Id | "
                            "ConvertTo-Json -Compress")
save()


def gpu_mem(names):
    """Dedicated / shared GPU memory (MB) of the processes named NAMES, and of the adapter."""
    out = {}
    pids = psout("(Get-Process -Name %s -ErrorAction SilentlyContinue | ForEach-Object { $_.Id }) -join ','" %
                 ",".join(names)).strip()
    out["pids"] = pids
    for kind in ("Dedicated Usage", "Shared Usage"):
        tot = 0.0
        for pid in [p for p in pids.split(",") if p]:
            v = psout(f"((Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\{kind}' -ErrorAction SilentlyContinue)."
                      "CounterSamples | Measure-Object -Property CookedValue -Sum).Sum")
            try:
                tot += float(v or 0)
            except ValueError:
                pass
        out["proc_" + kind.split()[0].lower() + "_mb"] = round(tot / 2**20)
        v = psout(f"((Get-Counter '\\GPU Adapter Memory(*)\\{kind}' -ErrorAction SilentlyContinue).CounterSamples | "
                  "Measure-Object -Property CookedValue -Sum).Sum")
        try:
            out["adapter_" + kind.split()[0].lower() + "_mb"] = round(float(v or 0) / 2**20)
        except ValueError:
            out["adapter_" + kind.split()[0].lower() + "_mb"] = v
    ws = psout("(Get-Process -Name %s -ErrorAction SilentlyContinue | Measure-Object -Property WorkingSet64 -Sum).Sum" %
               ",".join(names))
    try:
        out["proc_working_set_mb"] = round(float(ws or 0) / 2**20)
    except ValueError:
        pass
    return out


R["env"]["adapter_mem_before"] = gpu_mem(["nonexistent-process"])
save()

# -- install Loom and the package ------------------------------------------------------------------------------------
venv = os.path.join(WORK, "venv")
subprocess.run([sys.executable, "-m", "venv", venv], check=True)
VPY = os.path.join(venv, "Scripts", "python.exe")
env = dict(os.environ)
env["PATH"] = os.path.join(venv, "Scripts") + os.pathsep + env["PATH"]
env["VIRTUAL_ENV"] = venv
subprocess.run([VPY, "-m", "pip", "install", "-q", f"hrx-loom[hf]=={a.sdk}", "jinja2", "tokenizers"], env=env,
               check=True)
PKG = os.path.join(WORK, "pkg")
card_url = f"https://huggingface.co/{REPO}/resolve/{a.revision}/model.json"
t = time.time()
p = subprocess.run([os.path.join(venv, "Scripts", "loom-fetch.exe"), card_url, "--preset", "chat",
                    "--materialize=copy", "--output", PKG, "--no-input"], env=env, capture_output=True, text=True)
R["env"]["fetch"] = {"rc": p.returncode, "s": round(time.time() - t), "tail": (p.stdout + p.stderr)[-1500:]}
save()
if p.returncode:
    sys.exit("loom-fetch failed")
info = json.loads(urllib.request.urlopen(f"https://huggingface.co/{REPO}/resolve/{a.revision}/info.json",
                                         timeout=120).read())
qs = info["devices"]["strix-halo"]["quick_start"]
R["env"]["quick_start"] = qs
CARD = os.path.join(PKG, "model.json")
CARD0 = json.load(open(CARD))
GGUF = os.path.join(PKG, "parameter", "Qwen3.5-2B-Q4_K_M.gguf")
TOKJSON = os.path.join(PKG, "tokenizer.json")
save()

# -- workloads -----------------------------------------------------------------------------------------------------
WORDS = ("the river city market winter engine garden letter mountain signal harbor lantern orchard copper bridge "
         "valley council meadow archive compass thunder village quarry ribbon basket canal tower stone weaver season "
         "promise distant quiet bright careful ancient sudden gentle narrow hollow golden silver").split()


def text_words(n, seed):
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        out.append(rnd.choice(WORDS))
        if i % 13 == 12:
            out[-1] += "."
    return " ".join(out)


def make_tools(n=29):
    rnd = random.Random(1788)
    tools = []
    for i in range(n):
        props = {}
        for j in range(4):
            props[f"arg_{j}_{rnd.choice(WORDS)}"] = {"type": rnd.choice(["string", "integer", "boolean"]),
                                                    "description": text_words(18, i * 10 + j)}
        tools.append({"type": "function", "function": {
            "name": f"tool_{i:02d}_{rnd.choice(WORDS)}",
            "description": text_words(170, 5000 + i),
            "parameters": {"type": "object", "properties": props, "required": list(props)[:2]}}})
    return tools


TOOLS = make_tools()
BASE_SYSTEM = ("You are a careful agent working in a file system. Use the tools when they help.\n" +
               text_words(900, 77))
SYSTEMS = {"S1": "Role: research assistant for project alpha.\n" + BASE_SYSTEM,
           "S2": "Role: research assistant for project beta.\n" + BASE_SYSTEM,
           "S3": "Role: code reviewer for project gamma.\n" + BASE_SYSTEM}
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}
THINK = {"chat_template_kwargs": {"enable_thinking": True}}


def stream_chat(body, timeout=900, seps=None):
    """Streamed chat completion -> dict(ttft, total, completion_tokens, usage, content, reasoning, tool_calls, last)."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body, separators=seps).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    last_tok = None
    content, reasoning, usage, last, tcs, finish = [], [], None, None, {}, None
    n_chunks = 0
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:600]}")
    with r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            o = json.loads(d)
            last = o
            if o.get("usage"):
                usage = o["usage"]
            for ch in o.get("choices") or []:
                delta = ch.get("delta") or {}
                got = False
                if delta.get("content"):
                    content.append(delta["content"]); got = True
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"]); got = True
                for tc in delta.get("tool_calls") or []:
                    got = True
                    k = tc.get("index", 0)
                    cur = tcs.setdefault(k, {"id": tc.get("id"), "type": "function",
                                             "function": {"name": "", "arguments": ""}})
                    f = tc.get("function") or {}
                    cur["function"]["name"] += f.get("name") or ""
                    cur["function"]["arguments"] += f.get("arguments") or ""
                    if tc.get("id"):
                        cur["id"] = tc["id"]
                if got:
                    n_chunks += 1
                    now = time.time()
                    if first is None:
                        first = now
                    last_tok = now
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    t1 = time.time()
    ct = (usage or {}).get("completion_tokens") or n_chunks
    dec = (ct - 1) / (last_tok - first) if first and last_tok and last_tok > first and ct > 1 else None
    return {"ttft": round((first or t1) - t0, 3), "total": round(t1 - t0, 3), "completion_tokens": ct,
            "decode_tps": round(dec, 1) if dec else None, "usage": usage, "content": "".join(content),
            "reasoning": "".join(reasoning), "tool_calls": [tcs[k] for k in sorted(tcs)], "finish": finish,
            "last_chunk_keys": sorted((last or {}).keys()), "timings": (last or {}).get("timings")}


def cached_of(res):
    u = res.get("usage") or {}
    c = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    if c is None and res.get("timings"):
        c = res["timings"].get("cache_n")
    return c


STORY = [{"role": "user", "content": "Write a long, detailed story about a lighthouse keeper and a storm. "
          "Keep writing for at least 1500 words."}]


def decode_probe(model, sampling, reps, max_tokens=256, label=""):
    vals, outs = [], []
    for i in range(reps):
        body = {"model": model, "messages": STORY, "max_tokens": max_tokens, **NOTHINK, **sampling}
        if "seed" not in sampling and sampling.get("temperature", 0) > 0:
            body["seed"] = 100 + i
        r = stream_chat(body)
        vals.append(r["decode_tps"])
        outs.append({k: r[k] for k in ("decode_tps", "completion_tokens", "ttft", "finish")})
    good = [v for v in vals if v]
    return {"median_tps": round(statistics.median(good), 1) if good else None, "runs": outs}


def prefill_probe(model, words, reps):
    res = []
    for i in range(reps):
        doc = f"[doc {random.random():.9f}]\n" + text_words(words, 9000 + i)
        r = stream_chat({"model": model, "messages": [{"role": "user", "content": doc + "\n\nSummarize in one line."}],
                         "max_tokens": 8, "temperature": 0, **NOTHINK})
        pt = (r["usage"] or {}).get("prompt_tokens")
        res.append({"prompt_tokens": pt, "cached": cached_of(r), "ttft": r["ttft"],
                    "prefill_tps": round(pt / r["ttft"], 1) if pt and r["ttft"] else None})
    good = [x["prefill_tps"] for x in res if x["prefill_tps"]]
    return {"median_tps": round(statistics.median(good), 1) if good else None, "runs": res}


def parallel_probe(model, n=3, max_tokens=256):
    results = [None] * n
    def worker(i):
        try:
            results[i] = stream_chat({"model": model, "messages": [{"role": "user", "content":
                                      f"Story {i}: " + STORY[0]["content"]}], "max_tokens": max_tokens,
                                      "temperature": 0, **NOTHINK})
        except Exception as e:
            results[i] = {"error": str(e)}
    t0 = time.time()
    th = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    [x.start() for x in th]
    [x.join() for x in th]
    wall = time.time() - t0
    toks = sum((r or {}).get("completion_tokens") or 0 for r in results)
    return {"agg_tps": round(toks / wall, 1), "tokens": toks, "wall": round(wall, 2)}


def perf(model):
    out = {"decode_t0": decode_probe(model, {"temperature": 0}, 5),
           "prefill_8k": prefill_probe(model, 7500, 3),
           "parallel3": [parallel_probe(model) for _ in range(2)]}
    return out


def scenario(model, think):
    """Issue item 1: agent chats with a ~11.5k-token tools+system prompt. Chat D's system prompt differs in its first
    line. The client sends the assistant's content and tool calls back (reasoning dropped, as OpenAI clients do)."""
    plan = [("A", "S1", 5), ("B", "S1", 2), ("C", "S1", 2), ("D", "S2", 3), ("E", "S1", 2), ("F", "S3", 2),
            ("G", "S1", 2), ("H", "S2", 2)]
    rows = []
    for chat, sysname, steps in plan:
        msgs = [{"role": "system", "content": SYSTEMS[sysname]},
                {"role": "user", "content": f"Question {chat}: " + text_words(25, ord(chat))}]
        for s in range(steps):
            try:
                r = stream_chat({"model": model, "messages": msgs, "tools": TOOLS, "max_tokens": 160 if not think else 400,
                                 "temperature": 0, **(THINK if think else NOTHINK)})
            except Exception as e:
                rows.append({"chat": chat, "sys": sysname, "step": s, "error": str(e)[:300]})
                break
            pt = (r["usage"] or {}).get("prompt_tokens")
            c = cached_of(r)
            rows.append({"chat": chat, "sys": sysname, "step": s, "prompt_tokens": pt, "cached": c,
                         "ttft": r["ttft"], "total": r["total"], "finish": r["finish"],
                         "n_calls": len(r["tool_calls"])})
            log(f"  scenario think={think} {chat}{s} {sysname} prompt={pt} cached={c} ttft={r['ttft']}")
            am = {"role": "assistant", "content": r["content"]}
            if r["tool_calls"]:
                am["tool_calls"] = r["tool_calls"]
            msgs.append(am)
            if r["tool_calls"]:
                for k, tc in enumerate(r["tool_calls"]):
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id") or f"call_{k}",
                                 "content": "Result: " + text_words(60, 300 + s * 7 + k)})
            else:
                msgs.append({"role": "user", "content": "Continue: " + text_words(20, 400 + s)})
    return rows


def sampling_sweep(model):
    sets = {"t0": {"temperature": 0}, "t0.7": {"temperature": 0.7}, "t0.7_p0.95": {"temperature": 0.7, "top_p": 0.95},
            "t0.7_p0.8_k20": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
            "t0.7_k40": {"temperature": 0.7, "top_k": 40}, "t1.0": {"temperature": 1.0},
            "t0.7_p0.8_k20_pp1.5": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}}
    out = {}
    for k, v in sets.items():
        try:
            out[k] = decode_probe(model, v, 3)
        except Exception as e:
            out[k] = {"error": str(e)[:400]}
        log(f"  sampling {k}: {out[k].get('median_tps')}")
    return out


def json_mode(model):
    out = {}
    msgs = [{"role": "user", "content": "Describe a fictional person with fields name (string) and age (integer)."}]
    schema = {"type": "json_schema", "json_schema": {"name": "person", "schema": {
        "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"], "additionalProperties": False}}}
    for name, rf in (("json_object", {"type": "json_object"}), ("json_schema", schema)):
        try:
            r = http("/v1/chat/completions", {"model": model, "messages": msgs, "max_tokens": 200, "temperature": 0,
                                              "response_format": rf, **NOTHINK})
            c = r["choices"][0]["message"].get("content") or ""
            try:
                json.loads(c)
                ok = True
            except ValueError:
                ok = False
            out[name] = {"bare_json": ok, "content": c[:400]}
        except Exception as e:
            out[name] = {"error": str(e)[:400]}
    return out


def timings_probe(model):
    r = http("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "Hi"}],
                                      "max_tokens": 16, "temperature": 0, **NOTHINK})
    s = stream_chat({"model": model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 16,
                     "temperature": 0, **NOTHINK})
    return {"response_keys": sorted(r.keys()), "usage": r.get("usage"), "timings": r.get("timings"),
            "stream_last_chunk_keys": s["last_chunk_keys"], "stream_timings": s["timings"]}


def penalties(model):
    msgs = [{"role": "user", "content": "Write the word apple 40 times, separated by spaces, then one sentence about fruit."}]
    base = {"model": model, "messages": msgs, "max_tokens": 96, "temperature": 0.8, "seed": 7, **NOTHINK}
    variants = {"base": {}, "base_again": {}, "top_k1": {"top_k": 1}, "presence_penalty2": {"presence_penalty": 2.0},
                "frequency_penalty2": {"frequency_penalty": 2.0}, "repeat_penalty2": {"repeat_penalty": 2.0},
                "min_p0.9": {"min_p": 0.9}, "unknown_field": {"foo_bar_baz": 1}}
    out = {}
    for k, v in variants.items():
        try:
            r = http("/v1/chat/completions", dict(base, **v))
            c = r["choices"][0]["message"].get("content") or ""
            out[k] = {"apple_count": c.lower().count("apple"), "text": c[:300]}
        except Exception as e:
            out[k] = {"error": str(e)[:300]}
    b = out.get("base", {}).get("text")
    for k in out:
        if "text" in out[k]:
            out[k]["same_as_base"] = out[k]["text"] == b
    # T=0 control: a penalty that is applied must change a greedy repetition.
    g = {"model": model, "messages": msgs, "max_tokens": 96, "temperature": 0, **NOTHINK}
    try:
        g0 = http("/v1/chat/completions", g)["choices"][0]["message"].get("content") or ""
        g1 = http("/v1/chat/completions", dict(g, presence_penalty=2.0, frequency_penalty=2.0))["choices"][0][
            "message"].get("content") or ""
        out["greedy_penalized_differs"] = g0 != g1
        out["greedy_counts"] = [g0.lower().count("apple"), g1.lower().count("apple")]
    except Exception as e:
        out["greedy"] = {"error": str(e)[:300]}
    return out


def token_count(model, engine):
    """Issue question: 11,569 (Loom) vs 12,410 (llama.cpp) prompt tokens for the same tools prompt."""
    body = {"model": model, "messages": [{"role": "system", "content": SYSTEMS["S1"]},
                                         {"role": "user", "content": "Question: list the files."}],
            "tools": TOOLS, **NOTHINK}
    out = {}
    json.dump(body, open(os.path.join(OUT, "tools_body.json"), "w"))
    if engine == "loom":
        for name, seps in (("spaced_json", (", ", ": ")), ("compact_json", (",", ":"))):
            try:
                r = http("/v1/chat/completions/input_tokens", json.dumps(body, separators=seps).encode())
                out[name] = r
            except Exception as e:
                out[name] = {"error": str(e)[:300]}
            try:
                s = stream_chat(dict(json.loads(json.dumps(body)), max_tokens=1, temperature=0))
                out[name + "_usage_prompt"] = (s["usage"] or {}).get("prompt_tokens")
            except Exception as e:
                out[name + "_usage_prompt"] = str(e)[:200]
    else:
        try:
            tmpl = http("/apply-template", body)
            prompt = tmpl.get("prompt")
            open(os.path.join(OUT, "llama_rendered_tools_prompt.txt"), "w", encoding="utf-8").write(prompt)
            tk = http("/tokenize", {"content": prompt, "add_special": False, "parse_special": True})
            out["llama_tokens"] = len(tk.get("tokens", []))
            props = http("/props")
            open(os.path.join(OUT, "llama_chat_template.jinja"), "w", encoding="utf-8").write(props.get("chat_template", ""))
            # Reference: HF semantics (jinja2, tojson = json.dumps without key sorting), package tokenizer.
            ref = subprocess.run([VPY, os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_ref.py"), os.path.join(OUT, "llama_chat_template.jinja"),
                                  TOKJSON, os.path.join(OUT, "tools_body.json"), os.path.join(OUT, "llama_rendered_tools_prompt.txt"),
                                  os.path.join(OUT, "hf_rendered_tools_prompt.txt")], capture_output=True, text=True, env=env)
            out["hf_reference"] = ref.stdout.strip()[-1500:] or ref.stderr[-1500:]
        except Exception as e:
            out["error"] = str(e)[:400]
        s = stream_chat(dict(body, max_tokens=1, temperature=0))
        out["usage_prompt"] = (s["usage"] or {}).get("prompt_tokens")
    return out


# -- servers -------------------------------------------------------------------------------------------------------
SRV = None


def stop():
    global SRV
    if SRV:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(SRV.pid)], capture_output=True)
        SRV = None
    psout("Stop-Process -Name loom-serve,llama-server -Force -ErrorAction SilentlyContinue")
    time.sleep(5)


def wait_ready(logpath, timeout=1200):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if SRV.poll() is not None:
            return None
        try:
            d = http("/v1/models", timeout=10)
            mid = d["data"][0]["id"]
            # llama.cpp answers /v1/models while loading
            try:
                http("/health", timeout=10)
            except Exception:
                pass
            return mid
        except Exception:
            time.sleep(3)
    return None


def start_loom(name, execution_patch, backing):
    global SRV
    card = json.loads(json.dumps(CARD0))
    card["presets"]["chat"]["execution"].update(execution_patch)
    json.dump(card, open(CARD, "w"), indent=1)
    args = [a_ for a_ in qs["args"] if not a_.startswith("--pool_backing=")]
    if backing == "fixed":
        args.append("--pool_backing=fixed")
    cmd = [os.path.join(venv, "Scripts", "loom-serve.exe"), f"--model={PKG}", f"--device={qs['device']}",
           f"--listen=127.0.0.1:{PORT}"] + args
    lp = os.path.join(OUT, f"serve_{name}.log")
    SRV = subprocess.Popen(cmd, cwd=WORK, env=env, stdout=open(lp, "w", encoding="utf-8", errors="replace"),
                           stderr=subprocess.STDOUT)
    t0 = time.time()
    mid = wait_ready(lp)
    return mid, round(time.time() - t0, 1), cmd, lp


LLAMA_DIR = os.path.join(WORK, "llama")


def start_llama(name):
    global SRV
    exe = os.path.join(LLAMA_DIR, "llama-server.exe")
    if not os.path.exists(exe):
        z = os.path.join(WORK, "llama.zip")
        urllib.request.urlretrieve(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
                                   f"llama-{LLAMA_TAG}-bin-win-vulkan-x64.zip", z)
        zipfile.ZipFile(z).extractall(LLAMA_DIR)
        for root, _, files in os.walk(LLAMA_DIR):
            if "llama-server.exe" in files:
                exe = os.path.join(root, "llama-server.exe")
    cmd = [exe, "-m", GGUF, "-ngl", "99", "-c", "65536", "-np", "3", "--jinja", "--host", "127.0.0.1",
           "--port", str(PORT), "--alias", "qwen"]
    lp = os.path.join(OUT, f"serve_{name}.log")
    SRV = subprocess.Popen(cmd, cwd=WORK, env=env, stdout=open(lp, "w", encoding="utf-8", errors="replace"),
                           stderr=subprocess.STDOUT)
    t0 = time.time()
    mid = None
    while time.time() - t0 < 900 and SRV.poll() is None:
        try:
            if http("/health", timeout=10).get("status") == "ok":
                mid = http("/v1/models", timeout=10)["data"][0]["id"]
                break
        except Exception:
            time.sleep(3)
    return mid, round(time.time() - t0, 1), cmd, lp


def compact(model, engine):
    """Same tools request serialized compactly (httpx >= 0.28, the OpenAI SDK) and with spaces: served prompt tokens,
    count endpoint and greedy output."""
    body = {"model": model, "messages": [{"role": "system", "content": SYSTEMS["S1"]},
                                         {"role": "user", "content": "Question: which tool lists files? Call it."}],
            "tools": TOOLS, "max_tokens": 64, "temperature": 0, **NOTHINK}
    out = {}
    for name, seps in (("spaced", (", ", ": ")), ("compact", (",", ":"))):
        r = stream_chat(body, seps=seps)
        out[name] = {"prompt_tokens": (r["usage"] or {}).get("prompt_tokens"), "cached": cached_of(r),
                     "content": r["content"][:200], "tool_calls": r["tool_calls"]}
        if engine == "loom":
            try:
                cb = dict(body); cb.pop("max_tokens"); cb.pop("temperature")
                out[name]["input_tokens"] = http("/v1/chat/completions/input_tokens",
                                                 json.dumps(cb, separators=seps).encode()).get("input_tokens")
            except Exception as e:
                out[name]["input_tokens"] = str(e)[:200]
    out["same_output"] = out["spaced"]["content"] == out["compact"]["content"] and \
        out["spaced"]["tool_calls"] == out["compact"]["tool_calls"]
    return out


def exhaust(model, engine):
    """12 distinct system prompts (as GAIA's per-task folder), 2 steps each, thinking on."""
    rows = []
    for i in range(12):
        sysmsg = f"Role: agent working in folder C:/tasks/task_{i:02d}.\n" + BASE_SYSTEM
        msgs = [{"role": "system", "content": sysmsg}, {"role": "user", "content": f"Task {i}: " + text_words(20, i)}]
        for s in range(2):
            r = stream_chat({"model": model, "messages": msgs, "tools": TOOLS, "max_tokens": 400, "temperature": 0, **THINK})
            rows.append({"chat": i, "step": s, "prompt_tokens": (r["usage"] or {}).get("prompt_tokens"),
                         "cached": cached_of(r), "ttft": r["ttft"]})
            am = {"role": "assistant", "content": r["content"]}
            if r["tool_calls"]:
                am["tool_calls"] = r["tool_calls"]
            msgs.append(am)
            if r["tool_calls"]:
                for k, tc in enumerate(r["tool_calls"]):
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id") or f"call_{k}", "content": "ok"})
            else:
                msgs.append({"role": "user", "content": "Continue."})
    return rows


PROBES = {"perf": lambda m, e: perf(m), "decode": lambda m, e: decode_probe(m, {"temperature": 0}, 5),
          "scenario_off": lambda m, e: scenario(m, False), "scenario_think": lambda m, e: scenario(m, True),
          "sampling": lambda m, e: sampling_sweep(m), "json": lambda m, e: json_mode(m),
          "timings": lambda m, e: timings_probe(m), "penalties": lambda m, e: penalties(m),
          "tokens": lambda m, e: token_count(m, e), "compact": compact, "exhaust": exhaust,
          "prefill": lambda m, e: prefill_probe(m, 7500, 5)}
ALL = ["scenario_off", "scenario_think", "perf", "sampling", "json", "timings", "penalties", "tokens"]
RUNS2 = [
    ("loom_262k_fixed_r2", "loom", {}, "fixed", ["prefill", "decode", "compact"]),
    ("loom_262k_fixed_prefix8_r2", "loom", {"prefix_cache_capacity": 8}, "fixed", ["exhaust"]),
    ("loom_262k_elastic_prefix8_r2", "loom", {"prefix_cache_capacity": 8}, "elastic", ["exhaust"]),
    ("loom_262k_fixed_prefix32_r2", "loom", {"prefix_cache_capacity": 32}, "fixed", ["exhaust"]),
    ("llama_r2", "llama", None, None, ["prefill", "compact"]),
]
RUNS = [
    ("loom_262k_fixed", "loom", {}, "fixed", ALL),
    ("llama_vulkan_64k_np3", "llama", None, None, ALL),
    ("loom_262k_fixed_prefix8", "loom", {"prefix_cache_capacity": 8}, "fixed", ["scenario_off", "scenario_think"]),
    ("loom_262k_fixed_prefix8_sess8", "loom", {"prefix_cache_capacity": 8, "session_cache_capacity": 8}, "fixed",
     ["scenario_think"]),
    ("loom_262k_elastic", "loom", {}, "elastic", ["perf", "scenario_think", "sampling"]),
    ("loom_64k_r3_fixed", "loom", {"context_capacity": 65536, "rows": 3}, "fixed", ["perf"]),
    ("loom_64k_r1_fixed", "loom", {"context_capacity": 65536, "rows": 1}, "fixed", []),
    ("loom_64k_r3_fixed_nocache", "loom", {"context_capacity": 65536, "rows": 3, "cache_target_bytes": 0}, "fixed",
     ["decode"]),
    ("loom_262k_fixed_nocache", "loom", {"cache_target_bytes": 0}, "fixed", []),
    ("loom_262k_fixed_b", "loom", {}, "fixed", ["perf"]),
    ("loom_64k_r3_fixed_b", "loom", {"context_capacity": 65536, "rows": 3}, "fixed", ["perf"]),
]
only = [x for x in a.only.split(",") if x]
if a.only == "round2":
    RUNS, only = RUNS2, []
for name, engine, patch, backing, probes in RUNS:
    if only and name not in only:
        continue
    log(f"=== run {name}")
    stop()
    run = R["runs"][name] = {"engine": engine, "patch": patch, "backing": backing, "cpu_busy_pct": cpu_busy()}
    try:
        if engine == "loom":
            mid, secs, cmd, lp = start_loom(name, patch, backing)
        else:
            mid, secs, cmd, lp = start_llama(name)
    except Exception as e:
        run["error"] = f"start: {e}"
        save()
        continue
    run.update(cmd=" ".join(cmd), load_s=secs, model=mid)
    if not mid:
        run["error"] = "not ready"
        run["log_tail"] = open(lp, encoding="utf-8", errors="replace").read()[-3000:]
        save()
        continue
    time.sleep(3)
    names = ["loom-serve"] if engine == "loom" else ["llama-server"]
    run["mem_after_load"] = gpu_mem(names)
    log(f"  mem after load {run['mem_after_load']}")
    save()
    for pr in probes:
        t0 = time.time()
        try:
            run[pr] = PROBES[pr](mid, engine)
        except Exception as e:
            run[pr] = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
        run[pr + "_s"] = round(time.time() - t0)
        log(f"  {pr} done in {run[pr + '_s']} s")
        save()
    run["mem_end"] = gpu_mem(names)
    run["log_tail"] = open(lp, encoding="utf-8", errors="replace").read()[-1500:]
    save()
stop()
R["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
save()
log("done")

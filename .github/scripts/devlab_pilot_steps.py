#!/usr/bin/env python3
"""Pilot experiment steps for DevLab (exp/inkling-devlab-pilot):
  - sysinfo: collect runner hostname, kernel, OS, DRM/hwmon/firmware info, SDK version
  - idle:    measure GPU busy%, active pp_dpm_sclk, hwmon power1_input, server CPU%
             (baseline / bare / spin / blocking; pre-request idle, one chat request, post-request idle, post-stop)
  - det16k:  reproduce 16.5k-token greedy/seeded determinism across N fresh server starts
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request


def read_text(path):
    try:
        with open(path, "r", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def detect_amdgpu():
    for card in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
        dev = os.path.join(card, "device")
        if read_text(os.path.join(dev, "vendor")) == "0x1002" and os.access(
            os.path.join(dev, "gpu_busy_percent"), os.R_OK
        ):
            power_file = None
            for pat in ("hwmon/hwmon*/power1_input", "hwmon/hwmon*/power1_average"):
                for p in sorted(glob.glob(os.path.join(dev, pat))):
                    if os.access(p, os.R_OK):
                        power_file = p
                        break
                if power_file:
                    break
            return card, dev, power_file
    return None, None, None


def collect_sysinfo(root=None):
    card, dev, power_file = detect_amdgpu()
    os_rel = {}
    os_text = read_text("/etc/os-release")
    if os_text:
        for line in os_text.splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os_rel[k] = v.strip('"')
    fw = {}
    if dev:
        for p in sorted(glob.glob(os.path.join(dev, "fw_version", "*"))):
            v = read_text(p)
            if v is not None:
                fw[os.path.basename(p)] = v
    debug_fw = None
    for p in sorted(glob.glob("/sys/kernel/debug/dri/*/amdgpu_firmware_info")):
        v = read_text(p)
        if v:
            debug_fw = v
            break
    loom_install = None
    if root:
        li_path = os.path.join(root, "loom-install.json")
        if os.path.isfile(li_path):
            try:
                loom_install = json.load(open(li_path))
            except ValueError:
                pass
    return {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": socket.gethostname(),
        "uname_r": platform.release(),
        "uname_a": " ".join(platform.uname()),
        "os_pretty_name": os_rel.get("PRETTY_NAME"),
        "os_release": os_rel,
        "drm_card": card,
        "hwmon_power_file": power_file,
        "power_dpm_force_performance_level": read_text(os.path.join(dev, "power_dpm_force_performance_level"))
        if dev
        else None,
        "pp_dpm_sclk_table": read_text(os.path.join(dev, "pp_dpm_sclk")) if dev else None,
        "amdgpu_module_version": read_text("/sys/module/amdgpu/version"),
        "vbios_version": read_text(os.path.join(dev, "vbios_version")) if dev else None,
        "bios_version": read_text("/sys/class/dmi/id/bios_version"),
        "bios_date": read_text("/sys/class/dmi/id/bios_date"),
        "product_name": read_text("/sys/class/dmi/id/product_name"),
        "fw_version": fw,
        "debug_amdgpu_firmware_info": debug_fw,
        "loom_install": loom_install,
    }


def cmd_sysinfo(args):
    info = collect_sysinfo(args.root)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sysinfo.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(
        f"sysinfo: host={info['hostname']} kernel={info['uname_r']} "
        f"os={info['os_pretty_name']!r} card={info['drm_card']} "
        f"dpm={info['power_dpm_force_performance_level']} "
        f"power_file={os.path.basename(info['hwmon_power_file']) if info['hwmon_power_file'] else None} "
        f"fw_keys={len(info['fw_version'])}",
        flush=True,
    )


def parse_active_sclk(table_text):
    if not table_text:
        return None, None
    for line in table_text.splitlines():
        if "*" in line:
            s = line.strip()
            m = re.search(r"(\d+)\s*Mhz", s, re.IGNORECASE)
            return s, (int(m.group(1)) if m else None)
    return None, None


def read_proc_ticks(pid):
    try:
        with open(f"/proc/{pid}/stat", "r") as f:
            s = f.read()
        # comm can contain spaces/parens; split after last ')'
        rest = s.rsplit(")", 1)[1].split()
        # utime is field 14 (index 11 after state), stime is field 15 (index 12)
        return int(rest[11]) + int(rest[12])
    except (OSError, IndexError, ValueError):
        return None


def read_proc_rss_mb(pid):
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except (OSError, ValueError):
        pass
    return None


def sample_gpu(dev, power_file, pid=None, prev_cpu=None, clk_tck=100):
    now = time.monotonic()
    busy_s = read_text(os.path.join(dev, "gpu_busy_percent")) if dev else None
    busy = int(busy_s) if busy_s and busy_s.isdigit() else None
    sclk_line, sclk_mhz = parse_active_sclk(read_text(os.path.join(dev, "pp_dpm_sclk")) if dev else None)
    pwr_s = read_text(power_file) if power_file else None
    pwr_uw = int(pwr_s) if pwr_s and pwr_s.isdigit() else None
    pwr_w = round(pwr_uw / 1e6, 3) if pwr_uw is not None else None

    cpu_pct = None
    cur_cpu = None
    rss_mb = None
    if pid is not None:
        ticks = read_proc_ticks(pid)
        rss_mb = read_proc_rss_mb(pid)
        if ticks is not None:
            cur_cpu = (now, ticks)
            if prev_cpu is not None and now > prev_cpu[0]:
                dt = now - prev_cpu[0]
                dticks = ticks - prev_cpu[1]
                cpu_pct = round(100.0 * (dticks / clk_tck) / dt, 2)
    return {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_busy_percent": busy,
        "pp_dpm_sclk_active": sclk_line,
        "sclk_mhz": sclk_mhz,
        "power_uw": pwr_uw,
        "power_w": pwr_w,
        "proc_cpu_pct": cpu_pct,
        "proc_rss_mb": rss_mb,
    }, cur_cpu


def summarize_samples(samples):
    def stats(key):
        vals = [s[key] for s in samples if s.get(key) is not None]
        if not vals:
            return None
        return {
            "n": len(vals),
            "min": min(vals),
            "median": round(statistics.median(vals), 3),
            "max": max(vals),
        }

    sclks = sorted({s["pp_dpm_sclk_active"] for s in samples if s.get("pp_dpm_sclk_active")})
    return {
        "n_samples": len(samples),
        "gpu_busy_percent": stats("gpu_busy_percent"),
        "sclk_mhz": stats("sclk_mhz"),
        "sclk_active_lines": sclks,
        "power_w": stats("power_w"),
        "proc_cpu_pct": stats("proc_cpu_pct"),
    }


def sample_loop(dev, power_file, seconds, interval=5, pid=None):
    clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    samples = []
    t0 = time.monotonic()
    prev_cpu = None
    if pid is not None:
        ticks = read_proc_ticks(pid)
        if ticks is not None:
            prev_cpu = (t0, ticks)
    n_steps = max(1, int(seconds // interval) + 1)
    for idx in range(n_steps):
        target = t0 + idx * interval
        rem = target - time.monotonic()
        if rem > 0:
            time.sleep(rem)
        rec, cur_cpu = sample_gpu(dev, power_file, pid=pid, prev_cpu=prev_cpu, clk_tck=clk_tck)
        rec["t_rel_s"] = round(time.monotonic() - t0, 2)
        if cur_cpu is not None:
            prev_cpu = cur_cpu
        samples.append(rec)
    return samples, summarize_samples(samples)


def http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        return e.code, {"error": body}
    except Exception as e:
        return 0, {"error": str(e)}


def wait_server_ready(proc, port, timeout=300):
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/v1/status"
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            return False, f"exited rc={proc.returncode}", round(time.monotonic() - t0, 2)
        code, body = http_json(url, timeout=3)
        if code == 200 and isinstance(body, dict) and body.get("data"):
            regs = [x.get("loom", {}).get("registration") for x in body["data"]]
            if any(r == "failed" for r in regs):
                return False, f"registration failed: {json.dumps(body)[:500]}", round(time.monotonic() - t0, 2)
            if regs and all(r == "ready" for r in regs):
                return True, ",".join(regs), round(time.monotonic() - t0, 2)
        time.sleep(1)
    return False, "timeout", round(time.monotonic() - t0, 2)


def stop_proc(proc):
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def fmt_phase(summary):
    if not summary:
        return "n/a"
    b = summary.get("gpu_busy_percent")
    s = summary.get("sclk_mhz")
    p = summary.get("power_w")
    c = summary.get("proc_cpu_pct")
    parts = []
    if b:
        parts.append(f"busy={b['median']}%({b['min']}-{b['max']})")
    if s:
        parts.append(f"sclk={int(s['median'])}MHz")
    if p:
        parts.append(f"pwr={p['median']}W({p['min']}-{p['max']})")
    if c:
        parts.append(f"cpu={c['median']}%")
    return " ".join(parts)


def cmd_idle(args):
    card, dev, power_file = detect_amdgpu()
    sysinfo = collect_sysinfo(args.root)
    serve_args = json.loads(args.serve_args) if args.serve_args else []
    mode = args.mode or "bare"
    seconds = args.seconds
    out_path = os.path.join(args.out, "idle.json")

    if os.path.isfile(out_path):
        doc = json.load(open(out_path))
    else:
        doc = {"card": args.card, "model": args.model, "sysinfo": sysinfo, "runs": []}

    run = {
        "mode": mode,
        "seconds": seconds,
        "interval_s": 5,
        "drm_card": card,
        "hwmon_power_file": power_file,
    }

    if mode == "baseline":
        time.sleep(5)
        samples, summary = sample_loop(dev, power_file, seconds, interval=5, pid=None)
        run["samples"] = samples
        run["summary"] = summary
        line = f"baseline: {fmt_phase(summary)}"
    else:
        if mode == "bare":
            device_uri = "amdgpu://"
            extra = []
        elif mode == "spin":
            device_uri = "amdgpu://?completion_spin_ns=4294967295"
            extra = []
        elif mode == "blocking":
            device_uri = "amdgpu://"
            extra = ["--wait_mode=blocking"]
        else:
            raise SystemExit(f"unknown idle mode: {mode}")

        cmd = [
            args.bin,
            f"--device={device_uri}",
            f"--listen=127.0.0.1:{args.port}",
            "--workers=8",
            f"--model={os.path.join(args.pkg, 'model.json')}",
        ]
        if args.mem and args.mem not in ("none", "-"):
            cmd.append(f"--memory_bytes={args.mem}")
        cmd.extend(extra)
        cmd.extend(serve_args)
        run["cmd"] = cmd

        log_path = os.path.join(args.out, f"idle_{mode}_server.log")
        proc = None
        try:
            with open(log_path, "w") as logf:
                proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
            ok, msg, startup_s = wait_server_ready(proc, args.port, timeout=300)
            run["startup_ok"] = ok
            run["startup_msg"] = msg
            run["startup_s"] = startup_s
            if not ok:
                run["error"] = f"server not ready: {msg}"
                line = f"{mode}: ERROR ({msg})"
            else:
                time.sleep(2)
                pre_samples, pre_sum = sample_loop(dev, power_file, seconds, interval=5, pid=proc.pid)
                run["pre_request_idle"] = {"samples": pre_samples, "summary": pre_sum}

                t_req = time.monotonic()
                code, reply = http_json(
                    f"http://127.0.0.1:{args.port}/v1/chat/completions",
                    payload={
                        "model": args.model,
                        "messages": [{"role": "user", "content": "What is 2+2? Answer in one word."}],
                        "max_tokens": 16,
                        "temperature": 0,
                    },
                    timeout=300,
                )
                req_s = round(time.monotonic() - t_req, 2)
                msg_obj = (reply.get("choices") or [{}])[0].get("message", {}) if isinstance(reply, dict) else {}
                run["chat_request"] = {
                    "http_status": code,
                    "elapsed_s": req_s,
                    "usage": reply.get("usage") if isinstance(reply, dict) else None,
                    "content": msg_obj.get("content"),
                    "reasoning_content": msg_obj.get("reasoning_content"),
                    "error": reply.get("error") if code != 200 else None,
                }

                time.sleep(2)
                post_samples, post_sum = sample_loop(dev, power_file, seconds, interval=5, pid=proc.pid)
                run["post_request_idle"] = {"samples": post_samples, "summary": post_sum}

                stop_proc(proc)
                proc = None
                time.sleep(5)
                stop_samples, stop_sum = sample_loop(dev, power_file, 5, interval=5, pid=None)
                run["post_stop"] = {"samples": stop_samples, "summary": stop_sum}
                line = (
                    f"{mode} (http={code} {req_s}s): "
                    f"pre[{fmt_phase(pre_sum)}] | post[{fmt_phase(post_sum)}] | stop[{fmt_phase(stop_sum)}]"
                )
        finally:
            stop_proc(proc)

    doc["runs"].append(run)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2)
    print(line, flush=True)


# Public-domain literary prose excerpts (Melville, Austen, Dickens, Shelley, Darwin, Thoreau, Poe, Hawthorne)
PROSE_PASSAGES = [
    (
        "Call me Ishmael. Some years ago, never mind how long precisely, having little or no money in my purse, "
        "and nothing particular to interest me on shore, I thought I would sail about a little and see the watery "
        "part of the world. It is a way I have of driving off the spleen and regulating the circulation. Whenever I "
        "find myself growing grim about the mouth; whenever it is a damp, drizzly November in my soul; whenever I "
        "find myself involuntarily pausing before coffin warehouses, and bringing up the rear of every funeral I meet; "
        "and especially whenever my hypos get such an upper hand of me, that it requires a strong moral principle to "
        "prevent me from deliberately stepping into the street, and methodically knocking people's hats off, then I "
        "account it high time to get to sea as soon as I can."
    ),
    (
        "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want "
        "of a wife. However little known the feelings or views of such a man may be on his first entering a "
        "neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered "
        "the rightful property of some one or other of their daughters. The village lanes were muddy after the autumn "
        "rains, yet every parlour hummed with speculation about carriages, estates, invitations to assemblies, and "
        "the subtle diplomacy of morning calls across the county."
    ),
    (
        "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, "
        "it was the epoch of belief, it was the epoch of incredulity, it was the season of Light, it was the season "
        "of Darkness, it was the spring of hope, it was the winter of despair, we had everything before us, we had "
        "nothing before us, we were all going direct to Heaven, we were all going direct the other way. In short, the "
        "period was so far like the present period, that some of its noisiest authorities insisted on its being "
        "received, for good or for evil, in the superlative degree of comparison only."
    ),
    (
        "You will rejoice to hear that no disaster has accompanied the commencement of an enterprise which you have "
        "regarded with such evil forebodings. I arrived here yesterday, and my first task is to assure my dear sister "
        "of my welfare and increasing confidence in the success of my undertaking. I am already far north of London, "
        "and as I walk in the streets of Petersburgh, I feel a cold northern breeze play upon my cheeks, which braces "
        "my nerves and fills me with delight. Do you understand this feeling? This breeze, which has travelled from "
        "the regions towards which I am advancing, gives me a foretaste of those icy climes."
    ),
    (
        "When on board the survey vessel as naturalist, I was much struck with certain facts in the distribution of "
        "the inhabitants of South America, and in the geological relations of the present to the past inhabitants of "
        "that continent. These facts seemed to throw some light on the origin of species, that mystery of mysteries, "
        "as it has been called by one of our greatest philosophers. On my return home, it occurred to me that "
        "something might perhaps be made out on this question by patiently accumulating and reflecting on all sorts "
        "of facts which could possibly have any bearing on it."
    ),
    (
        "I went to the woods because I wished to live deliberately, to front only the essential facts of life, and "
        "see if I could not learn what it had to teach, and not, when I came to die, discover that I had not lived. "
        "I did not wish to live what was not life, living is so dear; nor did I wish to practise resignation, unless "
        "it was quite necessary. I wanted to live deep and suck out all the marrow of life, to live so sturdily and "
        "Spartan-like as to put to rout all that was not life, to cut a broad swath and shave close, to drive life "
        "into a corner, and reduce it to its lowest terms."
    ),
    (
        "During the whole of a dull, dark, and soundless day in the autumn of the year, when the clouds hung "
        "oppressively low in the heavens, I had been passing alone, on horseback, through a singularly dreary tract "
        "of country; and at length found myself, as the shades of the evening drew on, within view of the melancholy "
        "house. I know not how it was, but with the first glimpse of the building, a sense of insufferable gloom "
        "pervaded my spirit. I looked upon the scene before me, upon the mere house, and the simple landscape features "
        "of the domain, upon the bleak walls, upon the vacant eye-like windows, and upon a few white trunks of decayed "
        "trees."
    ),
    (
        "A throng of bearded men, in sad-colored garments and gray, steeple-crowned hats, intermixed with women, "
        "some wearing hoods and others bareheaded, was assembled in front of a wooden edifice, the door of which was "
        "heavily timbered with oak, and studded with iron spikes. The founders of a new colony, whatever Utopia of "
        "human virtue and happiness they might originally project, have invariably recognized it among their earliest "
        "practical necessities to allot a portion of the virgin soil as a cemetery, and another portion as the site "
        "of a prison, while wild rose-bushes still bloom beside the weathered threshold."
    ),
]


def build_prose_prompt(tokenizer_path, target_tokens):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    header = (
        "Read the following numbered anthology of public-domain literary excerpts carefully.\n\n"
    )
    footer = (
        "\n\nBased on the entire anthology above, write a detailed literary analysis of its "
        "recurring themes, contrasting landscapes, and narrative voices."
    )
    # Leave ~16 tokens for chat-template framing so server prompt_tokens lands right near target_tokens.
    want_user = max(256, target_tokens - 16)

    chunks = []
    sec = 1
    while True:
        p = PROSE_PASSAGES[(sec - 1) % len(PROSE_PASSAGES)]
        chunks.append(f"Section {sec:03d}: {p}")
        text = header + "\n\n".join(chunks) + footer
        n = len(tok.encode(text, add_special_tokens=False).ids)
        if n >= want_user:
            break
        sec += 1

    # Binary search word trim on the last section to hit want_user precisely.
    prefix = header + "\n\n".join(chunks[:-1]) + ("\n\n" if len(chunks) > 1 else "")
    last_words = chunks[-1].split()
    lo, hi = 1, len(last_words)
    best_text = text
    best_diff = abs(n - want_user)
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = prefix + " ".join(last_words[:mid]) + footer
        cn = len(tok.encode(cand, add_special_tokens=False).ids)
        if abs(cn - want_user) < best_diff:
            best_diff = abs(cn - want_user)
            best_text = cand
        if cn < want_user:
            lo = mid + 1
        elif cn > want_user:
            hi = mid - 1
        else:
            best_text = cand
            break
    final_n = len(tok.encode(best_text, add_special_tokens=False).ids)
    return best_text, final_n, tok


def first_diff_seq(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def cmd_det16k(args):
    serve_args = json.loads(args.serve_args) if args.serve_args else []
    prompt, user_tokens, tok = build_prose_prompt(os.path.join(args.pkg, "tokenizer.json"), args.target_tokens)
    prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    print(
        f"det16k: built prompt user_tokens={user_tokens} target={args.target_tokens} "
        f"chars={len(prompt)} sha256={prompt_sha}",
        flush=True,
    )

    runs = []
    srv_name = f"exp-{args.name}"
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    for idx in range(args.runs):
        subprocess.run([args.stop_sh, srv_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1)

        serve_cmd = [
            args.serve_sh,
            srv_name,
            str(args.port),
            "amdgpu",
            args.mem,
            os.path.join(args.pkg, "model.json"),
        ]
        if serve_args:
            serve_cmd.append("--")
            serve_cmd.extend(serve_args)

        t_start = time.monotonic()
        sp = subprocess.run(serve_cmd, capture_output=True, text=True)
        startup_s = round(time.monotonic() - t_start, 2)
        if sp.returncode != 0:
            runs.append(
                {
                    "run": idx,
                    "startup_ok": False,
                    "startup_s": startup_s,
                    "error": (sp.stdout + "\n" + sp.stderr)[-800:],
                }
            )
            print(f"  run {idx}: STARTUP FAIL rc={sp.returncode}", flush=True)
            continue

        t_req = time.monotonic()
        code, reply = http_json(
            url,
            payload={
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.max_tokens,
                "temperature": 0,
                "seed": 42,
            },
            timeout=600,
        )
        req_s = round(time.monotonic() - t_req, 2)

        subprocess.run([args.stop_sh, srv_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(2)

        if code != 200 or not isinstance(reply, dict) or not reply.get("choices"):
            runs.append(
                {
                    "run": idx,
                    "startup_ok": True,
                    "startup_s": startup_s,
                    "http_status": code,
                    "elapsed_s": req_s,
                    "error": json.dumps(reply)[:800],
                }
            )
            print(f"  run {idx}: HTTP {code} error", flush=True)
            continue

        ch = reply["choices"][0]
        msg = ch.get("message") or {}
        usage = reply.get("usage") or {}
        reasoning = msg.get("reasoning_content") or ""
        content = msg.get("content") or ""
        combined = reasoning + "\n<<<CONTENT>>>\n" + content
        out_sha = hashlib.sha256(combined.encode("utf-8")).hexdigest()
        r_ids = tok.encode(reasoning, add_special_tokens=False).ids if reasoning else []
        c_ids = tok.encode(content, add_special_tokens=False).ids if content else []
        all_ids = r_ids + c_ids

        rec = {
            "run": idx,
            "startup_ok": True,
            "startup_s": startup_s,
            "http_status": code,
            "elapsed_s": req_s,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "finish_reason": ch.get("finish_reason"),
            "reasoning_tokens_retok": len(r_ids),
            "content_tokens_retok": len(c_ids),
            "total_tokens_retok": len(all_ids),
            "output_sha256": out_sha,
            "reasoning_content": reasoning,
            "content": content,
            "all_token_ids": all_ids,
        }
        runs.append(rec)
        print(
            f"  run {idx}: http={code} prompt_tok={rec['prompt_tokens']} comp_tok={rec['completion_tokens']} "
            f"cached={rec['cached_tokens']} {req_s}s sha={out_sha[:12]}",
            flush=True,
        )

    ok_runs = [r for r in runs if r.get("http_status") == 200]
    distinct_hashes = {}
    for r in ok_runs:
        distinct_hashes.setdefault(r["output_sha256"], []).append(r["run"])

    diffs = []
    if ok_runs:
        ref = ok_runs[0]
        ref_comb = (ref["reasoning_content"] or "") + "\n<<<CONTENT>>>\n" + (ref["content"] or "")
        for r in ok_runs[1:]:
            if r["output_sha256"] == ref["output_sha256"]:
                continue
            r_comb = (r["reasoning_content"] or "") + "\n<<<CONTENT>>>\n" + (r["content"] or "")
            tok_idx = first_diff_seq(ref["all_token_ids"], r["all_token_ids"])
            char_idx = first_diff_seq(ref_comb, r_comb)
            ref_tok_id = ref["all_token_ids"][tok_idx] if tok_idx is not None and tok_idx < len(ref["all_token_ids"]) else None
            r_tok_id = r["all_token_ids"][tok_idx] if tok_idx is not None and tok_idx < len(r["all_token_ids"]) else None
            diffs.append(
                {
                    "run": r["run"],
                    "ref_run": ref["run"],
                    "first_diff_token_0idx": tok_idx,
                    "first_diff_token_1idx": (tok_idx + 1) if tok_idx is not None else None,
                    "ref_token_id": ref_tok_id,
                    "run_token_id": r_tok_id,
                    "ref_token_str": tok.decode([ref_tok_id]) if ref_tok_id is not None else None,
                    "run_token_str": tok.decode([r_tok_id]) if r_tok_id is not None else None,
                    "first_diff_char": char_idx,
                    "ref_ctx": ref_comb[max(0, (char_idx or 0) - 40) : (char_idx or 0) + 60],
                    "run_ctx": r_comb[max(0, (char_idx or 0) - 40) : (char_idx or 0) + 60],
                }
            )

    out_doc = {
        "card": args.card,
        "model": args.model,
        "target_tokens": args.target_tokens,
        "max_tokens": args.max_tokens,
        "prompt_user_tokens": user_tokens,
        "prompt_chars": len(prompt),
        "prompt_sha256": prompt_sha,
        "prompt_head": prompt[:400],
        "prompt_tail": prompt[-400:],
        "runs_requested": args.runs,
        "runs_succeeded": len(ok_runs),
        "distinct_outputs": len(distinct_hashes),
        "hash_groups": distinct_hashes,
        "diffs_vs_run0": diffs,
        "runs": runs,
    }
    with open(os.path.join(args.out, "det16k.json"), "w") as f:
        json.dump(out_doc, f, indent=2)

    pt = ok_runs[0]["prompt_tokens"] if ok_runs else None
    if not ok_runs:
        summary = f"ERROR: 0/{args.runs} runs succeeded"
    elif len(distinct_hashes) == 1:
        summary = (
            f"DETERMINISTIC: {len(ok_runs)}/{args.runs} identical "
            f"(prompt_tokens={pt}, comp_tokens={ok_runs[0]['completion_tokens']}, sha={ok_runs[0]['output_sha256'][:12]})"
        )
    else:
        tok_positions = sorted({d["first_diff_token_0idx"] for d in diffs})
        summary = (
            f"DIVERGED: {len(distinct_hashes)} distinct outputs across {len(ok_runs)}/{args.runs} starts "
            f"(prompt_tokens={pt}, first_diff_tok_0idx={tok_positions})"
        )
    print(summary, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sys = sub.add_parser("sysinfo")
    p_sys.add_argument("--out", required=True)
    p_sys.add_argument("--root", default=None)

    p_idle = sub.add_parser("idle")
    p_idle.add_argument("--card", required=True)
    p_idle.add_argument("--pkg", required=True)
    p_idle.add_argument("--port", type=int, required=True)
    p_idle.add_argument("--bin", required=True)
    p_idle.add_argument("--model", required=True)
    p_idle.add_argument("--seconds", type=int, default=30)
    p_idle.add_argument("--mode", default="bare")
    p_idle.add_argument("--serve-args", default="[]")
    p_idle.add_argument("--mem", default="none")
    p_idle.add_argument("--out", required=True)
    p_idle.add_argument("--root", default=None)

    p_det = sub.add_parser("det16k")
    p_det.add_argument("--card", required=True)
    p_det.add_argument("--pkg", required=True)
    p_det.add_argument("--port", type=int, required=True)
    p_det.add_argument("--serve-sh", required=True)
    p_det.add_argument("--stop-sh", required=True)
    p_det.add_argument("--name", required=True)
    p_det.add_argument("--mem", default="none")
    p_det.add_argument("--serve-args", default="[]")
    p_det.add_argument("--model", required=True)
    p_det.add_argument("--runs", type=int, default=8)
    p_det.add_argument("--target-tokens", type=int, default=16501)
    p_det.add_argument("--max-tokens", type=int, default=128)
    p_det.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "sysinfo":
        cmd_sysinfo(args)
    elif args.cmd == "idle":
        cmd_idle(args)
    elif args.cmd == "det16k":
        cmd_det16k(args)


if __name__ == "__main__":
    main()

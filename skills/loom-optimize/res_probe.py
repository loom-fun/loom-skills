#!/usr/bin/env python3
"""Resource probe of one served package, and the verdict over an A/B's sessions: the measurements beside tok/s that decide a tie
(loom-kb method/decisions.md section 3, "What an end-to-end A/B measures" and "Does a change save energy or GPU time?").

usage: res_probe.py URL MODEL [--scenarios dec,dec2k,c4] [--tokens 400] [--nonce TEXT] [--out res.json] [--power PATH | --pci ADDR]
       res_probe.py --judge BASE.json... --vs VARIANT.json... [--json OUT.json]
  dec    one essay request (short prompt), N tokens
  dec2k  one request after the ~2000-token benchmark document, N tokens
  c4     four concurrent essays, N tokens each
Per scenario:
  tps            single stream: perf.py's decode tok/s ((tokens - 1) / (last token - first token), bench_common.stream);
                 c4: c4_steady.py's steady window rate (tokens decoded while all streams run / window)
  tok_per_step   committed tokens per verify step and rows_per_step (1 + drafted rows per stream): loom-serve /metrics deltas of
                 this MODEL's counters (decode_tokens, completed_epochs, draft_proposed_tokens), from the moment every stream
                 has its first token (prefill epochs excluded, whatever their count) to the end
  j_per_tok      package energy per committed token: power integrated over the steady window (the last stream's first token +
                 0.5 s, past the sensor's smoothing, to the first stream's last token) / the tokens committed in it; mean_w
The power sensor is an amdgpu hwmon power1_input (power1_average when there is no input), in microwatts: on an APU (Strix Halo)
the package (PPT), on a discrete card the board. With several amdgpu devices give --pci (the serving GPU's PCI address, e.g.
0000:03:00.0) or --power; without a sensor, energy is null. Sensor read errors are counted and printed to stderr.

Give every session of one A/B the same --nonce: tokens per step and energy depend on the generated text, so both sides must decode
the same prompts (each session's fresh loom-serve has no prefix cache to defeat). Default: the time, a fresh prompt.

--judge: per scenario and metric, the session medians, the base sessions' spread ((max - min) / median), the band
(methodology.json "resources"; tps: the row's band), and FREED / WINS, COSTS or TIE: a variant beats the base only beyond
max(band, spread) and with at least "resources_sessions" sessions per side (fewer: TIE, marked). Lower is better for j_per_tok,
higher for tps. rows_per_step and tok_per_step are printed as "info": they explain a change and decide nothing.
"""
import argparse
import glob
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "loom-benchmark", "scripts"))
ESSAY = "Write a detailed 300-word essay about the history of the printing press."
FIELDS = ("decode_tokens", "completed_epochs", "draft_proposed_tokens", "draft_accepted_inputs")
HIGHER_BETTER = {"tok_per_step", "tps"}
ROW = {"dec": "decode", "dec2k": "decode_2k", "c4": "streams4"}


def power_sensor(pci=None):
    found = []
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            if open(os.path.join(d, "name")).read().strip() != "amdgpu":
                continue
        except OSError:
            continue
        addr = os.path.basename(os.path.realpath(os.path.join(d, "device")))
        f = next((os.path.join(d, n) for n in ("power1_input", "power1_average") if os.path.exists(os.path.join(d, n))), None)
        if f:
            found.append((addr, f))
    if pci:
        match = [f for addr, f in found if addr == pci]
        if not match:
            raise SystemExit(f"no amdgpu power sensor at PCI {pci}; found {found}")
        return match[0]
    if len(found) > 1:
        raise SystemExit(f"several amdgpu power sensors {found}: give --pci (the serving GPU) or --power")
    return found[0][1] if found else None


def counters(url, model):
    """This model's cumulative loom-serve counters from /metrics (the lines labelled model="MODEL")."""
    import requests
    vals = {}
    for line in requests.get(url + "/metrics", timeout=30).text.splitlines():
        if f'model="{model}"' not in line:
            continue
        for k in FIELDS:
            if f'field="{k}"' in line:
                vals[k] = float(line.split()[-1])
    return vals


def probe(a):
    from bench_common import doc, stream, thinking_extra
    th = thinking_extra("off")
    nonce = a.nonce or str(time.time())
    sensor = a.power or power_sensor(a.pci)
    samples, errors, stop = [], [], threading.Event()

    def sampler():
        while sensor and not stop.is_set():
            try:
                samples.append((time.perf_counter(), int(open(sensor).read()) / 1e6))
            except (OSError, ValueError) as e:
                if not errors:
                    print(f"res_probe: power sensor {sensor}: {e}", file=sys.stderr)
                errors.append(str(e))
            time.sleep(0.02)

    def run(contents):
        """Streams every content concurrently; snapshots the counters when the last stream gets its first token."""
        n = len(contents)
        arrivals = [[] for _ in range(n)]
        started, snap, lock = [0], {}, threading.Lock()

        def on_token(i, t):
            first = not arrivals[i]
            arrivals[i].append(t)
            if first:
                with lock:
                    started[0] += 1
                    if started[0] == n:
                        snap.update(counters(a.url, a.model))

        def one(i):
            s = stream(a.url, a.model, [{"role": "user", "content": contents[i]}], a.tokens, extra=th,
                       on_token=lambda t: on_token(i, t))
            if s["status"] != 200 or not arrivals[i]:
                raise SystemExit(f"HTTP {s['status']}: {s.get('error')}")
            return s

        with ThreadPoolExecutor(n) as ex:
            out = list(ex.map(one, range(n)))
        return out, arrivals, snap, counters(a.url, a.model)

    threading.Thread(target=sampler, daemon=True).start()
    time.sleep(3.0)
    res = {"model": a.model, "nonce": nonce, "sensor": sensor,
           "idle_w": round(statistics.mean(w for _, w in samples), 2) if samples else None}
    run([f"[warm-up {nonce}] Say hi."])
    for sc in a.scenarios.split(","):
        if sc == "c4":
            contents = [f"[{nonce} {i}] {ESSAY}" for i in range(4)]
        elif sc == "dec":
            contents = [f"[{nonce}] {ESSAY}"]
        elif sc == "dec2k":
            contents = [f"[{nonce}] Write a long, detailed essay discussing this documentation.\n\n" + doc(2000)]
        else:
            raise SystemExit(f"unknown scenario {sc}")
        out, arr, start, end = run(contents)
        d = {k: end.get(k, 0) - start.get(k, 0) for k in end}
        steps = max(d.get("completed_epochs", 0), 1)
        w0, w1 = max(x[0] for x in arr), min(x[-1] for x in arr)
        if len(out) == 1:
            tps = out[0]["decode_tps"]
        else:
            steady = sum(s["tokens"] * sum(1 for t in x if w0 <= t <= w1) / len(x) for s, x in zip(out, arr))
            tps = steady / (w1 - w0) if w1 > w0 else None
        e0 = w0 + 0.5
        win = [(t, w) for t, w in samples if e0 <= t <= w1]
        joules = sum((q[0] - p[0]) * (p[1] + q[1]) / 2 for p, q in zip(win, win[1:]))
        in_win = sum(s["tokens"] * sum(1 for t in x if e0 <= t <= w1) / len(x) for s, x in zip(out, arr))
        r = {"scenario": sc, "tokens": sum(s["tokens"] for s in out), "tps": tps and round(tps, 2), "steps": int(steps),
             "tok_per_step": round(d.get("decode_tokens", 0) / steps, 3),
             "rows_per_step": round(1 + d.get("draft_proposed_tokens", 0) / steps / len(out), 3),
             "window_s": round(w1 - e0, 3),
             "mean_w": round(joules / (win[-1][0] - win[0][0]), 2) if len(win) > 1 else None,
             "j_per_tok": round(joules / in_win, 4) if len(win) > 1 and in_win else None}
        res[sc] = r
        print(json.dumps(r), flush=True)
    stop.set()
    res["sensor_errors"] = len(errors)
    json.dump(res, open(a.out, "w"), indent=1)


def judge(base_files, var_files):
    sys.path.insert(0, os.path.join(HERE, "..", "loom-kb"))
    import registry
    m = registry.methodology()
    bands, need = m["resources"], m["resources_sessions"]
    B = [json.load(open(f)) for f in base_files]
    V = [json.load(open(f)) for f in var_files]
    verdicts = {}
    for sc in ("dec", "dec2k", "c4"):
        for k in ("rows_per_step", "tok_per_step", "j_per_tok", "tps"):
            b = [r[sc][k] for r in B if sc in r and r[sc].get(k) is not None]
            v = [r[sc][k] for r in V if sc in r and r[sc].get(k) is not None]
            if not b or not v:
                continue
            mb, mv = statistics.median(b), statistics.median(v)
            spread = (max(b) - min(b)) / mb if mb else 0.0
            if k in ("rows_per_step", "tok_per_step"):   # explain a change, decide nothing (decisions.md section 3)
                band = None
            else:
                band = bands[k]["band"] if k in bands else registry.band(ROW[sc])
            thr = max(band, spread) if band is not None else None
            gain = (mv / mb - 1) * (1 if k in HIGHER_BETTER else -1) if mb else 0.0
            if thr is None:
                verdict = "info"
            else:
                verdict = ("WINS" if k in HIGHER_BETTER else "FREED") if gain > thr else ("COSTS" if gain < -thr else "TIE")
            if verdict not in ("TIE", "info") and (len(b) < need or len(v) < need):
                verdict = f"TIE ({len(b)}+{len(v)} sessions < {need}+{need})"
            row = {"base_median": round(mb, 4), "var_median": round(mv, 4), "change": round(mv / mb - 1, 4) if mb else None,
                   "base_spread": round(spread, 4), "band": band, "threshold": thr and round(thr, 4), "verdict": verdict,
                   "base": b, "var": v}
            verdicts[f"{sc}.{k}"] = row
            print(f"{sc:6s} {k:14s} {mb:9.4f} -> {mv:9.4f} ({row['change']:+.1%}) "
                  f"{'threshold ' + format(thr, '.1%') if thr is not None else 'explains only'}  {verdict}")
    return verdicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?")
    ap.add_argument("model", nargs="?")
    ap.add_argument("--scenarios", default="dec,dec2k,c4")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--out", default="res.json")
    ap.add_argument("--nonce", default=None, help="prompt prefix shared by the sessions of one A/B (default: the time)")
    ap.add_argument("--power", default=None, help="power sensor file in microwatts (default: the amdgpu hwmon)")
    ap.add_argument("--pci", default=None, help="the serving GPU's PCI address, to pick its amdgpu hwmon")
    ap.add_argument("--judge", nargs="+", help="base sessions' res_probe JSON files")
    ap.add_argument("--vs", nargs="+", help="variant sessions' res_probe JSON files")
    ap.add_argument("--json", default=None, help="--judge: write the verdicts here")
    a = ap.parse_args()
    if a.judge:
        if not a.vs:
            ap.error("--judge needs --vs")
        v = judge(a.judge, a.vs)
        if a.json:
            json.dump(v, open(a.json, "w"), indent=1)
        return
    if not (a.url and a.model):
        ap.error("URL and MODEL are required to probe")
    probe(a)


if __name__ == "__main__":
    main()

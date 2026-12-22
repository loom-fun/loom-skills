#!/usr/bin/env python3
"""stress.py PKG TESTDIR ROUNDS [COPIES] : the flash_batch_invariant* kernel tests, repeated, with every lost value attributed.
Buffers start with distinct values: %o (attention output) 7, %x (copied rows) 5, %y (the same rows copied a second time by a later launch) 3.
Per block: x == x0, x == x0 read back again, y == x0. A failing case writes x, y, o and x0 whole (mode(on_failure)); the extent is printed."""
import json, os, re, subprocess, sys, shutil, time, collections
import numpy as np
pkg, kt, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3]); copies = int(sys.argv[4]) if len(sys.argv) > 4 else 4
venv = os.environ.get("VENV", os.path.expanduser("~/loom/.venv"))
lib = open(f"{pkg}/program/llm.loom").read(); tests = open(f"{kt}/cases.loom-test").read()
defs = lambda t: {m[1]: m[0] for m in re.finditer(r"(?ms)^(?:kernel\.def|func\.def)[^\n]*?@(\w+).*?^\}\n", t)}
D = {**defs(lib), **defs(tests)}
cases = re.findall(r"(?ms)^check\.case public @flash_batch_invariant\w* \{.*?^\}\n", tests); assert cases
out = []
for c in cases:
    name = re.search(r"@(\w+)", c)[1]; L, writes = [], []
    for ln in c.split("\n"):
        m = re.match(r"  %(o\d+) = check\.generate\.fill value\(0\.0\) : (.*)$", ln)
        if m: ln = ln.replace("value(0.0)", "value(7.0)"); writes.append((m[1], m[2]))
        m = re.match(r"  %x(\w+) = check\.generate\.fill value\(0\.0\) : (.*)$", ln)
        if m:
            L.append(ln.replace("value(0.0)", "value(5.0)")); L.append(f"  %y{m[1]} = check.generate.fill value(3.0) : {m[2]}")
            writes += [("x" + m[1], m[2]), ("y" + m[1], m[2])]; continue
        L.append(ln)
        if "launch @test_copy_rows" in ln: L.append(re.sub(r"%x(\w+)\) :", r"%y\1) :", ln))
        m = re.match(r"  check\.expect\.approximate actual\(%x(\w+)\) (.*)$", ln)
        if m and "%ref" not in ln: L += [ln, f"  check.expect.approximate actual(%y{m[1]}) {m[2]}"]
    body = "\n".join(L); i = body.rindex("  check.return")
    for k in range(copies):
        w = "".join(f'  check.file.write.npy value(%{n}) path("{name}_r{k}/{n}.npy") mode(on_failure) : {t}\n' for n, t in writes)
        out.append((body[:i] + w + body[i:]).replace("@" + name + " {", f"@{name}_r{k} {{", 1))
need, todo = set(), re.findall(r"kernel\.launch @(\w+)", "".join(out))
while todo:
    n = todo.pop()
    if n in need or n not in D: continue
    need.add(n); todo += re.findall(r"func\.call @(\w+)", D[n])
pre = "".join(m[0] + "\n" for m in re.finditer(r"(?m)^amdgpu\.target<[^\n]*$", lib))
open(f"{kt}/stress.loom", "w").write(pre + "".join(D[n] for n in sorted(need)) + "".join(out))
tally = collections.Counter(); runs = bad = 0; t0 = time.time(); root = os.path.join(kt, "stress_out")
print("kernels", sorted(need), "cases per round", len(out), flush=True)
def extent(d, case):
    A = {f[:-4]: np.load(f"{d}/{f}").reshape(-1, 4096) for f in os.listdir(d) if f.endswith(".npy")}
    for n in sorted(A):
        if n[0] not in "xy" or "0" == n[1:2] and n[0] == "x": continue
        r = A["x0" + n[2:]]; idx = np.flatnonzero(A[n].reshape(-1) != r.reshape(-1))
        if idx.size:
            v = A[n].reshape(-1)[idx]; print(f"  DIFF {case} {n}: {idx.size} elements, first {idx[0]} last {idx[-1]} (row {idx[0] // 4096} col {idx[0] % 4096}..{idx[-1] % 4096}), values {sorted(set(v.tolist()))[:4]}", flush=True)
    for n in sorted(A):
        if n[0] == "o" and (A[n] == 7).any(): j = np.flatnonzero(A[n].reshape(-1) == 7); print(f"  UNWRITTEN {case} {n}: {j.size} of the kernels' output, first {j[0]} (row {j[0] // 4096} col {j[0] % 4096}) last {j[-1]}", flush=True)
for r in range(rounds):
    shutil.rmtree(root, ignore_errors=True)
    p = subprocess.run([f"{venv}/bin/loom-test", "stress.loom", "--device=amdgpu", f"--file-output-root={root}"], cwd=kt, capture_output=True, text=True)
    try: S = json.loads(p.stdout)["samples"]
    except Exception: print("round", r, "no report", p.stderr[-1500:], flush=True); tally["no report"] += 1; continue
    for s in S:
        runs += 1
        if not s["passed"]:
            bad += 1; tally[re.sub(r"_r\d+$", "", s["case"].lstrip("@"))] += 1
            print(f"FAIL round {r} {s['case']}", [str(f.get('detail', f.get('message')))[:170] for f in s["expectations"]["failures"]], flush=True)
            for dp, _, fs in os.walk(root):
                if fs and s["case"].lstrip("@") in dp: extent(dp, s["case"])
shutil.rmtree(root, ignore_errors=True)
print(f"{runs - bad}/{runs} passed"); print(f"STRESS {bad} failures in {runs} case runs ({rounds} rounds, {time.time() - t0:.0f} s) {dict(tally)}")
sys.exit(bool(bad or tally))

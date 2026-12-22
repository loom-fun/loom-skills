#!/usr/bin/env python3
"""gemm_r9n kbench suite (R9700): the restructured f16 Q4_K prefill GEMM (starter gen_gemm_f16n.py) against the m256 twin, Muse-Glimmer-1.5-30B shapes.
usage: gen_bench.py ROOT OUTDIR [VARIANT ...]: base = the twin; n = gen_gemm_f16n; ablations of n (timing only, wrong results): nodq (raw codes staged, no
scale / minimum), noa / nob (activation / weight fragments of the first K substep reused), nomma, nobar.
test.loom: twin and n on the same operands, outputs equal bit for bit."""
import os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(sys.argv[1])
sys.path[:0] = [os.path.join(ROOT, "skills", "loom-port-llm", "starter"), os.path.join(HERE, "..", "gemm_r9700")]
import gen_gemm_bench as F
import gen_gemm_f16n as N
F.ROOT = ROOT
SHAPES = [("swiglu", 6656, 19968), ("store", 19968, 6656), ("store", 6656, 4096)]
ROWS = 1024
KW = {"n": {}, "nearly": dict(late=False), "snake": dict(order="snake"), "cr": dict(order="cr"), "xt": dict(xt=True), "t512": dict(big=True), "r1": dict(rf=1, order="cr"), "r1sn": dict(rf=1, order="snake")}


def q4k(rng, n, K):
    sb = K // 256
    b = rng.integers(0, 256, (n, sb, 144), dtype=np.uint8)
    for o, v in ((0, 2.0e-4), (2, 1.6e-3)):
        b[..., o:o + 2] = (rng.uniform(0.6, 1.4, (n, sb)) * v).astype(np.float16)[..., None].view(np.uint8).reshape(n, sb, 2)
    return b.reshape(-1).view(np.int8)


def rename(t, new):
    old = re.search(r'export\("(\w+)"\)', t).group(1)
    return t.replace(f'export("{old}") @{old}(', f'export("{new}") @{new}(')


def kw(v, mode):
    o = dict(KW.get(v, {}))
    return {**o, "cf": (4 if mode == "swiglu" else 8)} if o.get("rf") == 1 else o


def twin(mode):
    return F.gen_kernels(f"q4_k:{mode}")[f"g_gemm_q4_k_{mode}_m256_rdna4"]


def model_text(mode, v):
    """the package's kernel (padding-tile skip; the swiglu with f16 output and scales): m0 the twin, m1 the new one; a trailing x swaps the grid order"""
    import subprocess
    env = dict(os.environ, GEMM_FORMATS=f"q4_k:{mode}", GEMM_SKIP_PADDING="1", GEMM_N_FASTEST="1", GEMM_F16O_ON="swiglu", GEMM_R4_N="1" if v[1] == "1" else "0")
    txt = subprocess.run([sys.executable, os.path.join(ROOT, "skills", "loom-port-llm", "starter", "gen_gemm.py")], env=env, check=True, capture_output=True, text=True).stdout
    t = F.kernel_text(txt, f"g_gemm_q4_k_{mode}_m256" + ("_f16o" if mode == "swiglu" else "") + "_rdna4")
    if v.endswith("x"):
        a, b = "workgroups(%out_tiles, %row_tiles,", "workgroups(%row_tiles, %out_tiles,"
        a, b = (a, b) if a in t else (b, a)
        assert a in t
        t = t.replace(a, b)
        x, y = "%row_group_id = kernel.workgroup.id<", "%out_group_id = kernel.workgroup.id<"
        sw = lambda m: m.group(1) + ("y" if m.group(2) == "x" else "x") + ">"
        t = re.sub("(" + re.escape(x) + ")([xy])>", sw, t); t = re.sub("(" + re.escape(y) + ")([xy])>", sw, t)
    return t


def ab(t, v):
    if v == "nodq":
        t = re.sub(r"vector\.store %dq(\d), ", r"vector.store %cd\1, ", t)
    elif v in ("noa", "nob"):
        p = r"l\d" if v == "noa" else r"rf\d+"
        for m in re.finditer(rf"^ *(%({p})_([1-7])) = vector\.fragment\.load[^\n]*\n", t, re.M):
            t = t.replace(m.group(0), "", 1); t = re.sub(re.escape(m.group(1)) + r"\b", f"%{m.group(2)}_0", t)
    elif v == "nomma":
        t = re.sub(r"vector\.mma (%\w+), (%\w+), (%\w+) : vector<8xf16>, vector<8xf16>, vector<8xf32>", r"vector.addf \3, \3 : vector<8xf32>", t)
    elif v == "nobar":
        a, b = t.split(" = scf.for %step", 1); c, e = b.split("  %inv_view", 1)
        t = a + " = scf.for %step" + re.sub(r" *kernel\.barrier[^\n]*\n", "", c) + "  %inv_view" + e
    return t


def launch(kn, K, n, rows, ws, y):
    wt = ", ".join(f"tensor<{n * K // 256 * 144}xi8>" for _ in ws)
    return (f"  kernel.launch @{kn}[%rows, %n](%rows, %k, %n, %x, %s, {', '.join(ws)}, {y}) : [index, index](index, index, index, tensor<{rows}x{K}xf16>, "
            f"tensor<{rows}x2xf32>, {wt}, tensor<{rows}x{n}xf32>)\n")


def bench(d, v):
    out = []
    for mode, K, n in SHAPES:
        kn = f"k_{mode}_{K}x{n}"
        ws = ["%w", "%u"][:2 if mode == "swiglu" else 1]; wb = n * K // 256 * 144
        for i in range(len(ws)):
            p = os.path.join(d, f"w_{K}x{n}_{i}.npy")
            if not os.path.exists(p):
                t = q4k(np.random.default_rng(K + i), 256, K).reshape(256, -1)
                np.save(p, np.concatenate([np.roll(t, 144 * 7 * j, 1) for j in range(n // 256)]).reshape(-1))
        md = re.fullmatch(r"m[01]x?", v) is not None
        fo = md and mode == "swiglu"
        out.append(rename(model_text(mode, v) if md else twin(mode) if v == "base" else ab(N.gemm(mode, **kw(v, mode)), v), kn))
        out.append(f"""check.case public @{kn}_case {{
  %seed = check.literal value(12345) : i64
  %rows = check.literal value({ROWS}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n}) : index
  %s = check.generate.fill value(1.0) : tensor<{ROWS}x2xf32>
""" + "".join(f'  {w} = check.file.read.npy path("w_{K}x{n}_{i}.npy") : tensor<{wb}xi8>\n' for i, w in enumerate(ws)) +
                   f"  %x = check.generate.random.uniform seed(%seed) range(-1.0 to 1.0) : tensor<{ROWS}x{K}xf16>\n  %y = check.generate.fill value(0.0) : tensor<{ROWS}x{n}xf32>\n" +
                   (launch(kn, K, n, ROWS, ws, "%y") if not fo else f"  %yh = check.generate.fill value(0.0) : tensor<{ROWS}x{n}xf16>\n  %so = check.generate.fill value(0.0) : tensor<{ROWS}x2xf32>\n" +
                    launch(kn, K, n, ROWS, ws, "%yh, %so").replace(f"tensor<{ROWS}x{n}xf32>)", f"tensor<{ROWS}x{n}xf16>, tensor<{ROWS}x2xf32>)")) + f"  check.return\n}}\ncheck.benchmark<@{kn}_case> @{kn}_bm\n")
    return out


def tests(d):
    out = []; rng = np.random.default_rng(3); rows = 512
    for mode, K, n in (("store", 6656, 256), ("swiglu", 6656, 128), ("store", 19968, 128)):
        t = f"t_{mode}_{K}"; ws = ["%w", "%u"][:2 if mode == "swiglu" else 1]
        out += [rename(twin(mode), t + "_twin"), rename(N.gemm(mode), t + "_n"), rename(N.gemm(mode, xt=True), t + "_xt"), rename(N.gemm(mode, big=True), t + "_big")]
        for i in range(len(ws)):
            np.save(os.path.join(d, f"{t}_{i}.npy"), q4k(rng, n, K))
        x = rng.standard_normal((rows, K)).astype(np.float16)
        np.save(os.path.join(d, t + "_x.npy"), x); np.save(os.path.join(d, t + "_xt.npy"), x.reshape(rows // 256, 256, K // 64, 64).transpose(0, 2, 1, 3).reshape(rows, K))
        np.save(os.path.join(d, t + "_s.npy"), np.stack([np.ones(rows), rng.uniform(0.25, 2, rows)], 1).astype(np.float32))
        out.append(f"""check.case public @{t}_case {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n}) : index
  %x = check.file.read.npy path("{t}_x.npy") : tensor<{rows}x{K}xf16>
  %s = check.file.read.npy path("{t}_s.npy") : tensor<{rows}x2xf32>
""" + "".join(f'  {w} = check.file.read.npy path("{t}_{i}.npy") : tensor<{n * K // 256 * 144}xi8>\n' for i, w in enumerate(ws)) +
                   f"  %e = check.generate.fill value(1.0) : tensor<{rows}x{n}xf32>\n  %y = check.generate.fill value(2.0) : tensor<{rows}x{n}xf32>\n" +
                   launch(t + "_twin", K, n, rows, ws, "%e") + launch(t + "_n", K, n, rows, ws, "%y") +
                   f'  %xt = check.file.read.npy path("{t}_xt.npy") : tensor<{rows}x{K}xf16>\n  %yt = check.generate.fill value(3.0) : tensor<{rows}x{n}xf32>\n' +
                   launch(t + "_xt", K, n, rows, ws, "%yt").replace("%n, %x, ", "%n, %xt, ") +
                   f"  %yb = check.generate.fill value(4.0) : tensor<{rows}x{n}xf32>\n" + launch(t + "_big", K, n, rows, ws, "%yb") +
                   f"  check.expect.approximate actual(%yb) expected(%e) atol(0.0) rtol(0.0) nan(different) : tensor<{rows}x{n}xf32>, tensor<{rows}x{n}xf32>\n" +
                   f"  check.expect.approximate actual(%yt) expected(%e) atol(0.0) rtol(0.0) nan(different) : tensor<{rows}x{n}xf32>, tensor<{rows}x{n}xf32>\n" +
                   f"  check.expect.approximate actual(%y) expected(%e) atol(0.0) rtol(0.0) nan(different) : tensor<{rows}x{n}xf32>, tensor<{rows}x{n}xf32>\n  check.return\n}}\n")
    return out


if __name__ == "__main__":
    d = sys.argv[2]
    os.makedirs(d, exist_ok=True)
    for v in sys.argv[3:] or ["base"]:
        open(os.path.join(d, "bench%s.loom" % ("" if v == "base" else "_" + v)), "w").write(F.HEAD + "\n".join(bench(d, v)))
    open(os.path.join(d, "test.loom"), "w").write(F.HEAD + "\n".join(tests(d)))

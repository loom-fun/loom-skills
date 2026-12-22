#!/usr/bin/env python3
"""gemm_r9i8 kbench suite (R9700): the Q4_K prefill GEMMs on int8 WMMA (starter gen_gemm_i8.py) against the f16 twins, Muse-Glimmer-1.5-30B shapes,
realistic Q4_K weights (valid headers, random codes), normal activations.
usage: gen_bench.py ROOT OUTDIR [VARIANT ...]; VARIANT base: f16 twins; else i8 with options joined by "_": kb128, lv, ... (VAR below).
test.loom: quantizer + GEMM against a numpy emulation of the same int8 arithmetic (tight) and against the exact Q4_K product (loose)."""
import os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(sys.argv[1])
sys.path[:0] = [os.path.join(ROOT, "skills", "loom-port-llm", "starter"), os.path.join(HERE, "..", "gemm_r9700")]
import gen_gemm_bench as F
import gen_gemm_i8 as I
F.ROOT = ROOT
SHAPES = [("swiglu", 6656, 19968), ("store", 19968, 6656), ("store", 6656, 4096)]
ROWS = 1024
VAR = {"p256": {}, "p128": dict(kb=128), "lv1": dict(lv=1), "lv2": dict(lv=2), "lv2_kb128": dict(kb=128, lv=2),
       "nodec": dict(abl="nodec"), "late": dict(late=True), "lv1l": dict(lv=1, late=True), "lv2l": dict(lv=2, late=True), "lv3l": dict(lv=3, late=True), "lv3l_kb128": dict(lv=3, late=True, kb=128), "lv1l_kb128": dict(lv=1, late=True, kb=128), "nobar": dict(abl="nobar")}
TESTED = ["lv1l", "lv2", "lv3l", "lv3l_kb128"]


def q4k(rng, n, K):
    """random Q4_K rows with the headers of a real tensor: bytes [n, K/256, 144]"""
    sb = K // 256
    b = rng.integers(0, 256, (n, sb, 144), dtype=np.uint8)
    d = (rng.uniform(0.6, 1.4, (n, sb)) * 2.0e-4).astype(np.float16); m = (rng.uniform(0.6, 1.4, (n, sb)) * 1.6e-3).astype(np.float16)
    b[..., 0:2] = d[..., None].view(np.uint8).reshape(n, sb, 2); b[..., 2:4] = m[..., None].view(np.uint8).reshape(n, sb, 2)
    ls = rng.integers(28, 64, (n, sb, 8)).astype(np.uint8)
    lm = np.clip(ls.astype(np.int32) + rng.integers(-6, 7, ls.shape), 0, 63).astype(np.uint8)   # mins near 7.5 steps: codes centred on zero
    b[..., 4:8] = (ls[..., :4] & 63) | ((ls[..., 4:] >> 4) << 6)
    b[..., 8:12] = (lm[..., :4] & 63) | ((lm[..., 4:] >> 4) << 6)
    b[..., 12:16] = (ls[..., 4:] & 15) | ((lm[..., 4:] & 15) << 4)
    return b


def parts(b):
    n, sb, _ = b.shape
    d = b[..., 0:2].copy().view(np.float16)[..., 0].astype(np.float32); m = b[..., 2:4].copy().view(np.float16)[..., 0].astype(np.float32)
    s = b[..., 4:16].reshape(n, sb, 3, 4)
    ls = np.concatenate([s[:, :, 0] & 63, (s[:, :, 2] & 15) | ((s[:, :, 0] >> 2) & 48)], -1).astype(np.float32)
    lm = np.concatenate([s[:, :, 1] & 63, (s[:, :, 2] >> 4) | ((s[:, :, 1] >> 2) & 48)], -1).astype(np.float32)
    c = b[..., 16:].reshape(n, sb, 4, 32)
    q = np.stack([c & 15, c >> 4], 3).reshape(n, sb, 8, 32).astype(np.int64)
    return d[..., None] * ls, m[..., None] * lm, q


def w_exact(b):
    s, m, q = parts(b)
    return (s[..., None].astype(np.float64) * q - m[..., None]).reshape(b.shape[0], -1)


def w_int8(b, kb):
    """the kernel's weight codes [n, K] and column scales [n, K / kb]"""
    s, m, q = parts(b); n = b.shape[0]; g = kb // 32
    bd = np.maximum(np.abs(s * 15 - m), np.abs(m)).reshape(n, -1, g).max(-1).clip(1e-30)
    fx = np.repeat((np.float32(32512.0) / bd), g, 1).reshape(s.shape)
    M = np.rint(s * fx).astype(np.int64); B = np.rint(-m * fx).astype(np.int64) + 128
    return ((M[..., None] * q + B[..., None]) >> 8).reshape(n, -1), bd / 127


def x_int8(x, kb):
    r, K = x.shape; y = x.astype(np.float32).reshape(r, -1, kb); mx = np.abs(y).max(-1, keepdims=True).clip(1e-30)
    t = y * (127 / mx); return (np.sign(t) * np.floor(np.abs(t) + 0.5)).astype(np.int64).reshape(r, K), mx[..., 0] / 127


def save(d, name, a):
    np.save(os.path.join(d, name + ".npy"), a)


def rename(t, old, new):
    assert f'export("{old}") @{old}(' in t
    return t.replace(f'export("{old}") @{old}(', f'export("{new}") @{new}(')


def i8(mode, kn, **o):
    return rename(I.gemm(mode, **o), f"g_gemm_q4_k_{mode}_m256_i8k{o.get('kb', 256)}_rdna4", kn)


def bench(d, v):
    out = []
    o = VAR.get(v); kb = (o or {}).get("kb", 256)
    if o is not None:
        out.append(I.quant_kernel(kb=kb))
    for mode, K, N in SHAPES:
        kn = f"k_{mode}_{K}x{N}"
        ws = ["w", "u"][:2 if mode == "swiglu" else 1]; wb = N * K // 256 * 144
        for i, w in enumerate(ws):
            p = os.path.join(d, f"w_{K}x{N}_{i}.npy")
            if not os.path.exists(p):
                rng = np.random.default_rng(K + i); t = q4k(rng, 256, K).reshape(256, -1)
                np.save(p, np.concatenate([np.roll(t, 144 * 7 * j, 1) for j in range(N // 256)]).reshape(-1).view(np.int8))
        decl = "".join(f'  %{w} = check.file.read.npy path("w_{K}x{N}_{i}.npy") : tensor<{wb}xi8>\n' for i, w in enumerate(ws))
        wa, wt = ", ".join("%" + w for w in ws), ", ".join([f"tensor<{wb}xi8>"] * len(ws))
        head = f"""check.case public @{kn}_case {{
  %seed = check.literal value(12345) : i64
  %rows = check.literal value({ROWS}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({N}) : index
  %s = check.generate.fill value(1.0) : tensor<{ROWS}x2xf32>
{decl}  %y = check.generate.fill value(0.0) : tensor<{ROWS}x{N}xf32>
"""
        if o is None:
            t = F.gen_kernels(f"q4_k:{mode}")[f"g_gemm_q4_k_{mode}_m256_rdna4"]
            out.append(rename(t, f"g_gemm_q4_k_{mode}_m256_rdna4", kn))
            out.append(head + f"""  %x = check.generate.random.uniform seed(%seed) range(-1.0 to 1.0) : tensor<{ROWS}x{K}xf16>
  kernel.launch @{kn}[%rows, %n](%rows, %k, %n, %x, %s, {wa}, %y) : [index, index](index, index, index, tensor<{ROWS}x{K}xf16>, tensor<{ROWS}x2xf32>, {wt}, tensor<{ROWS}x{N}xf32>)
""")
        else:
            out.append(i8(mode, kn, **o))
            out.append(head + f"""  %x = check.generate.random.uniform seed(%seed) range(-100 to 100) : tensor<{ROWS * K + ROWS * K // kb * 4}xi8>
  kernel.launch @{kn}[%rows, %n](%rows, %k, %n, %x, %s, {wa}, %y) : [index, index](index, index, index, tensor<{ROWS * K + ROWS * K // kb * 4}xi8>, tensor<{ROWS}x2xf32>, {wt}, tensor<{ROWS}x{N}xf32>)
""")
        out.append(f"  check.return\n}}\ncheck.benchmark<@{kn}_case> @{kn}_bm\n")
    if o is not None and not [k for k in o if k != "kb"]:   # the quantizer itself
        for K in (6656, 19968):
            out.append(f"""check.case public @q_{K}_case {{
  %seed = check.literal value(12345) : i64
  %rows = check.literal value({ROWS}) : index
  %k = check.literal value({K}) : index
  %s = check.generate.fill value(1.0) : tensor<{ROWS}x2xf32>
  %x = check.generate.random.uniform seed(%seed) range(-1.0 to 1.0) : tensor<{ROWS}x{K}xf16>
  %q = check.generate.fill value(0) : tensor<{ROWS * K + ROWS * K // kb * 4}xi8>
  kernel.launch @g_quant_i8_{kb}[%rows, %k](%rows, %k, %x, %s, %q) : [index, index](index, index, tensor<{ROWS}x{K}xf16>, tensor<{ROWS}x2xf32>, tensor<{ROWS * K + ROWS * K // kb * 4}xi8>)
  check.return
}}
check.benchmark<@q_{K}_case> @q_{K}_bm
""")
    return out


def tests(d):
    out, seen = [], set()
    rng = np.random.default_rng(7)
    for v in TESTED:
        o = VAR[v]; kb = o.get("kb", 256)
        if kb not in seen:
            seen.add(kb); out.append(I.quant_kernel(kb=kb))
        for mode, K, n in (("store", 6656, 256), ("swiglu", 6656, 128), ("store", 19968, 128)):
            rows = 512; kn = f"t_{v}_{mode}_{K}"
            bs = [q4k(rng, n, K) for _ in range(2 if mode == "swiglu" else 1)]
            x = (rng.standard_normal((rows, K)) * np.exp(rng.standard_normal((1, K)) * 0.7) * 0.1).astype(np.float16)
            s = np.stack([np.ones(rows), rng.uniform(0.25, 2.0, rows)], 1).astype(np.float32)
            qx, sx = x_int8(x, kb); sx = sx * s[:, 1:]
            def prod(b):
                qw, sw = w_int8(b, kb); y = 0
                for j in range(K // kb):
                    sl = slice(j * kb, (j + 1) * kb)
                    y = y + (qx[:, sl].astype(np.float64) @ qw[:, sl].T.astype(np.float64)) * sx[:, j:j + 1] * sw[:, j][None]
                return y, (x.astype(np.float64) @ w_exact(b).T) * s[:, 1:]
            r = [prod(b) for b in bs]
            f = (lambda g, u: g / (1 + np.exp(np.clip(-g, -80, 80))) * u) if mode == "swiglu" else (lambda g: g)
            y, ex = f(*[a[0] for a in r]), f(*[a[1] for a in r])
            print(f"{kn}: emulated int8 vs exact {10 * np.log10((ex ** 2).sum() / ((y - ex) ** 2).sum()):.1f} dB", flush=True)
            save(d, kn + "_x", x); save(d, kn + "_s", s); save(d, kn + "_y", y.astype(np.float32))
            decl = "".join(f'  %w{i} = check.file.read.npy path("{kn}_w{i}.npy") : tensor<{b.size}xi8>\n' for i, b in enumerate(bs))
            for i, b in enumerate(bs):
                save(d, f"{kn}_w{i}", b.reshape(-1).view(np.int8))
            out.append(i8(mode, "k" + kn, **o))
            out.append(f"""check.case public @{kn}_case {{
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({n}) : index
  %x = check.file.read.npy path("{kn}_x.npy") : tensor<{rows}x{K}xf16>
  %s = check.file.read.npy path("{kn}_s.npy") : tensor<{rows}x2xf32>
{decl}  %e = check.file.read.npy path("{kn}_y.npy") : tensor<{rows}x{n}xf32>
  %q = check.generate.fill value(0) : tensor<{rows * K + rows * K // kb * 4}xi8>
  %y = check.generate.fill value(0.0) : tensor<{rows}x{n}xf32>
  kernel.launch @g_quant_i8_{kb}[%rows, %k](%rows, %k, %x, %s, %q) : [index, index](index, index, tensor<{rows}x{K}xf16>, tensor<{rows}x2xf32>, tensor<{rows * K + rows * K // kb * 4}xi8>)
  kernel.launch @k{kn}[%rows, %n](%rows, %k, %n, %q, %s, {", ".join(f"%w{i}" for i in range(len(bs)))}, %y) : [index, index](index, index, index, tensor<{rows * K + rows * K // kb * 4}xi8>, tensor<{rows}x2xf32>, {", ".join(f"tensor<{b.size}xi8>" for b in bs)}, tensor<{rows}x{n}xf32>)
  check.expect.approximate actual(%y) expected(%e) atol({3e-3 * float(y.std()):.3e}) rtol(2.0e-3) nan(different) : tensor<{rows}x{n}xf32>, tensor<{rows}x{n}xf32>
  check.return
}}
""")
    return out


if __name__ == "__main__":
    d = sys.argv[2]
    os.makedirs(d, exist_ok=True)
    for v in sys.argv[3:] or ["base"]:
        open(os.path.join(d, "bench%s.loom" % ("" if v == "base" else "_" + v)), "w").write(F.HEAD + "\n".join(bench(d, v)))
    open(os.path.join(d, "test.loom"), "w").write(F.HEAD + "\n".join(tests(d)))

#!/usr/bin/env python3
"""Muse-Glimmer-30B prefill GEMM microbenchmarks (Q4_K, 256-row tiles) at the model's shapes and chunk sizes, one file per variant.

usage: gen_glimmer.py ROOT RUNDIR SPEC...   SPEC: NAME@SHAPE:ROWS[:N],...[@ENV=VAL+ENV=VAL...] writes bench_NAME.loom (NAME base:
bench.loom). Shapes: down (K 19968), o (K 4096), sw (gate | up, K 6656). Env: gen_gemm's switches, plus ORDER (gen_llm._order_text
mode) and ABL (gen_q38.ablate). Kernel names are the same in every file (k_SHAPE_ROWS_N), so the summary compares the files. Weights:
synthetic Q4_K (random f16-valid scales, Gaussian codes) unless w/NAME.npy exists: random bytes hold NaN block scales."""
import importlib.util
import os
import re
import sys

import numpy as np
ROOT, OUT = os.path.abspath(sys.argv[1]), sys.argv[2]
SPECS = sys.argv[3:]
os.environ.setdefault("GEMM_M256_G32", "1")
_s = importlib.util.spec_from_file_location("gen_q38", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gemm_q38", "gen_q38.py"))
Q = importlib.util.module_from_spec(_s)
_s.loader.exec_module(Q)
_src = open(os.path.join(ROOT, "skills", "loom-port-llm", "starter", "gen_llm.py")).read()
_a = _src.index("def _order_text(")
exec(_src[_a: _src.index("\n\n\n", _a)])   # _order_text (gen_llm itself needs a config)
SHAPES = {"down": ("store", 19968, 6656, ["down"]), "o": ("store", 4096, 6656, ["o"]), "sw": ("swiglu", 6656, 19968, ["gate", "up"])}


def weight(name, nbytes):
    p = os.path.join(OUT, "w", f"{name}.npy")
    if os.path.exists(p):
        return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    rng = np.random.default_rng(len(name) + nbytes)
    n = nbytes // 144
    b = np.empty((n, 144), np.uint8)
    b[:, 0:4] = np.stack([rng.uniform(1e-4, 3e-4, n), rng.uniform(1e-4, 3e-4, n)], 1).astype("<f2").view(np.uint8).reshape(n, 4)
    b[:, 4:16] = rng.integers(0, 256, (n, 12), np.uint8)
    for i in range(0, n, 1 << 16):
        c = np.clip(np.rint(rng.standard_normal((min(1 << 16, n - i), 256), np.float32) * 3 + 7.5), 0, 15).astype(np.uint8)
        b[i:i + (1 << 16), 16:] = c[:, :128] | (c[:, 128:] << 4)
    np.save(p, b.reshape(-1).view(np.int8))


def bench(name, items, env):
    env = dict(env)
    order = env.pop("ORDER", "")
    parts = [Q.helpers()]
    for it in items.split(","):
        sh, rows, *n = it.split(":")
        mode, K, N, ws = SHAPES[sh]
        rows, N = int(rows), int(n[0]) if n else N
        t = Q.kernel("q4_k", mode, {**env, "Q38_NF": "0"})
        if order:
            t = _order_text(t, order)
        old = re.search(r'export\("(\w+)"\)', t).group(1)
        kn = f"k_{sh}_{rows}_{N}"
        parts.append(t.replace(f'export("{old}") @{old}(', f'export("{kn}") @{kn}('))
        wb = N * K // 256 * 144
        for w in ws:
            weight(f"{w}_{N}", wb)
        decl = "".join(f'  %w{i} = check.file.read.npy path("w/{w}_{N}.npy") : tensor<{wb}xi8>\n' for i, w in enumerate(ws))
        wa, wt = ", ".join(f"%w{i}" for i in range(len(ws))), ", ".join([f"tensor<{wb}xi8>"] * len(ws))
        parts.append(f"""check.case public @{kn}_case {{
  %seed = check.literal value(12345) : i64
  %rows = check.literal value({rows}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({N}) : index
  %x = check.generate.random.uniform seed(%seed) range(-1.0 to 1.0) : tensor<{rows}x{K}xf16>
  %s = check.generate.fill value(1.0) : tensor<{rows}x2xf32>
{decl}  %y = check.generate.fill value(0.0) : tensor<{rows}x{N}xf32>
  kernel.launch @{kn}[%rows, %n](%rows, %k, %n, %x, %s, {wa}, %y) : [index, index](index, index, index, tensor<{rows}x{K}xf16>, tensor<{rows}x2xf32>, {wt}, tensor<{rows}x{N}xf32>)
  check.return
}}
check.benchmark<@{kn}_case> @{kn}_bm
""")
    open(os.path.join(OUT, "bench.loom" if name == "base" else f"bench_{name}.loom"), "w").write("\n".join(parts))


for spec in SPECS:
    nm, items, *e = spec.split("@")
    bench(nm, items, dict(kv.split("=", 1) for kv in e[0].split("+")) if e else {})

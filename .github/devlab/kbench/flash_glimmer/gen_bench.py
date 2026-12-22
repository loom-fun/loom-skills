#!/usr/bin/env python3
"""Generate the flash_glimmer kbench suite: the gfx11 whole-tile prefill flash kernel of Muse-Glimmer-30B (head_dim 128, 32 query heads,
2 KV heads, output gate; gen_flash2.py) at one prefill chunk: k_fa8k / k_fa32k (global layer at the end of an 8k / 32k context), k_sw8k
(sliding layer, 2048 window).

usage: gen_bench.py ROOT OUTDIR [VARIANT ...]   VARIANT: base (bench.loom) or a FLASH2_MID option string, `+nokv` (timing-only: no global
K/V loads) appended for an ablation. test.loom: every non-ablation variant against a float64 numpy reference (sharp scores, permuted page
map): 2048 keys global, 4096 keys sliding (the window's edge), a 64-token context, two rows."""
import importlib.util
import json
import os
import re
import subprocess
import sys

import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(sys.argv[1])
OUT = sys.argv[2]
_s = importlib.util.spec_from_file_location("flash_strix", os.path.join(HERE, "..", "flash_strix", "gen_bench.py"))
S = importlib.util.module_from_spec(_s)
_s.loader.exec_module(S)
sys.path.insert(0, S.STARTER)
import flash2_mid  # noqa: E402
S.CONFIG = os.path.join(ROOT, "fleet", "Muse-Glimmer-1.5-30B-UD-Q4_K_XL-loom", "llm_config.json")
S.CFG = json.load(open(S.CONFIG))
S.QH, S.KVH, S.D = S.CFG["heads"], S.CFG["kv_heads"], S.CFG["head_dim"]
S.QD, S.R = S.QH * S.D, S.KVH * S.D
S.OUT = OUT
T, WIN = 1280, S.CFG["sliding_window"]
CASES = [("fa8k", 8192, 0), ("fa32k", 32768, 0), ("sw8k", 8192, 1)]


def kernel(variant, name):
    opts, _, abl = variant.partition("+")
    env = dict(os.environ, LLM_CONFIG=S.CONFIG, LOOM_RDNA4="0", FLASH2_OUT=os.path.join(OUT, f".fl_{name}.loom"), FLASH2_MID="" if opts == "base" else opts)
    subprocess.run([sys.executable, os.path.join(S.STARTER, "gen_flash2.py")], check=True, env=env)
    t = open(env["FLASH2_OUT"]).read()
    os.remove(env["FLASH2_OUT"])
    t = t[:t.index('kernel.def export("g_attention_flash2_partial")')]
    if abl == "nokv":
        t, n = re.subn(r"(%\w+) = vector\.load %\w*[kv]_cache\w*\[[^\n]* -> (vector<\d+xf16>)", r"\1 = vector.splatf 0.01 : \2", t)
        assert n
    t = t.replace('export("g_attention_flash2") @g_attention_flash2(', f'export("{name}") @{name}(')
    kvo = S.kvo(name)
    if "p" in opts:
        kvo += re.sub(r"@g_kv_(map|page_offset|page)\(", rf"@{name}_kvo_\1(", flash2_mid.page_functions(kvo.replace(f"@{name}_kvo(", "@g_kv_offset(")))
        t = re.sub(r"@g_kv_(map|page_offset|page)\(", rf"@{name}_kvo_\1(", t)
    return kvo + t.replace("@g_kv_offset(", f"@{name}_kvo(")


def case(name, pfx, ctx, t, sliding, gate, **kw):
    return S.launch(name, pfx, ctx, t, gate, **kw).replace("%sliding = check.literal value(0)", f"%sliding = check.literal value({sliding})")


def bench(v):
    out = []
    for tag, ctx, sl in CASES:
        name = f"k_{tag}"
        out += [kernel(v, name), f"check.case public @{name}_case {{\n" + case(name, f"b{ctx}", ctx, T, sl, "check.generate.fill value(4.0)") +
                f"  check.return\n}}\ncheck.benchmark<@{name}_case> @{name}_bm\n"]
    return S.HEAD + "\n".join(out)


def reference(kk, vv, q, pos, sliding):
    o = np.zeros(q.shape)
    qd, j = q.astype(np.float16).astype(np.float64), np.arange(len(kk))[None, :]
    dead = (j > pos[:, None]) | (sliding & (j <= pos[:, None] - WIN))
    for h in range(S.QH):
        kv = h // (S.QH // S.KVH)
        sc = qd[:, h] @ kk[:, kv].astype(np.float64).T * S.D ** -0.5
        sc[dead] = -1e30
        p = np.exp(sc - sc.max(-1, keepdims=True))
        o[:, h] = p / p.sum(-1, keepdims=True) @ vv[:, kv].astype(np.float64)
    return o


def tests(vs):
    rng = np.random.default_rng(3)
    cases = [("tA", 2048, 128, 0), ("tS", 4096, 128, 1), ("tC", 64, 64, 0), ("tB", 256, None, 0)]
    kws = {}
    for pfx, ctx, t, sl in cases:
        if pfx == "tB":
            ref, t, olen = S.inputs_rows(pfx, rng)
            kws[pfx] = dict(pool=512, olen=olen)
        else:
            kk, vv, q, info = S.inputs(pfx, ctx, t, rng, perm=True, q_scale=6.0)
            ref = reference(kk, vv, q, info[:, 1], bool(sl))
        gate = rng.standard_normal((t, S.QD)).astype(np.float32)
        S.save(pfx + "_g", gate)
        S.save(pfx + "_o", (ref.reshape(t, S.QD) / (1 + np.exp(-gate.astype(np.float64)))).astype(np.float32))
        kws.setdefault(pfx, {})["_t"] = t
    out = []
    for v in vs:
        for pfx, ctx, _, sl in cases:
            kw = dict(kws[pfx])
            t = kw.pop("_t")
            name = f"t_{v}_{pfx}"
            out += [kernel(v, name), f"check.case public @{name}_case {{\n" + case(name, pfx, ctx, t, sl, f'check.file.read.npy path("{pfx}_g.npy")', **kw) +
                    f'  %e = check.file.read.npy path("{pfx}_o.npy") : tensor<{t}x{S.QD}xf32>\n'
                    f"  check.expect.approximate actual(%o) expected(%e) atol(4.0e-3) rtol(4.0e-3) nan(different) : tensor<{t}x{S.QD}xf32>, tensor<{t}x{S.QD}xf32>\n  check.return\n}}\n"]
    return S.HEAD + "\n".join(out)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    vs = sys.argv[3:] or ["base"]
    for ctx in sorted({c for _, c, _ in CASES}):
        S.inputs(f"b{ctx}", ctx, T, np.random.default_rng(ctx))
    for v in vs:
        open(os.path.join(OUT, "bench.loom" if v == "base" else f"bench_{v}.loom"), "w").write(bench(v))
    open(os.path.join(OUT, "test.loom"), "w").write(tests([v for v in vs if "+" not in v]))

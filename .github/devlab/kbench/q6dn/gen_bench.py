#!/usr/bin/env python3
"""Generate the q6dn kbench suite: the int8 expert down matvec (K 512 -> N 2048, 2 tokens x 8 experts = 16 assignments, R 4
rows per workgroup) of a Q6_K / Q4_K MoE model as the generator emits it, per variant (generator env):
  q6 / q4          today's kernel (one 32-lane wave, lanes 16-31 idle at K 512)
  *_swar           Q6K_SWAR=1: the Q6_K codes assembled on 32-bit words (vector<32xi8> shifts lower to per-byte VALU)
  *_half           MOE_HALF=<fmt>: both half-waves work, each on R/2 rows
  q6_dd*           MOE_DD=dn:q6_k MOE_DD_HALF=q6_k: the Strix Halo program's dedup kernel
usage: gen_bench.py ROOT OUTDIR [VARIANT ...]  (variants ignored: one bench.loom with a case per kernel)
bench.loom: t_<v> = 16 launches over disjoint expert sets (every one of 256 experts once: 220 MB of Q6_K, beyond the MALL);
kernels renamed k_<v> (profile rows). test.loom: every variant's output equals its base's (check.expect.equal).
cfg.json: the generator config of the model (header dump; paths reduced to file names)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("LLM_CONFIG", os.path.join(HERE, "cfg.json"))
sys.argv = [sys.argv[0], os.path.join(os.path.abspath(sys.argv[1]), "skills", "loom-port-llm", "starter"), sys.argv[2]]
import os, subprocess, sys, json
ST, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
CFG = os.environ["LLM_CONFIG"]
os.makedirs(OUT, exist_ok=True)
E, K, N, KU, A, R = 256, 512, 2048, 8, 16, 4
# variant -> (fmt, env)
V = {"q6": ("q6_k", {}), "q6_swar": ("q6_k", {"Q6K_SWAR": "1"}), "q6_half": ("q6_k", {"MOE_HALF": "q6_k"}),
     "q6_swar_half": ("q6_k", {"Q6K_SWAR": "1", "MOE_HALF": "q6_k"}),
     "q6_dd": ("q6_k", {"MOE_DD": "dn:q6_k", "MOE_DD_HALF": "q6_k"}), "q6_dd_swar": ("q6_k", {"MOE_DD": "dn:q6_k", "MOE_DD_HALF": "q6_k", "Q6K_SWAR": "1"}),
     "q4": ("q4_k", {}), "q4_half": ("q4_k", {"MOE_HALF": "q4_k"})}
BASE = {"q6_swar": "q6", "q6_half": "q6", "q6_swar_half": "q6", "q6_dd": "q6", "q6_dd_swar": "q6", "q4_half": "q4"}
PY = r"""
import sys, os; sys.path.insert(0, sys.argv[1])
import gen_llm, gen_moe
fmt, R = sys.argv[2], int(sys.argv[3])
t = gen_moe.expert_mv(fmt, 512, 2048, 256, 8, R, "dn", iq=(gen_llm.iq_decode, gen_llm.iq_dot, gen_llm.iq_load))
if sys.argv[4] == "funcs":
    t = gen_llm.COMMON + gen_llm.ICODES
sys.stdout.write(t)
"""


def gen(fmt, env, what="kernel"):
    e = dict(os.environ, LLM_CONFIG=CFG, **env)
    return subprocess.run([sys.executable, "-c", PY, ST, fmt, str(R), what], env=e, check=True, capture_output=True, text=True).stdout


def funcs_of(text):
    """the func.def items of a generated module text (column-0 'func.def' up to its column-0 '}')"""
    out, cur = [], None
    for ln in text.splitlines(keepends=True):
        if cur is not None:
            cur.append(ln)
            if ln.rstrip() == "}":
                out.append("".join(cur)); cur = None
        elif ln.startswith("func.def"):
            cur = [ln]
    return out


base_funcs = funcs_of(gen("q6_k", {}, "funcs"))
swar_q6 = [f for f in funcs_of(gen("q6_k", {"Q6K_SWAR": "1"}, "funcs")) if "@g_q6_k_icodes(" in f]
assert len(swar_q6) == 1
src = "".join(base_funcs) + swar_q6[0].replace("@g_q6_k_icodes(", "@g_q6_k_icodes_w(")
KN = {}
for v, (fmt, env) in V.items():
    t = gen(fmt, env)
    old = f"g_moe_dn_{fmt}_q8_k{K}_r{R}"
    assert t.count(f'export("{old}")') == 1, v
    t = t.replace(old, f"k_{v}")
    if env.get("Q6K_SWAR"):
        assert "@g_q6_k_icodes(" in t
        t = t.replace("@g_q6_k_icodes(", "@g_q6_k_icodes_w(")
    src += t
    KN[v] = fmt
RB = {"q6_k": 2 * 210, "q4_k": 2 * 144}
X = f"tensor<{A * 16 * 32 + A * 16 * 2 * 4}xi8>"
Y = f"tensor<{A * N}xf32>"
IDS = f"tensor<{A}xi32>"
REP = E // A   # launches per timing case: disjoint expert sets, every expert once


def W(fmt):
    return f"tensor<{E * N * RB[fmt]}xi8>"


def case(v, timing):
    fmt = KN[v]
    s = (f"check.case public @{'t' if timing else 'e'}_{v} {{\n  %n = check.literal value({N}) : index\n  %a = check.literal value({A}) : index\n"
         f'  %x = check.file.read.npy path("d/x.npy") : {X}\n  %w = check.file.read.npy path("d/w_{fmt}.npy") : {W(fmt)}\n'
         f"  %y = check.generate.fill value(0.0) : {Y}\n")
    for i in range(REP if timing else 1):
        s += f'  %ids{i} = check.file.read.npy path("d/ids{i}.npy") : {IDS}\n'
        s += f"  kernel.launch @k_{v}[%n, %a](%n, %a, %ids{i}, %x, %w, %y) : [index, index](index, index, {IDS}, {X}, {W(fmt)}, {Y})\n"
    if not timing:
        b = BASE.get(v)
        if b:
            s += f"  %yb = check.generate.fill value(0.0) : {Y}\n"
            s += f"  kernel.launch @k_{b}[%n, %a](%n, %a, %ids0, %x, %w, %yb) : [index, index](index, index, {IDS}, {X}, {W(fmt)}, {Y})\n"
            s += f"  check.expect.equal actual(%y) expected(%yb) : {Y}\n"
    s += "  check.return\n}\n"
    if timing:
        s += f"check.benchmark<@t_{v}> @t_{v}_bm\n"
    return s


open(os.path.join(OUT, "bench.loom"), "w").write(src + "".join(case(v, True) for v in V))
open(os.path.join(OUT, "test.loom"), "w").write(src + "".join(case(v, False) for v in V))
json.dump({"variants": list(V), "base": BASE, "E": E, "K": K, "N": N, "A": A, "R": R, "REP": REP}, open(os.path.join(OUT, "meta.json"), "w"))
print("ok", len(src))

# inputs
import os, sys
import numpy as np
d = os.path.join(OUT, "d"); os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(7)
E, N, K, A = 256, 2048, 512, 16
G = K // 32
q = rng.integers(-127, 128, size=(A, G, 32), dtype=np.int8)
dm = np.stack([rng.uniform(0.001, 0.05, size=(A, G)).astype(np.float16).astype(np.float32), q.astype(np.int32).sum(-1).astype(np.float32)], -1)
np.save(f"{d}/x.npy", np.concatenate([q.reshape(-1).view(np.int8), dm.astype(np.float32).reshape(-1).view(np.int8)]))
nb = E * N * (K // 256)
b6 = rng.integers(0, 256, size=(nb, 210), dtype=np.uint8)
b6[:, 192:208] = rng.integers(-32, 32, size=(nb, 16)).astype(np.int8).view(np.uint8)            # scales int8
b6[:, 208:210] = rng.uniform(1e-4, 2e-3, size=nb).astype(np.float16).view(np.uint8).reshape(nb, 2)   # d
np.save(f"{d}/w_q6_k.npy", b6.reshape(-1).view(np.int8))
b4 = rng.integers(0, 256, size=(nb, 144), dtype=np.uint8)
b4[:, 0:2] = rng.uniform(1e-4, 2e-3, size=nb).astype(np.float16).view(np.uint8).reshape(nb, 2)       # d
b4[:, 2:4] = rng.uniform(1e-4, 2e-3, size=nb).astype(np.float16).view(np.uint8).reshape(nb, 2)       # dmin
np.save(f"{d}/w_q4_k.npy", b4.reshape(-1).view(np.int8))
perm = rng.permutation(E).astype(np.int32)
for i in range(E // A):
    np.save(f"{d}/ids{i}.npy", perm[i * A:(i + 1) * A])
print("data ok")

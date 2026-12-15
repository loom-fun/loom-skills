#!/usr/bin/env python3
"""Generate the gemm_smallm kbench suite: the trunk k-quant GEMMs at 17-64 tokens per step (the 64-row tile kernels
g_gemm_<fmt>_<mode>_rdna4 that Qwen3.5-9B Q4_K_M decode runs from 17 concurrent tokens), at the model's shapes, weights cold
(launches cycle over distinct tensors beyond the 64 MB MALL, so the time is the weight stream).

usage: gen_bench.py ROOT OUTDIR [VARIANT ...]   ROOT: the loom-skills checkout (its starter generates the kernels); VARIANT: base
(file bench.loom) or a key of VARIANTS (file bench_<name>.loom). Each variant is a gen_gemm.py environment. Also writes test.loom:
every variant's kernel against a NumPy float64 reference on exactly dequantized random-but-valid weights, plus variant == base
bit-identity checks, run by devlab_kbench.sh's "tests" step. Benchmarks are k_<fmt>_<mode>_<K>x<N>_<rows>: ms per REPS launches."""
import os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.abspath(os.path.join(HERE, "../../../.."))
import numpy as np

HEAD = "amdgpu.target<gfx12-generic> @rdna4 {subgroup_size = 32}\n\n"
HELPERS = open(os.path.join(HERE, "..", "gemm_r9700", "gemm_helpers.loom")).read() + "\n"
VARIANTS = {   # name -> gen_gemm.py environment (the old kernel is "base": no environment)
    "base": {},
    "g2": {"GEMM_S64_G": "2"},
    "u2": {"GEMM_S64_U": "2"},
    "u4": {"GEMM_S64_U": "4"},
    "g2u2": {"GEMM_S64_G": "2", "GEMM_S64_U": "2"},
    "db2": {"GEMM_S64_U": "2", "GEMM_S64_DB": "1"},
    "db4": {"GEMM_S64_U": "4", "GEMM_S64_DB": "1"},
    "rg": {"GEMM_S64_RG": "1"},
    "g2u2rg": {"GEMM_S64_G": "2", "GEMM_S64_U": "2", "GEMM_S64_RG": "1"},
    "ur": {"GEMM_S64_G": "2", "GEMM_S64_U": "2", "GEMM_S64_RG": "1", "GEMM_S64_UR": "2"},
    "urho": {"GEMM_S64_G": "2", "GEMM_S64_U": "2", "GEMM_S64_RG": "1", "GEMM_S64_UR": "2", "GEMM_S64_HO": "1"},
    "ho": {"GEMM_S64_G": "2", "GEMM_S64_U": "2", "GEMM_S64_RG": "1", "GEMM_S64_HO": "1"},
    "db2rg": {"GEMM_S64_U": "2", "GEMM_S64_DB": "1", "GEMM_S64_RG": "1"},
    "g2rg": {"GEMM_S64_G": "2", "GEMM_S64_RG": "1"},
    "u2rg": {"GEMM_S64_U": "2", "GEMM_S64_RG": "1"},
    "nomma": {"abl": "nomma"},
    "nobar": {"abl": "nobar"},
    "nodq": {"abl": "nodq"},   # no weight loads or dequantization: the x staging, LDS, barriers and MMAs alone
    "pf": {"GEMM_S64_PF": "1"},
    "t32": {"GEMM_S64_TN": "32"},
    "t32pf": {"GEMM_S64_TN": "32", "GEMM_S64_PF": "1"},
    # direct-weight kernel (gen_gemm_dw.py): waves along N x waves along K
    "dw22": {"GEMM_DW": "1", "GEMM_DW_NW": "2", "GEMM_DW_KS": "2"},   # MT dispatch 1,2,4 by the live rows
    "dw22m4": {"GEMM_DW": "1", "GEMM_DW_NW": "2", "GEMM_DW_KS": "2", "GEMM_DW_MTS": "4"},
    "dw21": {"GEMM_DW": "1", "GEMM_DW_NW": "2", "GEMM_DW_KS": "1"},
    "dw24": {"GEMM_DW": "1", "GEMM_DW_NW": "2", "GEMM_DW_KS": "4"},
    "dw41": {"GEMM_DW": "1", "GEMM_DW_NW": "4", "GEMM_DW_KS": "1"},
    "dw42": {"GEMM_DW": "1", "GEMM_DW_NW": "4", "GEMM_DW_KS": "2"},
    # ablations of the pf kernel (timing only, wrong results): what the time is made of
    "pf_nomma": {"GEMM_S64_PF": "1", "abl": "nomma"},
    "pf_nobar": {"GEMM_S64_PF": "1", "abl": "nobar"},
    "pf_noxld": {"GEMM_S64_PF": "1", "abl": "noxld"},
}


def ablate(text, abl):
    if abl == "nomma":
        return re.sub(r"^(\s*)(%\w+) = vector\.mma (%\w+), (%\w+), (%\w+) : vector<8xf16>, vector<8xf16>, vector<8xf32>$", r"\1\2 = vector.addf \5, \5 : vector<8xf32>", text, flags=re.M)
    if abl == "nobar":
        return re.sub(r"^\s*kernel\.barrier<workgroup>[^\n]*\n", "", text, flags=re.M)
    if abl == "noxld":   # the next step's activation load is the carried value again
        return re.sub(r"^(\s*)%x_nxt = vector\.load [^\n]*$", r"\1%x_nxt = vector.bitcast %x_half : vector<16xf16> to vector<16xf16>", text, flags=re.M)
    if abl == "nodq":
        return re.sub(r"^(\s*)(%deq\d+(?:_\d+)?) = vector\.fmaf [^\n]*$", r"\1\2 = vector.splatf 1.0 : vector<16xf16>", text, flags=re.M)
    raise SystemExit("ablation " + abl)
BYTES = {"q4_k": 144, "q5_k": 176, "q6_k": 210}
# (fmt, mode, K, N): Qwen3.5-9B Q4_K_M trunk projections (hidden 4096, ffn 12288, GDN qkv 8192, attention/o 4096)
SHAPES = [("q4_k", "swiglu", 4096, 12288), ("q4_k", "store", 12288, 4096), ("q4_k", "store", 4096, 8192), ("q4_k", "store", 4096, 4096),
          ("q5_k", "store", 4096, 4096), ("q5_k", "store", 12288, 4096), ("q6_k", "store", 12288, 4096), ("q6_k", "store", 4096, 4096)]
ROWS = 64
MALL = 96 * 2 ** 20   # cycle enough distinct weight tensors that the total exceeds this


def reps(fmt, mode, K, N):
    wb = N * K // 256 * BYTES[fmt] * (2 if mode == "swiglu" else 1)
    return max(2, -(-MALL // wb))


def kernel_text(text, name):
    m = re.search(r'kernel\.def (?:target\(@\w+\) )?export\("%s"\)' % re.escape(name), text)
    s = text.index("kernel.def", m.start())
    e = text.index("  kernel.return\n}\n", s) + len("  kernel.return\n}\n")
    return text[s:e]


_cache = {}


def gen(variant, fmt, mode):
    key = (variant, fmt, mode)
    if key not in _cache:
        env = dict(os.environ, GEMM_FORMATS=f"{fmt}:{mode}", GEMM_SKIP_PADDING="1", GEMM_N_FASTEST="1", LOOM_RDNA4="1",
                   **{k: v for k, v in VARIANTS[variant].items() if k != "abl"})
        _cache[key] = subprocess.run([sys.executable, os.path.join(ROOT, "skills", "loom-port-llm", "starter", "gen_gemm.py")], env=env,
                                     check=True, capture_output=True, text=True).stdout
    return _cache[key]


def rename(text, old, new):
    return text.replace(f'export("{old}") @{old}(', f'export("{new}") @{new}(')


def kern(variant, fmt, mode, new):
    old = f"g_gemm_{fmt}_{mode}_rdna4"
    text = rename(kernel_text(gen(variant, fmt, mode), old), old, new)
    return ablate(text, VARIANTS[variant]["abl"]) if "abl" in VARIANTS[variant] else text


LIVE = [16, 32, 48]   # live rows (scale0 != 0) of extra benches: the c16/c32/c48 verify steps padded to 64 rows
LIVE_SHAPES = [("q4_k", "swiglu", 4096, 12288), ("q4_k", "store", 12288, 4096), ("q4_k", "store", 4096, 8192), ("q6_k", "store", 12288, 4096)]


def bench(variant, outdir):
    out = []
    cases = [(f, m, K, N, ROWS) for f, m, K, N in SHAPES] + [(f, m, K, N, L) for L in LIVE for f, m, K, N in LIVE_SHAPES]
    for fmt, mode, K, N, live in cases:
        kn = f"k_{fmt}_{mode}_{K}x{N}_{live}"
        sc = np.zeros((ROWS, 2), np.float32); sc[:live, :] = 1.0
        save(outdir, f"s_live{live}", sc)
        R = reps(fmt, mode, K, N)
        nw = 2 if mode == "swiglu" else 1
        wb = N * K // 256 * BYTES[fmt]
        decl, launches = "", ""
        for r in range(R):
            names = []
            for w in range(nw):
                decl += f"  %w{r}_{w} = check.generate.random.uniform seed(%seed{r}_{w}) range(-128 to 127) : tensor<{wb}xi8>\n"
                names.append(f"%w{r}_{w}")
            wt = ", ".join([f"tensor<{wb}xi8>"] * nw)
            launches += (f"  kernel.launch @{kn}[%rows, %n](%rows, %k, %n, %x, %s, {', '.join(names)}, %y) : [index, index](index, index, index, "
                         f"tensor<{ROWS}x{K}xf16>, tensor<{ROWS}x2xf32>, {wt}, tensor<{ROWS}x{N}xf32>)\n")
        seeds = "".join(f"  %seed{r}_{w} = check.literal value({100 + 7 * r + w}) : i64\n" for r in range(R) for w in range(nw))
        out.append(kern(variant, fmt, mode, kn))
        out.append(f"""check.case public @{kn}_case {{
  %seed = check.literal value(12345) : i64
{seeds}  %rows = check.literal value({ROWS}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({N}) : index
  %x = check.generate.random.uniform seed(%seed) range(-1.0 to 1.0) : tensor<{ROWS}x{K}xf16>
  %s = check.file.read.npy path("s_live{live}.npy") : tensor<{ROWS}x2xf32>
{decl}  %y = check.generate.fill value(0.0) : tensor<{ROWS}x{N}xf32>
{launches}  check.return
}}
check.benchmark<@{kn}_case> @{kn}_bm
""")
    return out


# ---- tests: realistic weights, NumPy reference ----
def save(d, name, a):
    np.save(os.path.join(d, name + ".npy"), a)


def make_weights(rng, fmt, N, K):
    """(raw uint8 [N, K/256, BYTES], dequantized float64 [N, K]) for random valid blocks."""
    nb = K // 256
    raw = rng.integers(0, 256, (N, nb, BYTES[fmt]), dtype=np.uint8)
    d = rng.uniform(0.002, 0.02, (N, nb)).astype(np.float16)
    dm = rng.uniform(0.001, 0.01, (N, nb)).astype(np.float16)
    if fmt in ("q4_k", "q5_k"):
        raw[:, :, 0:2] = d.view(np.uint8).reshape(N, nb, 2)
        raw[:, :, 2:4] = dm.view(np.uint8).reshape(N, nb, 2)
        sc = raw[:, :, 4:16].astype(np.int64)
        S = np.zeros((N, nb, 8)); M = np.zeros((N, nb, 8))
        for j in range(8):   # get_scale_min_k4
            if j < 4:
                S[:, :, j] = sc[:, :, j] & 63; M[:, :, j] = sc[:, :, j + 4] & 63
            else:
                S[:, :, j] = (sc[:, :, j + 4] & 15) | ((sc[:, :, j - 4] >> 6) << 4)
                M[:, :, j] = (sc[:, :, j + 4] >> 4) | ((sc[:, :, j] >> 6) << 4)
        if fmt == "q4_k":
            qs = raw[:, :, 16:144].reshape(N, nb, 4, 32)
            q = np.stack([qs & 15, qs >> 4], 3).reshape(N, nb, 8, 32)
        else:
            qh = raw[:, :, 16:48]
            qs = raw[:, :, 48:176].reshape(N, nb, 4, 32)
            lo = np.stack([qs & 15, qs >> 4], 3).reshape(N, nb, 8, 32)
            hi = np.stack([(qh >> g) & 1 for g in range(8)], 2)   # [N, nb, 8(g), 32(l)]
            q = lo + 16 * hi
        W = d.astype(np.float64)[:, :, None, None] * S[:, :, :, None] * q - dm.astype(np.float64)[:, :, None, None] * M[:, :, :, None]
        return raw, W.reshape(N, K)
    raw[:, :, 208:210] = d.view(np.uint8).reshape(N, nb, 2)
    ql = raw[:, :, 0:128].astype(np.int64); qh = raw[:, :, 128:192].astype(np.int64); sc = raw[:, :, 192:208].view(np.int8).astype(np.int64)
    W = np.zeros((N, nb, 256))
    for c in range(256):
        half, j, l = c // 128, (c % 128) // 32, c % 32
        q = ((ql[:, :, half * 64 + (j % 2) * 32 + l] >> (4 * (j // 2))) & 15) | (((qh[:, :, half * 32 + l] >> (2 * j)) & 3) << 4)
        W[:, :, c] = d.astype(np.float64) * sc[:, :, half * 8 + 2 * j + l // 16] * (q - 32)
    return raw, W.reshape(N, K)


TESTS = [("q4_k", "store", 4096, 256), ("q4_k", "swiglu", 4096, 128), ("q4_k", "store", 12288, 128), ("q5_k", "store", 4096, 128),
         ("q5_k", "store", 12288, 128), ("q6_k", "store", 4096, 128), ("q6_k", "store", 12288, 128),
         ("q4_k", "store", 4096, 128, 20), ("q4_k", "swiglu", 4096, 128, 40), ("q6_k", "store", 4096, 128, 9), ("q4_k", "store", 4096, 128, 48)]   # last: live rows


def tests(outdir, variants):
    rng = np.random.default_rng(11)
    out, kdone = [], set()
    for fmt, mode, K, N, *lv in TESTS:
        live = lv[0] if lv else ROWS
        nw = 2 if mode == "swiglu" else 1
        Ws, raws = [], []
        for _ in range(nw):
            raw, W = make_weights(rng, fmt, N, K)
            raws.append(raw.reshape(-1).view(np.int8)); Ws.append(W)
        x = rng.standard_normal((ROWS, K)).astype(np.float16)
        x[live:] = 0   # dead rows (scale 0): a skipped tile leaves y at 0, a computed one gives 0 too
        g = x.astype(np.float64) @ Ws[0].T
        y = g / (1 + np.exp(np.clip(-g, -80, 80))) * (x.astype(np.float64) @ Ws[1].T) if mode == "swiglu" else g
        tag = f"{fmt}_{mode}_{K}x{N}" + (f"_L{live}" if live < ROWS else "")
        sc = np.zeros((ROWS, 2), np.float32); sc[:live] = 1.0
        save(outdir, f"t_{tag}_x", x); save(outdir, f"t_{tag}_y", y.astype(np.float32)); save(outdir, f"t_{tag}_s", sc)
        decl, args, tys = "", [], []
        for i, r in enumerate(raws):
            save(outdir, f"t_{tag}_w{i}", r)
            decl += f'  %w{i} = check.file.read.npy path("t_{tag}_w{i}.npy") : tensor<{r.size}xi8>\n'
            args.append(f"%w{i}"); tys.append(f"tensor<{r.size}xi8>")
        tol = 0.02 * float(np.abs(y).std() + 1e-6)
        body, checks = "", ""
        for v in variants:
            if (v, fmt, mode) not in kdone:
                out.append(kern(v, fmt, mode, f"t_{v}_{fmt}_{mode}"))
                kdone.add((v, fmt, mode))
            body += (f"  %y_{v} = check.generate.fill value(0.0) : tensor<{ROWS}x{N}xf32>\n"
                     f"  kernel.launch @t_{v}_{fmt}_{mode}[%rows, %n](%rows, %k, %n, %x, %s, {', '.join(args)}, %y_{v}) : [index, index](index, index, index, "
                     f"tensor<{ROWS}x{K}xf16>, tensor<{ROWS}x2xf32>, {', '.join(tys)}, tensor<{ROWS}x{N}xf32>)\n")
            checks += f"  check.expect.close actual(%y_{v}) expected(%e) atol({tol:.3e}) rtol(2.0e-2) nan(different) : tensor<{ROWS}x{N}xf32>\n"
            if v != variants[0]:   # bit identity with the first (old) variant
                checks += f"  check.expect.close actual(%y_{v}) expected(%y_{variants[0]}) atol(0.0) rtol(0.0) nan(different) : tensor<{ROWS}x{N}xf32>\n"
        out.append(f"""check.case public @t_{tag}_case {{
  %rows = check.literal value({ROWS}) : index
  %k = check.literal value({K}) : index
  %n = check.literal value({N}) : index
  %x = check.file.read.npy path("t_{tag}_x.npy") : tensor<{ROWS}x{K}xf16>
  %s = check.file.read.npy path("t_{tag}_s.npy") : tensor<{ROWS}x2xf32>
{decl}  %e = check.file.read.npy path("t_{tag}_y.npy") : tensor<{ROWS}x{N}xf32>
{body}{checks}  check.return
}}
""")
    return out


if __name__ == "__main__" and len(sys.argv) > 2:
    d = sys.argv[2]
    os.makedirs(d, exist_ok=True)
    vs = sys.argv[3:] or ["base"]
    if vs[0] != "base":
        vs = ["base"] + vs
    for v in vs:
        if v not in VARIANTS:
            raise SystemExit("unknown variant " + v)
        open(os.path.join(d, "bench%s.loom" % ("" if v == "base" else "_" + v)), "w").write(HEAD + HELPERS + "\n".join(bench(v, d)))
    text = HEAD + HELPERS + "\n".join(tests(d, [v for v in vs if "abl" not in VARIANTS[v]]))   # ablations are timing only
    # hrx-loom 0.1.0+: float comparison is check.expect.approximate with the actual and expected types
    text = re.sub(r"check\.expect\.close (actual\(.*\)) : (.*)$", r"check.expect.approximate \1 : \2, \2", text, flags=re.M)
    open(os.path.join(d, "test.loom"), "w").write(text)

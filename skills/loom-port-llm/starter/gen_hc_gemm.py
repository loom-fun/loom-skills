"""Hyper-connection (qwen4exp, DeepSeek-V4 style mHC) fused prefill GEMMs, as transforms of main's Q4_0 m256 GEMM.

Both kernels are text transforms of gen_gemm.gemm_big256("q4_0", "store") as gen_llm builds it (GEMM_Q4_0_NATIVE=1,
GEMM_SKIP_PADDING=1, GEMM_N_FASTEST=1: the kernel g_gemm_q4_0_store_m256, 256-row x 128-column tiles, 8 waves = 4 row groups
of 64 rows x 2 column groups of 64 columns, each wave 4 x 4 fragments of 16 x 16). Their gfx12 twins are
gen_gemm_rdna4.twin() of the gfx11 text (unchanged), and their sel* template wrappers are dual_target.apply()'s.

  g_hcks_q4_0_m256_ks<KS>[_kt]   k-split down projection (hc_*_down, n = rank, k = HC*H): grid z = KS splits of K, each
                                 split writes its own f32 partial; the consumer (g_hc_act_ks_f16) sums them.
  g_hcmx_q4_0_m256[_kt]          up projection (hc_*_up, n = HC*H, k = rank) fused with the stream mix of build_hc_mix:
                                 y[t, c] = 1/HC * sum_s sigmoid(gate[t, s*H + c]) * xn[t, s*H + c]  (f32, H wide).
Flags: `_kt` = the HC*H-wide f16 operand (hcks: x, hcmx: hn) is in the K-tiled layout [HC*H/64][rows][64] (what
g_hc_pp_*_kt_* writes) instead of row-major [rows][HC*H]; `_rdna4` = the gfx12 twin.

geo keys: hidden (H), hc (HC streams; must be 4 = fragments per wave), rank (HC bottleneck width), optional prove_bounds
(bool, default False = byte-identical to the fork; True = hcks gets the assumes the current hrx-loom (skills/loom-setup/sdk.json) needs to compile it, see hcks()).
eps is not used here. The 65536 in the assumes is main's GEMM bound on k (gen_gemm: range(%k_arg, 64, 65536)).

Public API: emit(name, geo) -> str, names(geo) -> list, template_items(kernel, sel, geo) -> {item key: text},
weight_bytes(geo) -> int, ref_g_hcks_q4_0_m256_ks4(...), ref_g_hcmx_q4_0_m256(...), dequant_q4_0(...).
"""
import functools
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import gen_gemm_rdna4 as _rdna4   # noqa: E402
import dual_target as _dual       # noqa: E402

KS = 4            # k splits of g_hcks (grid z); a design constant (name suffix ks4)
KT = 64           # K-tile width of the _kt layout (= the GEMM's K step)
FRAG = 16         # WMMA fragment edge
TILE_ROWS = 256   # m256 row tile
TN = 128          # m256 output-column tile
WAVE_COLS = 64    # output columns per wave (2 column groups)
CF = WAVE_COLS // FRAG   # 16-column fragments per wave (4)
QK = 32           # Q4_0 block values
QB = 18           # Q4_0 block bytes

FMTS = ("q4_0", "q8_0")   # weight formats of the mixer matrices (hc.weights): q4_0 (the fork's) or q8_0 (the generic default)
BASE = "g_gemm_q4_0_store_m256"   # the q4_0 source kernel (dual_target tags: _dual.BASE, not this)
_ENV = dict(GEMM_SKIP_PADDING="1", GEMM_N_FASTEST="1", GEMM_M256="1", LOOM_RDNA4="1")
_ENV_FMT = {"q4_0": dict(GEMM_FORMATS="q4_0:store", GEMM_Q4_0_NATIVE="1"), "q8_0": dict(GEMM_FORMATS="q8_0:store")}
_QB = {"q4_0": 18, "q8_0": 34}
_ENV_OFF = ("GEMM_M256_DB", "GEMM_M256_G32", "GEMM_M256_A32", "GEMM_M256_XG", "GEMM_M256_WS", "GEMM_QGS_FMTS",
            "GEMM_M256_MIXED", "GEMM_F16O_ON", "GEMM_M256_F16O", "GEMM_M256_EDQ", "GEMM_M256_XCLAMP", "GEMM_M256_SWZ")


def _check(geo):
    H, HC, R = geo["hidden"], geo["hc"], geo["rank"]
    assert HC == CF, f"hc ({HC}) must equal the fragments per wave ({CF}): each wave fragment column is one stream"
    assert (TN // HC) % 2 == 0 and TN // HC == 2 * FRAG, "an output tile covers TN/HC hidden columns, FRAG per wave column group"
    assert H % (TN // HC) == 0, f"hidden ({H}) must be a multiple of {TN // HC} (hidden columns per hcmx tile)"
    assert (HC * H) % (KS * KT) == 0, f"HC*H ({HC * H}) must be a multiple of KS*KT={KS * KT} (each k split whole K tiles)"
    assert R % KT == 0, f"rank ({R}) must be a multiple of {KT} (hcmx K step)"
    return H, HC, R


@functools.lru_cache(maxsize=2)
def main_m256(fmt="q4_0"):
    """main's g_gemm_<fmt>_store_m256 gfx11 text (untagged), exactly as gen_llm's gen_gemm.py subprocess emits it."""
    env = {k: v for k, v in os.environ.items() if k not in _ENV_OFF and not k.startswith("GEMM_")}
    env.update(_ENV)
    env.update(_ENV_FMT[fmt])
    base = f"g_gemm_{fmt}_store_m256"
    out = subprocess.run([sys.executable, os.path.join(HERE, "gen_gemm.py")], capture_output=True, text=True,
                         check=True, env=env).stdout
    for part in re.split(r"(?m)^(?=kernel\.def )", out):
        if part.startswith(f'kernel.def export("{base}") '):
            return _rdna4.kernel_text(part)
    raise RuntimeError(f"gen_gemm.py emitted no {base}")


def _sub(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


def _rename(text, new, fmt="q4_0"):
    base = f"g_gemm_{fmt}_store_m256"
    return _sub(text, f'kernel.def export("{base}") @{base}(', f'kernel.def export("{new}") @{new}(')


def _kt_x(text, prove=False):
    """The GEMM activation x read from the K-tiled layout [k/KT][rows][KT] (f16) instead of [rows][k]. PROVE: the K-tile
    index gets an `lt %kt_n` assume (the current hrx-loom cannot prove it from the k-split arithmetic)."""
    text = _sub(text, "  %x_view = buffer.view %x[%origin] : buffer -> view<[%rows]x[%k]xf16>\n",
                f"  %kt_n = index.div %k, %c{KT} : index\n"
                f"  %x_view = buffer.view %x[%origin] : buffer -> view<[%kt_n]x[%rows]x{KT}xf16>\n")
    load = re.compile(r"^(\s*)(%\w+) = vector\.load %x_view\[(%\w+), %x_(\w+)\] : view<\[%rows\]x\[%k\]xf16> -> (vector<\d+xf16>)$")
    out, done = [], set()
    for l in text.split("\n"):
        m = load.match(l)
        if m:
            ind, res, row, col, vt = m.groups()
            assert re.search(rf"%x_{col} = index\.add %\w+, %x_stage_col : index", text), col   # col = (K tile origin) + x_stage_col
            if col not in done:
                done.add(col)
                out.append(f"{ind}%ktx_{col} = index.div %x_{col}, %c{KT} : index")
                if prove:
                    out.append(f"{ind}%ktx_{col}_b = index.assume %ktx_{col} [lt(%ktx_{col}, %kt_n)] : index")
            l = f"{ind}{res} = vector.load %x_view[%ktx_{col}{'_b' if prove else ''}, {row}, %x_stage_col] : view<[%kt_n]x[%rows]x{KT}xf16> -> {vt}"
        out.append(l)
    assert len(done) == 2, done
    return "\n".join(out)


def hcks(geo, kt, fmt="q4_0"):
    """gfx11 text of g_hcks_q4_0_m256_ks<KS>[_kt] (untagged). geo["prove_bounds"] (default False = the fork's text): add the
    two assumes (split end <= 65536, K-tile index < k/KT) without which the current hrx-loom rejects the kernel (SUBRANGE/011 on the
    x loads, then TARGET/003 u32 address width on the weight prefetch). The fork's own items fail that verifier; only the
    _kt variant is made provable (the row-major one, unlaunched, still fails SUBRANGE/010)."""
    _check(geo)
    prove = bool(geo.get("prove_bounds"))
    name = f"g_hcks_{fmt}_m256_ks{KS}" + ("_kt" if kt else "")
    t = _rename(main_m256(fmt), name, fmt)
    # grid: row tiles fastest (main's GEMM_N_FASTEST order undone) and z = the k split
    t = _sub(t, "  kernel.launch.config workgroups(%out_tiles, %row_tiles, %c1)",
             f"  %cks = index.constant {KS} : index\n  kernel.launch.config workgroups(%row_tiles, %out_tiles, %cks)")
    t = _sub(t, "  %row_group_id = kernel.workgroup.id<y> : index\n  %out_group_id = kernel.workgroup.id<x> : index",
             "  %row_group_id = kernel.workgroup.id<x> : index\n  %out_group_id = kernel.workgroup.id<y> : index")
    og = "  %out_group = index.assume %out_group_id [lt(%out_group_id, %out_tile_count)] : index\n"
    t = _sub(t, og, og + f"""  %ks_c = index.constant {KS} : index
  %kz_id = kernel.workgroup.id<z> : index
  %kz = index.assume %kz_id [range(%kz_id, 0, {KS - 1})] : index
  %ksub = index.div %k, %ks_c : index
  %kbase = index.mul %kz, %ksub : index
""")
    # K range of this split: [kbase, kbase + k/KS)
    t = _sub(t, f"  %k_steps = index.div %k, %c{KT} : index", f"  %k_steps = index.div %ksub, %c{KT} : index")
    for v, s in (("%dqcolap", "%stage_col"), ("%dqcolbp", "%stage_col1"), ("%x_colp", "%x_stage_col")):
        t = _sub(t, f"{v} = index.add %c0, {s} : index", f"{v} = index.add %kbase, {s} : index")
    t = _sub(t, f"    %k_origin = index.mul %step, %c{KT} : index",
             f"    %k_origin0 = index.mul %step, %c{KT} : index\n    %k_origin = index.add %k_origin0, %kbase : index")
    t = _sub(t, f"    %k_limit = index.sub %k, %c{KT} : index",
             f"    %k_end = index.add %kbase, %ksub : index\n    %k_limit = index.sub %k_end, %c{KT} : index" if not prove else
             f"    %k_end0 = index.add %kbase, %ksub : index\n    %k_end = index.assume %k_end0 [range(%k_end0, {KT}, 65536)] : index\n"
             f"    %k_limit = index.sub %k_end, %c{KT} : index")
    t = _sub(t, f"      %x_ko = index.mul %x_ns, %c{KT} : index",
             f"      %x_ko0 = index.mul %x_ns, %c{KT} : index\n      %x_ko = index.add %x_ko0, %kbase : index")
    # output: partial sums at y[row][kz][n] (f32)
    t = _sub(t, "  %y_layout = encoding.layout.strided [%n, %c1] : encoding<layout>\n"
                "  %tile_first = index.madd %row_origin, %n, %out_origin : index\n",
             "  %nks = index.mul %n, %ks_c : index\n"
             "  %y_layout = encoding.layout.strided [%nks, %c1] : encoding<layout>\n"
             "  %rowks = index.mul %row_origin, %ks_c : index\n"
             "  %rowz = index.add %rowks, %kz : index\n"
             "  %tile_first = index.madd %rowz, %n, %out_origin : index\n")
    return _kt_x(t, prove) if kt else t


def _row(r):
    return "%wave_row" if r == 0 else f"%wave_row{r}"


def hcmx(geo, kt, fmt="q4_0"):
    """gfx11 text of g_hcmx_q4_0_m256[_kt] (untagged)."""
    H, HC, _ = _check(geo)
    W = HC * H
    CT = TN // HC   # hidden columns per output tile (32)
    name = f"g_hcmx_{fmt}_m256" + ("_kt" if kt else "")
    t = _rename(main_m256(fmt), name, fmt)
    t = _sub(t, ", %w: buffer, %y: buffer) {", ", %w: buffer, %hn: buffer, %y: buffer) {")
    for c in (FRAG, WAVE_COLS, CT, HC):
        assert f"  %c{c} = index.constant {c} : index\n" in t, c
    # weight row of tile column j: stream s = (j % WAVE_COLS) / FRAG (the wave's fragment), hidden column
    # c = out_group*CT + (j / WAVE_COLS)*FRAG + j % FRAG; row = s*H + c
    t = _sub(t, "  %w_out_row_value = index.add %out_origin, %stage_row : index\n", f"""  %pm_q = index.rem %stage_row, %c{WAVE_COLS} : index
  %pm_s = index.div %pm_q, %c{FRAG} : index
  %pm_l = index.rem %stage_row, %c{FRAG} : index
  %pm_hw = index.div %stage_row, %c{WAVE_COLS} : index
  %pm_hw16 = index.mul %pm_hw, %c{FRAG} : index
  %pm_cb = index.mul %out_group, %c{CT} : index
  %pm_c0 = index.add %pm_cb, %pm_hw16 : index
  %pm_c = index.add %pm_c0, %pm_l : index
  %pm_hd = index.constant {H} : index
  %pm_sh = index.mul %pm_s, %pm_hd : index
  %w_out_row_value = index.add %pm_sh, %pm_c : index
""")
    # epilogue: replace main's 16 fragment stores with the sigmoid-gated stream mean
    start = t.index("  %y_layout = encoding.layout.strided [%n, %c1] : encoding<layout>\n")
    end = t.rindex("  }\n  kernel.return\n}")
    old = t[start:end]
    RF = len(re.findall(r"^  %inv\d+ = vector\.fragment\.load<result>", t, re.M))
    assert old.count("vector.fragment.store<result>") == RF * CF and "%o0r" in old, (RF, CF)
    L = [f"""  %mx_h = index.constant {H} : index
  %mx_w = index.constant {W} : index
  %mx_c0 = index.mul %out_group, %c{CT} : index
  %mx_hl = encoding.layout.strided [%mx_h, %c1] : encoding<layout>
  %mx_hf = index.madd %row_origin, %mx_h, %mx_c0 : index
  %mx_ho = index.scale %mx_hf, %four : index, offset -> offset
  %mx_hv = buffer.view %y[%mx_ho] : buffer -> view<{TILE_ROWS}x{CT}xf32, %mx_hl>
  %mx_nl = encoding.layout.strided [%mx_w, %c1] : encoding<layout>
  %mx_kl = encoding.layout.strided [%c{KT}, %c1] : encoding<layout>
  %mx_wc = index.div %wave_col, %c{HC} : index
  %mx_scale = vector.splatf {1.0 / HC!r} : vector<8xf32>"""]
    lay = "%mx_kl" if kt else "%mx_nl"
    for s in range(HC):
        L.append(f"  %mx_so{s} = index.constant {s * H} : index\n  %mx_sc{s} = index.add %mx_c0, %mx_so{s} : index")
        if kt:   # hn[t, col] at [col / KT][t][col % KT]
            L.append(f"""  %mx_kc{s} = index.div %mx_sc{s}, %c{KT} : index
  %mx_ki{s} = index.rem %mx_sc{s}, %c{KT} : index
  %mx_kr{s} = index.madd %mx_kc{s}, %rows, %row_origin : index
  %mx_nf{s} = index.madd %mx_kr{s}, %c{KT}, %mx_ki{s} : index""")
        else:
            L.append(f"  %mx_nf{s} = index.madd %row_origin, %mx_w, %mx_sc{s} : index")
        L.append(f"""  %mx_no{s} = index.scale %mx_nf{s}, %two : index, offset -> offset
  %mx_nv{s} = buffer.view %hn[%mx_no{s}] : buffer -> view<{TILE_ROWS}x{CT}xf16, {lay}>""")
    for r in range(RF):
        for s in range(HC):
            rs = f"{r}{s}"
            prev = "%zero8" if s == 0 else f"%mx_a{r}{s - 1}"
            L.append(f"""  %mx_v{rs}_s = vector.mulf %o0r{r}c{s}, %inv{r} : vector<8xf32>
  %mx_v{rs} = vector.addf %mx_v{rs}_s, %zero8 : vector<8xf32>
  %mx_sg{rs} = vector.logisticf<afn> %mx_v{rs} : vector<8xf32>
  %mx_hh{rs} = vector.fragment.load<result> %mx_nv{s}[{_row(r)}, %mx_wc] shape [%c{FRAG}, %c{FRAG}] : view<{TILE_ROWS}x{CT}xf16, {lay}> -> vector<8xf16>
  %mx_hx{rs} = vector.extf %mx_hh{rs} : vector<8xf16> to vector<8xf32>
  %mx_p{rs} = vector.mulf %mx_sg{rs}, %mx_hx{rs} : vector<8xf32>
  %mx_a{rs} = vector.addf {prev}, %mx_p{rs} : vector<8xf32>""")
        L.append(f"""  %mx_o{r} = vector.mulf %mx_a{r}{HC - 1}, %mx_scale : vector<8xf32>
  vector.fragment.store<result> %mx_o{r}, %mx_hv[{_row(r)}, %mx_wc] shape [%c{FRAG}, %c{FRAG}] : vector<8xf32>, view<{TILE_ROWS}x{CT}xf32, %mx_hl>""")
    return t[:start] + "\n".join(L) + "\n" + t[end:]


_NAME = re.compile(rf"^g_(hcks)_(q4_0|q8_0)_m256_ks{KS}(_kt)?(_rdna4)?$|^g_(hcmx)_(q4_0|q8_0)_m256(_kt)?(_rdna4)?$")


def _parse(name):
    m = _NAME.match(name)
    assert m, f"unknown kernel {name}"
    if m.group(1):
        return "hcks", m.group(2), bool(m.group(3)), bool(m.group(4))
    return "hcmx", m.group(6), bool(m.group(7)), bool(m.group(8))


def _kernel(name, geo):
    fam, fmt, kt, r4 = _parse(name)
    g11 = (hcks if fam == "hcks" else hcmx)(geo, kt, fmt)
    if r4:
        return _rdna4.twin(g11)
    return g11.replace("kernel.def export(", f"kernel.def target(@{_dual.BASE}) export(", 1)   # dual_target's tag


def weight_bytes(geo, fmt="q4_0"):
    """Bytes of one hc_*_down / hc_*_up matrix in FMT (rank x HC*H values)."""
    return geo["rank"] * geo["hc"] * geo["hidden"] // QK * _QB[fmt]


def _launch(kernel, geo):
    hn = ", %hn" if kernel.startswith("g_hcmx") else ""
    vt = f"view<{weight_bytes(geo, _parse(kernel)[1])}xi8>"
    tys = "index, index, index, buffer, buffer, " + vt + ", buffer" + (", buffer" if hn else "")
    return (f"  kernel.launch @{kernel}[%tp, %n](%tp, %k, %n, %x, %s, %w{hn}, %y) : [index, index]({tys})", tys)


def template_items(kernel, sel, geo):
    """The fork's template wrappers of launched gfx11 kernel KERNEL (e.g. g_hcks_q4_0_m256_ks4_kt) under number SEL, built by
    dual_target.apply on a one-launch program: {"template_decl__selN_K": ..., "template_def__selN_K_rdna3": ..., "..._rdna4": ...}.
    SEL is the program-wide launch-signature counter of dual_target (Strix fork: hcks 4, hcmx 6; R9700: 13, 15)."""
    launch, tys = _launch(kernel, geo)
    prog = (_kernel(kernel, geo).replace(f"kernel.def target(@{_dual.BASE}) ", "kernel.def ", 1) + "\n"
            + _kernel(kernel + "_rdna4", geo) + "\n"
            + f"command.def @p(%tp: index, %k: index, %n: index, %x: buffer, %s: buffer, %w: {tys.split(', ')[5]}, "
            + ("%hn: buffer, " if kernel.startswith("g_hcmx") else "") + "%y: buffer) {\n" + launch + "\n  command.return\n}\n")
    text = _dual.apply(prog, enable=True, select="launch")
    nm = f"sel{sel}_{kernel}"
    text = text.replace(f"sel1_{kernel}", nm)
    out = {}
    m = re.search(rf"^template\.decl @{nm}\(.*\)$", text, re.M)
    out[f"template_decl__{nm}"] = m.group(0)
    for tgt in (_dual.BASE, _dual.TWIN):
        m = re.search(rf"^template\.def<@{nm}> target\(@{tgt}\) .*?\n  template\.return\n\}}", text, re.M | re.S)
        out[f"template_def__{nm}_{tgt}"] = m.group(0)
    return out


_SEL = re.compile(r"^sel(\d+)_(g_\w+)$")


def emit(name, geo):
    """Full text of kernel NAME (flags from the name), or of template `selN_<kernel>` (decl + both defs)."""
    m = _SEL.match(name)
    if m:
        return "\n".join(template_items(m.group(2), int(m.group(1)), geo).values()) + "\n"
    return _kernel(name, geo)


def names(geo, fmts=("q4_0",)):
    _check(geo)
    out = []
    for f in fmts:
        for kt in ("", "_kt"):
            for r4 in ("", "_rdna4"):
                out += [f"g_hcks_{f}_m256_ks{KS}{kt}{r4}", f"g_hcmx_{f}_m256{kt}{r4}"]
    return out


# ---------------------------------------------------------------- numpy references

def dequant_q4_0(wbytes, n, k):
    """Q4_0 [n][k/32] blocks (f16 d, 16 bytes: low nibbles values 0..15, high nibbles 16..31) -> f16 [n, k], each value
    (q - 8) * d rounded to f16 as the GEMM's dequant does (f16 multiply)."""
    b = np.frombuffer(bytes(wbytes), np.uint8).reshape(n, k // QK, QB)
    d = b[:, :, :2].copy().view(np.float16)[:, :, 0]
    q = b[:, :, 2:]
    codes = np.concatenate([q & 15, q >> 4], axis=2).astype(np.float16) - np.float16(8)
    return (codes * d[:, :, None]).astype(np.float16).reshape(n, k)


def dequant_q8_0(wbytes, n, k):
    """Q8_0 [n][k/32] blocks (f16 d, 32 int8 codes) -> f16 [n, k], each value q * d rounded to f16 (the GEMM's dequant)."""
    b = np.frombuffer(bytes(wbytes), np.uint8).reshape(n, k // QK, 34)
    d = b[:, :, :2].copy().view(np.float16)[:, :, 0]
    q = b[:, :, 2:].copy().view(np.int8).astype(np.float16)
    return (q * d[:, :, None]).astype(np.float16).reshape(n, k)


_DEQ = {"q4_0": dequant_q4_0, "q8_0": dequant_q8_0}


def _untiled(x16, rows, k, kt):
    x = np.asarray(x16, np.float16)
    if kt:
        return x.reshape(k // KT, rows, KT).transpose(1, 0, 2).reshape(rows, k)
    return x.reshape(rows, k)


def _live_tiles(scales, rows):
    s = np.asarray(scales, np.float32).reshape(rows, 2)
    return [bool(np.any(s[r0:r0 + TILE_ROWS, 0] != 0)) for r0 in range(0, rows, TILE_ROWS)]


def ref_g_hcks_q4_0_m256_ks4(x16, scales, w, rows, k, n, kt=True, y=None, fmt="q4_0"):
    """g_hcks_q4_0_m256_ks4[_kt] (launch: grid [rows, n]; args rows, k, n, x, scales, w, y). The HC down projection
    (blk.*.hc_{attn,ffn}_down, n = rank, k = HC*H) split into KS=4 equal K ranges, one grid-z workgroup each:
      x      f16 [rows][k] (_kt: [k/64][rows][64]), the normalized residual xn (g_hc_pp_*: unscaled, scales = (1,1) or (0,0))
      scales f32 [rows][2]: col 0 liveness (a 256-row tile whose col-0 scales are all 0 writes nothing), col 1 output multiplier
      w      Q4_0 [n][k] (row-major blocks)
      y      f32 [rows][KS][n]: y[t, z, j] = scales[t,1] * sum_{kk in split z} x[t,kk] * W[j,kk]  (W dequantized to f16,
             f16 x f16 products, f32 accumulation in WMMA order: compare with a tolerance)
    The consumer g_hc_act_ks_f16 sums the KS partials, then 1/HC, silu (llama.cpp build_hc_mix `lo`).
    Requires rows % 256 == 0, n % 128 == 0, k % 256 == 0. Dead tiles keep y's prior contents (y argument, default NaN)."""
    assert rows % TILE_ROWS == 0 and k % (KS * KT) == 0, (rows, k)
    assert n % TN == 0, f"n = rank ({n}) must be a multiple of {TN} (the m256 output tile; rank 320 needs the weight padded to 384 rows)"
    X = _untiled(x16, rows, k, kt).astype(np.float32)
    Wd = _DEQ[fmt](w, n, k).astype(np.float32)
    inv = np.asarray(scales, np.float32).reshape(rows, 2)[:, 1:2]
    out = np.full((rows, KS, n), np.nan, np.float32) if y is None else np.array(y, np.float32).reshape(rows, KS, n)
    ks = k // KS
    live = _live_tiles(scales, rows)
    for z in range(KS):
        part = (X[:, z * ks:(z + 1) * ks].astype(np.float64) @ Wd[:, z * ks:(z + 1) * ks].T.astype(np.float64)).astype(np.float32) * inv
        for i, lv in enumerate(live):
            if lv:
                out[i * TILE_ROWS:(i + 1) * TILE_ROWS, z] = part[i * TILE_ROWS:(i + 1) * TILE_ROWS]
    return out


def ref_g_hcmx_q4_0_m256(x16, scales, w, hn16, rows, k, n, hc=4, kt=True, y=None, fmt="q4_0"):
    """g_hcmx_q4_0_m256[_kt] (launch: grid [rows, n]; args rows, k, n, x, scales, w, hn, y). The HC up projection
    (blk.*.hc_{attn,ffn}_up: n = HC*H gate rows, stream-major: row s*H + c; k = rank) fused with build_hc_mix's mix:
      x      f16 [rows][k]  silu(lo) from g_hc_act_ks_f16 (row-scaled f16), scales f32 [rows][2] (col 0 liveness, col 1 multiplier)
      hn     f16 [rows][HC*H] (_kt: [HC*H/64][rows][64]), the normalized residual xn (same buffer the hcks kernel read)
      y      f32 [rows][H]:  gate = scales[:,1] * (x . W^T)   (W dequantized to f16, f32 accumulation)
             y[t, c] = (1/HC) * sum_s sigmoid(gate[t, s*H + c]) * hn[t, s*H + c]
    = llama.cpp `mixed` (ggml_dsv4_hc_pre_gated) except that xn enters in f16 (llama.cpp: f32). Sigmoid is logisticf<afn>.
    Requires HC == 4, rows % 256 == 0, H % 32 == 0. Dead 256-row tiles keep y's prior contents."""
    H = n // hc
    X = np.asarray(x16, np.float16).reshape(rows, k).astype(np.float64)
    Wd = _DEQ[fmt](w, n, k).astype(np.float64)
    inv = np.asarray(scales, np.float32).reshape(rows, 2)[:, 1:2]
    gate = (X @ Wd.T).astype(np.float32) * inv
    hn = _untiled(hn16, rows, n, kt).astype(np.float32)
    sg = (1.0 / (1.0 + np.exp(-gate.astype(np.float64)))).astype(np.float32)
    acc = np.zeros((rows, H), np.float32)
    for s in range(hc):
        acc = acc + sg[:, s * H:(s + 1) * H] * hn[:, s * H:(s + 1) * H]
    mixed = acc * np.float32(1.0 / hc)
    out = np.full((rows, H), np.nan, np.float32) if y is None else np.array(y, np.float32).reshape(rows, H)
    for i, lv in enumerate(_live_tiles(scales, rows)):
        if lv:
            out[i * TILE_ROWS:(i + 1) * TILE_ROWS] = mixed[i * TILE_ROWS:(i + 1) * TILE_ROWS]
    return out


ref_g_hcks_q4_0_m256_ks4_kt = ref_g_hcks_q4_0_m256_ks4
ref_g_hcmx_q4_0_m256_kt = ref_g_hcmx_q4_0_m256
ref_g_hcks_q8_0_m256_ks4_kt = functools.partial(ref_g_hcks_q4_0_m256_ks4, fmt="q8_0")
ref_g_hcmx_q8_0_m256_kt = functools.partial(ref_g_hcmx_q4_0_m256, fmt="q8_0")

QWEN4_35B = dict(hidden=2048, hc=4, rank=256, eps=9.999999974752427e-07)
FLASH_NEXT = dict(hidden=2560, hc=4, rank=320, eps=9.999999974752427e-07)

if __name__ == "__main__":
    g = QWEN4_35B
    for nm in sys.argv[1:] or names(g):
        sys.stdout.write(emit(nm, g).rstrip("\n") + "\n\n")

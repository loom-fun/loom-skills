"""Choice decode.act_q8.epilogue (env ACT_Q8_EPI, default off): the int8 activations of a down projection are written by the
kernel that produces its f32 input, not by a separate g_quant_q8 launch.

Producers (matvec epochs: decode, verify, MTP proposals):
  routed-expert gate + up  (gen_llm moe g_moe_gu_* int8 kernels, %act -> %actq)  -> <name>_qe
  shared-expert gate + up  (gen_llm._mv swiglu int8 kernels, %f -> %f16q)        -> <name>_qe, only with ACT_Q8_EPI_SHEXP=1
A q8 group is 32 consecutive outputs of one row, and these producers spread a group over 32 / R workgroups (R rows each), so
the quantization runs in the workgroup that finishes a group last ("last arriver"): every lane fences its f32 stores (device
release), the workgroup synchronizes, then one lane per (row, group) the workgroup wrote counts on a device-scope counter; the
lane that brings it to 32 / R acquires, quantizes the group with g_quant_q8's ops on the stored f32 values (the same vector ops,
so every code and (F16-rounded d, code sum) is bit-identical) and takes the counter back to 0 (an atomic add of -32 / R). The f32 output is still written (the
GEMM epochs and nothing else read it). Counters: one i32 per (row, group) per producer kind, a buffer per command program,
zeroed once at its start by g_qe_zero (each launch leaves them at 0 again).
"""
import re

PREFIX = "qe"


def _quant(row, grp, x_view, q_view, m_view, ind):
    """g_quant_q8's body (gen_llm) for one (row, group): the same ops in the same order."""
    body = f"""%qe_v = vector.load {x_view}[{row}, {grp}, %qe_c0] : view<[%qe_rows]x[%qe_ng]x32xf32> -> vector<32xf32>
%qe_a = vector.absf %qe_v : vector<32xf32>
%qe_amax = vector.reduce<maxnumf> %qe_a, %qe_zero_f : vector<32xf32>, f32
%qe_d = scalar.divf %qe_amax, %qe_c127 : f32
%qe_nz = scalar.cmpf one, %qe_amax, %qe_zero_f : f32
%qe_dv = vector.splat %qe_d : vector<32xf32>
%qe_sc = vector.divf %qe_v, %qe_dv : vector<32xf32>
%qe_rd = vector.roundf %qe_sc : vector<32xf32>
%qe_nzv = vector.splat %qe_nz : vector<32xi1>
%qe_rs = vector.select %qe_nzv, %qe_rd, %qe_zero32 : vector<32xf32>
%qe_q = vector.fptosi %qe_rs : vector<32xf32> to vector<32xi8>
%qe_qw = vector.bitcast %qe_q : vector<32xi8> to vector<8xi32>
vector.store %qe_qw, {q_view}[{row}, {grp}, %qe_c0] : vector<8xi32>, view<[%qe_rows]x[%qe_ng]x8xi32>
%qe_qs = vector.dot4i<s8s8> %qe_q, %qe_ones8, %qe_zero8i : vector<32xi8>, vector<32xi8>, vector<8xi32>
%qe_qsi = vector.reduce<addi> %qe_qs, %qe_zero_i : vector<8xi32>, i32
%qe_qsf = scalar.sitofp %qe_qsi : i32 to f32
%qe_dh = scalar.fptrunc %qe_d : f32 to f16
%qe_da = scalar.extf %qe_dh : f16 to f32
%qe_meta = vector.from_elements %qe_da, %qe_qsf : vector<2xf32>
vector.store %qe_meta, {m_view}[{row}, {grp}, %qe_c0] : vector<2xf32>, view<[%qe_rows]x[%qe_ng]x2xf32>"""
    return "\n".join(ind + ln for ln in body.splitlines()) + "\n"


def _epilogue(rows, y, row_sel, arrivals):
    """The last-arriver epilogue appended before the kernel's final `kernel.return`. rows: the f32 output's row count (index
    value); y: its buffer; row_sel: text defining %qe_live (i1, this lane owns a written row) and %qe_row (that row);
    arrivals: workgroups per group (32 / rows per workgroup)."""
    return f"""  // decode.act_q8.epilogue: the last of the {arrivals} workgroups of a (row, 32-output group) writes its int8 activations
  buffer.fence scope(device) ordering(release)
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %qe_c0 = index.constant 0 : index
  %qe_c32 = index.constant 32 : index
  %qe_rows = index.assume {rows} [range({rows}, 1, 65536)] : index
  %qe_ng = index.div %n, %qe_c32 : index
  %qe_grp_v = index.div %row_base, %qe_c32 : index
  %qe_grp = index.assume %qe_grp_v [lt(%qe_grp_v, %qe_ng)] : index
  %qe_nslot = index.mul %qe_rows, %qe_ng : index
  %qe_cv = buffer.view %qcnt[%zero] : buffer -> view<[%qe_nslot]xi32>
  %qe_xv = buffer.view {y}[%zero] : buffer -> view<[%qe_rows]x[%qe_ng]x32xf32>
  %qe_qv = buffer.view %yq[%zero] : buffer -> view<[%qe_rows]x[%qe_ng]x8xi32>
  %qe_mb = index.cast %n : index to offset
  %qe_mo = index.scale %qe_rows, %qe_mb : index, offset -> offset
  %qe_mv = buffer.view %yq[%qe_mo] : buffer -> view<[%qe_rows]x[%qe_ng]x2xf32>
  %qe_one = scalar.constant 1 : i32
  %qe_zero_i = scalar.constant 0 : i32
  %qe_last = scalar.constant {arrivals - 1} : i32
  %qe_reset = scalar.constant {-arrivals} : i32
  %qe_zero_f = scalar.constant 0.0 : f32
  %qe_c127 = scalar.constant 127.0 : f32
  %qe_zero8i = vector.splati 0 : vector<8xi32>
  %qe_ones8 = vector.splati 1 : vector<32xi8>
  %qe_zero32 = vector.splatf 0.0 : vector<32xf32>
{row_sel}  scf.if %qe_live {{
    %qe_r = index.assume %qe_row [lt(%qe_row, %qe_rows)] : index
    %qe_s0 = index.mul %qe_r, %qe_ng : index
    %qe_sv = index.add %qe_s0, %qe_grp : index
    %qe_s = index.assume %qe_sv [lt(%qe_sv, %qe_nslot)] : index
    %qe_old = view.atomic.rmw<addi> %qe_one, %qe_cv[%qe_s] {{ordering = acq_rel, scope = device}} : i32, view<[%qe_nslot]xi32> -> i32
    %qe_is_last = scalar.cmpi eq, %qe_old, %qe_last : i32
    scf.if %qe_is_last {{
      buffer.fence scope(device) ordering(acquire)
{_quant("%qe_r", "%qe_grp", "%qe_xv", "%qe_qv", "%qe_mv", "      ")}      %qe_back = view.atomic.rmw<addi> %qe_reset, %qe_cv[%qe_s] {{ordering = relaxed, scope = device}} : i32, view<[%qe_nslot]xi32> -> i32
    }}
  }}
"""


TAIL = "  kernel.return\n}\n"


def _rename(text, name):
    new = f"{name}_qe"
    assert text.count(f'kernel.def export("{name}") @{name}(') == 1, name
    return text.replace(f'kernel.def export("{name}") @{name}(', f'kernel.def export("{new}") @{new}(', 1), new


def mv_qe(text):
    """gen_llm._mv text of an int8 swiglu matvec (rows_per R | 32, TG tokens per workgroup) -> <name>_qe with launch args
    (..., %y, %yq, %qcnt)."""
    name = re.search(r'kernel\.def export\("([^"]+)"\) @', text).group(1)
    assert re.match(r"g_mv_\w+_swiglu(_t\d+)?_q8_r\d+$", name), f"q8_epi.mv_qe: {name}"
    R = int(re.search(r"  %rows_per = index\.constant (\d+) : index\n", text).group(1))
    TG = int(re.search(r"  %tg = index\.constant (\d+) : index\n", text).group(1))
    assert 32 % R == 0 and TG <= 64, (name, R, TG)
    text, new = _rename(text, name)
    sig = "%w: buffer, %w2: buffer, %y: buffer) {"
    assert text.count(sig) == 1, name
    text = text.replace(sig, "%w: buffer, %w2: buffer, %y: buffer, %yq: buffer, %qcnt: buffer) {", 1)
    assert text.endswith(TAIL) and "%token0 = " in text and "%row_base = " in text, name
    sel = f"""  %qe_tg = index.constant {TG} : index
  %qe_lj = index.cmp ult, %workitem, %qe_tg : index
  %qe_row = index.add %token0, %workitem : index
  %qe_lt = index.cmp ult, %qe_row, %tokens : index
  %qe_live = scalar.andi %qe_lj, %qe_lt : i1
"""
    return new, text[:-len(TAIL)] + _epilogue("%tokens", "%y", sel, 32 // R) + TAIL


def moe_gu_qe(text):
    """gen_llm g_moe_gu_* int8 kernel (dedup layout: the owner workgroup of an expert's slots writes rows_per rows of each of
    its %mcount slots %lv[m]) -> <name>_qe with launch args (..., %y, %yq, %qcnt)."""
    name = re.search(r'kernel\.def export\("([^"]+)"\) @', text).group(1)
    assert re.match(r"g_moe_gu_\w+_q8_k\d+_r\d+$", name), f"q8_epi.moe_gu_qe: {name}"
    R = int(re.search(r"  %rows_per = index\.constant (\d+) : index\n", text).group(1))
    assert 32 % R == 0, (name, R)
    dedup = "%mcount = " in text
    assert "%row_base = " in text and (not dedup or "view<16xi32>" in text), f"{name}: unknown layout"
    assert dedup or "func.call @g_store_row(%y, %tokens, %n, %a, %out_row, " in text, f"{name}: one slot %a per workgroup expected"
    text, new = _rename(text, name)
    sig = "%w: buffer, %w2: buffer, %y: buffer) {"
    assert text.count(sig) == 1, name
    text = text.replace(sig, "%w: buffer, %w2: buffer, %y: buffer, %yq: buffer, %qcnt: buffer) {", 1)
    assert text.endswith(TAIL), name
    sel = """  %qe_lm = index.cmp ult, %workitem, %mcount : index
  %qe_wm = index.min %workitem, %c15_qe : index
  %qe_mi = index.assume %qe_wm [range(%qe_wm, 0, 15)] : index
  %qe_am32 = view.load %lv[%qe_mi] : view<16xi32> -> i32
  %qe_amc = index.cast %qe_am32 : i32 to index
  %qe_am = index.assume %qe_amc [range(%qe_amc, 0, 65535)] : index
  %qe_row = scf.select %qe_lm, %qe_am, %qe_c0 : index
  %qe_live = scalar.andi %qe_lm, %qe_lm : i1
""".replace("%c15_qe", "%qe_c15")
    sel = "  %qe_c15 = index.constant 15 : index\n" + sel
    if not dedup:   # one slot per workgroup: lane 0 counts for row %a
        sel = "  %qe_live = index.cmp eq, %workitem, %qe_c0 : index\n  %qe_row = index.add %a, %qe_c0 : index\n"
    return new, text[:-len(TAIL)] + _epilogue("%tokens", "%y", sel, 32 // R) + TAIL


ZERO = """
// decode.act_q8.epilogue: zero the last-arriver counters of a command program (q8_epi.py)
kernel.def export("g_qe_zero") @g_qe_zero(%n: index) {
  %c1 = index.constant 1 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %np = index.add %n, %c255 : index
  %wgs = index.div %np, %c256 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%n_arg: index, %a: buffer, %b: buffer) {
  %n = index.assume %n_arg [range(%n_arg, 1, 16777216)] : index
  %zero = index.constant 0 : offset
  %c256 = index.constant 256 : index
  %wg = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %b0 = index.mul %wg, %c256 : index
  %i = index.add %b0, %lane : index
  %ok = index.cmp ult, %i, %n : index
  scf.if %ok {
    %ib = index.assume %i [lt(%i, %n)] : index
    %z = scalar.constant 0 : i32
    %av = buffer.view %a[%zero] : buffer -> view<[%n]xi32>
    %bv = buffer.view %b[%zero] : buffer -> view<[%n]xi32>
    view.store %z, %av[%ib] : i32, view<[%n]xi32>
    view.store %z, %bv[%ib] : i32, view<[%n]xi32>
  }
  kernel.return
}
"""

_MV = re.compile(r"kernel\.launch @(?P<k>g_mv_\w+_swiglu(?:_t\d+)?_q8_r\d+)\[%nFS, %t\]\(%nFS, %t, %zero_i32, (?P<a>%\w+, %\w+, %\w+), %f\) : "
                 r"\[index, index\]\(index, index, i32, buffer, (?P<ty>[^)]*), buffer\)")
_QF = re.compile(r"(?m)^[ ]*kernel\.launch @g_quant_q8\[%t, %nFS\]\(%t, %nFS, %f, %f16q\) : [^\n]*\n")
_GU = re.compile(r"(?m)^(?P<ind>[ ]*)kernel\.launch @(?P<k>g_moe_gu_\w+_q8_k\d+_r\d+)\[%nFE, %ta\]\(%nFE, %ta, (?P<a>[^)]*), %act\) : "
                 r"\[index, index\]\((?P<ty>[^)]*)\)\n[ ]*kernel\.launch @g_quant_q8\[%ta, %nFE\]\(%ta, %nFE, %act, %actq\) : [^\n]*\n")
_CMD = re.compile(r"(?m)^command\.def public @\w+\(\)[^\n]*\{\n")
_T = re.compile(r"(?m)^  %t = config\.get @llm\.tokens : index\n")


def enabled():
    import os
    return os.environ.get("ACT_Q8_EPI", "0") == "1"


def shexp_enabled():
    """decode.act_q8.epilogue_shexp: the shared-expert swiglu matvecs too (measured slower on gfx1151: the fence + counter tail
    adds 7.8 us to a 9 us kernel, more than the g_quant_q8 launch it removes)."""
    import os
    return os.environ.get("ACT_Q8_EPI_SHEXP", "0") == "1"


def _kernel_text(text, name):
    a = text.index(f'kernel.def export("{name}") @{name}(')
    b = text.index("\n}\n", text.index("} launch(", a)) + 3
    return text[a:b]


def rewrite(text):
    """The whole model.loom text (kernels + command programs): fuse_program over the programs, then the _qe kernels and
    g_qe_zero before the first command program. Counters: 64 rows (matvec epochs are under 64 tokens) x the widest
    (rows per token x groups) of the two producer kinds."""
    first = text.index("command.def ")
    first = text.rfind("\n", 0, first) + 1
    def const(nm, dflt):
        m = re.search(r"(?m)^  %" + nm + r" = index\.constant (\d+) : index\n", text[first:])
        return int(m.group(1)) if m else dflt
    slots = 64 * max(const("nFS", 32), const("cKU", 1) * const("nFE", 32)) // 32
    prog, used = fuse_program(text[first:], slots)
    if not used:
        return text, []
    ks = [ZERO]
    for name in sorted(used):
        src = _kernel_text(text, name)
        ks.append("\n" + (moe_gu_qe(src) if name.startswith("g_moe_gu_") else mv_qe(src))[1])
    return text[:first] + "".join(ks) + "\n" + prog, sorted(used)


def fuse_program(program, slots):
    """Rewrite every command program that launches a converted producer: the _qe launches (+ %f16q / %actq and the counter
    buffer), no g_quant_q8 of %f / %act, the counters allocated after `%t` and zeroed once. slots: counters per kind (an upper
    bound on rows x groups of any matvec-epoch launch). Returns (program, set of converted kernel names)."""
    used = set()
    starts = [m.start() for m in _CMD.finditer(program)] + [len(program)]
    out = [program[:starts[0]]]
    for a, b in zip(starts, starts[1:]):
        body = program[a:b]
        nq = len(_QF.findall(body))
        nmv = len(_MV.findall(body))
        def mv_rep(m):
            used.add(m.group("k"))
            return (f"kernel.launch @{m.group('k')}_qe[%nFS, %t](%nFS, %t, %zero_i32, {m.group('a')}, %f, %f16q, %qe_cf) : "
                    f"[index, index](index, index, i32, buffer, {m.group('ty')}, buffer, buffer, buffer)")
        def gu_rep(m):
            used.add(m.group("k"))
            return (f"{m.group('ind')}kernel.launch @{m.group('k')}_qe[%nFE, %ta](%nFE, %ta, {m.group('a')}, %act, %actq, %qe_ca) : "
                    f"[index, index]({m.group('ty')}, buffer, buffer)\n")
        if nq and shexp_enabled():
            assert nmv and "@g_silu_mul" not in body, "decode.act_q8.epilogue: a g_quant_q8 of %f without an int8 swiglu matvec producer"
            body = _MV.sub(mv_rep, body)
            body = _QF.sub("", body)
        body, ngu = _GU.subn(gu_rep, body)
        assert "%act, %actq) : " not in body.replace("%act, %actq, %qe_ca)", ""), "decode.act_q8.epilogue: an unconverted g_quant_q8 of %act"
        if nq or ngu:
            t = _T.search(body)
            assert t, "decode.act_q8.epilogue: a command program without %t"
            body = (body[:t.end()] + f"  %qe_n = index.constant {slots} : index\n  %qe_bytes = index.constant {4 * slots} : offset\n"
                    "  %qe_cf = buffer.alloca<global> align(256) %qe_bytes : buffer\n  %qe_ca = buffer.alloca<global> align(256) %qe_bytes : buffer\n"
                    "  kernel.launch @g_qe_zero[%qe_n](%qe_n, %qe_cf, %qe_ca) : [index](index, buffer, buffer)\n" + body[t.end():])
        out.append(body)
    return "".join(out), used

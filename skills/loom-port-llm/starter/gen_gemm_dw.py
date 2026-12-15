"""Direct-weight small-M WMMA GEMM for gfx12 (choice decode.gemm.dw): the 64-row k-quant kernel of 17-63-token verify / concurrent decode
epochs, rebuilt so that a wave owns all 64 rows.

The 64-row kernel of gen_gemm.gemm() stages the dequantized weights in LDS and gives each wave 16 rows x 32 columns, so every weight
fragment is read from LDS by four waves and the MMA chain of a wave is short (2 MMAs per 3 fragment reads). At 64 rows that kernel
runs at ~70 TFLOP/s against 120 for the 256-row tile (device/rdna4/prefill.md): the MMA unit waits for LDS and barriers.

Here a wave holds a 64 x (32 | 2 x 16) tile: per 32-value K step each lane dequantizes 16 consecutive weights of its row (the same
dequant16 snippets as the staged kernel: every k-quant format works) straight into two rhs fragments, loads four 16-row activation
slices from global (L1/L2: waves of a workgroup walk the same K range) as lhs fragments and issues 4 x 2 x 2 = 16 MMAs. No weight
staging, no LDS fragment reads, no barrier in the loop. The contraction order inside an MMA is arbitrary as long as lhs and rhs agree:
lane half h supplies K values 16h + [0, 8) in fragment 0 and 16h + [8, 16) in fragment 1 of the step.
KS waves of a workgroup split K (parallelism for N = 4096); their partial tiles are summed through LDS.
The next step's global loads (activation slices, weight header / payload) are carried through the loop (software prefetch).
Same launch signature and results (f16 dequant, f32 accumulation: K reordered inside a fragment only) as gen_gemm.gemm()."""
import os
import re

import gen_gemm as G


def enabled():
    return os.environ.get("GEMM_DW", "0").strip().lower() not in ("", "0", "false", "no", "off")


def shape():
    """(waves along N, waves along K) of a workgroup: GEMM_DW_NW / GEMM_DW_KS."""
    return int(os.environ.get("GEMM_DW_NW", "2")), int(os.environ.get("GEMM_DW_KS", "2"))


def supported(fmt):
    return fmt in ("q4_k", "q5_k", "q6_k")


def gemm_dw(fmt, mode, NW=None, KS=None):
    """The gfx12 kernel text `g_gemm_<fmt>_<mode>_rdna4` (target(@rdna4)) replacing the staged 64-row twin."""
    if NW is None or KS is None:
        NW, KS = shape()
    f = G.FMT[fmt]
    sw = mode == "swiglu"
    J = 2   # weight sources per step: store = two 16-row tiles of one weight, swiglu = gate and up
    WC = 16 if sw else 32   # output columns per wave
    TW = WC * NW            # output columns per workgroup
    NT = 32 * NW * KS
    MT = 4                  # 16-row activation tiles
    name = f"{G.PREFIX}_gemm_{fmt}_{mode}_rdna4"
    wargs = "%w: buffer, %w2: buffer" if sw else "%w: buffer"
    kmin = 256 * KS
    srcs = []               # per source: (buffer, row origin name)
    for j in range(J):
        srcs.append(("w2" if (sw and j == 1) else "w", f"%wro{j}"))

    def src_text(j, out):
        buf, ro = srcs[j]
        return G.dequant16(fmt, buf, None, out).replace("%w_row_origin", ro)

    carried = []            # (name in loop, type, init name, next name)
    pre, nxt, cur = [], [], []
    for j in range(J):
        sl_p, _, ld = G._pf_split(src_text(j, f"pp{j}"), f"pp{j}")
        sl_n, _, _ = G._pf_split(src_text(j, f"pn{j}"), f"pn{j}")
        _, cu, _ = G._pf_split(src_text(j, f"deq{j}"), f"deq{j}")
        pre += [l.replace("%w_col", "%w_col_pre") for l in sl_p]
        nxt += [l.replace("%w_col", "%w_col_n") for l in sl_n]
        cur.append(cu)
        for n, t in ld:
            carried.append((n.replace(f"%pp{j}_", f"%deq{j}_"), t, n, n.replace(f"%pp{j}_", f"%pn{j}_")))
    for mt in range(MT):
        carried.append((f"%xh{mt}", "vector<16xf16>", f"%xpre{mt}", f"%xnxt{mt}"))
    accs = [f"%acc{mt}_{j}" for mt in range(MT) for j in range(J)]
    V8 = "vector<8xf32>"
    L = []
    A = L.append
    A(f'''kernel.def target(@rdna4) export("{name}") @{name}(%rows: index, %n: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %ctw = index.constant {TW} : index
  %cnt = index.constant {NT} : index
  %row_tiles = index.div %rows, %c64 : index
  %out_tiles = index.div %n, %ctw : index
  kernel.launch.config workgroups(%out_tiles, %row_tiles, %c1) workgroup_size(%cnt, %c1, %c1) : index
}} launch(%rows_arg: index, %k_arg: index, %n_arg: index, %x: buffer, %scales: buffer, {wargs}, %y: buffer) {{
  %rows = index.assume %rows_arg [range(%rows_arg, 64, 8192), multiple_of(%rows_arg, 64)] : index
  %k = index.assume %k_arg [range(%k_arg, {kmin}, 65536), multiple_of(%k_arg, {kmin})] : index
  %n = index.assume %n_arg [range(%n_arg, {TW}, 262144), multiple_of(%n_arg, {TW})] : index
  %origin = index.constant 0 : offset
  %two = index.constant 2 : offset
  %sixteen = index.constant 16 : offset
  %block_bytes = index.constant {f["block_bytes"]} : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %ctw = index.constant {TW} : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c256 = index.constant 256 : index
  %cks = index.constant {KS} : index
  %cwc = index.constant {WC} : index
  %nibble_mask = vector.splati 252645135 : vector<4xi32>
  %row_tile_count = index.div %rows, %c64 : index
  %out_tile_count = index.div %n, %ctw : index
  %row_group_id = kernel.workgroup.id<y> : index
  %out_group_id = kernel.workgroup.id<x> : index
  %row_group = index.assume %row_group_id [lt(%row_group_id, %row_tile_count)] : index
  %out_group = index.assume %out_group_id [lt(%out_group_id, %out_tile_count)] : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {NT - 1})] : index
  %subgroup = kernel.subgroup.id : index
  %sg = index.assume %subgroup [range(%subgroup, 0, {NW * KS - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %lane_row = index.rem %lane, %c16 : index
  %lane_half = index.div %lane, %c16 : index
  %wn = index.rem %sg, %c{NW} : index
  %ks = index.div %sg, %c{NW} : index
  %row_origin = index.mul %row_group, %c64 : index
  %out_origin = index.mul %out_group, %ctw : index
  %wave_out = index.mul %wn, %cwc : index
  %blocks = index.div %k, %c{f["block_values"]} : index
  %row_bytes = index.scale %blocks, %block_bytes : index, offset -> offset
  %x_view = buffer.view %x[%origin] : buffer -> view<[%rows]x[%k]xf16>
  %s_view = buffer.view %scales[%origin] : buffer -> view<[%rows]x2xf32>
  %k_lim = index.sub %k, %c16 : index
  %k_per = index.div %k, %cks : index
  %steps = index.div %k_per, %c32 : index
  %steps_last = index.sub %steps, %c1 : index
  %ks_k0 = index.mul %ks, %k_per : index
  %half_k = index.mul %lane_half, %c16 : index
  %kbase = index.add %ks_k0, %half_k : index
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>''')
    # weight rows of this lane: source j (store: tile j of the wave's 32 columns; swiglu: the same row of gate and up)
    for j in range(J):
        A(f'''  %wr{j}_a = index.add %out_origin, %wave_out : index
  %wr{j}_b = index.add %wr{j}_a, %lane_row : index''' + (f'''
  %wr{j}_c = index.constant {16 * j} : index
  %wr{j}_d = index.add %wr{j}_b, %wr{j}_c : index''' if not sw and j else ""))
        wr = f"%wr{j}_d" if (not sw and j) else f"%wr{j}_b"
        A(f'''  %wr{j} = index.assume {wr} [lt({wr}, %n)] : index
  %wro{j} = index.scale %wr{j}, %row_bytes : index, offset -> offset''')
    for mt in range(MT):
        A(f'''  %xr{mt}_a = index.constant {16 * mt} : index
  %xr{mt}_b = index.add %row_origin, %xr{mt}_a : index
  %xr{mt}_c = index.add %xr{mt}_b, %lane_row : index
  %xr{mt} = index.assume %xr{mt}_c [lt(%xr{mt}_c, %rows)] : index''')
    # tile skip: every row of the 64-row tile is padding (scale 0)
    A(f'''  %skip_tid0 = kernel.workitem.id<x> : index
  %skip_tid = index.assume %skip_tid0 [range(%skip_tid0, 0, 511)] : index
  %skip_in = index.cmp ult, %skip_tid, %c64 : index
  %skip_row = index.add %row_origin, %skip_tid : index
  %skip_rc = scf.select %skip_in, %skip_row, %row_origin : index
  %tile_row = index.assume %skip_rc [lt(%skip_rc, %rows)] : index
  %tile_scale = view.load %s_view[%tile_row, %c0] : view<[%rows]x2xf32> -> f32
  %tile_abs = scalar.absf %tile_scale : f32
  %tile_any = kernel.workgroup.reduce<maxnumf> %tile_abs : f32
  %no_scale = scalar.constant 0.0 : f32
  %tile_live = scalar.cmpf one, %tile_any, %no_scale : f32
  scf.if %tile_live {{''')
    # first step's loads
    A("  %w_col_pre0 = index.assume %kbase [lt(%kbase, %k_lim)] : index\n  %w_col_pre = index.add %w_col_pre0, %c0 : index")
    for mt in range(MT):
        A(f"  %xpre{mt} = vector.load %x_view[%xr{mt}, %w_col_pre0] : view<[%rows]x[%k]xf16> -> vector<16xf16>")
    A("\n".join(pre))
    carry_args = ", ".join(f"{c} = {p} : {t}" for c, t, p, _ in carried)
    carry_types = ", ".join(t for _, t, _, _ in carried)
    acc_args = ", ".join(f"{a} = %init : {V8}" for a in accs)
    acc_types = ", ".join(V8 for _ in accs)
    raws = ", ".join(a + "_raw" for a in accs)
    drops = ", ".join(f"%cdrop{i}" for i in range(len(carried)))
    A(f'''  {raws}, {drops} = scf.for %step = [%c0 to %steps step %c1]({acc_args}, {carry_args}) -> ({acc_types}, {carry_types}) {{
    %step_p1 = index.add %step, %c1 : index
    %step_n0 = index.min %step_p1, %steps_last : index
    %step_n = index.assume %step_n0 [lt(%step_n0, %steps)] : index
    %kn_a = index.mul %step_n, %c32 : index
    %kn_b = index.add %kn_a, %kbase : index
    %w_col_n = index.assume %kn_b [lt(%kn_b, %k_lim)] : index''')
    for mt in range(MT):
        A(f"    %xnxt{mt} = vector.load %x_view[%xr{mt}, %w_col_n] : view<[%rows]x[%k]xf16> -> vector<16xf16>")
    A("\n".join(nxt))
    A("    %kc_a = index.mul %step, %c32 : index\n    %w_col = index.add %kc_a, %kbase : index")
    for j in range(J):
        A("\n".join(cur[j]))
    # fragments and MMAs
    for j in range(J):
        for c in range(2):
            A(f"    %b8_{j}{c} = vector.slice %deq{j}[{8 * c}] : vector<16xf16> -> vector<8xf16>\n"
              f"    %rhs{j}{c} = vector.fragment<rhs> %b8_{j}{c} shape [%c16, %c16] : vector<8xf16>")
    new = {}
    for mt in range(MT):
        for c in range(2):
            A(f"    %a8_{mt}{c} = vector.slice %xh{mt}[{8 * c}] : vector<16xf16> -> vector<8xf16>\n"
              f"    %lhs{mt}{c} = vector.fragment<lhs> %a8_{mt}{c} shape [%c16, %c16] : vector<8xf16>")
    cur_acc = {(mt, j): f"%acc{mt}_{j}" for mt in range(MT) for j in range(J)}
    for c in range(2):
        for mt in range(MT):
            for j in range(J):
                nm = f"%m{mt}_{j}_{c}"
                A(f"    {nm} = vector.mma %lhs{mt}{c}, %rhs{j}{c}, {cur_acc[(mt, j)]} : vector<8xf16>, vector<8xf16>, vector<8xf32>")
                cur_acc[(mt, j)] = nm
    yields = ", ".join(cur_acc[(mt, j)] for mt in range(MT) for j in range(J)) + ", " + ", ".join(n for _, _, _, n in carried)
    A(f"    scf.yield {yields} : {acc_types}, {carry_types}\n  }}")
    # K-slice reduction through LDS, row scale, epilogue
    res = {(mt, j): f"%acc{mt}_{j}_raw" for mt in range(MT) for j in range(J)}
    if KS > 1:
        red_bytes = (KS - 1) * NW * MT * J * 32 * 8 * 4
        A(f'''  %red_bytes = index.constant {red_bytes} : offset
  %red = buffer.alloca<workgroup> align(16) %red_bytes : buffer
  %red_view = buffer.view %red[%origin] : buffer -> view<{KS - 1}x{NW}x{MT * J}x32x8xf32>
  %ks_pos = index.cmp ne, %ks, %c0 : index
  scf.if %ks_pos {{
    %ks_m1 = index.sub %ks, %c1 : index
    %ks_s = index.assume %ks_m1 [range(%ks_m1, 0, {KS - 2})] : index
    %wn_s = index.assume %wn [range(%wn, 0, {NW - 1})] : index''')
        for i, (mt, j) in enumerate((mt, j) for mt in range(MT) for j in range(J)):
            A(f"    %ri{i} = index.constant {i} : index\n    vector.store {res[(mt, j)]}, %red_view[%ks_s, %wn_s, %ri{i}, %lane, %c0] : vector<8xf32>, view<{KS - 1}x{NW}x{MT * J}x32x8xf32>")
        A("  }")
    A('''  %inv_bytes = index.constant 4096 : offset
  %inv_tile = buffer.alloca<workgroup> align(16) %inv_bytes : buffer
  %inv_view = buffer.view %inv_tile[%origin] : buffer -> view<64x16xf32>
  %writer = index.cmp ult, %workitem, %c64 : index
  scf.if %writer {
    %inv_row_value = index.add %row_origin, %workitem : index
    %inv_row = index.assume %inv_row_value [lt(%inv_row_value, %rows)] : index
    %inverse = view.load %s_view[%inv_row, %c1] : view<[%rows]x2xf32> -> f32
    %inverse16 = vector.splat %inverse : vector<16xf32>
    %bw = index.assume %workitem [range(%workitem, 0, 63)] : index
    vector.store %inverse16, %inv_view[%bw, %c0] : vector<16xf32>, view<64x16xf32>
  }
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %ks_zero = index.cmp eq, %ks, %c0 : index
  scf.if %ks_zero {''')
    A(f'''  %y_layout = encoding.layout.strided [%n, %c1] : encoding<layout>
  %tile_first = index.madd %row_origin, %n, %out_origin : index
  %four = index.constant 4 : offset
  %tile_offset = index.scale %tile_first, %four : index, offset -> offset
  %y_view = buffer.view %y[%tile_offset] : buffer -> view<64x{TW}xf32, %y_layout>
  %wn_b = index.assume %wn [range(%wn, 0, {NW - 1})] : index''')
    for mt in range(MT):
        A(f"    %inv{mt}_r = index.constant {16 * mt} : index\n    %inv{mt} = vector.fragment.load<result> %inv_view[%inv{mt}_r, %c0] shape [%c16, %c16] : view<64x16xf32> -> vector<8xf32>")
    for mt in range(MT):
        for j in range(J):
            v = res[(mt, j)]
            for s in range(KS - 1):
                A(f"    %rd{mt}_{j}_{s} = vector.load %red_view[%rs{s}, %wn_b, %rj{mt}_{j}, %lane, %c0] : view<{KS - 1}x{NW}x{MT * J}x32x8xf32> -> vector<8xf32>")
                A(f"    %sm{mt}_{j}_{s} = vector.addf {v}, %rd{mt}_{j}_{s} : vector<8xf32>")
                v = f"%sm{mt}_{j}_{s}"
            A(f"    %sc{mt}_{j} = vector.mulf {v}, %inv{mt} : vector<8xf32>")
    for mt in range(MT):
        A(f"    %yr{mt} = index.constant {16 * mt} : index")
        if sw:
            A(f'''    %wcol_a{mt} = index.mul %wn_b, %c16 : index
    %sg{mt} = vector.siluf<afn> %sc{mt}_0 : vector<8xf32>
    %act{mt} = vector.mulf %sg{mt}, %sc{mt}_1 : vector<8xf32>
    vector.fragment.store<result> %act{mt}, %y_view[%yr{mt}, %wcol_a{mt}] shape [%c16, %c16] : vector<8xf32>, view<64x{TW}xf32, %y_layout>''')
        else:
            A(f'''    %wcol_a{mt} = index.mul %wn_b, %c32 : index
    %wcol_b{mt} = index.add %wcol_a{mt}, %c16 : index
    vector.fragment.store<result> %sc{mt}_0, %y_view[%yr{mt}, %wcol_a{mt}] shape [%c16, %c16] : vector<8xf32>, view<64x{TW}xf32, %y_layout>
    vector.fragment.store<result> %sc{mt}_1, %y_view[%yr{mt}, %wcol_b{mt}] shape [%c16, %c16] : vector<8xf32>, view<64x{TW}xf32, %y_layout>''')
    A("  }\n  }\n  kernel.return\n}\n")
    text = "\n".join(L)
    # constants referenced by index (reduction slice / accumulator slot)
    consts = "".join(f"  %rs{s} = index.constant {s} : index\n" for s in range(KS - 1))
    consts += "".join(f"  %rj{mt}_{j} = index.constant {mt * J + j} : index\n" for mt in range(MT) for j in range(J))
    return text.replace("  %row_tile_count = index.div %rows, %c64 : index\n", consts + "  %row_tile_count = index.div %rows, %c64 : index\n", 1)

"""RDNA4 (gfx12) prefill GEMMs of Q4_K weights on int8 WMMA (v_wmma_i32_16x16x16_iu8, twice the f16 rate).

LOSSY against the exact Q4_K product, with bounded rounding on both operands:
  activations  int8 per (row, KB values): x = sx * qx, |error| <= sx / 2, sx = max|x| / 127 of the block (llama.cpp's own Q8_1 path: the same with KB = 32);
  weights      w = d ls q - dmin lm requantized to int8 per (column, KB values): |error| <= sw / 2 (+ 3 % of sw from the 8.8 fixed-point multiplier),
               sw = max over the block's 32-value groups of max(15 d ls - dmin lm, dmin lm) / 127.
int32 accumulation over KB values, then one f32 flush (convert, column scale, row scale). KB = 256 (a Q4_K superblock) or 128.

quant_kernel(): f16 row-scaled activations + scales -> codes and block scales. gemm(): the GEMM, 256 x 128 tiles (swiglu 256 x 64 of each weight),
16 waves of 32 rows x 64 columns, K step 256, weights decoded once per tile into LDS, activation fragments straight from global memory."""
import re


def quant_kernel(prefix="g", kb=256):
    """x16 [rows, k] f16 with row factor scales[row, 1] -> xq: codes [rows, k] i8, then at byte rows * k the block scales [rows, k / kb] f32 (the row factor folded in). 8 lanes per 256 values
    (each its 32), 256-thread workgroups of 32 superblocks."""
    name = f"{prefix}_quant_i8_{kb}"
    dists = [1, 2, 4] if kb == 256 else [1, 2]
    sh = "".join(f"""  %s{d}, %u{d} = kernel.subgroup.shuffle<xor> {'%am' if d == 1 else f'%r{d // 2}'}, %d{d}, %w32 : f32, i32, i32
  %r{d} = scalar.maxnumf {'%am' if d == 1 else f'%r{d // 2}'}, %s{d} : f32
""" for d in dists)
    lanes = kb // 32
    return f"""kernel.def target(@rdna4) export("{name}") @{name}(%rows: index, %width: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c31 = index.constant 31 : index
  %c32 = index.constant 32 : index
  %sbs = index.div %width, %c256 : index
  %sbt = index.mul %sbs, %rows : index
  %sbp = index.add %sbt, %c31 : index
  %wgs = index.div %sbp, %c32 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%rows_arg: index, %width_arg: index, %x: buffer, %scales: buffer, %xq: buffer) {{
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index
  %width = index.assume %width_arg [range(%width_arg, 256, 262144), multiple_of(%width_arg, 256)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c32 = index.constant 32 : index
  %c256 = index.constant 256 : index
  %clanes = index.constant {lanes} : index
  %d1 = scalar.constant 1 : i32
  %d2 = scalar.constant 2 : i32
  %d4 = scalar.constant 4 : i32
  %w32 = scalar.constant 32 : i32
  %zf = scalar.constant 0.0 : f32
  %tiny = scalar.constant 1.0e-30 : f32
  %c127 = scalar.constant 127.0 : f32
  %r127 = scalar.constant 0.007874015748031496 : f32
  %sbs = index.div %width, %c256 : index
  %sbt = index.mul %sbs, %rows : index
  %gt = index.mul %sbt, %c8 : index
  %wg = kernel.workgroup.id<x> : index
  %t0 = kernel.workitem.id<x> : index
  %tid = index.assume %t0 [range(%t0, 0, 255)] : index
  %b0 = index.mul %wg, %c256 : index
  %b1 = index.add %b0, %tid : index
  %ok = index.cmp ult, %b1, %gt : index
  %b2 = scf.select %ok, %b1, %c0 : index
  %b = index.assume %b2 [lt(%b2, %gt)] : index
  %gpr = index.mul %sbs, %c8 : index
  %row0 = index.div %b, %gpr : index
  %row = index.assume %row0 [lt(%row0, %rows)] : index
  %xv = buffer.view %x[%zero] : buffer -> view<[%gt]x32xf16>
  %sv = buffer.view %scales[%zero] : buffer -> view<[%rows]x2xf32>
  %qv = buffer.view %xq[%zero] : buffer -> view<[%gt]x8xi32>
  %sxn = index.div %gt, %clanes : index
  %kb1 = index.constant 1 : offset
  %cells = index.mul %rows, %width : index
  %sx_off = index.scale %cells, %kb1 : index, offset -> offset
  %sxv = buffer.view %xq[%sx_off] : buffer -> view<[%sxn]xf32>
  %h = vector.load %xv[%b, %c0] : view<[%gt]x32xf16> -> vector<32xf16>
  %f = vector.extf %h : vector<32xf16> to vector<32xf32>
  %a = vector.absf %f : vector<32xf32>
  %am = vector.reduce<maxnumf> %a, %zf : vector<32xf32>, f32
{sh}  %mx = scalar.maxnumf %r{dists[-1]}, %tiny : f32
  %inv = scalar.divf %c127, %mx : f32
  %invv = vector.splat %inv : vector<32xf32>
  %sc = vector.mulf %f, %invv : vector<32xf32>
  %rd = vector.roundf %sc : vector<32xf32>
  %q = vector.fptosi %rd : vector<32xf32> to vector<32xi8>
  %qw = vector.bitcast %q : vector<32xi8> to vector<8xi32>
  %rs = view.load %sv[%row, %c1] : view<[%rows]x2xf32> -> f32
  %s0 = scalar.mulf %mx, %r127 : f32
  %s = scalar.mulf %s0, %rs : f32
  scf.if %ok {{
    vector.store %qw, %qv[%b, %c0] : vector<8xi32>, view<[%gt]x8xi32>
    %lo = index.rem %b, %clanes : index
    %first = index.cmp eq, %lo, %c0 : index
    scf.if %first {{
      %si0 = index.div %b, %clanes : index
      %si = index.assume %si0 [lt(%si0, %sxn)] : index
      view.store %s, %sxv[%si] : f32, view<[%sxn]xf32>
    }}
  }}
  kernel.return
}}
"""


def gemm(mode, prefix="g", kb=256, rf=2, cf=None, pad=16, meta="@g_k_metadata", lv=1, late=True, abl=""):
    """y[row, n] = sum_k x[row, k] w[n, k] of int8 codes. launch(rows, k, n, xq, scales, w[, w2], y) as the f16 twin; scales only for the padding-tile skip.
    lv: lane-vector operand loads (one 16-byte load per lane covers two K substeps; both operands take K in the same permuted order, exact in integers);
    2: the next pair's loads are issued before this pair's WMMAs; 3: only its activation loads.
    late: the next step's weight loads are issued after this step's WMMAs (fewer live registers) instead of before them. abl: ablations (timing only): nodec (raw nibbles stored, no decode), nobar."""
    two = mode == "swiglu"
    TN = 64 if two else 128               # output columns per tile and weight
    NW = 2 if two else 1
    TW = 128                              # weight rows staged
    CF = cf or (2 if two else 4)          # 16-column fragments per wave and weight
    RF = rf
    WC = TN // (16 * CF)
    WR = 256 // (16 * RF)
    NT = WC * WR * 32
    assert NT == 512 and kb in (128, 256)
    NB = 256 // kb                        # flushes per K step
    PX = 256 + pad
    name = f"{prefix}_gemm_q4_k_{mode}_m256_i8k{kb}_rdna4"
    ws = ["w", "w2"][:NW]
    accs = [f"{wi}r{r}c{c}" for wi in range(NW) for r in range(RF) for c in range(CF)]
    L = []
    A = L.append
    A(f'''kernel.def target(@rdna4) export("{name}") @{name}(%rows: index, %n: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cnt = index.constant {NT} : index
  %tn = index.constant {TN} : index
  %row_tiles = index.div %rows, %c256 : index
  %out_tiles = index.div %n, %tn : index
  kernel.launch.config workgroups(%row_tiles, %out_tiles, %c1) workgroup_size(%cnt, %c1, %c1) : index
}} launch(%rows_arg: index, %k_arg: index, %n_arg: index, %xq: buffer, %scales: buffer, {", ".join(f"%{w}: buffer" for w in ws)}, %y: buffer) {{
  %rows = index.assume %rows_arg [range(%rows_arg, 256, 8192), multiple_of(%rows_arg, 256)] : index
  %k = index.assume %k_arg [range(%k_arg, 256, 65536), multiple_of(%k_arg, 256)] : index
  %n = index.assume %n_arg [range(%n_arg, {TN}, 262144), multiple_of(%n_arg, {TN})] : index
  %origin = index.constant 0 : offset
  %four = index.constant 4 : offset
  %two = index.constant 2 : offset
  %sixteen = index.constant 16 : offset
  %sb_bytes = index.constant 144 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c64 = index.constant 64 : index
  %c256 = index.constant 256 : index
  %tn = index.constant {TN} : index
  %cnb = index.constant {NB} : index
  %row_tile_count = index.div %rows, %c256 : index
  %out_tile_count = index.div %n, %tn : index
  %row_group_id = kernel.workgroup.id<x> : index
  %out_group_id = kernel.workgroup.id<y> : index
  %row_group = index.assume %row_group_id [lt(%row_group_id, %row_tile_count)] : index
  %out_group = index.assume %out_group_id [lt(%out_group_id, %out_tile_count)] : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {NT - 1})] : index
  %subgroup = kernel.subgroup.id : index
  %sg = index.assume %subgroup [range(%subgroup, 0, {NT // 32 - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %lane_col = index.rem %lane, %c16 : index
  %lane_half = index.div %lane, %c16 : index
  %lane_row = index.mul %lane_half, %c8 : index
  %cwc = index.constant {WC} : index
  %cwr = index.constant {16 * RF} : index
  %wave_row_group = index.div %sg, %cwc : index
  %wave_col_group = index.rem %sg, %cwc : index
  %wave_row_value = index.mul %wave_row_group, %cwr : index
  %wave_row = index.assume %wave_row_value [range(%wave_row_value, 0, {256 - 16 * RF})] : index
  %wave_cols = index.constant {16 * CF} : index
  %wave_col_value = index.mul %wave_col_group, %wave_cols : index
  %wave_col = index.assume %wave_col_value [range(%wave_col_value, 0, {TN - 16 * CF})] : index
  %row_origin = index.mul %row_group, %c256 : index
  %out_origin = index.mul %out_group, %tn : index
  %blocks = index.div %k, %c256 : index
  %blocks_m1 = index.sub %blocks, %c1 : index
  %row_bytes = index.scale %blocks, %sb_bytes : index, offset -> offset
  %s_view = buffer.view %scales[%origin] : buffer -> view<[%rows]x2xf32>
  %nsx = index.mul %blocks, %cnb : index
  %cells = index.mul %rows, %k : index
  %sx_off = index.scale %cells, %one_off : index, offset -> offset
  %sx_view = buffer.view %xq[%sx_off] : buffer -> view<[%rows]x[%nsx]xf32>
  %w_bytes = index.constant {TW * PX} : offset
  %w_stage = buffer.alloca<workgroup> align(16) %w_bytes : buffer
  %w_stage_st = buffer.view %w_stage[%origin] : buffer -> view<{TW}x{PX // 4}xi32>
  %sr_bytes = index.constant {NB * 1024} : offset
  %sr_stage = buffer.alloca<workgroup> align(16) %sr_bytes : buffer
  %sr = buffer.view %sr_stage[%origin] : buffer -> view<{NB * 256}xf32>
  %sc_bytes = index.constant {NB * TW * 4} : offset
  %sc_stage = buffer.alloca<workgroup> align(16) %sc_bytes : buffer
  %sc = buffer.view %sc_stage[%origin] : buffer -> view<{NB * TW}xf32>
  %schema = encoding.define #encoding.operand<element_format=i8, payload_elements=8, payload_registers=2> : encoding<schema>
  %a_layout = encoding.layout.dense : encoding<layout>
  %b_layout = encoding.layout.strided [1, {PX}] : encoding<layout>
  %a_storage = encoding.define #encoding.storage {{layout = %a_layout : encoding<layout>, schema = %schema : encoding<schema>}} : encoding<storage>
  %b_storage = encoding.define #encoding.storage {{layout = %b_layout : encoding<layout>, schema = %schema : encoding<schema>}} : encoding<storage>
  %x_g8 = buffer.view %xq[%origin] : buffer -> view<[%rows]x[%k]xi8, %a_storage>
  %w_f8 = buffer.view %w_stage[%origin] : buffer -> view<{PX}x{TW}xi8, %b_storage>
  %c15 = index.constant 15 : index
  %rows_m15 = index.sub %rows, %c15 : index''')
    for r in range(RF):
        A(f"""  %wrc{r} = index.constant {16 * r} : index
  %wave_row{r} = index.add %wave_row, %wrc{r} : index
  %xrow{r}_v = index.add %row_origin, %wave_row{r} : index
  %xrow{r} = index.assume %xrow{r}_v [lt(%xrow{r}_v, %rows_m15)] : index
  %srr{r} = index.add %wave_row{r}, %lane_row : index""")
    for wi in range(NW):
        for c in range(CF):
            A(f"""  %wcc{wi}{c} = index.constant {wi * TN + 16 * c} : index
  %wcol{wi}{c} = index.add %wave_col, %wcc{wi}{c} : index
  %scc{wi}{c} = index.add %wcol{wi}{c}, %lane_col : index""")
    for kk in range(16):
        A(f"  %fk{kk} = index.constant {16 * kk} : index")
    if lv:
        A(f"  %w_stage_b = buffer.view %w_stage[%origin] : buffer -> view<{TW}x{PX}xi8>\n  %lv_h16 = index.mul %lane_half, %c16 : index")
        for r in range(RF):
            A(f"""  %lv_xr{r}_v = index.add %xrow{r}, %lane_col : index
  %lv_xr{r} = index.assume %lv_xr{r}_v [lt(%lv_xr{r}_v, %rows)] : index
  %lv_xm{r} = index.mul %lv_xr{r}, %k : index
  %lv_xi{r} = index.add %lv_xm{r}, %lv_h16 : index
  %lv_xo{r} = index.scale %lv_xi{r}, %one_off : index, offset -> offset""")
        for p in range(8):
            A(f"  %lv_bk{p} = index.add %lv_h16, %fk{2 * p} : index")
    # staging: thread t decodes page t % 4 (64 weights) of weight row t / 4; thread t < 256 also stages the scale of activation row t
    A(f"""  %x_item = index.rem %workitem, %c256 : index
  %x_row_value = index.add %row_origin, %x_item : index
  %x_row = index.assume %x_row_value [lt(%x_row_value, %rows)] : index
  %stage_row = index.div %workitem, %c4 : index
  %page = index.rem %workitem, %c4 : index
  %stage_col = index.mul %page, %c16 : index""")
    if two:
        A(f"""  %half_tw = index.constant {TN} : index
  %w_is_up = index.cmp uge, %stage_row, %half_tw : index
  %w_local_up = index.sub %stage_row, %half_tw : index
  %w_local = scf.select %w_is_up, %w_local_up, %stage_row : index
  %w_out_row_value = index.add %out_origin, %w_local : index
  %wsel = scf.select %w_is_up, %w2, %w : buffer""")
    else:
        A("  %w_out_row_value = index.add %out_origin, %stage_row : index")
    A(f"""  %w_out_row = index.assume %w_out_row_value [lt(%w_out_row_value, %n)] : index
  %w_row_origin = index.scale %w_out_row, %row_bytes : index, offset -> offset
  %page32 = index.mul %page, %c32 : index
  %page_off0 = index.scale %page32, %one_off : index, offset -> offset
  %page_off = index.add %page_off0, %sixteen : offset
  %grp0_v = index.mul %page, %c2 : index
  %grp0 = index.assume %grp0_v [range(%grp0_v, 0, 6)] : index
  %grp1_v = index.add %grp0, %c1 : index
  %grp1 = index.assume %grp1_v [range(%grp1_v, 0, 7)] : index
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %zero8i = vector.splati 0 : vector<8xi32>
  %iinit = vector.fragment<init> %zero8i shape [%c16, %c16] : vector<8xi32>
  %f15 = scalar.constant 15.0 : f32
  %f127_256 = scalar.constant 32512.0 : f32
  %r127 = scalar.constant 0.007874015748031496 : f32
  %tiny = scalar.constant 1.0e-30 : f32
  %i128 = scalar.constant 128 : i32
  %d1 = scalar.constant 1 : i32
  %d2 = scalar.constant 2 : i32
  %w32 = scalar.constant 32 : i32
  %nib = vector.splati 983055 : vector<8xi32>
  %sh4 = vector.splati 4 : vector<8xi32>
  %sh8 = vector.splati 8 : vector<8xi32>
  %sh12 = vector.splati 12 : vector<8xi32>
  %pick_i = vector.splati 117638401 : vector<1xi32>
  %pick = vector.bitcast %pick_i : vector<1xi32> to vector<4xi8>""")
    wsrc = "%wsel" if two else "%w"

    def loads(s, step):
        t = f"""    %bo{s}_a = index.scale {step}, %sb_bytes : index, offset -> offset
    %bo{s} = index.add %w_row_origin, %bo{s}_a : offset
    %hv{s} = buffer.view {wsrc}[%bo{s}] : buffer -> view<4xi32>
    %hdr{s} = vector.load %hv{s}[0] : view<4xi32> -> vector<4xi32>
    %po{s} = index.add %bo{s}, %page_off : offset
    %pv{s} = buffer.view {wsrc}[%po{s}] : buffer -> view<8xi32>
    %pk{s} = vector.load %pv{s}[0] : view<8xi32> -> vector<8xi32>
    %sxi{s} = index.mul {step}, %cnb : index
"""
        for b in range(NB):
            t += f"""    %sxc{b}{s} = index.constant {b} : index
    %sxj{b}{s}_v = index.add %sxi{s}, %sxc{b}{s} : index
    %sxj{b}{s} = index.assume %sxj{b}{s}_v [lt(%sxj{b}{s}_v, %nsx)] : index
    %sxl{b}{s} = view.load %sx_view[%x_row, %sxj{b}{s}] : view<[%rows]x[%nsx]xf32> -> f32
"""
        return t.rstrip("\n")
    A(loads("p", "%c0"))
    car = [("%c_hdr", "%hdr{}", "vector<4xi32>"), ("%c_pk", "%pk{}", "vector<8xi32>")] + [(f"%c_sx{b}", f"%sxl{b}{{}}", "f32") for b in range(NB)]
    tys = ["vector<8xf32>"] * len(accs) + [c[2] for c in car]
    A("  " + ", ".join([f"%o{a}" for a in accs] + [f"%unused_{i}" for i in range(len(car))]) + " = scf.for %step = [%c0 to %blocks step %c1](" +
      ", ".join([f"%i{a} = %zero8 : vector<8xf32>" for a in accs] + [f"{n} = {v.format('p')} : {t}" for n, v, t in car]) + ") -> (" + ", ".join(tys) + ") {")
    # ---- stage
    A(f"""    %sc0, %mn0 = func.call {meta}(%c_hdr, %grp0) : (vector<4xi32>, index) -> (f32, f32)
    %sc1, %mn1 = func.call {meta}(%c_hdr, %grp1) : (vector<4xi32>, index) -> (f32, f32)""")
    for j in range(2):
        A(f"""    %nmn{j} = scalar.negf %mn{j} : f32
    %hi{j} = scalar.fmaf %sc{j}, %f15, %nmn{j} : f32
    %ha{j} = scalar.absf %hi{j} : f32
    %la{j} = scalar.absf %mn{j} : f32
    %bm{j} = scalar.maxnumf %ha{j}, %la{j} : f32""")
    A("""    %bm = scalar.maxnumf %bm0, %bm1 : f32
    %bs1, %bu1 = kernel.subgroup.shuffle<xor> %bm, %d1, %w32 : f32, i32, i32
    %br1 = scalar.maxnumf %bm, %bs1 : f32""")
    if NB == 1:
        A("    %bs2, %bu2 = kernel.subgroup.shuffle<xor> %br1, %d2, %w32 : f32, i32, i32\n    %br2 = scalar.maxnumf %br1, %bs2 : f32")
    A(f"""    %bmax = scalar.maxnumf %br{2 if NB == 1 else 1}, %tiny : f32
    %colsc = scalar.mulf %bmax, %r127 : f32
    %fx = scalar.divf %f127_256, %bmax : f32""")
    for j in range(2):
        A(f"""    %mf{j}_a = scalar.mulf %sc{j}, %fx : f32
    %mf{j} = scalar.roundevenf %mf{j}_a : f32
    %mi{j} = scalar.fptosi %mf{j} : f32 to i32
    %bf{j}_a = scalar.mulf %nmn{j}, %fx : f32
    %bf{j} = scalar.roundevenf %bf{j}_a : f32
    %bi{j}_a = scalar.fptosi %bf{j} : f32 to i32
    %bi{j} = scalar.addi %bi{j}_a, %i128 : i32
    %mh{j} = scalar.trunci %mi{j} : i32 to i16
    %bh{j} = scalar.trunci %bi{j} : i32 to i16
    %M{j} = vector.splat %mh{j} : vector<16xi16>
    %B{j} = vector.splat %bh{j} : vector<16xi16>""")
    A("""    %e0 = vector.andi %c_pk, %nib : vector<8xi32>
    %o0_s = vector.shrui %c_pk, %sh8 : vector<8xi32>
    %o0 = vector.andi %o0_s, %nib : vector<8xi32>
    %e1_s = vector.shrui %c_pk, %sh4 : vector<8xi32>
    %e1 = vector.andi %e1_s, %nib : vector<8xi32>
    %o1_s = vector.shrui %c_pk, %sh12 : vector<8xi32>
    %o1 = vector.andi %o1_s, %nib : vector<8xi32>""")
    for j in range(2):
        for p in "eo":
            A(f"    %{p}h{j} = vector.bitcast %{p}{j} : vector<8xi32> to vector<16xi16>\n    %{p}m{j} = vector.muli %{p}h{j}, %M{j} : vector<16xi16>\n    %{p}s{j} = vector.addi %{p}m{j}, %B{j} : vector<16xi16>\n    %{p}r{j} = vector.bitcast %{p}s{j} : vector<16xi16> to vector<8xi32>")
        for i in range(8):
            A(f"""    %ew{j}{i} = vector.slice %er{j}[{i}] : vector<8xi32> -> vector<1xi32>
    %ow{j}{i} = vector.slice %or{j}[{i}] : vector<8xi32> -> vector<1xi32>
    %tb{j}{i}_i = vector.concat<0> %ew{j}{i}, %ow{j}{i} : vector<1xi32>, vector<1xi32> -> vector<2xi32>
    %tb{j}{i} = vector.bitcast %tb{j}{i}_i : vector<2xi32> to vector<8xi8>
    %cb{j}{i} = vector.table.lookup %tb{j}{i}[%pick] : vector<8xi8>, vector<4xi8> -> vector<4xi8>
    %cw{j}{i} = vector.bitcast %cb{j}{i} : vector<4xi8> to vector<1xi32>""")
        for h in range(2):
            A(f"    %st{j}{h} = vector.concat<0> " + ", ".join(f"%cw{j}{4 * h + i}" for i in range(4)) + " : " + ", ".join(["vector<1xi32>"] * 4) + " -> vector<4xi32>")
            A(f"    %stc{j}{h}_c = index.constant {8 * j + 4 * h} : index\n    %stc{j}{h} = index.add %stage_col, %stc{j}{h}_c : index")
            A(f"    vector.store %st{j}{h}, %w_stage_st[%stage_row, %stc{j}{h}] : vector<4xi32>, view<{TW}x{PX // 4}xi32>")
    if NB == 1:
        A(f"    view.store %colsc, %sc[%stage_row] : f32, view<{TW}xf32>")
    else:
        A(f"    %pgh = index.div %page, %c2 : index\n    %ctw = index.constant {TW} : index\n    %sci = index.madd %pgh, %ctw, %stage_row : index\n    view.store %colsc, %sc[%sci] : f32, view<{NB * TW}xf32>")
    for b in range(NB):
        A(f"    %sri{b}_c = index.constant {256 * b} : index\n    %sri{b} = index.add %x_item, %sri{b}_c : index\n    view.store %c_sx{b}, %sr[%sri{b}] : f32, view<{NB * 256}xf32>")
    A("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    A("    %k_next_raw = index.add %step, %c1 : index\n    %k_next = index.min %k_next_raw, %blocks_m1 : index")
    if not late:
        A(loads("n", "%k_next"))
    A("    %kbase = index.mul %step, %c256 : index")
    tot = {a: f"%i{a}" for a in accs}
    for b in range(NB):
        cur = {a: "%iinit" for a in accs}
        def mmas(kk):
            for wi in range(NW):
                for c in range(CF):
                    for r in range(RF):
                        a = f"{wi}r{r}c{c}"
                        A(f"    %m{a}_{kk} = vector.mma %l{r}_{kk}, %rf{wi}{c}_{kk}, {cur[a]} : vector<2xi32>, vector<2xi32>, vector<8xi32>")
                        cur[a] = f"%m{a}_{kk}"
        if lv:
            def pair(p, sides="lhs rhs"):
                if p == 0:
                    A("    %lv_kb = index.scale %kbase, %one_off : index, offset -> offset")
                    for r in range(RF):
                        A(f"    %lv_xp{r} = index.add %lv_xo{r}, %lv_kb : offset\n    %lv_xv{r} = buffer.view %xq[%lv_xp{r}] : buffer -> view<256xi8>")
                ops = [(f"%lv_a{r}_{p}", f"%lv_xv{r}[%fk{2 * p}] : view<256xi8>", "lhs", f"%l{r}_{{}}") for r in range(RF)]
                ops += [(f"%lv_b{wi}{c}_{p}", f"%w_stage_b[%scc{wi}{c}, %lv_bk{p}] : view<{TW}x{PX}xi8>", "rhs", f"%rf{wi}{c}_{{}}") for wi in range(NW) for c in range(CF)]
                for nm, src, side, dst in ops:
                    if side not in sides:
                        continue
                    A(f"    {nm} = vector.load {src} -> vector<16xi8>\n    {nm}w = vector.bitcast {nm} : vector<16xi8> to vector<4xi32>")
                    for q in range(2):
                        A(f"    {nm}s{q} = vector.slice {nm}w[{2 * q}] : vector<4xi32> -> vector<2xi32>\n    {dst.format(2 * p + q)} = vector.fragment<{side}> {nm}s{q} shape [%c16, %c16] using {{schema = %schema : encoding<schema>}} : vector<2xi32>")
            P = range(8 // NB * b, 8 // NB * (b + 1))
            for p in P:
                if lv == 1 or p == 0:
                    pair(p)
                if lv == 3 and p:
                    pair(p, "rhs")
                if lv in (2, 3) and p + 1 < 8:
                    pair(p + 1, "lhs rhs" if lv == 2 else "lhs")
                mmas(2 * p)
                mmas(2 * p + 1)
        for kk in range(16 // NB * b, 16 // NB * (b + 1)) if not lv else ():
            A(f"    %kg{kk} = index.add %kbase, %fk{kk} : index")
            for r in range(RF):
                A(f"    %l{r}_{kk} = vector.fragment.load<lhs> %x_g8[%xrow{r}, %kg{kk}] shape [%c16, %c16] : view<[%rows]x[%k]xi8, %a_storage> -> vector<2xi32>")
            for wi in range(NW):
                for c in range(CF):
                    A(f"    %rf{wi}{c}_{kk} = vector.fragment.load<rhs> %w_f8[%fk{kk}, %wcol{wi}{c}] shape [%c16, %c16] : view<{PX}x{TW}xi8, %b_storage> -> vector<2xi32>")
            mmas(kk)
        if late and b == NB - 1:
            A(loads("n", "%k_next"))
        for r in range(RF):
            A(f"    %sao{b}{r}_c = index.constant {256 * b} : index\n    %sao{b}{r} = index.add %srr{r}, %sao{b}{r}_c : index\n    %sa{b}{r} = vector.load %sr[%sao{b}{r}] : view<{NB * 256}xf32> -> vector<8xf32>")
        for wi in range(NW):
            for c in range(CF):
                A(f"""    %swo{b}{wi}{c}_c = index.constant {TW * b} : index
    %swo{b}{wi}{c} = index.add %scc{wi}{c}, %swo{b}{wi}{c}_c : index
    %sws{b}{wi}{c} = view.load %sc[%swo{b}{wi}{c}] : view<{NB * TW}xf32> -> f32
    %sw{b}{wi}{c} = vector.splat %sws{b}{wi}{c} : vector<8xf32>""")
                for r in range(RF):
                    a = f"{wi}r{r}c{c}"
                    A(f"""    %fc{b}{a} = vector.sitofp {cur[a]} : vector<8xi32> to vector<8xf32>
    %fp{b}{a} = vector.mulf %fc{b}{a}, %sw{b}{wi}{c} : vector<8xf32>
    %ft{b}{a} = vector.fmaf %fp{b}{a}, %sa{b}{r}, {tot[a]} : vector<8xf32>""")
                    tot[a] = f"%ft{b}{a}"
    A("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    A("    scf.yield " + ", ".join([tot[a] for a in accs] + [v.format("n") for _, v, _ in car]) + " : " + ", ".join(tys) + "\n  }")
    A(f"""  %y_layout = encoding.layout.strided [%n, %c1] : encoding<layout>
  %tile_first = index.madd %row_origin, %n, %out_origin : index
  %tile_offset = index.scale %tile_first, %four : index, offset -> offset
  %y_view = buffer.view %y[%tile_offset] : buffer -> view<256x{TN}xf32, %y_layout>""")
    for r in range(RF):
        for c in range(CF):
            if two:
                A(f"  %sg{r}{c} = vector.siluf<afn> %o0r{r}c{c} : vector<8xf32>\n  %v{r}{c} = vector.mulf %sg{r}{c}, %o1r{r}c{c} : vector<8xf32>")
            else:
                A(f"  %v{r}{c} = vector.addf %o0r{r}c{c}, %zero8 : vector<8xf32>")
            A(f"  vector.fragment.store<result> %v{r}{c}, %y_view[%wave_row{r}, %wcol0{c}] shape [%c16, %c16] : vector<8xf32>, view<256x{TN}xf32, %y_layout>")
    A("  kernel.return\n}\n")
    if "nobar" in abl:
        L = [x.replace("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)", "") for x in L]
    if "nodec" in abl:
        L = [re.sub(r"vector\.store %st(\d)(\d), ", r"vector.store %rawh\2, ", x) for x in L]
        i = next(i for i, x in enumerate(L) if x.startswith("    %e0 = vector.andi"))
        L[i] = "    %rawh0 = vector.slice %c_pk[0] : vector<8xi32> -> vector<4xi32>\n    %rawh1 = vector.slice %c_pk[4] : vector<8xi32> -> vector<4xi32>\n" + L[i]
    return "\n".join(L).replace("  %four = index.constant 4 : offset\n", "  %four = index.constant 4 : offset\n  %one_off = index.constant 1 : offset\n", 1)


# ======================================================================================================================
# Program pass
# ======================================================================================================================
_PROV = re.compile(r"^template\.def<@(\w+)> target\(@rdna4\) @\w+\(([^\n]*)\) \{\n(  kernel\.launch @g_gemm_q4_k_(store|swiglu)_m256(_cat\d|_f16o)?_rdna4\[([^\]]*)\]\(([^)]*)\) : [^\n]*)\n  template\.return\n\}\n", re.M)


def parse_spec(spec):
    """'swiglu:128,store_m256:256' ... -> {form: kb}; forms: swiglu, down (the FFN output), o (the attention output), qg / kv
    (the projections of the attention input: a launch with a weight of 2 MB or more / only smaller ones; prefill.gemm.catn 4 puts k and v into the qg launch, 2 keeps them apart)"""
    out = {}
    for p in filter(None, (s.strip() for s in spec.split(","))):
        f, _, kb = p.partition(":")
        assert f in ("swiglu", "down", "qg", "kv", "o"), p
        out[f] = int(kb or 256)
    return out


def apply(text, spec, skip):
    """The program text after dual_target: the gfx12 providers of the whole-256-row-epoch Q4_K GEMMs named in spec launch the quantizer and the
    int8 GEMM. The codes go to @llm_advance's f32 FFN buffer %f, which no gfx12 GEMM epoch reads or writes once the swiglu output is f16
    (GEMM_F16O=swiglu is required). skip: gen_gemm's padding-tile wrapper (GEMM_SKIP_PADDING)."""
    import gen_gemm as G
    import gen_gemm_rdna4 as R
    forms = parse_spec(spec)
    kernels, n = {}, 0

    def add(mode, kb, variant):
        """the quantizer and the GEMM kernel of this form; returns their names"""
        nm = f"g_gemm_q4_k_{mode}_m256" + (f"_i8k{kb}_f16o" if variant == "_f16o" else f"{variant}_i8k{kb}") + "_rdna4"
        if nm not in kernels:
            t = skip(gemm(mode, kb=kb))
            if variant == "_f16o":
                t = R.f16out(t)
            elif variant:
                t = G.catn(t, int(variant[4:]))
            assert f'export("{nm}") @{nm}(' in t, nm
            kernels[nm] = t
            kernels.setdefault(f"g_quant_i8_{kb}", quant_kernel(kb=kb))
        return nm, f"g_quant_i8_{kb}"
    # the operand a store group is first applied to names its form; a group is eligible when every program that applies it has the f32 FFN buffer %f
    form_of, no_f = {}, set()
    for prog in re.split(r"(?m)^(?=command\.def |template\.def|func\.def )", text):
        has_f = re.search(r"^\s*%f = buffer\.alloca<global>", prog, re.M) is not None
        for m in re.finditer(r"template\.apply<@(\w+)>\((?:[^,()]*, ){5}(%\w+), ", prog):
            form_of.setdefault(m.group(1), {"%f16": "down", "%h16": "wide", "%o16": "o"}.get(m.group(2)))
            if not has_f:
                no_f.add(m.group(1))
    out, pos = [], 0
    scratch = set()
    for m in _PROV.finditer(text):
        grp, sig, _, mode, var, grid, args = m.groups()
        var = var or ""
        a = [x.strip() for x in args.split(",")]
        if mode == "swiglu":
            if "swiglu" not in forms or var != "_f16o":
                continue
            kb, xq = forms["swiglu"], "%p7"      # the group's f32 output argument: unused by the f16-output launch
        else:
            form = form_of.get(grp)
            if form == "wide":
                form = "qg" if max(int(b) for b in re.findall(r"view<(\d+)xi8>", sig)) >= 2 << 20 else "kv"
            if form not in forms or grp in no_f:
                continue
            kb, xq = forms[form], "%i8s"
            scratch.add(grp)
        k, q = add(mode, kb, var)
        x, s = a[3], a[4]
        body = (f"  kernel.launch @{q}[{a[0]}, {a[1]}]({a[0]}, {a[1]}, {x}, {s}, {xq}) : [index, index](index, index, buffer, buffer, buffer)\n" +
                m.group(3).replace(f"@g_gemm_q4_k_{mode}_m256{var}_rdna4[", f"@{k}[", 1).replace(f"({args})", "(" + ", ".join(a[:3] + [xq] + a[4:]) + ")", 1) + "\n  template.return\n}\n")
        out += [text[pos:m.start()], m.group(0)[:m.group(0).index(" {\n") + 3], body]
        pos = m.end()
        n += 1
    text = "".join(out) + text[pos:]
    for g in scratch:   # the store groups get the scratch buffer as a last argument
        text = re.sub(rf"^(template\.decl @{g}\([^\n]*)\)$", r"\1, %i8s: buffer)", text, flags=re.M)
        text = re.sub(rf"^(template\.def<@{g}> [^\n]*)\) \{{$", r"\1, %i8s: buffer) {", text, flags=re.M)
        text = re.sub(rf"^(\s*template\.apply<@{g}>\([^()]*)\) : \(([^\n]*)\)$", r"\1, %f) : (\2, buffer)", text, flags=re.M)
    if not n:
        raise SystemExit(f"gen_gemm_i8: no group matched {spec}")
    first = re.search(r"^template\.decl ", text, re.M).start()
    return text[:first] + "".join(t.rstrip("\n") + "\n\n" for t in kernels.values()) + text[first:], n


# ======================================================================================================================
# numpy reference of the same int8 arithmetic (kernel tests, kbench)
# ======================================================================================================================
def ref_weights(raw, kb):
    """Q4_K bytes [n, K / 256 * 144] -> (int8 codes [n, K], column scales [n, K / kb]) as the kernel computes them"""
    import numpy as np
    n = raw.shape[0]
    b = np.ascontiguousarray(raw).view(np.uint8).reshape(n, -1, 144); sb = b.shape[1]; g = kb // 32
    h = b[..., 0:4].copy().view(np.float16).astype(np.float32); s = b[..., 4:16].reshape(n, sb, 3, 4)
    ls = np.concatenate([s[:, :, 0] & 63, (s[:, :, 2] & 15) | ((s[:, :, 0] >> 2) & 48)], -1).astype(np.float32) * h[..., :1]
    mn = np.concatenate([s[:, :, 1] & 63, (s[:, :, 2] >> 4) | ((s[:, :, 1] >> 2) & 48)], -1).astype(np.float32) * h[..., 1:]
    c = b[..., 16:].reshape(n, sb, 4, 32)
    q = np.stack([c & 15, c >> 4], 3).reshape(n, sb, 8, 32).astype(np.int32)
    bd = np.maximum(np.abs(ls * 15 - mn), np.abs(mn)).reshape(n, -1, g).max(-1).clip(1e-30)
    fx = np.repeat(np.float32(32512.0) / bd, g, 1).reshape(ls.shape)
    m, o = np.rint(ls * fx).astype(np.int32), np.rint(-mn * fx).astype(np.int32) + 128
    return ((m[..., None] * q + o[..., None]) >> 8).reshape(n, -1), bd / 127


def ref_gemm(x16, inv, raw, kb):
    """y [rows, n] f64 of the quantizer + GEMM: x16 [rows, K] f16, inv [rows] (scales[:, 1]), raw Q4_K bytes [n, ...]"""
    import numpy as np
    rows, K = x16.shape
    y = x16.astype(np.float32).reshape(rows, -1, kb); mx = np.abs(y).max(-1, keepdims=True).clip(1e-30)
    t = y * (127 / mx); qx = (np.sign(t) * np.floor(np.abs(t) + 0.5)).reshape(rows, K); sx = mx[..., 0] / 127 * inv[:, None]
    qw, sw = ref_weights(raw, kb)
    out = np.zeros((rows, raw.shape[0]))
    for j in range(K // kb):
        a = slice(j * kb, (j + 1) * kb)
        out += (qx[:, a].astype(np.float64) @ qw[:, a].T.astype(np.float64)) * sx[:, j:j + 1] * sw[:, j][None]
    return out

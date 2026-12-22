"""RDNA4 (gfx12) f16 prefill GEMM of Q4_K weights, bit-exact with the m256 twin (gen_gemm_rdna4), other structure (choice prefill.gemm.r4_n).

256 x 128 output tiles (swiglu 256 x 64 of each weight) as the twin, but: K step 128 (each thread decodes whole 32-value groups: one header decode per
group instead of one per 16 values), activation fragments straight from global memory (no LDS stage: 35 KB per workgroup instead of 55), waves of
16 RF rows x 16 CF columns (default 32 x 64: 8 accumulators, half the registers), the next step's weight loads issued after this step's WMMAs.
The weights' f16 rounding and the order of K inside and between WMMAs are the twin's, so the results are bit-identical."""


def gemm(mode, prefix="g", rf=2, cf=None, pad=16, late=True, order="rc", xt=False, big=False, meta="@g_k_metadata"):
    """xt: the activations are in tile order (gen_gemm.xt_consumer): [256-row tile][64-column step][256 rows][64 columns].
    big: 512 x 64 tiles (swiglu 512 x 32), K step 256: a decoded weight serves twice the rows (rows a multiple of 512)."""
    two = mode == "swiglu"
    BM = 512 if big else 256
    TN, NW, TW, KS = (64 if two else 128), (2 if two else 1), 128, 128
    if big:
        TN, TW, KS = TN // 2, 64, 256
        assert not xt
    RF = rf
    CF = cf or (2 if two else 4)
    WC, WR = TN // (16 * CF), BM // (16 * RF)
    NT = WC * WR * 32
    H = NT // TW            # staging threads per weight row
    G = KS // 32 // H       # 32-value groups per thread and step
    assert H in (2, 4, 8) and G in (1, 2)
    CBM = 'c512' if big else 'c256'
    PX = (KS * 2 + pad) // 2   # f16 elements per LDS row
    name = f"{prefix}_gemm_q4_k_{mode}_m256_n_rdna4"
    ws = ["w", "w2"][:NW]
    accs = [f"{wi}r{r}c{c}" for wi in range(NW) for r in range(RF) for c in range(CF)]
    L = []
    A = L.append
    A(f'''kernel.def target(@rdna4) export("{name}") @{name}(%rows: index, %n: index) {{
  %c1 = index.constant 1 : index
  %{CBM} = index.constant {BM} : index
  %cnt = index.constant {NT} : index
  %tn = index.constant {TN} : index
  %row_tiles = index.div %rows, %{CBM} : index
  %out_tiles = index.div %n, %tn : index
  kernel.launch.config workgroups(%row_tiles, %out_tiles, %c1) workgroup_size(%cnt, %c1, %c1) : index
}} launch(%rows_arg: index, %k_arg: index, %n_arg: index, %x: buffer, %scales: buffer, {", ".join(f"%{w}: buffer" for w in ws)}, %y: buffer) {{
  %rows = index.assume %rows_arg [range(%rows_arg, {BM}, 8192), multiple_of(%rows_arg, {BM})] : index
  %k = index.assume %k_arg [range(%k_arg, 256, 65536), multiple_of(%k_arg, 256)] : index
  %n = index.assume %n_arg [range(%n_arg, {TN}, 262144), multiple_of(%n_arg, {TN})] : index
  %origin = index.constant 0 : offset
  %four = index.constant 4 : offset
  %one_off = index.constant 1 : offset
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
  %c128 = index.constant 128 : index
  %c256 = index.constant 256 : index
{'  %c512 = index.constant 512 : index' + chr(10) if big else ''}  %tn = index.constant {TN} : index
  %row_tile_count = index.div %rows, %{CBM} : index
  %out_tile_count = index.div %n, %tn : index
  %row_group_id = kernel.workgroup.id<x> : index
  %out_group_id = kernel.workgroup.id<y> : index
  %row_group = index.assume %row_group_id [lt(%row_group_id, %row_tile_count)] : index
  %out_group = index.assume %out_group_id [lt(%out_group_id, %out_tile_count)] : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {NT - 1})] : index
  %subgroup = kernel.subgroup.id : index
  %sg = index.assume %subgroup [range(%subgroup, 0, {NT // 32 - 1})] : index
  %cwc = index.constant {WC} : index
  %cwr = index.constant {16 * RF} : index
  %wave_row_group = index.div %sg, %cwc : index
  %wave_col_group = index.rem %sg, %cwc : index
  %wave_row_value = index.mul %wave_row_group, %cwr : index
  %wave_row = index.assume %wave_row_value [range(%wave_row_value, 0, {BM - 16 * RF})] : index
  %wave_cols = index.constant {16 * CF} : index
  %wave_col_value = index.mul %wave_col_group, %wave_cols : index
  %wave_col = index.assume %wave_col_value [range(%wave_col_value, 0, {TN - 16 * CF})] : index
  %row_origin = index.mul %row_group, %{CBM} : index
  %out_origin = index.mul %out_group, %tn : index
  %blocks = index.div %k, %c256 : index
  %row_bytes = index.scale %blocks, %sb_bytes : index, offset -> offset
  %s_view = buffer.view %scales[%origin] : buffer -> view<[%rows]x2xf32>
  %w_bytes = index.constant {TW * PX * 2} : offset
  %w_stage = buffer.alloca<workgroup> align(16) %w_bytes : buffer
  %w_stage_st = buffer.view %w_stage[%origin] : buffer -> view<{TW}x{PX}xf16>
  %w_tl = encoding.layout.strided [1, {PX}] : encoding<layout>
  %w_t = buffer.view %w_stage[%origin] : buffer -> view<{PX}x{TW}xf16, %w_tl>
  %x_view = buffer.view %x[%origin] : buffer -> view<[%rows]x[%k]xf16>
  %c15 = index.constant 15 : index
  %rows_m15 = index.sub %rows, %c15 : index''')
    if xt:
        A("""  %xt_b512 = index.constant 512 : offset
  %xt_elems = index.mul %row_group, %k : index
  %xt_origin = index.scale %xt_elems, %xt_b512 : index, offset -> offset
  %xt_half = index.constant 32768 : offset
  %xt_step = index.constant 65536 : offset""")
    for r in range(RF):
        A(f"""  %wrc{r} = index.constant {16 * r} : index
  %wave_row{r} = index.add %wave_row, %wrc{r} : index
  %xrow{r}_v = index.add %row_origin, %wave_row{r} : index
  %xrow{r} = index.assume %xrow{r}_v [lt(%xrow{r}_v, %rows_m15)] : index""")
    for wi in range(NW):
        for c in range(CF):
            A(f"  %wcc{wi}{c} = index.constant {wi * TN + 16 * c} : index\n  %wcol{wi}{c} = index.add %wave_col, %wcc{wi}{c} : index")
    for kk in range(KS // 16):
        A(f"  %fk{kk} = index.constant {16 * kk} : index")
    A(f"""  %inv_item = index.rem %workitem, %{CBM} : index
  %ch = index.constant {H} : index
  %cg32 = index.constant {32 * G} : index
  %cg = index.constant {G} : index
  %stage_row = index.div %workitem, %ch : index
  %part = index.rem %workitem, %ch : index
  %stage_col = index.mul %part, %cg32 : index
  %part_g = index.mul %part, %cg : index""")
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
  %cks = index.constant {KS} : index
  %w_row_origin = index.scale %w_out_row, %row_bytes : index, offset -> offset
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  %nibble_mask = vector.splati 252645135 : vector<8xi32>
  %steps = index.div %k, %cks : index
  %steps_m1 = index.sub %steps, %c1 : index""")
    wsrc = "%wsel" if two else "%w"

    def loads(s, step):
        """header and the 32-byte page(s) of this thread's groups at K step `step` (half a superblock: groups 4 (step % 2) + part_g ..)"""
        t = f"""    %sb{s} = index.div {step}, %{'c1' if big else 'c2'} : index
    %hf{s} = index.rem {step}, %{'c1' if big else 'c2'} : index
    %bo{s}_a = index.scale %sb{s}, %sb_bytes : index, offset -> offset
    %bo{s} = index.add %w_row_origin, %bo{s}_a : offset
    %hv{s} = buffer.view {wsrc}[%bo{s}] : buffer -> view<4xi32>
    %hdr{s} = vector.load %hv{s}[0] : view<4xi32> -> vector<4xi32>
    %gb{s}_a = index.mul %hf{s}, %c4 : index
    %gb{s} = index.add %gb{s}_a, %part_g : index
    %pg{s} = index.div %gb{s}, %c2 : index
    %pb{s} = index.mul %pg{s}, %c32 : index
    %pb{s}_o = index.scale %pb{s}, %one_off : index, offset -> offset
    %po{s}_a = index.add %bo{s}, %sixteen : offset
    %po{s} = index.add %po{s}_a, %pb{s}_o : offset
    %pv{s} = buffer.view {wsrc}[%po{s}] : buffer -> view<8xi32>
    %pk{s} = vector.load %pv{s}[0] : view<8xi32> -> vector<8xi32>"""
        return t
    A(loads("p", "%c0"))
    car = [("%c_hdr", "%hdr{}", "vector<4xi32>"), ("%c_pk", "%pk{}", "vector<8xi32>")]
    tys = ["vector<8xf32>"] * len(accs) + [c[2] for c in car]
    A("  " + ", ".join([f"%o{a}" for a in accs] + [f"%unused_{i}" for i in range(len(car))]) + " = scf.for %step = [%c0 to %steps step %c1](" +
      ", ".join([f"%i{a} = %init : vector<8xf32>" for a in accs] + [f"{n} = {v.format('p')} : {t}" for n, v, t in car]) + ") -> (" + ", ".join(tys) + ") {")
    A(f"    %hf = index.rem %step, %{'c1' if big else 'c2'} : index\n    %gb_a = index.mul %hf, %c4 : index\n    %gb = index.add %gb_a, %part_g : index")
    for g in range(G):
        A(f"""    %gi{g} = index.constant {g} : index
    %gr{g}_v = index.add %gb, %gi{g} : index
    %gr{g} = index.assume %gr{g}_v [range(%gr{g}_v, 0, 7)] : index
    %sc{g}, %mn{g} = func.call {meta}(%c_hdr, %gr{g}) : (vector<4xi32>, index) -> (f32, f32)
    %ni{g} = index.rem %gr{g}, %c2 : index
    %ns{g} = index.mul %ni{g}, %c4 : index
    %nw{g} = index.cast %ns{g} : index to i32
    %nv{g} = vector.splat %nw{g} : vector<8xi32>
    %sh{g} = vector.shrui %c_pk, %nv{g} : vector<8xi32>
    %ms{g} = vector.andi %sh{g}, %nibble_mask : vector<8xi32>
    %by{g} = vector.bitcast %ms{g} : vector<8xi32> to vector<32xi8>
    %cd{g} = vector.uitofp %by{g} : vector<32xi8> to vector<32xf16>
    %sch{g} = scalar.fptrunc %sc{g} : f32 to f16
    %nm{g} = scalar.negf %mn{g} : f32
    %nmh{g} = scalar.fptrunc %nm{g} : f32 to f16
    %scv{g} = vector.splat %sch{g} : vector<32xf16>
    %mnv{g} = vector.splat %nmh{g} : vector<32xf16>
    %dq{g} = vector.fmaf %cd{g}, %scv{g}, %mnv{g} : vector<32xf16>
    %dc{g}_c = index.constant {32 * g} : index
    %dc{g} = index.add %stage_col, %dc{g}_c : index
    vector.store %dq{g}, %w_stage_st[%stage_row, %dc{g}] : vector<32xf16>, view<{TW}x{PX}xf16>""")
    A("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    A("    %k_next_raw = index.add %step, %c1 : index\n    %k_next = index.min %k_next_raw, %steps_m1 : index")
    if not late:
        A(loads("n", "%k_next"))
    A("    %kbase = index.mul %step, %cks : index")
    cur = {a: f"%i{a}" for a in accs}
    if xt:
        A("""    %xt_so = index.scale %step, %xt_step : index, offset -> offset
    %xt_o0 = index.add %xt_origin, %xt_so : offset
    %xt_o1 = index.add %xt_o0, %xt_half : offset
    %xt_v0 = buffer.view %x[%xt_o0] : buffer -> view<256x64xf16>
    %xt_v1 = buffer.view %x[%xt_o1] : buffer -> view<256x64xf16>""")
    for kk in range(KS // 16):
        A(f"    %kg{kk} = index.add %kbase, %fk{kk} : index")
        for r in range(RF):
            A(f"    %l{r}_{kk} = vector.fragment.load<lhs> %xt_v{kk // 4}[%wave_row{r}, %fk{kk % 4}] shape [%c16, %c16] : view<256x64xf16> -> vector<8xf16>" if xt else
              f"    %l{r}_{kk} = vector.fragment.load<lhs> %x_view[%xrow{r}, %kg{kk}] shape [%c16, %c16] : view<[%rows]x[%k]xf16> -> vector<8xf16>")
        for wi in range(NW):
            for c in range(CF):
                A(f"    %rf{wi}{c}_{kk} = vector.fragment.load<rhs> %w_t[%fk{kk}, %wcol{wi}{c}] shape [%c16, %c16] : view<{PX}x{TW}xf16, %w_tl> -> vector<8xf16>")
        cols = [(wi, c) for wi in range(NW) for c in range(CF)]
        if order == "rc":        # one weight fragment against every row fragment, then the next
            seq = [(wi, c, r) for wi, c in cols for r in range(RF)]
        elif order == "snake":   # the same, the rows back and forth: consecutive WMMAs share an operand
            seq = [(wi, c, r) for i, (wi, c) in enumerate(cols) for r in (range(RF) if i % 2 == 0 else reversed(range(RF)))]
        else:                    # "cr": one row fragment against every weight fragment, back and forth
            seq = [(wi, c, r) for r in range(RF) for wi, c in (cols if r % 2 == 0 else cols[::-1])]
        for wi, c, r in seq:
            a = f"{wi}r{r}c{c}"
            A(f"    %m{a}_{kk} = vector.mma %l{r}_{kk}, %rf{wi}{c}_{kk}, {cur[a]} : vector<8xf16>, vector<8xf16>, vector<8xf32>")
            cur[a] = f"%m{a}_{kk}"
    if late:
        A(loads("n", "%k_next"))
    A("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    A("    scf.yield " + ", ".join([cur[a] for a in accs] + [v.format("n") for _, v, _ in car]) + " : " + ", ".join(tys) + "\n  }")
    A(f"""  %inv_view = buffer.view %w_stage[%origin] : buffer -> view<{BM}x16xf32>
  %inv_row_value = index.add %row_origin, %inv_item : index
  %inv_row = index.assume %inv_row_value [lt(%inv_row_value, %rows)] : index
  %inverse = view.load %s_view[%inv_row, %c1] : view<[%rows]x2xf32> -> f32
  %inverse16 = vector.splat %inverse : vector<16xf32>
  vector.store %inverse16, %inv_view[%inv_item, %c0] : vector<16xf32>, view<{BM}x16xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)""")
    for r in range(RF):
        A(f"  %inv{r} = vector.fragment.load<result> %inv_view[%wave_row{r}, %c0] shape [%c16, %c16] : view<{BM}x16xf32> -> vector<8xf32>")
    A(f"""  %y_layout = encoding.layout.strided [%n, %c1] : encoding<layout>
  %tile_first = index.madd %row_origin, %n, %out_origin : index
  %tile_offset = index.scale %tile_first, %four : index, offset -> offset
  %y_view = buffer.view %y[%tile_offset] : buffer -> view<{BM}x{TN}xf32, %y_layout>""")
    for r in range(RF):
        for c in range(CF):
            if two:
                A(f"""  %g{r}{c} = vector.mulf %o0r{r}c{c}, %inv{r} : vector<8xf32>
  %u{r}{c} = vector.mulf %o1r{r}c{c}, %inv{r} : vector<8xf32>
  %sg{r}{c} = vector.siluf<afn> %g{r}{c} : vector<8xf32>
  %v{r}{c} = vector.mulf %sg{r}{c}, %u{r}{c} : vector<8xf32>""")
            else:
                A(f"  %v{r}{c}_s = vector.mulf %o0r{r}c{c}, %inv{r} : vector<8xf32>\n  %v{r}{c} = vector.addf %v{r}{c}_s, %zero8 : vector<8xf32>")
            A(f"  vector.fragment.store<result> %v{r}{c}, %y_view[%wave_row{r}, %wcol0{c}] shape [%c16, %c16] : vector<8xf32>, view<{BM}x{TN}xf32, %y_layout>")
    A("  kernel.return\n}\n")
    return "\n".join(L)

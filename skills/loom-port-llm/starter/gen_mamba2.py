"""Mamba2 (SSD) kernels for hybrid models such as IBM Granite 4.0 Hybrid
(llama.cpp: src/models/granite-hybrid.cpp + mamba-base.cpp). gen_llm.py includes them when the
config has "mamba2_layers".

Per layer and token:
  zxBC = W_in[0:ZXBC] h   (ZXBC = d_inner + C, C = d_inner + 2*n_groups*d_state; exact multiple of 128)
  dt   = W_in[ZXBC:D_IN] h (n_heads rows, projected with offset matvec)
  xBC_conv = silu(conv1d(xBC, w_conv, b_conv))   (causal conv1d kernel K with rolling history [K-1, C])
  Split xBC_conv -> x[d_inner], B[n_groups, d_state], C[n_groups, d_state]
  Per head h in 0..n_heads-1, dim d in 0..head_dim-1 (hd = h*head_dim + d, group g = h // (n_heads // n_groups)):
      dt_pos = softplus(dt[h] + dt_bias[h])
      dA     = exp(dt_pos * ssm_a[h])
      S[hd, n] = S[hd, n] * dA + (x[hd] * dt_pos) * B[g, n]
      y_ssm    = sum_n S[hd, n] * C[g, n]
      y_gated  = (y_ssm + ssm_d[h] * x[hd]) * silu(z[hd])
  Grouped RMSNorm over y_gated (n_groups groups of d_inner // n_groups) * ssm_norm.weight -> o
  o -> ssm_out projection -> y.

Recurrent state lives in the runtime's recurrent slots (storage.loom): per Mamba2 layer,
SSM state S ([d_inner, d_state] f32) followed by conv history ([K-1, C] f32, oldest first),
padded to 256-byte alignment.
"""
import os
import re


def mamba2_geometry(cfg):
    m = cfg["mamba2"]
    D_INNER = m["d_inner"]
    NH = m["n_heads"]
    DH = m["head_dim"]
    DS = m["d_state"]
    NG = m["n_groups"]
    K = m["conv_kernel"]
    CONV_BIAS = bool(m.get("conv_bias", True))
    assert NH * DH == D_INNER and NH % NG == 0 and D_INNER % NG == 0
    C = D_INNER + 2 * NG * DS
    ZXBC = D_INNER + C
    D_IN = ZXBC + NH
    state_bytes = D_INNER * DS * 4
    history_bytes = (K - 1) * C * 4
    layer_bytes = (state_bytes + history_bytes + 255) // 256 * 256
    NL = len(cfg["mamba2_layers"])
    return dict(
        D_INNER=D_INNER, NH=NH, DH=DH, DS=DS, NG=NG, K=K, CONV_BIAS=CONV_BIAS,
        C=C, ZXBC=ZXBC, D_IN=D_IN, NL=NL,
        state_bytes=state_bytes, history_bytes=history_bytes,
        layer_bytes=layer_bytes, slot_bytes=layer_bytes * NL,
    )


M2_SLOT = r"""
// (reader, writer, fresh) for Mamba2 recurrent slot of `row` starting at `start`.
func.def inline @g_m2_slots(%origins: buffer, %row: index, %start32: i32, %layer_bytes: offset) -> (offset, offset, i1) {
  %record_stride = index.constant 40 : offset
  %bounded_row = index.assume %row [range(%row, 0, 2147483646)] : index
  %record_offset = index.scale %bounded_row, %record_stride : index, offset -> offset
  %records = buffer.view %origins[%record_offset] : buffer -> view<5xi64>
  %read64 = view.load %records[0] : view<5xi64> -> i64
  %write64 = view.load %records[1] : view<5xi64> -> i64
  %fork64 = view.load %records[3] : view<5xi64> -> i64
  %start64 = scalar.extui %start32 : i32 to i64
  %at_fork = scalar.cmpi eq, %start64, %fork64 : i64
  %reader64 = scf.select %at_fork, %read64, %write64 : i64
  %reader_bound = scalar.assume %reader64 [range(%reader64, 0, 9223372036854775807)] : i64
  %writer_bound = scalar.assume %write64 [range(%write64, 0, 9223372036854775807)] : i64
  %reader_base = index.cast %reader_bound : i64 to offset
  %writer_base = index.cast %writer_bound : i64 to offset
  %reader = index.add %reader_base, %layer_bytes : offset
  %writer = index.add %writer_base, %layer_bytes : offset
  %zero32 = scalar.constant 0 : i32
  %fresh = scalar.cmpi eq, %start32, %zero32 : i32
  func.return %reader, %writer, %fresh : offset, offset, i1
}

// Span `span` of the epoch: (active, length, start position, row, first input slot).
func.def inline @g_m2_span(%metadata: buffer, %spans: index, %span: index) -> (i1, index, i32, index, index) {
  %zero = index.constant 0 : offset
  %c16 = index.constant 16 : offset
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %active = index.cmp ult, %span, %count : index
  %bounded_span = index.assume %span [lt(%span, %spans)] : index
  %packets = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
  %length32 = view.load %packets[%bounded_span, 0] : view<[%spans]x9xi32> -> i32
  %start32 = view.load %packets[%bounded_span, 1] : view<[%spans]x9xi32> -> i32
  %row32 = view.load %packets[%bounded_span, 3] : view<[%spans]x9xi32> -> i32
  %first32 = view.load %packets[%bounded_span, 4] : view<[%spans]x9xi32> -> i32
  %length_bound = scalar.assume %length32 [range(%length32, 0, 8192)] : i32
  %row_bound = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
  %first_bound = scalar.assume %first32 [range(%first32, 0, 8191)] : i32
  %length = index.cast %length_bound : i32 to index
  %row = index.cast %row_bound : i32 to index
  %first = index.cast %first_bound : i32 to index
  %zero_index = index.constant 0 : index
  %nonempty = index.cmp ugt, %length, %zero_index : index
  %live = scalar.andi %active, %nonempty : i1
  func.return %live, %length, %start32, %row, %first : i1, index, i32, index, index
}
"""


def mamba2_kernels(cfg, eps, base_offset=0):
    M = mamba2_geometry(cfg)
    D_INNER, NH, DH, DS, NG, K = M["D_INNER"], M["NH"], M["DH"], M["DS"], M["NG"], M["K"]
    C, ZXBC, NL = M["C"], M["ZXBC"], M["NL"]
    SB, LB = M["state_bytes"], M["layer_bytes"]
    CONV_BIAS = M["CONV_BIAS"]
    assert DS % 32 == 0 and D_INNER % 8 == 0 and (D_INNER // NG) % 32 == 0
    R = DS // 32
    CB = (C + 255) // 256
    CU = int(os.environ.get("MAMBA2_CONV_UNROLL", "8"))
    T = [M2_SLOT]

    # ---- 1. Causal conv1d + optional bias + SiLU over xBC = zxbc[:, D_INNER : D_INNER + C]
    taps = []
    if CONV_BIAS:
        taps.append(f"      %bval = view.load %b_view[%ch] : view<{C}xf32> -> f32")
    for j in range(K):
        back = K - 1 - j
        init_acc = "%bval" if (j == 0 and CONV_BIAS) else ("%zero_f" if j == 0 else f"%acc{j - 1}")
        taps.append(f"""      %w{j} = view.load %w_view[%ch, {j}] : view<{C}x{K}xf32> -> f32
      %back{j} = index.constant {back} : index
      %has_rel{j} = index.cmp uge, %rel, %back{j} : index
      %has_token{j} = index.cmp uge, %token, %back{j} : index
      %has{j} = scalar.andi %has_rel{j}, %has_token{j} : i1
      %x{j} = scf.if %has{j} -> (f32) {{
        %src{j} = index.sub %token, %back{j} : index
        %bsrc{j} = index.assume %src{j} [lt(%src{j}, %tokens)] : index
        %cin{j}a = index.add %ch, %cD_INNER : index
        %cin{j} = index.assume %cin{j}a [range(%cin{j}a, {D_INNER}, {ZXBC - 1})] : index
        %v{j} = view.load %zxbc_view[%bsrc{j}, %cin{j}] : view<[%tokens]x{ZXBC}xf32> -> f32
        scf.yield %v{j} : f32
      }} else {{
        %h{j} = scf.if %fresh -> (f32) {{
          scf.yield %zero_f : f32
        }} else {{
          %hk{j}a = index.constant {K - 1 - back} : index
          %hk{j}b = index.add %hk{j}a, %rel : index
          %hk{j} = index.assume %hk{j}b [range(%hk{j}b, 0, {K - 2})] : index
          %hv{j} = view.load %hist_view[%hk{j}, %ch] : view<{K - 1}x{C}xf32> -> f32
          scf.yield %hv{j} : f32
        }}
        scf.yield %h{j} : f32
      }}
      %acc{j} = scalar.fmaf %w{j}, %x{j}, {init_acc} : f32""")
    tap_text = "\n".join(taps) + f"""
      %sig = scalar.logisticf<afn> %acc{K - 1} : f32
      %silu = scalar.mulf %acc{K - 1}, %sig : f32"""
    defined = set(re.findall(r"(%\w+) = ", tap_text))
    cu_parts, cu_stores = [], []
    for u in range(CU):
        body = re.sub(
            r"%\w+",
            lambda m: m.group(0) + f"_u{u}" if m.group(0) in defined or m.group(0) == "%ch" else m.group(0),
            tap_text,
        )
        body = "\n".join("  " + ln for ln in body.split("\n"))
        cu_parts.append(f"""      %cu{u}_k = index.constant {u} : index
      %cu{u}_o = index.mul %cu{u}_k, %cstride : index
      %cu{u}_c = index.add %c, %cu{u}_o : index
      %cu{u}_in = index.cmp ult, %cu{u}_c, %cC : index
      %val_u{u} = scf.if %cu{u}_in -> (f32) {{
        %ch_u{u} = index.assume %cu{u}_c [range(%cu{u}_c, 0, {C - 1})] : index
{body}
        scf.yield %silu_u{u} : f32
      }} else {{
        scf.yield %zero_f : f32
      }}""")
        cu_stores.append(f"""      scf.if %cu{u}_in {{
        %cs{u} = index.assume %cu{u}_c [range(%cu{u}_c, 0, {C - 1})] : index
        view.store %val_u{u}, %out_view[%token, %cs{u}] : f32, view<[%tokens]x{C}xf32>
      }}""")
    conv_unrolled = "\n".join(cu_parts + cu_stores)
    bias_param = ", %bias: buffer" if CONV_BIAS else ""
    bias_view = f"    %b_view = buffer.view %bias[%zero] : buffer -> view<{C}xf32>\n" if CONV_BIAS else ""
    base_add = f"    %m2_base = index.constant {base_offset} : offset\n    %layer_bytes = index.add %layer_bytes_raw, %m2_base : offset\n" if base_offset else ""
    lb_name = "%layer_bytes_raw" if base_offset else "%layer_bytes"

    T.append(f"""
// Mamba2 causal conv1d + bias + SiLU over zxbc[:, {D_INNER}:{ZXBC}].
kernel.def export("g_mamba2_conv") @g_mamba2_conv(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cblocks = index.constant {CB} : index
  %cmany = index.constant 64 : index
  %few = index.cmp ult, %tokens, %cmany : index
  %cbsel = scf.select %few, %cblocks, %c1 : index
  kernel.launch.config workgroups(%tokens, %cbsel, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %zxbc: buffer, %weight: buffer{bias_param}, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {NL - 1})] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %cC = index.constant {C} : index
  %cD_INNER = index.constant {D_INNER} : index
  %c256 = index.constant 256 : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %span32 = view.load %info_view[%token, 3] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  scf.if %live {{
    %span_bound = scalar.assume %span32 [range(%span32, 0, 8191)] : i32
    %span = index.cast %span_bound : i32 to index
    %active, %length, %start32, %row, %first = func.call @g_m2_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
    %layer_stride = index.constant {LB} : offset
    {lb_name} = index.scale %layer, %layer_stride : index, offset -> offset
{base_add}    %reader, %writer, %fresh = func.call @g_m2_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %history_skip = index.constant {SB} : offset
    %history_at = index.add %reader, %history_skip : offset
    %hist_view = buffer.view %arena[%history_at] : buffer -> view<{K - 1}x{C}xf32>
    %zxbc_view = buffer.view %zxbc[%zero] : buffer -> view<[%tokens]x{ZXBC}xf32>
    %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{C}xf32>
    %w_view = buffer.view %weight[%zero] : buffer -> view<{C}x{K}xf32>
{bias_view}    %rel_value = index.sub %token, %first : index
    %rel = index.assume %rel_value [range(%rel_value, 0, 8191)] : index
    %cblk_id = kernel.workgroup.id<y> : index
    %cblk_off = index.mul %cblk_id, %c256 : index
    %cstart = index.add %thread, %cblk_off : index
    %cmany_b = index.constant 64 : index
    %few_b = index.cmp ult, %tokens, %cmany_b : index
    %cbk = index.constant {CB} : index
    %cone = index.constant 1 : index
    %cbn = scf.select %few_b, %cbk, %cone : index
    %cstride = index.mul %cbn, %c256 : index
    %cunroll = index.constant {CU} : index
    %cstride_u = index.mul %cstride, %cunroll : index
    scf.for %c = [%cstart to %cC step %cstride_u] {{
{conv_unrolled}
    }}
  }}
  kernel.return
}}
""")

    # ---- 2. Conv history commit: last K-1 raw xBC inputs of each span
    reads, writes = [], []
    for k in range(K - 1):
        reads.append(f"""      %need{k} = index.constant {K - 1 - k} : index
      %has{k} = index.cmp uge, %length, %need{k} : index
      %val{k} = scf.if %has{k} -> (f32) {{
        %off{k}a = index.add %first, %length : index
        %src{k} = index.sub %off{k}a, %need{k} : index
        %bsrc{k} = index.assume %src{k} [lt(%src{k}, %tokens)] : index
        %v{k} = view.load %zxbc_view[%bsrc{k}, %ch_in] : view<[%tokens]x{ZXBC}xf32> -> f32
        scf.yield %v{k} : f32
      }} else {{
        %o{k} = scf.if %fresh -> (f32) {{
          scf.yield %zero_f : f32
        }} else {{
          %hk{k}a = index.constant {k} : index
          %hk{k}b = index.add %hk{k}a, %length : index
          %hk{k} = index.assume %hk{k}b [range(%hk{k}b, 0, {K - 2})] : index
          %hv{k} = view.load %old_view[%hk{k}, %ch] : view<{K - 1}x{C}xf32> -> f32
          scf.yield %hv{k} : f32
        }}
        scf.yield %o{k} : f32
      }}""")
        writes.append(f"      view.store %val{k}, %new_view[{k}, %ch] : f32, view<{K - 1}x{C}xf32>")

    T.append(f"""
kernel.def export("g_mamba2_conv_commit") @g_mamba2_conv_commit(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cblocks = index.constant {CB} : index
  kernel.launch.config workgroups(%spans, %cblocks, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %zxbc: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {NL - 1})] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %cC = index.constant {C} : index
  %cD_INNER = index.constant {D_INNER} : index
  %c256 = index.constant 256 : index
  %active, %length, %start32, %row, %first = func.call @g_m2_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
  scf.if %active {{
    %layer_stride = index.constant {LB} : offset
    {lb_name} = index.scale %layer, %layer_stride : index, offset -> offset
{base_add}    %reader, %writer, %fresh = func.call @g_m2_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %history_skip = index.constant {SB} : offset
    %old_at = index.add %reader, %history_skip : offset
    %new_at = index.add %writer, %history_skip : offset
    %old_view = buffer.view %arena[%old_at] : buffer -> view<{K - 1}x{C}xf32>
    %new_view = buffer.view %arena[%new_at] : buffer -> view<{K - 1}x{C}xf32>
    %zxbc_view = buffer.view %zxbc[%zero] : buffer -> view<[%tokens]x{ZXBC}xf32>
    %cblk_id = kernel.workgroup.id<y> : index
    %cblk_off = index.mul %cblk_id, %c256 : index
    %cstart = index.add %thread, %cblk_off : index
    %cstride = index.constant {256 * CB} : index
    scf.for %c = [%cstart to %cC step %cstride] {{
      %ch = index.assume %c [range(%c, 0, {C - 1})] : index
      %ch_in_raw = index.add %ch, %cD_INNER : index
      %ch_in = index.assume %ch_in_raw [range(%ch_in_raw, {D_INNER}, {ZXBC - 1})] : index
{chr(10).join(reads)}
{chr(10).join(writes)}
    }}
  }}
  kernel.return
}}
""")

    # ---- 3. Mamba2 SSD scan + skip D + SwiGLU gate z
    # 1 wave (32 lanes) owns 1 (head, dim_in_head) = hd_idx in 0..D_INNER-1, holding R = DS/32 state elements.
    # 8 waves (256 threads) per workgroup -> D_INNER // 8 workgroups per span.
    hd_blocks = D_INNER // 8
    heads_per_group = NH // NG
    state_types = ", ".join(["f32"] * R)
    n_idx_defs = []
    b_idx_defs = []
    c_idx_defs = []
    state_loads = []
    state_stores = []
    step_body = []
    for r in range(R):
        n_idx_defs.append(f"""    %cr{r} = index.constant {32 * r} : index
    %nr{r}_raw = index.add %lane, %cr{r} : index
    %nr{r} = index.assume %nr{r}_raw [range(%nr{r}_raw, 0, {DS - 1})] : index""")
        b_idx_defs.append(f"""    %br{r}_raw = index.add %b_base, %nr{r} : index
    %br{r} = index.assume %br{r}_raw [range(%br{r}_raw, {D_INNER}, {D_INNER + NG * DS - 1})] : index""")
        c_idx_defs.append(f"""    %cr{r}_raw = index.add %c_base, %nr{r} : index
    %cr{r}_idx = index.assume %cr{r}_raw [range(%cr{r}_raw, {D_INNER + NG * DS}, {C - 1})] : index""")
        state_loads.append(f"      %ld{r} = view.load %state_view[%hd_idx, %nr{r}] : view<{D_INNER}x{DS}xf32> -> f32")
        state_stores.append(f"    view.store %fin{r}, %next_view[%hd_idx, %nr{r}] : f32, view<{D_INNER}x{DS}xf32>")
        prev_y = "%zero_f" if r == 0 else f"%yp{r - 1}"
        step_body.append(f"""      %bv{r} = view.load %xbc_view[%tabs, %br{r}] : view<[%tokens]x{C}xf32> -> f32
      %cv{r} = view.load %xbc_view[%tabs, %cr{r}_idx] : view<[%tokens]x{C}xf32> -> f32
      %bx{r} = scalar.mulf %bv{r}, %x_dt : f32
      %ns{r} = scalar.fmaf %s{r}, %dA, %bx{r} : f32
      %yp{r} = scalar.fmaf %ns{r}, %cv{r}, {prev_y} : f32""")

    T.append(f"""
// Mamba2 SSM recurrence + skip D + SwiGLU gate z: 1 wave per (head, d_head), 8 waves per workgroup.
kernel.def export("g_mamba2_scan") @g_mamba2_scan(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %hd_blocks = index.constant {hd_blocks} : index
  kernel.launch.config workgroups(%spans, %hd_blocks, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %zxbc: buffer, %xbc: buffer, %dt: buffer, %ssm_a: buffer, %ssm_d: buffer, %dt_bias: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {NL - 1})] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %hdb_id = kernel.workgroup.id<y> : index
  %hdb = index.assume %hdb_id [range(%hdb_id, 0, {hd_blocks - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %cDH = index.constant {DH} : index
  %cHPG = index.constant {heads_per_group} : index
  %cDS = index.constant {DS} : index
  %cD_INNER = index.constant {D_INNER} : index
  %cB_OFF = index.constant {D_INNER} : index
  %cC_OFF = index.constant {D_INNER + NG * DS} : index
  %zero_f = scalar.constant 0.0 : f32
  %active, %length, %start32, %row, %first = func.call @g_m2_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
  scf.if %active {{
    %layer_stride = index.constant {LB} : offset
    {lb_name} = index.scale %layer, %layer_stride : index, offset -> offset
{base_add}    %reader, %writer, %fresh = func.call @g_m2_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %hd_base = index.mul %hdb, %c8 : index
    %hd_raw = index.add %hd_base, %wave : index
    %hd_idx = index.assume %hd_raw [range(%hd_raw, 0, {D_INNER - 1})] : index
    %head_raw = index.div %hd_idx, %cDH : index
    %head = index.assume %head_raw [range(%head_raw, 0, {NH - 1})] : index
    %grp_raw = index.div %head, %cHPG : index
    %grp = index.assume %grp_raw [range(%grp_raw, 0, {NG - 1})] : index
    %grp_off = index.mul %grp, %cDS : index
    %b_base = index.add %cB_OFF, %grp_off : index
    %c_base = index.add %cC_OFF, %grp_off : index
{chr(10).join(n_idx_defs)}
{chr(10).join(b_idx_defs)}
{chr(10).join(c_idx_defs)}
    %zxbc_view = buffer.view %zxbc[%zero] : buffer -> view<[%tokens]x{ZXBC}xf32>
    %xbc_view = buffer.view %xbc[%zero] : buffer -> view<[%tokens]x{C}xf32>
    %dt_view = buffer.view %dt[%zero] : buffer -> view<[%tokens]x{NH}xf32>
    %a_view = buffer.view %ssm_a[%zero] : buffer -> view<{NH}xf32>
    %d_view = buffer.view %ssm_d[%zero] : buffer -> view<{NH}xf32>
    %bias_view = buffer.view %dt_bias[%zero] : buffer -> view<{NH}xf32>
    %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{D_INNER}xf32>
    %state_view = buffer.view %arena[%reader] : buffer -> view<{D_INNER}x{DS}xf32>
    %next_view = buffer.view %arena[%writer] : buffer -> view<{D_INNER}x{DS}xf32>
    %a_val = view.load %a_view[%head] : view<{NH}xf32> -> f32
    %d_val = view.load %d_view[%head] : view<{NH}xf32> -> f32
    %bias_val = view.load %bias_view[%head] : view<{NH}xf32> -> f32
    {", ".join(f"%init{r}" for r in range(R))} = scf.if %fresh -> ({state_types}) {{
      scf.yield {", ".join(["%zero_f"] * R)} : {state_types}
    }} else {{
{chr(10).join(state_loads)}
      scf.yield {", ".join(f"%ld{r}" for r in range(R))} : {state_types}
    }}
    %leader = index.cmp eq, %lane, %c0 : index
    {", ".join(f"%fin{r}" for r in range(R))} = scf.for %step = [%c0 to %length step %c1]({", ".join(f"%s{r} = %init{r} : f32" for r in range(R))}) -> ({state_types}) {{
      %tabs_val = index.add %first, %step : index
      %tabs = index.assume %tabs_val [lt(%tabs_val, %tokens)] : index
      %dt_raw = view.load %dt_view[%tabs, %head] : view<[%tokens]x{NH}xf32> -> f32
      %dt_biased = scalar.addf %dt_raw, %bias_val : f32
      %dt_pos = scalar.softplusf<afn> %dt_biased : f32
      %da_arg = scalar.mulf %dt_pos, %a_val : f32
      %dA = scalar.expf<afn> %da_arg : f32
      %x_val = view.load %xbc_view[%tabs, %hd_idx] : view<[%tokens]x{C}xf32> -> f32
      %x_dt = scalar.mulf %x_val, %dt_pos : f32
{chr(10).join(step_body)}
      %y_ssm = kernel.subgroup.reduce<addf> %yp{R - 1} : f32
      scf.if %leader {{
        %y_d = scalar.fmaf %d_val, %x_val, %y_ssm : f32
        %z_val = view.load %zxbc_view[%tabs, %hd_idx] : view<[%tokens]x{ZXBC}xf32> -> f32
        %z_sig = scalar.logisticf<afn> %z_val : f32
        %z_silu = scalar.mulf %z_val, %z_sig : f32
        %y_gated = scalar.mulf %y_d, %z_silu : f32
        view.store %y_gated, %out_view[%tabs, %hd_idx] : f32, view<[%tokens]x{D_INNER}xf32>
      }}
      scf.yield {", ".join(f"%ns{r}" for r in range(R))} : {state_types}
    }}
{chr(10).join(state_stores)}
  }}
  kernel.return
}}
""")

    # ---- 4. Grouped RMSNorm over [tokens, NG, group_width] * ssm_norm.weight -> o
    GW = D_INNER // NG
    VG = GW // 32
    assert VG <= 256, f"g_mamba2_norm: group width {GW} exceeds 256*32=8192"
    T.append(f"""
// Mamba2 grouped RMSNorm: {NG} group(s) of {GW} ({VG} vectors of 32 f32).
kernel.def export("g_mamba2_norm") @g_mamba2_norm(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cNG = index.constant {NG} : index
  kernel.launch.config workgroups(%tokens, %cNG, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %info: buffer, %x: buffer, %weight: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %grp_id = kernel.workgroup.id<y> : index
  %grp = index.assume %grp_id [range(%grp_id, 0, {NG - 1})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c0_i32 = scalar.constant 0 : i32
  %groups = index.constant {VG} : index
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %count = scalar.constant {float(GW)!r} : f32
  %eps = scalar.constant {eps!r} : f32
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %in_range = index.cmp ult, %lane, %groups : index
  %active = scalar.andi %live, %in_range : i1
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{NG}x{VG}x32xf32>
  %w_view = buffer.view %weight[%zero] : buffer -> view<{NG}x{VG}x32xf32>
  %o_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{NG}x{VG}x32xf32>
  %xv = scf.if %active -> (vector<32xf32>) {{
    %bl = index.assume %lane [range(%lane, 0, {VG - 1})] : index
    %v = vector.load %x_view[%token, %grp, %bl, %c0] : view<[%tokens]x{NG}x{VG}x32xf32> -> vector<32xf32>
    scf.yield %v : vector<32xf32>
  }} else {{
    scf.yield %zero32 : vector<32xf32>
  }}
  %xsq = vector.mulf %xv, %xv : vector<32xf32>
  %xlocal = vector.reduce<addf> %xsq, %zero_f : vector<32xf32>, f32
  %xsum = kernel.workgroup.reduce<addf> %xlocal : f32
  %xmean = scalar.divf %xsum, %count : f32
  %xstable = scalar.addf %xmean, %eps : f32
  %xinv = scalar.rsqrtf %xstable : f32
  %xinvs = vector.splat %xinv : vector<32xf32>
  scf.if %in_range {{
    %bl = index.assume %lane [range(%lane, 0, {VG - 1})] : index
    %w = vector.load %w_view[%grp, %bl, %c0] : view<{NG}x{VG}x32xf32> -> vector<32xf32>
    %xn = vector.mulf %xv, %xinvs : vector<32xf32>
    %ov = vector.mulf %xn, %w : vector<32xf32>
    %final = scf.select %live, %ov, %zero32 : vector<32xf32>
    vector.store %final, %o_view[%token, %grp, %bl, %c0] : vector<32xf32>, view<[%tokens]x{NG}x{VG}x32xf32>
  }}
  kernel.return
}}
""")
    return "\n".join(T)

"""Output head of 9-32 span epochs on the mid-size WMMA GEMM (choice decode.head.mid, env HEAD_MID=1; needs GEMM_MID).

The int8 head (g_head_mv_t16_q8) is issue-bound at 16 spans (Muse-Glimmer Q4_K head 202112 x 6656 on the R9700: 3.2-4.2 ms against 1.5 ms
for 8 spans). Instead, for 9-32 spans (padded to 16 or 32 rows):

  g_head_gather16   one workgroup per span row: the span's last token's hidden row (f32) -> f16 row + power-of-two row scale
                    (the trunk's g_row_scale_f16_live recipe), a dead / unselected span a zero row with scale 0
  g_mid_q4_k_store  gen_gemm_mid.py over the head weight: logits[span][vocab] f32, straight into the logits buffer
  g_head_part       per (span, 128-row chunk): the strict-greater lowest-row (max, argmax) partial g_head_select reads

Other span counts keep the int8 kernels. The logits differ from the int8 head's by the GEMM's f16 activation / weight arithmetic."""
import os
import re

def enabled():
    return os.environ.get("HEAD_MID", "0").strip().lower() not in ("", "0", "false", "no", "off")


GATHER = "g_head_gather16"
PART = "g_head_part"

_LIVE = """  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %false = scalar.constant false : i1
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %packets = buffer.view %metadata[%c16o] : buffer -> view<[%spans]x9xi32>
  %in_s = index.cmp ult, %row, %spans : index
  %in_c = index.cmp ult, %row, %count : index
  %in = scalar.andi %in_s, %in_c : i1
"""


def gather(H):
    """g_head_gather16: row `row` of the GEMM operand = the f16 copy of span `row`'s token row (head_mv_whole's span -> token map)."""
    assert H % 4 == 0, H
    k4 = H // 4
    return f"""
kernel.def export("{GATHER}") @{GATHER}(%rows: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%rows_arg: index, %spans_arg: index, %tokens_arg: index, %metadata: buffer, %x: buffer, %scales: buffer, %x16: buffer) {{
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %row_id = kernel.workgroup.id<x> : index
  %row = index.assume %row_id [lt(%row_id, %rows)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c16o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %zero_f = scalar.constant 0.0 : f32
{_LIVE}  %live, %token = scf.if %in -> (i1, index) {{
    %sp = index.assume %row [lt(%row, %spans)] : index
    %flags = view.load %packets[%sp, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
    %length32 = view.load %packets[%sp, 0] : view<[%spans]x9xi32> -> i32
    %input32 = view.load %packets[%sp, 4] : view<[%spans]x9xi32> -> i32
    %last32 = scalar.addi %input32, %length32 : i32
    %tok32 = scalar.subi %last32, %c1_i32 : i32
    %tok_low = scalar.maxsi %tok32, %c0_i32 : i32
    %tok_bound = scalar.assume %tok_low [range(%tok_low, 0, 8191)] : i32
    %tok_value = index.cast %tok_bound : i32 to index
    %tokens_last = index.sub %tokens, %c1 : index
    %tok_safe = index.min %tok_value, %tokens_last : index
    scf.yield %selected, %tok_safe : i1, index
  }} else {{
    scf.yield %false, %c0 : i1, index
  }}
  %tk = index.assume %token [lt(%token, %tokens)] : index
  %k4 = index.constant {k4} : index
  %x4_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{k4}x4xf32>
  %h4_view = buffer.view %x16[%zero] : buffer -> view<[%rows]x{k4}x4xf16>
  %zero4 = vector.splat %zero_f : vector<4xf32>
  %local = scf.for %c = [%lane to %k4 step %c256](%m = %zero_f : f32) -> (f32) {{
    %bc = index.assume %c [lt(%c, %k4)] : index
    %v_raw = vector.load %x4_view[%tk, %bc, %c0] : view<[%tokens]x{k4}x4xf32> -> vector<4xf32>
    %v = scf.select %live, %v_raw, %zero4 : vector<4xf32>
    %a = vector.absf %v : vector<4xf32>
    %n = vector.reduce<maxnumf> %a, %m : vector<4xf32>, f32
    scf.yield %n : f32
  }}
  %maximum = kernel.workgroup.reduce<maxnumf> %local : f32
  %bits_m = scalar.bitcast %maximum : f32 to i32
  %c23 = scalar.constant 23 : i32
  %c255 = scalar.constant 255 : i32
  %shifted = scalar.shrui %bits_m, %c23 : i32
  %biased = scalar.andi %shifted, %c255 : i32
  %c127 = scalar.constant 127 : i32
  %c13 = scalar.constant 13 : i32
  %c100 = scalar.constant 100 : i32
  %unbiased = scalar.subi %biased, %c127 : i32
  %raw_e = scalar.subi %unbiased, %c13 : i32
  %positive = scalar.maxsi %raw_e, %c0_i32 : i32
  %e = scalar.minsi %positive, %c100 : i32
  %scale_exp = scalar.subi %c127, %e : i32
  %inverse_exp = scalar.addi %c127, %e : i32
  %scale_bits = scalar.shli %scale_exp, %c23 : i32
  %inverse_bits = scalar.shli %inverse_exp, %c23 : i32
  %scale_l = scalar.bitcast %scale_bits : i32 to f32
  %inverse_l = scalar.bitcast %inverse_bits : i32 to f32
  %scale = scf.select %live, %scale_l, %zero_f : f32
  %inverse = scf.select %live, %inverse_l, %zero_f : f32
  %scale4 = vector.splat %scale : vector<4xf32>
  scf.for %c = [%lane to %k4 step %c256] {{
    %bc = index.assume %c [lt(%c, %k4)] : index
    %v_raw2 = vector.load %x4_view[%tk, %bc, %c0] : view<[%tokens]x{k4}x4xf32> -> vector<4xf32>
    %v2 = scf.select %live, %v_raw2, %zero4 : vector<4xf32>
    %sv = vector.mulf %v2, %scale4 : vector<4xf32>
    %hv = vector.fptrunc %sv : vector<4xf32> to vector<4xf16>
    vector.store %hv, %h4_view[%row, %bc, %c0] : vector<4xf16>, view<[%rows]x{k4}x4xf16>
  }}
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {{
    %s_view = buffer.view %scales[%zero] : buffer -> view<[%rows]x2xf32>
    view.store %scale, %s_view[%row, %c0] : f32, view<[%rows]x2xf32>
    view.store %inverse, %s_view[%row, %c1] : f32, view<[%rows]x2xf32>
  }}
  kernel.return
}}
"""


def part(V, CHUNKS):
    """g_head_part: per (span, chunk) the (max, lowest argmax) partial of the span's 128 logits (head_mv_whole's partial rule: strict
    greater while walking rows ascending, so the lowest row wins a tie). Rows past the vocabulary (a partial last chunk) read and
    become -3e38, as the int8 head stores them."""
    assert V <= CHUNKS * 128 and V % 32 == 0, (V, CHUNKS)
    return f"""
kernel.def export("{PART}") @{PART}(%spans: index) {{
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  %chunks = index.constant {CHUNKS} : index
  kernel.launch.config workgroups(%chunks, %spans, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%spans_arg: index, %metadata: buffer, %logits: buffer, %partials: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %chunk_id = kernel.workgroup.id<x> : index
  %chunk = index.assume %chunk_id [range(%chunk_id, 0, {CHUNKS - 1})] : index
  %span_id = kernel.workgroup.id<y> : index
  %row = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c16o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %c32 = index.constant 32 : index
{_LIVE}  %selected = scf.if %in -> (i1) {{
    %sp = index.assume %row [lt(%row, %spans)] : index
    %flags = view.load %packets[%sp, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %sel = scalar.cmpi ne, %bits, %c0_i32 : i32
    scf.yield %sel : i1
  }} else {{
    scf.yield %false : i1
  }}
  scf.if %selected {{
    %neg_inf = scalar.constant -3.0e38 : f32
    %big = scalar.constant 2147483647 : i32
    %q_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{CHUNKS * 32}x4xf32>
    %cl = index.mul %chunk, %c32 : index
    %col_value = index.add %cl, %lane : index
    %col = index.assume %col_value [range(%col_value, 0, {CHUNKS * 32 - 1})] : index
    %vocab4 = index.constant {V // 4} : index
    %in_vocab = index.cmp ult, %col, %vocab4 : index
    %v = scf.if %in_vocab -> (vector<4xf32>) {{
      %vl = vector.load %q_view[%row, %col, %c0] : view<[%spans]x{CHUNKS * 32}x4xf32> -> vector<4xf32>
      scf.yield %vl : vector<4xf32>
    }} else {{
      %vn = vector.splat %neg_inf : vector<4xf32>
      vector.store %vn, %q_view[%row, %col, %c0] : vector<4xf32>, view<[%spans]x{CHUNKS * 32}x4xf32>
      scf.yield %vn : vector<4xf32>
    }}
    %first_row = index.mul %col, %c4 : index
    %fr32 = index.cast %first_row : index to i32
    %e0 = vector.extract %v[0] : vector<4xf32> -> f32
    %e1 = vector.extract %v[1] : vector<4xf32> -> f32
    %e2 = vector.extract %v[2] : vector<4xf32> -> f32
    %e3 = vector.extract %v[3] : vector<4xf32> -> f32
    %i1 = scalar.addi %fr32, %c1_i32 : i32
    %c2_i32 = scalar.constant 2 : i32
    %c3_i32 = scalar.constant 3 : i32
    %i2 = scalar.addi %fr32, %c2_i32 : i32
    %i3 = scalar.addi %fr32, %c3_i32 : i32
    %g1 = scalar.cmpf ogt, %e1, %e0 : f32
    %b1 = scf.select %g1, %e1, %e0 : f32
    %j1 = scf.select %g1, %i1, %fr32 : i32
    %g2 = scalar.cmpf ogt, %e2, %b1 : f32
    %b2 = scf.select %g2, %e2, %b1 : f32
    %j2 = scf.select %g2, %i2, %j1 : i32
    %g3 = scalar.cmpf ogt, %e3, %b2 : f32
    %b3 = scf.select %g3, %e3, %b2 : f32
    %j3 = scf.select %g3, %i3, %j2 : i32
    %best = kernel.workgroup.reduce<maxnumf> %b3 : f32
    %is_best = scalar.cmpf oeq, %b3, %best : f32
    %candidate = scf.select %is_best, %j3, %big : i32
    %winner = kernel.workgroup.reduce<minsi> %candidate : i32
    %first_lane = index.cmp eq, %lane, %c0 : index
    scf.if %first_lane {{
      %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{CHUNKS}x2xi32>
      %bits_value = scalar.bitcast %best : f32 to i32
      view.store %bits_value, %partial_view[%row, %chunk, %c0] : i32, view<[%spans]x{CHUNKS}x2xi32>
      view.store %winner, %partial_view[%row, %chunk, %c1] : i32, view<[%spans]x{CHUNKS}x2xi32>
    }}
  }}
  kernel.return
}}
"""


def kernels(H, V, CHUNKS):
    return gather(H) + part(V, CHUNKS)


_HEAD = re.compile(r"^( *)kernel\.launch @g_head_mv_t16_q8\[(%\w+)\]\((%\w+), (%\w+), (%\w+), (%\w+), (%\w+), (%\w+), (%\w+)\) : "
                   r"\[index\]\(index, index, buffer, buffer, view<(\d+)xi8>, buffer, buffer\)$", re.M)


def fuse(prog, H, V, launch):
    """Every g_head_mv_t16_q8 launch of one command program takes the GEMM for 9-32 spans, padded to M = 16 or 32 rows (dead rows are zero);
    its logits buffer is allocated for the padded rows. `launch(M, rows, kc, nc, x16, scales, head, logits, bytes)` gives the GEMM launch.
    Returns (program, sites)."""
    n, at = 0, 0
    while True:
        m = _HEAD.search(prog, at)
        if not m:
            return prog, n
        at = m.end()
        i, sp, sp2, t, meta, hq, head, partials, logits, ws = m.groups()
        pre = prog[:m.start()]
        q = re.findall(r"kernel\.launch @g_quant_q8\[[^\]]*\]\(%\w+, %\w+, (%\w+), " + re.escape(hq) + r"\) :", pre)
        al = list(re.finditer(re.escape(logits) + r" = buffer\.alloca<global> align\(256\) (%\w+) : buffer", pre))
        d = list(re.finditer(r"(?m)^( *)" + re.escape(al[-1].group(1)) + r" = index\.scale (%\w+), (%\w+) : index, offset -> offset$", pre[:al[-1].start()])) if al else []
        if sp != sp2 or not q or not d or d[-1].group(2) != sp or V * H // 256 * 144 != int(ws):
            continue
        n += 1
        p, h, j, k = f"hm{n}", q[-1], i + "  ", d[-1].group(1)
        # rows of the logits buffer: spans up to 8 and past 32 as they are, 9-16 -> 16, 17-32 -> 32
        pad = "".join(f"{k}{x}\n" for x in (
            f"%{p}_8 = index.constant 8 : index", f"%{p}_16 = index.constant 16 : index", f"%{p}_32 = index.constant 32 : index",
            f"%{p}_gt8 = index.cmp ugt, {sp}, %{p}_8 : index", f"%{p}_le16 = index.cmp ule, {sp}, %{p}_16 : index",
            f"%{p}_le32 = index.cmp ule, {sp}, %{p}_32 : index", f"%{p}_use = scalar.andi %{p}_gt8, %{p}_le32 : i1",
            f"%{p}_m = scf.select %{p}_le16, %{p}_16, %{p}_32 : index", f"%{p}_rows = scf.select %{p}_use, %{p}_m, {sp} : index"))
        r = f"%{p}_rows"
        run = lambda M: launch(M, r, f"%{p}_kc", f"%{p}_nc", f"%{p}_x16", f"%{p}_sc", head, logits, ws)
        new = (f"{i}scf.if %{p}_use {{\n"
               f"{j}%{p}_xb = index.constant {2 * H} : offset\n{j}%{p}_xs = index.scale {r}, %{p}_xb : index, offset -> offset\n"
               f"{j}%{p}_x16 = buffer.alloca<global> align(256) %{p}_xs : buffer\n"
               f"{j}%{p}_sb = index.constant 8 : offset\n{j}%{p}_ss = index.scale {r}, %{p}_sb : index, offset -> offset\n"
               f"{j}%{p}_sc = buffer.alloca<global> align(256) %{p}_ss : buffer\n"
               f"{j}kernel.launch @{GATHER}[{r}]({r}, {sp}, {t}, {meta}, {h}, %{p}_sc, %{p}_x16) : [index](index, index, index, buffer, buffer, buffer, buffer)\n"
               f"{j}%{p}_kc = index.constant {H} : index\n{j}%{p}_nc = index.constant {V} : index\n"
               f"{j}scf.if %{p}_le16 {{\n{j}  {run(16)}\n{j}}} else {{\n{j}  {run(32)}\n{j}}}\n"
               f"{j}kernel.launch @{PART}[{sp}]({sp}, {meta}, {logits}, {partials}) : [index](index, buffer, buffer, buffer)\n"
               f"{i}}} else {{\n{m.group(0)}\n{i}}}")
        ds, de = d[-1].span()
        alloc = f"{pad}{k}{al[-1].group(1)} = index.scale {r}, {d[-1].group(3)} : index, offset -> offset"
        prog = prog[:ds] + alloc + prog[de:m.start()] + new + prog[m.end():]
        at = m.end() + len(alloc) - (de - ds) + len(new) - (m.end() - m.start())

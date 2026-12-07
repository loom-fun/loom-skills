"""Choice draft.mtp.couple (MTP_COUPLE=alpha, opt-in, default off): coupled sampled MTP proposals.

A sampled request's proposals are greedy by default (g_mtp_prepare zeroes the temperature), so a draft matches the
target's draw only when the target happens to draw its own argmax. With MTP_COUPLE the drafter draws instead: at the
draft temperature alpha x T, top-k / top-p as the request asks, and the same counter-based uniform u(seed, position)
the target's g_head_select draws with at that position. Target and drafter then pick the same token whenever their
cumulative distributions agree around u (common-random-numbers coupling; the UD-XL package couples the same way with
Gumbel-max noise, draft temperature 0.55 T). Verification is unchanged: the target still draws its own token and keeps
the matching prefix, so the output is the target's, whatever the proposals.

g_mtp_sample_p runs after the greedy select of the proposal head (PROPOSE_HEAD_ROWS reduced vocabulary): for a span
with temperature > 0 it overwrites the proposal; a greedy span keeps the greedy select's token (same bytes as without
the choice). Candidates: the head's per-chunk maxima give the k-th largest chunk maximum (a lower bound of the k-th
largest logit) and the rows of up to 64 chunks at or above max(that bound, max - 16 T) are ranked (value desc, row asc);
the first k go through the target's draw (softmax at the draft temperature, top-p prefix, inverse CDF at u).
MTP_COUPLE_POS (default 0) shifts the drawn position (a diagnostic for the position the drafter keys on)."""
import os
import re


def alpha():
    v = os.environ.get("MTP_COUPLE", "").strip()
    return float(v) if v not in ("", "0", "off", "no", "false") else 0.0


def prepare_patch(text):
    """g_mtp_prepare: the draft record keeps alpha x the request temperature (0 stays 0: greedy) instead of 0."""
    a = alpha()
    m = re.search(r'kernel\.def export\("g_mtp_prepare"\).*?\n  kernel\.return\n\}\n', text, re.S)
    assert m, "MTP_COUPLE: no g_mtp_prepare"
    k = m.group(0)
    old = "      view.store %c0_i32, %out[%kb, 2] : i32, view<[%drafts]x9xi32>\n"
    assert k.count(old) == 1, "MTP_COUPLE: g_mtp_prepare's temperature store"
    new = ("      %cp_tb = view.load %records[%sb, 2] : view<[%spans]x9xi32> -> i32\n"
           "      %cp_t = scalar.bitcast %cp_tb : i32 to f32\n"
           f"      %cp_a = scalar.constant {a!r} : f32\n"
           "      %cp_ts = scalar.mulf %cp_t, %cp_a : f32\n"
           "      %cp_zero = scalar.constant 0.0 : f32\n"
           "      %cp_pos = scalar.cmpf ogt, %cp_ts, %cp_zero : f32\n"
           "      %cp_tk = scf.select %cp_pos, %cp_ts, %cp_zero : f32\n"
           "      %cp_bits = scalar.bitcast %cp_tk : f32 to i32\n"
           "      view.store %cp_bits, %out[%kb, 2] : i32, view<[%drafts]x9xi32>\n")
    return text[:m.start()] + k.replace(old, new) + text[m.end():]


def propose_patch(program):
    """The MTP propose program: g_mtp_sample_p after the proposal head's greedy select."""
    m = re.search(r"command\.def public @llm_mtp_propose\(\).*?\n\}\n", program, re.S)
    assert m, "MTP_COUPLE: no MTP propose program"
    p = m.group(0)
    sel = re.search(r"(?m)^(\s*)kernel\.launch @g_head_select_pg?\[(%\w+)\]\((%\w+), (%\w+), (%\w+), (%\w+), (%\w+)\) : [^\n]*\n", p)
    assert sel and len(re.findall(r"@g_head_select_pg?\[", p)) == 1, "MTP_COUPLE: one reduced-vocabulary select in the propose program"
    ind, sp, a_sp, meta, _part, logits, out = sel.groups()
    part = re.search(r"kernel\.launch @g_head_mv_q8_p40\[%\w+\]\(%\w+, %\w+, %\w+, %\w+, %\w+, (%\w+), (%\w+)\)", p)
    assert part and part.group(2) == logits, "MTP_COUPLE: the proposals' Q4_0 head screen (PROPOSE_HEAD=q4_0)"
    add = (f"{ind}kernel.launch @g_mtp_sample_p[{sp}]({a_sp}, {meta}, {part.group(1)}, {logits}, {out}) : "
           "[index](index, buffer, buffer, buffer, buffer)\n")
    p2 = p[:sel.end()] + add + p[sel.end():]
    return program[:m.start()] + p2 + program[m.end():]


def kernel(rows, split, base, eos_text):
    chunks = (rows + 127) // 128
    width = chunks * 128
    pos_shift = int(os.environ.get("MTP_COUPLE_POS", "0") or 0)
    return f"""
// Choice draft.mtp.couple: coupled sampled proposals over the reduced-vocabulary head ({rows} rows, {chunks} chunks).
kernel.def export("g_mtp_sample_p") @g_mtp_sample_p(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%spans_arg: index, %metadata: buffer, %partials: buffer, %logits: buffer, %outputs: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c16 = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c128 = index.constant 128 : index
  %c256 = index.constant 256 : index
  %chunks = index.constant {chunks} : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c64_i32 = scalar.constant 64 : i32
  %c256_i32 = scalar.constant 256 : i32
  %zero_f = scalar.constant 0.0 : f32
  %one_f = scalar.constant 1.0 : f32
  %neg_inf = scalar.constant -3.0e38 : f32
  %big = scalar.constant 2147483647 : i32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %live_span = index.cmp ult, %span, %count : index
  %cm_bytes = index.constant {chunks * 4} : offset
  %cm_buf = buffer.alloca<workgroup> align(16) %cm_bytes : buffer
  %cm = buffer.view %cm_buf[%zero] : buffer -> view<{chunks}xf32>
  %ql_bytes = index.constant {chunks * 4} : offset
  %ql_buf = buffer.alloca<workgroup> align(16) %ql_bytes : buffer
  %ql = buffer.view %ql_buf[%zero] : buffer -> view<{chunks}xi32>
  %cb_bytes = index.constant 2048 : offset
  %cb_buf = buffer.alloca<workgroup> align(16) %cb_bytes : buffer
  %cv = buffer.view %cb_buf[%zero] : buffer -> view<256xf32>
  %c1024o = index.constant 1024 : offset
  %ci = buffer.view %cb_buf[%c1024o] : buffer -> view<256xi32>
  %sb_bytes = index.constant 512 : offset
  %sb_buf = buffer.alloca<workgroup> align(16) %sb_bytes : buffer
  %sv = buffer.view %sb_buf[%zero] : buffer -> view<64xf32>
  %c256o = index.constant 256 : offset
  %si = buffer.view %sb_buf[%c256o] : buffer -> view<64xi32>
  scf.if %live_span {{
    %packets = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
    %flags = view.load %packets[%span, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
    %temperature_bits = view.load %packets[%span, 2] : view<[%spans]x9xi32> -> i32
    %temperature = scalar.bitcast %temperature_bits : i32 to f32
    %sampled = scalar.cmpf ogt, %temperature, %zero_f : f32
    %go = scalar.andi %selected, %sampled : i1
    scf.if %go {{
      %first = index.cmp eq, %lane, %c0 : index
      %top_p_bits = view.load %packets[%span, 5] : view<[%spans]x9xi32> -> i32
      %top_p_raw = scalar.bitcast %top_p_bits : i32 to f32
      %top_k_raw = view.load %packets[%span, 7] : view<[%spans]x9xi32> -> i32
      %seed = view.load %packets[%span, 8] : view<[%spans]x9xi32> -> i32
      %k_set = scalar.cmpi sgt, %top_k_raw, %c0_i32 : i32
      %k_small = scalar.minsi %top_k_raw, %c64_i32 : i32
      %k32 = scf.select %k_set, %k_small, %c64_i32 : i32
      %k_bound = scalar.assume %k32 [range(%k32, 1, 64)] : i32
      %k = index.cast %k_bound : i32 to index
      // 1. chunk maxima into workgroup memory; the row's maximum.
      %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{chunks}x2xi32>
      %lmax = scf.for %c = [%lane to %chunks step %c256](%v = %neg_inf : f32) -> (f32) {{
        %cc = index.assume %c [range(%c, 0, {chunks - 1})] : index
        %vb = view.load %partial_view[%span, %cc, %c0] : view<[%spans]x{chunks}x2xi32> -> i32
        %vv = scalar.bitcast %vb : i32 to f32
        view.store %vv, %cm[%cc] : f32, view<{chunks}xf32>
        %nv = scalar.maxnumf %v, %vv : f32
        scf.yield %nv : f32
      }}
      %m = kernel.workgroup.reduce<maxnumf> %lmax : f32
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      // 2. the k-th largest chunk maximum (a chunk maximum with fewer than k larger ones; the smallest such).
      %lneg = scf.for %c = [%lane to %chunks step %c256](%best = %neg_inf : f32) -> (f32) {{
        %cc = index.assume %c [range(%c, 0, {chunks - 1})] : index
        %mine = view.load %cm[%cc] : view<{chunks}xf32> -> f32
        %above = scf.for %j = [%c0 to %chunks step %c1](%n = %c0_i32 : i32) -> (i32) {{
          %jj = index.assume %j [range(%j, 0, {chunks - 1})] : index
          %other = view.load %cm[%jj] : view<{chunks}xf32> -> f32
          %gt = scalar.cmpf ogt, %other, %mine : f32
          %one = scf.select %gt, %c1_i32, %c0_i32 : i32
          %nn = scalar.addi %n, %one : i32
          scf.yield %nn : i32
        }}
        %fits = scalar.cmpi slt, %above, %k32 : i32
        %neg = scalar.negf %mine : f32
        %cand = scf.select %fits, %neg, %neg_inf : f32
        %nb = scalar.maxnumf %best, %cand : f32
        scf.yield %nb : f32
      }}
      %kth_neg = kernel.workgroup.reduce<maxnumf> %lneg : f32
      %kth = scalar.negf %kth_neg : f32
      %span_t = scalar.constant 16.0 : f32
      %drop = scalar.mulf %span_t, %temperature : f32
      %floor_t = scalar.subf %m, %drop : f32
      %thr = scalar.maxnumf %kth, %floor_t : f32
      // 3. list the chunks at or above the threshold (chunk order).
      %lq = scf.for %c = [%lane to %chunks step %c256](%n = %c0_i32 : i32) -> (i32) {{
        %cc = index.assume %c [range(%c, 0, {chunks - 1})] : index
        %mv = view.load %cm[%cc] : view<{chunks}xf32> -> f32
        %hit = scalar.cmpf oge, %mv, %thr : f32
        %one = scf.select %hit, %c1_i32, %c0_i32 : i32
        %nn = scalar.addi %n, %one : i32
        scf.yield %nn : i32
      }}
      %qbase = kernel.workgroup.scan<addi> %lq {{direction = forward, mode = exclusive}} : i32
      %nq = kernel.workgroup.reduce<addi> %lq : i32
      %qend = scf.for %c = [%lane to %chunks step %c256](%at = %qbase : i32) -> (i32) {{
        %cc = index.assume %c [range(%c, 0, {chunks - 1})] : index
        %mv = view.load %cm[%cc] : view<{chunks}xf32> -> f32
        %hit = scalar.cmpf oge, %mv, %thr : f32
        scf.if %hit {{
          %at_b = scalar.assume %at [range(%at, 0, {chunks - 1})] : i32
          %at_i = index.cast %at_b : i32 to index
          %c32 = index.cast %cc : index to i32
          view.store %c32, %ql[%at_i] : i32, view<{chunks}xi32>
        }}
        %one = scf.select %hit, %c1_i32, %c0_i32 : i32
        %na = scalar.addi %at, %one : i32
        scf.yield %na : i32
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      // 4. rows at or above the threshold from up to 64 listed chunks, two chunks per pass (lanes 0-127, 128-255).
      %logit_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{width}xf32>
      %half = index.div %lane, %c128 : index
      %sub = index.rem %lane, %c128 : index
      %c32i = index.constant 32 : index
      %ncand = scf.for %pass = [%c0 to %c32i step %c1](%n = %c0_i32 : i32) -> (i32) {{
        %slot = index.madd %pass, %c2, %half : index
        %slot32 = index.cast %slot : index to i32
        %listed = scalar.cmpi slt, %slot32, %nq : i32
        %row_ok, %val, %row32 = scf.if %listed -> (i1, f32, i32) {{
          %sl = index.assume %slot [range(%slot, 0, 63)] : index
          %ch32 = view.load %ql[%sl] : view<{chunks}xi32> -> i32
          %ch_b = scalar.assume %ch32 [range(%ch32, 0, {chunks - 1})] : i32
          %ch = index.cast %ch_b : i32 to index
          %row = index.madd %ch, %c128, %sub : index
          %rb = index.assume %row [range(%row, 0, {width - 1})] : index
          %lv = view.load %logit_view[%span, %rb] : view<[%spans]x{width}xf32> -> f32
          %rows_n = index.constant {rows} : index
          %in_rows = index.cmp ult, %row, %rows_n : index
          %above = scalar.cmpf oge, %lv, %thr : f32
          %ok = scalar.andi %in_rows, %above : i1
          %r32 = index.cast %row : index to i32
          scf.yield %ok, %lv, %r32 : i1, f32, i32
        }} else {{
          %no = scalar.constant false : i1
          scf.yield %no, %neg_inf, %big : i1, f32, i32
        }}
        %flag = scf.select %row_ok, %c1_i32, %c0_i32 : i32
        %pos = kernel.workgroup.scan<addi> %flag {{direction = forward, mode = exclusive}} : i32
        %tot = kernel.workgroup.reduce<addi> %flag : i32
        %at = scalar.addi %n, %pos : i32
        %room = scalar.cmpi slt, %at, %c256_i32 : i32
        %put = scalar.andi %row_ok, %room : i1
        scf.if %put {{
          %at_b = scalar.assume %at [range(%at, 0, 255)] : i32
          %at_i = index.cast %at_b : i32 to index
          view.store %val, %cv[%at_i] : f32, view<256xf32>
          view.store %row32, %ci[%at_i] : i32, view<256xi32>
        }}
        %nn = scalar.addi %n, %tot : i32
        scf.yield %nn : i32
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      // 5. rank (value desc, row asc); the first 64 into the sorted list.
      %nc = scalar.minsi %ncand, %c256_i32 : i32
      %nc_b = scalar.assume %nc [range(%nc, 0, 256)] : i32
      %ncx = index.cast %nc_b : i32 to index
      %mine_live = index.cmp ult, %lane, %ncx : index
      scf.if %mine_live {{
        %mv = view.load %cv[%lane] : view<256xf32> -> f32
        %mi = view.load %ci[%lane] : view<256xi32> -> i32
        %rank = scf.for %j = [%c0 to %ncx step %c1](%r = %c0_i32 : i32) -> (i32) {{
          %jj = index.assume %j [range(%j, 0, 255)] : index
          %ov = view.load %cv[%jj] : view<256xf32> -> f32
          %oi = view.load %ci[%jj] : view<256xi32> -> i32
          %gt = scalar.cmpf ogt, %ov, %mv : f32
          %eq = scalar.cmpf oeq, %ov, %mv : f32
          %lo = scalar.cmpi slt, %oi, %mi : i32
          %tie = scalar.andi %eq, %lo : i1
          %before = scalar.ori %gt, %tie : i1
          %one = scf.select %before, %c1_i32, %c0_i32 : i32
          %nr = scalar.addi %r, %one : i32
          scf.yield %nr : i32
        }}
        %keep = scalar.cmpi slt, %rank, %c64_i32 : i32
        scf.if %keep {{
          %rk_b = scalar.assume %rank [range(%rank, 0, 63)] : i32
          %rk = index.cast %rk_b : i32 to index
          view.store %mv, %sv[%rk] : f32, view<64xf32>
          view.store %mi, %si[%rk] : i32, view<64xi32>
        }}
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      // 6. one lane: the target's draw (softmax at the draft temperature over the first k, top-p prefix, u(seed, position)).
      %have = scalar.cmpi sgt, %nc, %c0_i32 : i32
      %draw = scalar.andi %first, %have : i1
      scf.if %draw {{
        %k_have = scalar.minsi %k32, %nc : i32
        %kh_b = scalar.assume %k_have [range(%k_have, 1, 64)] : i32
        %kd = index.cast %kh_b : i32 to index
        %p_ok = scalar.cmpf ogt, %top_p_raw, %zero_f : f32
        %p_low = scalar.minnumf %top_p_raw, %one_f : f32
        %top_p = scf.select %p_ok, %p_low, %one_f : f32
        %inv_t = scalar.divf %one_f, %temperature : f32
        %mx = view.load %sv[0] : view<64xf32> -> f32
        %total = scf.for %r = [%c0 to %kd step %c1](%acc = %zero_f : f32) -> (f32) {{
          %rr = index.assume %r [range(%r, 0, 63)] : index
          %l = view.load %sv[%rr] : view<64xf32> -> f32
          %d = scalar.subf %l, %mx : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
          %next = scalar.addf %acc, %w : f32
          scf.yield %next : f32
        }}
        %mass = scalar.mulf %top_p, %total : f32
        %false0 = scalar.constant false : i1
        %kept_total, %kept_done = scf.for %r = [%c0 to %kd step %c1](%acc = %zero_f : f32, %done = %false0 : i1) -> (f32, i1) {{
          %rr = index.assume %r [range(%r, 0, 63)] : index
          %l = view.load %sv[%rr] : view<64xf32> -> f32
          %d = scalar.subf %l, %mx : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
          %added = scalar.addf %acc, %w : f32
          %next = scf.select %done, %acc, %added : f32
          %reached = scalar.cmpf oge, %next, %mass : f32
          %now_done = scalar.ori %done, %reached : i1
          scf.yield %next, %now_done : f32, i1
        }}
        %start32 = view.load %packets[%span, 1] : view<[%spans]x9xi32> -> i32
        %length32 = view.load %packets[%span, 0] : view<[%spans]x9xi32> -> i32
        %position0 = scalar.addi %start32, %length32 : i32
        %pshift = scalar.constant {pos_shift} : i32
        %position = scalar.addi %position0, %pshift : i32
        %golden = scalar.constant -1640531527 : i32
        %mix_a = scalar.constant -2048144789 : i32
        %mix_b = scalar.constant 2146121005 : i32
        %mix_c = scalar.constant -2073254261 : i32
        %c15_i32 = scalar.constant 15 : i32
        %c16_i32 = scalar.constant 16 : i32
        %c8_i32 = scalar.constant 8 : i32
        %h0 = scalar.muli %seed, %golden : i32
        %p0 = scalar.muli %position, %mix_a : i32
        %h1 = scalar.xori %h0, %p0 : i32
        %s1 = scalar.shrui %h1, %c16_i32 : i32
        %h2 = scalar.xori %h1, %s1 : i32
        %h3 = scalar.muli %h2, %mix_b : i32
        %s2 = scalar.shrui %h3, %c15_i32 : i32
        %h4 = scalar.xori %h3, %s2 : i32
        %h5 = scalar.muli %h4, %mix_c : i32
        %s3 = scalar.shrui %h5, %c16_i32 : i32
        %h6 = scalar.xori %h5, %s3 : i32
        %u24 = scalar.shrui %h6, %c8_i32 : i32
        %uf = scalar.uitofp %u24 : i32 to f32
        %scale24 = scalar.constant 5.9604644775390625e-08 : f32
        %u = scalar.mulf %uf, %scale24 : f32
        %target = scalar.mulf %u, %kept_total : f32
        %chosen, %picked = scf.for %r = [%c0 to %kd step %c1](%acc = %zero_f : f32, %pick = %big : i32) -> (f32, i32) {{
          %rr = index.assume %r [range(%r, 0, 63)] : index
          %l = view.load %sv[%rr] : view<64xf32> -> f32
          %id = view.load %si[%rr] : view<64xi32> -> i32
          %d = scalar.subf %l, %mx : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
          %next = scalar.addf %acc, %w : f32
          %unset = scalar.cmpi eq, %pick, %big : i32
          %hit = scalar.cmpf ogt, %next, %target : f32
          %take = scalar.andi %unset, %hit : i1
          %np = scf.select %take, %id, %pick : i32
          scf.yield %next, %np : f32, i32
        }}
        %fallback = view.load %si[0] : view<64xi32> -> i32
        %unset_final = scalar.cmpi eq, %picked, %big : i32
        %row = scf.select %unset_final, %fallback, %picked : i32
        %split = scalar.constant {split} : i32
        %shift = scalar.constant {base - split} : i32
        %in_tail = scalar.cmpi sge, %row, %split : i32
        %moved = scalar.addi %row, %shift : i32
        %winner = scf.select %in_tail, %moved, %row : i32
        %eos = view.load %header[1] : view<4xi32> -> i32
{eos_text}
        %result = buffer.view %outputs[%zero] : buffer -> view<[%spans]xi32>
        view.store %token, %result[%span] : i32, view<[%spans]xi32>
      }}
    }}
  }}
  kernel.return
}}
"""

"""Standard speculative sampling for MTP drafts (choice draft.accept.standard, SPEC_STANDARD=1).

The match rule (g_spec_accept: the target's own draw at each position must equal the draft) is exact for any draft but
accepts a sampled request's draft only with probability p(draft). The standard rule (Leviathan et al. 2023; Gufo's
qwen4exp mtp_sampling.hpp is the reference) accepts more while keeping the output distribution exactly the target's:

- g_head_sample_p (propose program, after g_head_select_p / _pg): a sampled draft row (temperature > 0) draws its draft
  x ~ q from the proposal head's candidates: the K = min(top_k, 64) largest of the N partials (value desc, row asc),
  softmax(l / T), the top-p prefix and min_p of g_head_select. q is quantized to integer masses of 2^-24 that sum to
  exactly 1 (the largest candidate takes the remainder) and the draw is a 24-bit counter hash of (seed ^ DRAFT_SALT,
  position). The row writes {position, x, q(x), n, ids[64], q[64]} into its slot of the TARGET state, at
  Q_OFF + round * Q_REC (after the penalty ring), and x replaces the argmax proposal.
- g_spec_rows marks each verification row j < length - 1 of a speculative span with flags bit 64 (it has a draft).
- g_head_select_v (llm_verify, in place of g_head_select): a sampled row with bit 64 whose q record is fresh (its position
  is the row's) computes the target's p over its kept candidates exactly as g_head_select samples, accepts x when
  u * q(x) < p(x) (u: hash of (seed ^ ACCEPT_SALT, position)), and otherwise draws from the residual max(0, p - q)
  with the row's usual uniform. A rejected row's token is never x (p(x) < q(x) there), so g_spec_accept's match test
  keeps exactly the accepted prefix and the first residual token, unchanged. A stale or missing record falls back to the
  match rule's draw (exact too). Greedy rows (temperature 0) never take this path: their output stays token-identical.
"""

Q_REC = 528            # bytes of one draft round's record: 4 header words + 64 ids + 64 masses
Q_ROUNDS = 7           # verify width <= 8
Q_BYTES = 3840         # Q_ROUNDS * Q_REC, 256-aligned
DRAFT_SALT = 1779033703
ACCEPT_SALT = -1150833019


def hash_u(p, seed, position, ind="        "):
    """%{p}_u24 (i32, 24 bits) and %{p}_u (f32 in [0, 1)): g_head_select's counter hash of (seed, position)."""
    return f"""{ind}%{p}_golden = scalar.constant -1640531527 : i32
{ind}%{p}_ma = scalar.constant -2048144789 : i32
{ind}%{p}_mb = scalar.constant 2146121005 : i32
{ind}%{p}_mc = scalar.constant -2073254261 : i32
{ind}%{p}_c15 = scalar.constant 15 : i32
{ind}%{p}_c16 = scalar.constant 16 : i32
{ind}%{p}_c8 = scalar.constant 8 : i32
{ind}%{p}_h0 = scalar.muli {seed}, %{p}_golden : i32
{ind}%{p}_p0 = scalar.muli {position}, %{p}_ma : i32
{ind}%{p}_h1 = scalar.xori %{p}_h0, %{p}_p0 : i32
{ind}%{p}_s1 = scalar.shrui %{p}_h1, %{p}_c16 : i32
{ind}%{p}_h2 = scalar.xori %{p}_h1, %{p}_s1 : i32
{ind}%{p}_h3 = scalar.muli %{p}_h2, %{p}_mb : i32
{ind}%{p}_s2 = scalar.shrui %{p}_h3, %{p}_c15 : i32
{ind}%{p}_h4 = scalar.xori %{p}_h3, %{p}_s2 : i32
{ind}%{p}_h5 = scalar.muli %{p}_h4, %{p}_mc : i32
{ind}%{p}_s3 = scalar.shrui %{p}_h5, %{p}_c16 : i32
{ind}%{p}_h6 = scalar.xori %{p}_h5, %{p}_s3 : i32
{ind}%{p}_u24 = scalar.shrui %{p}_h6, %{p}_c8 : i32
{ind}%{p}_uf = scalar.uitofp %{p}_u24 : i32 to f32
{ind}%{p}_scale = scalar.constant 5.9604644775390625e-08 : f32
{ind}%{p}_u = scalar.mulf %{p}_uf, %{p}_scale : f32
"""


def _q_record(p, origins, arena, row32, jidx, q_off, ind):
    """%{p}_q: view<132xi32> of record jidx (index) in the q region of row row32's writer slot."""
    return f"""{ind}%{p}_row_b = scalar.assume {row32} [range({row32}, 0, 2147483646)] : i32
{ind}%{p}_row = index.cast %{p}_row_b : i32 to index
{ind}%{p}_ostride = index.constant 40 : offset
{ind}%{p}_oat = index.scale %{p}_row, %{p}_ostride : index, offset -> offset
{ind}%{p}_orec = buffer.view {origins}[%{p}_oat] : buffer -> view<5xi64>
{ind}%{p}_w64 = view.load %{p}_orec[1] : view<5xi64> -> i64
{ind}%{p}_wb = scalar.assume %{p}_w64 [range(%{p}_w64, 0, 9223372036854775807)] : i64
{ind}%{p}_base = index.cast %{p}_wb : i64 to offset
{ind}%{p}_rec = index.constant {Q_REC} : offset
{ind}%{p}_jo = index.scale {jidx}, %{p}_rec : index, offset -> offset
{ind}%{p}_qo = index.constant {q_off} : offset
{ind}%{p}_a0 = index.add %{p}_base, %{p}_qo : offset
{ind}%{p}_at = index.add %{p}_a0, %{p}_jo : offset
{ind}%{p}_q = buffer.view {arena}[%{p}_at] : buffer -> view<132xi32>
"""


def _kept_loop(name, body, carries, ind):
    """A loop over the k candidates that tracks g_head_select's kept-prefix test: %inc (this candidate is kept), %w its weight."""
    init = ", ".join(f"%{c} = {v} : {t}" for c, v, t in carries)
    types = ", ".join(t for _, _, t in carries)
    names = [c for c, _, _ in carries]
    return f"""{ind}%{name}_acc, %{name}_done, {", ".join("%" + name + "_" + c for c in names)} = scf.for %r = [%c0 to %k step %c1](%acc = %zero_f : f32, %done = %sd_false : i1, {init}) -> (f32, i1, {types}) {{
{ind}  %rr = index.assume %r [range(%r, 0, 63)] : index
{ind}  %l = view.load %cand_v[%rr] : view<64xf32> -> f32
{ind}  %id = view.load %cand_i[%rr] : view<64xi32> -> i32
{ind}  %d = scalar.subf %l, %m : f32
{ind}  %ds = scalar.mulf %d, %inv_t : f32
{ind}  %w = scalar.expf<afn> %ds : f32
{ind}  %added = scalar.addf %acc, %w : f32
{ind}  %below = scalar.cmpf olt, %d, %log_min_p : f32
{ind}  %skip = scalar.ori %done, %below : i1
{ind}  %inc = scalar.xori %skip, %sd_true : i1
{ind}  %next = scf.select %skip, %acc, %added : f32
{ind}  %reached = scalar.cmpf oge, %next, %mass : f32
{ind}  %now_done = scalar.ori %skip, %reached : i1
{body}{ind}  scf.yield %next, %now_done, {", ".join("%n_" + c for c in names)} : f32, i1, {types}
{ind}}}
"""


def _q_of(ind):
    """%qv: q of candidate %id (sum of its masses in the record; 0 when absent)."""
    return f"""{ind}  %qv = scf.for %i = [%c0 to %sd_qn_i step %c1](%qa = %zero_f : f32) -> (f32) {{
{ind}    %ib = index.assume %i [range(%i, 0, 63)] : index
{ind}    %i4 = index.add %ib, %sd_c4 : index
{ind}    %i68 = index.add %ib, %sd_c68 : index
{ind}    %qid = view.load %sd_q[%i4] : view<132xi32> -> i32
{ind}    %qpb = view.load %sd_q[%i68] : view<132xi32> -> i32
{ind}    %qp = scalar.bitcast %qpb : i32 to f32
{ind}    %same = scalar.cmpi eq, %qid, %id : i32
{ind}    %qs = scalar.addf %qa, %qp : f32
{ind}    %qn2 = scf.select %same, %qs, %qa : f32
{ind}    scf.yield %qn2 : f32
{ind}  }}
"""


def verify_select(head_text, q_off):
    """g_head_select_v: g_head_select (gen_llm.head()) plus the standard acceptance of a sampled row with flags bit 64."""
    t = head_text.replace('export("g_head_select") @g_head_select(', 'export("g_head_select_v") @g_head_select_v(')
    sig = "%partials: buffer, %logits: buffer, %outputs: buffer) {"
    assert t.count(sig) == 1
    t = t.replace(sig, "%partials: buffer, %logits: buffer, %outputs: buffer, %origins: buffer, %arena: buffer) {")
    anchor = "        %sampled = scf.select %unset_final, %fallback, %picked : i32\n        scf.yield %sampled : i32\n"
    assert t.count(anchor) == 1, "g_head_select changed: the sampled draw's end is not where draft.accept.standard expects"
    I = "          "
    res_body = (_q_of(I) + f"""{I}  %pr = scalar.divf %w, %kept_total : f32
{I}  %dif = scalar.subf %pr, %qv : f32
{I}  %pos_dif = scalar.maxnumf %dif, %zero_f : f32
{I}  %rv = scf.select %inc, %pos_dif, %zero_f : f32
""")
    std = f"""        %sampled = scf.select %unset_final, %fallback, %picked : i32
        // draft.accept.standard (gen_spec_std.py): flags bit 64 = this row verifies a sampled draft whose q is in the row's slot.
        %sd_true = scalar.constant true : i1
        %sd_false = scalar.constant false : i1
        %sd_bit = scalar.constant 64 : i32
        %sd_bits = scalar.andi %flags, %sd_bit : i32
        %sd_on = scalar.cmpi ne, %sd_bits, %c0_i32 : i32
        %final = scf.if %sd_on -> (i32) {{
          %sd_row32 = view.load %packets[%span, 3] : view<[%spans]x9xi32> -> i32
          %sd_j32 = scalar.subi %length32, %c1_i32 : i32
          %sd_j_b = scalar.assume %sd_j32 [range(%sd_j32, 0, {Q_ROUNDS - 1})] : i32
          %sd_j = index.cast %sd_j_b : i32 to index
{_q_record("sd", "%origins", "%arena", "%sd_row32", "%sd_j", q_off, "          ")}          %sd_qpos = view.load %sd_q[0] : view<132xi32> -> i32
          %sd_x = view.load %sd_q[1] : view<132xi32> -> i32
          %sd_qxb = view.load %sd_q[2] : view<132xi32> -> i32
          %sd_qx = scalar.bitcast %sd_qxb : i32 to f32
          %sd_qn = view.load %sd_q[3] : view<132xi32> -> i32
          %sd_c64 = scalar.constant 64 : i32
          %sd_pos_ok = scalar.cmpi eq, %sd_qpos, %position : i32
          %sd_n_lo = scalar.cmpi sgt, %sd_qn, %c0_i32 : i32
          %sd_n_hi = scalar.cmpi sle, %sd_qn, %sd_c64 : i32
          %sd_qx_ok = scalar.cmpf ogt, %sd_qx, %zero_f : f32
          %sd_f1 = scalar.andi %sd_pos_ok, %sd_n_lo : i1
          %sd_f2 = scalar.andi %sd_f1, %sd_n_hi : i1
          %sd_fresh = scalar.andi %sd_f2, %sd_qx_ok : i1
          %sd_out = scf.if %sd_fresh -> (i32) {{
            %sd_qn_b = scalar.assume %sd_qn [range(%sd_qn, 1, 64)] : i32
            %sd_qn_i = index.cast %sd_qn_b : i32 to index
            %sd_c4 = index.constant 4 : index
            %sd_c68 = index.constant 68 : index
            // p(x) * kept_total: x's weight when it is a kept candidate (0 otherwise)
{_kept_loop("sdp", '''              %is_x = scalar.cmpi eq, %id, %sd_x : i32
              %hit = scalar.andi %inc, %is_x : i1
              %n_pw = scf.select %hit, %w, %pw : f32
''', [("pw", "%zero_f", "f32")], "            ")}            %sd_seed2c = scalar.constant {ACCEPT_SALT} : i32
            %sd_seed2 = scalar.xori %seed, %sd_seed2c : i32
{hash_u("sda", "%sd_seed2", "%position", "            ")}            %sd_lhs0 = scalar.mulf %sda_u, %sd_qx : f32
            %sd_lhs = scalar.mulf %sd_lhs0, %kept_total : f32
            %sd_accept = scalar.cmpf olt, %sd_lhs, %sdp_pw : f32
            %sd_tok = scf.if %sd_accept -> (i32) {{
              scf.yield %sd_x : i32
            }} else {{
              // residual max(0, p - q) over the kept candidates (q is 0 outside its record), drawn with the row's usual uniform
{_kept_loop("sdr", res_body + f'''{I}  %n_rt = scalar.addf %rt, %rv : f32
''', [("rt", "%zero_f", "f32")], "              ")}              %sd_rtarget = scalar.mulf %u, %sdr_rt : f32
{_kept_loop("sdc", res_body + f'''{I}  %cum = scalar.addf %ct, %rv : f32
{I}  %unset = scalar.cmpi eq, %cp, %big : i32
{I}  %pos_rv = scalar.cmpf ogt, %rv, %zero_f : f32
{I}  %over = scalar.cmpf ogt, %cum, %sd_rtarget : f32
{I}  %h1 = scalar.andi %unset, %pos_rv : i1
{I}  %take = scalar.andi %h1, %over : i1
{I}  %n_ct = scalar.addf %cum, %zero_f : f32
{I}  %n_cp = scf.select %take, %id, %cp : i32
''', [("ct", "%zero_f", "f32"), ("cp", "%big", "i32")], "              ")}              %sd_none = scalar.cmpi eq, %sdc_cp, %big : i32
              %sd_rtok = scf.select %sd_none, %sampled, %sdc_cp : i32
              scf.yield %sd_rtok : i32
            }}
            scf.yield %sd_tok : i32
          }} else {{
            scf.yield %sampled : i32
          }}
          scf.yield %sd_out : i32
        }} else {{
          scf.yield %sampled : i32
        }}
        scf.yield %final : i32
"""
    return t.replace(anchor, std)


def sample_kernel(n, split, base, q_off, eos_text):
    """g_head_sample_p: the sampled draft of each sampled draft row from the proposal head's N partials ([spans] x N x 2 i32:
    value bits, row), row -> token as g_head_select_p maps it; q into the target slot's record `round`."""
    return f"""
// draft.accept.standard: sampled MTP drafts x ~ q over the proposal head's top candidates, q kept for the verifier.
kernel.def export("g_head_sample_p") @g_head_sample_p(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%spans_arg: index, %round_arg: index, %metadata: buffer, %partials: buffer, %outputs: buffer, %origins: buffer, %arena: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %round = index.assume %round_arg [range(%round_arg, 0, {Q_ROUNDS - 1})] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c16 = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %n = index.constant {n} : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c32_i32 = scalar.constant 32 : i32
  %c64_i32 = scalar.constant 64 : i32
  %zero_f = scalar.constant 0.0 : f32
  %one_f = scalar.constant 1.0 : f32
  %neg_inf = scalar.constant -3.0e38 : f32
  %big = scalar.constant 2147483647 : i32
  %sd_true = scalar.constant true : i1
  %sd_false = scalar.constant false : i1
  %cand_bytes = index.constant 512 : offset
  %cand = buffer.alloca<workgroup> align(16) %cand_bytes : buffer
  %cand_v = buffer.view %cand[%zero] : buffer -> view<64xf32>
  %c256o = index.constant 256 : offset
  %cand_i = buffer.view %cand[%c256o] : buffer -> view<64xi32>
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_bound = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_bound : i32 to index
  %live_span = index.cmp ult, %span, %count : index
  scf.if %live_span {{
    %packets = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
    %flags = view.load %packets[%span, 6] : view<[%spans]x9xi32> -> i32
    %bits = scalar.andi %flags, %c1_i32 : i32
    %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
    %temperature_bits = view.load %packets[%span, 2] : view<[%spans]x9xi32> -> i32
    %temperature = scalar.bitcast %temperature_bits : i32 to f32
    %sampled_row = scalar.cmpf ogt, %temperature, %zero_f : f32
    %go = scalar.andi %selected, %sampled_row : i1
    scf.if %go {{
      %first = index.cmp eq, %lane, %c0 : index
      %top_k_raw = view.load %packets[%span, 7] : view<[%spans]x9xi32> -> i32
      %k_set = scalar.cmpi sgt, %top_k_raw, %c0_i32 : i32
      %k_small = scalar.minsi %top_k_raw, %c64_i32 : i32
      %k32 = scf.select %k_set, %k_small, %c64_i32 : i32
      %k_bound = scalar.assume %k32 [range(%k32, 1, 64)] : i32
      %k_all = index.cast %k_bound : i32 to index
      %partial_view = buffer.view %partials[%zero] : buffer -> view<[%spans]x{n}x2xi32>
      // the k largest partials in (value desc, row asc) order: round r takes the best strictly after round r - 1's pick
      %last_v, %last_i, %found = scf.for %r = [%c0 to %k_all step %c1](%pv = %one_f : f32, %pi = %big : i32, %cnt = %c0 : index) -> (f32, i32, index) {{
        %first_round = index.cmp eq, %r, %c0 : index
        %bv, %bi = scf.for %c = [%lane to %n step %c256](%v = %neg_inf : f32, %i = %big : i32) -> (f32, i32) {{
          %cb = index.assume %c [range(%c, 0, {n - 1})] : index
          %xb = view.load %partial_view[%span, %cb, %c0] : view<[%spans]x{n}x2xi32> -> i32
          %id = view.load %partial_view[%span, %cb, %c1] : view<[%spans]x{n}x2xi32> -> i32
          %x = scalar.bitcast %xb : i32 to f32
          %lt = scalar.cmpf olt, %x, %pv : f32
          %eq = scalar.cmpf oeq, %x, %pv : f32
          %after_i = scalar.cmpi sgt, %id, %pi : i32
          %eq_after = scalar.andi %eq, %after_i : i1
          %after0 = scalar.ori %lt, %eq_after : i1
          %after = scalar.ori %after0, %first_round : i1
          %gt = scalar.cmpf ogt, %x, %v : f32
          %eqv = scalar.cmpf oeq, %x, %v : f32
          %lower = scalar.cmpi slt, %id, %i : i32
          %tie_lower = scalar.andi %eqv, %lower : i1
          %better = scalar.ori %gt, %tie_lower : i1
          %take = scalar.andi %after, %better : i1
          %nv = scf.select %take, %x, %v : f32
          %ni = scf.select %take, %id, %i : i32
          scf.yield %nv, %ni : f32, i32
        }}
        %best = kernel.workgroup.reduce<maxnumf> %bv : f32
        %is_best = scalar.cmpf oeq, %bv, %best : f32
        %cid = scf.select %is_best, %bi, %big : i32
        %winner = kernel.workgroup.reduce<minsi> %cid : i32
        %real = scalar.cmpi ne, %winner, %big : i32
        scf.if %first {{
          %rr = index.assume %r [range(%r, 0, 63)] : index
          view.store %best, %cand_v[%rr] : f32, view<64xf32>
          view.store %winner, %cand_i[%rr] : i32, view<64xi32>
        }}
        %c1i = index.constant 1 : index
        %inc_i = scf.select %real, %c1i, %c0 : index
        %cnt2 = index.add %cnt, %inc_i : index
        scf.yield %best, %winner, %cnt2 : f32, i32, index
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.if %first {{
        %k = index.assume %found [range(%found, 0, 64)] : index
        %has = index.cmp ugt, %k, %c0 : index
        scf.if %has {{
        // min_p from the draft's penalty record (flags bit 32; gen_draft._prep_flags copies it), top_p, temperature: g_head_select's rules
        %pen_bits = scalar.andi %flags, %c32_i32 : i32
        %penalized = scalar.cmpi ne, %pen_bits, %c0_i32 : i32
        %min_p = scf.if %penalized -> (f32) {{
          %c40 = index.constant 40 : offset
          %c16b = index.constant 16 : offset
          %pa0 = index.scale %count, %c40 : index, offset -> offset
          %pa1 = index.add %c16, %pa0 : offset
          %pa2 = index.scale %span, %c16b : index, offset -> offset
          %pa = index.add %pa1, %pa2 : offset
          %pv4 = buffer.view %metadata[%pa] : buffer -> view<4xf32>
          %mp = view.load %pv4[3] : view<4xf32> -> f32
          scf.yield %mp : f32
        }} else {{
          scf.yield %zero_f : f32
        }}
        %min_p_on = scalar.cmpf ogt, %min_p, %zero_f : f32
        %log_min_p_value = scalar.logf<afn> %min_p : f32
        %log_min_p = scf.select %min_p_on, %log_min_p_value, %neg_inf : f32
        %top_p_bits = view.load %packets[%span, 5] : view<[%spans]x9xi32> -> i32
        %top_p_raw = scalar.bitcast %top_p_bits : i32 to f32
        %p_ok = scalar.cmpf ogt, %top_p_raw, %zero_f : f32
        %p_low = scalar.minnumf %top_p_raw, %one_f : f32
        %top_p = scf.select %p_ok, %p_low, %one_f : f32
        %inv_t = scalar.divf %one_f, %temperature : f32
        %m = view.load %cand_v[0] : view<64xf32> -> f32
        %total = scf.for %r = [%c0 to %k step %c1](%acc = %zero_f : f32) -> (f32) {{
          %rr = index.assume %r [range(%r, 0, 63)] : index
          %l = view.load %cand_v[%rr] : view<64xf32> -> f32
          %d = scalar.subf %l, %m : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
          %next = scalar.addf %acc, %w : f32
          scf.yield %next : f32
        }}
        %mass = scalar.mulf %top_p, %total : f32
{_kept_loop("kp", '''          %kc1 = index.constant 1 : index
          %kinc = scf.select %inc, %kc1, %c0 : index
          %n_kn = index.add %kn, %kinc : index
''', [("kn", "%c0", "index")], "        ")}        // integer masses of 2^-24 over the kept prefix; the top candidate takes the remainder so they sum to 1
        %units = scalar.constant 16777216.0 : f32
        %units_i = scalar.constant 16777216 : i32
        %kept = index.assume %kp_kn [range(%kp_kn, 1, 64)] : index
        %msum = scf.for %r = [%c0 to %kept step %c1](%ms = %c0_i32 : i32) -> (i32) {{
          %rr = index.assume %r [range(%r, 0, 63)] : index
          %l = view.load %cand_v[%rr] : view<64xf32> -> f32
          %d = scalar.subf %l, %m : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
          %fr = scalar.divf %w, %kp_acc : f32
          %fu = scalar.mulf %fr, %units : f32
          %mi = scalar.fptoui %fu : f32 to i32
          %ms2 = scalar.addi %ms, %mi : i32
          scf.yield %ms2 : i32
        }}
        %rest = scalar.subi %units_i, %msum : i32
        %start32 = view.load %packets[%span, 1] : view<[%spans]x9xi32> -> i32
        %length32 = view.load %packets[%span, 0] : view<[%spans]x9xi32> -> i32
        %position = scalar.addi %start32, %length32 : i32
        %seed = view.load %packets[%span, 8] : view<[%spans]x9xi32> -> i32
        %dsalt = scalar.constant {DRAFT_SALT} : i32
        %dseed = scalar.xori %seed, %dsalt : i32
{hash_u("dr", "%dseed", "%position")}        %row32 = view.load %packets[%span, 3] : view<[%spans]x9xi32> -> i32
{_q_record("sd", "%origins", "%arena", "%row32", "%round", q_off, "        ")}        %split = scalar.constant {split} : i32
        %shift = scalar.constant {base - split} : i32
        %c4 = index.constant 4 : index
        %c68 = index.constant 68 : index
        %scale = scalar.constant 5.9604644775390625e-08 : f32
        %pick_row, %pick_mass, %cum_end = scf.for %r = [%c0 to %kept step %c1](%pr = %big : i32, %pm = %c0_i32 : i32, %cu = %c0_i32 : i32) -> (i32, i32, i32) {{
          %rr = index.assume %r [range(%r, 0, 63)] : index
          %l = view.load %cand_v[%rr] : view<64xf32> -> f32
          %row = view.load %cand_i[%rr] : view<64xi32> -> i32
          %d = scalar.subf %l, %m : f32
          %ds = scalar.mulf %d, %inv_t : f32
          %w = scalar.expf<afn> %ds : f32
          %fr = scalar.divf %w, %kp_acc : f32
          %fu = scalar.mulf %fr, %units : f32
          %mi0 = scalar.fptoui %fu : f32 to i32
          %top = index.cmp eq, %r, %c0 : index
          %mi1 = scalar.addi %mi0, %rest : i32
          %mi = scf.select %top, %mi1, %mi0 : i32
          %in_tail = scalar.cmpi sge, %row, %split : i32
          %moved = scalar.addi %row, %shift : i32
          %tok = scf.select %in_tail, %moved, %row : i32
          %i4 = index.add %rr, %c4 : index
          %i68 = index.add %rr, %c68 : index
          %mf = scalar.uitofp %mi : i32 to f32
          %qp = scalar.mulf %mf, %scale : f32
          %qpb = scalar.bitcast %qp : f32 to i32
          view.store %tok, %sd_q[%i4] : i32, view<132xi32>
          view.store %qpb, %sd_q[%i68] : i32, view<132xi32>
          %cu2 = scalar.addi %cu, %mi : i32
          %unset = scalar.cmpi eq, %pr, %big : i32
          %under = scalar.cmpi ult, %dr_u24, %cu2 : i32
          %take = scalar.andi %unset, %under : i1
          %npr = scf.select %take, %tok, %pr : i32
          %npm = scf.select %take, %mi, %pm : i32
          scf.yield %npr, %npm, %cu2 : i32, i32, i32
        }}
        %pmf = scalar.uitofp %pick_mass : i32 to f32
        %qx = scalar.mulf %pmf, %scale : f32
        %qxb = scalar.bitcast %qx : f32 to i32
        %kept32 = index.cast %kept : index to i32
        view.store %position, %sd_q[0] : i32, view<132xi32>
        view.store %pick_row, %sd_q[1] : i32, view<132xi32>
        view.store %qxb, %sd_q[2] : i32, view<132xi32>
        view.store %kept32, %sd_q[3] : i32, view<132xi32>
        %winner = scalar.addi %pick_row, %c0_i32 : i32
        %eos = view.load %header[1] : view<4xi32> -> i32
{eos_text}
        %result = buffer.view %outputs[%zero] : buffer -> view<[%spans]xi32>
        view.store %token, %result[%span] : i32, view<[%spans]xi32>
        }}
      }}
    }}
  }}
  kernel.return
}}
"""


def propose_wiring(program):
    """After the propose program's g_head_select_p / _pg: g_head_sample_p over the same partials, into the same proposals."""
    import re
    m = re.search(r"command\.def public @llm_mtp_propose\(\).*?\n\}\n", program, re.S)
    assert m, "draft.accept.standard: no MTP propose program"
    p = m.group(0)
    sel = re.search(r"(?m)^(\s*)kernel\.launch @g_head_select_pg?\[(%\w+)\]\((%\w+), (%\w+), (%\w+), (%\w+), (%\w+)\)[^\n]*\n", p)
    assert sel and len(re.findall(r"kernel\.launch @g_head_select_pg?\[", p)) == 1, "draft.accept.standard: one proposal select expected"
    for v in ("%round", "%target_origins", "%target_state"):
        assert re.search(re.escape(v) + r"\b", p), f"draft.accept.standard: {v} not in the propose program"
    ind, sp, a_sp, meta, part, _logits, out = sel.groups()
    line = (f"{ind}kernel.launch @g_head_sample_p[{sp}]({a_sp}, %round, {meta}, {part}, {out}, %target_origins, %target_state) : "
            "[index](index, index, buffer, buffer, buffer, buffer, buffer)\n")
    p2 = p[:sel.end()] + line + p[sel.end():]
    return program[:m.start()] + p2 + program[m.end():]


def verify_wiring(program):
    """@llm_verify's g_head_select becomes g_head_select_v with the target's origins and state."""
    import re
    m = re.search(r"command\.def public @llm_verify\(\).*?\n\}\n", program, re.S)
    assert m, "draft.accept.standard: no @llm_verify"
    p = m.group(0)
    pat = re.compile(r"kernel\.launch @g_head_select\[(%\w+)\]\(([^)]*)\) : \[index\]\(([^)]*)\)")
    assert len(pat.findall(p)) == 1, "draft.accept.standard: one g_head_select in @llm_verify expected"
    for v in ("%origins", "%arena"):
        assert re.search(re.escape(v) + r"\b", p), f"draft.accept.standard: {v} not in @llm_verify"
    p2 = pat.sub(lambda g: f"kernel.launch @g_head_select_v[{g.group(1)}]({g.group(2)}, %origins, %arena) : [index]({g.group(3)}, buffer, buffer)", p)
    return program[:m.start()] + p2 + program[m.end():]

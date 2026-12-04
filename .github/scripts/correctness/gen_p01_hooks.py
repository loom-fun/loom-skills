"""P0.1 / P1.1 test and readback hooks for speculative decoding & KLD verification (off by default).

All hooks are gated by build-time env switches so the default build is byte-for-byte IR-identical:
  DRAFT_FORCE=garbage|replay  Force drafter proposals in @llm_dflash_propose (garbage hash or per-request debug_proposals)
  VERIFY_LOGITS=1             Export all depth+1 verified rows (f32 + (valid, abs_pos, row, committed) tags) in @llm_verify
  DRAFT_LOGITS=1              Export drafter top-64 (ids, logits) + logsumexp + proposed_id in @llm_dflash_propose
  P11_LOGITS=1                All-position / scored prefill logits ("logits": {"positions": "scored"|"all"}) + "forced_tokens"
  P01_HOOKS=1                 Convenience umbrella enabling VERIFY_LOGITS=1, DRAFT_LOGITS=1, P11_LOGITS=1 together.

See kit/P01_HOOKS.md for exact binary layouts of GPU allocations 5 (outputs), 6 (carry), and 8 (results).
"""
import os

# Flag bits packed inside the request's sampling record top_k word (bits 0..27 = k):
LOGITS_FLAG = 1 << 30         # existing kit/LOGITS.md bit: "logits": true or {"positions": ...}
PREFILL_LOGITS_FLAG = 1 << 29  # P1.1: export prefill positions (scored or all)
PREFILL_ALL_FLAG = 1 << 28     # P1.1: 1 = all positions [0..len-1], 0 = scored [len/2..len-1]

# Allocation 8 (%results) verify-logits layout (under VERIFY_LOGITS=1 and card llm.logits=true):
VERIFY_META_OFF = 1048576                 # 1 MiB (past span_capacity * 84 B results banks)
VERIFY_SAMP_OFF = VERIFY_META_OFF + 32768 # 1,081,344 B: [slots * width] i32 exact GPU-sampled token IDs
VERIFY_META_BYTES = 65536                 # up to 2048 rows x 16 B tag + sampled IDs
VERIFY_DATA_OFF = VERIFY_META_OFF + VERIFY_META_BYTES  # 1,114,112 B: [slot * width + row, CHUNKS * 128] f32

# Allocation 6 (%carry) draft top-64 + logsumexp record layout (under DRAFT_LOGITS=1 and card llm.logits=true):
DRAFT_REC_WORDS = 136                     # 8 header + 64 ids + 64 f32 logits = 544 B/step (16-B aligned)
DRAFT_REC_BYTES = DRAFT_REC_WORDS * 4     # 544 B
DRAFT_STEPS_MAX = 7                       # BS - 1 = 7

# Allocation 5 (%outputs) P1.1 prefill header offset (inside the unused [16384..32768) gap before LOGITS_OFFSET=32768):
P11_HDR_OFF = 16384                       # 4 x i32: [magic=0x5031314C, n_rows, first_pos, mode]

# Per-request control_state extensions (only allocated when DRAFT_FORCE=replay or P11_LOGITS=1):
MAX_DEBUG_TOKS = 512                      # up to 512 forced/replay token IDs per resident row (2052 B/row)


def _flag(name):
    if os.environ.get("P01_HOOKS", "0").strip().lower() not in ("", "0", "false", "no", "off"):
        return True
    return os.environ.get(name, "0").strip().lower() not in ("", "0", "false", "no", "off")


def draft_force_mode():
    v = os.environ.get("DRAFT_FORCE", "").strip().lower()
    assert v in ("", "0", "off", "garbage", "replay"), f"DRAFT_FORCE must be garbage|replay (got {v!r})"
    return "" if v in ("", "0", "off") else v


def verify_logits_on():
    return _flag("VERIFY_LOGITS")


def draft_logits_on():
    return _flag("DRAFT_LOGITS")


def p11_logits_on():
    return _flag("P11_LOGITS")


def any_hooks_on():
    return bool(draft_force_mode() or verify_logits_on() or draft_logits_on() or p11_logits_on())


def emit_draft_force_ir(mode, V, BS):
    """Return Loom IR overriding %token right before committing to %prev_tok and %target_tokens."""
    if mode == "garbage":
        # Deterministic Murmur3 hash(seed, start32 + step) mod (V - 1), never emitting %eos.
        return f"""      %df_st = view.load %packets[%span, 1] : view<[%spans]x9xi32> -> i32
      %df_sd = view.load %packets[%span, 8] : view<[%spans]x9xi32> -> i32
      %df_step32 = index.cast %step : index to i32
      %df_pos = scalar.addi %df_st, %df_step32 : i32
      %df_g = scalar.constant -1640531527 : i32
      %df_ma = scalar.constant -2048144789 : i32
      %df_mb = scalar.constant 2146121005 : i32
      %df_mc = scalar.constant -2073254261 : i32
      %df_c15 = scalar.constant 15 : i32
      %df_c16 = scalar.constant 16 : i32
      %df_h0 = scalar.muli %df_sd, %df_g : i32
      %df_p0 = scalar.muli %df_pos, %df_ma : i32
      %df_h1 = scalar.xori %df_h0, %df_p0 : i32
      %df_s1 = scalar.shrui %df_h1, %df_c16 : i32
      %df_h2 = scalar.xori %df_h1, %df_s1 : i32
      %df_h3 = scalar.muli %df_h2, %df_mb : i32
      %df_s2 = scalar.shrui %df_h3, %df_c15 : i32
      %df_h4 = scalar.xori %df_h3, %df_s2 : i32
      %df_h5 = scalar.muli %df_h4, %df_mc : i32
      %df_s3 = scalar.shrui %df_h5, %df_c16 : i32
      %df_h6 = scalar.xori %df_h5, %df_s3 : i32
      %df_c7f = scalar.constant 2147483647 : i32
      %df_posh = scalar.andi %df_h6, %df_c7f : i32
      %df_v = scalar.constant {V - 1} : i32
      %df_raw = scalar.remui %df_posh, %df_v : i32
      %df_is_eos = scalar.cmpi eq, %df_raw, %eos : i32
      %df_alt = scalar.addi %df_raw, %c1_i32 : i32
      %token = scf.select %df_is_eos, %df_alt, %df_raw : i32
"""
    if mode == "replay":
        # Host @encode_epoch pre-filled target_tokens[dst_idx] with debug_proposals[pos] (or -1 if none).
        return """      %df_forced = scf.if %in_t -> (i32) {
        %df_v = view.load %ids_flat[%dst_idx] : view<[%n_ids]xi32> -> i32
        scf.yield %df_v : i32
      } else {
        %df_m1 = scalar.constant -1 : i32
        scf.yield %df_m1 : i32
      }
      %df_has = scalar.cmpi sge, %df_forced, %c0_i32 : i32
      %token = scf.select %df_has, %df_forced, %token_orig : i32
"""
    return ""


def emit_verify_logits_kernel(V, CHUNKS, _SC=0, _LS=1):
    """Export ALL verified rows (depth+1 rows per flagged span) from %vlogits into %results (allocation 8).
    Tag per row at VERIFY_META_OFF + (span * width + j) * 16: [valid=1, abs_pos=start32+j, j, committed].
    F32 logits at VERIFY_DATA_OFF + (span * width + j) * CHUNKS * 512."""
    sc = ""
    if _SC:
        sc = (f"        %sc_k = scalar.constant {float(_LS) / float(_SC)} : f32\n"
              f"        %sc_y = scalar.mulf %x, %sc_k : f32\n        %sc_y2 = scalar.addf %sc_y, %sc_y : f32\n"
              f"        %sc_e = scalar.expf<afn> %sc_y2 : f32\n        %sc_one = scalar.constant 1.0 : f32\n"
              f"        %sc_two = scalar.constant 2.0 : f32\n        %sc_d = scalar.addf %sc_e, %sc_one : f32\n"
              f"        %sc_q = scalar.divf %sc_two, %sc_d : f32\n        %sc_t = scalar.subf %sc_one, %sc_q : f32\n"
              f"        %sc_cap = scalar.constant {float(_SC)} : f32\n        %sc_v = scalar.mulf %sc_t, %sc_cap : f32\n"
              f"        %in_vocab = index.cmp ult, %column, %vocab : index\n        %value = scf.select %in_vocab, %sc_v, %x : f32\n")
    value = "%value" if _SC else "%x"
    return f"""
kernel.def export("g_verify_logits_export") @g_verify_logits_export(%rows: index) {{
  %c1 = index.constant 1 : index
  %chunks = index.constant {CHUNKS} : index
  %c128 = index.constant 128 : index
  kernel.launch.config workgroups(%rows, %chunks, %c1) workgroup_size(%c128, %c1, %c1) : index
}} launch(%spans_arg: index, %rows_arg: index, %slots: index, %width_arg: index, %metadata: buffer, %rows_meta: buffer, %vlogits: buffer, %predictions: buffer, %results: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %rows = index.assume %rows_arg [range(%rows_arg, 1, 65536)] : index
  %width = index.assume %width_arg [range(%width_arg, 1, 8)] : index
  %row_id = kernel.workgroup.id<x> : index
  %r = index.assume %row_id [lt(%row_id, %rows)] : index
  %chunk_id = kernel.workgroup.id<y> : index
  %chunk = index.assume %chunk_id [range(%chunk_id, 0, {CHUNKS - 1})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 127)] : index
  %zero = index.constant 0 : offset
  %c16 = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c128 = index.constant 128 : index
  %vocab = index.constant {V} : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %flag = scalar.constant {LOGITS_FLAG} : i32
  %rhdr = buffer.view %rows_meta[%zero] : buffer -> view<4xi32>
  %rcnt32 = view.load %rhdr[0] : view<4xi32> -> i32
  %rcnt_b = scalar.assume %rcnt32 [range(%rcnt32, 0, 65536)] : i32
  %rcnt = index.cast %rcnt_b : i32 to index
  %live = index.cmp ult, %r, %rcnt : index
  scf.if %live {{
    %rpk = buffer.view %rows_meta[%c16] : buffer -> view<[%rows]x9xi32>
    %flags = view.load %rpk[%r, 6] : view<[%rows]x9xi32> -> i32
    %sel_b = scalar.andi %flags, %c1_i32 : i32
    %sel = scalar.cmpi ne, %sel_b, %c0_i32 : i32
    %topk = view.load %rpk[%r, 7] : view<[%rows]x9xi32> -> i32
    %wb = scalar.andi %topk, %flag : i32
    %wanted = scalar.cmpi ne, %wb, %c0_i32 : i32
    %do0 = scalar.andi %sel, %wanted : i1
    %max_out = index.mul %slots, %width : index
    %fits = index.cmp ult, %r, %max_out : index
    %export = scalar.andi %do0, %fits : i1
    scf.if %export {{
      %ro = index.assume %r [lt(%r, %max_out)] : index
      %base = index.mul %chunk, %c128 : index
      %column = index.add %base, %lane : index
      %lv = buffer.view %vlogits[%zero] : buffer -> view<[%rows]x{CHUNKS * 128}xf32>
      %x = view.load %lv[%r, %column] : view<[%rows]x{CHUNKS * 128}xf32> -> f32
{sc}      %doff = index.constant {VERIFY_DATA_OFF} : offset
      %ov = buffer.view %results[%doff] : buffer -> view<[%max_out]x{CHUNKS * 128}xf32>
      view.store {value}, %ov[%ro, %column] : f32, view<[%max_out]x{CHUNKS * 128}xf32>
      %is_c0 = index.cmp eq, %chunk, %c0 : index
      %is_l0 = index.cmp eq, %lane, %c0 : index
      %wr_tag = scalar.andi %is_c0, %is_l0 : i1
      scf.if %wr_tag {{
        // Recover span index (r / width) & row within span (len32 - 1), and committed from results[span, 0]
        %len32 = view.load %rpk[%r, 0] : view<[%rows]x9xi32> -> i32
        %st32 = view.load %rpk[%r, 1] : view<[%rows]x9xi32> -> i32
        %j32 = scalar.subi %len32, %c1_i32 : i32
        %abs_pos = scalar.addi %st32, %j32 : i32
        %sp_i = index.div %r, %width : index
        %sp_b = index.assume %sp_i [lt(%sp_i, %spans)] : index
        %resv = buffer.view %results[%zero] : buffer -> view<[%spans]x10xi32>
        %consumed = view.load %resv[%sp_b, 0] : view<[%spans]x10xi32> -> i32
        %is_comm = scalar.cmpi slt, %j32, %consumed : i32
        %comm32 = scalar.extui %is_comm : i1 to i32
        %moff = index.constant {VERIFY_META_OFF} : offset
        %mv = buffer.view %results[%moff] : buffer -> view<[%max_out]x4xi32>
        view.store %c1_i32, %mv[%ro, 0] : i32, view<[%max_out]x4xi32>
        view.store %abs_pos, %mv[%ro, 1] : i32, view<[%max_out]x4xi32>
        view.store %j32, %mv[%ro, 2] : i32, view<[%max_out]x4xi32>
        view.store %comm32, %mv[%ro, 3] : i32, view<[%max_out]x4xi32>
        %pv_s = buffer.view %predictions[%zero] : buffer -> view<[%rows]xi32>
        %samp_id = view.load %pv_s[%r] : view<[%rows]xi32> -> i32
        %soff = index.constant {VERIFY_SAMP_OFF} : offset
        %sv = buffer.view %results[%soff] : buffer -> view<[%max_out]xi32>
        view.store %samp_id, %sv[%ro] : i32, view<[%max_out]xi32>
      }}
    }}
  }}
  kernel.return
}}
"""

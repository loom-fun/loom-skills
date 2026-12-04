"""QSA (quick sparse attention, llama.cpp qwen4exp) for the generic generator's paged-KV attention layers.

llama.cpp src/models/qwen4exp.cpp (build_qsa_sel, build_attn_qsa) and src/llama-memory-hybrid-idx.cpp (set_input_kpool):
  * an indexer cache keeps, per cell, the raw indexer key k = x . Wk (index_k_proj, F16 in the cache) and, in the row of a
    block's LAST member, the block's pooled key: the mean of the block's KP (compress ratio, 4) raw keys (summed in member
    order, then x 1/KP), RMSNorm (index_k_norm), RoPE at the block's FIRST member's position, F16;
  * the indexer query q = RMSNorm_per_head(x . Wq) (index_q_norm), RoPE at the token's position (IH heads x ID dims);
  * a token at rank r (its position: one sequence per row, positions from 0) sees the blocks that end at or before it,
    nv = (r + 1) // KP of them, scored  sum_h ReLU(q_h . k_b) / sqrt(ID)  (the lightning indexer with every head weight
    1/sqrt(ID)); the top TOPB = top_k / KP blocks plus the open tail ((r + 1) % KP cells: r, r - 1, ...) are attended
    with ordinary softmax attention (scale 1/sqrt(head_dim)), sigmoid output gate as the dense path;
  * nv <= TOPB (r < NSEL = KP * TOPB + KP - 1, 2051 at top_k 2048) keeps every block: QSA is the dense attention there.

This module is a no-op below NSEL: the generic dense kernels attend every token at r < NSEL (unchanged, bit-identical),
and qsa_plan hands them an info copy (qsa_info) in which the tokens at r >= NSEL are not live; those are attended here.
Ties at the TOPB-th score are broken by the lower block index (llama.cpp's ggml_top_k leaves tie order unspecified: CPU
partial_sort, GPU argsort; a block of exactly equal score is the only place the selections can differ).

Kernels (target-neutral: no WMMA, the same text runs on gfx11 and gfx12; F32 math, F16 caches):
  qsa_plan            per pass: qsa_info, the sparse token lists (all / short-run split-K / long-run whole) and counts
  qsa_index_k         raw indexer keys of every live token into the indexer cache (BF16 Wk, F32 activations)
  qsa_index_pool      pooled keys of the blocks this pass completes (token with (r + 1) % KP == 0)
  qsa_index_q         indexer queries of the sparse tokens (BF16 Wq), listed
  qsa_select          per sparse token: norm + RoPE of q, scores of all visible blocks, exact top-TOPB (radix select on
                      the score bits, earliest ties), the selected block indices in ascending order; persistent, listed
  qsa_attend_split    short runs (decode, verify; < 9 consecutive positions of one row in the pass, gen_llm's rule):
                      split-K (S splits of the TOPB + 1 units: TOPB blocks + the tail) into partials
  qsa_attend_combine  the splits, gate
  qsa_attend_whole    long runs (prefill): one workgroup per (token, KV head), gated output
A token's attention path depends only on its own run, so drafted == undrafted (both decode-run) stays bit-identical.

Arena: the indexer rows live in extra planes of the paged-KV arena, two QSA layers per plane (pool x POS_BYTES each):
row (qsa slot j, session row, position) = kv_offset(row, position, plane = IPLANE0 + j // 2) + (j % 2) * IROW, holding
raw F16[ID] then pooled F16[ID] (IROW = 4 * ID bytes = 512 at ID 128; 2 * IROW <= POS_BYTES).
"""
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = 16      # split-K splits of qsa_attend_split (every short-run token: fixed, so its result never depends on the pass)
MAX_T = 8192     # tokens of a pass (gen_llm's %tokens bound)
MAX_CTX = 262144


class Geo:
    """The QSA geometry of a model: cfg (inspect_gguf.py llm_config.json) with gen_qwen4exp.generic()'s cfg['qsa'] block
    ({compress_ratios, heads, key_length, top_k}), else the GGUF metadata keys in cfg['arch_meta'] or keyword overrides."""

    def __init__(self, cfg, **kw):
        meta = dict(cfg.get("arch_meta") or {})
        q = cfg.get("qsa") or {}
        if q:
            meta.update({"attention.indexer.head_count": q["heads"], "attention.indexer.key_length": q["key_length"],
                         "attention.indexer.top_k": q["top_k"]})
            kw.setdefault("kpool", q["compress_ratios"][0])
            assert len(q["compress_ratios"]) == 1, q
        g = lambda k, d=None: kw.get(k, meta.get(k, d))
        self.H = cfg["hidden"]
        self.QH, self.KVH, self.D = cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
        self.G = self.QH // self.KVH
        self.IH = int(g("attention.indexer.head_count", 4))
        self.ID = int(g("attention.indexer.key_length", 128))
        topk = int(g("attention.indexer.top_k", 2048))
        ratios = [int(r) for r in g("attention.compress_ratios", []) or []]
        kp = sorted({r for r in ratios if r})
        self.KP = kp[0] if kp else int(kw.get("kpool", 4))
        assert len(kp) <= 1, f"QSA layers must share one compress ratio, got {kp}"
        assert self.KP > 1 and topk % self.KP == 0
        self.TOPB = topk // self.KP
        self.NSEL = self.KP * self.TOPB + self.KP - 1        # first position whose visible blocks exceed TOPB
        self.layers = [i for i, r in enumerate(ratios) if r]
        self.RD = int(cfg.get("rope_dims") or self.D)
        self.LAYERS = int(cfg.get("layers") or 64)
        self.THETA = float(cfg["rope_theta"])
        self.EPS = float(cfg["rms_eps"])
        self.SCALE = float(cfg.get("attn_scale") or 0) or self.D ** -0.5
        self.POS_BYTES = self.KVH * self.D * 2
        self.IROW = 4 * self.ID                              # raw F16[ID] | pooled F16[ID]
        assert 2 * self.IROW <= self.POS_BYTES, "two QSA layers per indexer plane"
        assert self.D % 32 == 0 and self.ID % 32 == 0 and self.H % 32 == 0
        assert self.RD % 2 == 0 and self.RD // 2 <= 32 and self.RD <= self.ID, "indexer RoPE: one rotary pair per lane"
        assert self.KP <= 4 and 16 % self.KP == 0, "a block lies in one 16-position page"
        assert (self.IH * self.ID) % 32 == 0 and self.ID % 32 == 0
        self.DL = self.D // 32                               # attention dims per lane
        self.IDL = self.ID // 32                             # indexer dims per lane
        self.NU = self.TOPB + 1                              # attention units: TOPB blocks + the tail
        self.UK = 16 // self.KP * self.KP                    # keys per attention iteration (4 units of KP keys)
        self.UPI = 16 // self.KP                             # units per iteration

    def inv_freq(self):
        """llama.cpp's RoPE frequencies as f32 (ggml-cuda rope: pos * powf(powf(base, -2/n_dims), i))."""
        ts = np.float32(np.power(np.float32(self.THETA), np.float32(-2.0 / self.RD)))
        return [np.float32(np.power(ts, np.float32(i))) for i in range(self.RD // 2)]


# ---------------------------------------------------------------------------------------------------------------------
# helpers


def f(x):
    """An f32 literal that round-trips."""
    return repr(float(np.float32(x)))


def kv_offset_func(geo, name="qsa_kv_offset"):
    """gen_llm.py's paged-KV offset function at this model's bytes per position, renamed."""
    src = open(os.path.join(HERE, "gen_llm.py")).read()
    i = src.index("func.def inline @g_kv_offset(")
    j = src.index("\n}\n", i) + 3
    t = src[i:j]
    import re
    t = re.sub(r"%position_bytes = index.constant \d+ : offset", f"%position_bytes = index.constant {geo.POS_BYTES} : offset", t)
    return t.replace("@g_kv_offset(", f"@{name}(")


def run_func():
    """Whether TOKEN belongs to a run of at least 9 tokens (one row, consecutive positions, live) of the pass, looking 8
    back and 8 forward (gen_llm.py g_run_qualifies): decode and verify runs are shorter, prefill runs longer."""
    sides = []
    for side, op in (("l", "sub"), ("r", "add")):
        room = "%room = index.cmp ule, %k, %btoken : index" if side == "l" else \
            "%far = index.add %btoken, %k : index\n    %room = index.cmp ult, %far, %tokens : index"
        sides.append(f"""  %alive_{side}, %n_{side} = scf.for %k = [%c1 to %c9 step %c1](%alive = %is_live0 : i1, %n = %c0_i32 : i32) -> (i1, i32) {{
    {room}
    %other = index.{op} %btoken, %k : index
    %at_value = scf.select %room, %other, %btoken : index
    %at = index.assume %at_value [lt(%at_value, %tokens)] : index
    %row = view.load %info_view[%at, %c0] : view<[%tokens]x4xi32> -> i32
    %pos = view.load %info_view[%at, %c1] : view<[%tokens]x4xi32> -> i32
    %live = view.load %info_view[%at, %c2] : view<[%tokens]x4xi32> -> i32
    %k32 = index.cast %k : index to i32
    %want = scalar.{op}i %pos0, %k32 : i32
    %same_row = scalar.cmpi eq, %row, %row0 : i32
    %at_pos = scalar.cmpi eq, %pos, %want : i32
    %is_live = scalar.cmpi ne, %live, %c0_i32 : i32
    %a = scalar.andi %same_row, %at_pos : i1
    %b = scalar.andi %a, %is_live : i1
    %c = scalar.andi %b, %room : i1
    %next_alive = scalar.andi %alive, %c : i1
    %step = scf.select %next_alive, %c1_i32, %c0_i32 : i32
    %n_next = scalar.addi %n, %step : i32
    scf.yield %next_alive, %n_next : i1, i32
  }}""")
    return f"""// Whether TOKEN belongs to a run of at least 9 live tokens of one row at consecutive positions in the pass (8 back, 8
// forward, gen_llm.py g_run_qualifies): prefill spans; decode and verify spans (draft depth <= 7) are shorter.
func.def inline @qsa_run_long(%info: buffer, %tokens: index, %token: index) -> (i1) {{
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c9 = index.constant 9 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c8_i32 = scalar.constant 8 : i32
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %btoken = index.assume %token [lt(%token, %tokens)] : index
  %row0 = view.load %info_view[%btoken, %c0] : view<[%tokens]x4xi32> -> i32
  %pos0 = view.load %info_view[%btoken, %c1] : view<[%tokens]x4xi32> -> i32
  %live0 = view.load %info_view[%btoken, %c2] : view<[%tokens]x4xi32> -> i32
  %is_live0 = scalar.cmpi ne, %live0, %c0_i32 : i32
{chr(10).join(sides)}
  %both = scalar.addi %n_l, %n_r : i32
  %long = scalar.cmpi sge, %both, %c8_i32 : i32
  func.return %long : i1
}}
"""


def rope_code(geo, pos_f, ind, pfx):
    """cos/sin of this lane's rotary pair (frequency index = lane, lanes < RD/2) at f32 position POS_F: angle =
    pos * inv_freq[lane] in f32 (llama.cpp's product), reduced by 2 pi with an FMA pair (accurate to ~1e-7 at 262k),
    then cos/sin<afn>. Lanes >= RD/2 get (1, 0). Defines %{pfx}cos, %{pfx}sin."""
    inv = geo.inv_freq()
    t = [f"{ind}%{pfx}iv0 = scalar.constant {f(inv[0])} : f32"]
    for i in range(1, len(inv)):
        t.append(f"{ind}%{pfx}is{i} = index.cmp eq, %lane, %c{i}_l : index\n"
                 f"{ind}%{pfx}ic{i} = scalar.constant {f(inv[i])} : f32\n"
                 f"{ind}%{pfx}iv{i} = scf.select %{pfx}is{i}, %{pfx}ic{i}, %{pfx}iv{i - 1} : f32")
    n = len(inv) - 1
    t.append(f"""{ind}%{pfx}ang = scalar.mulf {pos_f}, %{pfx}iv{n} : f32
{ind}%{pfx}turns = scalar.mulf %{pfx}ang, %inv_two_pi : f32
{ind}%{pfx}turns_h = scalar.addf %{pfx}turns, %half : f32
{ind}%{pfx}ti = scalar.fptosi %{pfx}turns_h : f32 to i32
{ind}%{pfx}tf = scalar.sitofp %{pfx}ti : i32 to f32
{ind}%{pfx}ntf = scalar.negf %{pfx}tf : f32
{ind}%{pfx}red_a = scalar.fmaf %{pfx}ntf, %two_pi_hi, %{pfx}ang : f32
{ind}%{pfx}red = scalar.fmaf %{pfx}ntf, %two_pi_lo, %{pfx}red_a : f32
{ind}%{pfx}cr = scalar.cosf<afn> %{pfx}red : f32
{ind}%{pfx}sr = scalar.sinf<afn> %{pfx}red : f32
{ind}%{pfx}rot = index.cmp ult, %lane, %c_rd2 : index
{ind}%{pfx}cos = scf.select %{pfx}rot, %{pfx}cr, %one_f : f32
{ind}%{pfx}sin = scf.select %{pfx}rot, %{pfx}sr, %zero_f : f32""")
    return "\n".join(t)


def rope_consts(geo, ind="  "):
    two_pi = np.float32(2 * math.pi)
    lo = np.float32(2 * math.pi - float(two_pi))
    return "\n".join([f"{ind}%c{i}_l = index.constant {i} : index" for i in range(1, geo.RD // 2)] + [
        f"{ind}%c_rd2 = index.constant {geo.RD // 2} : index",
        f"{ind}%inv_two_pi = scalar.constant {f(1 / (2 * math.pi))} : f32",
        f"{ind}%two_pi_hi = scalar.constant {f(two_pi)} : f32",
        f"{ind}%two_pi_lo = scalar.constant {f(lo)} : f32",
        f"{ind}%half = scalar.constant 0.5 : f32",
        f"{ind}%one_f = scalar.constant 1.0 : f32",
        f"{ind}%zero_f = scalar.constant 0.0 : f32"])


def head(name, word, grid, args, listed):
    """Kernel header: LISTED reads the workgroup count from word WORD of the counts buffer (indirect dispatch); the _kt
    test copy takes it as a scalar. GRID(count) -> (lines, wx, wy, wz, lanes)."""
    lines, wx, wy, wz, lanes = grid("%count")
    if listed:
        pre = f"""kernel.def export("{name}") @{name}(%count_buffer: buffer) {{
  %origin_c = index.constant 0 : offset
  %counts_c = buffer.view %count_buffer[%origin_c] : buffer -> view<4xi32>
  %word = view.load %counts_c[{word}] : view<4xi32> -> i32
  %bounded = scalar.assume %word [range(%word, 0, {MAX_T})] : i32
  %count = index.cast %bounded : i32 to index"""
    else:
        pre = f"""kernel.def export("{name}_kt") @{name}_kt(%count_arg: index) {{
  %count = index.assume %count_arg [range(%count_arg, 0, {MAX_T})] : index"""
    return f"""{pre}
  %c1 = index.constant 1 : index
  %clanes = index.constant {lanes} : index
{lines}
  kernel.launch.config workgroups({wx}, {wy}, {wz}) workgroup_size(%clanes, %c1, %c1) : index
}} launch({args}) {{"""


def common(ind="  "):
    return f"""{ind}%zero = index.constant 0 : offset
{ind}%c0 = index.constant 0 : index
{ind}%c1 = index.constant 1 : index
{ind}%c2 = index.constant 2 : index
{ind}%c3 = index.constant 3 : index
{ind}%c4 = index.constant 4 : index
{ind}%c15 = index.constant 15 : index
{ind}%c16 = index.constant 16 : index
{ind}%c0_i32 = scalar.constant 0 : i32
{ind}%c1_i32 = scalar.constant 1 : i32"""


def bounds(ind="  "):
    return f"""{ind}%tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
{ind}%context = index.assume %context_arg [range(%context_arg, 16, {MAX_CTX})] : index
{ind}%pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
{ind}%padded_ctx = index.add %context, %c15 : index
{ind}%blocks = index.div %padded_ctx, %c16 : index"""


# ---------------------------------------------------------------------------------------------------------------------
# kernels


def k_plan(geo):
    return f"""// QSA pass plan: qsa_info = info with the tokens at position >= {geo.NSEL} not live (the dense kernels attend the rest,
// unchanged), and those tokens in lists[0] (all), lists[1] (short runs: split-K), lists[2] (long runs: whole), counts
// [all, split, whole, tiles]. Tiles: the aligned 16-token groups (token indices 16 k .. 16 k + 15) of one row at consecutive
// positions, all sparse, listed as [count, first token, ...] for qsa_union / qsa_attend_tiles; their tokens leave the
// whole list. List order is arbitrary (atomics); every result is per token, so order never changes a value.
kernel.def export("qsa_plan") @qsa_plan(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %info: buffer, %qinfo: buffer, %lists: buffer, %counts: buffer, %tiles: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
{common()}
  %c256 = index.constant 256 : index
  %nsel = scalar.constant {geo.NSEL} : i32
  %lds_bytes = index.constant {16 + 4 * (MAX_T // 16)} : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %ctr = buffer.view %lds[%zero] : buffer -> view<4xi32>
  %tq_off = index.constant 16 : offset
  %tq = buffer.view %lds[%tq_off] : buffer -> view<{MAX_T // 16}xi32>
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {{
    view.store %c0_i32, %ctr[%c0] : i32, view<4xi32>
    view.store %c0_i32, %ctr[%c1] : i32, view<4xi32>
    view.store %c0_i32, %ctr[%c2] : i32, view<4xi32>
    view.store %c0_i32, %ctr[%c3] : i32, view<4xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %tiles_view = buffer.view %tiles[%zero] : buffer -> view<[%tokens]xi32>
  %ntile = index.div %tokens, %c16 : index
  %true_c = scalar.constant true : i1
  scf.for %k = [%lane to %ntile step %c256] {{
    %kb = index.assume %k [range(%k, 0, {MAX_T // 16 - 1}), lt(%k, %ntile)] : index
    %t0 = index.mul %kb, %c16 : index
    %tt0 = index.assume %t0 [lt(%t0, %tokens)] : index
    %trow0 = view.load %info_view[%tt0, %c0] : view<[%tokens]x4xi32> -> i32
    %tpos0 = view.load %info_view[%tt0, %c1] : view<[%tokens]x4xi32> -> i32
    %tok = scf.for %i = [%c0 to %c16 step %c1](%a = %true_c : i1) -> (i1) {{
      %ti_v = index.add %t0, %i : index
      %ti = index.assume %ti_v [lt(%ti_v, %tokens)] : index
      %r = view.load %info_view[%ti, %c0] : view<[%tokens]x4xi32> -> i32
      %p = view.load %info_view[%ti, %c1] : view<[%tokens]x4xi32> -> i32
      %lv = view.load %info_view[%ti, %c2] : view<[%tokens]x4xi32> -> i32
      %i32 = index.cast %i : index to i32
      %want = scalar.addi %tpos0, %i32 : i32
      %c_live = scalar.cmpi ne, %lv, %c0_i32 : i32
      %c_far = scalar.cmpi sge, %p, %nsel : i32
      %c_row = scalar.cmpi eq, %r, %trow0 : i32
      %c_pos = scalar.cmpi eq, %p, %want : i32
      %a1 = scalar.andi %a, %c_live : i1
      %a2 = scalar.andi %a1, %c_far : i1
      %a3 = scalar.andi %a2, %c_row : i1
      %a4 = scalar.andi %a3, %c_pos : i1
      scf.yield %a4 : i1
    }}
    %tok_flag = scf.select %tok, %c1_i32, %c0_i32 : i32
    view.store %tok_flag, %tq[%kb] : i32, view<{MAX_T // 16}xi32>
    scf.if %tok {{
      %tslot32 = view.atomic.rmw<addi> %c1_i32, %ctr[%c3] {{ordering = relaxed, scope = workgroup}} : i32, view<4xi32> -> i32
      %tslot_b = scalar.assume %tslot32 [range(%tslot32, 0, {MAX_T // 16 - 1})] : i32
      %tslot_i = index.cast %tslot_b : i32 to index
      %tslot_v = index.add %tslot_i, %c1 : index
      %tslot = index.assume %tslot_v [lt(%tslot_v, %tokens)] : index
      %t0_32 = index.cast %t0 : index to i32
      view.store %t0_32, %tiles_view[%tslot] : i32, view<[%tokens]xi32>
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %qinfo_view = buffer.view %qinfo[%zero] : buffer -> view<[%tokens]x4xi32>
  %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
  scf.for %t = [%lane to %tokens step %c256] {{
    %token = index.assume %t [lt(%t, %tokens)] : index
    %row32 = view.load %info_view[%token, %c0] : view<[%tokens]x4xi32> -> i32
    %pos32 = view.load %info_view[%token, %c1] : view<[%tokens]x4xi32> -> i32
    %live32 = view.load %info_view[%token, %c2] : view<[%tokens]x4xi32> -> i32
    %w3 = view.load %info_view[%token, %c3] : view<[%tokens]x4xi32> -> i32
    %is_live = scalar.cmpi ne, %live32, %c0_i32 : i32
    %far = scalar.cmpi sge, %pos32, %nsel : i32
    %sparse = scalar.andi %is_live, %far : i1
    %dense_live = scf.select %sparse, %c0_i32, %live32 : i32
    view.store %row32, %qinfo_view[%token, %c0] : i32, view<[%tokens]x4xi32>
    view.store %pos32, %qinfo_view[%token, %c1] : i32, view<[%tokens]x4xi32>
    view.store %dense_live, %qinfo_view[%token, %c2] : i32, view<[%tokens]x4xi32>
    view.store %w3, %qinfo_view[%token, %c3] : i32, view<[%tokens]x4xi32>
    scf.if %sparse {{
      %token32 = index.cast %token : index to i32
      %slot32 = view.atomic.rmw<addi> %c1_i32, %ctr[%c0] {{ordering = relaxed, scope = workgroup}} : i32, view<4xi32> -> i32
      %slot_b = scalar.assume %slot32 [range(%slot32, 0, {MAX_T - 1})] : i32
      %slot_i = index.cast %slot_b : i32 to index
      %slot = index.assume %slot_i [lt(%slot_i, %tokens)] : index
      view.store %token32, %list_view[%c0, %slot] : i32, view<3x[%tokens]xi32>
      %long = func.call @qsa_run_long(%info, %tokens, %token) : (buffer, index, index) -> (i1)
      %which = scf.select %long, %c2, %c1 : index
      %tk = index.div %token, %c16 : index
      %tk_in = index.cmp ult, %tk, %ntile : index
      %tk_c_v = scf.select %tk_in, %tk, %c0 : index
      %tk_c = index.assume %tk_c_v [range(%tk_c_v, 0, {MAX_T // 16 - 1})] : index
      %tqv = view.load %tq[%tk_c] : view<{MAX_T // 16}xi32> -> i32
      %tq_set = scalar.cmpi ne, %tqv, %c0_i32 : i32
      %tiled = scalar.andi %tk_in, %tq_set : i1
      %untiled = scalar.xori %tiled, %true_c : i1
      scf.if %untiled {{
        %slot2_32 = view.atomic.rmw<addi> %c1_i32, %ctr[%which] {{ordering = relaxed, scope = workgroup}} : i32, view<4xi32> -> i32
        %slot2_b = scalar.assume %slot2_32 [range(%slot2_32, 0, {MAX_T - 1})] : i32
        %slot2_i = index.cast %slot2_b : i32 to index
        %slot2 = index.assume %slot2_i [lt(%slot2_i, %tokens)] : index
        view.store %token32, %list_view[%which, %slot2] : i32, view<3x[%tokens]xi32>
      }}
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.if %first {{
    %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
    %n0 = view.load %ctr[%c0] : view<4xi32> -> i32
    %n1 = view.load %ctr[%c1] : view<4xi32> -> i32
    %n2 = view.load %ctr[%c2] : view<4xi32> -> i32
    view.store %n0, %counts_view[%c0] : i32, view<4xi32>
    view.store %n1, %counts_view[%c1] : i32, view<4xi32>
    view.store %n2, %counts_view[%c2] : i32, view<4xi32>
    %n3 = view.load %ctr[%c3] : view<4xi32> -> i32
    view.store %n3, %counts_view[%c3] : i32, view<4xi32>
    view.store %n3, %tiles_view[%c0] : i32, view<[%tokens]xi32>
  }}
  kernel.return
}}
"""


def k_proj(geo, kind, listed):
    """x [T, H] f32 . W^T (BF16 [N, H]) in 32-token x 32-column tiles (lane: tokens lt, lt + 16; columns lc, lc + 16).
    kind 'k': every token (grid over %tokens), N = ID, live tokens' F16 results into the indexer cache's raw slot.
    kind 'q': the sparse tokens of lists[0] (indirect), N = IH * ID, F32 rows qraw[token]."""
    N = geo.ID if kind == "k" else geo.IH * geo.ID
    H = geo.H
    NCT = N // 32
    name = "qsa_index_k" if kind == "k" else "qsa_index_q"
    if kind == "k":
        hdr = f"""kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c31 = index.constant 31 : index
  %c32 = index.constant 32 : index
  %cnt = index.constant {NCT} : index
  %clanes = index.constant 256 : index
  %tt_a = index.add %tokens, %c31 : index
  %tt = index.div %tt_a, %c32 : index
  kernel.launch.config workgroups(%cnt, %tt, %c1) workgroup_size(%clanes, %c1, %c1) : index
}} launch(%tokens_arg: index, %context_arg: index, %pool_arg: index, %iplane: index, %ihalf: index, %x: buffer, %w: buffer, %info: buffer, %origins: buffer, %arena: buffer) {{"""
        rows = "%tokens"
    else:
        def grid(c):
            return (f"  %c31 = index.constant 31 : index\n  %c32 = index.constant 32 : index\n  %cnt = index.constant {NCT} : index\n"
                    f"  %tt_a = index.add {c}, %c31 : index\n  %tt = index.div %tt_a, %c32 : index", "%cnt", "%tt", "%c1", 256)
        hdr = head(name, 0, grid, "%tokens_arg: index, %counts: buffer, %lists: buffer, %x: buffer, %w: buffer, %qraw: buffer", listed)
        rows = "%n_rows"
    t = [hdr, f"""  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
{common()}
  %c32 = index.constant 32 : index
  %c33 = index.constant 33 : index
  %c256 = index.constant 256 : index
  %zero_f = scalar.constant 0.0 : f32
  %ct_id = kernel.workgroup.id<x> : index
  %ct = index.assume %ct_id [range(%ct_id, 0, {NCT - 1})] : index
  %tt_id = kernel.workgroup.id<y> : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %lt = index.div %lane, %c16 : index
  %lc = index.rem %lane, %c16 : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>""" if kind == "k" else f"""  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
{common()}
  %c32 = index.constant 32 : index
  %c33 = index.constant 33 : index
  %c256 = index.constant 256 : index
  %zero_f = scalar.constant 0.0 : f32
  %ct_id = kernel.workgroup.id<x> : index
  %ct = index.assume %ct_id [range(%ct_id, 0, {NCT - 1})] : index
  %tt_id = kernel.workgroup.id<y> : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %lt = index.div %lane, %c16 : index
  %lc = index.rem %lane, %c16 : index
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c0] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T})] : i32
  %n_i = index.cast %n_b : i32 to index
  %n_rows = index.min %n_i, %tokens : index
  %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>"""]
    # the token (x row) of tile slot e, valid flag
    def token_of(e, pfx, ind="    "):
        s = f"""{ind}%{pfx}_slot_v = index.madd %tt_id, %c32, {e} : index
{ind}%{pfx}_ok = index.cmp ult, %{pfx}_slot_v, {rows} : index
{ind}%{pfx}_slot_c = scf.select %{pfx}_ok, %{pfx}_slot_v, %c0 : index
{ind}%{pfx}_slot = index.assume %{pfx}_slot_c [lt(%{pfx}_slot_c, %tokens)] : index"""
        if kind == "q":
            s += f"""
{ind}%{pfx}_tok32 = view.load %list_view[%c0, %{pfx}_slot] : view<3x[%tokens]xi32> -> i32
{ind}%{pfx}_tok_b = scalar.assume %{pfx}_tok32 [range(%{pfx}_tok32, 0, {MAX_T - 1})] : i32
{ind}%{pfx}_tok_i = index.cast %{pfx}_tok_b : i32 to index
{ind}%{pfx}_tok_c = scf.select %{pfx}_ok, %{pfx}_tok_i, %c0 : index
{ind}%{pfx}_tok = index.assume %{pfx}_tok_c [lt(%{pfx}_tok_c, %tokens)] : index"""
        else:
            s += f"\n{ind}%{pfx}_tok = index.assume %{pfx}_slot [lt(%{pfx}_slot, %tokens)] : index"
        return s
    t.append(f"""  %lds_bytes = index.constant {2 * 32 * 33 * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %xs = buffer.view %lds[%zero] : buffer -> view<32x33xf32>
  %ws_off = index.constant {32 * 33 * 4} : offset
  %ws = buffer.view %lds[%ws_off] : buffer -> view<32x33xf32>
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{H}xf32>
  %w_view = buffer.view %w[%zero] : buffer -> view<{N}x{H}xbf16>
  %ld_kk = index.rem %lane, %c32 : index
  %ld_r = index.div %lane, %c32 : index
  %lt2 = index.add %lt, %c16 : index
  %lc2 = index.add %lc, %c16 : index""")
    loads = []
    for i in range(4):
        loads.append(f"""    %e{i}_c = index.constant {8 * i} : index
    %e{i} = index.add %ld_r, %e{i}_c : index
{token_of(f"%e{i}", f"x{i}")}
    %kx{i} = index.add %k0, %ld_kk : index
    %xv{i}_raw = view.load %x_view[%x{i}_tok, %kx{i}] : view<[%tokens]x{H}xf32> -> f32
    %xv{i} = scf.select %x{i}_ok, %xv{i}_raw, %zero_f : f32
    view.store %xv{i}, %xs[%e{i}, %ld_kk] : f32, view<32x33xf32>
    %wn{i} = index.madd %ct, %c32, %e{i} : index
    %wn{i}_b = index.assume %wn{i} [range(%wn{i}, 0, {N - 1})] : index
    %wb{i} = view.load %w_view[%wn{i}_b, %kx{i}] : view<{N}x{H}xbf16> -> bf16
    %wf{i} = scalar.extf %wb{i} : bf16 to f32
    view.store %wf{i}, %ws[%e{i}, %ld_kk] : f32, view<32x33xf32>""")
    t.append(f"""  %ck = index.constant {H} : index
  %a00, %a01, %a10, %a11 = scf.for %k0 = [%c0 to %ck step %c32](%s00 = %zero_f : f32, %s01 = %zero_f : f32, %s10 = %zero_f : f32, %s11 = %zero_f : f32) -> (f32, f32, f32, f32) {{
{chr(10).join(loads)}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %r00, %r01, %r10, %r11 = scf.for %kk = [%c0 to %c32 step %c1](%p00 = %s00 : f32, %p01 = %s01 : f32, %p10 = %s10 : f32, %p11 = %s11 : f32) -> (f32, f32, f32, f32) {{
      %xa = view.load %xs[%lt, %kk] : view<32x33xf32> -> f32
      %xb = view.load %xs[%lt2, %kk] : view<32x33xf32> -> f32
      %wa = view.load %ws[%lc, %kk] : view<32x33xf32> -> f32
      %wb = view.load %ws[%lc2, %kk] : view<32x33xf32> -> f32
      %q00 = scalar.fmaf %xa, %wa, %p00 : f32
      %q01 = scalar.fmaf %xa, %wb, %p01 : f32
      %q10 = scalar.fmaf %xb, %wa, %p10 : f32
      %q11 = scalar.fmaf %xb, %wb, %p11 : f32
      scf.yield %q00, %q01, %q10, %q11 : f32, f32, f32, f32
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield %r00, %r01, %r10, %r11 : f32, f32, f32, f32
  }}
  %col_a = index.madd %ct, %c32, %lc : index
  %col_b = index.add %col_a, %c16 : index""")
    for ti, (te, vals) in enumerate((("%lt", ("%a00", "%a01")), ("%lt2", ("%a10", "%a11")))):
        if kind == "k":
            t.append(f"""{token_of(te, f"o{ti}", "  ")}
  %o{ti}_live32 = view.load %info_view[%o{ti}_tok, %c2] : view<[%tokens]x4xi32> -> i32
  %o{ti}_live = scalar.cmpi ne, %o{ti}_live32, %c0_i32 : i32
  %o{ti}_store = scalar.andi %o{ti}_ok, %o{ti}_live : i1
  scf.if %o{ti}_store {{
    %o{ti}_row32 = view.load %info_view[%o{ti}_tok, %c0] : view<[%tokens]x4xi32> -> i32
    %o{ti}_pos32 = view.load %info_view[%o{ti}_tok, %c1] : view<[%tokens]x4xi32> -> i32
    %o{ti}_row_b = scalar.assume %o{ti}_row32 [range(%o{ti}_row32, 0, 2147483646)] : i32
    %o{ti}_row = index.cast %o{ti}_row_b : i32 to index
    %o{ti}_pos_b = scalar.assume %o{ti}_pos32 [range(%o{ti}_pos32, 0, {MAX_CTX - 1})] : i32
    %o{ti}_pos = index.cast %o{ti}_pos_b : i32 to index
    %o{ti}_base = func.call @qsa_kv_offset(%origins, %o{ti}_row, %o{ti}_pos, %blocks, %iplane, %pool) : (buffer, index, index, index, index, index) -> (offset)
    %o{ti}_half = index.scale %ihalf, %irow : index, offset -> offset
    %o{ti}_off = index.add %o{ti}_base, %o{ti}_half : offset
    %o{ti}_raw = buffer.view %arena[%o{ti}_off] : buffer -> view<{geo.ID}xf16>
    %o{ti}_ha = scalar.fptrunc {vals[0]} : f32 to f16
    %o{ti}_hb = scalar.fptrunc {vals[1]} : f32 to f16
    view.store %o{ti}_ha, %o{ti}_raw[%col_a] : f16, view<{geo.ID}xf16>
    view.store %o{ti}_hb, %o{ti}_raw[%col_b] : f16, view<{geo.ID}xf16>
  }}""")
        else:
            t.append(f"""{token_of(te, f"o{ti}", "  ")}
  scf.if %o{ti}_ok {{
    %o{ti}_q = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{N}xf32>
    view.store {vals[0]}, %o{ti}_q[%o{ti}_tok, %col_a] : f32, view<[%tokens]x{N}xf32>
    view.store {vals[1]}, %o{ti}_q[%o{ti}_tok, %col_b] : f32, view<[%tokens]x{N}xf32>
  }}""")
    t.append("  kernel.return\n}\n")
    out = "\n".join(t)
    if kind == "k":
        out = out.replace("  %info_view = buffer.view", f"""  %context = index.assume %context_arg [range(%context_arg, 16, {MAX_CTX})] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %padded_ctx = index.add %context, %c15 : index
  %blocks = index.div %padded_ctx, %c16 : index
  %irow = index.constant {geo.IROW} : offset
  %info_view = buffer.view""", 1)
    return out


def k_pool(geo):
    """Pooled keys of the blocks this pass completes: one wave per token (8 per workgroup); a token whose position closes
    a block (pos % KP == KP - 1) reads the block's KP raw F16 keys from the cache, sums them in member order, x 1/KP,
    RMSNorm (index_k_norm), RoPE at the block's first position, F16 into its own row's pooled slot."""
    ID, IDL, KP = geo.ID, geo.IDL, geo.KP
    dims = [f"%d{j}" for j in range(IDL)]
    t = [f"""// Pooled indexer keys of the blocks this pass completes (llama.cpp build_qsa_sel: mean of the members' raw keys,
// RMSNorm, RoPE at the first member's position; stored in the last member's row).
kernel.def export("qsa_index_pool") @qsa_index_pool(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c7 = index.constant 7 : index
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  %tw_a = index.add %tokens, %c7 : index
  %tw = index.div %tw_a, %c8 : index
  kernel.launch.config workgroups(%tw, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %context_arg: index, %pool_arg: index, %iplane: index, %ihalf: index, %k_norm: buffer, %info: buffer, %origins: buffer, %arena: buffer) {{
{common()}
{bounds()}
  %c8 = index.constant 8 : index
  %ckp = index.constant {KP} : index
  %ckp1 = index.constant {KP - 1} : index
  %irow = index.constant {geo.IROW} : offset
  %pooled_at = index.constant {2 * ID} : offset
  %wg = kernel.workgroup.id<x> : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
{rope_consts(geo)}
  %t_v = index.madd %wg, %c8, %wave : index
  %t_ok = index.cmp ult, %t_v, %tokens : index
  %t_c = scf.select %t_ok, %t_v, %c0 : index
  %token = index.assume %t_c [lt(%t_c, %tokens)] : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %row32 = view.load %info_view[%token, %c0] : view<[%tokens]x4xi32> -> i32
  %pos32 = view.load %info_view[%token, %c1] : view<[%tokens]x4xi32> -> i32
  %live32 = view.load %info_view[%token, %c2] : view<[%tokens]x4xi32> -> i32
  %is_live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %pos_low = scalar.maxsi %pos32, %c0_i32 : i32
  %pos_b = scalar.assume %pos_low [range(%pos_low, 0, {MAX_CTX - 1})] : i32
  %position = index.cast %pos_b : i32 to index
  %phase = index.rem %position, %ckp : index
  %closes = index.cmp eq, %phase, %ckp1 : index
  %a = scalar.andi %t_ok, %is_live : i1
  %go = scalar.andi %a, %closes : i1
  scf.if %go {{
    %row_b = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %row = index.cast %row_b : i32 to index
    %first_v = index.sub %position, %ckp1 : index
    %first = index.assume %first_v [range(%first_v, 0, {MAX_CTX - 1})] : index
    %half_off = index.scale %ihalf, %irow : index, offset -> offset"""]
    for j in range(IDL):
        t.append(f"    %d{j}c = index.constant {32 * j} : index\n    %d{j} = index.add %lane, %d{j}c : index" if j else "    %d0 = index.add %lane, %c0 : index")
    for m in range(KP):
        t.append(f"""    %mp{m}c = index.constant {m} : index
    %mp{m} = index.add %first, %mp{m}c : index
    %mb{m} = func.call @qsa_kv_offset(%origins, %row, %mp{m}, %blocks, %iplane, %pool) : (buffer, index, index, index, index, index) -> (offset)
    %mo{m} = index.add %mb{m}, %half_off : offset
    %mv{m} = buffer.view %arena[%mo{m}] : buffer -> view<{ID}xf16>""")
        for j in range(IDL):
            t.append(f"""    %r{m}_{j}h = view.load %mv{m}[{dims[j]}] : view<{ID}xf16> -> f16
    %r{m}_{j} = scalar.extf %r{m}_{j}h : f16 to f32""")
    kn = f"    %kn_view = buffer.view %k_norm[%zero] : buffer -> view<{ID}xf32>\n    %inv_kp = scalar.constant {f(1.0 / KP)} : f32"
    t.append(kn)
    for j in range(IDL):
        acc = f"%r0_{j}"
        for m in range(1, KP):
            t.append(f"    %s{m}_{j} = scalar.addf {acc}, %r{m}_{j} : f32")
            acc = f"%s{m}_{j}"
        t.append(f"    %p{j} = scalar.mulf {acc}, %inv_kp : f32")
    t.append("    %q0 = scalar.mulf %p0, %p0 : f32")
    for j in range(1, IDL):
        t.append(f"    %q{j} = scalar.fmaf %p{j}, %p{j}, %q{j - 1} : f32")
    t.append(f"""    %ss = kernel.subgroup.reduce<addf> %q{IDL - 1} : f32
    %n_dims = scalar.constant {float(ID)!r} : f32
    %eps = scalar.constant {geo.EPS!r} : f32
    %mean = scalar.divf %ss, %n_dims : f32
    %stable = scalar.addf %mean, %eps : f32
    %inverse = scalar.rsqrtf %stable : f32""")
    for j in range(IDL):
        t.append(f"""    %w{j} = view.load %kn_view[{dims[j]}] : view<{ID}xf32> -> f32
    %n{j}a = scalar.mulf %p{j}, %inverse : f32
    %n{j} = scalar.mulf %n{j}a, %w{j} : f32""")
    t.append(f"""    %first32 = index.cast %first : index to i32
    %first_f = scalar.sitofp %first32 : i32 to f32
{rope_code(geo, "%first_f", "    ", "k")}""")
    t.append(rotate(geo, "n", "r", "%kcos", "%ksin", "    "))
    t.append(f"""    %pb = func.call @qsa_kv_offset(%origins, %row, %position, %blocks, %iplane, %pool) : (buffer, index, index, index, index, index) -> (offset)
    %po_a = index.add %pb, %half_off : offset
    %po = index.add %po_a, %pooled_at : offset
    %pv = buffer.view %arena[%po] : buffer -> view<{ID}xf16>""")
    for j in range(IDL):
        t.append(f"""    %h{j} = scalar.fptrunc %r{j} : f32 to f16
    view.store %h{j}, %pv[{dims[j]}] : f16, view<{ID}xf16>""")
    t.append("  }\n  kernel.return\n}\n")
    return "\n".join(t)


def rotate(geo, src, dst, cos, sin, ind):
    """NeoX rotation of a lane's dims lane + 32 j (j < IDL): the pair (j = 0, j = RD/64 ...) for RD <= 64: dims lane and
    lane + RD/2 are rotated when lane < RD/2 (RD = 64: j = 0 with j = 1); the rest pass through."""
    assert geo.RD == 64, "indexer RoPE implemented for 64 rotary dims (pairs lane, lane + 32)"
    IDL = geo.ID // 32
    t = [f"""{ind}%{dst}c0 = scalar.mulf %{src}0, {cos} : f32
{ind}%{dst}s1 = scalar.mulf %{src}1, {sin} : f32
{ind}%{dst}0 = scalar.subf %{dst}c0, %{dst}s1 : f32
{ind}%{dst}c1 = scalar.mulf %{src}1, {cos} : f32
{ind}%{dst}s0 = scalar.mulf %{src}0, {sin} : f32
{ind}%{dst}1 = scalar.addf %{dst}c1, %{dst}s0 : f32"""]
    for j in range(2, IDL):
        t.append(f"{ind}%{dst}{j} = scalar.addf %{src}{j}, %zero_f : f32")
    return "\n".join(t)


def allreduce(vals, p, outs, ind):
    """Wave sums of the lane-partials VALS in every lane (gen_llm.py allreduce: recursive halving, then the all-gather)."""
    t, T, steps = [], len(vals), []
    for d in (16, 8, 4, 2, 1):
        if T > 1:
            h = T // 2
            nv = []
            for i in range(h):
                q = f"%{p}{d}_{i}"
                t.append(f"""{ind}{q}s = scf.select %ab{d}, {vals[i]}, {vals[i + h]} : f32
{ind}{q}k = scf.select %ab{d}, {vals[i + h]}, {vals[i]} : f32
{ind}{q}r, {q}u = kernel.subgroup.shuffle<xor> {q}s, %ad{d}, %aw32 : f32, i32, i32
{ind}{q} = scalar.addf {q}k, {q}r : f32""")
                nv.append(q)
            vals, T = nv, h
            steps.append(d)
        else:
            q = f"%{p}{d}p"
            t.append(f"""{ind}{q}r, {q}u = kernel.subgroup.shuffle<xor> {vals[0]}, %ad{d}, %aw32 : f32, i32, i32
{ind}{q} = scalar.addf {vals[0]}, {q}r : f32""")
            vals = [q]
    for d in reversed(steps):
        lo, hi = [], []
        for i, v in enumerate(vals):
            q = f"%{p}g{d}_{i}"
            t.append(f"""{ind}{q}r, {q}u = kernel.subgroup.shuffle<xor> {v}, %ad{d}, %aw32 : f32, i32, i32
{ind}{q}l = scf.select %ab{d}, {q}r, {v} : f32
{ind}{q}h = scf.select %ab{d}, {v}, {q}r : f32""")
            lo.append(f"{q}l"); hi.append(f"{q}h")
        vals = lo + hi
    for o, v in zip(outs, vals):
        t.append(f"{ind}{o} = scalar.addf {v}, %zero_f : f32")
    return "\n".join(t)


def bfly_consts(ind="  "):
    t = []
    for d in (16, 8, 4, 2, 1):
        t.append(f"""{ind}%ad{d} = scalar.constant {d} : i32
{ind}%adi{d} = index.constant {d} : index
{ind}%aq{d} = index.div %lane, %adi{d} : index
{ind}%arm{d} = index.rem %aq{d}, %c2 : index
{ind}%ab{d} = index.cmp ne, %arm{d}, %c0 : index""")
    t.append(f"{ind}%aw32 = scalar.constant 32 : i32")
    return "\n".join(t)


def k_attend(geo, split, listed):
    """Attention of a sparse token over its selected blocks and the tail. Workgroup (listed token, KV head, split); wave w
    = query head kv * G + w, lane l = dims DL l .. DL l + DL - 1. Units: TOPB blocks (sel[token], ascending), then the
    tail ((pos + 1) % KP keys from KP * nv). Each iteration takes UPI units (16 keys), one page lookup per unit."""
    QH, KVH, G, D, DL, KP = geo.QH, geo.KVH, geo.G, geo.D, geo.DL, geo.KP
    S = SPLITS if split else 1
    U, UPI = geo.UK, geo.UPI
    NU, TOPB = geo.NU, geo.TOPB
    PER = -(-NU // S)
    name = "qsa_attend_split" if split else "qsa_attend_whole"
    word = 1 if split else 2

    def grid(c):
        return (f"  %ckvh = index.constant {KVH} : index\n  %cS = index.constant {S} : index", c, "%ckvh", "%cS", 32 * G)
    outs = "%part_acc: buffer, %part_ml: buffer" if split else "%gate: buffer, %out: buffer"
    t = [head(name, word, grid, "%tokens_arg: index, %context_arg: index, %pool_arg: index, %layer_arg: index, %counts: buffer, "
              f"%lists: buffer, %sel: buffer, %q: buffer, %info: buffer, %origins: buffer, %arena: buffer, {outs}", listed)]
    t.append(f"""{common()}
{bounds()}
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 255)] : index
  %ckp = index.constant {KP} : index
  %ckp1 = index.constant {KP - 1} : index
  %ctopb = index.constant {TOPB} : index
  %ctopb1 = index.constant {TOPB - 1} : index
  %cnu = index.constant {NU} : index
  %cper = index.constant {PER} : index
  %cupi = index.constant {UPI} : index
  %cg = index.constant {G} : index
  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c{word}] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T})] : i32
  %n_i = index.cast %n_b : i32 to index
  %n_list = index.min %n_i, %tokens : index
  %slot_id = kernel.workgroup.id<x> : index
  %slot = index.assume %slot_id [lt(%slot_id, %tokens)] : index
  %kv_id = kernel.workgroup.id<y> : index
  %kv_head = index.assume %kv_id [range(%kv_id, 0, {KVH - 1})] : index
  %split_id = kernel.workgroup.id<z> : index
  %split = index.assume %split_id [range(%split_id, 0, {S - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {G - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
{bfly_consts()}
  %head_v = index.madd %kv_head, %cg, %wave : index
  %head = index.assume %head_v [range(%head_v, 0, {QH - 1})] : index
  %in_list = index.cmp ult, %slot, %n_list : index
  scf.if %in_list {{
    %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
    %tok32 = view.load %list_view[%c{word}, %slot] : view<3x[%tokens]xi32> -> i32
    %tok_b = scalar.assume %tok32 [range(%tok32, 0, {MAX_T - 1})] : i32
    %tok_i = index.cast %tok_b : i32 to index
    %token = index.assume %tok_i [lt(%tok_i, %tokens)] : index
    %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
    %row32 = view.load %info_view[%token, %c0] : view<[%tokens]x4xi32> -> i32
    %pos32 = view.load %info_view[%token, %c1] : view<[%tokens]x4xi32> -> i32
    %row_b = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %row = index.cast %row_b : i32 to index
    %pos_b = scalar.assume %pos32 [range(%pos32, {geo.NSEL}, {MAX_CTX - 1})] : i32
    %position = index.cast %pos_b : i32 to index
    %end = index.add %position, %c1 : index
    %nv = index.div %end, %ckp : index
    %ntail = index.rem %end, %ckp : index
    %tail_full = index.mul %nv, %ckp : index
    %tail_empty = index.cmp eq, %ntail, %c0 : index
    %tail_back = index.sub %tail_full, %ckp : index
    %tail_base = scf.select %tail_empty, %tail_back, %tail_full : index
    %k_plane = index.mul %layer, %c2 : index
    %pos_bytes_v = index.constant {geo.POS_BYTES} : offset
    %plane_stride = index.scale %pool, %pos_bytes_v : index, offset -> offset
    %u0_v = index.mul %split, %cper : index
    %u0 = index.min %u0_v, %cnu : index
    %u1_v = index.add %u0, %cper : index
    %u1 = index.min %u1_v, %cnu : index
    %sel_view = buffer.view %sel[%zero] : buffer -> view<[%tokens]x{TOPB}xi32>
    %q_view = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QH}x32x{DL}xf32>
    %q_raw = vector.load %q_view[%token, %head, %lane, %c0] : view<[%tokens]x{QH}x32x{DL}xf32> -> vector<{DL}xf32>
    %scale = scalar.constant {f(geo.SCALE)} : f32
    %scale_v = vector.splat %scale : vector<{DL}xf32>
    %qv = vector.mulf %q_raw, %scale_v : vector<{DL}xf32>
    %zero_v = vector.splat %zero_f : vector<{DL}xf32>
    %m_final, %l_final, %acc_final = scf.for %u = [%u0 to %u1 step %cupi](%m = %neg_big : f32, %l = %zero_f : f32, %acc = %zero_v : vector<{DL}xf32>) -> (f32, f32, vector<{DL}xf32>) {{""")
    for i in range(UPI):
        t.append(f"""      %ui{i}c = index.constant {i} : index
      %ui{i} = index.add %u, %ui{i}c : index
      %uv{i} = index.cmp ult, %ui{i}, %u1 : index
      %uc{i} = scf.select %uv{i}, %ui{i}, %u : index
      %ut{i} = index.cmp eq, %uc{i}, %ctopb : index
      %us{i}_v = index.min %uc{i}, %ctopb1 : index
      %us{i} = index.assume %us{i}_v [range(%us{i}_v, 0, {TOPB - 1})] : index
      %blk{i}_32 = view.load %sel_view[%token, %us{i}] : view<[%tokens]x{TOPB}xi32> -> i32
      %blk{i}_b = scalar.assume %blk{i}_32 [range(%blk{i}_32, 0, {MAX_CTX // KP - 1})] : i32
      %blk{i} = index.cast %blk{i}_b : i32 to index
      %bbase{i} = index.mul %blk{i}, %ckp : index
      %base{i} = scf.select %ut{i}, %tail_base, %bbase{i} : index
      %nk_u{i} = scf.select %ut{i}, %ntail, %ckp : index
      %nk{i} = scf.select %uv{i}, %nk_u{i}, %c0 : index
      %kb{i} = func.call @qsa_kv_offset(%origins, %row, %base{i}, %blocks, %k_plane, %pool) : (buffer, index, index, index, index, index) -> (offset)""")
        for k in range(KP):
            j = i * KP + k
            t.append(f"""      %kc{j}c = index.constant {k} : index
      %ok{j} = index.cmp ult, %kc{j}c, %nk{i} : index
      %kd{j} = index.constant {k * geo.POS_BYTES} : offset
      %ko{j} = index.add %kb{i}, %kd{j} : offset
      %kcv{j} = buffer.view %arena[%ko{j}] : buffer -> view<{KVH}x32x{DL}xf16>
      %kh{j} = vector.load %kcv{j}[%kv_head, %lane, %c0] : view<{KVH}x32x{DL}xf16> -> vector<{DL}xf16>
      %kf{j} = vector.extf %kh{j} : vector<{DL}xf16> to vector<{DL}xf32>
      %vo{j} = index.add %ko{j}, %plane_stride : offset
      %vcv{j} = buffer.view %arena[%vo{j}] : buffer -> view<{KVH}x32x{DL}xf16>
      %vh{j} = vector.load %vcv{j}[%kv_head, %lane, %c0] : view<{KVH}x32x{DL}xf16> -> vector<{DL}xf16>
      %vf{j} = vector.extf %vh{j} : vector<{DL}xf16> to vector<{DL}xf32>
      %v{j} = scf.select %ok{j}, %vf{j}, %zero_v : vector<{DL}xf32>
      %prod{j} = vector.mulf %qv, %kf{j} : vector<{DL}xf32>
      %part{j} = vector.reduce<addf> %prod{j}, %zero_f : vector<{DL}xf32>, f32""")
    t.append(allreduce([f"%part{j}" for j in range(U)], "ar", [f"%sr{j}" for j in range(U)], "      "))
    mx = "%m"
    for j in range(U):
        t.append(f"""      %s{j} = scf.select %ok{j}, %sr{j}, %neg_big : f32
      %mx{j} = scalar.maxnumf {mx}, %s{j} : f32""")
        mx = f"%mx{j}"
    t.append(f"""      %alpha_d = scalar.subf %m, {mx} : f32
      %alpha = scalar.expf<afn> %alpha_d : f32
      %l_s = scalar.mulf %l, %alpha : f32
      %alpha_v = vector.splat %alpha : vector<{DL}xf32>
      %acc_s = vector.mulf %acc, %alpha_v : vector<{DL}xf32>""")
    la, aa = "%l_s", "%acc_s"
    for j in range(U):
        t.append(f"""      %d{j} = scalar.subf %s{j}, {mx} : f32
      %pe{j} = scalar.expf<afn> %d{j} : f32
      %p{j} = scf.select %ok{j}, %pe{j}, %zero_f : f32
      %la{j} = scalar.addf {la}, %p{j} : f32
      %pv{j} = vector.splat %p{j} : vector<{DL}xf32>
      %aa{j} = vector.fmaf %pv{j}, %v{j}, {aa} : vector<{DL}xf32>""")
        la, aa = f"%la{j}", f"%aa{j}"
    t.append(f"""      scf.yield {mx}, {la}, {aa} : f32, f32, vector<{DL}xf32>
    }}""")
    if split:
        t.append(f"""    %acc_view = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x{QH}x{S}x32x{DL}xf32>
    vector.store %acc_final, %acc_view[%token, %head, %split, %lane, %c0] : vector<{DL}xf32>, view<[%tokens]x{QH}x{S}x32x{DL}xf32>
    %first = index.cmp eq, %lane, %c0 : index
    scf.if %first {{
      %ml_view = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x{QH}x{S}x2xf32>
      view.store %m_final, %ml_view[%token, %head, %split, %c0] : f32, view<[%tokens]x{QH}x{S}x2xf32>
      view.store %l_final, %ml_view[%token, %head, %split, %c1] : f32, view<[%tokens]x{QH}x{S}x2xf32>
    }}""")
    else:
        t.append(f"""    %one = scalar.constant 1.0 : f32
    %inv = scalar.divf %one, %l_final : f32
    %inv_v = vector.splat %inv : vector<{DL}xf32>
    %attended = vector.mulf %acc_final, %inv_v : vector<{DL}xf32>
    %gate_view = buffer.view %gate[%zero] : buffer -> view<[%tokens]x{QH}x32x{DL}xf32>
    %g = vector.load %gate_view[%token, %head, %lane, %c0] : view<[%tokens]x{QH}x32x{DL}xf32> -> vector<{DL}xf32>
    %sig = vector.logisticf<afn> %g : vector<{DL}xf32>
    %result = vector.mulf %attended, %sig : vector<{DL}xf32>
    %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{QH}x32x{DL}xf32>
    vector.store %result, %out_view[%token, %head, %lane, %c0] : vector<{DL}xf32>, view<[%tokens]x{QH}x32x{DL}xf32>""")
    t.append("  }\n  kernel.return\n}\n")
    return "\n".join(t)


def k_combine(geo, listed):
    QH, DL, S = geo.QH, geo.DL, SPLITS

    def grid(c):
        return (f"  %cqh = index.constant {QH} : index", c, "%cqh", "%c1", 32)
    t = [head("qsa_attend_combine", 1, grid, "%tokens_arg: index, %counts: buffer, %lists: buffer, %part_acc: buffer, "
              "%part_ml: buffer, %gate: buffer, %out: buffer", listed)]
    t.append(f"""  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
{common()}
  %cS = index.constant {S} : index
  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  %zero_v = vector.splat %zero_f : vector<{DL}xf32>
  %slot_id = kernel.workgroup.id<x> : index
  %slot = index.assume %slot_id [lt(%slot_id, %tokens)] : index
  %head_id = kernel.workgroup.id<y> : index
  %head = index.assume %head_id [range(%head_id, 0, {QH - 1})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c1] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T})] : i32
  %n_i = index.cast %n_b : i32 to index
  %n_list = index.min %n_i, %tokens : index
  %in_list = index.cmp ult, %slot, %n_list : index
  scf.if %in_list {{
    %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
    %tok32 = view.load %list_view[%c1, %slot] : view<3x[%tokens]xi32> -> i32
    %tok_b = scalar.assume %tok32 [range(%tok32, 0, {MAX_T - 1})] : i32
    %tok_i = index.cast %tok_b : i32 to index
    %token = index.assume %tok_i [lt(%tok_i, %tokens)] : index
    %ml_view = buffer.view %part_ml[%zero] : buffer -> view<[%tokens]x{QH}x{S}x2xf32>
    %acc_view = buffer.view %part_acc[%zero] : buffer -> view<[%tokens]x{QH}x{S}x32x{DL}xf32>
    %maximum = scf.for %s = [%c0 to %cS step %c1](%mx = %neg_big : f32) -> (f32) {{
      %bs = index.assume %s [range(%s, 0, {S - 1})] : index
      %ms = view.load %ml_view[%token, %head, %bs, %c0] : view<[%tokens]x{QH}x{S}x2xf32> -> f32
      %next = scalar.maxnumf %mx, %ms : f32
      scf.yield %next : f32
    }}
    %den, %total = scf.for %s = [%c0 to %cS step %c1](%d = %zero_f : f32, %acc = %zero_v : vector<{DL}xf32>) -> (f32, vector<{DL}xf32>) {{
      %bs = index.assume %s [range(%s, 0, {S - 1})] : index
      %ms = view.load %ml_view[%token, %head, %bs, %c0] : view<[%tokens]x{QH}x{S}x2xf32> -> f32
      %ls = view.load %ml_view[%token, %head, %bs, %c1] : view<[%tokens]x{QH}x{S}x2xf32> -> f32
      %shift = scalar.subf %ms, %maximum : f32
      %w = scalar.expf<afn> %shift : f32
      %wl = scalar.mulf %w, %ls : f32
      %d_next = scalar.addf %d, %wl : f32
      %part = vector.load %acc_view[%token, %head, %bs, %lane, %c0] : view<[%tokens]x{QH}x{S}x32x{DL}xf32> -> vector<{DL}xf32>
      %w_v = vector.splat %w : vector<{DL}xf32>
      %acc_next = vector.fmaf %w_v, %part, %acc : vector<{DL}xf32>
      scf.yield %d_next, %acc_next : f32, vector<{DL}xf32>
    }}
    %one = scalar.constant 1.0 : f32
    %inv = scalar.divf %one, %den : f32
    %inv_v = vector.splat %inv : vector<{DL}xf32>
    %attended = vector.mulf %total, %inv_v : vector<{DL}xf32>
    %gate_view = buffer.view %gate[%zero] : buffer -> view<[%tokens]x{QH}x32x{DL}xf32>
    %g = vector.load %gate_view[%token, %head, %lane, %c0] : view<[%tokens]x{QH}x32x{DL}xf32> -> vector<{DL}xf32>
    %sig = vector.logisticf<afn> %g : vector<{DL}xf32>
    %result = vector.mulf %attended, %sig : vector<{DL}xf32>
    %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{QH}x32x{DL}xf32>
    vector.store %result, %out_view[%token, %head, %lane, %c0] : vector<{DL}xf32>, view<[%tokens]x{QH}x32x{DL}xf32>
  }}
  kernel.return
}}
""")
    return "\n".join(t)


GSEL = 256      # persistent workgroups (and scratch rows) of qsa_topk / qsa_union
CAPD = 64       # passes with at most this many sparse tokens score on a (token, chunk) grid (qsa_score_chunk), others in qsa_topk
CHB = 1024      # blocks per qsa_score_chunk workgroup (256 lanes x one 16-position page)


def ustride(geo):
    """i32 words per tile of the union list: [count, pad, (block, token mask) x (16 TOPB + 16)]."""
    return 2 + 2 * (16 * geo.TOPB + 16)


def map_code(ind="  "):
    """The page map of %row (gen_llm.py g_kv_offset's record layout): %map_view, view<[%blocks]xi32>."""
    return f"""{ind}%mrec_stride = index.constant 40 : offset
{ind}%mrow_b = index.assume %row [range(%row, 0, 2147483646)] : index
{ind}%mrec_off = index.scale %mrow_b, %mrec_stride : index, offset -> offset
{ind}%mrec = buffer.view %origins[%mrec_off] : buffer -> view<5xi64>
{ind}%map64 = view.load %mrec[4] : view<5xi64> -> i64
{ind}%map64_b = scalar.assume %map64 [range(%map64, 0, 9223372036854775807)] : i64
{ind}%map_origin = index.cast %map64_b : i64 to offset
{ind}%map_view = buffer.view %origins[%map_origin] : buffer -> view<[%blocks]xi32>"""


def score_page(geo, pg, ind):
    """Scores of the KP-blocks of page PG (16 positions: 16 / KP blocks) below %nv into %sc_view[%srow, b]: the pooled keys (last
    member's row, %ibase plane offset, %half_off + %pooled_at) against the queries in %qs. One map lookup per page."""
    ID, IH, KP = geo.ID, geo.IH, geo.KP
    NCH = ID // 8
    BPP = 16 // KP
    t = [f"""{ind}%pg_first = index.mul {pg}, %cbpp : index
{ind}%pg_live = index.cmp ult, %pg_first, %nv : index
{ind}scf.if %pg_live {{
{ind}  %pgb = index.assume {pg} [lt({pg}, %blocks)] : index
{ind}  %phys32 = view.load %map_view[%pgb] : view<[%blocks]xi32> -> i32
{ind}  %phys_b = scalar.assume %phys32 [range(%phys32, 0, 134217727)] : i32
{ind}  %phys = index.cast %phys_b : i32 to index
{ind}  %pslot0 = index.madd %phys, %c16, %ibase : index"""]
    for j in range(BPP):
        t.append(f"""{ind}  %bj{j}c = index.constant {j} : index
{ind}  %bj{j} = index.add %pg_first, %bj{j}c : index
{ind}  %bok{j} = index.cmp ult, %bj{j}, %nv : index
{ind}  scf.if %bok{j} {{
{ind}    %bb = index.assume %bj{j} [lt(%bj{j}, %nv)] : index
{ind}    %wc{j} = index.constant {j * KP + KP - 1} : index
{ind}    %ps = index.add %pslot0, %wc{j} : index
{ind}    %pbytes = index.scale %ps, %posb : index, offset -> offset
{ind}    %ko = index.add %pbytes, %key_at : offset
{ind}    %kv = buffer.view %arena[%ko] : buffer -> view<{NCH}x8xf16>""")
        for h in range(IH):
            t.append(f"{ind}    %acc{h}_0 = vector.splat %zero_f : vector<8xf32>")
        for c in range(NCH):
            t.append(f"""{ind}    %kh{c} = vector.load %kv[%c{c}_k, %c0] : view<{NCH}x8xf16> -> vector<8xf16>
{ind}    %kf{c} = vector.extf %kh{c} : vector<8xf16> to vector<8xf32>""")
            for h in range(IH):
                t.append(f"""{ind}    %qc{h}_{c} = vector.load %qs[%c{h}_h, %c{8 * c}_d] : view<{IH}x{ID}xf32> -> vector<8xf32>
{ind}    %acc{h}_{c + 1} = vector.fmaf %qc{h}_{c}, %kf{c}, %acc{h}_{c} : vector<8xf32>""")
        sc = "%zero_f"
        for h in range(IH):
            t.append(f"""{ind}    %dot{h} = vector.reduce<addf> %acc{h}_{NCH}, %zero_f : vector<8xf32>, f32
{ind}    %pos{h} = scalar.cmpf ogt, %dot{h}, %zero_f : f32
{ind}    %relu{h} = scf.select %pos{h}, %dot{h}, %zero_f : f32
{ind}    %wr{h} = scalar.mulf %relu{h}, %w_head : f32
{ind}    %sc{h} = scalar.addf {sc}, %wr{h} : f32""")
            sc = f"%sc{h}"
        t.append(f"""{ind}    %bits = scalar.bitcast {sc} : f32 to i32
{ind}    view.store %bits, %sc_view[%srow, %bb] : i32, view<{GSEL}x[%nb_max]xi32>
{ind}  }}""")
    t.append(f"{ind}}}")
    return "\n".join(t)


def score_consts(geo, ind="  "):
    ID, IH = geo.ID, geo.IH
    NCH = ID // 8
    return "\n".join([f"{ind}%c{c}_k = index.constant {c} : index" for c in range(NCH)] +
                     [f"{ind}%c{h}_h = index.constant {h} : index" for h in range(IH)] +
                     [f"{ind}%c{8 * c}_d = index.constant {8 * c} : index" for c in range(1, NCH)] + [
        f"{ind}%c0_d = index.constant 0 : index",
        f"{ind}%cbpp = index.constant {16 // geo.KP} : index",
        f"{ind}%cbpp1 = index.constant {16 // geo.KP - 1} : index",
        f"{ind}%true_c = scalar.constant true : i1",
        f"{ind}%w_head = scalar.constant {f(1.0 / math.sqrt(ID))} : f32",
        f"{ind}%irow = index.constant {geo.IROW} : offset",
        f"{ind}%pooled_at = index.constant {2 * ID} : offset",
        f"{ind}%half_off = index.scale %ihalf, %irow : index, offset -> offset",
        f"{ind}%key_at = index.add %half_off, %pooled_at : offset",
        f"{ind}%posb = index.constant {geo.POS_BYTES} : offset",
        f"{ind}%ibase = index.mul %iplane, %pool : index",
        f"{ind}%ckp = index.constant {geo.KP} : index",
        f"{ind}%nb_ctx = index.div %context, %ckp : index",
        f"{ind}%nb_max = index.add %nb_ctx, %c1 : index"])


def token_of(word, ind="    "):
    """%token (and %row, %pos_b, %position, %nv) of list WORD's entry %slot (bounded)."""
    return f"""{ind}%tok32 = view.load %list_view[%c{word}, %slot] : view<3x[%tokens]xi32> -> i32
{ind}%tok_b = scalar.assume %tok32 [range(%tok32, 0, {MAX_T - 1})] : i32
{ind}%tok_i = index.cast %tok_b : i32 to index
{ind}%token = index.assume %tok_i [lt(%tok_i, %tokens)] : index
{ind}%row32 = view.load %info_view[%token, %c0] : view<[%tokens]x4xi32> -> i32
{ind}%pos32 = view.load %info_view[%token, %c1] : view<[%tokens]x4xi32> -> i32
{ind}%row_b = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
{ind}%row = index.cast %row_b : i32 to index
{ind}%pos_b = scalar.assume %pos32 [range(%pos32, 0, {MAX_CTX - 1})] : i32
{ind}%position = index.cast %pos_b : i32 to index
{ind}%end = index.add %position, %c1 : index
{ind}%nv_v = index.div %end, %ckp : index
{ind}%nv = index.assume %nv_v [range(%nv_v, 0, {MAX_CTX // 4}), lt(%nv_v, %nb_max)] : index"""


def q_to_lds(geo, ind):
    """The prepared query of %token (qraw, normed + roped by qsa_qprep) into %qs: lane tid copies 8 floats."""
    IH, ID = geo.IH, geo.ID
    n = IH * ID // 8
    return f"""{ind}%qcopy = index.cmp ult, %tid, %cqv : index
{ind}scf.if %qcopy {{
{ind}  %qrow = index.div %tid, %cqr : index
{ind}  %qrow_b = index.assume %qrow [range(%qrow, 0, {IH - 1})] : index
{ind}  %qcol8 = index.rem %tid, %cqr : index
{ind}  %qcol = index.mul %qcol8, %c8 : index
{ind}  %qv = vector.load %qraw_view[%token, %qrow_b, %qcol] : view<[%tokens]x{IH}x{ID}xf32> -> vector<8xf32>
{ind}  vector.store %qv, %qs[%qrow_b, %qcol] : vector<8xf32>, view<{IH}x{ID}xf32>
{ind}}}"""


def k_qprep(geo, listed):
    """The sparse tokens' indexer queries normed per head (index_q_norm) and RoPE'd at their positions, in place in qraw."""
    IH, ID, IDL = geo.IH, geo.ID, geo.IDL

    def grid(c):
        return ("", c, "%c1", "%c1", 32 * IH)
    t = [head("qsa_qprep", 0, grid, "%tokens_arg: index, %counts: buffer, %lists: buffer, %info: buffer, %q_norm: buffer, %qraw: buffer",
              listed)]
    t.append(f"""  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
{common()}
{rope_consts(geo)}
  %slot_id = kernel.workgroup.id<x> : index
  %slot = index.assume %slot_id [lt(%slot_id, %tokens)] : index
  %wave_id = kernel.subgroup.id : index
  %qh = index.assume %wave_id [range(%wave_id, 0, {IH - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c0] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T})] : i32
  %n_i = index.cast %n_b : i32 to index
  %n_all = index.min %n_i, %tokens : index
  %in_list = index.cmp ult, %slot, %n_all : index
  scf.if %in_list {{
    %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
    %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
    %tok32 = view.load %list_view[%c0, %slot] : view<3x[%tokens]xi32> -> i32
    %tok_b = scalar.assume %tok32 [range(%tok32, 0, {MAX_T - 1})] : i32
    %tok_i = index.cast %tok_b : i32 to index
    %token = index.assume %tok_i [lt(%tok_i, %tokens)] : index
    %pos32 = view.load %info_view[%token, %c1] : view<[%tokens]x4xi32> -> i32
    %pos_f = scalar.sitofp %pos32 : i32 to f32
    %qraw_view = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{IH}x{ID}xf32>
    %qn_view = buffer.view %q_norm[%zero] : buffer -> view<{ID}xf32>""")
    for j in range(IDL):
        t.append(f"""    %qd{j}c = index.constant {32 * j} : index
    %qd{j} = index.add %lane, %qd{j}c : index
    %qx{j} = view.load %qraw_view[%token, %qh, %qd{j}] : view<[%tokens]x{IH}x{ID}xf32> -> f32""")
    t.append("    %qq0 = scalar.mulf %qx0, %qx0 : f32")
    for j in range(1, IDL):
        t.append(f"    %qq{j} = scalar.fmaf %qx{j}, %qx{j}, %qq{j - 1} : f32")
    t.append(f"""    %qss = kernel.subgroup.reduce<addf> %qq{IDL - 1} : f32
    %q_dims = scalar.constant {float(ID)!r} : f32
    %q_eps = scalar.constant {geo.EPS!r} : f32
    %qmean = scalar.divf %qss, %q_dims : f32
    %qstable = scalar.addf %qmean, %q_eps : f32
    %qinv = scalar.rsqrtf %qstable : f32""")
    for j in range(IDL):
        t.append(f"""    %qw{j} = view.load %qn_view[%qd{j}] : view<{ID}xf32> -> f32
    %qn{j}a = scalar.mulf %qx{j}, %qinv : f32
    %qn{j} = scalar.mulf %qn{j}a, %qw{j} : f32""")
    t.append(rope_code(geo, "%pos_f", "    ", "q"))
    t.append(rotate(geo, "qn", "qr", "%qcos", "%qsin", "    "))
    for j in range(IDL):
        t.append(f"    view.store %qr{j}, %qraw_view[%token, %qh, %qd{j}] : f32, view<[%tokens]x{IH}x{ID}xf32>")
    t.append("  }\n  kernel.return\n}\n")
    return "\n".join(t)


def k_score_chunk(geo):
    """Small passes (at most CAPD sparse tokens: decode, verify): scores on a (list slot, chunk of CHB blocks) grid into scratch
    row = slot, so a few tokens still spread over the GPU. Passes with more tokens leave it to qsa_topk (same per-block
    arithmetic: the scores, hence the selections, are identical either way)."""
    IH, ID = geo.IH, geo.ID
    return f"""kernel.def export("qsa_score_chunk") @qsa_score_chunk(%context_h: index) {{
  %c1 = index.constant 1 : index
  %ccap = index.constant {CAPD} : index
  %cchb = index.constant {CHB * geo.KP} : index
  %cchb1 = index.constant {CHB * geo.KP - 1} : index
  %c256 = index.constant 256 : index
  %ch_a = index.add %context_h, %cchb1 : index
  %chunks = index.div %ch_a, %cchb : index
  kernel.launch.config workgroups(%ccap, %chunks, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %context_arg: index, %pool_arg: index, %iplane: index, %ihalf: index, %counts: buffer, %lists: buffer,
          %qraw: buffer, %info: buffer, %origins: buffer, %arena: buffer, %scores: buffer) {{
{common()}
{bounds()}
  %c8 = index.constant 8 : index
  %c256 = index.constant 256 : index
  %cqv = index.constant {IH * ID // 8} : index
  %cqr = index.constant {ID // 8} : index
  %zero_f = scalar.constant 0.0 : f32
{score_consts(geo)}
  %slot_id = kernel.workgroup.id<x> : index
  %slot = index.assume %slot_id [range(%slot_id, 0, {CAPD - 1}), lt(%slot_id, %tokens)] : index
  %chunk = kernel.workgroup.id<y> : index
  %tid_id = kernel.workitem.id<x> : index
  %tid = index.assume %tid_id [range(%tid_id, 0, 255)] : index
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c0] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T})] : i32
  %n_i = index.cast %n_b : i32 to index
  %n_all = index.min %n_i, %tokens : index
  %ccap = index.constant {CAPD} : index
  %small = index.cmp ule, %n_all, %ccap : index
  %in_list = index.cmp ult, %slot, %n_all : index
  %go = scalar.andi %small, %in_list : i1
  %lds_bytes = index.constant {IH * ID * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %qs = buffer.view %lds[%zero] : buffer -> view<{IH}x{ID}xf32>
  %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %qraw_view = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{IH}x{ID}xf32>
  %sc_view = buffer.view %scores[%zero] : buffer -> view<{GSEL}x[%nb_max]xi32>
  %srow = index.assume %slot [range(%slot, 0, {CAPD - 1})] : index
  scf.if %go {{
{token_of(0)}
{q_to_lds(geo, "    ")}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.if %go {{
{token_of(0)}
{map_code("    ")}
    %cpg = index.constant {CHB // (16 // geo.KP)} : index
    %pg = index.madd %chunk, %cpg, %tid : index
{score_page(geo, "%pg", "    ")}
  }}
  kernel.return
}}
"""


def k_topk(geo, listed):
    """Per sparse token (persistent: workgroup g takes list slots g, g + G, ...): in large passes the scores of every visible
    block (pages strided over the lanes) into scratch row g, else the row qsa_score_chunk wrote (row = slot); then the
    TOPB-th largest score bits T by a 4 x 8-bit radix select (coalesced passes over the row) and the selected block
    indices in ascending order (rounds of 256 blocks, wave prefix scans): scores > T, and the earliest blocks equal to T."""
    IH, ID, TOPB = geo.IH, geo.ID, geo.TOPB

    def grid(c):
        return (f"  %cg = index.constant {GSEL} : index\n  %gw = index.min {c}, %cg : index", "%gw", "%c1", "%c1", 256)
    t = [head("qsa_topk", 0, grid, "%tokens_arg: index, %context_arg: index, %pool_arg: index, %iplane: index, %ihalf: index, "
              "%counts: buffer, %lists: buffer, %qraw: buffer, %info: buffer, %origins: buffer, %arena: buffer, %scores: buffer, "
              "%sel: buffer", listed)]
    t.append(f"""{common()}
{bounds()}
  %c8 = index.constant 8 : index
  %c31 = index.constant 31 : index
  %c32 = index.constant 32 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %cqv = index.constant {IH * ID // 8} : index
  %cqr = index.constant {ID // 8} : index
  %cgsel = index.constant {GSEL} : index
  %ccap = index.constant {CAPD} : index
  %c255_i32 = scalar.constant 255 : i32
  %topb_i32 = scalar.constant {TOPB} : i32
  %zero_f = scalar.constant 0.0 : f32
{score_consts(geo)}
  %wg_id = kernel.workgroup.id<x> : index
  %wg = index.assume %wg_id [range(%wg_id, 0, {GSEL - 1})] : index
  %tid_id = kernel.workitem.id<x> : index
  %tid = index.assume %tid_id [range(%tid_id, 0, 255)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c0] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T})] : i32
  %n_i = index.cast %n_b : i32 to index
  %n_all = index.min %n_i, %tokens : index
  %small = index.cmp ule, %n_all, %ccap : index
  %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %qraw_view = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{IH}x{ID}xf32>
  %sel_view = buffer.view %sel[%zero] : buffer -> view<[%tokens]x{TOPB}xi32>
  %sc_view = buffer.view %scores[%zero] : buffer -> view<{GSEL}x[%nb_max]xi32>
  // LDS: q [IH x ID] f32 | histogram [256] | control [8] | lane bin sums [32] | wave totals [2 x 8]
  %lds_bytes = index.constant {IH * ID * 4 + 1024 + 32 + 128 + 64} : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %qs = buffer.view %lds[%zero] : buffer -> view<{IH}x{ID}xf32>
  %hist_off = index.constant {IH * ID * 4} : offset
  %hist = buffer.view %lds[%hist_off] : buffer -> view<256xi32>
  %ctl_off = index.constant {IH * ID * 4 + 1024} : offset
  %ctl = buffer.view %lds[%ctl_off] : buffer -> view<8xi32>
  %cnt_off = index.constant {IH * ID * 4 + 1024 + 32} : offset
  %cnt = buffer.view %lds[%cnt_off] : buffer -> view<32xi32>
  %wt_off = index.constant {IH * ID * 4 + 1024 + 32 + 128} : offset
  %wtot = buffer.view %lds[%wt_off] : buffer -> view<2x8xi32>
  %first_lane = index.cmp eq, %tid, %c0 : index
  %fused = scalar.xori %small, %true_c : i1
  scf.for %slot_v = [%wg to %n_all step %cgsel] {{
    %slot = index.assume %slot_v [lt(%slot_v, %tokens)] : index
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
{token_of(0)}
    %srow_v = scf.select %small, %slot, %wg : index
    %srow = index.assume %srow_v [range(%srow_v, 0, {GSEL - 1})] : index
    scf.if %fused {{
{q_to_lds(geo, "      ")}
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.if %fused {{
{map_code("      ")}
      %np_a = index.add %nv, %cbpp1 : index
      %np = index.div %np_a, %cbpp : index
      scf.for %pg = [%tid to %np step %c256] {{
{score_page(geo, "%pg", "        ")}
      }}
    }}
    scf.if %first_lane {{
      view.store %c0_i32, %ctl[%c0] : i32, view<8xi32>
      view.store %c0_i32, %ctl[%c1] : i32, view<8xi32>
      view.store %topb_i32, %ctl[%c2] : i32, view<8xi32>
    }}""")
    for shift in (24, 16, 8, 0):
        t.append(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    view.store %c0_i32, %hist[%tid] : i32, view<256xi32>
    %pf{shift} = view.load %ctl[%c0] : view<8xi32> -> i32
    %mk{shift} = view.load %ctl[%c1] : view<8xi32> -> i32
    %kr{shift} = view.load %ctl[%c2] : view<8xi32> -> i32
    %sh{shift} = scalar.constant {shift} : i32
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.for %b = [%tid to %nv step %c256] {{
      %bb = index.assume %b [lt(%b, %nv)] : index
      %v = view.load %sc_view[%srow, %bb] : view<{GSEL}x[%nb_max]xi32> -> i32
      %vm = scalar.andi %v, %mk{shift} : i32
      %match = scalar.cmpi eq, %vm, %pf{shift} : i32
      scf.if %match {{
        %vs = scalar.shrui %v, %sh{shift} : i32
        %dg = scalar.andi %vs, %c255_i32 : i32
        %dgi = index.cast %dg : i32 to index
        %dgb = index.assume %dgi [range(%dgi, 0, 255)] : index
        %old = view.atomic.rmw<addi> %c1_i32, %hist[%dgb] {{ordering = relaxed, scope = workgroup}} : i32, view<256xi32> -> i32
      }}
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %w0_{shift} = index.cmp eq, %wave, %c0 : index
    scf.if %w0_{shift} {{
      %lb = index.mul %lane, %c8 : index
      %own = scf.for %i = [%c0 to %c8 step %c1](%a = %c0_i32 : i32) -> (i32) {{
        %bin_v = index.add %lb, %i : index
        %bin = index.assume %bin_v [range(%bin_v, 0, 255)] : index
        %h = view.load %hist[%bin] : view<256xi32> -> i32
        %a2 = scalar.addi %a, %h : i32
        scf.yield %a2 : i32
      }}
      %upto = kernel.subgroup.scan<addi> %own {{mode = inclusive, direction = reverse}} : i32
      %above = scalar.subi %upto, %own : i32
      %lo_ok = scalar.cmpi slt, %above, %kr{shift} : i32
      %hi_ok = scalar.cmpi sge, %upto, %kr{shift} : i32
      %mine = scalar.andi %lo_ok, %hi_ok : i1
      scf.if %mine {{
        %c7 = index.constant 7 : index
        %fd, %fc, %ff = scf.for %i = [%c0 to %c8 step %c1](%d = %c0_i32 : i32, %cum = %above : i32, %found = %c0_i32 : i32) -> (i32, i32, i32) {{
          %bi = index.sub %c7, %i : index
          %bin_v = index.add %lb, %bi : index
          %bin = index.assume %bin_v [range(%bin_v, 0, 255)] : index
          %h = view.load %hist[%bin] : view<256xi32> -> i32
          %cum2 = scalar.addi %cum, %h : i32
          %reach = scalar.cmpi sge, %cum2, %kr{shift} : i32
          %not_yet = scalar.cmpi eq, %found, %c0_i32 : i32
          %take = scalar.andi %reach, %not_yet : i1
          %bin32 = index.cast %bin : index to i32
          %d2 = scf.select %take, %bin32, %d : i32
          %cumk = scf.select %take, %cum, %cum2 : i32
          %cum3 = scf.select %not_yet, %cumk, %cum : i32
          %f2 = scf.select %take, %c1_i32, %found : i32
          scf.yield %d2, %cum3, %f2 : i32, i32, i32
        }}
        %dsh = scalar.shli %fd, %sh{shift} : i32
        %npf = scalar.ori %pf{shift}, %dsh : i32
        %msh = scalar.shli %c255_i32, %sh{shift} : i32
        %nmk = scalar.ori %mk{shift}, %msh : i32
        %nkr = scalar.subi %kr{shift}, %fc : i32
        view.store %npf, %ctl[%c0] : i32, view<8xi32>
        view.store %nmk, %ctl[%c1] : i32, view<8xi32>
        view.store %nkr, %ctl[%c2] : i32, view<8xi32>
      }}
    }}""")
    t.append(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %thr = view.load %ctl[%c0] : view<8xi32> -> i32
    %keq = view.load %ctl[%c2] : view<8xi32> -> i32
    %rounds_a = index.add %nv, %c255 : index
    %rounds = index.div %rounds_a, %c256 : index
    %gb_f, %eb_f = scf.for %r = [%c0 to %rounds step %c1](%gb = %c0_i32 : i32, %eb = %c0_i32 : i32) -> (i32, i32) {{
      %b_v = index.madd %r, %c256, %tid : index
      %inb = index.cmp ult, %b_v, %nv : index
      %b_c = scf.select %inb, %b_v, %c0 : index
      %bb = index.assume %b_c [lt(%b_c, %nb_max)] : index
      %v = view.load %sc_view[%srow, %bb] : view<{GSEL}x[%nb_max]xi32> -> i32
      %gt0 = scalar.cmpi ugt, %v, %thr : i32
      %eq0 = scalar.cmpi eq, %v, %thr : i32
      %gt = scalar.andi %gt0, %inb : i1
      %eq = scalar.andi %eq0, %inb : i1
      %gi = scf.select %gt, %c1_i32, %c0_i32 : i32
      %ei = scf.select %eq, %c1_i32, %c0_i32 : i32
      %gs = kernel.subgroup.scan<addi> %gi {{mode = exclusive, direction = forward}} : i32
      %es = kernel.subgroup.scan<addi> %ei {{mode = exclusive, direction = forward}} : i32
      %gw = kernel.subgroup.reduce<addi> %gi : i32
      %ew = kernel.subgroup.reduce<addi> %ei : i32
      %lane0 = index.cmp eq, %lane, %c0 : index
      scf.if %lane0 {{
        view.store %gw, %wtot[%c0, %wave] : i32, view<2x8xi32>
        view.store %ew, %wtot[%c1, %wave] : i32, view<2x8xi32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %gp, %ep, %gt_all, %et_all = scf.for %j = [%c0 to %c8 step %c1](%g = %c0_i32 : i32, %e = %c0_i32 : i32, %ga = %c0_i32 : i32, %ea = %c0_i32 : i32) -> (i32, i32, i32, i32) {{
        %jb = index.assume %j [range(%j, 0, 7)] : index
        %gj = view.load %wtot[%c0, %jb] : view<2x8xi32> -> i32
        %ej = view.load %wtot[%c1, %jb] : view<2x8xi32> -> i32
        %below = index.cmp ult, %j, %wave : index
        %gadd = scf.select %below, %gj, %c0_i32 : i32
        %eadd = scf.select %below, %ej, %c0_i32 : i32
        %g2 = scalar.addi %g, %gadd : i32
        %e2 = scalar.addi %e, %eadd : i32
        %ga2 = scalar.addi %ga, %gj : i32
        %ea2 = scalar.addi %ea, %ej : i32
        scf.yield %g2, %e2, %ga2, %ea2 : i32, i32, i32, i32
      }}
      %g_w = scalar.addi %gb, %gp : i32
      %g_before = scalar.addi %g_w, %gs : i32
      %e_w = scalar.addi %eb, %ep : i32
      %e_before = scalar.addi %e_w, %es : i32
      %eq_keep = scalar.cmpi slt, %e_before, %keq : i32
      %eqk = scalar.andi %eq, %eq_keep : i1
      %take = scalar.ori %gt, %eqk : i1
      %e_cap = scalar.minsi %e_before, %keq : i32
      %at32 = scalar.addi %g_before, %e_cap : i32
      scf.if %take {{
        %at_b = scalar.assume %at32 [range(%at32, 0, {TOPB - 1})] : i32
        %at = index.cast %at_b : i32 to index
        %b32 = index.cast %bb : index to i32
        view.store %b32, %sel_view[%token, %at] : i32, view<[%tokens]x{TOPB}xi32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %gb2 = scalar.addi %gb, %gt_all : i32
      %eb2 = scalar.addi %eb, %et_all : i32
      scf.yield %gb2, %eb2 : i32, i32
    }}
  }}
  kernel.return
}}
""")
    return "\n".join(t)


def k_union(geo, listed):
    """Per listed 16-token tile (lists of qsa_plan's tiles buffer; persistent): the ascending union of its tokens' selected
    blocks and tail blocks, each with the mask of the tile tokens that attend it (bit i: token first + i; a tail block's
    keys are attended up to the token's own position): ulist[tile] = [U, 0, (block, mask) x U]. Scratch: row g of scores."""
    TOPB, KP = geo.TOPB, geo.KP
    US = ustride(geo)

    def grid(c):
        return (f"  %cg = index.constant {GSEL} : index\n  %gw = index.min {c}, %cg : index", "%gw", "%c1", "%c1", 256)
    t = [head("qsa_union", 3, grid, "%tokens_arg: index, %context_arg: index, %counts: buffer, %tiles: buffer, %info: buffer, "
              "%sel: buffer, %scores: buffer, %ulist: buffer", listed)]
    t.append(f"""  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
  %context = index.assume %context_arg [range(%context_arg, 16, {MAX_CTX})] : index
{common()}
  %c8 = index.constant 8 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %cgsel = index.constant {GSEL} : index
  %ctopb = index.constant {TOPB} : index
  %ckp = index.constant {KP} : index
  %ckp_i32 = scalar.constant {KP} : i32
  %nb_ctx = index.div %context, %ckp : index
  %nb_max = index.add %nb_ctx, %c1 : index
  %wg_id = kernel.workgroup.id<x> : index
  %wg = index.assume %wg_id [range(%wg_id, 0, {GSEL - 1})] : index
  %tid_id = kernel.workitem.id<x> : index
  %tid = index.assume %tid_id [range(%tid_id, 0, 255)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %counts_view = buffer.view %counts[%zero] : buffer -> view<4xi32>
  %n32 = view.load %counts_view[%c3] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_T // 16})] : i32
  %n_tiles = index.cast %n_b : i32 to index
  %nt_all = index.div %tokens, %c16 : index
  %tiles_view = buffer.view %tiles[%zero] : buffer -> view<[%tokens]xi32>
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %sel_view = buffer.view %sel[%zero] : buffer -> view<[%tokens]x{TOPB}xi32>
  %sc_view = buffer.view %scores[%zero] : buffer -> view<{GSEL}x[%nb_max]xi32>
  %ul_view = buffer.view %ulist[%zero] : buffer -> view<[%nt_all]x{US}xi32>
  %lds_bytes = index.constant 64 : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %wtot = buffer.view %lds[%zero] : buffer -> view<8xi32>
  %ti = index.div %tid, %c16 : index
  %tj = index.rem %tid, %c16 : index
  %ti32 = index.cast %ti : index to i32
  %bit = scalar.shli %c1_i32, %ti32 : i32
  %n_lim = index.min %n_tiles, %nt_all : index
  scf.for %s_v = [%wg to %n_lim step %cgsel] {{
    %s = index.assume %s_v [lt(%s_v, %nt_all)] : index
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %es_v = index.add %s, %c1 : index
    %es = index.assume %es_v [lt(%es_v, %tokens)] : index
    %first32 = view.load %tiles_view[%es] : view<[%tokens]xi32> -> i32
    %first_b = scalar.assume %first32 [range(%first32, 0, {MAX_T - 16})] : i32
    %first_i = index.cast %first_b : i32 to index
    %first = index.assume %first_i [lt(%first_i, %tokens)] : index
    %pos0_32 = view.load %info_view[%first, %c1] : view<[%tokens]x4xi32> -> i32
    %pos0_b = scalar.assume %pos0_32 [range(%pos0_32, 0, {MAX_CTX - 16})] : i32
    %pos0 = index.cast %pos0_b : i32 to index
    %pend = index.add %pos0, %c16 : index
    %nvl = index.div %pend, %ckp : index
    %nbu_v = index.add %nvl, %c1 : index
    %nbu = index.min %nbu_v, %nb_max : index
    scf.for %b = [%tid to %nbu step %c256] {{
      %bb = index.assume %b [lt(%b, %nb_max)] : index
      view.store %c0_i32, %sc_view[%wg, %bb] : i32, view<{GSEL}x[%nb_max]xi32>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %tok_v = index.add %first, %ti : index
    %tok = index.assume %tok_v [lt(%tok_v, %tokens)] : index
    scf.for %e = [%tj to %ctopb step %c16] {{
      %eb = index.assume %e [lt(%e, %ctopb)] : index
      %blk32 = view.load %sel_view[%tok, %eb] : view<[%tokens]x{TOPB}xi32> -> i32
      %blk_b = scalar.assume %blk32 [range(%blk32, 0, {MAX_CTX // KP - 1})] : i32
      %blk_i = index.cast %blk_b : i32 to index
      %blk = index.assume %blk_i [lt(%blk_i, %nb_max)] : index
      %old = view.atomic.rmw<addi> %bit, %sc_view[%wg, %blk] {{ordering = relaxed, scope = workgroup}} : i32, view<{GSEL}x[%nb_max]xi32> -> i32
    }}
    %tj0 = index.cmp eq, %tj, %c0 : index
    scf.if %tj0 {{
      %ti_pos = index.add %pos0, %ti : index
      %ti_end = index.add %ti_pos, %c1 : index
      %tnv = index.div %ti_end, %ckp : index
      %tnt = index.rem %ti_end, %ckp : index
      %has_tail = index.cmp ne, %tnt, %c0 : index
      scf.if %has_tail {{
        %tb = index.assume %tnv [lt(%tnv, %nb_max)] : index
        %old2 = view.atomic.rmw<addi> %bit, %sc_view[%wg, %tb] {{ordering = relaxed, scope = workgroup}} : i32, view<{GSEL}x[%nb_max]xi32> -> i32
      }}
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %rounds_a = index.add %nbu, %c255 : index
    %rounds = index.div %rounds_a, %c256 : index
    %u_f = scf.for %r = [%c0 to %rounds step %c1](%ub = %c0_i32 : i32) -> (i32) {{
      %b_v = index.madd %r, %c256, %tid : index
      %inb = index.cmp ult, %b_v, %nbu : index
      %b_c = scf.select %inb, %b_v, %c0 : index
      %bb = index.assume %b_c [lt(%b_c, %nb_max)] : index
      %m = view.load %sc_view[%wg, %bb] : view<{GSEL}x[%nb_max]xi32> -> i32
      %nz0 = scalar.cmpi ne, %m, %c0_i32 : i32
      %nz = scalar.andi %nz0, %inb : i1
      %ni = scf.select %nz, %c1_i32, %c0_i32 : i32
      %ns = kernel.subgroup.scan<addi> %ni {{mode = exclusive, direction = forward}} : i32
      %nw = kernel.subgroup.reduce<addi> %ni : i32
      %lane0 = index.cmp eq, %lane, %c0 : index
      scf.if %lane0 {{
        view.store %nw, %wtot[%wave] : i32, view<8xi32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %np, %na = scf.for %j = [%c0 to %c8 step %c1](%p = %c0_i32 : i32, %a = %c0_i32 : i32) -> (i32, i32) {{
        %jb = index.assume %j [range(%j, 0, 7)] : index
        %nj = view.load %wtot[%jb] : view<8xi32> -> i32
        %below = index.cmp ult, %j, %wave : index
        %padd = scf.select %below, %nj, %c0_i32 : i32
        %p2 = scalar.addi %p, %padd : i32
        %a2 = scalar.addi %a, %nj : i32
        scf.yield %p2, %a2 : i32, i32
      }}
      scf.if %nz {{
        %u_w = scalar.addi %ub, %np : i32
        %u32 = scalar.addi %u_w, %ns : i32
        %u_b = scalar.assume %u32 [range(%u32, 0, {16 * TOPB + 15})] : i32
        %u = index.cast %u_b : i32 to index
        %ue_v = index.madd %u, %c2, %c2 : index
        %ue = index.assume %ue_v [range(%ue_v, 2, {US - 2})] : index
        %ue1 = index.add %ue, %c1 : index
        %b32 = index.cast %bb : index to i32
        view.store %b32, %ul_view[%s, %ue] : i32, view<[%nt_all]x{US}xi32>
        view.store %m, %ul_view[%s, %ue1] : i32, view<[%nt_all]x{US}xi32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %ub2 = scalar.addi %ub, %na : i32
      scf.yield %ub2 : i32
    }}
    %t0 = index.cmp eq, %tid, %c0 : index
    scf.if %t0 {{
      view.store %u_f, %ul_view[%s, %c0] : i32, view<[%nt_all]x{US}xi32>
    }}
  }}
  kernel.return
}}
""")
    return "\n".join(t)


def flash_tiles(geo, arch):
    """The dense whole-tile prefill flash kernel of gen_flash2s.py (arch 'rdna3': the gfx11 kernel; 'rdna4': its gfx12 twin),
    unpeeled, rewritten to walk a tile's union list (qsa_union) instead of every key up to the tile: key slot k of key tile
    kt is member k % KP of union entry kt * KT / KP + k / KP; a key is attended by query column c iff bit c of its block's
    mask is set and its position <= the query's (causal: only the tail block is partly ahead). Masked keys get probability
    0 (no masked V path needed: every staged key is a real cache row or zero)."""
    import json as _json
    import subprocess
    import sys as _sys
    import tempfile
    cfg = {"hidden": geo.H, "heads": geo.QH, "kv_heads": geo.KVH, "head_dim": geo.D, "layers": geo.LAYERS, "attn_gate": True}
    with tempfile.TemporaryDirectory() as d:
        cp, op = os.path.join(d, "cfg.json"), os.path.join(d, "flash.loom")
        _json.dump(cfg, open(cp, "w"))
        env = {k: v for k, v in os.environ.items() if not k.startswith("FLASH2_")}
        env.update(LLM_CONFIG=cp, FLASH2_OUT=op, FLASH2_PEEL="0", FLASH2_SCALE=repr(geo.SCALE))
        if arch == "rdna4":
            env["FLASH2_ARCH"] = "rdna4"
        else:
            env["LOOM_RDNA4"] = "0"
        subprocess.run([_sys.executable, os.path.join(HERE, "gen_flash2s.py")], check=True, env=env)
        t = open(op).read()
    sfx = "_rdna4" if arch == "rdna4" else ""
    pre = "kernel.def target(@rdna4) " if arch == "rdna4" else "kernel.def "
    t = t[:t.index(f'{pre}export("g_attention_flash2_partial{sfx}")')]
    US = ustride(geo)
    KT = int(re.search(r"%ckt = index.constant (\d+) : index", t).group(1))
    BPT = KT // geo.KP

    def rep(a, b):
        nonlocal t
        assert t.count(a) == 1, (arch, a, t.count(a))
        t = t.replace(a, b)
    rep(f'export("g_attention_flash2{sfx}") @g_attention_flash2{sfx}(', f'export("qsa_attend_tiles{sfx}") @qsa_attend_tiles{sfx}(')
    rep("%tiles: buffer, %origins: buffer", "%tiles: buffer, %ulist: buffer, %origins: buffer")
    rep("  %key_tiles = index.div %key_tiles_round, %ckt : index\n", f"""  %ul_view = buffer.view %ulist[%origin] : buffer -> view<[%tile_count]x{US}xi32>
  %qsa_un32 = view.load %ul_view[%tile, %c0] : view<[%tile_count]x{US}xi32> -> i32
  %qsa_un_b = scalar.assume %qsa_un32 [range(%qsa_un32, 0, {16 * geo.TOPB + 16})] : i32
  %qsa_un = index.cast %qsa_un_b : i32 to index
  %c4q = index.constant {geo.KP} : index
  %c8q = index.constant {BPT} : index
  %c7q = index.constant {BPT - 1} : index
  %qsa_kt_r = index.add %qsa_un, %c7q : index
  %key_tiles = index.div %qsa_kt_r, %c8q : index
""")
    rep("  %s_view = buffer.view %s_tile[%origin] : buffer -> view<256x16xf32>\n",
        f"""  %s_view = buffer.view %s_tile[%origin] : buffer -> view<256x16xf32>
  %kpm_bytes = index.constant {2 * KT * 4} : offset
  %kpm_tile = buffer.alloca<workgroup> align(16) %kpm_bytes : buffer
  %kpm_view = buffer.view %kpm_tile[%origin] : buffer -> view<2x{KT}xi32>
""")
    rep("""      %key_pos = index.add %tile_first, %st_key : index
      %key_valid = index.cmp ule, %key_pos, %pos_last : index
""", f"""      %qsa_su = index.div %st_key, %c4q : index
      %qsa_u_v = index.madd %kt, %c8q, %qsa_su : index
      %qsa_u_in = index.cmp ult, %qsa_u_v, %qsa_un : index
      %qsa_u_c = scf.select %qsa_u_in, %qsa_u_v, %c0 : index
      %qsa_u = index.assume %qsa_u_c [range(%qsa_u_c, 0, {16 * geo.TOPB + 15})] : index
      %qsa_ue_v = index.madd %qsa_u, %c2, %c2 : index
      %qsa_ue = index.assume %qsa_ue_v [range(%qsa_ue_v, 2, {US - 2})] : index
      %qsa_ue1 = index.add %qsa_ue, %c1 : index
      %qsa_ub32 = view.load %ul_view[%tile, %qsa_ue] : view<[%tile_count]x{US}xi32> -> i32
      %qsa_um32 = view.load %ul_view[%tile, %qsa_ue1] : view<[%tile_count]x{US}xi32> -> i32
      %qsa_ub_b = scalar.assume %qsa_ub32 [range(%qsa_ub32, 0, {MAX_CTX // geo.KP - 1})] : i32
      %qsa_ub = index.cast %qsa_ub_b : i32 to index
      %qsa_mem = index.rem %st_key, %c4q : index
      %key_pos = index.madd %qsa_ub, %c4q, %qsa_mem : index
      %qsa_le = index.cmp ule, %key_pos, %pos_last : index
      %key_valid = scalar.andi %qsa_u_in, %qsa_le : i1
      %qsa_seg0 = index.cmp eq, %st_seg_value, %c0 : index
      scf.if %qsa_seg0 {{
        %qsa_kp32 = index.cast %key_pos : index to i32
        %qsa_mk = scf.select %key_valid, %qsa_um32, %c0_i32 : i32
        view.store %qsa_kp32, %kpm_view[%c0, %st_key] : i32, view<2x{KT}xi32>
        view.store %qsa_mk, %kpm_view[%c1, %st_key] : i32, view<2x{KT}xi32>
      }}
""")
    m = re.search(r"\n(  %row_off = vector.iota [^\n]*\n)", t)
    consts = "".join(f"  %qe{e} = index.constant {e} : index\n" for e in range(8))
    rep(m.group(1), m.group(1) + f"""  %qsa_lc32 = index.cast %lane_col : index to i32
  %c1_i32q = scalar.constant 1 : i32
  %qsa_zero_v = vector.splat %c0_i32 : vector<8xi32>
{consts}""")
    for n in range(KT // 16):
        g = [f"    %qk{n}_kbo = vector.splat %kbo{n} : vector<8xi32>",
             f"    %qk{n}_ri = vector.addi %qk{n}_kbo, %row_off : vector<8xi32>"]
        for e in range(8):
            g.append(f"""    %qk{n}_r{e} = vector.extract %qk{n}_ri[%qe{e}] : vector<8xi32> -> i32
    %qk{n}_x{e}_i = index.cast %qk{n}_r{e} : i32 to index
    %qk{n}_x{e} = index.assume %qk{n}_x{e}_i [range(%qk{n}_x{e}_i, 0, {KT - 1})] : index
    %qk{n}_p{e} = view.load %kpm_view[%c0, %qk{n}_x{e}] : view<2x{KT}xi32> -> i32
    %qk{n}_m{e} = view.load %kpm_view[%c1, %qk{n}_x{e}] : view<2x{KT}xi32> -> i32
    %qk{n}_s{e} = scalar.shrui %qk{n}_m{e}, %qsa_lc32 : i32
    %qk{n}_b{e} = scalar.andi %qk{n}_s{e}, %c1_i32q : i32""")
        g.append(f"    %kpos{n} = vector.from_elements " + ", ".join(f"%qk{n}_p{e}" for e in range(8)) + " : vector<8xi32>")
        g.append(f"    %qk{n}_bits = vector.from_elements " + ", ".join(f"%qk{n}_b{e}" for e in range(8)) + " : vector<8xi32>")
        g.append(f"    %member{n} = vector.cmpi ne, %qk{n}_bits, %qsa_zero_v : vector<8xi32> -> vector<8xi1>")
        rep(f"    %kpos{n} = vector.addi %base{n}_v, %row_off : vector<8xi32>\n", "\n".join(g) + "\n")
        rep(f"    %valid{n} = vector.andi %causal{n}, %winok{n} : vector<8xi1>", f"    %valid{n} = vector.andi %causal{n}, %member{n} : vector<8xi1>")
        rep(f"    %need{n} = scalar.andi %nb_diag_live{n}, %nb_live{n} : i1", f"    %need{n} = scalar.constant false : i1")
    t = t.replace("@g_kv_offset(", "@qsa_kv_offset(")
    return t


def kernels(geo, tests=False, archs=("rdna3", "rdna4")):
    """Every QSA kernel (and the helpers they call) as Loom text; TESTS adds the scalar-count _kt copies of the listed
    kernels (loom-test cannot root an indirect dispatch). ARCHS: the twins of qsa_attend_tiles to emit (rdna3: the gfx11
    kernel qsa_attend_tiles; rdna4: qsa_attend_tiles_rdna4, target(@rdna4))."""
    parts = [f"// QSA sparse attention (gen_qsa.py): indexer {geo.IH} x {geo.ID}, blocks of {geo.KP}, top {geo.TOPB} blocks + tail,\n"
             f"// dense below position {geo.NSEL}.\n",
             kv_offset_func(geo), run_func(), k_plan(geo), k_proj(geo, "k", True), k_pool(geo), k_score_chunk(geo),
             *[flash_tiles(geo, a) for a in archs]]
    for listed in ([True, False] if tests else [True]):
        parts += [k_proj(geo, "q", listed), k_qprep(geo, listed), k_topk(geo, listed), k_union(geo, listed),
                  k_attend(geo, True, listed), k_attend(geo, False, listed), k_combine(geo, listed)]
    return "\n".join(parts)


# ---------------------------------------------------------------------------------------------------------------------
# program side (the generic generator's attention layers call these)


def buffers(geo, tp="%tp", context="%context", ind="  "):
    """Per-program scratch of the QSA path, allocated like gen_llm.py's (sizes from the epoch's padded tokens TP and the
    served context). Returns the lines; the names are qsa_info, qsa_lists, qsa_counts, qsa_tiles, qsa_qraw, qsa_sel,
    qsa_scores, qsa_ulist. The split-K partials reuse the dense path's %pacc / %pml (>= TP x 256 KiB / 2 KiB; written
    after the dense combine)."""
    def per(name, n_bytes, count=tp):
        return [f"{ind}%{name}_b = index.constant {n_bytes} : offset",
                f"{ind}%{name}_size = index.scale {count}, %{name}_b : index, offset -> offset",
                f"{ind}%{name} = buffer.alloca<global> align(256) %{name}_size : buffer"]
    return "\n".join(
        per("qsa_info", 16) + per("qsa_lists", 12) +
        [f"{ind}%qsa_counts_size = index.constant 16 : offset",
         f"{ind}%qsa_counts = buffer.alloca<global> align(256) %qsa_counts_size : buffer"] +
        per("qsa_tiles", 4) + per("qsa_qraw", geo.IH * geo.ID * 4) + per("qsa_sel", geo.TOPB * 4) +
        [f"{ind}%qsa_c16 = index.constant 16 : index",
         f"{ind}%qsa_ntile = index.div {tp}, %qsa_c16 : index"] + per("qsa_ulist", ustride(geo) * 4, "%qsa_ntile") +
        [f"{ind}%qsa_scores_b = index.constant {GSEL * 4 // geo.KP} : offset",
         f"{ind}%qsa_scores_pad = index.constant {GSEL * 4} : offset",
         f"{ind}%qsa_scores_raw = index.scale {context}, %qsa_scores_b : index, offset -> offset",
         f"{ind}%qsa_scores_size = index.add %qsa_scores_raw, %qsa_scores_pad : offset",   # GSEL rows of context / KP + 1 i32
         f"{ind}%qsa_scores = buffer.alloca<global> align(256) %qsa_scores_size : buffer",
         f"{ind}%qsa_nosliding = scalar.constant 0 : i32"])


def epoch_launch(t="%t", info="%info", ind="  "):
    """Once per pass, before the dense attention's work lists are built: qsa_info (pass it, not %info, to every dense
    attention kernel and work-list builder of a QSA layer), the sparse token lists and the WMMA tile list."""
    return (f"{ind}kernel.launch @qsa_plan[{t}]({t}, {info}, %qsa_info, %qsa_lists, %qsa_counts, %qsa_tiles) : "
            f"[index](index, buffer, buffer, buffer, buffer, buffer)")


def index_launches(geo, slot, x, wk, wq, kn, qn, t="%t", info="%info", ind="  ", types=("buffer",) * 4, keys_only=False):
    """A QSA layer's indexer (after its input X, F32 [T, hidden], exists; before its attention): raw keys of every live
    token, the blocks this pass completes, the sparse tokens' normed / RoPE'd queries and their selections. SLOT: the
    layer's QSA ordinal (0, 1, ... in layer order; the MTP block's layer gets its own). WK / WQ: index_k_proj /
    index_q_proj parameter views (BF16); KN / QN: index_k_norm / index_q_norm (F32 [ID]); TYPES: their launch types (wk, wq,
    kn, qn). KEYS_ONLY: the cache side alone (raw and pooled keys; a pass whose queries nothing reads, e.g. the MTP catch-up)."""
    twk, twq, tkn, tqn = types
    ip = f"%qsa_iplane_{slot}"
    ih = f"%qsa_ihalf_{slot}"
    sc = (f"({t}, %context, %pool, {ip}_abs, {ih}, %qsa_counts, %qsa_lists, %qsa_qraw, {info}, %origins, %arena, %qsa_scores")
    sct = "index, index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer"
    return "\n".join([
        f"{ind}{ip} = index.constant {slot // 2} : index",
        f"{ind}{ih} = index.constant {slot % 2} : index",
        f"{ind}{ip}_abs = index.add %qsa_iplane0, {ip} : index",
        f"{ind}kernel.launch @qsa_index_k[{t}]({t}, %context, %pool, {ip}_abs, {ih}, {x}, {wk}, {info}, %origins, %arena) : "
        f"[index](index, index, index, index, index, buffer, {twk}, buffer, buffer, buffer)",
        f"{ind}kernel.launch @qsa_index_pool[{t}]({t}, %context, %pool, {ip}_abs, {ih}, {kn}, {info}, %origins, %arena) : "
        f"[index](index, index, index, index, index, {tkn}, buffer, buffer, buffer)",
    ] + ([] if keys_only else [
        f"{ind}kernel.launch @qsa_index_q[%qsa_counts]({t}, %qsa_counts, %qsa_lists, {x}, {wq}, %qsa_qraw) : "
        f"[buffer](index, buffer, buffer, buffer, {twq}, buffer)",
        f"{ind}kernel.launch @qsa_qprep[%qsa_counts]({t}, %qsa_counts, %qsa_lists, {info}, {qn}, %qsa_qraw) : "
        f"[buffer](index, buffer, buffer, buffer, {tqn}, buffer)",
        f"{ind}kernel.launch @qsa_score_chunk[%context]{sc}) : [index]({sct})",
        f"{ind}kernel.launch @qsa_topk[%qsa_counts]{sc}, %qsa_sel) : [buffer]({sct}, buffer)",
    ]))


def attend_launches(layer, q="%q", gate="%gate", o="%o", t="%t", info="%info", tiles_kernel="@qsa_attend_tiles", ind="  "):
    """A QSA layer's sparse attention (after the dense attention of the layer ran on qsa_info): the sparse tokens' gated
    output rows of O. LAYER: the KV plane pair index the dense kernels use (K plane = 2 LAYER). TILES_KERNEL: the
    program's dual-target symbol of qsa_attend_tiles / qsa_attend_tiles_rdna4 (gen_llm's template pair)."""
    sig = "[buffer](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
    return "\n".join([
        f"{ind}kernel.launch @qsa_attend_split[%qsa_counts]({t}, %context, %pool, {layer}, %qsa_counts, %qsa_lists, %qsa_sel, {q}, "
        f"{info}, %origins, %arena, %pacc, %pml) : {sig}",
        f"{ind}kernel.launch @qsa_attend_combine[%qsa_counts]({t}, %qsa_counts, %qsa_lists, %pacc, %pml, {gate}, {o}) : "
        f"[buffer](index, buffer, buffer, buffer, buffer, buffer, buffer)",
        f"{ind}kernel.launch @qsa_attend_whole[%qsa_counts]({t}, %context, %pool, {layer}, %qsa_counts, %qsa_lists, %qsa_sel, {q}, "
        f"{info}, %origins, %arena, {gate}, {o}) : {sig}",
        f"{ind}kernel.launch @qsa_union[%qsa_counts]({t}, %context, %qsa_counts, %qsa_tiles, {info}, %qsa_sel, %qsa_scores, "
        f"%qsa_ulist) : [buffer](index, index, buffer, buffer, buffer, buffer, buffer, buffer)",
        f"{ind}kernel.launch {tiles_kernel}[{t}]({t}, {layer}, %qsa_nosliding, %context, %pool, {q}, {gate}, {info}, %qsa_tiles, "
        f"%qsa_ulist, %origins, %arena, {o}) : [index](index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, "
        f"buffer, buffer, buffer)",
    ])


def arena_planes(n_qsa):
    """Extra pool-wide planes of the arena for N_QSA QSA layers (two per plane)."""
    return (n_qsa + 1) // 2


if __name__ == "__main__":
    import json
    import sys
    cfg = json.load(open(sys.argv[1]))
    geo = Geo(cfg)
    sys.stdout.write(kernels(geo, tests="--tests" in sys.argv))   # both twins: the module needs @rdna3 / @rdna4 targets

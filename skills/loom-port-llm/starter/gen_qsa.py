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

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GMAX = 64        # persistent workgroups of qsa_select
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
// [all, split, whole, 0]. List order is arbitrary (atomics); every result is per token, so order never changes a value.
kernel.def export("qsa_plan") @qsa_plan(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %info: buffer, %qinfo: buffer, %lists: buffer, %counts: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, {MAX_T})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
{common()}
  %c256 = index.constant 256 : index
  %nsel = scalar.constant {geo.NSEL} : i32
  %lds_bytes = index.constant 16 : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %ctr = buffer.view %lds[%zero] : buffer -> view<4xi32>
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {{
    view.store %c0_i32, %ctr[%c0] : i32, view<4xi32>
    view.store %c0_i32, %ctr[%c1] : i32, view<4xi32>
    view.store %c0_i32, %ctr[%c2] : i32, view<4xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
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
      %slot2_32 = view.atomic.rmw<addi> %c1_i32, %ctr[%which] {{ordering = relaxed, scope = workgroup}} : i32, view<4xi32> -> i32
      %slot2_b = scalar.assume %slot2_32 [range(%slot2_32, 0, {MAX_T - 1})] : i32
      %slot2_i = index.cast %slot2_b : i32 to index
      %slot2 = index.assume %slot2_i [lt(%slot2_i, %tokens)] : index
      view.store %token32, %list_view[%which, %slot2] : i32, view<3x[%tokens]xi32>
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
    view.store %c0_i32, %counts_view[%c3] : i32, view<4xi32>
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


def k_select(geo, listed):
    """Per sparse token (persistent: workgroup g takes lists[0][g], [g + G], ...): the indexer query (RMSNorm per head,
    RoPE at the position) in LDS; lane L scores the visible blocks [L c, (L + 1) c) (c = ceil(nv / 256)) into its own
    stretch of scores[g] (each lane only ever reads what it wrote); a 4 x 8-bit radix select over the score bits finds
    the TOPB-th largest value T and how many of the equal ones to keep (the earliest); compaction writes the selected
    block indices in ascending order to sel[token]."""
    ID, IH, IDL, TOPB = geo.ID, geo.IH, geo.IDL, geo.TOPB
    NCH = ID // 8
    w_idx = f(1.0 / math.sqrt(ID))

    def grid(c):
        return (f"  %cg = index.constant {GMAX} : index\n  %gw = index.min {c}, %cg : index", "%gw", "%c1", "%c1", 256)
    t = [head("qsa_select", 0, grid, "%tokens_arg: index, %context_arg: index, %pool_arg: index, %iplane: index, %ihalf: index, "
              "%counts: buffer, %lists: buffer, %qraw: buffer, %q_norm: buffer, %info: buffer, %origins: buffer, %arena: buffer, "
              "%scores: buffer, %sel: buffer", listed)]
    t.append(f"""{common()}
{bounds()}
  %c8 = index.constant 8 : index
  %c31 = index.constant 31 : index
  %c32 = index.constant 32 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %ckp = index.constant {geo.KP} : index
  %ckp1 = index.constant {geo.KP - 1} : index
  %ctopb = index.constant {TOPB} : index
  %cgmax = index.constant {GMAX} : index
  %c255_i32 = scalar.constant 255 : i32
  %c8_i32 = scalar.constant 8 : i32
  %topb_i32 = scalar.constant {TOPB} : i32
  %irow = index.constant {geo.IROW} : offset
  %pooled_at = index.constant {2 * ID} : offset
  %half_off = index.scale %ihalf, %irow : index, offset -> offset
  %w_head = scalar.constant {w_idx} : f32
{rope_consts(geo)}
  %wg_id = kernel.workgroup.id<x> : index
  %wg = index.assume %wg_id [range(%wg_id, 0, {GMAX - 1})] : index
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
  %nb_ctx = index.div %context, %ckp : index
  %nb_max = index.add %nb_ctx, %c1 : index   // the scores stride: nv <= context / KP < nb_max
  %list_view = buffer.view %lists[%zero] : buffer -> view<3x[%tokens]xi32>
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %qraw_view = buffer.view %qraw[%zero] : buffer -> view<[%tokens]x{IH}x{ID}xf32>
  %qn_view = buffer.view %q_norm[%zero] : buffer -> view<{ID}xf32>
  %sel_view = buffer.view %sel[%zero] : buffer -> view<[%tokens]x{TOPB}xi32>
  %sc_view = buffer.view %scores[%zero] : buffer -> view<{GMAX}x[%nb_max]xi32>
  // LDS: q [IH x ID] f32 | histogram [256] | control [8] | per-lane counts gt [256], eq [256] | wave totals [2 x 8]
  %lds_bytes = index.constant {IH * ID * 4 + 1024 + 32 + 2048 + 64} : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %qs = buffer.view %lds[%zero] : buffer -> view<{IH}x{ID}xf32>
  %hist_off = index.constant {IH * ID * 4} : offset
  %hist = buffer.view %lds[%hist_off] : buffer -> view<256xi32>
  %ctl_off = index.constant {IH * ID * 4 + 1024} : offset
  %ctl = buffer.view %lds[%ctl_off] : buffer -> view<8xi32>
  %cnt_off = index.constant {IH * ID * 4 + 1024 + 32} : offset
  %cnt = buffer.view %lds[%cnt_off] : buffer -> view<2x256xi32>
  %wt_off = index.constant {IH * ID * 4 + 1024 + 32 + 2048} : offset
  %wtot = buffer.view %lds[%wt_off] : buffer -> view<2x8xi32>
  %first_lane = index.cmp eq, %tid, %c0 : index
  scf.for %slot_v = [%wg to %n_all step %cgmax] {{
    %slot = index.assume %slot_v [lt(%slot_v, %tokens)] : index
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %tok32 = view.load %list_view[%c0, %slot] : view<3x[%tokens]xi32> -> i32
    %tok_b = scalar.assume %tok32 [range(%tok32, 0, {MAX_T - 1})] : i32
    %tok_i = index.cast %tok_b : i32 to index
    %token = index.assume %tok_i [lt(%tok_i, %tokens)] : index
    %row32 = view.load %info_view[%token, %c0] : view<[%tokens]x4xi32> -> i32
    %pos32 = view.load %info_view[%token, %c1] : view<[%tokens]x4xi32> -> i32
    %row_b = scalar.assume %row32 [range(%row32, 0, 2147483646)] : i32
    %row = index.cast %row_b : i32 to index
    %pos_b = scalar.assume %pos32 [range(%pos32, {geo.NSEL}, {MAX_CTX - 1})] : i32
    %position = index.cast %pos_b : i32 to index
    %pos_f = scalar.sitofp %pos_b : i32 to f32
    %end = index.add %position, %c1 : index
    %nv_v = index.div %end, %ckp : index
    %nv = index.assume %nv_v [range(%nv_v, {TOPB + 1}, {MAX_CTX // geo.KP}), lt(%nv_v, %nb_max)] : index
    // the indexer query: waves 0..IH-1, head = wave, lane dims lane + 32 j
    %is_q = index.cmp ult, %wave, %c{IH}_w : index
    scf.if %is_q {{
      %qh = index.assume %wave [range(%wave, 0, {IH - 1})] : index""")
    t[-1] = t[-1].replace(f"%c{IH}_w", "%cih")
    t[-1] = t[-1].replace("  %ctopb = index.constant", f"  %cih = index.constant {IH} : index\n  %ctopb = index.constant", 1)
    for j in range(IDL):
        t.append(f"""      %qd{j}c = index.constant {32 * j} : index
      %qd{j} = index.add %lane, %qd{j}c : index
      %qx{j} = view.load %qraw_view[%token, %qh, %qd{j}] : view<[%tokens]x{IH}x{ID}xf32> -> f32""")
    t.append("      %qq0 = scalar.mulf %qx0, %qx0 : f32")
    for j in range(1, IDL):
        t.append(f"      %qq{j} = scalar.fmaf %qx{j}, %qx{j}, %qq{j - 1} : f32")
    t.append(f"""      %qss = kernel.subgroup.reduce<addf> %qq{IDL - 1} : f32
      %q_dims = scalar.constant {float(ID)!r} : f32
      %q_eps = scalar.constant {geo.EPS!r} : f32
      %qmean = scalar.divf %qss, %q_dims : f32
      %qstable = scalar.addf %qmean, %q_eps : f32
      %qinv = scalar.rsqrtf %qstable : f32""")
    for j in range(IDL):
        t.append(f"""      %qw{j} = view.load %qn_view[%qd{j}] : view<{ID}xf32> -> f32
      %qn{j}a = scalar.mulf %qx{j}, %qinv : f32
      %qn{j} = scalar.mulf %qn{j}a, %qw{j} : f32""")
    t.append(rope_code(geo, "%pos_f", "      ", "q"))
    t.append(rotate(geo, "qn", "qr", "%qcos", "%qsin", "      "))
    for j in range(IDL):
        t.append(f"      view.store %qr{j}, %qs[%qh, %qd{j}] : f32, view<{IH}x{ID}xf32>")
    t.append(f"""    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    // scores of this lane's blocks [b0, b1)
    %per_a = index.add %nv, %c255 : index
    %per = index.div %per_a, %c256 : index
    %b0_v = index.mul %tid, %per : index
    %b0 = index.min %b0_v, %nv : index
    %b1_v = index.add %b0, %per : index
    %b1 = index.min %b1_v, %nv : index
    scf.for %b = [%b0 to %b1 step %c1] {{
      %bb = index.assume %b [lt(%b, %nv)] : index
      %kpos_a = index.mul %bb, %ckp : index
      %kpos = index.add %kpos_a, %ckp1 : index
      %kb = func.call @qsa_kv_offset(%origins, %row, %kpos, %blocks, %iplane, %pool) : (buffer, index, index, index, index, index) -> (offset)
      %ko_a = index.add %kb, %half_off : offset
      %ko = index.add %ko_a, %pooled_at : offset
      %kv = buffer.view %arena[%ko] : buffer -> view<{NCH}x8xf16>""")
    for h in range(IH):
        t.append(f"      %acc{h}_0 = vector.splat %zero_f : vector<8xf32>")
    for c in range(NCH):
        t.append(f"""      %kh{c} = vector.load %kv[%c{c}_k, %c0] : view<{NCH}x8xf16> -> vector<8xf16>
      %kf{c} = vector.extf %kh{c} : vector<8xf16> to vector<8xf32>""")
        for h in range(IH):
            t.append(f"""      %qc{h}_{c} = vector.load %qs[%c{h}_h, %c{8 * c}_d] : view<{IH}x{ID}xf32> -> vector<8xf32>
      %acc{h}_{c + 1} = vector.fmaf %qc{h}_{c}, %kf{c}, %acc{h}_{c} : vector<8xf32>""")
    sc = "%zero_f"
    for h in range(IH):
        t.append(f"""      %dot{h} = vector.reduce<addf> %acc{h}_{NCH}, %zero_f : vector<8xf32>, f32
      %pos{h} = scalar.cmpf ogt, %dot{h}, %zero_f : f32
      %relu{h} = scf.select %pos{h}, %dot{h}, %zero_f : f32
      %wr{h} = scalar.mulf %relu{h}, %w_head : f32
      %sc{h} = scalar.addf {sc}, %wr{h} : f32""")
        sc = f"%sc{h}"
    t.append(f"""      %bits = scalar.bitcast {sc} : f32 to i32
      view.store %bits, %sc_view[%wg, %bb] : i32, view<{GMAX}x[%nb_max]xi32>
    }}
    // radix select: T = the TOPB-th largest score bits (nonnegative floats order as unsigned integers)""")
    consts = "\n".join([f"  %c{c}_k = index.constant {c} : index" for c in range(NCH)] +
                       [f"  %c{h}_h = index.constant {h} : index" for h in range(IH)] +
                       [f"  %c{8 * c}_d = index.constant {8 * c} : index" for c in range(NCH)])
    t[1] = t[1].replace("  %wg_id = kernel.workgroup.id<x> : index", consts + "\n  %wg_id = kernel.workgroup.id<x> : index", 1)
    t.append("""    scf.if %first_lane {
      view.store %c0_i32, %ctl[%c0] : i32, view<8xi32>
      view.store %c0_i32, %ctl[%c1] : i32, view<8xi32>
      view.store %topb_i32, %ctl[%c2] : i32, view<8xi32>
    }""")
    for shift in (24, 16, 8, 0):
        t.append(f"""    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    view.store %c0_i32, %hist[%tid] : i32, view<256xi32>
    %pf{shift} = view.load %ctl[%c0] : view<8xi32> -> i32
    %mk{shift} = view.load %ctl[%c1] : view<8xi32> -> i32
    %kr{shift} = view.load %ctl[%c2] : view<8xi32> -> i32
    %sh{shift} = scalar.constant {shift} : i32
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.for %b = [%b0 to %b1 step %c1] {{
      %bb = index.assume %b [lt(%b, %nv)] : index
      %v = view.load %sc_view[%wg, %bb] : view<{GMAX}x[%nb_max]xi32> -> i32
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
    // wave 0: lane l owns bins 8l..8l+7; above_l = the counts of the bins of the lanes above it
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
      view.store %own, %cnt[%c0, %lane] : i32, view<2x256xi32>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.if %w0_{shift} {{
      %lb = index.mul %lane, %c8 : index
      %lp = index.add %lane, %c1 : index
      %above = scf.for %j = [%lp to %c32 step %c1](%a = %c0_i32 : i32) -> (i32) {{
        %jb = index.assume %j [range(%j, 0, 31)] : index
        %o = view.load %cnt[%c0, %jb] : view<2x256xi32> -> i32
        %a2 = scalar.addi %a, %o : i32
        scf.yield %a2 : i32
      }}
      %own = view.load %cnt[%c0, %lane] : view<2x256xi32> -> i32
      %upto = scalar.addi %above, %own : i32
      %lo_ok = scalar.cmpi slt, %above, %kr{shift} : i32
      %hi_ok = scalar.cmpi sge, %upto, %kr{shift} : i32
      %mine = scalar.andi %lo_ok, %hi_ok : i1
      scf.if %mine {{
        // descending over this lane's bins: the bin where the running count reaches the remaining rank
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
    // compaction: lane counts above / equal to T, exclusive prefix over the lanes (wave prefix + wave totals)
    %ngt, %neq = scf.for %b = [%b0 to %b1 step %c1](%g = %c0_i32 : i32, %e = %c0_i32 : i32) -> (i32, i32) {{
      %bb = index.assume %b [lt(%b, %nv)] : index
      %v = view.load %sc_view[%wg, %bb] : view<{GMAX}x[%nb_max]xi32> -> i32
      %gt = scalar.cmpi ugt, %v, %thr : i32
      %eq = scalar.cmpi eq, %v, %thr : i32
      %gi = scf.select %gt, %c1_i32, %c0_i32 : i32
      %ei = scf.select %eq, %c1_i32, %c0_i32 : i32
      %g2 = scalar.addi %g, %gi : i32
      %e2 = scalar.addi %e, %ei : i32
      scf.yield %g2, %e2 : i32, i32
    }}
    view.store %ngt, %cnt[%c0, %tid] : i32, view<2x256xi32>
    view.store %neq, %cnt[%c1, %tid] : i32, view<2x256xi32>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %wbase = index.mul %wave, %c32 : index
    %wg_pre, %we_pre = scf.for %j = [%c0 to %lane step %c1](%g = %c0_i32 : i32, %e = %c0_i32 : i32) -> (i32, i32) {{
      %jj_v = index.add %wbase, %j : index
      %jj = index.assume %jj_v [range(%jj_v, 0, 255)] : index
      %gj = view.load %cnt[%c0, %jj] : view<2x256xi32> -> i32
      %ej = view.load %cnt[%c1, %jj] : view<2x256xi32> -> i32
      %g2 = scalar.addi %g, %gj : i32
      %e2 = scalar.addi %e, %ej : i32
      scf.yield %g2, %e2 : i32, i32
    }}
    %is_last = index.cmp eq, %lane, %c31 : index
    scf.if %is_last {{
      %gt_tot = scalar.addi %wg_pre, %ngt : i32
      %eq_tot = scalar.addi %we_pre, %neq : i32
      view.store %gt_tot, %wtot[%c0, %wave] : i32, view<2x8xi32>
      view.store %eq_tot, %wtot[%c1, %wave] : i32, view<2x8xi32>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %gw_pre, %ew_pre = scf.for %j = [%c0 to %wave step %c1](%g = %wg_pre : i32, %e = %we_pre : i32) -> (i32, i32) {{
      %jb = index.assume %j [range(%j, 0, 7)] : index
      %gj = view.load %wtot[%c0, %jb] : view<2x8xi32> -> i32
      %ej = view.load %wtot[%c1, %jb] : view<2x8xi32> -> i32
      %g2 = scalar.addi %g, %gj : i32
      %e2 = scalar.addi %e, %ej : i32
      scf.yield %g2, %e2 : i32, i32
    }}
    %gf, %ef = scf.for %b = [%b0 to %b1 step %c1](%g = %gw_pre : i32, %e = %ew_pre : i32) -> (i32, i32) {{
      %bb = index.assume %b [lt(%b, %nv)] : index
      %v = view.load %sc_view[%wg, %bb] : view<{GMAX}x[%nb_max]xi32> -> i32
      %gt = scalar.cmpi ugt, %v, %thr : i32
      %eq = scalar.cmpi eq, %v, %thr : i32
      %eq_keep = scalar.cmpi slt, %e, %keq : i32
      %eqk = scalar.andi %eq, %eq_keep : i1
      %take = scalar.ori %gt, %eqk : i1
      %e_cap = scalar.minsi %e, %keq : i32
      %at32 = scalar.addi %g, %e_cap : i32
      scf.if %take {{
        %at_b = scalar.assume %at32 [range(%at32, 0, {TOPB - 1})] : i32
        %at = index.cast %at_b : i32 to index
        %b32 = index.cast %bb : index to i32
        view.store %b32, %sel_view[%token, %at] : i32, view<[%tokens]x{TOPB}xi32>
      }}
      %gi = scf.select %gt, %c1_i32, %c0_i32 : i32
      %ei = scf.select %eq, %c1_i32, %c0_i32 : i32
      %g2 = scalar.addi %g, %gi : i32
      %e2 = scalar.addi %e, %ei : i32
      scf.yield %g2, %e2 : i32, i32
    }}
  }}
  kernel.return
}}
""")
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


def kernels(geo, tests=False):
    """Every QSA kernel (and the helpers they call) as Loom text; TESTS adds the scalar-count _kt copies of the listed
    kernels (loom-test cannot root an indirect dispatch)."""
    parts = [f"// QSA sparse attention (gen_qsa.py): indexer {geo.IH} x {geo.ID}, blocks of {geo.KP}, top {geo.TOPB} blocks + tail,\n"
             f"// dense below position {geo.NSEL}.\n",
             kv_offset_func(geo), run_func(), k_plan(geo), k_proj(geo, "k", True), k_pool(geo)]
    for listed in ([True, False] if tests else [True]):
        parts += [k_proj(geo, "q", listed), k_select(geo, listed), k_attend(geo, True, listed), k_attend(geo, False, listed),
                  k_combine(geo, listed)]
    return "\n".join(parts)


# ---------------------------------------------------------------------------------------------------------------------
# program side (the generic generator's attention layers call these)


def buffers(geo, tp="%tp", context="%context", ind="  "):
    """Per-program scratch of the QSA path, allocated like gen_llm.py's (sizes from the epoch's padded tokens TP and the
    served context). Returns the lines; the names are qsa_info, qsa_lists, qsa_counts, qsa_qraw, qsa_sel, qsa_scores.
    The split-K partials reuse the dense path's %pacc / %pml (>= TP x 256 KiB / 2 KiB; written after the dense combine)."""
    return "\n".join([
        f"{ind}%qsa_info_b = index.constant 16 : offset",
        f"{ind}%qsa_info_size = index.scale {tp}, %qsa_info_b : index, offset -> offset",
        f"{ind}%qsa_info = buffer.alloca<global> align(256) %qsa_info_size : buffer",
        f"{ind}%qsa_lists_b = index.constant 12 : offset",
        f"{ind}%qsa_lists_size = index.scale {tp}, %qsa_lists_b : index, offset -> offset",
        f"{ind}%qsa_lists = buffer.alloca<global> align(256) %qsa_lists_size : buffer",
        f"{ind}%qsa_counts_size = index.constant 16 : offset",
        f"{ind}%qsa_counts = buffer.alloca<global> align(256) %qsa_counts_size : buffer",
        f"{ind}%qsa_qraw_b = index.constant {geo.IH * geo.ID * 4} : offset",
        f"{ind}%qsa_qraw_size = index.scale {tp}, %qsa_qraw_b : index, offset -> offset",
        f"{ind}%qsa_qraw = buffer.alloca<global> align(256) %qsa_qraw_size : buffer",
        f"{ind}%qsa_sel_b = index.constant {geo.TOPB * 4} : offset",
        f"{ind}%qsa_sel_size = index.scale {tp}, %qsa_sel_b : index, offset -> offset",
        f"{ind}%qsa_sel = buffer.alloca<global> align(256) %qsa_sel_size : buffer",
        f"{ind}%qsa_scores_b = index.constant {GMAX * 4 // geo.KP} : offset",
        f"{ind}%qsa_scores_pad = index.constant {GMAX * 4} : offset",
        f"{ind}%qsa_scores_raw = index.scale {context}, %qsa_scores_b : index, offset -> offset",
        f"{ind}%qsa_scores_size = index.add %qsa_scores_raw, %qsa_scores_pad : offset",   # GMAX rows of context / KP + 1 i32
        f"{ind}%qsa_scores = buffer.alloca<global> align(256) %qsa_scores_size : buffer",
    ])


def epoch_launch(t="%t", info="%info", ind="  "):
    """Once per pass, before the dense attention's work lists are built: qsa_info (pass it, not %info, to every dense
    attention kernel and work-list builder of a QSA layer) and the sparse token lists."""
    return (f"{ind}kernel.launch @qsa_plan[{t}]({t}, {info}, %qsa_info, %qsa_lists, %qsa_counts) : "
            f"[index](index, buffer, buffer, buffer, buffer)")


def index_launches(geo, slot, x, wk, wq, kn, qn, t="%t", info="%info", ind="  "):
    """A QSA layer's indexer (after its input X, F32 [T, hidden], exists; before its attention): raw keys of every live
    token, the blocks this pass completes, the sparse tokens' queries and their selections. SLOT: the layer's QSA
    ordinal (0, 1, ... in layer order; the MTP block's layer gets its own). WK / WQ: index_k_proj / index_q_proj
    parameter views (BF16); KN / QN: index_k_norm / index_q_norm (F32 [ID])."""
    ip = f"%qsa_iplane_{slot}"
    ih = f"%qsa_ihalf_{slot}"
    return "\n".join([
        f"{ind}{ip} = index.constant {slot // 2} : index",
        f"{ind}{ih} = index.constant {slot % 2} : index",
        f"{ind}{ip}_abs = index.add %qsa_iplane0, {ip} : index",
        f"{ind}kernel.launch @qsa_index_k[{t}]({t}, %context, %pool, {ip}_abs, {ih}, {x}, {wk}, {info}, %origins, %arena) : "
        f"[index](index, index, index, index, index, buffer, buffer, buffer, buffer, buffer)",
        f"{ind}kernel.launch @qsa_index_pool[{t}]({t}, %context, %pool, {ip}_abs, {ih}, {kn}, {info}, %origins, %arena) : "
        f"[index](index, index, index, index, index, buffer, buffer, buffer, buffer)",
        f"{ind}kernel.launch @qsa_index_q[%qsa_counts]({t}, %qsa_counts, %qsa_lists, {x}, {wq}, %qsa_qraw) : "
        f"[buffer](index, buffer, buffer, buffer, buffer, buffer)",
        f"{ind}kernel.launch @qsa_select[%qsa_counts]({t}, %context, %pool, {ip}_abs, {ih}, %qsa_counts, %qsa_lists, %qsa_qraw, {qn}, "
        f"{info}, %origins, %arena, %qsa_scores, %qsa_sel) : [buffer](index, index, index, index, index, buffer, buffer, buffer, "
        f"buffer, buffer, buffer, buffer, buffer, buffer)",
    ])


def attend_launches(layer, q="%q", gate="%gate", o="%o", t="%t", info="%info", ind="  "):
    """A QSA layer's sparse attention (after the dense attention of the layer ran on qsa_info): the sparse tokens' gated
    output rows of O. LAYER: the KV plane pair index the dense kernels use (K plane = 2 LAYER)."""
    sig = "[buffer](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)"
    return "\n".join([
        f"{ind}kernel.launch @qsa_attend_split[%qsa_counts]({t}, %context, %pool, {layer}, %qsa_counts, %qsa_lists, %qsa_sel, {q}, "
        f"{info}, %origins, %arena, %pacc, %pml) : {sig}",
        f"{ind}kernel.launch @qsa_attend_combine[%qsa_counts]({t}, %qsa_counts, %qsa_lists, %pacc, %pml, {gate}, {o}) : "
        f"[buffer](index, buffer, buffer, buffer, buffer, buffer, buffer)",
        f"{ind}kernel.launch @qsa_attend_whole[%qsa_counts]({t}, %context, %pool, {layer}, %qsa_counts, %qsa_lists, %qsa_sel, {q}, "
        f"{info}, %origins, %arena, {gate}, {o}) : {sig}",
    ])


def arena_planes(n_qsa):
    """Extra pool-wide planes of the arena for N_QSA QSA layers (two per plane)."""
    return (n_qsa + 1) // 2


if __name__ == "__main__":
    import json
    import sys
    cfg = json.load(open(sys.argv[1]))
    geo = Geo(cfg)
    sys.stdout.write(kernels(geo, tests="--tests" in sys.argv))

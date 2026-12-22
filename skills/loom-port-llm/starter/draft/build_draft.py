"""Serving-glue patches for speculative decoding (build.py applies them when a drafter is selected).

prepare.loom: one verify and one drafter catch-up (warm) stage per packing shape next to the ordinary
  advance stage, and proposal stages for power-of-two cohorts (1, 2, 4, ... up to the largest span count).
storage.loom: the drafter's allocations: carry (MTP hidden per resident/checkpoint owner), committed
  packet, verification results (two feedback banks), draft K/V cache (same page ids as the target pool),
  draft page table; final hidden rows in the residual allocation.
control.loom: control state grows to 2048 header bytes (sampling records move from 640 to 2048);
  encode_epoch places speculative spans (anchor + placeholder slots) at packed cursors and marks them in the
  device plan copy (flags bit 4, credit in bits 8..15); publish_epoch reads verification results; epoch
  runs propose -> verify (or advance) -> warm.
Native contract: hrx-system loom/src/loom/serve/service/text/{model,storage,epoch}.h (hrx-loom 0.2.0).
"""
import os
import re


def hx(s):
    return s.encode().hex()


SAMPLING = 2048          # control-state byte offset of the per-row sampling records
VERIFY_TABLE, WARM_TABLE = 640, 1152
PROPOSE_FIRST, PROPOSE_LEVELS, DRAFT_KIND = 1664, 1668, 1672
# Occupancy gate (SPEC_OCC_MIN=N, default 2; 0 = off): an epoch whose spans are ALL speculative and number >= N verifies only
# the anchors (1 token per span, the plain decode shape) instead of depth+1 tokens per span. encode_epoch decides and leaves
# the shape index + 1 at GATE_FLAG; GATE_TABLE[s] holds the index + 1 of the packing shape with s tokens in s spans.
GATE_FLAG, GATE_TABLE, GATE_SLOTS = 1676, 1700, 32
OCC_MIN, CTX_MAX = 2, 0
# Warm skip past the context gate (DRAFT_WARM_CTX_SKIP=1, choice draft.warm.ctx_skip; needs a context gate): an epoch whose
# spans ALL start at or past ctx_max runs no drafter catch-up stage. No span there drafts again (positions only grow and
# drafting needs every span below ctx_max), and a proposal at p < ctx_max reads drafter K/V of positions < p only, so the
# skipped positions are never read: acceptance and output are unchanged; the long-context decode epoch (gated) and every
# prefill chunk past ctx_max lose one stage execution. encode_epoch leaves 1 at WARM_SKIP when it applies.
WARM_SKIP = 1680
WARM_CTX_SKIP = False
# Reduced depth at occupancy (SPEC_OCC_DEPTH=D, choice draft.gate.occ_depth; needs the occupancy gate): an epoch the occupancy gate
# would cut to its anchors verifies D drafts per span instead (D + 1 tokens per span, the packing shape GATE2_TABLE[s] names: s spans
# of D + 1 tokens) when that shape exists, else it stays anchor-only. The proposals still draft depth tokens per block but publish
# only the first length - 1 into the verifier's slots (g_dfl_publish). The context gate still wins (anchors only past ctx_max).
GATE2_TABLE = 1840
OCC_DEPTH = 0
# MTP proposals of a reduced epoch run OCC_DEPTH rounds, not draft_depth: a second set of proposal stages (one per cohort level,
# stage tags 32 + level) carries llm.width = OCC_DEPTH + 1; its first stage id sits at RED_PROPOSE_FIRST and the epoch picks it
# when the gate reduced the epoch. The rounds it drops wrote only slots past the reduced span length (never verified): same output.
RED_PROPOSE_FIRST = 1968
# DFlash proposals of a reduced epoch (SPEC_OCC_RED_DFLASH=1, choice draft.gate.occ_red_dflash): the same second set of proposal
# stages with llm.width = OCC_DEPTH + 1, so each block is [anchor, <mask> x OCC_DEPTH] (gen_dflash reads the block length from
# llm.width) instead of draft_depth + 1 rows of which publication keeps OCC_DEPTH: fewer drafter and proposal-head rows per epoch.
def red_kinds():
    return ("mtp", "dflash") if os.environ.get("SPEC_OCC_RED_DFLASH", "0") == "1" else ("mtp",)
# Adaptive depth (SPEC_ADAPT_LOW=L, choice draft.depth.adaptive_low, default 0 = off; L + 1 a power of two, L < draft_depth): one
# speculative stream drafts L tokens (its own proposal stage, llm.width = L + 1, and the (L + 1 tokens, 1 span) verify shape) until
# SPEC_ADAPT_RUN epochs in a row (default 2) publish at least SPEC_ADAPT_UP tokens each (default L + 1: every draft accepted), then
# draft_depth tokens while epochs keep publishing that many. Only the number of drafts changes; every committed token
# is still the target's, but a deep epoch's 16 rows can take another kernel (GEMM_MID: f16 instead of int8) and so another near-tie. ADAPT_STATE holds the shape index + 1, the stage id
# and the epoch's flag, then one word per resident row (row mod 8): its run of such epochs. An epoch of 2 to 4 speculative spans that the gates above
# leave alone always drafts L (ADAPT_MULTI: the shapes of 2 and 4 blocks; 3 spans run in the latter): 3 x 16 rows of deep drafts halved the 3-stream speed.
ADAPT_STATE, ADAPT_ROWS, ADAPT_MULTI = 1972, 8, 2016
ADAPT_LOW = ADAPT_UP = 0
ADAPT_RUN = 2


def set_gates(cfg, draft):
    """The two gates, each an env switch (SPEC_OCC_MIN, SPEC_CTX_MAX) that wins over cfg["drafter"] ("occ_min", "ctx_max",
    written by tune.py) and defaults to occupancy 2 / no context limit. 0 turns a gate off. Occupancy: epochs with >= occ_min
    streams verify anchors only. Context: an epoch with any span at causal position >= ctx_max does too (long-context
    verification costs depth + 1 attention passes per span, which low acceptance does not repay)."""
    global OCC_MIN, CTX_MAX, WARM_CTX_SKIP, OCC_DEPTH, ADAPT_LOW, ADAPT_UP, ADAPT_RUN
    d = cfg.get("drafter") or {}
    OCC_MIN = int(os.environ["SPEC_OCC_MIN"] or 0) if "SPEC_OCC_MIN" in os.environ else int(d.get("occ_min", 2) or 0)
    CTX_MAX = int(os.environ["SPEC_CTX_MAX"] or 0) if "SPEC_CTX_MAX" in os.environ else int(d.get("ctx_max", 0) or 0)
    WARM_CTX_SKIP = bool(CTX_MAX) and os.environ.get("DRAFT_WARM_CTX_SKIP", "0") == "1"
    OCC_DEPTH = int(os.environ.get("SPEC_OCC_DEPTH", "0") or 0) if OCC_MIN else 0
    assert 0 <= OCC_DEPTH <= 6, f"SPEC_OCC_DEPTH={OCC_DEPTH}: 0..6"
    ADAPT_LOW = int(os.environ.get("SPEC_ADAPT_LOW", "0") or 0)
    ADAPT_UP = int(os.environ.get("SPEC_ADAPT_UP", "0") or 0) or ADAPT_LOW + 1
    ADAPT_RUN = int(os.environ.get("SPEC_ADAPT_RUN", "0") or 0) or 2
    if ADAPT_LOW:
        assert OCC_MIN or CTX_MAX, "SPEC_ADAPT_LOW needs the gates' epoch flag (SPEC_OCC_MIN > 0)"
        assert draft["kind"] == "dflash" and ADAPT_LOW < draft["depth"] and ADAPT_LOW & (ADAPT_LOW + 1) == 0 and 1 < ADAPT_UP <= ADAPT_LOW + 1, \
            f"SPEC_ADAPT_LOW={ADAPT_LOW}, SPEC_ADAPT_UP={ADAPT_UP}: a DFlash package, LOW in 1, 3, 7 below draft depth {draft['depth']}, UP in 2..LOW + 1"


def max_width(draft):
    """gen_draft.max_width for this drafter: the token slots of a verification result record."""
    return max(8, int(draft.get("depth", 3)) + 1)


def propose_spans(block, depth):
    """Largest proposal cohort (spans, a power of two; SPEC_PROPOSE_SPANS, choice draft.propose.max_spans) for a drafter of `block`-token
    blocks. Unset: as many as an 8192-token epoch holds, and GATE_SLOTS at draft depths above 7. A proposal stage's scratch holds one full-vocabulary
    logits row per draft: declared up to 512 spans at depth 7, a 202K vocabulary needs 2.9 GB of logits and 1.7 GB of drafter activations for
    its largest stage. An epoch with more proposing spans than the cap drafts for the first ones; the others verify placeholders and commit one
    token (same output)."""
    most = 8192 // block
    n = int(os.environ.get("SPEC_PROPOSE_SPANS", "0") or 0) or (GATE_SLOTS if depth > 7 else most)
    assert n > 0 and (n == most or n & (n - 1) == 0), f"SPEC_PROPOSE_SPANS={n}: a power of two"
    return min(n, most)


def _sub(text, old, new, count=1):
    assert text.count(old) >= 1, f"draft patch anchor not found: {old[:80]!r}"
    return text.replace(old, new, count)


def propose_penalize():
    """Choice draft.propose.penalize (gen_draft.propose_penalize): the MTP propose stage also takes the target's %origins and
    %state, where g_head_penalize_p reads each row's penalty ring."""
    return os.environ.get("PROPOSE_PENALIZE", "0") == "1"


# ---------------------------------------------------------------------------------------------------
def root_sources(cfg, draft):
    """Parameter-root sources of the (propose, warm) stages: "model" (the target checkpoint) or "draft" (a
    separate drafter checkpoint). Tensors the target already places (embedding, head) get roots of their own
    so they share its storage; a root either matches an existing placement exactly or is entirely new.
    MTP: propose = [embedding, (head), NextN block]; warm = [embedding, one root per block tensor it reads].
    DFlash: propose = [embedding, (head), drafter, drafter context projections]; warm = [fc + norm, context]."""
    head = [] if cfg.get("tied_embeddings") else ["model"]
    if draft["kind"] == "mtp":
        qsa_m = (cfg.get("qsa") or {}).get("mode") == "sparse" and any(f"blk.{m}.indexer.k_proj.weight" in cfg.get("tensors", {}) for m in cfg["mtp"]["layers"])
        # gen_draft.warm_root_count: + the hyper-connection mixer's norm / down / up / inject (for attn_norm), QSA: the NextN indexer's k_proj, k_norm
        wsrc = ["model"] * (1 + 6 + (3 if cfg.get("hc") else 0) + (2 if cfg.get("qk_norm") else 0) + (2 if qsa_m else 0))
        # the NextN block's roots: the "draft" scope when its sidecar is one (block_gguf: a checkpoint that embeds another copy)
        blk = "draft" if draft.get("block_gguf") else "model"
        wsrc = wsrc[:1] + [blk] * (len(wsrc) - 1)   # warm = [embedding, the block's tensors]
        if draft.get("head_policy") or draft.get("phead") == "main":   # PROPOSE_HEAD_ROWS: propose = [embedding, NextN block, the head's Q4_0 copy]; no head root
            # PROPOSE_RESCORE (gen_phead_rescore.py): + the target's head, whose re-scored chunks the proposals read
            return ["model", blk, "phead"] + (["model"] if int(os.environ.get("PROPOSE_RESCORE", "0") or 0) else []), wsrc
        return ["model"] + head + [blk], wsrc
    if draft["kind"] == "ngram":   # prompt lookup reads no weights
        return [], []
    if draft["kind"] == "assist":  # propose = [target embedding, assistant checkpoint]; warm reads no weights
        return ["model", "draft"], []
    # "phead": the target's head once more, through its load-time Q4_0 policy (head_weights.loom, prep_weights.py)
    # With "phead" the proposals never read the head root, so an untied head is not bound (gen_dflash.py: same rule).
    if draft.get("head_policy") or draft.get("phead") == "main":
        return ["model", "draft", "draft", "phead"], ["draft", "draft"]
    return ["model"] + head + ["draft", "draft"], ["draft", "draft"]


def _bind(stage, sources, draft_policy=False, head_policy=True):
    """Bind each parameter root; the drafter's roots use its own weight policy (draft_weights.loom) when it has one,
    the proposals' head root ("phead") the target checkpoint through head_weights.loom."""
    pol = lambda src: ("%head_policy" if head_policy else "%policy") if src == "phead" else "%draft_policy" if src != "model" and draft_policy else "%policy"
    return "".join(f"      %{stage}_b{i} = scalar.constant {i} : i32\n"
                   f"      func.call @parameter(%{stage}, %{stage}_b{i}, %c0_source, {'%checkpoint' if src in ('model', 'phead') else '%draft_source'}, {pol(src)}) : (i32, i32, i32, i32, buffer)\n"
                   for i, src in enumerate(sources))


def patch_prepare(text, draft, cfg):
    set_gates(cfg, draft)
    MW = max_width(draft)
    gate_fill = ""
    if OCC_MIN or CTX_MAX:   # shape index + 1 of the (s tokens, s spans) packing, for the occupancy gate
        gate_fill = f"""      %same_shape = scalar.cmpi eq, %tokens, %spans : i64
      %gate_slots = scalar.constant {GATE_SLOTS} : i64
      %few_spans = scalar.cmpi ult, %spans, %gate_slots : i64
      %gate_ok = scalar.andi %same_shape, %few_spans : i1
      scf.if %gate_ok {{
        %gate_at = index.constant {GATE_TABLE} : offset
        %gate_view = buffer.view %state[%gate_at] : buffer -> view<{GATE_SLOTS}xi32>
        %gate_slot = index.cast %spans : i64 to index
        %gate_i32 = index.cast %i : index to i32
        %gate_one = scalar.constant 1 : i32
        %gate_idx1 = scalar.addi %gate_i32, %gate_one : i32
        %gtag_base = scalar.constant 256 : i64
        %gtag = scalar.addi %tag, %gtag_base : i64
        %gvstage = func.call @stage(%verify_root, %gtag) : (buffer, i64) -> (i32)
        func.call @config_i64(%gvstage, %context_key, %context) : (i32, buffer, i64)
        func.call @config_i64(%gvstage, %pool_key, %pool) : (i32, buffer, i64)
        func.call @config_i64(%gvstage, %tokens_key, %tokens) : (i32, buffer, i64)
        func.call @config_i64(%gvstage, %spans_key, %spans) : (i32, buffer, i64)
        func.call @config_i64(%gvstage, %width_key, %width) : (i32, buffer, i64)
        func.call @config_i64(%gvstage, %gated_key, %gated_on) : (i32, buffer, i64)
        func.call @parameter(%gvstage, %c0_i32, %c0_source, %checkpoint, %policy) : (i32, i32, i32, i32, buffer)
        %gate_shift = scalar.constant 8 : i32
        %gv_high = scalar.shli %gvstage, %gate_shift : i32
        %gate_tag = scalar.ori %gate_idx1, %gv_high : i32
        view.store %gate_tag, %gate_view[%gate_slot] : i32, view<{GATE_SLOTS}xi32>
      }}
"""
        if OCC_DEPTH:
            gate_fill += f"""      %d2_mul = scalar.constant {OCC_DEPTH + 1} : i64
      %d2_tokens = scalar.muli %spans, %d2_mul : i64
      %d2_shape = scalar.cmpi eq, %tokens, %d2_tokens : i64
      %d2_ok = scalar.andi %d2_shape, %few_spans : i1
      scf.if %d2_ok {{
        %d2_at = index.constant {GATE2_TABLE} : offset
        %d2_view = buffer.view %state[%d2_at] : buffer -> view<{GATE_SLOTS}xi32>
        %d2_slot = index.cast %spans : i64 to index
        %d2_i32 = index.cast %i : index to i32
        %d2_one = scalar.constant 1 : i32
        %d2_idx1 = scalar.addi %d2_i32, %d2_one : i32
        view.store %d2_idx1, %d2_view[%d2_slot] : i32, view<{GATE_SLOTS}xi32>
      }}
"""
    if ADAPT_LOW:   # the shallow depth's shapes of 2 and 4 spans, then of one
        for k in (2, 4):
            gate_fill += f"""      %am_want{k} = scalar.constant {k * (ADAPT_LOW + 1)} : i64
      %am_n{k} = scalar.constant {k} : i64
      %am_t{k} = scalar.cmpi eq, %tokens, %am_want{k} : i64
      %am_s{k} = scalar.cmpi eq, %spans, %am_n{k} : i64
      %am_ok{k} = scalar.andi %am_t{k}, %am_s{k} : i1
      scf.if %am_ok{k} {{
        %am_at = index.constant {ADAPT_MULTI + 2 * k - 4} : offset
        %am_view = buffer.view %state[%am_at] : buffer -> view<1xi32>
        %am_i32 = index.cast %i : index to i32
        %am_one32 = scalar.constant 1 : i32
        %am_idx1 = scalar.addi %am_i32, %am_one32 : i32
        view.store %am_idx1, %am_view[0] : i32, view<1xi32>
      }}
"""
        gate_fill += f"""      %ad_want = scalar.constant {ADAPT_LOW + 1} : i64
      %ad_one = scalar.constant 1 : i64
      %ad_t = scalar.cmpi eq, %tokens, %ad_want : i64
      %ad_s = scalar.cmpi eq, %spans, %ad_one : i64
      %ad_ok = scalar.andi %ad_t, %ad_s : i1
      scf.if %ad_ok {{
        %ad_at = index.constant {ADAPT_STATE} : offset
        %ad_view = buffer.view %state[%ad_at] : buffer -> view<1xi32>
        %ad_i32 = index.cast %i : index to i32
        %ad_one32 = scalar.constant 1 : i32
        %ad_idx1 = scalar.addi %ad_i32, %ad_one32 : i32
        view.store %ad_idx1, %ad_view[0] : i32, view<1xi32>
      }}
"""
    kind = draft["kind"]
    psrc, wsrc = root_sources(cfg, draft)
    warm_root = {"mtp": "llm_mtp_warm", "dflash": "llm_dflash_warm", "ngram": "llm_ngram_warm", "assist": "llm_as_warm"}[kind]
    propose_root = {"mtp": "llm_mtp_propose", "dflash": "llm_dflash_propose", "ngram": "llm_ngram_propose",
                    "assist": "llm_as_propose"}[kind]
    block = draft.get("block_size", 1) if kind == "dflash" else 1
    text = _sub(text, '''// "weights.loom"''', f'''// "llm_verify", "{warm_root}", "{propose_root}", "llm.width", "llm.gated", "llm.epoch_spans", "llm.epoch_tokens"
global.rodata.def @verify_root = bytes("{hx("llm_verify")}")

global.rodata.def @warm_root = bytes("{hx(warm_root)}")

global.rodata.def @propose_root = bytes("{hx(propose_root)}")

global.rodata.def @width_key = bytes("{hx("llm.width")}")

global.rodata.def @gated_key = bytes("{hx("llm.gated")}")

global.rodata.def @epoch_spans_key = bytes("{hx("llm.epoch_spans")}")

global.rodata.def @epoch_tokens_key = bytes("{hx("llm.epoch_tokens")}")

// "draft"
global.rodata.def @draft_scope = bytes("{hx("draft")}")
{f'{chr(10)}// "{draft["policy"]}"{chr(10)}global.rodata.def @draft_policy_name = bytes("{hx(draft["policy"])}"){chr(10)}' if draft.get("policy") else ""}{f'{chr(10)}// "{draft["head_policy"]}"{chr(10)}global.rodata.def @head_policy_name = bytes("{hx(draft["head_policy"])}"){chr(10)}' if draft.get("head_policy") else ""}
// "weights.loom"''')
    # draft depths 1..max_width - 1 are supported (0 = ordinary decoding); past them the package refuses to load
    text = _sub(text, "  %mode_ok = scalar.andi %has_epochs, %no_draft : i1\n",
                f"  %c7_i32 = scalar.constant {MW - 1} : i32\n  %depth_ok = scalar.cmpi ule, %draft_depth, %c7_i32 : i32\n"
                "  %mode_ok = scalar.andi %has_epochs, %depth_ok : i1\n")
    text = _sub(text, "  %control_bytes = index.add %header_bytes, %stage_bytes : offset\n",
                f"  %control_bytes = index.constant {SAMPLING} : offset\n")
    text = _sub(text, "  %stage_view = buffer.view %state[%header_bytes] : buffer -> view<[%count]xi32>\n",
                f"""  %stage_view = buffer.view %state[%header_bytes] : buffer -> view<[%count]xi32>
  %verify_at = index.constant {VERIFY_TABLE} : offset
  %warm_at = index.constant {WARM_TABLE} : offset
  %verify_view = buffer.view %state[%verify_at] : buffer -> view<[%count]xi32>
  %warm_view = buffer.view %state[%warm_at] : buffer -> view<[%count]xi32>
  %drafting = scalar.cmpi ne, %draft_depth, %c0_i32 : i32
  %depth64 = scalar.extui %draft_depth : i32 to i64
  %c1_w = scalar.constant 1 : i64
  %width = scalar.addi %depth64, %c1_w : i64
  %verify_root = global.load @verify_root : buffer
  %warm_root = global.load @warm_root : buffer
  %width_key = global.load @width_key : buffer
  %gated_key = global.load @gated_key : buffer
  %gated_off = scalar.constant 0 : i64
  %gated_on = scalar.constant 1 : i64
""")
    head_pol = "  %head_policy = global.load @head_policy_name : buffer\n" if draft.get("head_policy") else ""
    draft_source = ("  // the drafter checkpoint (card parameter scope \"draft\")\n  %draft_scope = global.load @draft_scope : buffer\n"
                    "  %draft_source = func.call @source_scope(%draft_scope) : (buffer) -> (i32)\n"
                    + ("  %draft_policy = global.load @draft_policy_name : buffer\n" if draft.get("policy") else "")
                    + head_pol) if "draft" in psrc + wsrc else head_pol if "phead" in psrc else ""
    red_propose = ""
    if OCC_DEPTH and kind in red_kinds():   # reduced-epoch proposal stages: OCC_DEPTH rounds (RED_PROPOSE_FIRST)
        red_propose = f"""    %red_width = scalar.constant {OCC_DEPTH + 1} : i64
    %red_tag0 = scalar.constant 32 : i64
    %red_first = scf.for %level = [%c0 to %levels step %c1](%first = %c0_i32 : i32) -> (i32) {{
      %shift = index.cast %level : index to i64
      %cap = scalar.shli %c1_64, %shift : i64
      %rtag = scalar.addi %shift, %red_tag0 : i64
{f"""      %red_block = scalar.constant {min(block, OCC_DEPTH + 1)} : i64
      %red_tokens = scalar.muli %cap, %red_block : i64
""" if kind == "dflash" else ""}      %pstage = func.call @stage(%propose_root, %rtag) : (buffer, i64) -> (i32)
      func.call @config_i64(%pstage, %context_key, %context) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %pool_key, %pool) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %tokens_key, {"%red_tokens" if kind == "dflash" else "%cap"}) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %spans_key, %cap) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %width_key, %red_width) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %epoch_spans_key, %span_capacity) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %epoch_tokens_key, %maximum) : (i32, buffer, i64)
{_bind("pstage", psrc, bool(draft.get("policy")), bool(draft.get("head_policy")))}
      %initial = index.cmp eq, %level, %c0 : index
      %next_first = scf.select %initial, %pstage, %first : i32
      scf.yield %next_first : i32
    }}
    %red_at = index.constant {RED_PROPOSE_FIRST} : offset
    %red_view = buffer.view %state[%red_at] : buffer -> view<1xi32>
    view.store %red_first, %red_view[0] : i32, view<1xi32>
"""
    if ADAPT_LOW:   # the shallow proposal stages (1, 2 and 4 blocks: consecutive ids, as the deep ones)
        red_propose += f"""    %ad_width = scalar.constant {ADAPT_LOW + 1} : i64
    %ad_tag0 = scalar.constant 64 : i64
    %ad_three = scalar.constant 3 : i32
    %ad_levels32 = scalar.minui %levels32, %ad_three : i32
    %ad_levels_b = scalar.assume %ad_levels32 [range(%ad_levels32, 1, 3)] : i32
    %ad_levels = index.cast %ad_levels_b : i32 to index
    %ad_first = scf.for %level = [%c0 to %ad_levels step %c1](%first = %c0_i32 : i32) -> (i32) {{
      %shift = index.cast %level : index to i64
      %cap = scalar.shli %c1_64, %shift : i64
      %atag = scalar.addi %shift, %ad_tag0 : i64
      %ad_tokens = scalar.muli %cap, %ad_width : i64
      %pstage = func.call @stage(%propose_root, %atag) : (buffer, i64) -> (i32)
      func.call @config_i64(%pstage, %context_key, %context) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %pool_key, %pool) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %tokens_key, %ad_tokens) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %spans_key, %cap) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %width_key, %ad_width) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %epoch_spans_key, %span_capacity) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %epoch_tokens_key, %maximum) : (i32, buffer, i64)
{_bind("pstage", psrc, bool(draft.get("policy")), bool(draft.get("head_policy")))}
      %initial = index.cmp eq, %level, %c0 : index
      %next_first = scf.select %initial, %pstage, %first : i32
      scf.yield %next_first : i32
    }}
    %ad_stage_at = index.constant {ADAPT_STATE + 4} : offset
    %ad_stage_view = buffer.view %state[%ad_stage_at] : buffer -> view<1xi32>
    view.store %ad_first, %ad_stage_view[0] : i32, view<1xi32>
"""
    text = _sub(text, "  %smaller = scalar.cmpi ult, %maximum, %prefill : i64\n", f"""  // Verify and catch-up stages per shape, declared after every advance stage (the first shape_count
  // stages are the shared target stages), then proposal stages for cohorts of 1, 2, 4, ... spans.
{draft_source}  scf.if %drafting {{
    %propose_root = global.load @propose_root : buffer
    %epoch_spans_key = global.load @epoch_spans_key : buffer
    %epoch_tokens_key = global.load @epoch_tokens_key : buffer
    %span32 = scalar.trunci %span_capacity : i64 to i32
    %one32 = scalar.constant 1 : i32
    %bits32 = scalar.constant 32 : i32
    %below = scalar.subi %span32, %one32 : i32
    %leading = scalar.ctlzi %below : i32
    %last_level = scalar.subi %bits32, %leading : i32
    %levels_all = scalar.addi %last_level, %one32 : i32
    %level_cap = scalar.constant {propose_spans(block, draft["depth"]).bit_length()} : i32
    %levels32 = scalar.minui %levels_all, %level_cap : i32
    %levels_b = scalar.assume %levels32 [range(%levels32, 1, 14)] : i32
    %levels = index.cast %levels_b : i32 to index
    %c1_64 = scalar.constant 1 : i64
    %first_propose = scf.for %level = [%c0 to %levels step %c1](%first = %c0_i32 : i32) -> (i32) {{
      %shift = index.cast %level : index to i64
      %cap = scalar.shli %c1_64, %shift : i64
      %pstage = func.call @stage(%propose_root, %shift) : (buffer, i64) -> (i32)
      func.call @config_i64(%pstage, %context_key, %context) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %pool_key, %pool) : (i32, buffer, i64)
      // A DFlash block is [anchor, <mask> x depth] (llama.cpp's n_max + 1 tokens), capped at the trained block size:
      // 4 streams at depth 3 propose 16 tokens (one int8 matvec pass per drafter weight) instead of 64 (GEMM).
      %block_full = scalar.constant {block} : i64
      %block_tokens = scalar.minui %block_full, %width : i64
      %cap_tokens = scalar.muli %cap, %block_tokens : i64
      func.call @config_i64(%pstage, %tokens_key, %cap_tokens) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %spans_key, %cap) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %width_key, %width) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %epoch_spans_key, %span_capacity) : (i32, buffer, i64)
      func.call @config_i64(%pstage, %epoch_tokens_key, %maximum) : (i32, buffer, i64)
{_bind("pstage", psrc, bool(draft.get("policy")), bool(draft.get("head_policy")))}
      %initial = index.cmp eq, %level, %c0 : index
      %next_first = scf.select %initial, %pstage, %first : i32
      scf.yield %next_first : i32
    }}
{red_propose}    scf.for %i = [%c0 to %count step %c1] {{
      %tokens = view.load %shape_view[%i, 0] : view<[%count]x2xi64> -> i64
      %spans = view.load %shape_view[%i, 1] : view<[%count]x2xi64> -> i64
      %tag = index.cast %i : index to i64
      %vstage = func.call @stage(%verify_root, %tag) : (buffer, i64) -> (i32)
      func.call @config_i64(%vstage, %context_key, %context) : (i32, buffer, i64)
      func.call @config_i64(%vstage, %pool_key, %pool) : (i32, buffer, i64)
      func.call @config_i64(%vstage, %tokens_key, %tokens) : (i32, buffer, i64)
      func.call @config_i64(%vstage, %spans_key, %spans) : (i32, buffer, i64)
      func.call @config_i64(%vstage, %width_key, %width) : (i32, buffer, i64)
      func.call @config_i64(%vstage, %gated_key, %gated_off) : (i32, buffer, i64)
      func.call @parameter(%vstage, %c0_i32, %c0_source, %checkpoint, %policy) : (i32, i32, i32, i32, buffer)
      view.store %vstage, %verify_view[%i] : i32, view<[%count]xi32>
      %wstage = func.call @stage(%warm_root, %tag) : (buffer, i64) -> (i32)
      func.call @config_i64(%wstage, %context_key, %context) : (i32, buffer, i64)
      func.call @config_i64(%wstage, %pool_key, %pool) : (i32, buffer, i64)
      func.call @config_i64(%wstage, %tokens_key, %tokens) : (i32, buffer, i64)
      func.call @config_i64(%wstage, %spans_key, %spans) : (i32, buffer, i64)
{_bind("wstage", wsrc, bool(draft.get("policy")), bool(draft.get("head_policy")))}
      view.store %wstage, %warm_view[%i] : i32, view<[%count]xi32>
{gate_fill}    }}
    %draft_at = index.constant {PROPOSE_FIRST} : offset
    %draft_view = buffer.view %state[%draft_at] : buffer -> view<3xi32>
    view.store %first_propose, %draft_view[0] : i32, view<3xi32>
    view.store %levels32, %draft_view[1] : i32, view<3xi32>
    %kind32 = scalar.constant {dict(mtp=1, dflash=2, ngram=3, assist=4)[kind]} : i32
    view.store %kind32, %draft_view[2] : i32, view<3xi32>
  }}
  %smaller = scalar.cmpi ult, %maximum, %prefill : i64
""")
    decl = "func.decl @llm_storage(%maximum: i64, %span_capacity: i64, %context: i64, %pool: i64, %rows: i64, %pins: i64) -> (buffer, buffer, buffer, buffer, buffer)"
    text = _sub(text, decl, decl.replace("%pins: i64)", "%pins: i64, %drafting: i64)"))
    text = _sub(text, "  %allocations, %views, %origins, %draft, %geometry = func.call @llm_storage(%maximum, %span_capacity, %context, %pool, %rows, %pins) : (i64, i64, i64, i64, i64, i64) -> (buffer, buffer, buffer, buffer, buffer)\n  %terminal = global.load @terminal : buffer\n  func.return %effective, %stage_count32, %state, %terminal, %allocations, %views, %origins, %empty, %geometry",
                "  %drafting64 = scalar.extui %drafting : i1 to i64\n  %allocations, %views, %origins, %draft, %geometry = func.call @llm_storage(%maximum, %span_capacity, %context, %pool, %rows, %pins, %drafting64) : (i64, i64, i64, i64, i64, i64, i64) -> (buffer, buffer, buffer, buffer, buffer)\n  %terminal = global.load @terminal : buffer\n  func.return %effective, %stage_count32, %state, %terminal, %allocations, %views, %origins, %draft, %geometry")
    return text


# ---------------------------------------------------------------------------------------------------
def patch_storage(text, cfg, draft):
    """Draft allocations 6..10, the draft cache region and the draft page table."""
    RB = 4 * (max_width(draft) + 2)   # bytes per verification result record
    H = cfg["hidden"]
    if draft["kind"] == "mtp":
        # hyper-connections (cfg["hc"]): the carried rows are the HC residual streams, HC * H per token
        pos_bytes, planes, rows_per_token, carry_stride = cfg["kv_heads"] * cfg["head_dim"] * 2, 2 * len(cfg["mtp"]["layers"]), 1, 4 * H * int((cfg.get("hc") or {}).get("count", 1))
        if (cfg.get("qsa") or {}).get("mode") == "sparse" and any(f"blk.{m}.indexer.k_proj.weight" in cfg.get("tensors", {}) for m in cfg["mtp"]["layers"]):
            planes += 1   # QSA: the NextN block's indexer rows (gen_qsa.py slot 0 of this extra plane)
    elif draft["kind"] == "ngram":   # token history: one i32 per position, no carry
        pos_bytes, planes, rows_per_token, carry_stride = 4, 1, 1, 0
    elif draft["kind"] == "assist":  # the target's hidden per row (carry); a 4-byte placeholder draft plane
        pos_bytes, planes, rows_per_token, carry_stride = 4, 1, 1, 4 * H
    else:   # DFlash: features of every tap per token, no carry, two planes per draft layer
        pos_bytes, planes, rows_per_token, carry_stride = draft["kv_heads"] * draft["head_dim"] * 2, 2 * draft["layers"], draft["taps"], 0
    sig_old = "func.def public @llm_storage(%maximum: i64, %span_capacity: i64, %context: i64, %pool: i64, %rows: i64, %pins: i64) -> (buffer, buffer, buffer, buffer, buffer) {\n"
    text = _sub(text, sig_old, sig_old.replace("%pins: i64)", "%pins: i64, %drafting: i64)") +
                "  // drafting = 0 (draft_depth 0 at serve time): no drafter allocations, one cache region, no draft table.\n"
                "  %zero_flag = scalar.constant 0 : i64\n  %on = scalar.cmpi ne, %drafting, %zero_flag : i64\n")
    text = _sub(text, "  %residual_bytes = scalar.muli %span_capacity, %c4_i64 : i64\n",
                f"""  // Final normalized hidden rows (the drafter's catch-up input) live in the residual allocation.
  %hidden_row = scalar.constant {4 * H * rows_per_token * (int((cfg.get("hc") or {}).get("count", 1)) if draft["kind"] == "mtp" else 1)} : i64
  %carry_stride = scalar.constant {carry_stride} : i64
  %residual_bytes = scalar.muli %maximum, %hidden_row : i64
  %span_floor = scalar.muli %span_capacity, %c4_i64 : i64
  %feedback_bytes = scalar.maxui %residual_bytes, %span_floor : i64
""")
    text = _sub(text, "  func.call @allocation(%allocations, %c5, %residual_bytes, %c0_i64) : (buffer, index, i64, i64)\n",
                f"""  func.call @allocation(%allocations, %c5, %span_floor, %c0_i64) : (buffer, index, i64, i64)
  // Drafter: carry (one hidden row per resident row and checkpoint), committed packet, verification
  // results (first bank {RB} B/span, second bank {RB + 4} B/span), draft K/V ({planes} planes over the pool's
  // page ids), and the draft page table (same layout as the target table).
  %c6 = index.constant 6 : index
  %c7 = index.constant 7 : index
  %c8 = index.constant 8 : index
  %c9 = index.constant 9 : index
  %c10 = index.constant 10 : index
  %owners = scalar.addi %rows, %pins : i64
  %carry_bytes = scalar.muli %owners, %carry_stride : i64
  %committed_stride = scalar.constant 40 : i64
  %committed_records = scalar.muli %span_capacity, %committed_stride : i64
  %committed_bytes = scalar.addi %committed_records, %header_bytes : i64
  %result_stride = scalar.constant {2 * RB + 4} : i64
  %results_bytes = scalar.muli %span_capacity, %result_stride : i64
  %first_bank_stride = scalar.constant {RB} : i64
  %feedback_split = scalar.muli %span_capacity, %first_bank_stride : i64
  %draft_planes = scalar.constant {planes} : i64
  %draft_pos_bytes = scalar.constant {pos_bytes} : i64
  %draft_plane_bytes = scalar.muli %pool, %draft_pos_bytes : i64
  %draft_bytes = scalar.muli %draft_plane_bytes, %draft_planes : i64
  %carry_on = scf.select %on, %carry_bytes, %c0_i64 : i64
  %committed_on = scf.select %on, %committed_bytes, %c0_i64 : i64
  %results_on = scf.select %on, %results_bytes, %c0_i64 : i64
  %draft_on = scf.select %on, %draft_bytes, %c0_i64 : i64
  %table_on = scf.select %on, %table_bytes, %c0_i64 : i64
  %carry_stride_on = scf.select %on, %carry_stride, %c0_i64 : i64
  %split_on = scf.select %on, %feedback_split, %c4_i64 : i64
  func.call @allocation(%allocations, %c6, %carry_on, %carry_on) : (buffer, index, i64, i64)
  func.call @allocation(%allocations, %c7, %committed_on, %c0_i64) : (buffer, index, i64, i64)
  func.call @allocation(%allocations, %c8, %results_on, %c0_i64) : (buffer, index, i64, i64)
  func.call @allocation(%allocations, %c9, %draft_on, %c0_i64) : (buffer, index, i64, i64)
  func.call @allocation(%allocations, %c10, %table_on, %c0_i64) : (buffer, index, i64, i64)
""")
    text = _sub(text, "  %geometry_bytes = index.constant 104 : offset\n",
                "  %geometry_one = index.constant 104 : offset\n  %geometry_two = index.constant 144 : offset\n"
                "  %geometry_bytes = scf.select %on, %geometry_two, %geometry_one : offset\n")
    text = _sub(text, "  view.store %c0_i64, %geometry_view[2] : i64, view<13xi64>\n  view.store %c4_i64, %geometry_view[3] : i64, view<13xi64>\n",
                "  view.store %carry_stride_on, %geometry_view[2] : i64, view<13xi64>\n  view.store %split_on, %geometry_view[3] : i64, view<13xi64>\n")
    text = _sub(text, "  view.store %block_bytes, %geometry_view[12] : i64, view<13xi64>\n",
                f"""  view.store %block_bytes, %geometry_view[12] : i64, view<13xi64>
  // second cache region: the drafter's K/V planes (allocation 9), same page geometry
  %draft_origins = scf.if %on -> (buffer) {{
    %region_at = index.constant 104 : offset
    %region = buffer.view %geometry[%region_at] : buffer -> view<5xi64>
    %c9_i64 = scalar.constant 9 : i64
    %draft_block_bytes = scalar.constant {16 * pos_bytes} : i64
    view.store %c9_i64, %region[0] : i64, view<5xi64>
    view.store %c0_i64, %region[1] : i64, view<5xi64>
    view.store %draft_planes, %region[2] : i64, view<5xi64>
    view.store %draft_plane_bytes, %region[3] : i64, view<5xi64>
    view.store %draft_block_bytes, %region[4] : i64, view<5xi64>
    // the draft page table starts as a copy of the target's (page maps at the same offsets)
    %copy = buffer.alloca<private> align(8) %origin_bytes : buffer
    buffer.copy %origins[%origin], %copy[%origin], %origin_bytes
    scf.yield %copy : buffer
  }} else {{
    %none_bytes = index.constant 0 : offset
    %none = buffer.alloca<private> align(1) %none_bytes : buffer
    scf.yield %none : buffer
  }}
""")
    text = _sub(text, "  func.call @allocation(%allocations, %c0, %residual_bytes, %c0_i64) : (buffer, index, i64, i64)\n",
                "  func.call @allocation(%allocations, %c0, %feedback_bytes, %c0_i64) : (buffer, index, i64, i64)\n")
    text = _sub(text, "  func.return %allocations, %views, %origins, %empty, %geometry : buffer, buffer, buffer, buffer, buffer",
                "  func.return %allocations, %views, %origins, %draft_origins, %geometry : buffer, buffer, buffer, buffer, buffer")
    return text


# ---------------------------------------------------------------------------------------------------
def patch_control(text, cfg, draft):
    set_gates(cfg, draft)
    MW = max_width(draft)
    gate_pre = gate_epoch = ""
    warm_flag = "drafting"
    L1 = "    %length = view.load %requests[%sr, 0] : view<[%plan_extent]x9xi32> -> i32\n"
    L2 = "    %length32 = view.load %requests[%sr, 0] : view<[%plan_extent]x9xi32> -> i32\n"
    propose_flag, eff = "propose", "shape_index"
    vstage_pick = "scalar.addi %vstage_table, %c0 : i32"
    mark_ir = "    %mark_spec = scalar.cmpi ne, %credit, %c0_i32 : i32\n"
    if OCC_MIN or CTX_MAX:
        occupied_ir = (f"  %occ_below = scalar.constant {OCC_MIN - 1} : i32\n  %occupied = scalar.cmpi ugt, %first_count, %occ_below : i32\n"
                       if OCC_MIN else "  %occupied = scalar.cmpi ne, %c0_i32, %c0_i32 : i32\n")
        ctx_ir = (f"""  %ctx_max = scalar.constant {CTX_MAX} : i32
  %deepest = scf.for %g = [%c0 to %spans step %c1](%acc = %c0_i32 : i32) -> (i32) {{
    %gr = index.assume %g [lt(%g, %plan_extent)] : index
    %gpos = view.load %requests[%gr, 1] : view<[%plan_extent]x9xi32> -> i32
    %gbig = scalar.cmpi ugt, %gpos, %acc : i32
    %gmax = scf.select %gbig, %gpos, %acc : i32
    scf.yield %gmax : i32
  }}
  %ctx_over = scalar.cmpi uge, %deepest, %ctx_max : i32
""" if CTX_MAX else "  %ctx_over = scalar.cmpi ne, %c0_i32, %c0_i32 : i32\n")
        # a context gate must look at every epoch; the occupancy gate alone cannot fire below occ_min spans, so a
        # single stream skips the whole pre-pass (the 1-row path stays free)
        try_ir = (f"  %try_below = scalar.constant {OCC_MIN - 1} : i32\n  %try = scalar.cmpi ugt, %first_count, %try_below : i32\n"
                  if OCC_MIN and not CTX_MAX else "  %try = scalar.cmpi eq, %c0_i32, %c0_i32 : i32\n")
        red_ir, red_flags = "  scf.yield %flag_sel : i32", ""
        if OCC_DEPTH:
            slot, slot_ir = "gate_slot", ""
            if os.environ.get("SPEC_OCC_PAD", "0") == "1":   # the packing shapes have power-of-two spans: 3 streams take the 4-span shape, one span empty
                slot, slot_ir = "d2_slot", f"""  %d2_c1 = scalar.constant 1 : i32
  %d2_c32 = scalar.constant 32 : i32
  %d2_below = scalar.subi %first_count, %d2_c1 : i32
  %d2_lead = scalar.ctlzi %d2_below : i32
  %d2_bits = scalar.subi %d2_c32, %d2_lead : i32
  %d2_bits_b = scalar.assume %d2_bits [range(%d2_bits, 0, 13)] : i32
  %d2_pow = scalar.shli %d2_c1, %d2_bits_b : i32
  %d2_pow_m = scalar.minui %d2_pow, %gate_max : i32
  %d2_pow_b = scalar.assume %d2_pow_m [range(%d2_pow_m, 0, {GATE_SLOTS - 1})] : i32
  %d2_slot = index.cast %d2_pow_b : i32 to index
"""
            red_ir = f"""  // reduced depth: the (s x {OCC_DEPTH + 1} tokens, s spans) shape instead of the anchors, unless past ctx_max
  %d2_at = index.constant {GATE2_TABLE} : offset
  %d2_view = buffer.view %control_state[%d2_at] : buffer -> view<{GATE_SLOTS}xi32>
{slot_ir}  %d2_raw = view.load %d2_view[%{slot}] : view<{GATE_SLOTS}xi32> -> i32
  %d2_shape = scf.select %few_spans, %d2_raw, %c0_i32 : i32
  %d2_nctx = scf.select %ctx_over, %c0_i32, %d2_shape : i32
  %d2_occ = scalar.andi %all_spec, %occupied : i1
  %d2_val = scf.select %d2_occ, %d2_nctx, %c0_i32 : i32
  %d2_use = scalar.cmpi ne, %d2_val, %c0_i32 : i32
  %flag_out = scf.select %d2_use, %d2_val, %flag_sel : i32
  scf.yield %flag_out : i32"""
        reduces = bool(OCC_DEPTH or ADAPT_LOW)
        if reduces:
            red_flags = f"""  // the flag's stage field: non-zero = anchors only (the gated verify stage), zero = a reduced epoch
  %fv_stage = scalar.shrui %flag_value, %c8_i32 : i32
  %fv_has_stage = scalar.cmpi ne, %fv_stage, %c0_i32 : i32
  %anchors = scalar.andi %gate, %fv_has_stage : i1
  %fv_no_stage = scalar.cmpi eq, %fv_stage, %c0_i32 : i32
  %reduced = scalar.andi %gate, %fv_no_stage : i1
  %red_width = {f"scf.select %ad_on, %ad_width, %occ_width : i32" if ADAPT_LOW else f"scalar.constant {OCC_DEPTH + 1} : i32"}
  %false_gate = scalar.constant false : i1
"""
        gate_pre = f"""  // occupancy / context gate: all spans speculative and at least {OCC_MIN} of them -> verify the anchors only
  %c1_i32 = scalar.constant 1 : i32
{try_ir}  %flag_value = scf.if %try -> (i32) {{
  %nspec = scf.for %g = [%c0 to %spans step %c1](%acc = %c0_i32 : i32) -> (i32) {{
    %gr = index.assume %g [lt(%g, %plan_extent)] : index
    %gcredit = view.load %requests[%gr, 7] : view<[%plan_extent]x9xi32> -> i32
    %gspec = scalar.cmpi ne, %gcredit, %c0_i32 : i32
    %gadd = scalar.extui %gspec : i1 to i32
    %gnext = scalar.addi %acc, %gadd : i32
    scf.yield %gnext : i32
  }}
  %all_spec = scalar.cmpi eq, %nspec, %first_count : i32
{occupied_ir}  %gate_limit = scalar.constant {GATE_SLOTS} : i32
  %few_spans = scalar.cmpi ult, %first_count, %gate_limit : i32
  %gate_max = scalar.constant {GATE_SLOTS - 1} : i32
  %gate_slot32 = scalar.minui %first_count, %gate_max : i32
  %gate_slot_b = scalar.assume %gate_slot32 [range(%gate_slot32, 0, {GATE_SLOTS - 1})] : i32
  %gate_slot = index.cast %gate_slot_b : i32 to index
  %gate_at = index.constant {GATE_TABLE} : offset
  %gate_view = buffer.view %control_state[%gate_at] : buffer -> view<{GATE_SLOTS}xi32>
  %gate_raw = view.load %gate_view[%gate_slot] : view<{GATE_SLOTS}xi32> -> i32
  %gate_shape = scf.select %few_spans, %gate_raw, %c0_i32 : i32
  %has_shape = scalar.cmpi ne, %gate_shape, %c0_i32 : i32
{ctx_ir}  %g0 = scalar.ori %occupied, %ctx_over : i1
  %g1 = scalar.andi %all_spec, %g0 : i1
  %gate_in = scalar.andi %g1, %has_shape : i1
  %flag_sel = scf.select %gate_in, %gate_shape, %c0_i32 : i32
{red_ir}
  }} else {{
  scf.yield %c0_i32 : i32
  }}
  %gate = scalar.cmpi ne, %flag_value, %c0_i32 : i32
{red_flags}  %flag_at = index.constant {GATE_FLAG} : offset
  %flag_view = buffer.view %control_state[%flag_at] : buffer -> view<1xi32>
  view.store %flag_value, %flag_view[0] : i32, view<1xi32>
"""
        if ADAPT_LOW:   # one speculative stream whose last epoch fell short of ADAPT_UP tokens: the shallow shape and proposal stage
            gate_pre = gate_pre.replace("%flag_value = scf.if %try", "%flag_gate = scf.if %try").replace("  %gate = scalar.cmpi ne, %flag_value,", f"""  %ad_at = index.constant {ADAPT_STATE} : offset
  %ad_view = buffer.view %control_state[%ad_at] : buffer -> view<{3 + ADAPT_ROWS}xi32>
  %ad_shape = view.load %ad_view[0] : view<{3 + ADAPT_ROWS}xi32> -> i32
  %ad_width = scalar.constant {ADAPT_LOW + 1} : i32
  %occ_width = scalar.constant {OCC_DEPTH + 1} : i32
  %ad_credit = view.load %requests[%c0, 7] : view<[%plan_extent]x9xi32> -> i32
  %ad_row = view.load %requests[%c0, 3] : view<[%plan_extent]x9xi32> -> i32
  %ad_mask = scalar.constant {ADAPT_ROWS - 1} : i32
  %ad_slot0 = scalar.andi %ad_row, %ad_mask : i32
  %ad_slot1 = scalar.assume %ad_slot0 [range(%ad_slot0, 0, {ADAPT_ROWS - 1})] : i32
  %ad_slot2 = index.cast %ad_slot1 : i32 to index
  %ad_three = index.constant 3 : index
  %ad_slot3 = index.add %ad_slot2, %ad_three : index
  %ad_slot = index.assume %ad_slot3 [range(%ad_slot3, 3, {2 + ADAPT_ROWS})] : index
  %ad_deep = view.load %ad_view[%ad_slot] : view<{3 + ADAPT_ROWS}xi32> -> i32
  %ad_run = scalar.constant {ADAPT_RUN} : i32
  %ad_shallow = scalar.cmpi ult, %ad_deep, %ad_run : i32
  %ad_spec = scalar.cmpi ne, %ad_credit, %c0_i32 : i32
  %ad_single = scalar.cmpi eq, %first_count, %c1_i32 : i32
  %ad_free = scalar.cmpi eq, %flag_gate, %c0_i32 : i32
  %ad_has = scalar.cmpi ne, %ad_shape, %c0_i32 : i32
  %ad_a = scalar.andi %ad_shallow, %ad_spec : i1
  %ad_b = scalar.andi %ad_single, %ad_free : i1
  %ad_c = scalar.andi %ad_a, %ad_b : i1
  %ad_one = scalar.andi %ad_c, %ad_has : i1
  // 2 to 4 spans, all speculative, no gate: the shallow depth, whatever their runs
  %am_two = scalar.constant 2 : i32
  %am_four = scalar.constant 4 : i32
  %am_ge = scalar.cmpi uge, %first_count, %am_two : i32
  %am_le = scalar.cmpi ule, %first_count, %am_four : i32
  %am_few = scalar.andi %am_ge, %am_le : i1
  %am_try = scalar.andi %am_few, %ad_free : i1
  %am_shape = scf.if %am_try -> (i32) {{
    %am_spec = scf.for %g = [%c0 to %spans step %c1](%acc = %c0_i32 : i32) -> (i32) {{
      %gr = index.assume %g [lt(%g, %plan_extent)] : index
      %gcredit = view.load %requests[%gr, 7] : view<[%plan_extent]x9xi32> -> i32
      %gspec = scalar.cmpi ne, %gcredit, %c0_i32 : i32
      %gadd = scalar.extui %gspec : i1 to i32
      %gnext = scalar.addi %acc, %gadd : i32
      scf.yield %gnext : i32
    }}
    %am_all = scalar.cmpi eq, %am_spec, %first_count : i32
    %am_at = index.constant {ADAPT_MULTI} : offset
    %am_view = buffer.view %control_state[%am_at] : buffer -> view<2xi32>
    %am_s2 = view.load %am_view[0] : view<2xi32> -> i32
    %am_s4 = view.load %am_view[1] : view<2xi32> -> i32
    %am_is2 = scalar.cmpi eq, %first_count, %am_two : i32
    %am_pick = scf.select %am_is2, %am_s2, %am_s4 : i32
    %am_out = scf.select %am_all, %am_pick, %c0_i32 : i32
    scf.yield %am_out : i32
  }} else {{
    scf.yield %c0_i32 : i32
  }}
  %am_on = scalar.cmpi ne, %am_shape, %c0_i32 : i32
  %ad_on = scalar.ori %ad_one, %am_on : i1
  %ad_word = scalar.extui %ad_on : i1 to i32
  view.store %ad_word, %ad_view[2] : i32, view<{3 + ADAPT_ROWS}xi32>
  %ad_pick = scf.select %am_on, %am_shape, %ad_shape : i32
  %flag_value = scf.select %ad_on, %ad_pick, %flag_gate : i32
  %gate = scalar.cmpi ne, %flag_value,""", 1)
        if WARM_CTX_SKIP:   # every span starts at or past ctx_max: no drafter catch-up this epoch (WARM_SKIP above)
            gate_pre += f"""  %skip_ctx = scalar.constant {CTX_MAX} : i32
  %all_one = scalar.constant 1 : i32
  %skip_all = scf.for %g = [%c0 to %spans step %c1](%acc = %all_one : i32) -> (i32) {{
    %gr = index.assume %g [lt(%g, %plan_extent)] : index
    %gstart = view.load %requests[%gr, 1] : view<[%plan_extent]x9xi32> -> i32
    %gpast = scalar.cmpi uge, %gstart, %skip_ctx : i32
    %gpast32 = scalar.extui %gpast : i1 to i32
    %gboth = scalar.andi %acc, %gpast32 : i32
    scf.yield %gboth : i32
  }}
  %skip_at = index.constant {WARM_SKIP} : offset
  %skip_view = buffer.view %control_state[%skip_at] : buffer -> view<1xi32>
  view.store %skip_all, %skip_view[0] : i32, view<1xi32>
"""
        L1 = ("    %length_host = view.load %requests[%sr, 0] : view<[%plan_extent]x9xi32> -> i32\n"
              "    %length = scf.select %gate, %c1_i32, %length_host : i32\n"
              "    scf.if %gate {\n      view.store %length, %device[%s, 0] : i32, view<[%spans]x9xi32>\n    }\n")
        L2 = ("    %length32_host = view.load %requests[%sr, 0] : view<[%plan_extent]x9xi32> -> i32\n"
              "    %length32 = scf.select %gate, %c1_i32, %length32_host : i32\n")
        if reduces:   # a reduced epoch: speculative spans verify min(length, D + 1) tokens; anchor-only epochs 1
            L1 = ("    %length_host = view.load %requests[%sr, 0] : view<[%plan_extent]x9xi32> -> i32\n"
                  "    %length_red = scalar.minui %length_host, %red_width : i32\n"
                  "    %length_g = scf.select %reduced, %length_red, %length_host : i32\n"
                  "    %length = scf.select %anchors, %c1_i32, %length_g : i32\n"
                  "    scf.if %gate {\n      view.store %length, %device[%s, 0] : i32, view<[%spans]x9xi32>\n    }\n")
            L2 = ("    %length32_host = view.load %requests[%sr, 0] : view<[%plan_extent]x9xi32> -> i32\n"
                  "    %length32_red = scalar.minui %length32_host, %red_width : i32\n"
                  "    %length32_g = scf.select %reduced, %length32_red, %length32_host : i32\n"
                  "    %length32 = scf.select %anchors, %c1_i32, %length32_g : i32\n")
        propose_flag, eff = "propose_on", "eff_index"
        vstage_pick = "scf.select %gated, %gated_stage, %vstage_table : i32"
        if reduces:
            vstage_pick = "scf.select %anchor_epoch, %gated_stage, %vstage_table : i32"
        # an anchor-only span is an ordinary known span for the verifier (no speculative flag bit, no credit, no replay)
        mark_ir = "    %not_gate = scalar.cmpi eq, %flag_value, %c0_i32 : i32\n    %mark_spec = scalar.andi %speculative, %not_gate : i1\n"
        if reduces:   # a reduced span stays speculative (verified, replayed); only anchor-only spans become known spans
            mark_ir = "    %mark_spec = scf.select %anchors, %false_gate, %speculative : i1\n"
        gate_epoch = f"""  %flag_at = index.constant {GATE_FLAG} : offset
  %flag_view = buffer.view %control_state[%flag_at] : buffer -> view<1xi32>
  %flag = view.load %flag_view[0] : view<1xi32> -> i32
  %gated = scalar.cmpi ne, %flag, %c0 : i32
  %flag_low_mask = scalar.constant 255 : i32
  %flag_low = scalar.andi %flag, %flag_low_mask : i32
  %flag_nz = scf.select %gated, %flag_low, %c1 : i32
  %flag_idx = scalar.subi %flag_nz, %c1 : i32
  %flag_shift = scalar.constant 8 : i32
  %gated_stage = scalar.shrui %flag, %flag_shift : i32
  %flag_b = scalar.assume %flag_idx [range(%flag_idx, 0, 127)] : i32
  %flag_shape = index.cast %flag_b : i32 to index
  %eff_index = scf.select %gated, %flag_shape, %shape_index : index
  %ungated = scalar.cmpi eq, %flag, %c0 : i32
""" + ("""  // a reduced epoch (stage field 0): the ordinary verify stage of its shape, with proposals
  %reduced_e = scalar.cmpi eq, %gated_stage, %c0 : i32
  %red_on = scalar.andi %gated, %reduced_e : i1
  %stage_nz = scalar.cmpi ne, %gated_stage, %c0 : i32
  %anchor_epoch = scalar.andi %gated, %stage_nz : i1
  %drafts_on = scalar.ori %ungated, %red_on : i1
  %propose_on = scalar.andi %propose, %drafts_on : i1
""" if reduces else """  %propose_on = scalar.andi %propose, %ungated : i1
""")
        if WARM_CTX_SKIP:
            gate_epoch += f"""  %skip_at = index.constant {WARM_SKIP} : offset
  %skip_view = buffer.view %control_state[%skip_at] : buffer -> view<1xi32>
  %skip_word = view.load %skip_view[0] : view<1xi32> -> i32
  %warm_needed = scalar.cmpi eq, %skip_word, %c0 : i32
  %warm_on = scalar.andi %drafting, %warm_needed : i1
"""
            warm_flag = "warm_on"
    dflash = draft["kind"] in ("dflash", "ngram")   # stage signatures: no MTP carry
    red_pick, propose_base, propose_level = "", "propose_first", "chosen"
    if OCC_DEPTH and draft["kind"] in red_kinds():   # a reduced epoch runs the OCC_DEPTH-round proposal stages (patch_prepare)
        red_pick = f"""    %red_at = index.constant {RED_PROPOSE_FIRST} : offset
    %red_view = buffer.view %control_state[%red_at] : buffer -> view<1xi32>
    %red_first = view.load %red_view[0] : view<1xi32> -> i32
    %propose_base = scf.select %red_on, %red_first, %propose_first : i32
"""
        propose_base = "propose_base"
    if ADAPT_LOW:
        red_pick += f"""    %ad_at = index.constant {ADAPT_STATE} : offset
    %ad_view = buffer.view %control_state[%ad_at] : buffer -> view<3xi32>
    %ad_first = view.load %ad_view[1] : view<3xi32> -> i32
    %ad_word = view.load %ad_view[2] : view<3xi32> -> i32
    %ad_on = scalar.cmpi ne, %ad_word, %c0 : i32
    %ad_base = scf.select %ad_on, %ad_first, %{propose_base} : i32
"""
        red_pick += """    %ad_top = scalar.constant 2 : i32
    %ad_level = scalar.minui %chosen, %ad_top : i32   // three shallow stages: a span count out of range must not index past them
    %pick_level = scf.select %ad_on, %ad_level, %chosen : i32
"""
        propose_base, propose_level = "ad_base", "pick_level"
    adapt_note = f"""      // adaptive depth: the row drafts deep after {ADAPT_RUN} epochs in a row that publish at least {ADAPT_UP} tokens
      %ad_row = view.load %requests[%ir, 3] : view<[%plan_extent]x9xi32> -> i32
      %ad_mask = scalar.constant {ADAPT_ROWS - 1} : i32
      %ad_slot0 = scalar.andi %ad_row, %ad_mask : i32
      %ad_slot1 = scalar.assume %ad_slot0 [range(%ad_slot0, 0, {ADAPT_ROWS - 1})] : i32
      %ad_slot = index.cast %ad_slot1 : i32 to index
      %ad_at = index.constant {ADAPT_STATE + 12} : offset
      %ad_view = buffer.view %control_state[%ad_at] : buffer -> view<{ADAPT_ROWS}xi32>
      %ad_up = scalar.constant {ADAPT_UP} : i32
      %ad_full = scalar.cmpi uge, %outputs, %ad_up : i32
      %ad_old = view.load %ad_view[%ad_slot] : view<{ADAPT_ROWS}xi32> -> i32
      %ad_more = scalar.addi %ad_old, %c1_i32 : i32
      %ad_run = scalar.constant {ADAPT_RUN} : i32
      %ad_capped = scalar.minui %ad_more, %ad_run : i32
      %ad_word = scf.select %ad_full, %ad_capped, %c0_i32 : i32
      view.store %ad_word, %ad_view[%ad_slot] : i32, view<{ADAPT_ROWS}xi32>
""" if ADAPT_LOW else ""
    # a span without drafts (a prompt being read) starts its row at the shallow depth: a request never inherits the depth of the row's last reply,
    # which would change its epochs' shapes, so its rounding, from one identical request to the next
    adapt_reset = f"""    %ar_idle = scalar.cmpi eq, %credit, %c0_i32 : i32
    scf.if %ar_idle {{
      %ar_row = view.load %requests[%sr, 3] : view<[%plan_extent]x9xi32> -> i32
      %ar_mask = scalar.constant {ADAPT_ROWS - 1} : i32
      %ar_slot0 = scalar.andi %ar_row, %ar_mask : i32
      %ar_slot1 = scalar.assume %ar_slot0 [range(%ar_slot0, 0, {ADAPT_ROWS - 1})] : i32
      %ar_slot = index.cast %ar_slot1 : i32 to index
      %ar_at = index.constant {ADAPT_STATE + 12} : offset
      %ar_view = buffer.view %control_state[%ar_at] : buffer -> view<{ADAPT_ROWS}xi32>
      view.store %c0_i32, %ar_view[%ar_slot] : i32, view<{ADAPT_ROWS}xi32>
    }}
""" if ADAPT_LOW else ""
    mrope = bool((cfg.get("vision") or {}).get("mrope"))
    source_step = 1 if mrope else 2   # text-only ports advance the opaque source position by 2 per input
    # sampling records move behind the larger control header
    n = text.count("index.constant 640 : offset")
    assert n == 3, n
    text = text.replace("index.constant 640 : offset", f"index.constant {SAMPLING} : offset")
    decl = "func.decl @llm_storage(%maximum: i64, %span_capacity: i64, %context: i64, %pool: i64, %rows: i64, %pins: i64) -> (buffer, buffer, buffer, buffer, buffer)"
    text = _sub(text, decl, decl.replace("%pins: i64)", "%pins: i64, %drafting: i64)"))
    text = _sub(text, "  %allocations, %views, %origins, %draft, %geometry = func.call @llm_storage(%maximum, %span_capacity, %context, %pool, %rows, %pins) : (i64, i64, i64, i64, i64, i64) -> (buffer, buffer, buffer, buffer, buffer)\n  func.return %state,",
                f"""  %kind_at = index.constant {DRAFT_KIND} : offset
  %kind_view = buffer.view %state[%kind_at] : buffer -> view<1xi32>
  %kind_word = view.load %kind_view[0] : view<1xi32> -> i32
  %kind_zero = scalar.constant 0 : i32
  %drafting_on = scalar.cmpi ne, %kind_word, %kind_zero : i32
  %drafting64 = scalar.extui %drafting_on : i1 to i64
  %allocations, %views, %origins, %draft, %geometry = func.call @llm_storage(%maximum, %span_capacity, %context, %pool, %rows, %pins, %drafting64) : (i64, i64, i64, i64, i64, i64, i64) -> (buffer, buffer, buffer, buffer, buffer)
  func.return %state,""")
    text = _sub(text, "func.def public @encode_epoch(", "func.def @plain_encode_epoch(")
    text = _sub(text, "func.def public @publish_epoch(", "func.def @plain_publish_epoch(")
    text = _sub(text, "func.def public @epoch(", "func.def @plain_epoch(")
    text = _sub(text, "func.decl import(\"runner\") @execute_6(", """func.decl import("runner") @execute_5(%stage: i32, %b0: hal.buffer, %b1: hal.buffer, %b2: hal.buffer, %b3: hal.buffer, %b4: hal.buffer) -> (i64)

func.decl import("runner") @execute_7(%stage: i32, %b0: hal.buffer, %b1: hal.buffer, %b2: hal.buffer, %b3: hal.buffer, %b4: hal.buffer, %b5: hal.buffer, %b6: hal.buffer) -> (i64)

func.decl import("runner") @execute_4(%stage: i32, %b0: hal.buffer, %b1: hal.buffer, %b2: hal.buffer, %b3: hal.buffer) -> (i64)

func.decl import("runner") @execute_6(""")
    text += f"""
// ---- Speculative decoding (generated by draft/build_draft.py) ----
// Speculative spans reserve draft_depth + 1 packed inputs but the host supplies only the anchor; inputs
// therefore move to packed cursors (the sum of earlier span lengths), placeholders are zeroed, and the
// device plan copy carries the cursor in word 4, flag bit 4 (speculative: verify, do not publish
// recurrent state) and the output credit in bits 8..15. Spans are moved last to first, so a move never
// overwrites inputs not yet moved (cursors never precede their host offsets).
func.def public @encode_epoch(%control_state: buffer, %plan: buffer, %inputs: buffer, %media_plan: buffer, %first_count: i32, %next_count: i32, %input_count: i32, %first_media_count: i32, %next_media_count: i32, %first_packet_capacity: i32, %next_packet_capacity: i32, %eos: i32, %metadata: buffer, %tokens: buffer) -> (i32, buffer, i64, i64) {{
  %count, %state, %transfer_begin, %transfer_length = func.call @plain_encode_epoch(%control_state, %plan, %inputs, %media_plan, %first_count, %next_count, %input_count, %first_media_count, %next_media_count, %first_packet_capacity, %next_packet_capacity, %eos, %metadata, %tokens) : (buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, buffer, buffer) -> (i32, buffer, i64, i64)
  %origin = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c0_i32 = scalar.constant 0 : i32
  %c4_i32 = scalar.constant 4 : i32
  %c8_i32 = scalar.constant 8 : i32
  %header_bytes = index.constant 16 : offset
  %bounded_first = scalar.assume %first_count [range(%first_count, 1, 8192)] : i32
  %spans = index.cast %bounded_first : i32 to index
  %plan_extent = func.call @plan_capacity(%plan) : (buffer) -> (index)
  %requests = buffer.view %plan[%origin] : buffer -> view<[%plan_extent]x9xi32>
  %device = buffer.view %metadata[%header_bytes] : buffer -> view<[%spans]x9xi32>
  %media_total = scalar.addi %first_media_count, %next_media_count : i32
  %mixed = scalar.cmpi ne, %media_total, %c0_i32 : i32
  %one = index.constant 1 : index
  %eight = index.constant 8 : index
  %stride = scf.select %mixed, %eight, %one : index
  %token_bytes = buffer.length %tokens
  %token_words = index.cast %token_bytes : offset to index
  %four = index.constant 4 : index
  %words = index.div %token_words, %four : index
  %flat = buffer.view %tokens[%origin] : buffer -> view<[%words]xi32>
{gate_pre}  // cursors, flags and the total packed length
  %total = scf.for %s = [%c0 to %spans step %c1](%cursor = %c0_i32 : i32) -> (i32) {{
    %sr = index.assume %s [lt(%s, %plan_extent)] : index
{L1}    %flags = view.load %requests[%sr, 6] : view<[%plan_extent]x9xi32> -> i32
    %credit = view.load %requests[%sr, 7] : view<[%plan_extent]x9xi32> -> i32
    %speculative = scalar.cmpi ne, %credit, %c0_i32 : i32
{mark_ir}{adapt_reset}    %credit_bits = scalar.shli %credit, %c8_i32 : i32
    %spec_bits = scalar.ori %credit_bits, %c4_i32 : i32
    %marked = scalar.ori %flags, %spec_bits : i32
    %spec_flags = scf.select %mark_spec, %marked, %flags : i32
    // plain_encode_epoch's penalty bit (5) rides along (loom-skills#1797)
    %plain_flags = view.load %device[%s, 6] : view<[%spans]x9xi32> -> i32
    %c32_i32 = scalar.constant 32 : i32
    %penalty_bit = scalar.andi %plain_flags, %c32_i32 : i32
    %device_flags = scalar.ori %spec_flags, %penalty_bit : i32
    view.store %cursor, %device[%s, 4] : i32, view<[%spans]x9xi32>
    view.store %device_flags, %device[%s, 6] : i32, view<[%spans]x9xi32>
    %next = scalar.addi %cursor, %length : i32
    scf.yield %next : i32
  }}
  // move inputs to their cursors (last span first), zero placeholders
  scf.for %r = [%c0 to %spans step %c1] {{
    %last = index.sub %spans, %c1 : index
    %s = index.sub %last, %r : index
    %sr = index.assume %s [lt(%s, %plan_extent)] : index
    %sd = index.assume %s [lt(%s, %spans)] : index
{L2}    %begin32 = view.load %requests[%sr, 4] : view<[%plan_extent]x9xi32> -> i32
    %known32 = view.load %requests[%sr, 5] : view<[%plan_extent]x9xi32> -> i32
    %cursor32 = view.load %device[%sd, 4] : view<[%spans]x9xi32> -> i32
    %moves = scalar.cmpi ne, %begin32, %cursor32 : i32
    %length_b = scalar.assume %length32 [range(%length32, 0, 8192)] : i32
    %known_b = scalar.assume %known32 [range(%known32, 0, 8192)] : i32
    %begin_b = scalar.assume %begin32 [range(%begin32, 0, 8191)] : i32
    %cursor_b = scalar.assume %cursor32 [range(%cursor32, 0, 8191)] : i32
    %length = index.cast %length_b : i32 to index
    %known = index.cast %known_b : i32 to index
    %begin = index.cast %begin_b : i32 to index
    %cursor = index.cast %cursor_b : i32 to index
    scf.if %moves {{
      scf.for %q = [%c0 to %known step %c1] {{
        %kl = index.sub %known, %c1 : index
        %j = index.sub %kl, %q : index
        %src_t = index.add %begin, %j : index
        %dst_t = index.add %cursor, %j : index
        %src0 = index.mul %src_t, %stride : index
        %dst0 = index.mul %dst_t, %stride : index
        scf.for %w = [%c0 to %stride step %c1] {{
          %si = index.add %src0, %w : index
          %di = index.add %dst0, %w : index
          %sb = index.assume %si [lt(%si, %words)] : index
          %db = index.assume %di [lt(%di, %words)] : index
          %v = view.load %flat[%sb] : view<[%words]xi32> -> i32
          view.store %v, %flat[%db] : i32, view<[%words]xi32>
        }}
      }}
    }}
    // placeholders after the known inputs (speculative spans): zero ids; media records keep text
    // positions continuing the anchor's (t = h = w)
    scf.for %j = [%known to %length step %c1] {{
      %dst_t = index.add %cursor, %j : index
      %dst0 = index.mul %dst_t, %stride : index
      scf.for %w = [%c0 to %stride step %c1] {{
        %di = index.add %dst0, %w : index
        %db = index.assume %di [lt(%di, %words)] : index
        view.store %c0_i32, %flat[%db] : i32, view<[%words]xi32>
      }}
      scf.if %mixed {{
        %anchor0 = index.mul %cursor, %stride : index
        %anchor4 = index.add %anchor0, %four : index
        %ab = index.assume %anchor4 [lt(%anchor4, %words)] : index
        %t0 = view.load %flat[%ab] : view<[%words]xi32> -> i32
        %j32 = index.cast %j : index to i32
        %tj = scalar.addi %t0, %j32 : i32
        %five = index.constant 5 : index
        %six = index.constant 6 : index
        %p4 = index.add %dst0, %four : index
        %p5 = index.add %dst0, %five : index
        %p6 = index.add %dst0, %six : index
        %b4 = index.assume %p4 [lt(%p4, %words)] : index
        %b5 = index.assume %p5 [lt(%p5, %words)] : index
        %b6 = index.assume %p6 [lt(%p6, %words)] : index
        view.store %tj, %flat[%b4] : i32, view<[%words]xi32>
        view.store %tj, %flat[%b5] : i32, view<[%words]xi32>
        view.store %tj, %flat[%b6] : i32, view<[%words]xi32>
      }}
    }}
  }}
  // the input transfer covers every packed slot
  %total64 = scalar.extui %total : i32 to i64
  %stride_index = index.cast %stride : index to i64
  %word64 = scalar.constant 4 : i64
  %record_bytes = scalar.muli %stride_index, %word64 : i64
  %input_length = scalar.muli %total64, %record_bytes : i64
  %transfer_offset = index.constant 8 : offset
  %transfers = buffer.view %state[%transfer_offset] : buffer -> view<2x5xi64>
  view.store %input_length, %transfers[1, 4] : i64, view<2x5xi64>
  func.return %count, %state, %transfer_begin, %transfer_length : i32, buffer, i64, i64
}}

// Verified epochs: semantic progress comes from device acceptance (records of {MW + 2} i32:
// {{consumed, output_count, token[{MW}]}}); a speculative span's known count is zero.
func.def public @publish_epoch(%control_state: buffer, %plan: buffer, %media_plan: buffer, %count: i32, %first_media_count: i32, %next_media_count: i32, %verified: i32, %continues: i32, %next_speculative: buffer, %ordinary: buffer, %first_results: buffer, %next_results: buffer, %progress: buffer) {{
  func.call @plain_publish_epoch(%control_state, %plan, %media_plan, %count, %first_media_count, %next_media_count, %verified, %continues, %next_speculative, %ordinary, %first_results, %next_results, %progress) : (buffer, buffer, buffer, i32, i32, i32, i32, i32, buffer, buffer, buffer, buffer, buffer)
  %c0_i32 = scalar.constant 0 : i32
  %verifies = scalar.cmpi ne, %verified, %c0_i32 : i32
  scf.if %verifies {{
    %origin = index.constant 0 : offset
    %c0 = index.constant 0 : index
    %c1 = index.constant 1 : index
    %c1_i32 = scalar.constant 1 : i32
    %step = scalar.constant {source_step} : i32
    %bounded_count = scalar.assume %count [range(%count, 1, 2147483647)] : i32
    %length = index.cast %bounded_count : i32 to index
    %plan_extent = func.call @plan_capacity(%plan) : (buffer) -> (index)
    %requests = buffer.view %plan[%origin] : buffer -> view<[%plan_extent]x9xi32>
    %records = buffer.view %first_results[%origin] : buffer -> view<[%length]x{MW + 2}xi32>
    %published = buffer.view %progress[%origin] : buffer -> view<[%length]x21xi32>
    scf.for %i = [%c0 to %length step %c1] {{
      %ir = index.assume %i [lt(%i, %plan_extent)] : index
      %consumed = view.load %records[%i, 0] : view<[%length]x{MW + 2}xi32> -> i32
      %outputs = view.load %records[%i, 1] : view<[%length]x{MW + 2}xi32> -> i32
      %credit = view.load %requests[%ir, 7] : view<[%plan_extent]x9xi32> -> i32
      %speculative = scalar.cmpi ne, %credit, %c0_i32 : i32
      %known = scf.select %speculative, %c0_i32, %consumed : i32
      %verification = scalar.extui %speculative : i1 to i32
      view.store %consumed, %published[%i, 0] : i32, view<[%length]x21xi32>
      view.store %known, %published[%i, 1] : i32, view<[%length]x21xi32>
      view.store %outputs, %published[%i, 2] : i32, view<[%length]x21xi32>
      view.store %verification, %published[%i, 3] : i32, view<[%length]x21xi32>
{adapt_note}      scf.if %speculative {{
        %source = view.load %requests[%ir, 2] : view<[%plan_extent]x9xi32> -> i32
        %advance = scalar.muli %consumed, %step : i32
        %next_source = scalar.addi %source, %advance : i32
        view.store %next_source, %published[%i, 4] : i32, view<[%length]x21xi32>
      }}
      %bounded_outputs = scalar.assume %outputs [range(%outputs, 0, {MW})] : i32
      %output_extent = index.cast %bounded_outputs : i32 to index
      %c2 = index.constant 2 : index
      %c5 = index.constant 5 : index
      scf.for %j = [%c0 to %output_extent step %c1] {{
        %src = index.add %j, %c2 : index
        %dst = index.add %j, %c5 : index
        %src_b = index.assume %src [range(%src, 2, {MW + 1})] : index
        %dst_b = index.assume %dst [range(%dst, 5, {MW + 4})] : index
        %token = view.load %records[%i, %src_b] : view<[%length]x{MW + 2}xi32> -> i32
        view.store %token, %published[%i, %dst_b] : i32, view<[%length]x21xi32>
      }}
    }}
  }}
  func.return
}}

// propose (when any span proposes) -> verify or advance -> drafter catch-up. Stage tables: advance at
// 128, verify at {VERIFY_TABLE}, warm at {WARM_TABLE}; first proposal stage, level count and draft kind at {PROPOSE_FIRST}.
func.def public @epoch(%control_state: buffer, %shape: i32, %proposes: i32, %verifies: i32, %span_count: i32, %output_count: i32, %epoch_count: i32, %continuation_shape: i32, %continuation_proposes: i32, %first_media_count: i32, %next_media_count: i32, %residual: hal.buffer, %metadata: hal.buffer, %origins: hal.buffer, %state: hal.buffer, %tokens: hal.buffer, %outputs: hal.buffer, %carry: hal.buffer, %committed: hal.buffer, %results: hal.buffer, %draft_cache: hal.buffer, %draft_origins: hal.buffer, %next_results: hal.buffer) -> (i64) {{
  %c0 = scalar.constant 0 : i32
  %c1 = scalar.constant 1 : i32
  %c0_i64 = scalar.constant 0 : i64
  %bounded_shape = scalar.assume %shape [range(%shape, 0, 127)] : i32
  %shape_index = index.cast %bounded_shape : i32 to index
  %advance_at = index.constant 128 : offset
  %verify_at = index.constant {VERIFY_TABLE} : offset
  %warm_at = index.constant {WARM_TABLE} : offset
  %draft_at = index.constant {PROPOSE_FIRST} : offset
  %advance_view = buffer.view %control_state[%advance_at] : buffer -> view<128xi32>
  %verify_view = buffer.view %control_state[%verify_at] : buffer -> view<128xi32>
  %warm_view = buffer.view %control_state[%warm_at] : buffer -> view<128xi32>
  %draft_view = buffer.view %control_state[%draft_at] : buffer -> view<3xi32>
  %propose_first = view.load %draft_view[0] : view<3xi32> -> i32
  %levels = view.load %draft_view[1] : view<3xi32> -> i32
  %kind = view.load %draft_view[2] : view<3xi32> -> i32
  %drafting = scalar.cmpi ne, %kind, %c0 : i32
  %propose = scalar.cmpi ne, %proposes, %c0 : i32
  %verify = scalar.cmpi ne, %verifies, %c0 : i32
{gate_epoch}  scf.if %{propose_flag} {{
    %bits = scalar.constant 32 : i32
    %below = scalar.subi %span_count, %c1 : i32
    %leading = scalar.ctlzi %below : i32
    %level = scalar.subi %bits, %leading : i32
    %last = scalar.subi %levels, %c1 : i32
    %chosen = scalar.minui %level, %last : i32
{red_pick}    %pstage = scalar.addi %{propose_base}, %{propose_level} : i32
{"    %proposal = func.call @execute_4(%pstage, %metadata, %tokens, %draft_origins, %draft_cache) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)" if dflash else ("    %proposal = func.call @execute_5(%pstage, %metadata, %tokens, %origins, %state, %carry) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)" if draft["kind"] == "assist" else "    %proposal = func.call @execute_7(%pstage, %metadata, %tokens, %draft_origins, %draft_cache, %carry, %origins, %state) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)" if propose_penalize() else "    %proposal = func.call @execute_5(%pstage, %metadata, %tokens, %draft_origins, %draft_cache, %carry) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)")}
  }}
  %target = scf.if %verify -> (i64) {{
    %vstage_table = view.load %verify_view[%{eff}] : view<128xi32> -> i32
    %vstage = {vstage_pick}
    %completion = func.call @execute_7(%vstage, %residual, %metadata, %origins, %state, %tokens, %committed, %results) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)
    %count64 = scalar.extui %span_count : i32 to i64
    %record = scalar.constant {4 * (MW + 2)} : i64
    %length = scalar.muli %count64, %record : i64
    %feedback = func.call @feedback(%c1, %results, %c0_i64, %length) : (i32, hal.buffer, i64, i64) -> (i64)
    scf.yield %completion : i64
  }} else {{
    %astage = view.load %advance_view[%{eff}] : view<128xi32> -> i32
    %completion = func.call @execute_6(%astage, %residual, %metadata, %origins, %state, %tokens, %outputs) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)
    %count64 = scalar.extui %span_count : i32 to i64
    %word = scalar.constant 4 : i64
    %length = scalar.muli %count64, %word : i64
    %feedback = func.call @feedback(%c0, %outputs, %c0_i64, %length) : (i32, hal.buffer, i64, i64) -> (i64)
    scf.yield %completion : i64
  }}
  %done = scf.if %{warm_flag} -> (i64) {{
    %accepted = scf.if %verify -> (hal.buffer) {{
      scf.yield %committed : hal.buffer
    }} else {{
      scf.yield %metadata : hal.buffer
    }}
    %wstage = view.load %warm_view[%{eff}] : view<128xi32> -> i32
{"    %warm = func.call @execute_5(%wstage, %residual, %accepted, %draft_origins, %draft_cache, %tokens) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)" if dflash else "    %warm = func.call @execute_6(%wstage, %residual, %accepted, %draft_origins, %draft_cache, %carry, %tokens) : (i32, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer, hal.buffer) -> (i64)"}
    scf.yield %warm : i64
  }} else {{
    scf.yield %target : i64
  }}
  func.return %done : i64
}}
"""
    return text


def card_execution(execution, draft):
    """model.json execution settings for the selected drafter (continuation stays at one epoch)."""
    execution = dict(execution)
    execution["draft_depth"] = int(draft.get("depth", 3))
    # SPEC_MAX_SESSIONS (choice draft.gate.max_sessions): at most N live sequences, 2N more held in loom-serve's queue
    cap = int(os.environ.get("SPEC_MAX_SESSIONS", "0") or 0)
    if cap > 0:
        assert cap <= GATE_SLOTS, f"SPEC_MAX_SESSIONS {cap} > the occupancy gate's {GATE_SLOTS} slots"
        execution["max_sessions"] = cap
        execution["pending_requests"] = max(32, 2 * cap)   # 32: loom-serve's own default
    return execution


def card_drafter(card, pkg, draft):
    """DFlash: the drafter checkpoint is a second parameter scope ("draft") of the chat variant."""
    import os
    if draft["kind"] not in ("dflash", "assist") and not draft.get("block_gguf"):   # MTP: only a sidecar in its own scope (build.py)
        return card
    src = draft.get("block_gguf") or draft["gguf"]
    name = os.path.basename(src)
    link = os.path.join(pkg, "parameter", name)
    if os.path.lexists(link):
        os.remove(link)
    try:
        os.symlink(os.path.abspath(src), link)
    except OSError:
        os.link(os.path.realpath(src), link)
    params = card["variants"]["gguf"]["services"]["chat"]["parameters"]
    params["draft"] = {"files": [{"path": f"parameter/{name}", "format": "gguf"}]}
    return card

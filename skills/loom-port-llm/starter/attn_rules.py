"""Decode/verify attention variants, shared by gen_llm.py (which emits them) and make_kernel_tests.py (which must
test the variant the model launches). Env: ATTN_GQA, ATTN_GQA_FROM, ATTN_UNROLL, ATTN_BFLY, ATTN_PAGED, ATTN_ILP, ATTN_MT, ATTN_MT_FROM, ATTN_MT_MIN_KV, ATTN_GQA_DRAFT (see gen_llm.py)."""
import os

UNROLL = int(os.environ.get("ATTN_UNROLL", "16"))   # keys per decode-attention block (gen_llm.py)
ATTN_BFLY = os.environ.get("ATTN_BFLY", "1") == "1"   # decode attention: a block's key scores in one butterfly all-reduce
ATTN_PAGED = os.environ.get("ATTN_PAGED", "1") == "1"   # decode attention: 16-aligned key blocks, one page lookup each
ATTN_ILP = int(os.environ.get("ATTN_ILP", "1"))   # independent softmax chains per block (2, 4: no gain on Qwen3.8-27B at 32k)
# Decode split kernel (non-drafting packages): K/V loaded once for the G query heads of a KV head (gen_llm.gqa_split); the
# per-head body stays for contexts under ATTN_GQA_FROM visible keys. Nodraft Qwen3-4B (kv8, d128), same runner: decode_32k
# 24.5 -> 28.3 (+15 %), decode/2k/4 streams within noise. ATTN_GQA=0 keeps the per-head kernel.
ATTN_GQA = os.environ.get("ATTN_GQA", "1") == "1"
ATTN_GQA_FROM = int(os.environ.get("ATTN_GQA_FROM", "4096"))
# Drafting packages (verify spans, 1-token and ctx-gated epochs) carry the same K/V-once body: every token past ATTN_GQA_FROM keys
# reads each key once for its G heads, the tokens of a verify span re-read through the cache (the multi-token path below hands over
# to it at ATTN_GQA_FROM). Same-runner decode_32k, drafted vs main: Flint (4 KV heads, DFlash d3) 50.1 -> 57-61, Llama-3.1-8B
# (8 KV heads, ngram d2) 24.9 -> 29.7. ATTN_GQA_DRAFT=0: nodraft only. Not with the segment path (<= 2 KV heads, gen_llm.seg_tokens).
ATTN_GQA_DRAFT = os.environ.get("ATTN_GQA_DRAFT", "1") == "1"
GQA_D64 = os.environ.get("ATTN_GQA_D64", "0") == "1"   # head_dim 64 (Granite 40/8 heads): the K/V-once body too (A/B switch)
GQA_MT = os.environ.get("ATTN_GQA_MT", "0") == "1"   # nodraft packages with the K/V-once body keep the multi-token split path too (A/B switch)
GQA_D256 = os.environ.get("ATTN_GQA_D256", "1") == "1"   # head_dim 256 (qwen35 hybrids, 252 VGPRs) carries the body in drafting packages too
# per-target (loom-kb per_target): the gfx12 twin g_attention_split_rdna4 reads ATTN_GQA_D256__RDNA4 (unset = the same as the gfx11 kernel)
from flash2_rdna4 import twin_env  # noqa: E402
GQA_D256_RDNA4 = twin_env(os.environ).get("ATTN_GQA_D256", "1") == "1"
ATTN_MT = int(os.environ.get("ATTN_MT", "4"))   # verify-span tokens per wave (gen_llm.multi_token_split)
ATTN_MT_FROM = int(os.environ.get("ATTN_MT_FROM", "1024"))   # ... from this position on
# The span path leaves one workgroup per (4 tokens, KV head, split), each running its tokens serially: with fewer KV
# heads the grid is too small to hide that latency. Same-runner decode_32k, path on vs off (ngram depth 2-3 unless noted):
# 8 KV heads +8 % (Llama-3.2-3B), +21 % (Qwen3-4B DFlash), 2x (Qwen3-8B); 4 KV heads 0 % (Qwen2.5-7B), -15 % (Flint DFlash);
# 2 KV heads -6 % (Qwen2.5-1.5B) to -27 % (Qwen2.5-0.5B, head_dim 64); 1 KV head -17 % decode_2k (gemma-3-1b).
GQA_U = int(os.environ.get("ATTN_GQA_U", "8"))   # keys per block of the K/V-once body (decode_32k, same runner, nodraft: Qwen3-30B-A3B kv4 35.2 -> 36.5 (+3.7 %), Qwen3-8B kv8 22.9 -> 23.2 (+1.5 %) vs 16)
# per-target: the gfx12 twin reads ATTN_GQA_U__RDNA4. hrx-loom 0.3.0 spills the d256 G=8 body (q + acc of 8 heads, 8 keys of K and V: 256 VGPRs)
# 4x more inside the key loop than 0.2.0 (325 vs 82 scratch ops per block); 4 keys per block fit without spills on both SDKs.
GQA_U_RDNA4 = int(twin_env(os.environ).get("ATTN_GQA_U", "8"))
ATTN_MT_MIN_KV = int(os.environ.get("ATTN_MT_MIN_KV", "8"))   # KV heads from which the span path is taken


def gqa_u(twin=False):
    """Keys per block of the K/V-once body of the gfx11 kernel, or of its gfx12 twin."""
    return GQA_U_RDNA4 if twin else GQA_U


def paged(U):
    return ATTN_PAGED and 16 % U == 0


def butterfly(U):
    return ATTN_BFLY and U & (U - 1) == 0 and 2 <= U <= 32


def ilp(U):
    return ATTN_ILP if U % ATTN_ILP == 0 else 1


def gqa(draft_on, seg, d=128, twin=False):
    """Does the decode split kernel carry the K/V-once body? Head_dim 128 nodraft packages, and drafting ones without the
    segment path (head_dim 256 too: GQA_D256)."""
    if d == 256:
        return ATTN_GQA and draft_on and ATTN_GQA_DRAFT and (GQA_D256_RDNA4 if twin else GQA_D256) and not seg
    return (d == 128 or (d == 64 and GQA_D64)) and ATTN_GQA and (not draft_on or (ATTN_GQA_DRAFT and not seg))


def multi_token(U, kv_heads):
    """Does the decode attention with U keys per block and `kv_heads` KV heads take the multi-token path?"""
    return 1 < ATTN_MT <= U and kv_heads >= ATTN_MT_MIN_KV and paged(U) and butterfly(U) and ilp(U) == 1


# Long-context decode/verify attention on full-attention layers through the MMA tile (gen_flash2.py role dsplit,
# {P}_attention_dsplit): a token at position >= DS_MIN on a full layer is computed by the workgroup of its aligned
# 16-position block (the block's first token of its run in the epoch leads; columns = the block's positions, the
# verification span's tokens together), one workgroup per (block, KV head, split); split z covers the absolute keys
# [z C, z C + C) with C = ds_chunk(block position), so a token's partials depend on its own position only (drafted ==
# undrafted). The split kernel skips those tokens and g_attention_combine folds ceil((position + 1) / C) partials.
# ATTN_DSPLIT=1 turns it on (drafting packages with the segment path: head_dim 128, at most 2 KV heads).
DSPLIT = os.environ.get("ATTN_DSPLIT", "0") == "1"
DS_MIN = int(os.environ.get("SEG_MIN", "8192"))   # the segment path's threshold: the same tokens move
DS_CMIN = int(os.environ.get("ATTN_DSPLIT_CMIN", "256"))   # smallest split (keys); a power of two times 32
DS_SPLITS = 64   # the decode partial buffers' split slots
# ATTN_DSPLIT_SWA=1: sliding-window layers too (the window's keys in absolute chunks of DS_SWA_C; a token's partials are
# its window's chunks in order, the window's lower edge masked inside its first chunk)
DS_SWA = DSPLIT and os.environ.get("ATTN_DSPLIT_SWA", "0") == "1"
DS_HPW = int(os.environ.get("ATTN_DSPLIT_HPW", "0"))   # span mode: query heads per wave (1 or 2; 0: aligned 16-position blocks)
DS_PF = os.environ.get("ATTN_DSPLIT_PF", "0") == "1"   # next K/V tile in flight during this tile's math (gen_flash2.dsplit_prefetch)
DS_SWA_C = int(os.environ.get("ATTN_DSPLIT_SWA_C", "256"))
assert DS_MIN % 16 == 0
assert not DSPLIT or all(c >= 32 and c & (c - 1) == 0 for c in (DS_CMIN, DS_SWA_C)), "ATTN_DSPLIT_CMIN, ATTN_DSPLIT_SWA_C: a power of two times 32"


def ds_window_ok(window):
    """Do a sliding window's keys always fit the split slots? (a window of W keys touches at most (W - 2) // C + 2 chunks of C)"""
    return not DS_SWA or not window or (window - 2) // DS_SWA_C + 2 <= DS_SPLITS


def ds_chunk(pos0, p):
    """IR lines: %{p}chunk (i32), the split size of a token whose aligned 16-position block starts at pos0 (i32 SSA name):
    the smallest DS_CMIN * 2^k with ceil((pos0 + 16) / C) <= DS_SPLITS (positions up to 2^12 * DS_CMIN * 64)."""
    o = [f"""  %{p}c16 = scalar.constant 16 : i32
  %{p}cs = scalar.constant {DS_SPLITS} : i32
  %{p}c1 = scalar.constant 1 : i32
  %{p}c0 = scalar.constant 0 : i32
  %{p}end = scalar.addi {pos0}, %{p}c16 : i32
  %{p}chunk0 = scalar.constant {DS_CMIN} : i32"""]
    for i in range(12):
        o.append(f"""  %{p}span{i} = scalar.muli %{p}chunk{i}, %{p}cs : i32
  %{p}small{i} = scalar.cmpi slt, %{p}span{i}, %{p}end : i32
  %{p}twice{i} = scalar.shli %{p}chunk{i}, %{p}c1 : i32
  %{p}chunk{i + 1} = scf.select %{p}small{i}, %{p}twice{i}, %{p}chunk{i} : i32""")
    o.append(f"  %{p}chunk = scalar.addi %{p}chunk12, %{p}c0 : i32")
    return "\n".join(o)

# Model: Qwen-Qwen4-35B-A3B-loom

Qwen4-35B-A3B (GGUF arch qwen4exp, Q4_K_M from loom-fun/Qwen4-35B-A3B-GGUF (byte-identical to ggml-org's original upload) + MTP sidecar `mtp-*.gguf` + BF16 projector), built by the generic generator
(`gen_qwen4exp.generic` fills the config: hyper-connections `hc`, n-gram embedding `ple_ngram`, fused qkv+gate, sigmoid GDN gate;
`hc_llm.py`, `gen_ple.py`). Family facts: `arch/llm/moe/qwen4exp`.

Two program sets in one package:
- `program/` (preset `chat`): Strix Halo, resident n-gram table, image input, the native context 1048576 (choice
  `context.kernel_max` lifts the kernels' 262144 position cap on strix-halo; pool 1114112 = 29.8 GiB of KV, built with an 80 GiB
  budget), prefill 4096. Serve it with the elastic `--memory_bytes=83000000000` (the card's quick start): a fixed backing would
  commit all ~76 GiB (weights, KV pool, workspace) up front. Its choices resolve
  for strix-halo alone (build.py `OWN_R9700`): gfx11 kernels only, whatever LOOM_RDNA4 the caller exports.
- `program/r9700/` (preset and service `chat-r9700`, `weights_r9700.loom`, `llm_config_r9700.json`): built by build.py with
  `--devices radeon-r9700`; the table is streamed each epoch through a device row cache in the residual allocation
  (`gen_ple.stream_package`), image input with a 1024-token budget (`vision.r9700_set`, `vision.r9700_max_tokens`), the exec.* settings below.

Rules (the arch node `arch/llm/moe/qwen4exp`, keyed `hidden: 2048`, so the UD quants' nodes share them; this node's scope.json keeps
the R9700 preset, `vision.r9700_*` and the R9700 `draft.gate.occ_depth`): MTP proposal head over 65536 rows (`draft.propose.head_rows`), expert matvec rows 4
(`moe.decode.rows_per_wg`; not per-target, so on both program sets), the R9700 preset (context 262144, prefill 1024, 4 rows, draft
depth 3, no automatic caches: `exec.cache_target_bytes` 0) with the compact QSA indexer cache (`qsa.cache.compact`), the split tiled
selection (`qsa.select.split`) and a 2 GiB projector reservation (`vision.projection_budget`), served elastic
`--memory_bytes=33800000000 --pool_backing=elastic --state_slab_bytes=8mib --weight_slab_bytes=64mib`. Why 4 rows: the agent gate sends each turn three
times (spaced, compact and ASCII-escaped JSON) and requires one reply, and loom-serve resumes a retained row only when a prompt
extends its history exactly. With 2 rows and no automatic caches the third request re-prefills the whole history and its greedy reply
differs from the incremental path's (agent and agent_think_off: 2 of 6 turns on the R9700, the same with Strix Halo programs, with or
without the prefix cache); with 4 rows every request resumes a row and both gates pass. Without automatic caches a fifth concurrent
request queues, and a conversation whose row was taken re-prefills its history. The generic path's attention is QSA sparse (`gen_qsa.py`, cfg qsa.mode, the qwen4exp default).

Strix Halo rules (`devices: ["strix-halo"]`, so `program/r9700/` keeps its kernels): the round-3 set in `arch/llm/moe/qwen4exp`
(several port sawansri's UD-XL card). MTP sidecar per program set (llm_config `mtp.gguf_device`): Strix Halo reads the Q8_0
`mtp-*.gguf` from the main GGUF's repo with native Q6_K proposal rows; the R9700 set keeps the Q4_K_M head (the Q8_0 head's A/B was on
Strix Halo only). Under hrx-loom 0.3.0 the `chat-r9700` preset at 33.8 GB answers image requests with 503 "image component is
unavailable" with either head and in the published package too (SDK string: "image parameters exceed available capacity").

gfx1150 (Radeon 890M, 32 GB laptop; the separate card `Qwen4-35B-A3B-Loom-gfx1150`): the R9700 set stops at TARGET/052 there (an
RDNA4-only QSA kernel), so build a gfx11 set with `build.py --devices gfx1150`, context 32768, prefill 512, 4 rows, MTP depth 3, text
only, the table streamed (`ple_ngram.stream`; build.py leaves a streamed table out of the resident weights when it sizes the context).
Memory fit, serve flags and rows (also unsloth's UD-IQ4_XS at 25 GB): `device/rdna3/gfx1150`. Open: the consistency gate fails there and on Strix
Halo with these programs: after a concurrent batch finishes, a later solo request on two of the four prompts picks a different
near-tied word than on a fresh server (not drafting, the row cache, QSA sparse, the row slot, pool size or backing).

# Family: qwen4exp

GGUF arch values: qwen4exp (Qwen3.8-Flash-Next). Built by the starter's family generator `starter/qwen4exp/gen_qwen4exp.py`
(build.py and port.sh route the arch there): template programs owned in loom-skills (translated from the SDK-0.3-qualified
hrx-loom-library package, `SOURCE.json`), checkpoint-derived `config.loom` (PLE hash constants), `model.json`, memory
figures and the `loom-setup/sdk.json` pin. Port: `port.sh unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf W`
(split GGUFs are never auto-picked; the Q8_0 MTP head and `mmproj-BF16.gguf` are fetched from the repo root). The card pins the repo at
revision `d96201194f10` (Unsloth's "UD 3.1" requant: same tensor formats and dims as the older `766911a6`, different quantized data and
shard split, shard 4 = the PLE table); the card's Gufo engine column pins the same file, so that comparison is same-file.

## Contents

- Optimization levers (Strix Halo, DevLab)
- Generated UD-Q4_K_XL drafted decode
- Offline link check (SDK 0.3.0)

Math (llama.cpp `src/models/qwen4exp.cpp`; traps a reimplementation gets wrong):
- 48 layers: layer l is full attention when (l+1) % 4 == 0 (12 layers, QSA), else gated delta-net (36). GDN value head h
  reads key head h % 16 (tiled, not grouped); the GDN output gate is sigmoid (Qwen3.5: SiLU); attention is Qwen3.5's
  gated attention (q|gate interleaved per head, sigmoid gate), q/k RMSNorm, partial IMRoPE 64 of 256 dims, sections [11, 11, 10].
- Hyper-connections: the residual is 4 streams x 2560. Before every sublayer and the head, a mixer: per-stream RMSNorm with
  a 10240 gamma, `lo = silu(down(xn) / 4)` (Q8_0 10240 -> 320), `gate = up(lo)` (320 -> 10240), block input =
  mean over streams of `xn * sigmoid(gate)`, `inject = inject_w . xn / 4` (F32 10240 -> 4). After the sublayer every stream
  adds `2 * sigmoid(inject_s) * out`. No output norm: the head mixer is it. 97 mixers per token (~0.68 GB/token at Q8_0).
  Mixer matrices keep the GGUF's format (`hc.weights` src: BF16 in the Q4_K_M file and the UD-Q8 up matrices, Q8_0 in the
  UD-Q4 / UD-Q6 files). Re-quantizing BF16 mixers to Q8_0 cost UD-Q8 decode mean KL 0.0109 -> 0.0168 (shard 0, llama.cpp 0.0126)
  and gave the Q4_K_M card a 10x first-token KL gap. BF16 mixers decode through `decode.hc.bf16_mv` (gen_hc_mvb.py, fused act / mix
  with `decode.hc.fused` 4); BF16 is twice Q8_0's bytes, so they stay slower than Q8_0 mixers (Strix Halo kernel bench, 4 tokens, weights from DRAM: 46 vs 26 us per mixer).
- PLE (layer 1 only, before its attention mixer): 16 rows x 160 (IQ4_NL) of a 26.8 GiB table, hashed from the token and
  its 2 predecessors (multipliers, xor, mod ~20M primes; an EOS 248044 in the window cuts older context), gated by a
  signed-sqrt sigmoid of key . query per stream, plus a depthwise conv (kernel 4, dilation 3, history 9 x 10240) and SiLU.
  The table stays in the GGUF: rows are read on demand into a bounded cache (resident set 76.9 GiB instead of 104).
- QSA: an indexer (4 heads x 128, BF16) scores 4-cell key blocks (pooled key = RMSNorm of the mean raw key, rotated at the
  block's first position) with sum over heads of ReLU(q . k) / sqrt(128); the top 512 blocks plus the open tail are
  attended: identical to dense attention up to ~2k tokens.
- MoE: 512 experts top-10 (softmax, normalised), shared expert with a sigmoid gate; routed down Q5_1 (Q8_0 on 5 layers),
  gate/up Q4_K (Q5_K on layer 2). MTP: one QSA + MoE block with its own mixers, `eh_proj` per stream on
  [enorm(e); hnorm(h_s)] (hnorm is 10240-wide), its own head mixer.

## Optimization levers (Strix Halo, DevLab)

Everything kept is bit-identical (greedy text matched the base on every A/B) and is a template default with a config switch
(`program/config.loom`; `0` restores the base kernels). Combined vs the generator base: AR decode +3.8 %, MTP decode +3.7 %, pp1k
+2.6 %, pp2k +7.3 %; the per-lever gains overlap and do not add.

Kept:
- BF16 router and GDN alpha/beta, packed in place at load (every value is BF16-exact in the GGUF; the build checks): MTP decode +1.3 %.
- Prefill HC down GEMM over full K with 64x320 tiles for passes above 2048 rows (`hc_down_schedule` 0; input read once instead of 5x): pp2k +4.2 %.
- Two-stage sampler (243 chunk extrema, then the selection tail): AR decode +1.8 %.
- Lane-resident routed-expert prefill kernels (`expert_prefill` 2; 128-row records, the only matrix schedule): down Q5_1 -6 %.
- Decode HC bandwidth (`hc_decode_*`, `hc_prefetch_bytes`: pipelined down/inject, wide up/mix, ten-wave combine, 1 MiB MALL prefetch of the down weight): AR +1.5 %.
- Prefill HC scaled route (`hc_prefill_scaled` 1: the combine publishes an F32 inverse RMS and the matrix GEMMs rebuild the normalized operand): pp2k +1.4 %, pp1k +0.9 %.
- Shared expert beside routing (`ffn_shared_overlap` 1; gate/up beside the router projection, down beside the top-10 selection): AR +1.1-1.8 %, MTP +0.8 %.
- One-row AR recordings (`single_row_stage` 1; drops ~236 zero-workgroup launches per token): AR +2.0 %.
- Fused GDN decode (`gdn_decode_rows` 4, `kernel/gdn_decode.loom`; conv, alpha/beta, recurrence and gated norm in one launch per GDN layer, packets of <= 4 rows): AR +1.9 %, MTP +1.1 %.
- Draft depth 3 (depth 5 ties; 7 and 15 are slower).

Round 3 kept (Strix Halo only: `devices: ["strix-halo"]` rules in this node's scope.json, keyed `hidden: 2048` so every quant of
Qwen4-35B-A3B takes them (the Q4_K_M and the unsloth UD-Q4_K_XL / UD-Q6_K_XL / UD-Q8_K_XL model nodes); several port sawansri's UD-XL card,
credit Sawan Srivastava). Each passed a bit-exact kernel A/B with a failing negative control. Combined vs main, one DevLab 85 W job:
pp1k 2112 -> 2479, pp2k 2294 -> 2700, pp8k 2494 -> 2940, pp32k 2172 -> 2665, MTP decode 71.3 -> 77.9, decode at 32k 64.1 -> 71.6,
4 streams 143.6 -> 183.2 tok/s; the last levers add about +4 % decode locally.
- Weight-stationary routed-expert prefill over 128-route records (`moe.prefill.ws128`, knobs `MOE_WS_FENCE`, `MOE_WS_NG`).
- GEMM epilogues: q/gate split (`prefill.fuse.qg_split`), token-tiled GDN conv + SiLU + q/k norm (`prefill.gdn.conv_qkn`), conv in the
  256-row qkv GEMM epilogue (`prefill.gdn.qz_conv`). `prefill.hc.rebuild` (+4.5 % pf1k/2k) is
  off: with it the agent gate's first token flips from llama.cpp's "Simple" (-0.30) to "The" (-2.07, a 1.77 nat FAIL) on a 292-token
  thinking prompt, and turning off only it restores the token (root cause open: its pre kernel stores the residual in f16).
- Prefill router + top-k concurrent with the shared expert, then the ws128 records and routed GEMMs (`moe.route.prefill_overlap` 2).
- Decode expert dedup across the packet's rows (`moe.decode.dedup*`; the half-wave down split wins for Q6_K only: 118 -> 103 us).
- GDN decode: verify records fold factors instead of capture/restore/replay (`decode.spec.gdn_fold`, deferred into the next verify at 4
  streams: `decode.spec.gdn_fold_defer`); 512 one-wave column groups (`hybrid.gdn.row_lanes` 8, `hybrid.gdn.cols` 2; 8x4 left half the
  CUs idle); in-recurrence q/k norms (`decode.gdn.rec_qk`); split-store projections (`decode.gdn.qz_store`); concurrent alpha/beta
  (`decode.gdn.ab_concurrent`). QSA decode: live-count score grid (`qsa.decode.chunk_listed`; the 1M grid launched 16k empty
  workgroups per layer), 8x unrolled index GEMV, gfx11 split selection, 64-wide indexer projections. Decode at 32k +12 %.
- 4 streams: drafting stays on at reduced depth (`draft.gate.occ_depth` 1); fuller 8/16-token verify grids (`decode.mv.many_wg` 256).
- More than 32 streams: drafted epochs with more live spans than the occupancy gate's 32 slots take the ungated full-depth shape and corrupt
  output (Q4_K_M, Strix Halo; undrafted at 64 streams is correct). The preset caps live sequences at 32 and queues 64 more
  (`draft.gate.max_sessions` 32), so 32 and 64 concurrent requests are correct and run at the 32-stream rate. Open: the full-depth >32-span path.
- Q8_0 MTP sidecar with native Q6_K proposal rows on Strix Halo (`mtp.gguf_device` keeps the Q4_K_M head on the R9700, where
  the Q8_0 head was not A/B'd).
Round 3 open: dense prefill GEMMs at 65-70 % of the WMMA rate; the fused decode HC mixer, packed tile attention and alpha/beta WMMA
stay opt-in under root-cause debugging and dev gates.

Stopped (measured, same conditions):

| Lever | Result |
|---|---|
| Combine fused into decode down/inject (2 launches per mixer) | AR flat, MTP -0.7 %: launch count is not the bound |
| Wider int8 / BF16 hi-lo prefill HC down routes | pp1k +0 %, MTP decode -2.9 % (shared kernel's LDS/VGPR growth costs decode) |
| `hc_up_raster` 1 | worse than 0 (pp2k 1507-1536 vs 1568) |
| Decode expert GEMV more loads in flight, 4 rows/wave down | within noise; gate/up 16-to-12-wave occupancy drop cost -1.5 % combined |
| Dense prefill 128x256 panels + z fused into GDN projection | priced < 1 % (dense GEMMs at 74-80 % of the WMMA rate); measured -1 % / +0.2 % |
| Expert prefill design 3 (K128 windows, double-buffered down) | ties design 2 (0.218 vs 0.219 ms/token) |
| Expert prefill design 4 (two weight windows in flight, cross-tile prefetch) | hangs the GPU (out-of-bounds record read past the item count) |
| Expert prefill streamed items (static-stride / claim counter) | static-stride within noise (0.222 vs 0.230 ms/token, pp2k flat); claim counter changed the text |
| MALL prefetch beside latency-bound decode launches (`decode_prefetch`), routed-expert head prefetch (`route_prefetch`) | together -1.8 % AR vs the overlap alone; opt-in (default 0) |
| Shared expert as an 11th routed slot (`single_row_shared_slot`) | removes two launches but serializes the shared expert the overlap hides; opt-in (default 0) |
| Prefill HC down split 64x160 / tall 128x320 tiles (`hc_prefill_down`) | pp2k flat (1586/1584 vs 1591), tile kernel tests failed: LDS occupancy is not the bound |
| MTP proposal gate (withhold low-confidence rows), depth 5/7 with it | gate 3: -5 % (depth 3), -8 % (depth 5); gate 1 ties |
| Direct (uncached) parameter I/O (`--parameter_mode=direct`) | refused: PLE rows are 90 B, HAL file transfers need 512/512/512 alignment; open lever: align the PLE rows in the package |

Remaining gap vs gufo (pp2048, ms/token): experts 0.287 vs 0.189 (a pp2k pass touches all 512 experts on every layer, 77 GB of
weights, floor 0.152 ms/token at 230 GB/s; Loom streams ~160 GB/s, gufo ~199); HC 0.104 vs 0.065 (the down GEMM runs 1 workgroup
per CU, LDS-bound). AR decode 31.4 vs ~32 tok/s: dense projections, experts, head and GDN run at 186-233 GB/s; HC mixers and launch
gaps make up the rest.

DevLab measurement: on some Strix hosts the drafted and AR perf sessions stall (6-25 tok/s; the published 0.2.0 card too), coinciding
with loadavg 13-20 and IO pressure 55-80 while the NVMe sits idle. A same-prompt check (`ab_decode.py`) or another host resolves it.

llama.cpp baseline memory: llama.cpp (b1371 ROCm, b12211 Vulkan) loads with load mode "none" by default on Strix Halo, so the 27.5 GB PLE table becomes a CPU buffer in RAM (anon RSS ~27 GB; MemAvailable fell to 5-8 GiB on a 128 GB machine); `--no-repack` does not change that. `-lm mmap` keeps the table file-backed and reads rows on demand, as Loom and Gufo do: anon RSS 0.3 GB, but 1.3-2 GB of NVMe reads per 300-token request and drafted decode 25-30 % slower (ROCm 30.6-33.6 to 23.8, Vulkan 35.6 to 27.1). Cards use llama.cpp's defaults for the margin and may show `-lm mmap` as a separate memory-matched column.

## Generated UD-Q4_K_XL drafted decode

Drafted decode of the generated UD-Q4_K_XL package (hidden 2048, Q4_K / Q5_K / Q6_K experts, MTP depth 2, Strix Halo DevLab, SDK
0.3.0) against the hand-written UD-Q4_K_XL card (depth 3 with a confidence stop, two-epoch continuation):
- `moe.decode.wmma` (f16 WMMA routed experts over the dedup scan) takes greedy decode from 75.8 to 85.0 tok/s; thinking off it ties
  the card (84.9-87.3), thinking on it trails it (87 vs 93): 23.9 vs 21.9 ms per verify epoch at equal accepted tokens.
- The epoch gap is not verify rows: a final-draft drop at 0.3 (`draft.mtp.conf_last`, 1.66 drafts per epoch, the card 1.69) runs
  23.5 ms. Not continuation: the card at `continuation_epochs` 1 runs 22.1 ms per epoch (2: 21.9). Not launch count: 731 vs 531
  launches per token, and the three-launch exact HC mixer (`decode.hc.fused` 4) ties (87.1 vs 87.2).
- Routed experts are bound by cold weight reads in serving: per call at equal rows, Q4_K gate/up 93 vs 86 us and Q6_K down 76 vs
  66 us for the card's kernels, while the two gate/up kernels tie in isolation (cold disjoint pools, random or 13-expert overlapping
  routes, local and DevLab Strix). A second launch of the same experts reads warm weights (gate/up about 50 us), so a run-twice
  ablation under-prices them. The in-situ difference is open.
- At depth 2 on this build (WMMA experts, greedy, thinking on): confidence stop (`draft.mtp.conf_stop`) and the final-draft drop
  tie or lose. Single-stream decode: no stop 87.1 tok/s, stop 0.3 86.8, stop 0.5 87.4, drop 0.3 85.6, drop 0.5 86.0 (the card
  91.2). 4 streams, aggregate: no stop 185.8, stop 0.5 186.5, drop 0.3 188.7, drop 0.5 180.1 (the card 193.2). Coupled
  sampled proposals (`draft.mtp.couple`, alpha 0.55 / 0.8) lose acceptance (0.52 vs 0.56).

## Sampled decode: Gumbel-coupled MTP proposals

- Condition: a generated package with MTP drafting over a reduced-vocabulary proposal head (`PROPOSE_HEAD_ROWS`), sampled
  requests (the recommended t1_p0.95_k20), Strix Halo, SDK 0.3.0.
- With greedy proposals, sampled acceptance falls by a quarter (Q4_K_M card: tokens per verify step 1.99 -> 1.77, short decode
  95.7 -> 83.6 tok/s), while the UD-Q4_K_XL package (loom-fun @c69b59dc) keeps its greedy acceptance at T = 1. Its accept rule is
  the same exact match. The difference is the sampler: the target draws by an exponential race keyed by (seed, position, token
  id), and the drafter races its candidates at 0.55 T with bit-identical noise (order-invariant Gumbel-max coupling; credits
  there: gufo-org/gufo#1340; Daliri, Musco, Suresh, arXiv:2408.07978; Rowan, Phan, Khisti, arXiv:2506.05632). The
  inverse-CDF coupling (`draft.mtp.couple` alone) is order-sensitive and loses: sampled acceptance 0.524 at alpha 0.55 vs
  0.557 with greedy proposals (Q4_K_M card, sampled short decode, thinking on).
- `draft.mtp.couple` 0.55 with `draft.mtp.couple_mode` gumbel (the UD-Q4_K_XL package's design, sawansri) on the Q4_K_M card: sampled short
  decode 84.2 -> 94.1 tok/s (+11.7 %, acceptance .385 -> .493), sampled decode_2k 85.5 -> 90.2 (+5.5 %), sampled 4 streams
  tie, greedy unchanged (identical acceptance). alpha 0.8: 91.3 / 89.8 (paired prompts, ABBA sessions).
  On the UD-Q6_K_XL card: sampled short decode 68.8 -> 73.7 (+7.2 %, acceptance .413 -> .484), sampled decode_2k 69.0 -> 72.2
  (+4.6 %), sampled 4 streams 155.5 -> 153.4 (inside its band), greedy unchanged. Full gates on the Q4_K_M build pass on Strix
  Halo, the sampling gate's first-token total variation included (0.068, penalized 0.017; bound 0.234).
- The target's sampled tokens for a given seed change and their distribution does not: the race samples the softmax of the
  same kept set (top-k, top-p, min_p, after the penalties). tests/test_mtp_gumbel.py checks the numpy reference
  (gen_mtp_couple.race_reference) against that softmax and against make_kernel_tests' sampler; the GPU kernel is tied to the
  reference by the kernel tests' token match (head_sampled, penalties, mtp_couple), and the full sampling gate checks the
  served distribution. The uniform takes 23 hash bits so that u < 1 in f32 (24 bits round the top value to u = 1, an
  infinite score).
- The drafter's race keeps top-k and top-p but not min_p: with min_p set, acceptance can be lower; the output is unchanged.

## Offline link check (SDK 0.3.0)

- `fleet/link_check.py` with hrx-loom 0.3.0's `loom-link` fails on every package of this family built from the generator
  (Q4_K_M, UD-Q4_K_XL, UD-Q6_K_XL, UD-Q8_K_XL): the joint link of the chat program set with every public function as a root
  stops in `remap_payload.c` with `OUT_OF_RANGE; cannot store target value %74046..%103382 in a 16-bit SSA encoding reference`.
  The failure does not depend on the opt-in decode choices: it is the same with every choice off.
- The same packages load and serve on DevLab with the same SDK, so the check's verdict for this family says nothing about the
  runtime link. A change to these programs is proven by a DevLab smoke, not by the offline link check.

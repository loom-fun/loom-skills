# Family: qwen4exp

## Contents

- Family facts (this top part): generator, layers, glue
- Optimization lane (Strix Halo, DevLab, Dec 2026): kept levers, round 3, stop reasons, open gaps, DevLab and baseline notes

GGUF arch values: qwen4exp (Qwen3.8-Flash-Next). Built by the starter's family generator `starter/qwen4exp/gen_qwen4exp.py`
(build.py and port.sh route the arch there): template programs owned in loom-skills (translated from the SDK-0.3-qualified
hrx-loom-library package, `SOURCE.json`), checkpoint-derived `config.loom` (PLE hash constants), `model.json`, memory
figures and the `loom-setup/sdk.json` pin. Port: `port.sh unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf W`
(split GGUFs are never auto-picked; the Q8_0 MTP head and `mmproj-BF16.gguf` are fetched from the repo root).

Math (llama.cpp `src/models/qwen4exp.cpp`; traps a reimplementation gets wrong):
- 48 layers: layer l is full attention when (l+1) % 4 == 0 (12 layers, QSA), else gated delta-net (36). GDN value head h
  reads key head h % 16 (tiled, not grouped); the GDN output gate is sigmoid (Qwen3.5: SiLU); attention is Qwen3.5's
  gated attention (q|gate interleaved per head, sigmoid gate), q/k RMSNorm, partial IMRoPE 64 of 256 dims, sections [11, 11, 10].
- Hyper-connections: the residual is 4 streams x 2560. Before every sublayer and the head, a mixer: per-stream RMSNorm with
  a 10240 gamma, `lo = silu(down(xn) / 4)` (Q8_0 10240 -> 320), `gate = up(lo)` (320 -> 10240), block input =
  mean over streams of `xn * sigmoid(gate)`, `inject = inject_w . xn / 4` (F32 10240 -> 4). After the sublayer every stream
  adds `2 * sigmoid(inject_s) * out`. No output norm: the head mixer is it. 97 mixers per token (~0.68 GB/token at Q8_0).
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

## Optimization lane (Strix Halo, DevLab, Dec 2026)

Each lever ends with a stop reason. Everything kept is bit-identical: the greedy text matched the base on every A/B. The kept levers are template defaults with config switches (`program/config.loom`; `0` restores the base kernels).

Kept (combined vs the generator base: AR decode +3.8 %, MTP decode +3.7 %, pp1k +2.6 %, pp2k +7.3 %, plus the decode-HC and prefill-HC-scaled steps):

- BF16 router and GDN alpha/beta, packed in place at load. Every value is BF16-exact in the GGUF, and the build checks that. MTP decode +1.3 %.
- Prefill HC down GEMM over full K with 64x320 tiles for passes above 2048 rows (`hc_down_schedule` 0). The input is read once instead of 5x. pp2k +4.2 %.
- Two-stage sampler (243 chunk extrema, then the selection tail). AR decode +1.8 %.
- Lane-resident routed-expert prefill kernels (`expert_prefill` 2). Prefill and decode use 128-row records, the only matrix schedule. Effect is small (down Q5_1 -6 %).
- Decode HC bandwidth: pipelined down/inject, wide up/mix, ten-wave combine, 1 MiB MALL prefetch of the down weight (`hc_decode_*`, `hc_prefetch_bytes`). AR +1.5 %.
- Prefill HC scaled route: the combine publishes an F32 inverse RMS and the matrix GEMMs rebuild the normalized operand (`hc_prefill_scaled` 1). pp2k +1.4 %, pp1k +0.9 %.
- Draft depth 3. Depth 5 ties; 7 and 15 are slower.

Round 2 kept (bit-identical, greedy text identical; same-prompt A/Bs on clean hosts; combined vs main e89c55a5 in one job: AR +3.0 %, MTP +1.2 %, prefill flat; the per-lever gains below overlap and do not add):

- Shared expert beside routing (`ffn_shared_overlap` 1): the shared expert's gate/up runs beside the router projection and its down beside the top-10 selection. AR +1.1-1.8 %, MTP +0.8 %.
- One-row AR recordings (`single_row_stage` 1): one-token packets run a one-row target suffix and layer-zero prefix, dropping ~236 zero-workgroup launches per token. AR +2.0 %.
- Fused GDN decode (`gdn_decode_rows` 4, `kernel/gdn_decode.loom`): convolution, alpha/beta, recurrence and gated norm in one launch per GDN layer for packets of at most 4 rows. AR +1.9 %, MTP +1.1 %.

### Round 3 (Strix Halo, Dec 4-5 2026)

The levers are `when: {devices: ["strix-halo"]}` rules in the model's scope.json, so the R9700 set is
unchanged. Several levers port sawansri's UD-XL qwen4 card (credit: Sawan Srivastava). Combined vs main on DevLab 85 W in one job:
pp1k 2112 -> 2479, pp2k 2294 -> 2700, pp8k 2494 -> 2940, pp32k 2172 -> 2665, MTP decode 71.3 -> 77.9, decode at 32k 64.1 -> 71.6,
4 streams 143.6 -> 183.2 tok/s (the last levers add about +4 % decode locally). Every kept lever passed its kernel A/B bit-exact
with a failing negative control:

- Weight-stationary routed-expert prefill over 128-route records (`moe.prefill.ws128`; fence and column groups `MOE_WS_FENCE`,
  `MOE_WS_NG`). Expert prefill was the largest bucket gap vs the UD-XL card.
- GEMM epilogues: q/gate split in the qkv GEMM (`prefill.fuse.qg_split`), token-tiled GDN conv + SiLU + q/k norm
  (`prefill.gdn.conv_qkn`), and the conv in the 256-row qkv GEMM epilogue (`prefill.gdn.qz_conv`; UD-XL port).
- HC prefill mixer rebuilds the normalized rows inside its GEMMs (`prefill.hc.rebuild`; UD-XL port): no normalized-row store,
  no row_scale pass.
- Prefill router + top-k concurrent with the shared expert, and with it the ws128 records and routed GEMMs
  (`moe.route.prefill_overlap` 2; UD-XL routing overlap).
- Decode expert dedup for the int8 expert matvecs (`moe.decode.dedup*`): one weight read per distinct expert across the packet's rows;
  the half-wave down split wins for Q6_K only (dn_q6 118 -> 103 us, dn_q4 65 -> 69).
- Drafted-decode GDN fold: verify records fold factors, one fold + one history launch replace capture/restore/replay
  (`decode.spec.gdn_fold`); at 4 streams the fold rides the next verification's recurrence (`decode.spec.gdn_fold_defer`).
- GDN recurrence on 512 one-wave column groups (`hybrid.gdn.row_lanes` 8, `hybrid.gdn.cols` 2; the derived 8x4 left half the CUs
  idle), q/k inverse norms inside the short-span recurrence (`decode.gdn.rec_qk`), projection matvecs store q/k/v and gate halves
  directly (`decode.gdn.qz_store`), alpha/beta concurrent with the qkvz matvec (`decode.gdn.ab_concurrent`). Together +2.5 % decode,
  +5.8 % at 32k.
- QSA decode: score_chunk grid from the live count (`qsa.decode.chunk_listed`; the 1M-capacity grid launched 16k empty workgroups per
  layer), 8x unrolled index GEMV (`qsa.decode.gemv_unroll`), gfx11 split selection and 64-wide indexer projections
  (`qsa.select.split`, `qsa.proj.tile64`). Decode at 32k +12 % with the GDN levers above.
- 4 streams: drafting stays on through the occupancy gate at reduced depth (`draft.gate.occ_depth` 1) and the 8/16-token int8
  verify matvecs launch fuller grids (`decode.mv.many_wg` 256). c4 147 -> 172 alone.
- MTP sidecar Q8_0 with native Q6_K proposal rows (fleet manifest). Plain Q4_K_M main weights.

Round 3 stopped or open (numerics-moving kernels are judged by the dev gates, not by greedy text; see the optimize skill):

- Dense prefill GEMMs run at 65-70 % of the WMMA rate: stop (priced < 1 % per GEMM).
- Fused one-launch decode HC mixer (`HC_DECODE_FUSED`, -22 % per mixer), packed tile attention, alpha/beta WMMA: opt-in, under
  root-cause debugging and dev gates; they ship in a later card update if they pass.

Stopped:

| Lever | Stop reason |
|---|---|
| Combine fused into decode down/inject (2 launches per mixer) | AR flat, MTP -0.7 %. Launch count is not the bound. |
| Wider int8 / BF16 hi-lo prefill HC down routes | pp1k +0 %, MTP decode -2.9 %. The shared kernel's LDS/VGPR growth costs decode. |
| `hc_up_raster` 1 | Worse than raster 0 (pp2k 1507-1536 vs 1568). |
| Decode expert GEMV more loads in flight, 4 rows/wave down | Within noise (+0.6/+0.7 %). The gate/up 16-to-12-wave occupancy drop cost -1.5 % with everything combined. |
| Dense prefill 128x256 panels + z fused into GDN projection | Priced < 1 % (dense GEMMs at 74-80 % of the WMMA rate); measured -1 % / +0.2 %. |
| Expert prefill design 3 (K128 windows, double-buffered down) | Ties design 2 (0.218 vs 0.219 ms/token). |
| Expert prefill design 4 (two weight windows in flight, cross-tile prefetch) | Hangs on the GPU (kernel tests time out at 900 s; serving stalls). |
| MALL prefetch beside latency-bound decode launches (`decode_prefetch`), routed-expert head prefetch (`route_prefetch`) | Net loss: together -1.8 % AR vs the overlap alone. Kept opt-in (default 0). |
| Shared expert as an 11th routed slot (`single_row_shared_slot`) | Removes two launches but serializes the shared expert that the overlap hides. Kept opt-in (default 0). |
| Prefill HC down split 64x160 / tall 128x320 tiles (`hc_prefill_down`) | pp2k flat (1586/1584 vs 1591) and the tile kernel tests failed. LDS occupancy is not the bound. Not merged. |
| Expert prefill streamed items (designs 5/6: static-stride, claim counter) | Design 5 within noise (expert_matrix 0.222 vs 0.230 ms/token, pp2k flat). Design 6 changed the text. The design 4 hang was an out-of-bounds record read past the item count. Not merged. |
| MTP proposal gate (withhold low-confidence rows), depth 5/7 with the gate | Gate 3: -5 % (depth 3), -8 % (depth 5). The withheld row costs more accepted tokens than its verify row costs. Gate 1 ties. Not merged. |
| Direct (uncached) parameter I/O | Refused: PLE rows are 90 B and HAL file transfers need 512-byte alignment. Lever stays open: align the PLE rows in the package. |

Open gaps vs gufo (pp2048 split, ms/token): experts 0.287 vs 0.189. A pp2k pass touches all 512 experts on every layer, 77 GB of weights, which floors it at 0.152 ms/token at 230 GB/s; we stream at about 160 GB/s, gufo at about 199. HC is 0.104 vs 0.065 (the down GEMM runs 1 workgroup per CU, LDS-bound). AR decode is 31.4 vs about 32 (28.9 before round 2): dense projections, experts, head and GDN run at 186-233 GB/s; the HC mixers and launch gaps make up the rest.

DevLab measurement: on some Strix hosts the drafted and AR perf sessions stall (6-25 tok/s), and the published 0.2.0 card stalls the same way. Those stalls coincide with loadavg 13-20 and IO pressure 55-80 while the NVMe sits idle. A same-prompt check (`ab_decode.py`) or another host resolves it. `--parameter_mode=direct` is refused: PLE rows are 90 B and HAL file transfers need 512/512/512 alignment.

llama.cpp baseline memory: llama.cpp (b1371 ROCm, b12211 Vulkan) loads with load mode "none" by default on Strix Halo, so the 27.5 GB PLE table becomes a CPU buffer in RAM (anon RSS ~27 GB; MemAvailable fell to 5-8 GiB on a 128 GB machine). `--no-repack` does not change that. `-lm mmap` keeps the table file-backed and reads rows on demand, as Loom and Gufo do: anon RSS 0.3 GB, but 1.3-2 GB of NVMe reads per 300-token request and drafted decode 25-30 % slower (ROCm 30.6-33.6 to 23.8, Vulkan 35.6 to 27.1). Cards use llama.cpp's defaults for the margin and may show `-lm mmap` as a separate memory-matched column.

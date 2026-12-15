# Device family rdna4: decode and drafted verify (R9700, Qwen3.8-27B)

What bounds a drafted step on the R9700 and what was tried (`devlab-kbench` suite `mv_q38` and `devlab-perf`, runner r9700).

- **The int8 matvecs are at the bandwidth ceiling.** Kernels exactly as the model builds them, weights beyond the 64 MB MALL (launches cycle over distinct tensors),
  per launch: gate+up q4_k swiglu 5120 -> 17408 (100 MB) 0.160 ms 1 token, 0.162 ms 4 tokens (620 GB/s); down 17408 -> 5120 (50 MB) 0.080 / 0.082 ms;
  qkv 5120 -> 10240 0.048 / 0.049; q6_k / q8_0 6144 -> 5120 0.049-0.056 ms. The 4-token variants cost 1-2 % over the 1-token ones: the ~4 ms by which the
  4-row step (34.1 ms) exceeds the 1-row step (30.1 ms) is gdn 0.8, head 0.3 and attention 0.3 ms plus small kernels, not the weight stream.
- **Decoding U rows per loop iteration (U x the weight loads in flight per wave) is flat or worse.** U = 2/4 with 1-8 rows per workgroup on every shape above:
  -0.5 .. +4 % in kbench (the loads of one row already saturate the memory system), and in the model (all t4 / t1 int8 matvecs, U = 4 / 2) decode 65.6 -> 62.8
  (-4.3 %). The ISA shows the loads batched (6 loads in flight for 2 rows), 64-68 VGPRs, no occupancy limit.
- **GDN capture / restore of a drafted step.** Doubling the idempotent launches in `llm_verify` (48 launches each, MTP depth 3, 40 ms step):
  capture +0.45 ms, restore +0.54 ms (~10 us per launch: a scalar copy loop of ~41 dependent iterations on one workgroup per token), conv +0.32 ms
  and qk_norm +0.28 ms (96 launches each, ~3 us), head +2.1 ms (1.04 GB Q6_K at the bandwidth). Skipping the whole replay (timing only, state wrong)
  saves about 1.3 ms: the ceiling of any replay fusion. `decode.spec.gdn_copy_split` (8 workgroups per token, gfx12 twin) takes ~0.8 ms: decode +2.0 %.
- Not built: restore-free replay (the replay kernels reading the capture slots), fusing conv / conv_commit / qk_norm into the recurrence (~240 launches,
  ceiling ~1 ms = +2.5 % decode), delayed commit into the next step's front kernels (ninfer / Lucebox): each needs rewriting the GDN kernels to one bit-exact order
  and lifts only drafted decode.
- Few-kernel / persistent verify step (MXFP4 27B, R9700; kbench `pstep_r9700`): a software grid barrier (device-scope
  atomics + `buffer.fence scope(device)` release/acquire, correct only with both fences) costs 1.3-1.9 us per phase, a back-to-back launch 0.6-0.7 us:
  persistence buys nothing by itself. Persistent int8 matvecs tie at best (G=1024 workgroups); consumer prologues (rmsnorm / silu + q8 in the matvec)
  lose 28-250 % because every workgroup re-reads the activation. Producer-in-epilogue (`decode.verify.fuse=swq`: gate + up of 32 rows per workgroup,
  silu + q8 codes in the epilogue) is bit-exact and -4 % in kbench but ties end to end (157 us vs 2 x 79). Producers are 1.5 ms of a 35.7 ms step:
  in the verify-step design measured here (MXFP4 27B, R9700), removing launches was not the decode lever; the GDN state traffic
  (capture/restore + replay ~2.2 ms) and the proposals (3.3 ms) were. A fusion that removes a DRAM round trip (the state, not the launch) is
  the kind that can still pay (`facet/hybrid-gdn/decode.md`, fold).
- Output head of 17-256 span epochs (Qwen3.5-9B Q4_K_M, lm_head Q6_K 248320x4096, R9700; `decode.head.gemm_from`): the int8
  `g_head_mv_t16_q8` is issue-bound, not bandwidth-bound (3167 instructions, 206 VGPRs, ~700 VALU per row per 16 tokens, ~300 of it the Q6_K decode), so a
  64-span epoch paid 4 weight passes (~8.2 ms). Running the existing f16 WMMA trunk GEMM (`g_gemm_q6_k_store*`) over a gathered f16 hidden block plus a
  chunk argmax (`g_head_part`, feeds `g_head_select`) reads the head once; spans below the threshold keep int8. One job (rows 64,
  tok/s base -> `HEAD_GEMM_FROM=17`): undrafted c64 1663 -> 1995, c32 1184 -> 1283, c16/c8/c4 unchanged (16 spans stay int8); drafted (depth 3, verify
  spans to 256) c64 1018 -> 1576, c32 919 -> 1329, c16 783 -> 1029; 1-stream 147.4 -> 147.8 (undrafted 102.5 -> 102.4). The head is then 0.4 % of device busy time.
  Lowering the threshold to 9 spans ties (c16 undrafted 935 vs 919, c8 flat). Tokens are not bit-equal to the int8 head (f16 activations); the 64-stream
  consistency gate passes with the usual near-tie divergence. `Q6K_SWAR=1` (bit-exact) adds +5 % undrafted c16 / +7 % drafted c4 (970 vs 919, 431 vs 402).

- Small-M k-quant GEMM (Qwen3.5-9B Q4_K_M, R9700, verify and catch-up epochs of 17-64 tokens padded to 64 rows; kbench `gemm_smallm`): the 64-row
  kernel stages dequantized weights through LDS and runs VALU dequantization and WMMA balanced at about 70 TFLOP/s, not DRAM-bound. The direct-weight
  kernel (`decode.gemm.dw`: a wave dequantizes weights straight into WMMA fragments, K split across waves, a workgroup runs only the 16-row tiles up to
  its last live row) cuts the store-mode GEMMs 28-48 % at 16 live rows and 15-39 % at 32 against the 64-row kernel, ties at 48-64 live rows on
  12288x4096 and loses 12-30 % on 4096x8192 and the 4096x4096 shapes; swiglu (gate + up) loses 40-150 % at every row count. It is routed for epochs
  below 33 tokens on the store modes only (`decode.gemm.dw_modes`). End to end (64 rows served, drafted depth 3 and undrafted): 32 undrafted streams
  +11 % (1308 vs 1180 tok/s), every other row within noise. A GEMM from 9 or 16 tokens (`draft.verify.mm_from`), with or without dw, loses 22 % at
  16 undrafted and 19 % at 4 drafted streams against the int8 t16 matvec. Software-pipelined loads (`decode.gemm.s64_pf`) are 1-3 % on
  q4_k/q5_k and about 10 % on q6_k kernels in kbench and within noise end to end; a 32-column tile (`decode.gemm.s64_tn=32`) is 1-14 % slower.
 In the combination with the head GEMM, bf16 GDN state and the occupancy gate (one job against the base, ABBA, three rounds at 32 streams, not bimodal there) `GEMM_DW=1 GEMM_DW_MODES=store GEMM_S64_PF=1` lost: 1 stream 160.7 -> 151.7, 4 streams 446 -> 431, 8: 667 -> 671, 16: 1046 -> 1046, 32: 1435 -> 1413 (18 runs each, 1408-1415 against 1433-1440), 64: 2402 -> 2441; consistency 33/64 and dev gates PASS. Opt-in only; the model node does not set it.
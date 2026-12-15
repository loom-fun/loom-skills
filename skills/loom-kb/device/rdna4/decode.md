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
- 64-row k-quant WMMA GEMMs at 17-64 live tokens (`g_gemm_q4_k_swiglu_rdna4`, `g_gemm_q4_k/q5_k/q6_k_store_rdna4`; `decode.gemm.s64_g/u/db/rg`, generator `gemm_s64`;
  Qwen3.5-9B Q4_K_M, R9700): ~15.9 ms per 64-token step against a ~7 ms weight floor. At 64 live rows the kernel is WMMA/issue bound (weight stream ~46 us +
  non-overlapped MMA ~34 us of ~100 us for a 12288x4096 q4_k; WMMA and VALU on one SIMD add); at <=32 live rows it is near the dequant/weight floor. Levers
  (kbench `gemm_smallm`, weights cycled beyond the MALL): one quantization group per thread (G=2) + two staging steps per iteration with carried loads (U=2)
  -5..-15 % at 64 live rows; skipping the MMAs of a wave whose 16 rows are all dead (RG; padded epochs have scale-0 rows) -23..-40 % at <=32 live rows;
  double-buffered LDS (DB) and load prefetch alone < 5 %. All bit-identical. End to end (one job, rows 64, drafted): c32 1422 -> 1503 (+5.7 %), c64
  2376 -> 2413 (+1.6 %), other rows and prefill within noise: the kernel gain converts at about a quarter at c32.
  Profile of the same build (device busy c32 8928 -> 8478 ms, -5 %): avg us per dispatch base -> G2 at c32 swiglu 182.7 -> 175.8, q4_k store
  64.5 -> 53.8, q6_k store 184.2 -> 164.9, q5_k store 56.4 -> 54.9; at c64 swiglu 186.7 -> 175.1, q4_k store 57.5 -> 52.8, q6_k 180.5 -> 182.5: the real epochs
  mix live-row counts, so the swiglu (26 % of busy) gains only 4-6 %. `gemm_s64` sits beside `gemm`
  because the vision encoder's `gemm_edge` patches `gemm`'s text.
- Hoisting the superblock position out of the 64-row k-quant GEMM's K loop (`decode.gemm.s64_hoist`, needs s64_g 2 with s64_u 2: one 256-value superblock per iteration):
  the compiler already turns the nibbles into f16 with one `v_perm_b32` (0x6400 magic) + `v_pk_add_f16` per two values and the scale/min into one `v_pk_fma_f16`
  (about 2 VALU instructions per weight, nothing left for SWAR), but it recomputes `k % 256`, the group, half, nibble shift and word every iteration
  from k. Taking them from the thread's column (loop invariant) cuts VALU per iteration 302 -> 258 (q4_k store), 472 -> 319 (q6_k store) and the kernel
  2-14 % (q6_k most); bit-identical. End to end +1.8-1.9 % at c32/c64. A K loop of two iterations per trip (`decode.gemm.s64_ur`) removes the 56 register copies of
  the carried loads (VALU 302 -> 256) but is slower at 16-32 live rows: not set.

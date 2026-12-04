# Model: openbmb-MiniCPM-V-4.7-1B-F16-loom

MiniCPM-V 4.7 1B in F16 (qwen35 hybrid, 24 layers: 18 gated delta-net + 6 full attention, hidden 1024, head_dim 256, 8 / 2 heads,
untied F16 head of 248094 rows = 0.51 GB of the 1.5 GB a decode step reads; vision tower). Text-model settings on Strix Halo
(`scope.json`, each rule with its DevLab runs):

- **Prefill chunk 4096** (`exec.prefill_capacity`, strix-halo; fleet `build.prefill`) with `memory.workspace_scratch_x` 2: at
  1024 rows the small GEMMs (k/v 16 workgroups, o/down/ssm_out 32) under-fill 40 CUs; 4096 gave +31..45 %. build.py's one-copy
  scratch estimate left native-context admission short at 4096 (x2 passes). 8192 is refused at native-context admission at any
  budget tried (15, 17 GB).
- **F16 GEMM weights staged natively** (`prefill.gemm.f16_native`): the F16 helper path (64-row tile kernel, 32-value f32 round trip)
  becomes the 128/256-row kernels; plus the q38pf fusions, all of which needed F16-weight forms of their rewrites
  (`gdn_o16`, `f16o_fuse` on the `scf.if %gemm`-only row scale).
- **Chunked GDN prefill in group mode** (`hybrid.gdn.chunk11_group` with chunk11 / fuse / gate / CN16 / kbo / skip_long): the model has
  both GDN recurrence forms; group mode lets the fused 16-token-chunk kernel replace conv + norms + recurrence + gate on 64+-token spans.
- **Wave-row head** (`decode.head.wave_rows` 8, `_u` 2): 8 waves per 128-row chunk read the head at 230 GB/s (was 188).
- **Decode attention 8 keys per block** (`decode.attn.unroll`): decode_32k +3.4 %.

Measured and rejected: 16-key flash2s tiles at head_dim 256 (tie), 32 keys per decode block (-7 %), two softmax chains (tie),
1-token matvec workgroup target 2048 (-8 % decode) or 8192 (same program).

Where the time goes after these (DevLab profiles, run 47282714513): decode 7.49 ms/token device time = 4.57 matvecs (~220 GB/s,
1.0 GB) + 2.21 head + 0.71 small kernels; pf8k 0.070 ms/token at the 4096 chunk = 0.038 GEMMs (~26 TFLOP/s) + 0.011 GDN chunk +
0.009 flash attention + 0.006 producers (the FFN activation's row scale was 0.003 before `m256_f16o` applied).

With all of the above, full port on DevLab Strix Halo 85 W (run 47290837683; llama.cpp b1397 in the same job): decode 138.1 (97.6),
decode_2k 134.1 (94.1), decode_32k 105.3 (85.7), prefill 1k/2k/8k/16k/32k 11699/12092/13301/11321/9249 (7586/8057/8158/5969/4533),
4 streams 473.9 (256.6) tok/s; gates PASS (golden 24 prompts max gap 0.088, consistency, agent, sampling, context admission).
Port baseline before (run 47276112459): decode 127.8, prefill 1k/32k 7529/6635, 4 streams 439.

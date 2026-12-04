# Model: openbmb-MiniCPM-V-4.7-1B-F16-loom

MiniCPM-V 4.7 1B in F16 (qwen35 hybrid, 24 layers: 18 gated delta-net + 6 full attention, hidden 1024, head_dim 256, 8 / 2 heads,
untied F16 head of 248094 rows = 0.51 GB of the 1.5 GB a decode step reads; vision tower). Text-model settings on Strix Halo
(`scope.json`, each rule with its DevLab runs):

- **Prefill chunk 2048** (`exec.prefill_capacity`, strix-halo; fleet `build.prefill`): at 1024 rows the small GEMMs (k/v 16 workgroups,
  o/down/ssm_out 32) under-fill 40 CUs; 2048 gave +22..46 %. 4096 (another +8..17 % from 2k up) fails context admission at the
  memory_bytes build.py prints and 8192 fails at load: its workspace estimate (program scratch + 3 GiB) runs short as the chunk grows.
- **F16 GEMM weights staged natively** (`prefill.gemm.f16_native`): the F16 helper path (64-row tile kernel, 32-value f32 round trip)
  becomes the 128/256-row kernels; plus the q38pf fusions, all of which needed F16-weight forms of their rewrites
  (`gdn_o16`, `f16o_fuse` on the `scf.if %gemm`-only row scale).
- **Chunked GDN prefill in group mode** (`hybrid.gdn.chunk11_group` with chunk11 / fuse / gate / CN16 / kbo / skip_long): the model has
  both GDN recurrence forms; group mode lets the fused 16-token-chunk kernel replace conv + norms + recurrence + gate on 64+-token spans.
- **Wave-row head** (`decode.head.wave_rows` 8, `_u` 2): 8 waves per 128-row chunk read the head at 230 GB/s (was 188).
- **Decode attention 8 keys per block** (`decode.attn.unroll`): decode_32k +3.4 %.
- **Decode lane** (one rule, run 47303967263: decode +3.7 %, decode_2k +0.9 %, decode_32k +6.2 %, c4 +1.5 %):
  - K/V-once split body at head_dim 256 without drafting (`decode.attn.kv_once.d256_nodraft`, 4 keys per block): before it only
    drafting packages got that body, which is why `decode.attn.kv_once.block_keys` / `from_keys` changed nothing here.
  - Row-concatenated matvecs (`decode.mv.cat`): GDN qkv|z|alpha|beta and attention q|k|v in one launch each; the 16-row alpha / beta
    grids stop being latency-bound.
  - GDN decode fusion (`decode.gdn.fuse`): q / k norms inside the recurrence, one-token conv history written by the conv.
  - Decode-only rope q|gate (`decode.attn.rope_qg`): combines with `prefill.fuse.qg_split`, which `prefill.attn.rope_qg` does not.
  - Combine unrolled 4 splits per iteration (`decode.attn.combine_unroll`): 64 serial split loads per head halved in time.

Measured and rejected: 16-key flash2s tiles at head_dim 256 (tie), 32 keys per decode block (-7 %), two softmax chains (tie),
1-token matvec workgroup target 2048 (-8 % decode) or 8192 (same program); next-block KV offset / row prefetch with the 4-key K/V-once
body (-3.7 % decode_32k), a 128-split cap (-1.5 %), the K/V-once body from 512..2048 keys (tie).

Decode stop reasons (profiles of runs 47303967263, 47307563537): the matvecs and head read 1.50 GB per token at ~224 GB/s (the
~228 GB/s measured ceiling), the GDN recurrence moves its 36 MB f32 state at ~226 GB/s, and decode_32k's split attention reads the
403 MB KV at ~217 GB/s (310 us/launch); what remains is ~0.5 ms/token of 2-9 us norm / conv / rope / combine kernels.

Where the time goes after these (DevLab profiles, run 47282714513): decode 7.49 ms/token device time = 4.57 matvecs (~220 GB/s,
1.0 GB) + 2.21 head + 0.71 small kernels; pf8k 0.070 ms/token at the 4096 chunk = 0.038 GEMMs (~26 TFLOP/s) + 0.011 GDN chunk +
0.009 flash attention + 0.006 producers (the FFN activation's row scale was 0.003 before `m256_f16o` applied).

With all of the above, full port on DevLab Strix Halo 85 W (run 47290837683; llama.cpp b1397 in the same job): decode 138.1 (97.6),
decode_2k 134.1 (94.1), decode_32k 105.3 (85.7), prefill 1k/2k/8k/16k/32k 11699/12092/13301/11321/9249 (7586/8057/8158/5969/4533),
4 streams 473.9 (256.6) tok/s; gates PASS (golden 24 prompts max gap 0.088, consistency, agent, sampling, context admission).
Port baseline before (run 47276112459): decode 127.8, prefill 1k/32k 7529/6635, 4 streams 439.

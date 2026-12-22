# Facet: drafted: decode

## Drafter bytes per step: load-time preparation (single-stream DFlash)

- **Count the drafting step's bytes beyond the trunk**: the drafter's weights and a second full head pass for the
  proposals (Bolt-E4B: 0.71 GB head of ~4.4 GB per step). Doubling the head launches attributes them exactly
  (+2.5-2.7 ms each); doubling small drafter matvecs measures nothing (they re-read from the 32 MB cache).
- **Weight policies convert at load, the card keeps the published files** (`starter/draft/prep_weights.py`): a BF16
  drafter becomes Q8_0 (int8-activation matvecs, half the bytes) and the proposals read a Q4_0 copy of the head
  (verification keeps the exact head, so outputs cannot change). Bolt-E4B depth 3 on DevLab: 82.6 -> 89.5 (Q8_0
  drafter) -> 98.0 tok/s (Q4_0 proposal head), +23 % over llama.cpp b1368's own drafting (79.9).
- A multi-model loom-serve is fine for A/B ratios but not absolute numbers (~2.5 ms more per step than served alone).

## Did not help (drafted multi-token matvecs)

- **Cheaper 16-token int8 matvecs** (Muse-Glimmer Q5_K gate/up 6656 x 19968 at 1144 us, down 19968 x 6656 at
  588 us), each tried and measured:
  - Fewer rows per workgroup (R 4 / 8): 1352 / 642 us.
  - The 8-token kernel over 16 tokens: two token-group workgroups share no weight reads (1307 / 649 us).
  - A workgroup of two 8-token halves over the same weight groups: 120 VGPRs and 12 waves, but 1302 us.
  - Two rows per iteration, so both rows' loads issue first: 8-token down 579 -> 459 us in isolation, but
    4-stream epochs +4 ms and 2-stream epochs flat.

- **More on the 16-token int8 matvec** (Muse-Glimmer, interleaved `loom-benchmark --compare`):
  - Software prefetch: row r+1's weight loads issued before row r's dot products (codes split into load and
    decode functions, carried in the row loop). VGPRs 203 -> 240 (7 -> 6 waves). Gate/up 1105 -> 1142 us, down
    577 -> 598 us, q 117 -> 114 us: no gain (Muse-Glimmer 30B Q5_K).
  - 64 rows per workgroup: q 6656 x 4096 +20 %, o 4096 x 6656 +9 % (down does not fit: 80 KB of LDS).
  - Fewer rows for the small K/V projections (6656 x 256): R 8 is 18.0 vs 22.2 us, ~0.4 ms per epoch. Not
    adopted.

- **Hoisting the int8 matvec's per-token F32 scaling out of the row loop.** The ~150 F32 instructions per row are
  (sitofp, x scale, minimum x code sum, subtract, x activation scale) per token and weight. Every product mixes a
  per-row with a per-token factor, so nothing is shared across rows without reassociating (which changes rounding
  in every int8 kernel, the 1-token decode included).

## A drafted step past 1K context: the attention grows, the weights do not (Muse-Glimmer 1.5, DFlash-2, 2 KV heads)

- **Profile the drafted step at 2K, not only on a short prompt.** At 2.1K context the Strix Halo step was 105 ms against 87.5 at 0.3K: target
  attention 218 us per layer (35 short), partial combine 23 us (5 short), drafter attention 906 us per layer (136 short).
- **A sliding-window drafter's attention in splits** (`draft.dflash.split_window`): the per-token kernel reloads every key for each query head
  and block token. One workgroup per (KV head, split) that scores 8 tokens against each key took 141 us instead of 871 at a full 2048-key
  window. Allocate its partials for matvec epochs only: sized for a 512-span cohort they were 6 GB and the R9700 package did not load.

## No gain in the 8-row drafted step (Muse-Glimmer 1.5 UD-Q4_K_XL, DFlash-2 at depth 7, hrx-loom 0.3.0)

- **RMSNorm and activation quantization in one launch**: 11.0 us against 6.3 + 3.0 on Strix Halo; decode 37.9 -> 37.6 tok/s.
- **Reading the next projection's weights into the last-level cache during the attention** (`command.concurrent`): the projection gained 9 us
  (R9700) and 28 us (Strix Halo), the read cost 24 and 70: decode -1.2 and -1.1 %.
- **Several key splits per attention workgroup**: a tie on both GPUs at ~400 keys (24 us per layer on the R9700, 44 on Strix Halo); the arithmetic
  limits this attention there, not the number of workgroups.
- **Proposal candidates from a low-rank copy of the output head** (basis from the target's hidden states, exact logits for the 512-1024 best rows).
  The pass fell from 3.65 to 0.42 ms at rank 512, but tokens per step fell with it: over 23 prompts -0.5 % at rank 2048, -2.9 % at 1536,
  -4.3 % at 1024. Rank 2048 netted about +2.3 % on Strix Halo and needs a 247 MB file. Offline recall on the target's states (100 % top-1 at
  rank 512) did not predict it: measure on the drafter's states. A basis fitted to those was not tried.

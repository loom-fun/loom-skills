# Model: Muse-Glimmer-1.5-30B-UD-Q4_K_XL-loom

Muse-Glimmer-1.5-30B UD-Q4_K_XL from unsloth/Muse-Glimmer-1.5-30B-GGUF, with the DFlash-2 drafter
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` of the same repo, built by the glimmer kit (call format `atem15`). Text only: the
`muse-glimmer-1.5` projector type has no encoder plan.

Rules (scope.json): `context.kernel_max` 1048576 on Strix Halo; `bench.prompts_2k` 2 on Strix Halo (methodology rule 5).

Not set here: drafting trees, split-K decode attention, the mid-size GEMM and prefill chunk 1536 (branch `land/g15-batch3-strix`) read decode
44.0, decode at 32K context 42.2 and 4 streams 87.1 tok/s on Strix Halo, but break replies under `--memory_bytes` (27 GB, context 40960): on a
server that has already read 12 long prompts, some of 12 replies at 4 streams are empty or garbage. The package without these choices, and the one
with them but without drafting, stay clean; so does this one with fixed memory (`--pool_backing=fixed`, the card's command). Cause open. A package with these choices needs this test before it is published.

Benchmark: decode at 2K context runs prompts 1-2 of `prompt_set.DECODE_2K` on every engine. Prompts 3-4 (critical review, study
notes) make the model copy the pasted document into its reasoning, on Loom and llama.cpp alike: such a sample measures how fast an
engine drafts a copy, and there llama.cpp's longer drafts win. The exception changes who leads the row. Strix Halo, hrx-loom 0.3.0,
DFlash-2 at depth 7 (Loom) and n-max 15 (llama.cpp ROCm b1414), tok/s (medians of 3 sessions):

| prompts | Loom | llama.cpp | run |
|---|---|---|---|
| each of 1 / 2 / 3 / 4 | 35.6 / 35.6 / 74.8 / 74.8 | 31.7 / 34.4 / 120.3 / 114.1 | 50872354812 |
| all four (the default row) | 55.2 | 74.1 (Loom 26 % slower) | 50872354812 |
| 1-2 (this model's row) | 35.6 | 33.1 (Loom 8 % faster) | 50884871495 |

Loom's draft acceptance on prompts 1-4: 0.43 / 0.42 / 0.996 / 1.0.

# Model: Muse-Glimmer-1.5-30B-UD-Q4_K_XL-loom

Muse-Glimmer-1.5-30B UD-Q4_K_XL from unsloth/Muse-Glimmer-1.5-30B-GGUF, with the DFlash-2 drafter
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` of the same repo, built by the glimmer kit (call format `atem15`). Text only: the
`muse-glimmer-1.5` projector type has no encoder plan.

Rules (scope.json): `context.kernel_max` 1048576 on Strix Halo; `bench.prompts_2k` 2 on Strix Halo (methodology rule 5); the
kernel and drafting choices of the published package, each with its measurement.

Prefill chunk on Strix Halo: 1536 tokens in a 573440-position pool, with the 256-row GEMMs in groups of 2 row tiles (`prefill.gemm.m256_order`).
Chunk 1280 is not stable: one package's 8k prefill varied from 468 to 575 tok/s between server starts on two runners (1536 and 2048 stayed
within 2 %); the cause is not known. Chunk 2048 ties 1536 and takes more workspace; 4096 ties 1024. Chunk 2560, which fills all 40 GEMM
workgroup slots in every round, reads 575.5/607.2/624.0/621.8/599.5 against 1536's 576.6/599.1/621.2/618.1/594.8 tok/s
(prefill 1k/2k/8k/16k/32k, DevLab Strix Halo 85 W, one job, ABBA, with the tile-ordered activations) and takes 0.6 GiB more workspace.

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

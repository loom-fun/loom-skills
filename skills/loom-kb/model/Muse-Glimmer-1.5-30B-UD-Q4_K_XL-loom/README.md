# Model: Muse-Glimmer-1.5-30B-UD-Q4_K_XL-loom

Muse-Glimmer-1.5-30B UD-Q4_K_XL from unsloth/Muse-Glimmer-1.5-30B-GGUF, with the DFlash-2 drafter
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` of the same repo, built by the glimmer kit (call format `atem15`). Text only: the
`muse-glimmer-1.5` projector type has no encoder plan.

Rules (scope.json): `context.kernel_max` 1048576 on Strix Halo; `bench.prompts_2k` 2 on every device (methodology rule 5); the
prefill GEMM and fusion choices on rdna3 (+7 % prefill; the narrow k and v projections no longer run as 8-workgroup grids).

Prefill chunk on Strix Halo: 1536 tokens in a 573440-position pool, with the 256-row GEMMs in groups of 2 row tiles (`prefill.gemm.m256_order`).
Chunk 1280 is not stable: one package's 8k prefill varied from 468 to 575 tok/s between server starts on two runners (1536 and 2048 stayed
within 2 %); the cause is not known. Chunk 2048 ties 1536 and takes more workspace; 4096 ties 1024. Chunk 2560, which fills all 40 GEMM
workgroup slots in every round, reads 575.5/607.2/624.0/621.8/599.5 against 1536's 576.6/599.1/621.2/618.1/594.8 tok/s
(prefill 1k/2k/8k/16k/32k, DevLab Strix Halo 85 W, one job, ABBA, with the tile-ordered activations) and takes 0.6 GiB more workspace.

Benchmark: decode at 2K context runs prompts 1-2 of `prompt_set.DECODE_2K` on every engine. Prompts 3-4 (critical review, study
notes) make the model copy the whole prompt, document included, into its reasoning. Loom produces the same copying reply: its golden
and compare gates on 1-2K documents match llama.cpp token for token. Measured on Strix Halo with llama.cpp b1414 and DFlash-2: 239 of
240 drafted tokens accepted and 125-130 tok/s on prompts 3-4, against 33-38 tok/s on prompts 1-2 (`draft-dflash` and
`draft-dflash2` identical). Such a sample measures copying, not decode.

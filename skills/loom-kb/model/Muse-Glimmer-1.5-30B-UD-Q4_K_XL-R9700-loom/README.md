# Model: Muse-Glimmer-1.5-30B-UD-Q4_K_XL-R9700-loom

The Radeon AI PRO R9700 card of Muse-Glimmer-1.5-30B UD-Q4_K_XL, the package recipe of
`model/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-loom`: context 163840, the programs' cap (a full-context request completes at it in the 34 GB pool:
scope.json), DFlash-2 drafter built at `--draft-depth 15` with adaptive depth
(`draft.depth.adaptive_low` 7: 7 drafts per step, 15 while the drafter predicts the text).

Rules (scope.json): `exec.context_capacity` 163840 and `bench.prompts_2k` 2, and the kernel and drafting choices of the published package,
each with its measurement.

Benchmark: decode at 2K context runs prompts 1-2 on every engine; why: `model/Muse-Glimmer-1.5-30B-UD-Q4_K_XL-loom` (Benchmark). The
exception changes who leads the row here too. Radeon AI PRO R9700, hrx-loom 0.3.0, DFlash-2 at depth 7 (Loom) and n-max 15
(llama.cpp ROCm b1414), tok/s (medians of 2-3 sessions; rows with two runs compare two runners):

| prompts | Loom (run) | llama.cpp (run) |
|---|---|---|
| each of 1 / 2 / 3 / 4 | 88.8 / 90.2 / 189.8 / 189.5 (50852929601) | 83.0 / 88.4 / 322.0 / 303.7 (50848071829) |
| all four (the default row) | 139.8 (50852929601) | 196.0 (50848071829; Loom 29 % slower) |
| 1-2 (this model's row) | 90.2 (50909534214) | 86.3 (50909534214; Loom 4.5 % faster) |

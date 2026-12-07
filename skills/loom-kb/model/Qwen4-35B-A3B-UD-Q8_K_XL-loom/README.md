# Model: Qwen4-35B-A3B-UD-Q8_K_XL-loom

Qwen4-35B-A3B UD-Q8_K_XL from unsloth/Qwen4-35B-A3B-GGUF (62.3 GB in two shards: routed experts Q8_0, dense tensors BF16, head Q8_0, n-gram table Q8_0), with the Q8_0 MTP sidecar `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` and the
BF16 projector of the same repo. The main GGUF also embeds the MTP layer (blk.40); build.py binds the sidecar's NextN block in the draft
scope (`draft.block_gguf`), so its formats win and the trunk's names stay the model scope's. Built by the generic generator like the Q4_K_M card (`model/Qwen-Qwen4-35B-A3B-loom`); every speed-up rule
of that card that is exact for any quant lives in `arch/llm/moe/qwen4exp` (keyed `hidden: 2048`).

Strix Halo only (owner decision): `exec.no_preset` on radeon-r9700, so build.py writes no R9700 program set.

Rules (scope.json): `moe.prefill.ws128.formats` on Strix Halo (Q5_K / Q6_K gate-up / Q8_0 routed experts stay on the ws128
weight-stationary prefill); `moe.decode.dedup` on Strix Halo adds the Q8_0 expert formats to the
verify-row expert dedup.

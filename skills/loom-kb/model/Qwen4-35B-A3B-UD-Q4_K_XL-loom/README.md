# Model: Qwen4-35B-A3B-UD-Q4_K_XL-loom

Qwen4-35B-A3B UD-Q4_K_XL from unsloth/Qwen4-35B-A3B-GGUF (36.2 GB in two shards: routed experts Q4_K / Q5_K (gate/up) and Q5_K / Q6_K (down), dense tensors Q8_0, head Q6_K, n-gram table IQ4_NL), with the Q8_0 MTP sidecar `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` and the
BF16 projector of the same repo. The main GGUF also embeds the MTP layer (blk.40); the sidecar's formats win (gen_qwen4exp) and
build.py lists it first. Built by the generic generator like the Q4_K_M card (`model/Qwen-Qwen4-35B-A3B-loom`); every speed-up rule
of that card that is exact for any quant lives in `arch/llm/moe/qwen4exp` (keyed `hidden: 2048`).

Two program sets, as the Q4_K_M card: `program/` (Strix Halo, native 1048576 context) and `program/r9700/` (the Q4_K_M node's R9700 preset with the KV pool halved to 131072 positions: this mix holds 24.7 GB outside the streamed table against Q4_K_M's 21.9 GB).

Rules (scope.json): `moe.prefill.ws128.formats` on Strix Halo (Q5_K / Q6_K gate-up / Q8_0 routed experts stay on the ws128
weight-stationary prefill).

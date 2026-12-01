# Family: qwen4exp

GGUF arch values: qwen4exp (Qwen3.8-Flash-Next). Built by the starter's family generator `starter/qwen4exp/gen_qwen4exp.py`
(build.py and port.sh route the arch there): template programs owned in loom-skills (translated from the SDK-0.3.0-qualified
hrx-loom-library package, `SOURCE.json`), checkpoint-derived `config.loom` (PLE hash constants), `model.json`, memory
figures and an hrx-loom 0.3.0 pin. Port: `port.sh unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf W`
(split GGUFs are never auto-picked; the Q8_0 MTP head and `mmproj-BF16.gguf` are fetched from the repo root).

Math (llama.cpp `src/models/qwen4exp.cpp`; traps a reimplementation gets wrong):
- 48 layers: layer l is full attention when (l+1) % 4 == 0 (12 layers, QSA), else gated delta-net (36). GDN value head h
  reads key head h % 16 (tiled, not grouped); the GDN output gate is sigmoid (Qwen3.5: SiLU); attention is Qwen3.5's
  gated attention (q|gate interleaved per head, sigmoid gate), q/k RMSNorm, partial IMRoPE 64 of 256 dims, sections [11, 11, 10].
- Hyper-connections: the residual is 4 streams x 2560. Before every sublayer and the head, a mixer: per-stream RMSNorm with
  a 10240 gamma, `lo = silu(down(xn) / 4)` (Q8_0 10240 -> 320), `gate = up(lo)` (320 -> 10240), block input =
  mean over streams of `xn * sigmoid(gate)`, `inject = inject_w . xn / 4` (F32 10240 -> 4). After the sublayer every stream
  adds `2 * sigmoid(inject_s) * out`. No output norm: the head mixer is it. 97 mixers per token (~0.68 GB/token at Q8_0).
- PLE (layer 1 only, before its attention mixer): 16 rows x 160 (IQ4_NL) of a 26.8 GiB table, hashed from the token and
  its 2 predecessors (multipliers, xor, mod ~20M primes; an EOS 248044 in the window cuts older context), gated by a
  signed-sqrt sigmoid of key . query per stream, plus a depthwise conv (kernel 4, dilation 3, history 9 x 10240) and SiLU.
  The table stays in the GGUF: rows are read on demand into a bounded cache (resident set 76.9 GiB instead of 104).
- QSA: an indexer (4 heads x 128, BF16) scores 4-cell key blocks (pooled key = RMSNorm of the mean raw key, rotated at the
  block's first position) with sum over heads of ReLU(q . k) / sqrt(128); the top 512 blocks plus the open tail are
  attended: identical to dense attention up to ~2k tokens.
- MoE: 512 experts top-10 (softmax, normalised), shared expert with a sigmoid gate; routed down Q5_1 (Q8_0 on 5 layers),
  gate/up Q4_K (Q5_K on layer 2). MTP: one QSA + MoE block with its own mixers, `eh_proj` per stream on
  [enorm(e); hnorm(h_s)] (hnorm is 10240-wide), its own head mixer.

# Model: unsloth-Qwen3.5-9B-loom

Qwen3.5-9B Q4_K_M (qwen35 hybrid, DFlash drafter, vision). Device settings beyond the family's:

- **gfx1150** (Strix Point) (gfx1150, 32 GB laptop, GTT 15 GiB): served context 40960 (`exec.context_capacity`, `exec.context_cap`; the native 262144
  does not register under the GTT budget on hrx-loom 0.2.0, and above ~41k a full-length request crashes the server or garbles the next answer
  instead of a clean 503). Draft depth 3 and prefill chunk 1024 stay the card's.
  Measurements and provenance: `fleet/devices/gfx1150.json`; device facts: `device/rdna3/gfx1150`.
- **radeon-r9700**: rows 64, max_sessions 64, pending_requests 128 (`exec.rows`, `draft.gate.max_sessions`: the published rows 4 grows by a second
  11.3 GB block and runs out of device memory at 8+ drafted streams; 1-stream decode and a request at the 262144 context are unchanged), and the
  occupancy gate on from 8 streams up to 64 with no catch-up in gated epochs (`draft.gate.occ_min` 8, `draft.gate.slots` 65, `draft.gate.warm_skip`):
  8-64 streams run at the undrafted rates, 4 streams stay drafted; the GDN recurrent state is stored in bf16 (`decode.gdn.state_dtype`, half the state bytes per step: 64 streams 1035 -> 1936 tok/s with the gate, 1 stream 148 -> 157). Numbers: the scope rule's evidence; mechanism: `topic/concurrency`.
  Mechanism: the tuner writes `drafter.occ_min` 0 when ungated drafting wins at 4 streams, which turns the occupancy gate off for 8-64 streams
  (they verify depth + 1 tokens per span, 10-40 % under the undrafted rate); the gate table has 32 slots (`draft.gate.slots`), so 32 and more spans
  were never gated; a gated epoch still ran the drafter catch-up (4-6 % at 8-16 streams). `draft.gate.occ_depth` 1 (2 tokens per span) loses
  at 8-64 streams (the t16 verify head costs 3.2 ms against 1.5 ms for t8; depth 2 has no packing shape here).

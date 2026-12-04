# Model: openbmb-MiniCPM-V-4.7-1B-F16-loom

1B F16 target drafted by the maker's DSpark drafter (topic speculative, "DSpark"). With drafting on, the context gate
(ctx_max 3500) keeps the drafter's full-context attention out of long-context decode; `draft.warm.ctx_skip` also drops
the drafter catch-up stage of every epoch past the gate (measurements: topic spec-tuning, "DSpark on a 1B F16 vision model").

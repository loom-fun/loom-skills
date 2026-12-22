"""The greedy pick of a penalized logits row that a kernel must reproduce exactly (make_kernel_tests.py's penalties case)."""
import collections

import numpy as np


def clear_greedy(row, raw, window, frequency, active, eps=1e-3):
    """The reference's greedy pick on `row` (one row of logits after llama.cpp's penalties, float64; the lowest id among
    equal maxima) when a kernel that penalizes in float32 must pick the same id -> that id, else None (draw other inputs).
    Clear: no other id within `eps` of the maximum; or none of the ids within `eps` penalized (`active` and in `window`:
    their raw logits are exact in both); or every id within `eps` ties the maximum exactly through the same arithmetic
    (the same raw logit in `raw`, all in or all out of the window, and the same count in it when `frequency` is not 0),
    so the kernel's float32 values tie too and its lowest-id rule picks as the reference does."""
    row = np.asarray(row, np.float64)
    top = row.max()
    near = np.nonzero(top - row <= eps)[0]
    pick = int(near[np.argmax(row[near] == top)])   # the lowest id at the maximum
    if len(near) == 1:
        return pick
    counts = collections.Counter(np.asarray(window).tolist()) if active else collections.Counter()
    if not any(counts[int(t)] for t in near):
        return pick
    same = (all(row[t] == top for t in near) and all(raw[t] == raw[pick] for t in near)
            and len({counts[int(t)] > 0 for t in near}) == 1 and (frequency == 0.0 or len({counts[int(t)] for t in near}) == 1))
    return pick if same else None

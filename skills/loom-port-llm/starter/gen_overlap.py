"""Launch schedule of a decode step (program text post-passes, opt-in; every kernel computes what it did).

- decode.overlap_kv (OVERLAP_KV=1): the k + v matvec of a layer runs beside its q + gate matvec in one `command.concurrent` region: they
  read the same quantized rows and write disjoint buffers. The small launch goes first: a queue starts a launch's workgroups only after
  the previous launch's have all started. (The HAL profiler serializes dispatches, so only end-to-end times show the overlap.)"""
import os
import re

import gen_gdn_dq


def _on(name):
    return os.environ.get(name, "0").strip().lower() not in ("", "0", "false", "no", "off")


def overlap_kv(text):
    """Returns (text, regions)."""
    if not _on("OVERLAP_KV"):
        return text, 0
    lines, n = text.split("\n"), 0
    for a, b in reversed(list(gen_gdn_dq._commands(lines))):
        st = gen_gdn_dq._statements(lines, a, b)
        for (s0, e0), (s1, e1) in reversed(list(zip(st, st[1:]))):
            q, kv = "\n".join(lines[s0:e0 + 1]), "\n".join(lines[s1:e1 + 1])
            if e0 + 1 == s1 and "g_mv_" in q and "g_mv_" in kv and re.search(r"%(wq|dq)_\d+, ", q) and re.search(r"%(wk|dk)_\d+, ", kv):
                lines[s0:e1 + 1] = ["  command.concurrent {", "  command.serial {", kv, "  }", "  command.serial {", q, "  }", "  }"]
                n += 1
    return "\n".join(lines), n

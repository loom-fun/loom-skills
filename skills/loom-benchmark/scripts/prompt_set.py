"""perf.py's decode prompt set: the one source for which texts a decode row decoded, read by perf.py, devlab_perf.sh (the baseline
cache key), make_info.py (a session's prompt set; copy_baselines) and evidence_fill.py (stored baseline rows of another set are re-measured).

A perf.py decode prompt is the fixed text of PERF_PROMPT_SET (its nonce "seed p2", " r<K>" for the K-th run on one server), so every
engine, build, session and sampling mode decodes the same texts and drafting acceptance compares like for like (methodology rule 5).
A row logs its set in "prompt_set"; a row without one (before the set existed) decoded a fresh clock-nonce text: "clock".
"""
PERF_PROMPT_SET = "p2"
PERF_2K_PROMPTS = 4   # decode_2k prompts per run: the 2k document after nonces "seed p2", "seed p2 ...1", ... (their median is the row)
# card metrics whose text depends on the set (the short decode prompt of run K > 1 carries "[run K]")
PROMPT_METRICS = ("decode", "decode_2k", "decode_32k", "decode_sampled", "decode_2k_sampled", "decode_32k_sampled")


def row_set(row):
    """The prompt set a perf.py row decoded ("clock" for a row that logged none)."""
    return row.get("prompt_set") or "clock"

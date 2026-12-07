"""perf.py's decode prompt set: the one source for which texts a decode row decoded, read by perf.py, devlab_perf.sh (the baseline
cache key), make_info.py (a session's prompt set; copy_baselines) and evidence_fill.py (stored baseline rows of another set are re-measured).

A perf.py decode prompt is the fixed text of PERF_PROMPT_SET (its nonce "seed p4"), so every run of every
engine, build, session and sampling mode decodes the same texts and drafting acceptance compares like for like (methodology rule 5).
A row logs its set in "prompt_set"; a row without one (before the set existed) decoded a fresh clock-nonce text: "clock".
The set's name is pinned to the texts it renders (tests/test_prompt_set.py PromptTextPin: a hash of decode_prompts()): change a text,
an instruction, a document or the order, and the test fails until the name is bumped (stored rows of the old set are then re-measured).
"""
PERF_PROMPT_SET = "p4"
PERF_2K_PROMPTS = 4   # decode_2k prompts per run (DECODE_2K's first N; their median is the row); a slow model's job runs fewer (rule 5)
# card metrics whose text depends on the set (the short decode prompt has no nonce: the same text in every set)
PROMPT_METRICS = ("decode_2k", "decode_32k", "decode_2k_sampled", "decode_32k_sampled")

ESSAY = "Write a detailed 300-word essay about the history of the printing press."   # decode_tps: the short prompt
# decode_2k's prompts: different documents (~2k tokens each: doc(2000), then a top-level section of doc(32000) cut at its last paragraph
# break within doc(2000)'s length) under different long-output instructions, so the row's prompts are not draws of one text
DECODE_2K = (("Write a long, detailed essay discussing this documentation.", None),
             ("Write a long, step-by-step tutorial that teaches a newcomer everything this documentation covers.", "# Buffers, views, and memory"),
             ("Write a long, critical review of this documentation: what it explains well, what is missing or unclear, and how to improve it.",
              "# Command programs"),
             ("Write long, thorough study notes on this documentation, with a section for each concept and a worked example for each.",
              "# Functions and structured control flow"))


def decode_2k_text(i, doc):
    """decode_2k prompt i's document: doc(2000) or a section of doc(32000) (doc: bench_common.doc)."""
    head = DECODE_2K[i][1]
    if head is None:
        return doc(2000)
    d, size = doc(32000), len(doc(2000))
    start = d.index("\n" + head + "\n") + 1
    cut = d.rfind("\n\n", start, start + size)
    return d[start:cut if cut > start else start + size]


def decode_2k_prompt(i, nonce, doc):
    """The full decode_2k prompt i under NONCE ("seed p4", or another for a retry)."""
    return f"[{nonce} ctx2k-{i}] {DECODE_2K[i][0]}\n\n" + decode_2k_text(i, doc)


def decode_prompts(nonce, doc, long_prompt, repeats=3):
    """Every decode text of the set under NONCE, in order: the short prompt, the decode_2k prompts and the decode_32k prompts of REPEATS
    repeats (perf.py's nonce, nonce.1, ...): what the set's name pins."""
    return [ESSAY] + [decode_2k_prompt(i, nonce, doc) for i in range(len(DECODE_2K))] + \
        [long_prompt("decode_tps_32k", nonce if i == 0 else f"{nonce}.{i}") for i in range(repeats)]


def row_set(row):
    """The prompt set a perf.py row decoded ("clock" for a row that logged none)."""
    return row.get("prompt_set") or "clock"

"""perf.py's decode prompt set: the one source for which texts a decode row decoded, read by perf.py, devlab_perf.sh (the baseline
cache key), make_info.py (a session's prompt set; copy_baselines) and evidence_fill.py (stored baseline rows of another set are re-measured).

A perf.py decode prompt is the fixed text of PERF_PROMPT_SET (its nonce "seed p4"), so every run of every
engine, build, session and sampling mode decodes the same texts and drafting acceptance compares like for like (methodology rule 5).
A row logs its set in "prompt_set" (row_label: a run of fewer decode_2k prompts, a slow model's, is "p4-2k2", a set of its own that pairs
only with rows of that count); a row without one (before the set existed) decoded a fresh clock-nonce text: "clock".
The set's name is pinned to the texts it renders (tests/test_prompt_set.py PromptTextPin: a hash of decode_prompts()): change a text,
an instruction, a document or the order, and the test fails until the name is bumped (stored rows of the old set are then re-measured).
"""
PERF_PROMPT_SET = "p4"
PERF_2K_PROMPTS = 4   # decode_2k prompts per run (DECODE_2K's first N; their median is the row); a slow model's job runs fewer (rule 5)
CODE_PROMPT_SET = "c4"
PERF_CODE_PROMPTS = 4   # decode_code prompts per run (DECODE_CODE's first N; their median is the row)
# card metrics whose text depends on the set (the short decode prompt has no nonce: the same text in every set)
PROMPT_METRICS = ("decode_code", "decode_2k", "decode_32k", "decode_code_sampled", "decode_2k_sampled", "decode_32k_sampled")

ESSAY = "Write a detailed 300-word essay about the history of the printing press."   # decode_tps: the short prompt
# decode_code's prompts: distinct real code-generation tasks across languages/domains (thinking off, 300-token target)
DECODE_CODE = (
    "Implement a thread-safe LRU cache with TTL expiration in Python without external dependencies, "
    "supporting get, put, delete, cleanup of expired entries, and hit/miss statistics. Include edge-case unit tests.",
    "Write a self-contained Rust module implementing a lock-free ring buffer (SPSC queue) with explicit memory ordering, "
    "blocking and non-blocking push/pop, capacity rounding to a power of two, and unit tests covering wrap-around.",
    "Implement a complete recursive-descent JSON parser and pretty-printer in C++17 (no third-party libraries) supporting "
    "objects, arrays, escaped Unicode strings, numbers, booleans, null, and line/column error reporting.",
    "Write a TypeScript async task scheduler with bounded concurrency, priority queues, per-task timeouts, exponential-backoff "
    "retries, and cooperative cancellation via AbortSignal, plus usage examples.",
)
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


def decode_code_prompt(i, nonce):
    """The full decode_code prompt i under NONCE ('seed p4', or another for a retry)."""
    return f"[{nonce} code-{i}] {DECODE_CODE[i]}"


def decode_code_prompts(nonce):
    """Every code-generation decode prompt under NONCE, in order (pinned by tests/test_prompt_set.py)."""
    return [decode_code_prompt(i, nonce) for i in range(len(DECODE_CODE))]


def decode_32k_prompt(i, nonce, long_prompt):
    """decode_32k repeat i's prompt under NONCE (long_prompt: bench_common.long_prompt)."""
    return long_prompt("decode_tps_32k", nonce if i == 0 else f"{nonce}.{i}")


def decode_prompts(nonce, doc, long_prompt, repeats=3):
    """Every decode text of the set under NONCE, in order: the short prompt, the decode_2k prompts and the decode_32k prompts of REPEATS
    repeats: what the set's name pins (perf.py renders each through these functions)."""
    return [ESSAY] + [decode_2k_prompt(i, nonce, doc) for i in range(len(DECODE_2K))] + \
        [decode_32k_prompt(i, nonce, long_prompt) for i in range(repeats)]


def count_2k(prompts_2k=None, repeat_rows=1):
    """decode_2k prompts of a perf.py run (--prompts-2k, default PERF_2K_PROMPTS; at least --repeat-rows)."""
    return max(prompts_2k or PERF_2K_PROMPTS, repeat_rows or 1)


def row_label(name=PERF_PROMPT_SET, prompts_2k=None, repeat_rows=1):
    """The "prompt_set" a perf.py run logs (and its baseline cache key names): NAME, with "-2kN" when the run decodes N != PERF_2K_PROMPTS
    decode_2k prompts (a median of another count is another statistic: it pairs only with rows of the same count)."""
    n = count_2k(prompts_2k, repeat_rows)
    return name if n == PERF_2K_PROMPTS else f"{name}-2k{n}"


def is_current(label):
    """LABEL is a row label of the current set (any decode_2k count): not stale, though it pairs only with its own label."""
    return label == PERF_PROMPT_SET or (label or "").startswith(PERF_PROMPT_SET + "-2k")


def row_set(row):
    """The prompt set a perf.py row decoded ("clock" for a row that logged none)."""
    return row.get("prompt_set") or "clock"

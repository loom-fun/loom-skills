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
MATH_PROMPT_SET = "m4"
PERF_MATH_PROMPTS = 4   # decode_math prompts per run (DECODE_MATH's first N; their median is the row)
TOOL_PROMPT_SET = "t4"
PERF_TOOL_PROMPTS = 4   # decode_tool prompts per run (DECODE_TOOL's first N; their median is the row)
# card metrics whose text depends on the set (the short decode prompt has no nonce: the same text in every set)
PROMPT_METRICS = ("decode_code", "decode_math", "decode_tool", "decode_2k", "decode_32k",
                  "decode_code_sampled", "decode_math_sampled", "decode_tool_sampled", "decode_2k_sampled", "decode_32k_sampled")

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
# decode_math's prompts: 4 distinct multi-step word/algebra/combinatorics problems asking for worked solutions (thinking off, 300-token target)
DECODE_MATH = (
    "Solve step by step and verify your answer: A logistics hub dispatches two cargo trains along a 540 km corridor. "
    "Train A departs eastbound at 08:00 at 72 km/h and makes a 15-minute stop after 180 km. Train B departs westbound "
    "from the opposite end at 08:30 at 90 km/h with no stops. At what exact clock time and distance from Train A's origin "
    "do they meet? Show every equation and double-check both trains' distances.",
    "Solve step by step and check every intermediate step: A bakery produces 240 sourdough loaves and 180 rye loaves daily. "
    "Flour costs $1.10 per sourdough loaf and $0.85 per rye loaf; overhead is $310/day. On weekdays 85% of sourdough loaves "
    "sell at $6.50 and 90% of rye loaves sell at $5.20, while unsold loaves earn a $0.40 donation credit each. Compute daily "
    "revenue, total cost, net profit, and the minimum sourdough price needed to reach $1,500 daily profit.",
    "Solve step by step with full algebraic derivation and verification: A chemical lab needs 120 liters of a 35% acid "
    "solution by mixing three stock solutions: Solution X (10% acid), Solution Y (40% acid), and Solution Z (70% acid). "
    "The volume of Solution Y must equal twice the volume of Solution X plus 10 liters. Find the exact volume of each stock "
    "solution, verify total volume and total acid mass, and show how the volumes shift if the target concentration becomes 42%.",
    "Solve step by step and simplify all fractions and decimals: A server cluster has 14 nodes: 6 with NVMe arrays, "
    "5 with high-memory blades, and 3 with GPU accelerators. Five distinct nodes are chosen at random for maintenance. "
    "Compute (a) the total number of 5-node subsets, (b) the exact probability of selecting at least 2 NVMe nodes and "
    "at least 1 GPU node, and (c) the expected count of each node type. Show all binomial coefficients explicitly.",
)
# decode_tool's prompts: 4 OpenAI-style tool-calling requests (prompt, tools schema) eliciting multi-call structured outputs (thinking off)
DECODE_TOOL = (
    (
        "First write one short sentence stating your plan, then call get_weather for all six cities (Tokyo, Paris, Cairo, "
        "Sydney, Reykjavik, Lima) in celsius with 3-day hourly forecasts.",
        [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Retrieve current weather and short-term forecast for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        "days": {"type": "integer"},
                        "include_hourly": {"type": "boolean"},
                    },
                    "required": ["city", "unit", "days", "include_hourly"],
                },
            },
        }],
    ),
    (
        "First write one short sentence stating your plan, then call create_calendar_event five times to schedule next week's "
        "engineering sprint meetings (planning, architecture review, kernel profiling sync, release triage, and retrospective) "
        "on 2026-12-14 through 2026-12-18 with attendees, locations, and notes.",
        [{
            "type": "function",
            "function": {
                "name": "create_calendar_event",
                "description": "Create a calendar event with attendees and metadata.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "start_iso": {"type": "string"},
                        "duration_minutes": {"type": "integer"},
                        "attendees": {"type": "array", "items": {"type": "string"}},
                        "location": {"type": "string"},
                        "notes": {"type": "string"},
                    },
                    "required": ["title", "start_iso", "duration_minutes", "attendees", "location", "notes"],
                },
            },
        }],
    ),
    (
        "First write one short sentence stating your plan, then call run_sql_query five times on analytics_prod to compute "
        "(1) daily active users over 14 days, (2) p95 latency by region, (3) top 10 HTTP error codes, (4) revenue by plan tier, "
        "and (5) 7-day cohort retention.",
        [{
            "type": "function",
            "function": {
                "name": "run_sql_query",
                "description": "Execute a read-only SQL analytics query.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "database": {"type": "string"},
                        "label": {"type": "string"},
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                        "read_only": {"type": "boolean"},
                    },
                    "required": ["database", "label", "query", "limit", "read_only"],
                },
            },
        }],
    ),
    (
        "First write one short sentence stating your plan, then call search_files five times under /workspace/src to audit "
        "(1) GPU kernel definitions, (2) shader headers, (3) benchmark fixtures, (4) JSON schemas, and (5) CI workflow files.",
        [{
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search workspace files matching a glob pattern and regex.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "root_dir": {"type": "string"},
                        "glob_pattern": {"type": "string"},
                        "text_regex": {"type": "string"},
                        "max_results": {"type": "integer"},
                        "include_hidden": {"type": "boolean"},
                    },
                    "required": ["root_dir", "glob_pattern", "text_regex", "max_results", "include_hidden"],
                },
            },
        }],
    ),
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


def decode_math_prompt(i, nonce):
    """The full decode_math prompt i under NONCE ('seed p4', or another for a retry)."""
    return f"[{nonce} math-{i}] {DECODE_MATH[i]}"


def decode_math_prompts(nonce):
    """Every math decode prompt under NONCE, in order (pinned by tests/test_prompt_set.py)."""
    return [decode_math_prompt(i, nonce) for i in range(len(DECODE_MATH))]


def decode_tool_prompt(i, nonce):
    """(prompt_text, tools_schema) for decode_tool prompt i under NONCE."""
    prompt, tools = DECODE_TOOL[i]
    return f"[{nonce} tool-{i}] {prompt}", tools


def decode_tool_prompts(nonce):
    """Canonical serialized form of every tool-calling decode prompt + schema under NONCE (pinned by tests/test_prompt_set.py)."""
    import json
    return [json.dumps({"prompt": p, "tools": t}, sort_keys=True) for p, t in (decode_tool_prompt(i, nonce) for i in range(len(DECODE_TOOL)))]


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

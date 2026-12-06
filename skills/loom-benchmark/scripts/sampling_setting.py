"""Sampling settings by NAME, one syntax for every benchmark script and the card (no third-party imports: card_lib reads it too).

t1_p0.95_k20 = temperature 1.0, top_p 0.95, top_k 20 (t temperature, p top_p, k top_k, m min_p, pp / fp / rp presence / frequency /
repeat penalty). perf.py, c4_steady.py and ab_decode.py take --sampling NAME; make_info.py records it on a session with sampled rows
(methodology rule 19) and render_card.py prints it with sampling_text.
"""


SAMPLING_FIELDS = {"t": "temperature", "p": "top_p", "k": "top_k", "m": "min_p", "pp": "presence_penalty", "fp": "frequency_penalty",
                   "rp": "repeat_penalty"}
SAMPLING_SEED = 7
# An engine's own name for a field: vLLM reads repetition_penalty (repeat_penalty is not its field); llama.cpp, Loom and Gufo
# (gufo serve llm, src/serving/text/sampling_request.hpp) read repeat_penalty.
ENGINE_FIELDS = {"vllm": {"repeat_penalty": "repetition_penalty"}}


def sampling(name, seed=SAMPLING_SEED, engine=None):
    """A sampling setting NAME as request fields, the same setting on every engine: t0.7_k20 -> {"temperature": 0.7, "top_k": 20, "seed": 7}
    (t temperature, p top_p, k top_k, m min_p, pp / fp / rp presence / frequency / repeat penalty). A setting with a temperature
    above 0 gets the fixed `seed`, so two runs of one prompt decode the same text on an engine whose sampler is unchanged. ENGINE
    (perf.py's --kind: loom, llama, vllm, gufo) renames a field that engine knows by another name (ENGINE_FIELDS)."""
    out = {}
    for part in name.split("_"):
        key = part.rstrip("0123456789.-")
        if key not in SAMPLING_FIELDS or key == part:
            raise ValueError(f"sampling {name!r}: {part!r} is not one of {', '.join(k + 'N' for k in SAMPLING_FIELDS)}")
        out[SAMPLING_FIELDS[key]] = (int if key == "k" else float)(part[len(key):])
    if out.get("temperature", 0) > 0:
        out["seed"] = seed
    names = ENGINE_FIELDS.get(engine, {})
    return {names.get(k, k): v for k, v in out.items()}


def sampling_name(fields):
    """The NAME of request fields (a package preset's options.sampling: {"temperature": 1.0, "top_p": 0.95, "top_k": 20}) in
    sampling()'s syntax, fields in SAMPLING_FIELDS order (t1_p0.95_k20); unknown fields (seed) are left out. None when it has none."""
    parts = []
    for key, field in SAMPLING_FIELDS.items():
        v = (fields or {}).get(field)
        if v is not None:
            parts.append(f"{key}{int(v) if key == 'k' or float(v).is_integer() else v}")
    return "_".join(parts) or None


def sampling_text(name):
    """NAME for a reader: t1_p0.95_k20 -> "temperature 1.0, top_p 0.95, top_k 20"."""
    return ", ".join(f"{k} {v}" for k, v in sampling(name).items() if k != "seed")


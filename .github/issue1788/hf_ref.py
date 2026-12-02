"""Reference rendering of a chat request: the GGUF chat template under Hugging Face semantics (jinja2, tojson =
json.dumps without key sorting), tokenized with the package tokenizer. Compares with llama.cpp's rendering.
usage: hf_ref.py TEMPLATE TOKENIZER_JSON BODY_JSON LLAMA_RENDERED OUT_RENDERED"""
import json
import sys

import jinja2
from tokenizers import Tokenizer

tmpl_path, tok_path, body_path, llama_path, out_path = sys.argv[1:6]
body = json.load(open(body_path, encoding="utf-8"))
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.filters["tojson"] = lambda x, indent=None, separators=None, sort_keys=False, ensure_ascii=False: json.dumps(
    x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
kw = dict(body.get("chat_template_kwargs") or {})
text = env.from_string(open(tmpl_path, encoding="utf-8").read()).render(
    messages=body["messages"], tools=body.get("tools"), add_generation_prompt=True, bos_token="", eos_token="", **kw)
open(out_path, "w", encoding="utf-8").write(text)
tok = Tokenizer.from_file(tok_path)
n_hf = len(tok.encode(text, add_special_tokens=False).ids)
llama = open(llama_path, encoding="utf-8").read()
n_ll = len(tok.encode(llama, add_special_tokens=False).ids)
first = next((i for i, (x, y) in enumerate(zip(text, llama)) if x != y), min(len(text), len(llama)))
print(json.dumps({"hf_tokens": n_hf, "llama_text_hf_tokens": n_ll, "same_text": text == llama,
                  "hf_chars": len(text), "llama_chars": len(llama), "first_diff_char": first,
                  "hf_around": text[max(0, first - 80):first + 120], "llama_around": llama[max(0, first - 80):first + 120]}))

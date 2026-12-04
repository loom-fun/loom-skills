#!/usr/bin/env python3
"""Plain-HTTP readback client for P01_HOOKS=1 test builds on unmodified loom-serve 0.2.0.

Talks to a running loom-serve 0.2.0 instance serving a P01_HOOKS=1 package (with card
llm.logits=true) over plain POST /v1/chat/completions using the built-in @feedback ->
@publish_epoch readback channel ("p01_readback"), and writes the exact files expected by
scripts/loom/kld.py and scripts/loom/coupling_gap.py:
  - DIR/rows.f32 : [n_rows, n_vocab] little-endian float32 logits
  - DIR/rows.json: {"n_ctx", "n_vocab", "tokens", "rows": [...], "verify": [...], "draft": [...]}
"""
import argparse
import json
import os
import struct
import sys
import urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "draft"))
from gen_p01_hooks import (  # noqa: E402
    DRAFT_REC_BYTES,
    P11_HDR_OFF,
    VERIFY_DATA_OFF,
    VERIFY_META_OFF,
    VERIFY_SAMP_OFF,
)
from gen_p01_readback_ir import select_byte_tokens  # noqa: E402


class P01Client:
    def __init__(self, base_url, tok_path, vocab=200058, model="Inkling-2-Mini", chunk_bytes=16384):
        self.base = base_url.rstrip("/")
        self.vocab = vocab
        self.row_stride = ((vocab + 127) // 128) * 512
        self.model = model
        self.chunk_bytes = chunk_bytes
        toks = select_byte_tokens(tok_path)
        self.word2byte = {body: idx for idx, (_, body) in enumerate(toks)}
        self._seq = 0

    def post(self, body, timeout=180):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode())

    def read_bytes(self, buf_id, offset, nbytes, drafted=True):
        out = bytearray()
        pos = 0
        while pos < nbytes:
            take = min(self.chunk_bytes, nbytes - pos)
            off = offset + pos
            self._seq += 1
            j = self.post({
                "model": self.model,
                "messages": [{"role": "user", "content": f"p01_rb_{self._seq}"}],
                "max_tokens": take + 8,
                "temperature": 0.0,
                "p01_readback": [buf_id, off & 0xFFFFFFFF, (off >> 32) & 0xFFFFFFFF, take],
            })
            msg = j["choices"][0]["message"]
            txt = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
            parts = [w for w in txt.split(" ") if w]
            start = 1 if (drafted and buf_id != 5) else 0
            seg = parts[start:start + take]
            if len(seg) != take:
                raise RuntimeError(f"short readback buf={buf_id} off={off}: got {len(seg)}/{take} tokens")
            out.extend(self.word2byte[w] for w in seg)
            pos += take
        return bytes(out)

    def read_f32_row(self, buf_id, offset, drafted=True):
        raw = self.read_bytes(buf_id, offset, self.vocab * 4, drafted=drafted)
        return np.frombuffer(raw, dtype="<f4").copy()

    def read_p11_header(self, drafted=True):
        magic, n_rows, first_pos, mode = struct.unpack("<4i", self.read_bytes(5, P11_HDR_OFF, 16, drafted=drafted))
        return {"magic": magic, "n_rows": n_rows, "first_pos": first_pos, "mode": mode}

    def read_verify_meta(self, width=4, drafted=True):
        raw_m = self.read_bytes(8, VERIFY_META_OFF, width * 16, drafted=drafted)
        raw_s = self.read_bytes(8, VERIFY_SAMP_OFF, width * 4, drafted=drafted)
        samps = struct.unpack(f"<{width}i", raw_s)
        rows = []
        for r in range(width):
            valid, abs_pos, row_in_span, committed = struct.unpack("<4i", raw_m[r * 16:(r + 1) * 16])
            rows.append({
                "valid": valid,
                "abs_pos": abs_pos,
                "row": row_in_span,
                "committed": committed,
                "sampled_id": samps[r],
            })
        return rows

    def read_draft_steps(self, depth=3, drafted=True):
        steps = []
        for s in range(depth):
            raw = self.read_bytes(6, s * DRAFT_REC_BYTES, DRAFT_REC_BYTES, drafted=drafted)
            valid, abs_pos, step_idx, prop_id = struct.unpack("<4i", raw[:16])
            lse = struct.unpack("<f", raw[16:20])[0]
            k = struct.unpack("<i", raw[20:24])[0]
            ids = list(struct.unpack("<64i", raw[32:288]))
            lgs = list(struct.unpack("<64f", raw[288:544]))
            steps.append({
                "valid": valid,
                "abs_pos": abs_pos,
                "step": step_idx,
                "proposed_id": prop_id,
                "logsumexp": lse,
                "k": k,
                "top64_ids": ids,
                "top64_logits": lgs,
            })
        return steps

    def dump_request(self, out_dir, prompt, *, positions="scored", max_tokens=1, temperature=1.0,
                     top_p=1.0, top_k=0, seed=42, forced_tokens=None, drafted=True,
                     width=4, max_rows=None, include_verify_f32=False):
        os.makedirs(out_dir, exist_ok=True)
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "logits": {"positions": positions} if positions in ("scored", "all") else True,
        }
        if forced_tokens:
            body["forced_tokens"] = list(forced_tokens)
        resp = self.post(body)

        rows_f32 = []
        rows_meta = []
        verify_meta = []
        draft_meta = []

        if max_tokens <= 1 and positions in ("scored", "all"):
            hdr = self.read_p11_header(drafted=drafted)
            n = hdr["n_rows"] if max_rows is None else min(hdr["n_rows"], max_rows)
            for i in range(n):
                rows_f32.append(self.read_f32_row(5, 32768 + i * self.row_stride, drafted=drafted))
                rows_meta.append([0, hdr["first_pos"] + i, "prefill"])
        elif not drafted:
            hdr = self.read_p11_header(drafted=False)
            rows_f32.append(self.read_f32_row(5, 32768, drafted=False))
            rows_meta.append([0, hdr["first_pos"], "decode"])
        else:
            verify_meta = self.read_verify_meta(width=width, drafted=True)
            draft_meta = self.read_draft_steps(depth=max(0, width - 1), drafted=True)
            if include_verify_f32:
                n = sum(1 for r in verify_meta if r["valid"])
                if max_rows is not None:
                    n = min(n, max_rows)
                for i in range(n):
                    rows_f32.append(self.read_f32_row(8, VERIFY_DATA_OFF + i * self.row_stride, drafted=True))
                    rows_meta.append([0, verify_meta[i]["abs_pos"], "verify"])

        f32_path = os.path.join(out_dir, "rows.f32")
        if rows_f32:
            np.stack(rows_f32, axis=0).astype("<f4").tofile(f32_path)
        else:
            open(f32_path, "wb").close()
        meta = {
            "n_ctx": len(rows_meta),
            "n_vocab": self.vocab,
            "tokens": [],
            "rows": rows_meta,
            "verify": verify_meta,
            "draft": draft_meta,
            "response": resp["choices"][0]["message"],
        }
        with open(os.path.join(out_dir, "rows.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8397")
    ap.add_argument("--tokenizer", default=os.path.join(os.path.dirname(HERE), "tok", "tokenizer_pkg.json"))
    ap.add_argument("--dir", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--positions", default="scored", choices=["scored", "all", "verify"])
    ap.add_argument("--max-tokens", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--verify-f32", action="store_true")
    ap.add_argument("--undrafted", action="store_true")
    args = ap.parse_args()
    cli = P01Client(args.url, args.tokenizer)
    meta = cli.dump_request(
        args.dir, args.prompt, positions=args.positions, max_tokens=args.max_tokens,
        temperature=args.temperature, seed=args.seed, drafted=not args.undrafted,
        width=args.width, max_rows=args.max_rows, include_verify_f32=args.verify_f32,
    )
    print(json.dumps({k: meta[k] for k in ("n_vocab", "rows", "verify")} | {"draft_steps": len(meta["draft"])}, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""An OpenAI-API pass-through that sets the sampling of every chat/completions request (for agent benchmarks whose harness
cannot: Terminal-Bench's Terminus-2 through LiteLLM). The model maker's recommended sampling is applied as given here,
overriding the client's; each request gets its own seed (SEED * 1000000 + request number), so a run is one seeded draw.

  sampling_proxy.py UPSTREAM_BASE PORT --seed S [--temperature 1.0 --top-p 0.95 --top-k 20 --presence-penalty 0] [--log FILE]

UPSTREAM_BASE: e.g. http://127.0.0.1:8080 (paths are forwarded as they come, /v1/... included). The log holds one JSON line
per request: request number, seed, prompt and completion tokens, seconds, HTTP status."""
import argparse
import http.client
import itertools
import json
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("upstream")
ap.add_argument("port", type=int)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--top-p", type=float, default=0.95)
ap.add_argument("--top-k", type=int, default=20)
ap.add_argument("--presence-penalty", type=float, default=0.0)
ap.add_argument("--log")
a = ap.parse_args()
up = urllib.parse.urlparse(a.upstream)
counter = itertools.count(1)
lock = threading.Lock()


def log(rec):
    if a.log:
        with lock, open(a.log, "a") as f:
            f.write(json.dumps(rec) + "\n")


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def forward(self, method):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)) if method == "POST" else None
        rec = None
        if method == "POST" and self.path.rstrip("/").endswith("/chat/completions"):
            req = json.loads(body)
            n = next(counter)
            req.update({"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "presence_penalty": a.presence_penalty,
                        "seed": a.seed * 1000000 + n})
            body = json.dumps(req).encode()
            rec = {"n": n, "seed": req["seed"], "stream": bool(req.get("stream")), "t0": time.time()}
        c = http.client.HTTPConnection(up.hostname, up.port, timeout=3 * 3600)
        hdr = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection", "accept-encoding")}
        if body is not None:
            hdr["Content-Length"] = str(len(body))
        try:
            c.request(method, self.path, body=body, headers=hdr)
            r = c.getresponse()
        except OSError as e:
            self.send_error(502, f"upstream: {e}")
            return
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        tail = b""
        while True:
            chunk = r.read1(65536)
            if not chunk:
                break
            tail = (tail + chunk)[-8192:]
            self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        if rec is not None:
            rec.update({"status": r.status, "seconds": round(time.time() - rec.pop("t0"), 2)})
            i = tail.rfind(b'"usage"')   # the usage object (last streamed chunk or the whole reply)
            if i >= 0:
                try:
                    u = json.JSONDecoder().raw_decode(tail[i + 8:].decode(errors="replace").lstrip(": "))[0]
                    rec.update({"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")})
                except ValueError:
                    pass
            log(rec)

    def do_GET(self):
        self.forward("GET")

    def do_POST(self):
        self.forward("POST")


ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()

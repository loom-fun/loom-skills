"""history_check.py (history and timing independence) against an in-process fake server: no GPU, no Loom, no sleeps."""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts"))
import history_check  # noqa: E402


class Fake(ThreadingHTTPServer):
    """mode: clean | history_bug (the long probe changes once the server has served the unrelated translation prompt) |
    cache_ignored (reports prefix hits even when built
    with the cache off) | error (every probe fails)."""
    daemon_threads = True

    def __init__(self, mode, cache=True):
        super().__init__(("127.0.0.1", 0), Handler)
        self.mode, self.cache, self.seen, self.lock, self.inflight = mode, cache, [], threading.Lock(), 0

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        data = json.dumps({"data": [{"id": "fake-model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("model") != "fake-model":  # like loom-serve: the model id is required
            self.send_response(400)
            self.send_header("Content-Length", "13")
            self.end_headers()
            self.wfile.write(b"unknown model")
            return
        content = "\n".join(m["content"] for m in body["messages"])
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"data: {}\n\n")
            return
        with s.lock:
            s.inflight += 1
            busy = s.inflight > 1
            dirty = any(p.startswith("Translate") for p in s.seen)
            cached = max((len(os.path.commonprefix([p, content])) // 4 for p in s.seen), default=0)
            s.seen.append(content)
        if s.mode == "error" and not content.startswith(("Translate", "Write", "Count", "Explain")):
            with s.lock:
                s.inflight -= 1
            self.send_response(500)
            self.end_headers()
            return
        key = f"{content}|{body.get('temperature')}|{body.get('seed')}"
        if s.mode == "history_bug" and dirty and content.startswith("List the five"):
            key += "|stale"
        text = hashlib.sha256(key.encode()).hexdigest()[:24]
        use_cache = s.cache or s.mode == "cache_ignored"
        out = {"choices": [{"message": {"content": text}, "finish_reason": "length"}],
               "usage": {"prompt_tokens": len(content) // 4, "completion_tokens": 8,
                         "prompt_tokens_details": {"cached_tokens": cached if use_cache else 0}}}
        with s.lock:
            s.inflight -= 1
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@contextlib.contextmanager
def server(mode="clean", cache=True):
    s = Fake(mode, cache)
    t = threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        yield s
    finally:
        s.shutdown()
        s.server_close()


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


class HistoryCheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.sleep = history_check.time.sleep
        history_check.time.sleep = lambda s: None  # the gaps arm's pauses: no wall-clock waits in tests

    def tearDown(self):
        history_check.time.sleep = self.sleep
        self.tmp.cleanup()

    def arm(self, mode, arm, cache=True, srv=None):
        out = os.path.join(self.d, f"{arm}.jsonl")
        args = ["record", None, out, "--arm", arm, "--long-tokens", "3000", "--gap-rounds", "2"]
        if srv is not None:
            args[1] = srv.url
            quiet(history_check.main, args)
            return out
        with server(mode, cache) as s:
            args[1] = s.url
            quiet(history_check.main, args)
        return out

    def run_all(self, mode):
        with server(mode) as s:  # fresh, then dirty and gaps on the same (now used) server
            fresh = self.arm(mode, "fresh", srv=s)
            dirty = self.arm(mode, "dirty", srv=s)
            gaps = self.arm(mode, "gaps", srv=s)
            batch = self.arm(mode, "batch", srv=s)
        nocache = self.arm(mode, "nocache", cache=False)
        self.files = [fresh, dirty, gaps, batch, nocache]
        return history_check.compare(self.files)

    def test_clean_server_passes(self):
        rep = self.run_all("clean")
        self.assertEqual(rep["verdict"], "PASS", rep)
        self.assertEqual(rep["arms"], ["batch", "dirty", "fresh", "gaps", "nocache"])
        self.assertEqual(rep["batch_variant"], [])

    def test_history_dependent_output_fails_with_a_repro(self):
        rep = self.run_all("history_bug")
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertEqual({d["probe"] for d in rep["divergences"]}, {"long"})
        self.assertIn("probe long", rep["repro"])

    def test_batch_variance_is_reported_not_failed_unless_promised(self):
        # Fixed records (no live timing): the batch arm differs from fresh on one probe, every other arm matches.
        def rows(arm, text_long):
            return [{"arm": arm, "round": 0, "probe": p, "temp": 0.0, "seed": None, "cached": 5 if p == "long" else 0,
                     "text": text_long if p == "long" else "same"} for p in ("short", "long")]
        paths = []
        for arm, t in (("fresh", "A"), ("dirty", "A"), ("batch", "B")):
            path = os.path.join(self.d, f"{arm}.jsonl")
            with open(path, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows(arm, t))
            paths.append(path)
        rep = history_check.compare(paths)
        self.assertEqual((rep["verdict"], rep["batch_variant"]), ("PASS", [("long", 0.0)]))
        self.assertEqual(history_check.compare(paths, batch_invariant=True)["verdict"], "FAIL")

    def test_nocache_arm_that_still_hits_the_cache_is_inconclusive(self):
        with server("clean") as s:
            fresh = self.arm("clean", "fresh", srv=s)
        nocache = self.arm("cache_ignored", "nocache", cache=False)
        rep = history_check.compare([fresh, nocache])
        self.assertEqual(rep["verdict"], "CANNOT")
        self.assertTrue(any("prefix_cache_capacity" in c for c in rep["cannot"]))

    def test_arm_that_never_hits_the_cache_is_inconclusive(self):
        with server("clean", cache=False) as s:
            fresh = self.arm("clean", "fresh", srv=s)
            dirty = self.arm("clean", "dirty", srv=s)
        rep = history_check.compare([fresh, dirty])
        self.assertEqual(rep["verdict"], "CANNOT")

    def test_failed_requests_are_cannot_not_pass(self):
        with server("error") as s:
            fresh = self.arm("error", "fresh", srv=s)
        rep = history_check.compare([fresh])
        self.assertEqual(rep["verdict"], "CANNOT")

    def test_card_writes_nocache_model_json(self):
        with open(os.path.join(self.d, "model.json"), "w") as f:
            json.dump({"presets": {"chat": {"execution": {"draft_depth": 3}}, "fast": {}}}, f)
        quiet(history_check.main, ["card", self.d])
        with open(os.path.join(self.d, "model_nocache.json")) as f:
            m = json.load(f)
        self.assertEqual([p["execution"]["prefix_cache_capacity"] for p in m["presets"].values()], [0, 0])
        self.assertEqual(m["presets"]["chat"]["execution"]["draft_depth"], 3)

    def test_card_reads_a_model_json_with_a_bom(self):
        # Windows PowerShell 5 `Set-Content -Encoding utf8` writes a UTF-8 BOM.
        with open(os.path.join(self.d, "model.json"), "w", encoding="utf-8-sig") as f:
            json.dump({"presets": {"chat": {"execution": {}}}}, f)
        quiet(history_check.main, ["card", self.d])
        with open(os.path.join(self.d, "model_nocache.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["presets"]["chat"]["execution"]["prefix_cache_capacity"], 0)

    def test_cli_exit_codes(self):
        with server("history_bug") as s:
            fresh = self.arm("history_bug", "fresh", srv=s)
            dirty = self.arm("history_bug", "dirty", srv=s)
        js = os.path.join(self.d, "r.json")
        self.assertEqual(quiet(history_check.main, ["compare", fresh, dirty, "--json", js]), 1)
        with open(js) as f:
            self.assertEqual(json.load(f)["verdict"], "FAIL")


if __name__ == "__main__":
    unittest.main()

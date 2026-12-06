"""r9700_func.py waits for a model that is still loading (503 "model is unavailable") and reports any other failure with the server's body."""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FUNC = os.path.join(ROOT, ".github", "scripts", "r9700_func.py")


def serve(handler):
    s = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def run(port, wait, *args):
    with tempfile.TemporaryDirectory() as t:
        out = os.path.join(t, "o.json")
        r = subprocess.run([sys.executable, FUNC, f"http://127.0.0.1:{port}", "m", out, *args], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, R9700_FUNC_RETRY_S="0.05", R9700_FUNC_LOAD_WAIT=str(wait)))
        return r, json.load(open(out)) if os.path.exists(out) else None


class FuncWait(unittest.TestCase):
    def test_a_loading_model_is_waited_for(self):
        n = {"c": 0}

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                n["c"] += 1
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if n["c"] < 4:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'{"error":{"message":"model is unavailable; inspect /v1/status"}}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"message": {"content": "Paris"}}]}).encode())

            def log_message(self, *a):
                pass
        s = serve(H)
        r, res = run(s.server_port, 30)
        self.assertEqual(res["checks"]["chat"]["ok"], True, r.stdout + r.stderr)
        self.assertEqual(n["c"], 4)

    def test_another_error_fails_with_the_servers_body(self):
        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"retained state leaves insufficient completion capacity"}}')

            def log_message(self, *a):
                pass
        s = serve(H)
        r, res = run(s.server_port, 30)
        self.assertFalse(res["checks"]["chat"]["ok"])
        self.assertIn("insufficient completion capacity", res["checks"]["chat"]["detail"])

    def test_a_model_that_never_loads_fails(self):
        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"model is unavailable; inspect /v1/status"}}')

            def log_message(self, *a):
                pass
        s = serve(H)
        r, res = run(s.server_port, 0.5)
        self.assertFalse(res["checks"]["chat"]["ok"])
        self.assertIn("unavailable", res["checks"]["chat"]["detail"])


def length_server(default, natural=None, seen=None, reason=None):
    """A server whose answer stops at the request's max_tokens, or at DEFAULT when the request sets none; NATURAL: the model ends there
    first (finish_reason stop); REASON: the finish_reason of an answer that reaches the cap. SEEN collects the request bodies."""
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if seen is not None:
                seen.append(body)
            cap = body.get("max_tokens", default)
            n, why = (natural, "stop") if natural is not None and natural < cap else (cap, reason or "length")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": "1"}, "finish_reason": why}],
                                         "usage": {"completion_tokens": n}}).encode())

        def log_message(self, *a):
            pass
    return serve(H)


class DefaultOutput(unittest.TestCase):
    ARGS = ("--max-tokens", "12000", "--default-max-tokens", "65536", "--only", "max_output_tokens,default_output_tokens")

    def test_runs_to_the_preset_default_without_max_tokens(self):
        seen = []
        r, res = run(length_server(65536, seen=seen).server_port, 5, *self.ARGS)
        self.assertEqual(res["verdict"], "pass", r.stdout + r.stderr)
        self.assertEqual(res["checks"]["default_output_tokens"]["detail"]["completion_tokens"], 65536)
        self.assertEqual(sorted("max_tokens" in b for b in seen), [False, True])   # one request sets none

    def test_an_answer_that_stops_at_4096_fails(self):
        r, res = run(length_server(4096).server_port, 5, *self.ARGS)
        self.assertTrue(res["checks"]["max_output_tokens"]["ok"])   # an explicit max_tokens was never capped at the default
        self.assertFalse(res["checks"]["default_output_tokens"]["ok"])
        self.assertEqual(r.returncode, 1)

    def test_a_natural_stop_before_the_old_default_fails(self):
        r, res = run(length_server(65536, natural=3000).server_port, 5, *self.ARGS)
        self.assertFalse(res["checks"]["default_output_tokens"]["ok"])
        self.assertFalse(res["checks"]["max_output_tokens"]["ok"])   # an answer that ends early never reaches the explicit cap
        self.assertEqual(res["checks"]["default_output_tokens"]["detail"]["finish_reason"], "stop")

    def test_a_natural_stop_at_exactly_the_old_default_fails(self):
        r, res = run(length_server(65536, natural=4096).server_port, 5, *self.ARGS)
        self.assertFalse(res["checks"]["default_output_tokens"]["ok"])

    def test_a_natural_end_past_the_old_default_passes(self):   # the long report ends by itself at ~36k tokens, below a 65536 default
        r, res = run(length_server(65536, natural=35886).server_port, 5, *self.ARGS)
        self.assertEqual(res["verdict"], "pass", r.stdout + r.stderr)
        self.assertEqual(res["checks"]["max_output_tokens"]["detail"]["finish_reason"], "length")
        self.assertEqual(res["checks"]["default_output_tokens"]["detail"]["completion_tokens"], 35886)

    def test_a_cap_other_than_the_default_fails(self):   # a request without max_tokens capped at 8192 while the preset says 65536
        r, res = run(length_server(8192).server_port, 5, *self.ARGS)
        self.assertEqual(res["checks"]["default_output_tokens"]["detail"]["finish_reason"], "length")
        self.assertFalse(res["checks"]["default_output_tokens"]["ok"])

    def test_an_explicit_request_that_stops_at_exactly_n_fails(self):   # the cap must be what stopped it
        r, res = run(length_server(65536, reason="stop").server_port, 5, *self.ARGS)
        self.assertEqual(res["checks"]["max_output_tokens"]["detail"]["completion_tokens"], 12000)
        self.assertFalse(res["checks"]["max_output_tokens"]["ok"])

    def test_an_explicit_n_past_the_natural_end_fails(self):   # why longout caps its default N (devlab_perf.sh): N = D = 65536 is never reached
        args = ("--max-tokens", "65536", "--default-max-tokens", "65536", "--only", "max_output_tokens,default_output_tokens")
        r, res = run(length_server(65536, natural=35886).server_port, 5, *args)
        self.assertFalse(res["checks"]["max_output_tokens"]["ok"])
        self.assertEqual(res["checks"]["max_output_tokens"]["detail"]["finish_reason"], "stop")
        self.assertTrue(res["checks"]["default_output_tokens"]["ok"])

    def test_the_requests_ask_for_a_long_report_with_thinking_on(self):   # a counting prompt is declined in a few hundred tokens
        seen = []
        run(length_server(65536, seen=seen).server_port, 5, *self.ARGS)
        self.assertEqual(len(seen), 2)
        for b in seen:
            self.assertTrue(b["chat_template_kwargs"]["enable_thinking"])
            self.assertIn("report", b["messages"][-1]["content"])
            self.assertNotIn("Count", b["messages"][-1]["content"])

    def test_the_default_length_with_finish_stop_fails(self):   # the cap must be what stopped it, not a natural end at that length
        r, res = run(length_server(65536, reason="stop").server_port, 5, *self.ARGS)
        self.assertEqual(res["checks"]["default_output_tokens"]["detail"]["completion_tokens"], 65536)
        self.assertFalse(res["checks"]["default_output_tokens"]["ok"])


if __name__ == "__main__":
    unittest.main()

"""cold_repeat.py: check needs every kind (cold, prime, warm) with exactly N fresh-server records, none failed, and one text per
kind (devlab_perf.sh step coldrepeat); run records a failed request and exits 1."""
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import requests  # noqa: F401
except ImportError:
    requests = None

SCRIPT = Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts/cold_repeat.py"
KINDS = ("cold", "prime", "warm")


def write(rows):
    f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
    for r in rows:
        f.write(json.dumps(r) + "\n")
    f.close()
    return f.name


def check(rows, runs):
    p = subprocess.run([sys.executable, str(SCRIPT), "check", write(rows), "--runs", str(runs)], capture_output=True, text=True)
    return p.returncode, p.stdout.strip().splitlines()[-1]


def same(n, kinds=KINDS):
    return [{"kind": k, "sha": k} for _ in range(n) for k in kinds]


class Check(unittest.TestCase):
    def test_identical_runs_pass(self):
        rc, last = check(same(4), 4)
        self.assertEqual(rc, 0, last)
        self.assertIn("DETERMINISM PASS", last)

    def test_one_cold_difference_fails(self):   # the QSA union race: one run's cold text differs
        rows = same(3) + [{"kind": "cold", "sha": "x"}, {"kind": "prime", "sha": "prime"}, {"kind": "warm", "sha": "warm"}]
        rc, last = check(rows, 4)
        self.assertEqual(rc, 1)
        self.assertIn("cold: 4 of 4 runs, 2 distinct texts", last)

    def test_missing_kind_fails(self):
        rc, last = check(same(4, ("prime", "warm")), 4)
        self.assertEqual(rc, 1)
        self.assertIn("cold: 0 of 4 runs", last)

    def test_short_records_fail(self):   # only 2 of the step's 4 runs logged
        rc, last = check(same(2), 4)
        self.assertEqual(rc, 1, last)

    def test_failed_request_fails(self):
        rc, last = check(same(4) + [{"kind": "warm", "error": "HTTPError: 500"}], 4)
        self.assertEqual(rc, 1)
        self.assertIn("1 failed requests", last)

    def test_single_run_fails(self):
        rc, _ = check(same(1), 1)
        self.assertEqual(rc, 1)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        if body["messages"][0]["content"].startswith("Describe"):   # prime and warm fail
            self.send_response(500)
            self.end_headers()
            return
        out = json.dumps({"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 1}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@unittest.skipIf(requests is None, "requests not installed")
class Run(unittest.TestCase):
    def test_failed_request_is_logged_and_exits_1(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            log = write([])
            p = subprocess.run([sys.executable, str(SCRIPT), "run", f"http://127.0.0.1:{srv.server_address[1]}", "--model", "m",
                                "--log", log, "--max-tokens", "4"], capture_output=True, text=True, cwd=SCRIPT.parent)
            self.assertEqual(p.returncode, 1, p.stderr)
            rows = [json.loads(line) for line in open(log)]
            self.assertEqual([r["kind"] for r in rows], list(KINDS))
            self.assertIn("sha", rows[0])
            self.assertTrue(all("error" in r for r in rows[1:]))
        finally:
            srv.shutdown()


if __name__ == "__main__":
    unittest.main()

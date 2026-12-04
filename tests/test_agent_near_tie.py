"""The agent gate's two-sided near-tie rule (#1933): bench_common.near_tie_two_sided and loom_logits.py, offline."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-benchmark", "scripts"))
import bench_common  # noqa: E402
import loom_logits  # noqa: E402
from bench_common import LOOM_TOP_FLOOR, NEAR_TIE, loom_gap, loom_top2, near_tie, near_tie_two_sided  # noqa: E402

GOLD, LOOM = " both", " them"   # Flash-Next, agent gate task 2 step 0, generated token 14 (#1901)


class TwoSidedRule(unittest.TestCase):
    def test_bar_unchanged(self):
        self.assertEqual(NEAR_TIE, 1.0)
        self.assertEqual(near_tie.__defaults__[0], NEAR_TIE)

    def test_loom_gap_small_passes(self):
        # llama.cpp ROCm: 3.45 nats (not a near-tie); Loom's own row: 0.05 apart
        llama_near = near_tie({1: -0.03, 2: -3.48}, 1, 2)
        self.assertFalse(llama_near)
        near, gap = near_tie_two_sided(llama_near, {GOLD: -0.72, LOOM: -0.67, " each": -4.0}, GOLD, LOOM)
        self.assertTrue(near)
        self.assertAlmostEqual(gap, 0.05)

    def test_both_gaps_large_fails(self):
        llama_near = near_tie({1: -0.03, 2: -3.48}, 1, 2)
        near, gap = near_tie_two_sided(llama_near, {LOOM: -0.01, GOLD: -4.5}, GOLD, LOOM)
        self.assertFalse(near)
        self.assertAlmostEqual(gap, 4.49)

    def test_bar_is_strict(self):
        self.assertFalse(near_tie_two_sided(False, {GOLD: -1.5, LOOM: -0.5}, GOLD, LOOM)[0])   # exactly NEAR_TIE apart: not under it

    def test_loom_prefers_gold_by_far_fails(self):
        # Loom's exported row prefers llama.cpp's token by 5 nats yet Loom picked its own: no near-tie on either side
        self.assertFalse(near_tie_two_sided(False, {GOLD: -0.01, LOOM: -5.0}, GOLD, LOOM)[0])

    def test_no_loom_logits_falls_back(self):
        for llama_near in (True, False):
            self.assertEqual(near_tie_two_sided(llama_near, None, GOLD, LOOM), (llama_near, None))
            self.assertEqual(near_tie_two_sided(llama_near, loom_logits.PENDING, GOLD, LOOM), (llama_near, None))

    def test_token_not_listed_falls_back(self):
        self.assertEqual(near_tie_two_sided(False, {LOOM: -0.1, " x": -0.2}, GOLD, LOOM), (False, None))
        self.assertIsNone(loom_gap({GOLD: -0.1}, GOLD, GOLD))   # the same text: no way to tell the tokens apart

    def test_uniform_row_fails(self):
        # a zero (unexported) row: every token at -ln(vocab), both listed, gap 0, yet no evidence
        flat = -12.4224
        row = {"!": flat, '"': flat, GOLD: flat, LOOM: flat}
        self.assertEqual(near_tie_two_sided(False, row, GOLD, LOOM), (False, None))
        self.assertLess(flat, LOOM_TOP_FLOOR)

    def test_third_token_on_top_fails(self):
        # a row whose top-1 is neither divergent token (a stale row of another position): no evidence, though the two are close
        self.assertEqual(near_tie_two_sided(False, {" each": -0.2, GOLD: -2.0, LOOM: -2.1}, GOLD, LOOM), (False, None))
        self.assertEqual(near_tie_two_sided(False, {" each": -0.69, GOLD: -0.69, LOOM: -0.9}, GOLD, LOOM), (False, None))   # tied top

    def test_top2_recorded(self):
        self.assertEqual(loom_top2({GOLD: -0.72, LOOM: -0.67, " each": -4.0}), [[LOOM, -0.67], [GOLD, -0.72]])
        self.assertIsNone(loom_top2(None))

    def test_llama_near_still_passes(self):
        self.assertTrue(near_tie_two_sided(True, {LOOM: -0.01, GOLD: -9.0}, GOLD, LOOM)[0])


class Tok:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(f"<{i}>" for i in ids)


class Pkg:
    def __init__(self, path):
        self.path, self.tok = path, Tok()


class LoomLogits(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.pkg = os.path.join(self.tmp, "pkg")
        os.makedirs(os.path.join(self.pkg, "program"))
        with open(os.path.join(self.pkg, "program", "head.loom"), "w") as f:
            f.write("// program\n")
        self.env = mock.patch.dict(os.environ, {"LOOM_LOGITS_CACHE": os.path.join(self.tmp, "cache")}, clear=False)
        self.env.start()
        for k in ("LOOM_LOGITS_URL", "LOOM_LOGITS_START", "LLAMA_DEFER", "LOOM_LOGITS_IDENTITY"):
            os.environ.pop(k, None)

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp)

    def model(self, logits):
        cfg = {"llm.logits": False} if logits else {}
        with open(os.path.join(self.pkg, "model.json"), "w") as f:
            json.dump({"variants": {"v": {"services": {"chat": {"config": cfg}}}}}, f)

    def test_package_without_readback(self):
        self.model(False)
        os.environ["LOOM_LOGITS_URL"] = "http://127.0.0.1:9"
        self.assertIsNone(loom_logits.top(Pkg(self.pkg), [1, 2, 3]))

    def test_no_server_no_bundle(self):
        self.model(True)
        self.assertIsNone(loom_logits.top(Pkg(self.pkg), [1, 2, 3]))

    def test_deferred_then_cached(self):
        self.model(True)
        pending = os.path.join(self.tmp, "pending.jsonl")
        os.environ.update(LLAMA_DEFER=pending, LOOM_LOGITS_START="true", LOOM_LOGITS_URL="http://127.0.0.1:9")
        self.assertEqual(loom_logits.top(Pkg(self.pkg), [1, 2]), loom_logits.PENDING)
        e = json.loads(open(pending).read())
        self.assertEqual((e["kind"], e["ids"], e["text"]), ("loom_logits", [1, 2], "<1><2>"))
        loom_logits.store(e["key"], {"tops": {GOLD: -0.7, LOOM: -0.6}})
        self.assertEqual(loom_logits.top(Pkg(self.pkg), [1, 2]), {GOLD: -0.7, LOOM: -0.6})
        loom_logits.store(e["key"], {"error": "the Loom logits server did not start"})
        self.assertIsNone(loom_logits.top(Pkg(self.pkg), [1, 2]))   # unavailable: the llama.cpp rule alone

    def test_fill_without_server_records_unavailable(self):
        self.model(True)
        e = {"kind": "loom_logits", "key": loom_logits.cache_key(self.pkg, [5]), "ids": [5], "text": "<5>"}
        self.assertEqual(loom_logits.fill([e]), 0)
        self.assertIsNone(loom_logits.top(Pkg(self.pkg), [5]))

    def test_key_follows_the_package(self):
        self.model(True)
        a = loom_logits.cache_key(self.pkg, [1])
        with open(os.path.join(self.pkg, "program", "head.loom"), "w") as f:
            f.write("// changed\n")
        self.assertNotEqual(a, loom_logits.cache_key(self.pkg, [1]))

    def fake(self, host_tops, device_text):
        def post(url, body, timeout=1800):
            if url.endswith("/tokenize"):
                return {"tokens": [1, 2]}
            if "logprobs" in body:
                top = max(host_tops.items(), key=lambda kv: kv[1])[0]
                return {"choices": [{"text": top, "logprobs": {"top_logprobs": [dict(host_tops)]}}]}
            return {"choices": [{"text": device_text}]}
        models = mock.MagicMock()
        models.read.return_value = b'{"data": [{"id": "m"}]}'
        return mock.patch.object(loom_logits, "_post", post), mock.patch.object(loom_logits.urllib.request, "urlopen", return_value=models)

    def test_request_fails_closed(self):
        loom_logits._last.clear()
        good = {LOOM: -0.4, GOLD: -1.0}
        p, u = self.fake(good, LOOM)
        with p, u:
            self.assertEqual(loom_logits.request("http://x", [1, 2], "t"), {"tops": good, "device": LOOM})
            self.assertIn("stale", loom_logits.request("http://x", [1, 2], "t")["error"])   # the same row again
        p, u = self.fake({"!": -12.42, '"': -12.42}, LOOM)   # a zero row: its top-1 is token 0, not the device's
        with p, u:
            self.assertIn("not the device", loom_logits.request("http://x", [1, 2], "t")["error"])

    def test_tops_of(self):
        resp = {"choices": [{"text": " them", "logprobs": {"tokens": [" them"], "token_logprobs": [-0.6],
                                                         "top_logprobs": [{" them": -0.6, " both": -0.7}], "text_offset": [0]}}]}
        self.assertEqual(loom_logits.tops_of(resp), {" them": -0.6, " both": -0.7})
        self.assertIsNone(loom_logits.tops_of({"choices": [{"text": "x"}]}))


if __name__ == "__main__":
    unittest.main()

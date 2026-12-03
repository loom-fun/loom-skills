"""vLLM as the gates' reference engine for safetensors packages (vllm_shim.py): request/response mapping, a mock server
answering bench_common's llama_greedy, and the cache identity. No GPU, no vLLM."""
import base64
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts"
sys.path.insert(0, str(SCRIPTS))
import vllm_shim as vs  # noqa: E402

try:   # bench_common needs requests (+ tokenizers through chat_probe): not on every CI image
    import bench_common as bc  # noqa: E402
except ImportError:
    bc = None
need_bc = unittest.skipIf(bc is None, "bench_common needs requests")


class Pkg:
    def __init__(self, cfg):
        self.cfg = cfg


ST = {"source": {"kind": "safetensors", "repo": "amd/X", "revision": "abc"}}


class Mapping(unittest.TestCase):
    def test_response_orders_top_and_truncates(self):
        r = vs.completion_response([5, 7], [{5: (-0.1, "a"), 6: (-2.0, "b"), 9: (-1.0, "c")}, {1: (-3.0, "x"), 7: (-0.5, "y")}],
                                   "ab", 2, 11)
        self.assertEqual(r["tokens"], [5, 7])
        self.assertEqual([t["id"] for t in r["completion_probabilities"][0]["top_logprobs"]], [5, 9])
        self.assertEqual(r["completion_probabilities"][1]["logprob"], -0.5)
        self.assertEqual(r["timings"]["prompt_n"], 11)
        self.assertEqual(r["tokens_evaluated"], 11)

    def test_sampled_token_outside_top_k_is_kept_as_chosen(self):
        r = vs.completion_response([3], [{1: (-0.2, "a"), 2: (-0.3, "b"), 3: (-9.0, "z")}], "z", 2, 1)
        self.assertEqual(r["completion_probabilities"][0]["id"], 3)

    def test_parse_ids_and_string(self):
        eng, imgs, n, p = vs.parse_request({"prompt": [1, 2], "n_predict": 4, "n_probs": 5, "temperature": 0})
        self.assertEqual((eng, imgs, n, p), ({"prompt_token_ids": [1, 2]}, [], 4, 5))

    def test_parse_vision_replaces_marker(self):
        img = base64.b64encode(b"png").decode()
        eng, imgs, _, _ = vs.parse_request({"prompt": {"prompt_string": "a<__media__>b", "multimodal_data": [img]}})
        self.assertEqual(eng["prompt"], "a" + vs.IMAGE_PLACEHOLDER + "b")
        self.assertEqual(imgs, [b"png"])
        with self.assertRaises(ValueError):
            vs.parse_request({"prompt": {"prompt_string": "no marker", "multimodal_data": [img]}})

    def test_non_greedy_refused(self):
        with self.assertRaises(ValueError):
            vs.parse_request({"prompt": [1], "temperature": 0.7})

    def test_penalties(self):
        neutral = {"prompt": [1, 2], "n_predict": 4, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_penalty": 1.0, "min_p": 0.0}
        self.assertEqual(vs.parse_request(neutral)[0], {"prompt_token_ids": [1, 2]})
        for k, v in (("presence_penalty", 1.5), ("frequency_penalty", 0.5), ("min_p", 0.05)):
            with self.assertRaises(ValueError):
                vs.parse_request(dict(neutral, **{k: v}))
        eng = vs.parse_request(dict(neutral, repeat_penalty=1.5, n_predict=62))[0]
        self.assertEqual(eng["_repetition_penalty"], 1.5)
        with self.assertRaises(ValueError):   # past llama.cpp's 64-token window the engines' windows differ
            vs.parse_request(dict(neutral, repeat_penalty=1.5, n_predict=63))


@need_bc
class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = vs.make_server(vs.MockEngine(), 0)
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        os.environ["LLAMA_CACHE"] = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_gates_helper_roundtrip_and_cache(self):
        r, gen, cp = bc.llama_greedy(self.url, [10, 20, 30], 3, Pkg(ST))
        self.assertEqual(gen, [31, 32, 33])
        self.assertEqual(len(cp), 3)
        self.assertEqual(cp[0]["top_logprobs"][0]["id"], 31)
        srv_down = self.srv.shutdown  # a second call is answered from the cache, the server is not needed
        r2 = bc.llama_completion("http://127.0.0.1:1", dict(bc.GREEDY, prompt=[10, 20, 30], n_predict=3, n_probs=5, return_tokens=True), Pkg(ST))
        self.assertEqual(r2["tokens"], gen)
        del srv_down

    def test_micro_batch_view_is_empty_and_health_props(self):
        import requests
        self.assertTrue(requests.get(self.url + "/health").ok)
        self.assertEqual(requests.get(self.url + "/props").json()["engine"], "mock")
        r = requests.post(self.url + "/completion", json={"prompt": [1, 2], "_micro_batch": 8}).json()
        self.assertEqual(r["completion_probabilities"], [])
        self.assertEqual(requests.post(self.url + "/completion", json={"prompt": [1], "temperature": 1}).status_code, 400)

    def test_vision_request(self):
        import requests
        img = base64.b64encode(b"x").decode()
        r = requests.post(self.url + "/completion", json={"prompt": {"prompt_string": "q<__media__>", "multimodal_data": [img]},
                                                          "n_predict": 2, "n_probs": 2}).json()
        self.assertEqual(len(r["tokens"]), 2)


@need_bc
class Identity(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(bc.reference_identity(ST), "safetensors:amd/X@abc")
        self.assertIsNone(bc.reference_identity({"gguf": "x.gguf"}))

    def test_revision_keys_the_cache(self):
        os.environ["LLAMA_CACHE"] = tempfile.mkdtemp()
        os.environ["LLAMA_CACHE_BUILD"] = "vllm-0.18.0"
        srv = vs.make_server(vs.MockEngine(), 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            body = dict(bc.GREEDY, prompt=[1], n_predict=1, n_probs=1, return_tokens=True)
            bc.llama_completion(url, body, Pkg(ST))
            other = {"source": dict(ST["source"], revision="def")}
            r = bc.llama_completion("http://127.0.0.1:1", body, Pkg(ST))   # cached
            self.assertIn("tokens", r)
            with self.assertRaises(SystemExit):   # another revision is a miss: it needs a server
                bc.llama_completion("http://127.0.0.1:1", body, Pkg(other))
        finally:
            srv.shutdown()
            os.environ.pop("LLAMA_CACHE_BUILD")


if __name__ == "__main__":
    unittest.main()

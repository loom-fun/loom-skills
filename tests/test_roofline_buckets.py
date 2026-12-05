"""roofline.py's per-bucket ceilings (loom-kb method/decisions.md, 'Targets'): the GGUF-derived buckets of a row add up to
its ceiling, and measured buckets (--buckets) give a roof from bytes and FLOPs at their measured rates plus irreducible costs."""
import importlib.util
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "skills/loom-benchmark/scripts"))
spec = importlib.util.spec_from_file_location("roofline", REPO / "skills/loom-roofline/roofline.py")
roofline = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(roofline)
except ModuleNotFoundError as e:   # roofline.py reads GGUFs (gguf, requests): not installed in the unit-test job
    raise unittest.SkipTest(f"roofline.py needs {e.name}")

L = 4
META = {"general.architecture": "llama", "llama.block_count": L, "llama.embedding_length": 256,
        "llama.attention.head_count": 4, "llama.attention.head_count_kv": 2, "llama.attention.key_length": 64}
TENSORS = {"token_embd.weight": (256 * 1000, [256, 1000]), "output.weight": (256 * 1000, [256, 1000])}
for i in range(L):
    TENSORS[f"blk.{i}.attn_q.weight"] = (65536, [256, 256])
    TENSORS[f"blk.{i}.ffn_up.weight"] = (262144, [256, 1024])
BW, FLOPS = 200e9, 40e12


class DerivedBuckets(unittest.TestCase):
    def setUp(self):
        self.m = roofline.shape_of(META, TENSORS)
        self.ceil = roofline.ceilings(self.m, BW, FLOPS, ctxs=(2000,))

    def test_buckets_sum_to_the_ceiling(self):
        for gain in (1.0, 1.7):   # a drafting gain: tokens per pass x 1000 / the floors' sum is still the ceiling
            ceil = roofline.ceilings(self.m, BW, FLOPS, ctxs=(2000,), gain=gain)
            for metric in ("decode_tps", "decode_tps_2k", "prefill_2000", "c4_steady"):
                bk, tokens = roofline.derived_buckets(self.m, metric, BW, FLOPS)
                tps = tokens * (gain if not metric.startswith("prefill") else 1)
                self.assertAlmostEqual(1e3 * tps / sum(b["floor_ms"] for b in bk.values()), ceil[metric], places=6)
        self.assertIn("kv", roofline.derived_buckets(self.m, "decode_tps_2k", BW, FLOPS)[0])

    def test_moe_c4_reads_the_experts_union(self):
        m = roofline.shape_of({**META, "llama.expert_count": 8, "llama.expert_used_count": 2},
                              {**TENSORS, **{f"blk.{i}.ffn_down_exps.weight": (8000, [10, 10, 8]) for i in range(L)}})
        bk, tokens = roofline.derived_buckets(m, "c4_steady", BW, FLOPS)
        self.assertEqual(tokens, 4)
        one = m["detail"]["experts (active)"]
        self.assertGreater(bk["experts (active)"]["bytes"], one)
        self.assertLess(bk["experts (active)"]["bytes"], 4 * one)
        self.assertAlmostEqual(1e3 * 4 / sum(b["floor_ms"] for b in bk.values()), roofline.ceilings(m, BW, FLOPS)["c4_steady"], places=6)


class RecurrentStateAndChunk(unittest.TestCase):
    """Decode reads and writes the recurrent state once per pass; prefill streams the weights once per chunk, and the
    slower of that stream and the math bounds a prompt token."""

    def test_state_bytes_are_read_and_written_per_pass(self):
        meta = {**META, "llama.ssm.inner_size": 64, "llama.ssm.state_size": 16}
        tensors = {**TENSORS, "blk.0.ssm_a": (4, [4]), "blk.1.ssm_conv1d.weight": (4, [4])}
        m = roofline.shape_of(meta, tensors)
        self.assertEqual(m["geo"]["state_bytes"], 2 * 4 * 64 * 16 * 2)
        base = roofline.shape_of(META, TENSORS)
        self.assertEqual(roofline.pass_bytes(m) - roofline.pass_bytes(base) - (m["wb"] - base["wb"]), m["geo"]["state_bytes"])
        bk, _ = roofline.derived_buckets(m, "decode_tps", BW, FLOPS)
        self.assertIn("recurrent state", bk)
        c = roofline.ceilings(m, BW, FLOPS)
        self.assertIsNone(c.get("c4_steady_shared"))   # dense: no shared-expert bound
        gdn = roofline.geometry({"general.architecture": "x"}, {"layers": 4, "hidden": 256, "heads": 4, "gdn": {"inner": 64, "head_k": 16}})
        self.assertEqual(gdn["state_vals"], 64 * 16)   # a safetensors config (llm_config.json "gdn") has no GGUF keys
        self.assertAlmostEqual(1e3 / sum(b["floor_ms"] for b in bk.values()), roofline.ceilings(m, BW, FLOPS)["decode_tps"], places=6)

    def test_prefill_is_bound_by_the_weight_stream_on_small_chunks(self):
        m = roofline.shape_of(META, TENSORS, {"prefill_capacity": 1})   # one token per chunk: every token streams the weights
        ceil = roofline.ceilings(m, BW, 1e18, ctxs=(2000,))["prefill_2000"]
        self.assertAlmostEqual(ceil, BW / roofline.chunk_weight_bytes(m, 2000), places=6)
        bk, _ = roofline.derived_buckets(m, "prefill_2000", BW, 1e18)
        self.assertIn("weights beyond math", bk)
        self.assertAlmostEqual(1e3 / sum(b["floor_ms"] for b in bk.values()), ceil, places=6)
        comp = dict(flops=1e18, spec_flops=2e18, label="x", mode="x")
        self.assertLess(roofline.efficiency(m, "prefill_2000", ceil, compute=comp) * ceil, ceil * 1.0000001)
        big = roofline.shape_of(META, TENSORS, {"prefill_capacity": 4096})
        self.assertNotIn("weights beyond math", roofline.derived_buckets(big, "prefill_2000", BW, FLOPS)[0])


class MeasuredBuckets(unittest.TestCase):
    def test_floor_is_slower_of_bytes_and_flops_plus_irreducible(self):
        bk, roof = roofline.bucket_roof({
            "experts": {"bytes": 2e6, "bw": 100e9},                       # 0.020 ms at its own measured rate
            "dense": {"bytes": 1e6, "flops": 2e9, "flops_rate": 50e12},   # 0.005 vs 0.040 ms: compute-bound
            "gdn": {"bytes": 1e5, "irreducible_ms": 0.03, "basis": "serial recurrence"}}, BW, FLOPS)
        self.assertAlmostEqual(bk["experts"]["floor_ms"], 0.020)
        self.assertEqual(bk["experts"]["bound"], "bandwidth")
        self.assertAlmostEqual(bk["dense"]["floor_ms"], 0.040)
        self.assertEqual(bk["dense"]["bound"], "compute")
        self.assertAlmostEqual(bk["gdn"]["floor_ms"], 0.0305)
        self.assertEqual(bk["gdn"]["bound"], "irreducible")
        self.assertEqual(bk["gdn"]["basis"], "serial recurrence")
        self.assertAlmostEqual(roof, 1e3 / 0.0905)

    def test_drafted_step_commits_tokens_per_step(self):
        _, roof = roofline.bucket_roof({"tokens_per_step": 2.0, "weights": {"bytes": 2e9}}, BW, FLOPS)   # 10 ms per verify step
        self.assertAlmostEqual(roof, 200.0)

    def test_bad_entries_are_refused(self):
        for spec in ({"x": {"bytes": 1e6, "bw": 0}}, {"x": {}}, {"tokens_per_step": 0, "x": {"bytes": 1e6}}):
            with self.assertRaises(ValueError):
                roofline.bucket_roof(spec, BW, FLOPS)

    def test_exact_name_beats_glob_and_longest_glob_wins(self):
        t = {"prefill_*": 1, "prefill_2*": 2, "prefill_8000": 3}
        self.assertEqual(roofline.buckets_for("prefill_8000", t), 3)
        self.assertEqual(roofline.buckets_for("prefill_2000", t), 2)
        self.assertEqual(roofline.buckets_for("prefill_1000", t), 1)
        self.assertIsNone(roofline.buckets_for("decode_tps", t))
        self.assertIsNone(roofline.buckets_for("c4_steady", {"*": 1}))   # a pass of 4 streams is not a token
        self.assertEqual(roofline.buckets_for("c4_steady", {"*": 1, "c4*": 2}), 2)


if __name__ == "__main__":
    unittest.main()

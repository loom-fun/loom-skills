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
        for metric in ("decode_tps", "decode_tps_2k", "prefill_2000"):
            bk = roofline.derived_buckets(self.m, metric, BW, FLOPS)
            self.assertAlmostEqual(1e3 / sum(b["floor_ms"] for b in bk.values()), self.ceil[metric], places=6)
        self.assertIn("kv", roofline.derived_buckets(self.m, "decode_tps_2k", BW, FLOPS))
        self.assertIsNone(roofline.derived_buckets(self.m, "c4_steady", BW, FLOPS))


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

    def test_exact_name_beats_glob_and_longest_glob_wins(self):
        t = {"prefill_*": 1, "prefill_2*": 2, "prefill_8000": 3}
        self.assertEqual(roofline.buckets_for("prefill_8000", t), 3)
        self.assertEqual(roofline.buckets_for("prefill_2000", t), 2)
        self.assertEqual(roofline.buckets_for("prefill_1000", t), 1)
        self.assertIsNone(roofline.buckets_for("decode_tps", t))


if __name__ == "__main__":
    unittest.main()

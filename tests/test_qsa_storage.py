"""qsa_storage.compact_storage (choice qsa.cache.compact): the storage program's cache regions for compact QSA planes, on a generated
storage program with whole indexer planes (tests/data/qsa_storage_planes.loom: 10 attention layers = 20 KV planes of 1024 B, 5 indexer
planes, an MTP drafter with one layer)."""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-port-llm", "starter"))
import qsa_storage  # noqa: E402

DATA = os.path.join(ROOT, "tests", "data", "qsa_storage_planes.loom")


def region(text, pfx):
    """The five i64 words a region record stores, and its byte offset."""
    at = int(re.search(rf"%{pfx}_region_at = index.constant (\d+) : offset", text).group(1))
    words = re.findall(rf"view.store (\S+), %{pfx}_region\[(\d)\]", text)
    return at, [w for w, _ in sorted(words, key=lambda x: int(x[1]))]


class CompactStorage(unittest.TestCase):
    def setUp(self):
        self.src = open(DATA, encoding="utf-8").read()
        self.out = qsa_storage.compact_storage(self.src, 10, 1024, 5, 260, 10, 1)

    def test_target_planes(self):
        o = self.out
        self.assertIn("  %plane_count = scalar.constant 20 : i64\n", o)   # KV planes only: the indexer planes leave the KV region
        self.assertIn("  %qsa_position_bytes = scalar.constant 260 : i64\n", o)
        self.assertIn("  %target_qsa_planes = scalar.constant 10 : i64\n", o)   # one compact plane per QSA layer
        self.assertIn("  %pool_bytes = scalar.addi %target_kv_bytes, %target_qsa_bytes : i64\n", o)
        self.assertIn("  %qsa_page_bytes = scalar.constant 4160 : i64\n", o)   # 16 positions x 260 B
        self.assertEqual(region(o, "target_qsa"), (104, ["%c1_i64", "%target_kv_bytes", "%target_qsa_planes", "%qsa_plane_bytes", "%qsa_page_bytes"]))

    def test_drafter(self):
        o = self.out
        self.assertIn("  %geometry_target = index.constant 144 : offset\n  %geometry_draft = index.constant 224 : offset\n", o)
        self.assertIn("    %region_at = index.constant 144 : offset\n", o)   # the drafter's KV region after the target's two records
        self.assertEqual(region(o, "draft_qsa"), (184, ["%c9_i64", "%draft_kv_bytes", "%c1_i64", "%qsa_plane_bytes", "%qsa_page_bytes"]))
        self.assertIn("  %draft_planes = scalar.constant 2 : i64\n", o)   # its K and V: the indexer plane becomes the compact one
        self.assertIn("  %draft_bytes = scalar.addi %draft_kv_bytes, %qsa_plane_bytes : i64\n", o)

    def test_only_the_rewrite_changes(self):
        self.assertIn("  %plane_count = scalar.constant 25 : i64\n", self.src)
        self.assertNotIn("%plane_count = scalar.constant 25", self.out)
        self.assertEqual(self.out.count("_region_at = index.constant"), 2)

    def test_needs_an_mtp_drafter(self):
        with self.assertRaises(AssertionError):
            qsa_storage.compact_storage(self.src, 10, 1024, 5, 260, 10, None)


if __name__ == "__main__":
    unittest.main()

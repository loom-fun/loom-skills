"""make_info.gguf_header_stub: a header-only sparse copy of a GGUF gives GGUFReader the same tensor table as the file."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "skills/loom-benchmark/scripts/card"))
try:
    import gguf
    import numpy as np
except ModuleNotFoundError as e:   # the unit-test job has no gguf package
    raise unittest.SkipTest(f"needs {e.name}")
import make_info  # noqa: E402


def write_gguf(path, meta_bytes):
    w = gguf.GGUFWriter(path, "llama")
    w.add_string("test.padding", "x" * meta_bytes)   # a header larger than the first range read
    for i in range(4):
        w.add_tensor(f"blk.{i}.w", np.full((64, 32), i, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class HeaderStub(unittest.TestCase):
    def check(self, meta_bytes):
        with tempfile.TemporaryDirectory() as d:
            full = os.path.join(d, "full.gguf")
            write_gguf(full, meta_bytes)
            data = Path(full).read_bytes()
            reads = []

            def fetch(start, n):
                reads.append(n)
                return data[start:start + n], len(data)
            stub = make_info.gguf_header_stub("unused", os.path.join(d, "stub.gguf"), fetch)
            self.assertEqual(os.path.getsize(stub), len(data))
            a, b = gguf.GGUFReader(full), gguf.GGUFReader(stub)
            self.assertEqual([(t.name, int(t.n_bytes), list(t.shape)) for t in a.tensors],
                             [(t.name, int(t.n_bytes), list(t.shape)) for t in b.tensors])
            self.assertEqual(a.data_offset, b.data_offset)
            return reads

    def test_small_header_one_read(self):
        self.assertEqual(len(self.check(1000)), 1)

    def test_large_header_grows(self):
        self.assertGreater(len(self.check(20 << 20)), 1)


if __name__ == "__main__":
    unittest.main()

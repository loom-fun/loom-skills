"""The per-row sampling record (loom-skills#1797: temperature, top_p, top_k, seed, presence, frequency, repeat, min_p) has one size
everywhere the starter templates use it: prepare.loom sizes the table, control.loom binds, resizes and reads it, and request_defaults /
request_options build it. A table sized smaller than the records drops the records of the higher rows (their requests run greedy)."""
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES = os.path.join(ROOT, "skills", "loom-port-llm", "starter", "templates")
RECORD = 32


def read(name):
    return open(os.path.join(TEMPLATES, name), encoding="utf-8").read()


def body(text, name):
    start = text.index(f"func.def public @{name}(")
    return text[start:text.index("\n}\n", start)]


class SamplingRecord(unittest.TestCase):
    def test_prepare_sizes_the_table(self):
        b = body(read("prepare.loom"), "prepare")
        m = re.search(r"%record_bytes = index\.constant (\d+) : offset\n  %sampling_bytes", b)
        self.assertIsNotNone(m)
        self.assertEqual(int(m.group(1)), RECORD)

    def test_control_binds_resizes_and_reads_the_same_size(self):
        c = read("control.loom")
        for name in ("bind_request", "resize_state"):
            self.assertIn(f"%record_bytes = index.constant {RECORD} : offset", body(c, name), name)
        self.assertIn(f"%sampling_stride = index.constant {RECORD} : offset", body(c, "encode_epoch"))
        for name in ("request_defaults", "request_options"):
            b = body(c, name)
            self.assertIn(f"%bytes = index.constant {RECORD} : offset\n", b, name)
            self.assertIn("%record = buffer.alloca<private> align(4) %bytes : buffer", b, name)


if __name__ == "__main__":
    unittest.main()

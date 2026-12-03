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

    def test_bind_request_takes_a_16_byte_record_with_neutral_penalties(self):
        """A host that patches the record (the Gufo embed layer's logits flag) passes the 16-byte layout from before #1797: it is
        bound with request_defaults' neutral penalty words, not dropped (a dropped record left the row's old one: no logits row)."""
        b = body(read("control.loom"), "bind_request")
        self.assertIn("%legacy_bytes = index.constant 16 : offset", b)
        self.assertIn("buffer.copy %options[%origin], %state[%at], %legacy_bytes", b)
        stores = re.findall(r"view\.store (%\w+), %tail\[(\d)\]", b)
        self.assertEqual(stores, [("%c0_i32", "0"), ("%c0_i32", "1"), ("%repeat_bits", "2"), ("%c0_i32", "3")])
        defaults = body(read("control.loom"), "request_defaults")
        for word, value in ((4, "%c0_i32"), (5, "%c0_i32"), (6, "%repeat_bits"), (7, "%c0_i32")):
            self.assertIn(f"view.store {value}, %view[{word}] : i32, view<8xi32>", defaults)
        self.assertIn("%repeat_off = scalar.constant 1.0 : f32", b)


if __name__ == "__main__":
    unittest.main()

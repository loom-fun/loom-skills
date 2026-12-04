"""mv_rows.cat_fuse (choice decode.mv.cat): same-input matvec launches merge only inside one `// ---- layer` block; a command
without layer markers (a DSpark/DFlash drafter's) keeps its launches, whose shared input is rewritten between layers."""
import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-port-llm", "starter"))
import mv_rows  # noqa: E402

KERNEL = """kernel.def export("g_mv_f16_k1024_r1") @g_mv_f16_k1024_r1(%n: index, %tokens: index) {
  kernel.launch.config workgroups(%n, %tokens, %tokens) workgroup_size(%n, %tokens, %tokens) : index
} launch(%n_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, %w: buffer, %y: buffer) {
  %c16 = index.constant 16 : index
  %group_id = kernel.workgroup.id<y> : index
  kernel.return
}
"""


def launch(n, w, y):
    return (f"      kernel.launch @g_mv_f16_k1024_r1[{n}, %t]({n}, %t, %zero_i32, %h, {w}, {y}) : "
            f"[index, index](index, index, i32, buffer, view<64xi8>, buffer)\n")


def command(layered):
    body = "command.def @step() {\n  %na = index.constant 16 : index\n  %nb = index.constant 32 : index\n"
    for li in range(2):
        if layered:
            body += f"  // ---- layer {li} (attention)\n"
        for n, w, y in (("%na", f"%wa{li}", f"%ya{li}"), ("%nb", f"%wb{li}", f"%yb{li}")):
            body += "    scf.if %single {\n" + launch(n, w, y) + "    }\n"
    return body + "}\n"


KERNEL_T4 = KERNEL.replace("g_mv_f16_k1024_r1", "g_mv_f16_t4_k1024_r1")


def launch_t4(n, w, y):
    return launch(n, w, y).replace("g_mv_f16_k1024_r1", "g_mv_f16_t4_k1024_r1")


def ranged_command():
    """Per layer: a 16-row launch for 2..4-token epochs (`!mm & !single`) and a 32-row launch with the same input for
    2..63-token epochs (`!single & !gemm`)."""
    body = ("command.def @step() {\n  %na = index.constant 16 : index\n  %nb = index.constant 32 : index\n"
            "  %c5_mm = index.constant 5 : index\n  %mm = index.cmp uge, %t, %c5_mm : index\n")
    for li in range(2):
        body += f"  // ---- layer {li} (attention)\n"
        body += ("    scf.if %mm {\n    } else {\n      scf.if %single {\n      } else {\n"
                 + launch_t4("%na", f"%wa{li}", f"%ya{li}") + "      }\n    }\n")
        body += ("    scf.if %single {\n    } else {\n      scf.if %gemm {\n      } else {\n"
                 + launch_t4("%nb", f"%wb{li}", f"%yb{li}") + "      }\n    }\n")
    return body + "}\n"


class MvCat(unittest.TestCase):
    def setUp(self):   # the twin kernel's text is not under test here: which launches merge is
        self._ck = mv_rows.cat_kernel
        mv_rows.cat_kernel = lambda base, name, ns: f'kernel.def export("{name}") @{name}() {{}}\n'

    def tearDown(self):
        mv_rows.cat_kernel = self._ck

    def test_layer_blocks_merge(self):
        text, merged = mv_rows.cat_fuse(KERNEL + command(True))
        self.assertEqual(merged, 2)   # per layer: a (16 rows) + b (32 rows) -> one launch
        self.assertIn("g_mv_f16_k1024_r1_c16_32", text)

    def test_unmarked_command_untouched(self):
        src = KERNEL + command(False)
        text, merged = mv_rows.cat_fuse(src)
        self.assertEqual(merged, 0)
        self.assertNotIn("%ncat", text)

    def test_wider_range_keeps_its_rest(self):
        """The 2..63-token launch merges into the 2..4-token one and keeps a guarded launch for 5..63 tokens: every
        epoch shape still computes (and binds) its weights."""
        text, merged = mv_rows.cat_fuse(KERNEL_T4 + ranged_command())
        self.assertEqual(merged, 2)
        self.assertEqual(text.count("index.constant 5 : index"), 3)   # %c5_mm + one guard per layer
        self.assertEqual(text.count("index.cmp uge, %t, %catr_"), 2)
        for li in range(2):
            self.assertEqual(text.count(f"%wb{li}"), 2)   # in the merged launch and in its guarded rest


if __name__ == "__main__":
    unittest.main()

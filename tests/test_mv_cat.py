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


if __name__ == "__main__":
    unittest.main()

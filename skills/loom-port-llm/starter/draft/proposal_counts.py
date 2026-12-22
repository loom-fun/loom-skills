"""Enable SDK 0.3 proposal accounting on generated single-packet speculative controllers.

build.py applies it to every drafted package pinned to 0.3+; loom-migrate/scripts/sdk030_proposal_counts.py to older packages."""
import argparse
import os
import json
from pathlib import Path
import re


EMITTED = "    view.store %emitted, %out[%sb, 1] : i32, view<[%spans]x10xi32>"
# The last token slot is free for fewer than eight outputs. Eight outputs require
# all seven candidate positions, so the publisher can recover that count directly.
COUNT = """
    %c8_p9 = scalar.constant 8 : i32
    %lt8_p9 = scalar.cmpi ult, %emitted, %c8_p9 : i32
    scf.if %lt8_p9 {
      %nc_p9 = scf.if %spec -> (i32) {
        %dv_p = buffer.view %ids[%zero] : buffer -> view<1024xi32>
        %c7_p = index.constant 7 : index
        %c16_p = index.constant 16 : index
        %c32_p = index.constant 32 : index
        %c512_p = index.constant 512 : index
        %c4_p = scalar.constant 4 : i32
        %c15_p = scalar.constant 15 : i32
        %fneg_p = scalar.constant -3.0e38 : f32
        %pk = scf.for %j = [%c0 to %c7_p step %c1](%acc = %c0_i32 : i32) -> (i32) {
          %jb = index.assume %j [range(%j, 0, 6)] : index
          %rj = index.add %r, %jb : index
          %rok = index.cmp ult, %rj, %rows : index
          %nib = scf.if %rok -> (i32) {
            %rb = index.assume %rj [range(%rj, 0, 2147483646), lt(%rj, %rows)] : index
            %p = view.load %pred[%rb] : view<[%rows]xi32> -> i32
            %d0 = index.mul %jb, %c32_p : index
            %d1 = index.add %d0, %c512_p : index
            %sc_t = scf.for %q = [%c0 to %c16_p step %c1](%m = %fneg_p : f32) -> (f32) {
              %q2 = index.mul %q, %c2 : index
              %e0 = index.add %d1, %q2 : index
              %e1 = index.add %e0, %c1 : index
              %e0b = index.assume %e0 [range(%e0, 0, 1022)] : index
              %e1b = index.assume %e1 [range(%e1, 0, 1023)] : index
              %idq = view.load %dv_p[%e0b] : view<1024xi32> -> i32
              %sb = view.load %dv_p[%e1b] : view<1024xi32> -> i32
              %sf = scalar.bitcast %sb : i32 to f32
              %hit = scalar.cmpi eq, %idq, %p : i32
              %m2 = scf.select %hit, %sf, %m : f32
              scf.yield %m2 : f32
            }
            %rank = scf.for %q = [%c0 to %c16_p step %c1](%m = %c0_i32 : i32) -> (i32) {
              %q2 = index.mul %q, %c2 : index
              %e0 = index.add %d1, %q2 : index
              %e1 = index.add %e0, %c1 : index
              %e1b = index.assume %e1 [range(%e1, 0, 1023)] : index
              %sb = view.load %dv_p[%e1b] : view<1024xi32> -> i32
              %sf = scalar.bitcast %sb : i32 to f32
              %gt = scalar.cmpf ogt, %sf, %sc_t : f32
              %m1 = scalar.addi %m, %c1_i32 : i32
              %m2 = scf.select %gt, %m1, %m : i32
              scf.yield %m2 : i32
            }
            %want = scalar.constant PROBE_K : i32
            %mx = scf.for %q = [%c0 to %c16_p step %c1](%m = %fneg_p : f32) -> (f32) {
              %q2 = index.mul %q, %c2 : index
              %e0 = index.add %d1, %q2 : index
              %e1 = index.add %e0, %c1 : index
              %e1b = index.assume %e1 [range(%e1, 0, 1023)] : index
              %sb = view.load %dv_p[%e1b] : view<1024xi32> -> i32
              %sf = scalar.bitcast %sb : i32 to f32
              %m2 = scalar.maxnumf %m, %sf : f32
              scf.yield %m2 : f32
            }
            %f0_p = scalar.constant 0.0 : f32
            %f1_p = scalar.constant 1.0 : f32
            %zsum, %zk = scf.for %q = [%c0 to %c16_p step %c1](%z = %f0_p : f32, %zz = %f0_p : f32) -> (f32, f32) {
              %q2 = index.mul %q, %c2 : index
              %e0 = index.add %d1, %q2 : index
              %e1 = index.add %e0, %c1 : index
              %e1b = index.assume %e1 [range(%e1, 0, 1023)] : index
              %sb = view.load %dv_p[%e1b] : view<1024xi32> -> i32
              %sf = scalar.bitcast %sb : i32 to f32
              %rk = scf.for %u = [%c0 to %c16_p step %c1](%m = %c0_i32 : i32) -> (i32) {
                %u2 = index.mul %u, %c2 : index
                %g0 = index.add %d1, %u2 : index
                %g1 = index.add %g0, %c1 : index
                %g1b = index.assume %g1 [range(%g1, 0, 1023)] : index
                %sbu = view.load %dv_p[%g1b] : view<1024xi32> -> i32
                %sfu = scalar.bitcast %sbu : i32 to f32
                %gt = scalar.cmpf ogt, %sfu, %sf : f32
                %m1 = scalar.addi %m, %c1_i32 : i32
                %m2 = scf.select %gt, %m1, %m : i32
                scf.yield %m2 : i32
              }
              %df = scalar.subf %sf, %mx : f32
              %ex = scalar.expf<afn> %df : f32
              %z2 = scalar.addf %z, %ex : f32
              %isk = scalar.cmpi eq, %rk, %want : i32
              %zz2 = scf.select %isk, %ex, %zz : f32
              scf.yield %z2, %zz2 : f32, f32
            }
            %pk_f = scalar.divf %zk, %zsum : f32
            %c155 = scalar.constant 15.0 : f32
            %half = scalar.constant 0.5 : f32
            %pq0 = scalar.mulf %pk_f, %c155 : f32
            %pq1 = scalar.addf %pq0, %half : f32
            %pq = scalar.fptosi %pq1 : f32 to i32
            %want_rank = scalar.constant PROBE_RANK : i1
            %rv = scf.select %want_rank, %rank, %pq : i32
            %rc = scalar.minui %rv, %c15_p : i32
            scf.yield %rc : i32
          } else {
            scf.yield %c15_p : i32
          }
          %sh = scalar.shli %acc, %c4_p : i32
          %ac = scalar.ori %sh, %nib : i32
          scf.yield %ac : i32
        }
        scf.yield %pk : i32
      } else {
        scf.yield %c0_i32 : i32
      }
      view.store %nc_p9, %out[%sb, 9] : i32, view<[%spans]x10xi32>
    }""".replace("PROBE_K", os.environ.get("PROBE_K", "0")).replace("PROBE_RANK", "false" if "PROBE_K" in os.environ else "true")


DRAFT_KINDS = ("assist", "dflash", "mtp")


def wanted(draft, sdk, sdk_at_least):
    """build.py's gate: a drafted package (DRAFT_KINDS) on an SDK 0.3+ pin (sdk_pin.sdk_at_least)."""
    return bool(draft) and draft.get("kind") in DRAFT_KINDS and sdk_at_least(sdk, (0, 3))


def migrate(package):
    package = Path(package)
    cfg = json.loads((package / "llm_config.json").read_text(encoding="utf-8"))
    if (cfg.get("draft") or {}).get("kind") not in DRAFT_KINDS:
        return
    if cfg.get("family"):   # a family generator's templates (starter/<family>/) are written for their SDK pin: no generated controller to patch
        return
    apply(package / "program")


def apply(root):
    root = Path(root)
    llm, control, service = (root / name for name in ("llm.loom", "control.loom", "service.loom"))
    with_utf8 = {"encoding": "utf-8"}
    verifier, controller, roles = (p.read_text(**with_utf8) for p in (llm, control, service))
    publisher = Path(__file__).with_name("publish_epoch_pc.loom").read_text(**with_utf8).strip()
    pattern = r"func\.def public @(?:text|sequence)_publish_epoch_v1\([^\n]+\) \{\n[^\n]+\n  func.return\n\}"
    exports = re.findall(pattern, roles)
    if len(exports) != 2:
        raise ValueError("expected generated text and sequence ABI 1 publishers")
    if all("%proposal_counts: buffer" in role for role in exports):
        return
    if verifier.count(EMITTED) != 1 or "@g_spec_accept(" not in verifier or "@plain_publish_epoch(" not in controller:
        raise ValueError("unknown speculative result or publication layout")
    # A verifier may already write the count (a kit that took the verifier half of this change: Inkling-2-Mini t68);
    # then only the publisher is migrated.
    counted_verifier = verifier.count(EMITTED + COUNT) == 1 and verifier.count(COUNT) == 1
    declaration = re.search(r"^func\.decl @publish_epoch\([^\n]+\)$", roles, re.M)
    if not declaration or "@publish_epoch_pc(" in controller + roles or (COUNT in verifier and not counted_verifier):
        raise ValueError("unexpected or partially migrated publisher")
    counted_decl = declaration[0].replace("@publish_epoch(", "@publish_epoch_pc(")[:-1] + ", %proposal_counts: buffer)"
    roles = roles.replace(declaration[0], declaration[0] + "\n" + counted_decl)
    for role in exports:
        if role.count("%progress: buffer) {") != 1 or role.count("%progress) : (") != 1 or role.count("func.call @publish_epoch(") != 1:
            raise ValueError("unexpected ABI 1 publication signature")
        counted = role.replace("%progress: buffer) {", "%progress: buffer, %proposal_counts: buffer) {")
        counted = counted.replace("func.call @publish_epoch(", "func.call @publish_epoch_pc(")
        counted = counted.replace("%progress) : (", "%progress, %proposal_counts) : (").replace("buffer)\n  func.return", "buffer, buffer)\n  func.return")
        roles = roles.replace(role, counted)
    if not counted_verifier:
        llm.write_text(verifier.replace(EMITTED, EMITTED + COUNT), encoding="utf-8", newline="\n")
    control.write_text(controller.rstrip() + "\n\n" + publisher + "\n", encoding="utf-8", newline="\n")
    service.write_text(roles, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    migrate(parser.parse_args().package)

#!/usr/bin/env python3
"""Inkling-2 (inkling2_loop) prefill far attention on a 1024-VGPR RDNA3.5 GPU (gfx1150 Strix Point): the published Strix Halo
programs' four g_ink_attention_flash2_far* kernels (gen_ink_flash2.py, the hand-written kit that is not in this repository) run a fixed
768-lane workgroup at 230-236 VGPRs. 24 wave32 waves need 6 resident waves per SIMD; gfx1151's 1536-VGPR file admits them, a 1024-VGPR
file admits 4, and hrx-loom refuses the whole package at registration (AMDGPU/052). This rewrites them to 512-lane workgroups:

Each 768-lane workgroup ran 24 waves = 8 consecutive 16-token tiles (sub) x 3 query heads of one KV head; waves 0..15 also load K/V into
LDS. The rewrite launches two 512-lane workgroups per anchor (grid z 8 -> 16, half = z div 8): half 0 computes tiles 0..4 (waves 0..14;
wave 15 only loads), half 1 tiles 5..7 (waves 0..8; the rest only load). Waves 0..15 are all loaders, so the K/V loader is unchanged;
every output store stays guarded by the wave's %mine. Cost: each anchor's K/V far blocks are staged into LDS twice.
Measured on gfx1150 (hrx-loom 0.3.0): compiles at 4 waves per SIMD (far_lo 100 B of spill storage); greedy output and 65k-token prompts
in loom-kb device/rdna3/gfx1150. On gfx1151 keep the published 768-lane kernels (not measured there).
usage: ink_far_wg512.py IN.loom OUT.loom   (the package's program/llm.loom)
"""
import re
import sys

KERNELS = ["g_ink_attention_flash2_far_lo", "g_ink_attention_flash2_far",
           "g_ink_attention_flash2_far_sfirst", "g_ink_attention_flash2_far_scont"]


def sub1(pat, rep, text, name):
    new, n = re.subn(pat, rep, text, count=1, flags=re.M)
    if n != 1:
        sys.exit(f"{name}: pattern not found: {pat}")
    return new


def rewrite(body, name):
    body = sub1(r"^(  %clanes = index\.constant )768( : index)$", r"\g<1>512\2", body, name)
    body = sub1(r"(kernel\.launch\.config workgroups\([^)]*?), %c8_g\)", r"\1, %c16)", body, name)
    body = sub1(r"^  %wgz = kernel\.workgroup\.id<z> : index$",
                "  %wgz_raw = kernel.workgroup.id<z> : index\n"
                "  %wgz = index.rem %wgz_raw, %c8 : index\n"
                "  %whalf = index.div %wgz_raw, %c8 : index", body, name)
    body = sub1(r"(%wave_all = index\.assume %wave_id \[range\(%wave_id, 0, )23(\)\])", r"\g<1>15\2", body, name)
    body = sub1(r"^(    )%sub = index\.div %wave_all, %cG : index$",
                r"\1%sub_l = index.div %wave_all, %cG : index\n"
                r"\1%c5_h = index.constant 5 : index\n"
                r"\1%sub_off = index.mul %whalf, %c5_h : index\n"
                r"\1%sub = index.add %sub_l, %sub_off : index\n"
                r"\1%sub_l_ok = index.cmp ult, %sub_l, %c5_h : index\n"
                r"\1%is_h1 = index.cmp ne, %whalf, %c0 : index\n"
                r"\1%sub_ok = scalar.ori %sub_l_ok, %is_h1 : i1", body, name)
    body = sub1(r"^(    )%in_grp = index\.cmp ult, %sub, %max_sub : index$",
                r"\1%in_grp_r = index.cmp ult, %sub, %max_sub : index\n"
                r"\1%in_grp = scalar.andi %in_grp_r, %sub_ok : i1", body, name)
    return body


def main(src, dst):
    text = open(src).read()
    starts = [m.start() for m in re.finditer(r"^kernel\.def ", text, flags=re.M)] + [len(text)]
    for name in KERNELS:
        head = f'kernel.def export("{name}") @{name}('
        i = text.index(head)
        j = min(s for s in starts if s > i)
        text = text[:i] + rewrite(text[i:j], name) + text[j:]
        starts = [m.start() for m in re.finditer(r"^kernel\.def ", text, flags=re.M)] + [len(text)]
    open(dst, "w").write(text)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

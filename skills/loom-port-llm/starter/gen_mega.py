"""Decode megakernels (choice decode.mega.*, env MEGA_*): several launches of a decode / verify step as one persistent launch.

A megakernel is a list of phases. Each phase is the text of a kernel the generator already emits (gen_llm._mv, gen_hc, ...),
transformed, never re-derived, so every output element keeps the source kernel's arithmetic and rounding (bit-identical
to the launch chain; kernel tests compare with equality):

  * the launch body is inlined with its SSA names prefixed per phase, its arguments bound to the megakernel's arguments
    or to constants;
  * the hardware workgroup id becomes a virtual id: the grid is NWG resident workgroups of 256 lanes and workgroup w runs
    the virtual workgroups w, w + NWG, ... of the phase (mode 'wg'), or, for a source kernel of one 32-lane wave, every
    wave runs one virtual workgroup (mode 'wave': 8 per workgroup per iteration, own LDS slice);
  * phases that consume a previous phase's output wait behind a split grid barrier (arrive: release fence + one device
    atomic add; wait: lane 0 spins on an acquire load, then an acquire fence), after Hazy Research's megakernel counters and
    the hcdec lane's split barriers on gfx1151. Between arrive and wait a workgroup may prefetch the next phase's weight
    rows (prefetch=: touch loads into L2 / MALL, results folded into a never-taken store so they are not dead), so the
    weight stream continues across the op boundary instead of draining and ramping at every launch.

Barrier targets are static (barrier j of a launch waits for j * NWG, or j * G with the tree barrier, BAR); g_mega_zero clears
the sync buffer once per launch.
NWG workgroups must be co-resident (no cooperative launch in hrx-loom 0.3): NWG is sized to the device (gfx1151: 40 CUs).
"""
import re

WG = 256


def _split(text):
    """kernel text -> (name, [(param, type)], body without the trailing kernel.return)."""
    name = re.search(r'kernel\.def export\("([^"]+)"\)', text).group(1)
    i = text.index("} launch(")
    j = text.index(") {\n", i)
    params = [tuple(p.strip().split(": ")) for p in text[i + len("} launch("):j].split(",")]
    body = text[j + 4:]
    assert body.rstrip().endswith("kernel.return\n}") or body.rstrip().endswith("kernel.return\n}".rstrip()), name
    k = body.rindex("  kernel.return\n")
    body = body[:k]
    assert "kernel.return" not in body, f"{name}: early return"
    return name, params, body


def _rename(body, k, binds):
    def sub(m):
        n = m.group(1)
        return binds.get(n, f"%p{k}_{n}")
    return re.sub(r"%([A-Za-z0-9_]+)", sub, body)


def phase_text(k, src, args, mode="wg", vdim="y", gmax=1, grid=None, lds_bytes=None, nwg=128, spf=None):
    """mode 'wg': the source workgroup is 256 lanes; 'sub': the source workgroup has L = lanes < 256 lanes (read from its
    launch config) and each L-lane slice of the workgroup runs one virtual workgroup (256 / L per iteration)."""
    """One phase: src kernel text, args {param: '%mega_buffer' | ('index', int) | ('i32', int) | '%tokens_arg'}."""
    name, params, body = _split(src)
    binds, pre = {}, ""
    for p, ty in params:
        a = args[p[1:]]
        if isinstance(a, tuple):
            cty, v = a
            pre += f"  %p{k}_{p[1:]} = {'index.constant' if cty == 'index' else 'scalar.constant'} {v} : {cty}\n"
        else:
            binds[p[1:]] = a
    # hardware ids -> virtual ids
    other = "x" if vdim == "y" else "y"
    body = re.sub(rf"kernel\.workgroup\.id<{vdim}> : index", "index.add %VIRT, %M_c0 : index", body)
    body = re.sub(rf"kernel\.workgroup\.id<{other}> : index", "index.add %M_c0, %M_c0 : index", body)
    L = WG
    if mode == "sub":
        L = int(re.search(r"%lanes = index.constant (\d+) : index", src).group(1))
        assert WG % L == 0 and L % 32 == 0 and L < WG, (name, L)
        body = body.replace("kernel.workitem.id<x> : index", f"index.add %M_sl{L}, %M_c0 : index")
        body = body.replace("kernel.subgroup.id : index", f"index.add %M_sw{L}, %M_c0 : index")
        assert "kernel.workgroup.reduce" not in body, f"{name}: workgroup reductions in a sub-workgroup phase"
    per_wg = WG // L
    # LDS: one shared workgroup buffer; a wave-mode phase uses the slice of its wave
    allocs = re.findall(r"  (%\w+) = buffer\.alloca<workgroup> align\(\d+\) (%\w+) : buffer\n", body)
    assert len(allocs) <= 1, f"{name}: {len(allocs)} LDS allocations"
    if allocs:
        a, _ = allocs[0]
        body = re.sub(r"  %\w+ = buffer\.alloca<workgroup> align\(\d+\) %\w+ : buffer\n", "", body)
        body = re.sub(rf"buffer\.view {a}\[%(\w+)\]", f"buffer.view %M_lds[%M_ldsoff{k}]", body)
    body = _rename(body, k, binds)
    body = body.replace("%p%d_VIRT".replace("%d", str(k)), f"%M_v{k}")
    body = body.replace(f"%p{k}_M_", "%M_")
    iters = -(-gmax // (nwg * per_wg))
    t = f"  // ---- phase {k}: {name} ({mode}, {gmax} virtual workgroups, {iters} per workgroup)\n" + pre
    t += f"  %M_it{k}_n = index.constant {iters} : index\n"
    t += f"  scf.for %M_it{k} = [%M_c0 to %M_it{k}_n step %M_c1] {{\n"
    t += f"    %M_b{k} = index.mul %M_it{k}, %M_nwg : index\n    %M_w{k} = index.add %M_b{k}, %M_wg : index\n"
    sp_end = ""
    if spf:   # (buf, row_bytes, rows_per_v, depth): touch the rows this workgroup runs `depth` iterations later
        buf, rb, rpv, depth = spf
        t += (f"    %M_sd{k} = index.constant {depth * nwg} : index\n    %M_sw{k} = index.add %M_w{k}, %M_sd{k} : index\n"
              f"    %M_sp{k} = index.constant {per_wg} : index\n    %M_sv{k} = index.mul %M_sw{k}, %M_sp{k} : index\n")
        tt, acc = touch(f"M_st{k}", buf, rb, rpv, gmax, per_wg, f"%M_sv{k}")
        t += tt
        sp_end = sink1(f"M_sk{k}", acc)
    if mode == "sub":
        # every L-lane slice runs the body (its LDS barrier needs all of them); a slice past the grid recomputes the last
        # virtual workgroup and stores the same values again (plain stores only: the phase must not accumulate)
        t += (f"    %M_pw{k} = index.constant {per_wg} : index\n    %M_w8{k} = index.mul %M_w{k}, %M_pw{k} : index\n"
              f"    %M_vr{k} = index.add %M_w8{k}, %M_ss{L} : index\n    %M_gl{k} = index.constant {gmax - 1} : index\n"
              f"    %M_v{k} = index.min %M_vr{k}, %M_gl{k} : index\n")
        if gmax % (nwg * per_wg):
            assert args.get("accumulate", ("i32", 0)) == ("i32", 0), f"{name}: a clamped phase must not accumulate"
        t += f"    %M_ldsoff{k} = index.scale %M_ss{L}, %M_c256o : index, offset -> offset\n" if allocs else ""
        t += _indent(body, 4) + sp_end
    else:
        t += f"    %M_v{k} = index.add %M_w{k}, %M_c0 : index\n"
        g = f"%M_g{k}"
        if grid is None:
            t += f"    %M_g{k} = index.constant {gmax} : index\n"
        else:   # grid = ('tok', m): m workgroups per token
            t += f"    %M_gm{k} = index.constant {grid[1]} : index\n    %M_g{k} = index.mul %M_tok, %M_gm{k} : index\n"
        t += f"    %M_live{k} = index.cmp ult, %M_v{k}, {g} : index\n    scf.if %M_live{k} {{\n"
        t += f"      %M_ldsoff{k} = index.constant 0 : offset\n" if allocs else ""
        t += _indent(body, 6) + "    }\n" + sp_end
    if allocs and iters > 1:   # the next iteration rewrites the LDS slots this one reads last (write-after-read)
        t += "    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    t += "  }\n"
    return t


def _indent(body, n):
    pad = " " * (n - 2)
    return "".join(pad + l if l.strip() else l for l in body.splitlines(True))


SYNC = 512          # i32 words of the sync buffer: [0] grid counter, [62]/[63] prefetch sink, [64 + 32 g] tree group counters
BAR = ("flat",)     # ("flat",): one device counter; ("tree", G): G group counters on separate 128-B lines + one top counter


def arrive(k, j, nwg):
    """Barrier j (1-based, static) of this launch. flat: every workgroup adds 1 to sync[0]; wait for j * NWG.
    tree: workgroup w adds 1 to its group's counter (w % G, 128 B apart); the last arriver of the group (counter + 1 a multiple
    of NWG / G) adds 1 to sync[0]; wait for j * G. Fewer same-address atomics in series on the barrier's critical path."""
    t = ("  buffer.fence scope(device) ordering(release)\n"
         "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n")
    if BAR[0] == "flat":
        t += (f"  scf.if %M_l0 {{\n"
              f"    %M_go{k} = view.atomic.rmw<addi> %M_one, %M_syncv[0] {{ordering = acq_rel, scope = device}} : i32, view<{SYNC}xi32> -> i32\n"
              "  }\n")
        tgt = j * nwg
    else:
        G = BAR[1]
        assert nwg % G == 0 and 64 + 32 * G <= SYNC
        t += (f"  scf.if %M_l0 {{\n"
              f"    %M_go{k} = view.atomic.rmw<addi> %M_one, %M_syncv[%M_grp] {{ordering = acq_rel, scope = device}} : i32, view<{SYNC}xi32> -> i32\n"
              f"    %M_go1{k} = scalar.addi %M_go{k}, %M_one : i32\n"
              f"    %M_gr{k} = scalar.remsi %M_go1{k}, %M_gsz : i32\n"
              f"    %M_gl{k} = scalar.cmpi eq, %M_gr{k}, %M_zi : i32\n"
              f"    scf.if %M_gl{k} {{\n"
              f"      %M_gt0{k} = view.atomic.rmw<addi> %M_one, %M_syncv[0] {{ordering = acq_rel, scope = device}} : i32, view<{SYNC}xi32> -> i32\n"
              "    }\n  }\n")
        tgt = j * G
    return t + f"  %M_gt{k} = scalar.constant {tgt} : i32\n"


def bar_head(nwg):
    """Per-workgroup constants of the tree barrier (empty for flat)."""
    if BAR[0] == "flat":
        return ""
    G = BAR[1]
    return (f"  %M_cG = index.constant {G} : index\n  %M_c32g = index.constant 32 : index\n  %M_c64g = index.constant 64 : index\n"
            "  %M_gg = index.rem %M_wg, %M_cG : index\n  %M_gg32 = index.mul %M_gg, %M_c32g : index\n"
            "  %M_grp = index.add %M_gg32, %M_c64g : index\n"
            f"  %M_gsz = scalar.constant {nwg // G} : i32\n")


def wait(k):
    return (f"  scf.if %M_l0 {{\n"
            f"    %M_gf{k} = scf.while(%M_gc{k} = %M_zi : i32) -> (i32) {{\n"
            f"      %M_gv{k} = view.atomic.load %M_syncv[0] {{ordering = acquire, scope = device}} : view<{SYNC}xi32> -> i32\n"
            f"      %M_gd{k} = scalar.subi %M_gv{k}, %M_gt{k} : i32\n"
            f"      %M_gw{k} = scalar.cmpi slt, %M_gd{k}, %M_zi : i32\n"
            f"      scf.condition %M_gw{k}, %M_gv{k} : i1, i32\n"
            f"    }} do(%M_gb{k}: i32) {{\n      scf.yield %M_gb{k} : i32\n    }}\n"
            "  }\n"
            "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
            "  buffer.fence scope(device) ordering(acquire)\n")


def prefetch(k, buf, row_bytes, rows_per_v, gmax, nwg, iters=1, mode="wg"):
    """Touch this workgroup's first `iters` virtual workgroups' weight rows of the next phase (16 B per lane per load),
    so they stream into L2 / MALL during the barrier wait. The xor of the loaded words feeds a store that never runs
    (the sink word is never equal to the cookie), so the loads stay live."""
    per = (mode if isinstance(mode, int) else 1) * rows_per_v * row_bytes        # bytes of one workgroup's virtual workgroups per iteration
    chunks = -(-per // (16 * WG))
    t = (f"  %M_pfn{k} = index.constant {gmax * rows_per_v * row_bytes // 16} : index\n"
         f"  %M_pfv{k} = buffer.view {buf}[%M_zero] : buffer -> view<[%M_pfn{k}]x4xi32>\n")
    acc = "%M_z4"
    for it in range(iters):
        for c in range(chunks):
            t += (f"  %M_pfa{k}_{it}_{c} = index.constant {((it * nwg) * per) // 16 + c * WG} : index\n"
                  f"  %M_pfb{k}_{it}_{c} = index.constant {per // 16} : index\n"
                  f"  %M_pfw{k}_{it}_{c} = index.mul %M_wg, %M_pfb{k}_{it}_{c} : index\n"
                  f"  %M_pfo{k}_{it}_{c} = index.add %M_pfw{k}_{it}_{c}, %M_pfa{k}_{it}_{c} : index\n"
                  f"  %M_pfi{k}_{it}_{c} = index.add %M_pfo{k}_{it}_{c}, %M_lane : index\n"
                  f"  %M_pfc{k}_{it}_{c} = index.cmp ult, %M_pfi{k}_{it}_{c}, %M_pfn{k} : index\n"
                  f"  %M_pfx{k}_{it}_{c} = scf.if %M_pfc{k}_{it}_{c} -> (vector<4xi32>) {{\n"
                  f"    %M_pfl{k}_{it}_{c} = vector.load %M_pfv{k}[%M_pfi{k}_{it}_{c}, %M_c0] : view<[%M_pfn{k}]x4xi32> -> vector<4xi32>\n"
                  f"    scf.yield %M_pfl{k}_{it}_{c} : vector<4xi32>\n  }} else {{\n    scf.yield %M_z4 : vector<4xi32>\n  }}\n"
                  f"  %M_pfs{k}_{it}_{c} = vector.xori {acc}, %M_pfx{k}_{it}_{c} : vector<4xi32>\n")
            acc = f"%M_pfs{k}_{it}_{c}"
    return t, acc


def touch(tag, buf, row_bytes, rows_per_v, gmax, per_wg, first_v, ind="    "):
    """Loads of the weight rows of virtual workgroups first_v .. first_v + per_wg - 1 (16 B per lane per load), xor-folded;
    returns (text, accumulator). Used inside a phase loop to pull the rows of a later iteration into L2."""
    per = per_wg * rows_per_v * row_bytes
    assert per % 16 == 0 and row_bytes * rows_per_v % 16 == 0, (tag, per)
    chunks = -(-per // (16 * WG))
    q = row_bytes * rows_per_v // 16
    t = (f"{ind}%{tag}_n = index.constant {gmax * q} : index\n"
         f"{ind}%{tag}_v = buffer.view {buf}[%M_zero] : buffer -> view<[%{tag}_n]x4xi32>\n"
         f"{ind}%{tag}_q = index.constant {q} : index\n"
         f"{ind}%{tag}_b = index.mul {first_v}, %{tag}_q : index\n")
    acc = "%M_z4"
    for c in range(chunks):
        t += (f"{ind}%{tag}_a{c} = index.constant {c * WG} : index\n"
              f"{ind}%{tag}_o{c} = index.add %{tag}_b, %{tag}_a{c} : index\n"
              f"{ind}%{tag}_i{c} = index.add %{tag}_o{c}, %M_lane : index\n"
              f"{ind}%{tag}_c{c} = index.cmp ult, %{tag}_i{c}, %{tag}_n : index\n"
              f"{ind}%{tag}_x{c} = scf.if %{tag}_c{c} -> (vector<4xi32>) {{\n"
              f"{ind}  %{tag}_l{c} = vector.load %{tag}_v[%{tag}_i{c}, %M_c0] : view<[%{tag}_n]x4xi32> -> vector<4xi32>\n"
              f"{ind}  scf.yield %{tag}_l{c} : vector<4xi32>\n{ind}}} else {{\n{ind}  scf.yield %M_z4 : vector<4xi32>\n{ind}}}\n"
              f"{ind}%{tag}_s{c} = vector.xori {acc}, %{tag}_x{c} : vector<4xi32>\n")
        acc = f"%{tag}_s{c}"
    return t, acc


def sink1(tag, acc, ind="    "):
    """A store of the folded word that runs only when it equals the cookie in sync[63] and that cookie is 1 (never)."""
    return (f"{ind}%{tag}_w = vector.extract {acc}[0] : vector<4xi32> -> i32\n"
            f"{ind}%{tag}_k = view.load %M_syncv[63] : view<{SYNC}xi32> -> i32\n"
            f"{ind}%{tag}_e = scalar.cmpi eq, %{tag}_w, %{tag}_k : i32\n"
            f"{ind}%{tag}_g = scalar.cmpi eq, %{tag}_k, %M_one : i32\n"
            f"{ind}%{tag}_h = scalar.andi %{tag}_e, %{tag}_g : i1\n"
            f"{ind}scf.if %{tag}_h {{\n{ind}  view.store %{tag}_w, %M_syncv[62] : i32, view<{SYNC}xi32>\n{ind}}}\n")


def sink(accs):
    """Fold the prefetch accumulators into one word, stored only when it equals the cookie argument (never)."""
    if not accs:
        return ""
    t, a = "", accs[0]
    for i, b in enumerate(accs[1:]):
        t += f"  %M_sk{i} = vector.xori {a}, {b} : vector<4xi32>\n"
        a = f"%M_sk{i}"
    t += (f"  %M_skw = vector.extract {a}[0] : vector<4xi32> -> i32\n"
          f"  %M_skc = view.load %M_syncv[63] : view<{SYNC}xi32> -> i32\n"
          "  %M_ske = scalar.cmpi eq, %M_skw, %M_skc : i32\n"
          "  %M_skg = scalar.cmpi eq, %M_skc, %M_one : i32\n"
          "  %M_skb = scalar.andi %M_ske, %M_skg : i1\n"
          f"  scf.if %M_skb {{\n    view.store %M_skw, %M_syncv[62] : i32, view<{SYNC}xi32>\n  }}\n")
    return t


def head(name, params, nwg, lds_bytes):
    return (f'kernel.def export("{name}") @{name}(%tokens: index) {{\n'
            "  %k1 = index.constant 1 : index\n"
            f"  %kn = index.constant {nwg} : index\n  %kw = index.constant {WG} : index\n"
            "  kernel.launch.config workgroups(%kn, %k1, %k1) workgroup_size(%kw, %k1, %k1) : index\n"
            f"}} launch(%tokens_arg: index, {''.join('%' + p + ': buffer, ' for p in params)}%sync: buffer) {{\n"
            "  %M_c0 = index.constant 0 : index\n  %M_c1 = index.constant 1 : index\n  %M_c8 = index.constant 8 : index\n"
            "  %M_c32x = index.constant 32 : index\n"
            "  %M_c256o = index.constant 256 : offset\n  %M_zero = index.constant 0 : offset\n"
            f"  %M_nwg = index.constant {nwg} : index\n  %M_nwgi = scalar.constant {nwg} : i32\n"
            "  %M_one = scalar.constant 1 : i32\n  %M_zi = scalar.constant 0 : i32\n  %M_z4 = vector.splati 0 : vector<4xi32>\n"
            "  %M_tok = index.assume %tokens_arg [range(%tokens_arg, 1, 4)] : index\n"
            "  %M_wg_id = kernel.workgroup.id<x> : index\n"
            f"  %M_wg = index.assume %M_wg_id [range(%M_wg_id, 0, {nwg - 1})] : index\n"
            "  %M_lane_id = kernel.workitem.id<x> : index\n"
            f"  %M_lane = index.assume %M_lane_id [range(%M_lane_id, 0, {WG - 1})] : index\n"
            "  %M_wave_v = index.div %M_lane, %M_c32x : index\n"
            "  %M_wave = index.assume %M_wave_v [range(%M_wave_v, 0, 7)] : index\n"
            "  %M_lane32_v = index.rem %M_lane, %M_c32x : index\n"
            "  %M_lane32 = index.assume %M_lane32_v [range(%M_lane32_v, 0, 31)] : index\n"
            + "".join(f"  %M_cL{L} = index.constant {L} : index\n  %M_ss{L}_v = index.div %M_lane, %M_cL{L} : index\n"
                      f"  %M_ss{L} = index.assume %M_ss{L}_v [range(%M_ss{L}_v, 0, {WG // L - 1})] : index\n"
                      f"  %M_sl{L}_v = index.rem %M_lane, %M_cL{L} : index\n"
                      f"  %M_sl{L} = index.assume %M_sl{L}_v [range(%M_sl{L}_v, 0, {L - 1})] : index\n"
                      f"  %M_sw{L}_v = index.div %M_sl{L}, %M_c32x : index\n"
                      f"  %M_sw{L} = index.assume %M_sw{L}_v [range(%M_sw{L}_v, 0, {L // 32 - 1})] : index\n" for L in (32, 64, 128)) +
            "  %M_l0 = index.cmp eq, %M_lane, %M_c0 : index\n"
            f"  %M_syncv = buffer.view %sync[%M_zero] : buffer -> view<{SYNC}xi32>\n"
            + bar_head(nwg) + (f"  %M_ldsb = index.constant {lds_bytes} : offset\n  %M_lds = buffer.alloca<workgroup> align(16) %M_ldsb : buffer\n"
               if lds_bytes else ""))


def zero_kernel(name="g_mega_zero"):
    return (f'kernel.def export("{name}") @{name}(%tokens: index) {{\n  %k1 = index.constant 1 : index\n  %k64 = index.constant {SYNC} : index\n'
            "  kernel.launch.config workgroups(%k1, %k1, %k1) workgroup_size(%k64, %k1, %k1) : index\n"
            "} launch(%tokens_arg: index, %sync: buffer) {\n  %zero = index.constant 0 : offset\n  %l_id = kernel.workitem.id<x> : index\n"
            f"  %l = index.assume %l_id [range(%l_id, 0, {SYNC - 1})] : index\n  %z = scalar.constant 0 : i32\n"
            f"  %v = buffer.view %sync[%zero] : buffer -> view<{SYNC}xi32>\n"
            f"  view.store %z, %v[%l] : i32, view<{SYNC}xi32>\n  kernel.return\n}}\n")


def megakernel(name, params, phases, nwg=128, lds_bytes=2048):
    """phases: list of dicts {src, args, mode, vdim, gmax, grid, barrier (wait before this phase), prefetch: (buf, row_bytes,
    rows_per_v, gmax_next, mode_next, iters) issued between arrive and wait}."""
    t = head(name, params, nwg, lds_bytes)
    accs, j = [], 0
    for k, ph in enumerate(phases):
        if k and ph.get("barrier", True):
            j += 1
            t += arrive(k, j, nwg)
            if ph.get("prefetch"):
                buf, rb, rpv, gm, md, it = ph["prefetch"]
                pt, acc = prefetch(k, buf, rb, rpv, gm, nwg, it, md)
                t += pt
                accs.append(acc)
            t += wait(k)
        t += phase_text(k, ph["src"], ph["args"], ph.get("mode", "wg"), ph.get("vdim", "y"), ph["gmax"], ph.get("grid"),
                        nwg=nwg, spf=ph.get("spf"))
    t += sink(accs)
    return t + "  kernel.return\n}\n"


# ======================================================================================================================
# Dataflow kernels: one launch, ticketed workgroups, per-stage ready counters instead of grid barriers.
#
# Every workgroup takes a ticket (an atomic counter at kernel start, so tickets follow the order workgroups started in) and
# runs the stage its ticket falls in. A stage waits only for counters of earlier stages, whose workgroups hold lower tickets
# and so have already started: no co-residency is needed, any grid size works, and nothing waits at a full grid barrier.
# Element-wise consumers run inside their producers' workgroups (prologue on data in LDS, or epilogue by the last
# arriver of a tile), so their intermediates never leave the chip.
# ======================================================================================================================
def _ticket():
    return ("  %F_tkb = index.constant 16 : offset\n  %F_tk = buffer.alloca<workgroup> align(16) %F_tkb : buffer\n"
            "  %F_tkv = buffer.view %F_tk[%M_zero] : buffer -> view<4xi32>\n"
            "  scf.if %M_l0 {\n"
            f"    %F_t0 = view.atomic.rmw<addi> %M_one, %M_syncv[1] {{ordering = acq_rel, scope = device}} : i32, view<{SYNC}xi32> -> i32\n"
            "    view.store %F_t0, %F_tkv[%M_c0] : i32, view<4xi32>\n  }\n"
            "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
            "  %F_ti = view.load %F_tkv[%M_c0] : view<4xi32> -> i32\n"
            "  %F_tir = index.cast %F_ti : i32 to index\n")


def _done(tag, slot):
    """This workgroup's stage results are visible: release fence, then lane 0 adds 1 to sync[slot]."""
    return ("  buffer.fence scope(device) ordering(release)\n"
            "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
            f"  scf.if %M_l0 {{\n    %F_d{tag} = view.atomic.rmw<addi> %M_one, %M_syncv[{slot}] {{ordering = acq_rel, scope = device}} : i32, view<{SYNC}xi32> -> i32\n  }}\n")


def _await(tag, slot, count):
    """Lane 0 spins until sync[slot] >= count, then the workgroup acquires."""
    return (f"  %F_n{tag} = scalar.constant {count} : i32\n"
            f"  scf.if %M_l0 {{\n"
            f"    %F_w{tag} = scf.while(%F_c{tag} = %M_zi : i32) -> (i32) {{\n"
            f"      %F_v{tag} = view.atomic.load %M_syncv[{slot}] {{ordering = acquire, scope = device}} : view<{SYNC}xi32> -> i32\n"
            f"      %F_lt{tag} = scalar.cmpi slt, %F_v{tag}, %F_n{tag} : i32\n"
            f"      scf.condition %F_lt{tag}, %F_v{tag} : i1, i32\n"
            f"    }} do(%F_b{tag}: i32) {{\n      scf.yield %F_b{tag} : i32\n    }}\n  }}\n"
            "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
            "  buffer.fence scope(device) ordering(acquire)\n")


def _local_ticket(k, base, n):
    """%F_in{k}: this workgroup's ticket is in the stage [base, base + n). Inside the stage, _local_index gives %F_lt{k}."""
    return (f"  %F_lb{k} = index.constant {base} : index\n  %F_le{k} = index.constant {base + n} : index\n"
            f"  %F_ge{k} = index.cmp uge, %F_tix, %F_lb{k} : index\n  %F_ul{k} = index.cmp ult, %F_tix, %F_le{k} : index\n"
            f"  %F_in{k} = scalar.andi %F_ge{k}, %F_ul{k} : i1\n")


def _local_index(k, n):
    return (f"  %F_lr{k} = index.sub %F_tix, %F_lb{k} : index\n"
            f"  %F_lt{k} = index.assume %F_lr{k} [range(%F_lr{k}, 0, {n - 1})] : index\n")


def _stage(k, ph, n):
    """A phase_text phase run by a stage of n tickets: the virtual workgroup base is the local ticket, not %M_wg."""
    t = phase_text(k, ph["src"], ph["args"], ph.get("mode", "wg"), ph.get("vdim", "y"), ph["gmax"], ph.get("grid"), nwg=n)
    assert f"scf.for %M_it{k} = [%M_c0 to %M_it{k}_n" in t
    return t.replace(f"%M_w{k} = index.add %M_b{k}, %M_wg : index", f"%M_w{k} = index.add %M_b{k}, %F_lt{k} : index")


def _lane_map(src, k, binds, token_expr, lane_expr, hi_expr=None):
    """An element-wise one-workgroup-per-token kernel (gen_hc act / mix) with its token and lane ids replaced: token and
    lane become per-lane values computed in the caller (%F_tok{k}, %F_ln{k}), and optionally the column loop runs once
    (hi = first + 1). The body text (every arithmetic op) is unchanged."""
    name, params, body = _split(src)
    pre = ""
    for p, ty in params:
        a = binds[p[1:]]
        if isinstance(a, tuple):
            pre += f"  %p{k}_{p[1:]} = index.constant {a[1]} : index\n"
    b = {p[1:]: v for p, v in [(p, binds[p[1:]]) for p, _ in params] if not isinstance(v, tuple)}
    body = body.replace("kernel.workgroup.id<x> : index", "index.add %VTOK, %M_c0 : index")
    body = re.sub(r"(%lane) = index\.assume %lane_id \[range\(%lane_id, 0, 255\)\] : index", r"\1 = index.add %lane_id, %M_c0 : index", body)
    body = body.replace("kernel.workitem.id<x> : index", "index.add %VLANE, %M_c0 : index")
    if hi_expr:
        body = re.sub(r"%hi = index.constant \d+ : index", "%hi = index.add %first, %M_c1 : index", body)
    body = _rename(body, k, b).replace(f"%p{k}_VTOK", token_expr).replace(f"%p{k}_VLANE", lane_expr).replace(f"%p{k}_M_", "%M_")
    return pre + body


def hc_flow(name, src, params, nwg_info, T=4, R=256, H=2048, HC=4, pf=False):
    """Decode HC mixer (t <= T) as one dataflow launch, exact to the chain pp -> down -> act -> up -> mix:
      stage 0 (16 tickets): pp, as the chain's 16 workgroups                              -> done sync[2]
      stage 1 (R tickets): down rows, after sync[2] == 16                                  -> done sync[3]
      stage 2 (HC * H/32 tickets, one per (32-column block, stream)), after sync[3] == R:
        prologue: act for every token into LDS (hd, hdq never leave the workgroup);
        body: the up rows s*H + 32b .. +31 from the LDS activations -> hm;
        epilogue: the last of the block's HC workgroups (counter sync[128 + b]) runs mix for the block's 32 columns of every
        token (h, hq), then adds 1 to sync[4].
    src: kernel texts {pp, down, act, up, mix}; params: the launch's buffer names; nwg_info unused (grid = ticket count).
    pf: a waiting workgroup first touches its own weight rows (down: one 8704-B row; up: the block's 32 rows, 8704 B), so they
    are in L2 when its stage starts; the loads are folded into a never-taken store (sink)."""
    NB = H // 32
    n0, n1, n2 = 16, R, HC * NB
    total = n0 + n1 + n2
    t = head(name, params, total, 2048)
    t += _ticket() + f"  %F_tix = index.assume %F_tir [range(%F_tir, 0, {total - 1})] : index\n"
    t += (f"  %F_hdb = index.constant {T * R * 4} : offset\n  %F_hd = buffer.alloca<workgroup> align(16) %F_hdb : buffer\n"
          f"  %F_hqb = index.constant {T * (R + R // 32 * 8)} : offset\n  %F_hdq = buffer.alloca<workgroup> align(16) %F_hqb : buffer\n")
    tk = "%tokens_arg"
    # stage 0: pp
    t += _local_ticket(0, 0, n0) + "  scf.if %F_in0 {\n" + _indent(_local_index(0, n0), 4)
    t += _indent(_stage(0, dict(src=src["pp"], vdim="x", gmax=16, grid=("tok", 4),
                                args=dict(tokens_arg=tk, y="%y", pin="%pin", x="%x16", w="%norm", iw="%iw", hn="%hn", hq="%hnq",
                                          pout="%pout")), n0), 4)
    t += _indent(_done("s0", 2), 4) + "  }\n"
    # stage 1: down
    t += _local_ticket(1, n0, n1) + "  scf.if %F_in1 {\n" + _indent(_local_index(1, n1), 4)
    accs = []
    if pf:
        tt, a = touch("F_pd", "%wd", 8704, 1, R, 1, "%F_lt1", ind="    ")
        t += tt; accs.append(a)
    t += _indent(_await("s1", 2, n0), 4)
    t += _indent(_stage(1, dict(src=src["down"], gmax=R, args=dict(n_arg=("index", R), tokens_arg=tk, accumulate=("i32", 0),
                                                                    x="%hnq", w="%wd", y="%hdr")), n1), 4)
    t += _indent(_done("s1", 3), 4) + (sink1("F_sd", accs[0]) if pf else "") + "  }\n"
    # stage 2: act prologue + up + last-arriver mix
    t += _local_ticket(2, n0 + n1, n2) + "  scf.if %F_in2 {\n" + _indent(_local_index(2, n2), 4)
    s2 = (f"  %F_cHC = index.constant {HC} : index\n  %F_s = index.rem %F_lt2, %F_cHC : index\n  %F_bk = index.div %F_lt2, %F_cHC : index\n"
          f"  %F_us = index.constant {H // 16} : index\n  %F_ub0 = index.mul %F_s, %F_us : index\n  %F_c2 = index.constant 2 : index\n"
          "  %F_ub1 = index.mul %F_bk, %F_c2 : index\n  %F_ubase = index.add %F_ub0, %F_ub1 : index\n")
    if pf:
        s2 += "  %F_pv8 = index.mul %F_ubase, %M_c8 : index\n"
        tt, a = touch("F_pu", "%wu", 272, 2, HC * H // 2, 16, "%F_pv8", ind="  ")
        s2 += tt; accs.append(a)
    s2 += _await("s2", 3, n1)
    s2 += (  # act: 64 lanes per token, all tokens at once
           "  %F_c64 = index.constant 64 : index\n"
           "  %F_atok = index.div %M_lane, %F_c64 : index\n  %F_aln = index.rem %M_lane, %F_c64 : index\n"
           "  %F_alive = index.cmp ult, %F_atok, %M_tok : index\n  scf.if %F_alive {\n")
    s2 += _indent(_lane_map(src["act"], 20, dict(tokens_arg="%M_tok", dr="%hdr", d="%F_hd", hq="%F_hdq"), "%F_atok", "%F_aln"), 4)
    s2 += "  }\n  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    # up: ticket u -> stream s = u % HC, block b = u / HC; virtual workgroups (2 rows each) s*H/2 + 16b + 8it + slice
    up = phase_text(21, src["up"], dict(n_arg=("index", HC * H), tokens_arg="%M_tok", accumulate=("i32", 0), x="%F_hdq", w="%wu", y="%hm"),
                    "sub", "y", HC * H // 2, None, nwg=HC * H // 2 // 16)
    assert "%M_b21 = index.mul %M_it21, %M_nwg : index" in up and "%M_w21 = index.add %M_b21, %M_wg : index" in up
    up = up.replace("%M_b21 = index.mul %M_it21, %M_nwg : index", "%M_b21 = index.mul %M_it21, %M_c1 : index")
    up = up.replace("%M_w21 = index.add %M_b21, %M_wg : index", "%M_w21 = index.add %M_b21, %F_ubase : index")
    s2 += up
    # last arriver of block b runs mix
    s2 += ("  buffer.fence scope(device) ordering(release)\n  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
           "  %F_c128 = index.constant 128 : index\n  %F_bslot = index.add %F_bk, %F_c128 : index\n"
           "  scf.if %M_l0 {\n"
           f"    %F_bo = view.atomic.rmw<addi> %M_one, %M_syncv[%F_bslot] {{ordering = acq_rel, scope = device}} : i32, view<{SYNC}xi32> -> i32\n"
           "    view.store %F_bo, %F_tkv[%M_c1] : i32, view<4xi32>\n  }\n"
           "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
           "  %F_bv = view.load %F_tkv[%M_c1] : view<4xi32> -> i32\n"
           f"  %F_blast = scalar.constant {HC - 1} : i32\n  %F_isl = scalar.cmpi eq, %F_bv, %F_blast : i32\n"
           "  scf.if %F_isl {\n    buffer.fence scope(device) ordering(acquire)\n"
           # mix: lanes 0..8T-1, token = lane / 8, column lane = 8b + lane % 8 (one 32-column block, one pass)
           "    %F_mtok = index.div %M_lane, %M_c8 : index\n    %F_ml8 = index.rem %M_lane, %M_c8 : index\n"
           "    %F_mb8 = index.mul %F_bk, %M_c8 : index\n    %F_mln = index.add %F_mb8, %F_ml8 : index\n"
           "    %F_mlive = index.cmp ult, %F_mtok, %M_tok : index\n    scf.if %F_mlive {\n")
    s2 += _indent(_lane_map(src["mix"], 22, dict(tokens_arg=tk, m="%hm", hn="%hn", h="%h", hq="%hq"), "%F_mtok", "%F_mln", hi_expr=True), 6)
    s2 += "    }\n" + _indent(_done("s2", 4), 4) + "  }\n" + (sink1("F_su", accs[-1], "  ") if pf else "")
    t += _indent(s2, 4) + "  }\n"
    return t + "  kernel.return\n}\n"

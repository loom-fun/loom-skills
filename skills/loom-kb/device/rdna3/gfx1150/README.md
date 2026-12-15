# gfx1150 (Radeon 890M, Strix Point)

RDNA 3.5 APU, 16 CUs, shared LPDDR5X (120 GB/s peak). Family `rdna3` (gfx11-generic): the programs are the base target's.

- No DevLab runner: `runner.labels` is empty. Results come from a named local machine and live in `fleet/devices/gfx1150.json`
  (schema `fleet/devices/device_results.schema.json`, README there). A card shows this GPU only for a model whose entry there has data.
- Preset: reuses the default preset; `<first>-gfx1150` (`preset_suffix`) is written only when the data needs other serving settings.
- Roofline: `roofline.py --device gfx1150`: 96 GB/s MEASURED (streaming copy, 80 % of the 120 GB/s LPDDR5X-7500 peak), 23.8 TFLOP/s spec.
- `kb.py route --device gfx1150` (aliases `strix-point`, `890m`). Measured on one laptop (Ryzen AI 9 HX 375,
  32 GB LPDDR5X-7500, Ubuntu, Linux 7.0); the published programs compile and run unchanged (no new kernels).
- gfx1103 (Radeon 780M, Phoenix, RDNA 3, 12 CUs, 1024 VGPRs) runs gfx1150's packages unchanged: same programs, command and preset
  (Inkling-2-Mini measured on a Ryzen 9 7940HS, SDK 0.3.0; the only codegen difference is `s_cvt` vs `v_cvt`). One card covers both:
  `loom-fun/Inkling-2-Mini-Loom-780M-890M`, `loom-fun/Qwen4-35B-A3B-Loom-780M-890M`,
  `loom-fun/Qwen4-35B-A3B-UD-IQ4_XS-Loom-780M-890M`. gfx1103 has no KB node or fleet/devices file.

## Contents

- 1024 VGPRs per SIMD: a 768-lane workgroup above 168 VGPRs does not register
- Raising the GTT
- Elastic serving near the GTT: no automatic caches (`cache_target_bytes` 0)
- Parameter mode by SDK on a stock host (model-independent, no root)
- Serving settings (hrx-loom 0.2.0)
- Measured: Qwen3.5-4B; Qwen3.5-2B and Qwen3.5-9B

## 1024 VGPRs per SIMD: a 768-lane workgroup above 168 VGPRs does not register

gfx1150 has the 1024-VGPR register file (LLVM: no `Feature1536VGPRs`); gfx1151 has 1536. A fixed workgroup of W wave32 waves needs
W/4 resident waves per SIMD on one WGP, so 768 lanes (24 waves, 6 per SIMD) fit only at <= 168 VGPRs here (<= 256 on gfx1151). hrx-loom
refuses the whole package at registration (`AMDGPU/052 ... requires at least 6 resident waves per SIMD, but final resources admit 4`), and
loom-serve keeps running with an empty `/v1/models`: read `/v1/status` (`registration: failed`, the diagnostics). Find every offender
offline with `loom-compile llm.loom --target=amdgpu:gfx1150 --root=<export> --output=/dev/null` per kernel export; compile the same
roots for gfx1151 as the control (single-root compiles also fail on config-dependent ranges, `SUBRANGE`/`TARGET` errors, on both).
Measured (Inkling-2-Mini Strix Halo programs, SDK 0.3.0): exactly the four `g_ink_attention_flash2_far*` prefill kernels (768 lanes,
230-236 VGPRs); 512-lane workgroups (16 waves, 4 per SIMD) register: `loom-port-llm/starter/ink_far_wg512.py`, arch `inkling2`.

## Raising the GTT

A budget above the default GTT (half of RAM) needs a larger GTT: `sudo amd-ttm --set <GiB>` (Ubuntu `amd-debug-tools`; writes
`ttm pages_limit` to `/etc/modprobe.d/ttm.conf`), then reboot; `--clear` restores the default. Measured on the 32 GB laptop: 24 GiB
(`mem_info_gtt_total` 25769803776) leaves ~5 GB MemAvailable with a 25e9 server loaded; the desktop stays usable. The card's Quick
start says so for a gfx1150 budget above 14e9 (`render_card.py` `gtt_line`).

## Elastic serving near the GTT: no automatic caches (`cache_target_bytes` 0)

With the default automatic prefix/session caches (2 GiB target), a budget close to the GTT loses the model after long prompts:
Inkling-2-Mini at `--memory_bytes=25000000000` (24 GiB GTT) answered three ~32k-token prefills, then went to `registration: failed`
(`/v1/status` code 8, "model residency is waiting for capacity": parameters evicted under elastic pressure) and returned HTTP 503 to
every request until restarted. The preset's `cache_target_bytes: 0` fixes it: repeated 32k prefills on one server keep it `ready`
(decode at 32k 19.7 tok/s twice; `elastic_state_committed_bytes` ~4.6 GB). A package served only here carries it in its default preset
(fleet/devices entries' `execution` has no such key).

## Parameter mode by SDK on a stock host (model-independent, no root)

- **SDK 0.3.0 and later:** the default `--parameter_mode=file` serves with the Ubuntu default `RLIMIT_MEMLOCK` (8 MiB) and io_uring
  enabled. Measured: Inkling-2-Mini (17.6 GB) registered and answered, no `RESOURCE_EXHAUSTED` in the log. But the 16 MiB staging
  buffer's `IORING_REGISTER_BUFFERS` fails (ENOMEM) without a message and loom-serve runs it unpinned: on gfx1103 that resets the GPU
  (`MES failed to respond to msg=REMOVE_QUEUE`) on prompts above ~1k tokens. Cards for these GPUs tell users to set an unlimited memlock limit
  (`echo '* - memlock unlimited' | sudo tee /etc/security/limits.d/90-memlock.conf`, re-login; systemd units need
  `LimitMEMLOCK=infinity`). Preload is no option for
  such a package here: its host copy (the weights again in RSS) and the GTT come out of the same RAM (2 x 18.7 GB > 30 GiB).
- **hrx-loom 0.2.0:** serve with `--parameter_mode=preload`. Without it the model registers (`ready`), the first request returns an empty
  reply, the log shows `driver_failure: status=RESOURCE_EXHAUSTED(8) ... buffer pin preparation failed (12)` and the model stays
  `failed` (code 8) until restart; `direct` fails the same way. Cost of preload (Qwen3.5-4B, same machine): decode, prefill and
  4 streams within +-2 % of the default mode, +3.4 GiB RSS. Other verified fixes: `ulimit -l unlimited`, or loom-serve under
  `systemd-run --user --pty --same-dir -p SystemCallFilter=~io_uring_setup -p SystemCallErrorNumber=ENOSYS`.

**Memory budget = GTT, not 60 % of RAM.** GTT defaults to half of RAM (15.08 GiB on 32 GB). A budget above it (the Strix Halo quick start's
28e9) registers and then fails every allocation; `--pool_backing=fixed` fails at registration for a 262k-context preset. Serve elastic with
`--memory_bytes` <= GTT (14e9 on 32 GB); read it from `/sys/class/drm/card*/device/mem_info_gtt_total`.

## Serving settings (hrx-loom 0.2.0)

- Elastic backing, `--memory_bytes` = the GTT budget (14e9 on a 32 GB laptop), no extra serve flags, no new kernels.
- **Context cap per package.** 0.2.0 refuses registration when the budget cannot address one full context
  (`code 8: shared pool byte limit cannot address one model context`), so a 262k-context card needs a device preset with a smaller
  `context_capacity`: build with `LOOM_MEMORY_CAP_GIB=<GTT GiB>` (the kit fits the context to the budget; Qwen3.5-4B: 63488).
  Measured with `test_9070xt.py --memory-bytes 14000000000 --state-slab-bytes none` (largest context a fresh server completes and then
  answers correctly after): Qwen3.5-2B 262144 (native, default preset), Qwen3.5-9B 40960 (above ~41k a full-length request drops the
  connection or garbles the next answer instead of a clean 503).
- Without `--memory_bytes` the server sizes its pool to MemTotal (32.4e9), not the GTT: Qwen3.5-4B then registers at 262k,
  completes a 128k-token request and fails at ~141k with `driver_failure RESOURCE_EXHAUSTED` (GTT full); the model stays `failed`
  until restart. No OOM kill, the desktop stays usable. Do not serve budget-less on this device.
- Fit of the fleet at 14e9 (`.github/scripts/fit.py --device gfx1150 --approx`): 11 native, 18 reduced context, 22 do not fit.

## Measured (Qwen3.5-4B Q4_K_M, hrx-loom 0.2.0, served context 63488, DFlash depth 3, stock host, memlock 8 MiB: default file mode under the seccomp prefix; preload spot-checked within +-2 %)

| row | Loom | llama.cpp ROCm b1374 | llama.cpp Vulkan b12211 | Strix Halo card (Loom) |
|---|---|---|---|---|
| decode | 31.1 | 21.7 | 21.1 | 87.4 |
| decode @2k | 28.2 | 24.0 | 21.2 | 84.1 |
| decode @32k | 22.4 | 17.2 | 14.5 | 60.9 |
| prefill 1k | 996 | 703 | 608 | 2840 |
| prefill 2k | 1016 | 703 | 641 | 2906 |
| prefill 8k | 1021 | 625 | 632 | 2827 |
| prefill 16k | 1041 | 497 | 583 | 2649 |
| prefill 32k | 929 | 357 | 495 | 2369 |
| 4 streams (no drafting) | 82.3 | 74.4 | 69.4 | 223.4 |

Drafted acceptance 0.327 / 0.418 / 0.392 (decode / decode @2k / decode @32k rows). Loom leads llama.cpp ROCm by +43 % decode, +30 % at 32k, +42-160 % prefill (the gap widens with prompt length), +11 % with 4 streams. The io_uring and POSIX I/O backends give the same rows within 1-2 %.
Absolute rates are ~0.36x Strix Halo, close to the compute ratio (16/40 CUs).
Provenance and raw values: `fleet/devices/gfx1150.json`. Achieved / roofline ceiling from the stored rows: decode 0.884 / 0.822 / 0.882 (short / 2k / 32k; single-pass ceilings at 96 GB/s, Loom drafts), prefill 0.301-0.361 (1k-32k), 4 streams 0.602. The roofline evidence's `efficiency` field is a different number: roofline.py's demonstrated fraction for the metric class (EFF, the far-from-roofline guardrail), not this ratio.

## Measured: Qwen3.5-2B and Qwen3.5-9B (hrx-loom 0.2.0, elastic, `--memory_bytes=14e9`, preload; 3 sessions per row; llama.cpp ROCm b1374 / Vulkan b12211)

| row | 2B Loom | 2B ROCm | 2B Vulkan | 9B Loom (ctx 40960) | 9B ROCm | 9B Vulkan |
|---|---|---|---|---|---|---|
| decode | 63.3 | 52.1 | 55.5 | 26.1 | 16.4 | 17.6 |
| decode @32k | 48.6 | 42.5 | 43.6 | 19.0 | 13.5 | 11.6 |
| prefill 2k | 3057 | 1760 | 1703 | 699 | 449 | 400 |
| prefill 32k | 2406 | 1042 | 1320 | 613 | 301 | 339 |
| 4 streams | 224.6 | 148.0 | 152.2 | 61.1 | 48.2 | 49.7 |

9B spec acceptance 0.72; 2B has no drafter. 2B serves its native 262144 with the default preset; 9B gets `chat-gfx1150` (context 40960). Raw values and provenance: `fleet/devices/gfx1150.json`.

## Measured: Qwen4-35B-A3B (Q4_K_M, SDK 0.3.0, GTT 27 GiB, elastic `--memory_bytes=28500000000`; 3 sessions per row)

decode 28.0, decode @2k 26.4, prefill 655 / 715 / 709 / 660 (1k / 2k / 8k / 16k), 4 streams 56.6 tok/s; context 32768. The 26.8 GiB
n-gram table is streamed from the checkpoint; llama.cpp ROCm b1397 keeps the 33.5 GiB GGUF resident and does not fit in 27 GiB.
With the default ~15 GiB GTT the model does not load, and at 24 GiB 8k prompts fail. Raw values: `fleet/devices/gfx1150.json`.

## Measured: Qwen4-35B-A3B (unsloth UD-IQ4_XS, SDK 0.3.0, elastic `--memory_bytes=25000000000`; 3 sessions per row)

decode 33.7, decode @2k 40.1, prefill 631 / 704 / 673 / 632 (1k / 2k / 8k / 16k), 4 streams 66.1 tok/s; context 32768; drafter
unsloth's Q4_K `mtp-*.gguf` sidecar. A 31,027-token prompt peaks at 23.1 GiB GTT, so a 24 GiB GTT (`amd-ttm --set 24`) suffices.
Experts are IQ4_XS gate/up + Q4_K down; the hyper-connection up mixers are Q6_K and are decoded to Q8_0 at load (`hc.weights`).
llama.cpp does not fit (29.8 GiB GGUF resident), so the gate references were recorded on Strix Halo with the same GGUF; the
reference cache keys on GGUF content, so the 890M gates hit it. compare: 13 of 14 prompts; the haiku prompt diverges at a
gap-3.4 position (BF16 mixers give the same word, so not mixer rounding). Raw values: `fleet/devices/gfx1150.json`.

Data: `device.json`; decode levers measured here: `decode.md`.

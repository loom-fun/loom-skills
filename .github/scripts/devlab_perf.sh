#!/bin/bash
# One job of a DevLab performance experiment (.github/workflows/devlab-perf.yml): fetch a published loom-fun card,
# build package variants from this checkout (or another ref), and compare them with each other and with llama.cpp
# ON THIS RUNNER (runners differ from each other and from a dev machine: Loom variants are compared within one job; the baseline engines llama.cpp
# and Gufo are measured once and cached: .github/devlab/baseline_cache/, methodology rule 17, owner ruling 2026-12-06).
# This is the single source of card performance: the card variant (active wait) and llama.cpp on the same runner,
# ingested with make_info.py perf --source-kind devlab (loom-fleet reference/publish.md step 3).
#
#   [WORK=~/devlab-perf] devlab_perf.sh EXPERIMENT.json JOB_NAME
#
# EXPERIMENT.json:
#   {"card": "loom-fun/<repo>", "memory_bytes": N, "kit": "gemma4" | null, "llamacpp": "b1368",
#    "llama_spec": "matched" (default),   the llama.cpp servers' drafting = the card's own (see below); or an explicit override
#                  "--spec-type draft-dflash --spec-draft-model {drafter} ...",   ({drafter}: the card's drafter GGUF;
#                                                                     {hf:OWNER/REPO/FILE}: that Hub file, e.g. a drafter llama.cpp loads and the card doesn't ship; also in build_args)
#   Immutable external file: {hf:OWNER/REPO@40HEX/FILE#64HEXSHA256}; revision-specific cache, checksum checked on every use.
#    "jobs": [{"name": "j", "variants": [V, ...], "steps": [S, ...]}]}
#   BENCHMARK RULE (skills/loom-benchmark/reference/methodology.md): one drafting choice per model, identical on Loom and llama.cpp (ROCm, Vulkan), from
#   data/drafting_classification.json (MTP head in the GGUF > exact-model DFlash/assistant drafter > none; never ngram): "matched"
#   (the default) = that choice as llama.cpp arguments (card/matched_spec.py); Loom keeps its tuned depth, llama.cpp the drafter's
#   recommended n-max. The 1-stream rows load each engine once with it (llama@rocm.np1 / llama@vulkan.np1); streams4 follows methodology
#   rule 4 with the steps c4:card (the shipped preset), c4:nodraft (variant {"name": "nodraft", "execution": {"draft_depth": 0}}, a
#   diagnostic), llamac4@rocm and llamac4@rocm.nodraft (the same for @vulkan). A server that cannot run the drafter fails its step.
#   n-max sweep (DIAGNOSTIC, not a card input: the card uses the documented n-max or the default): llama@rocm.np1:3:-:N /
#   llama@vulkan.np1:3:-:N (and the :long form), N in 1 2 3 4 d (d = llama.cpp default); card/pick_nmax.py tabulates it.
#   "llama_spec_vulkan": a Vulkan-only override, for a drafter the Vulkan build cannot run (record it with --differs).
#   A job may override card, kit, memory_bytes, llamacpp, llamacpp_vulkan, vulkan_kv and llama_spec: one experiment can
#   measure several cards.
#   "llama_kv_vulkan": positive integer tokens per slot (or total tokens with unified KV); optional, keeps the
#   selected Vulkan slot policy and changes only its capacity when the default does not fit beside the weights.
#   "llamacpp_vulkan": "b12211": the official ggml-org Vulkan release (sha256-pinned in skills/loom-benchmark/data) that the
#   steps llama@vulkan, llamac4@vulkan and the other llama.cpp steps with @vulkan run, with the SAME llama_spec and workloads as
#   the ROCm "llamacpp" build (fetch_llamacpp.sh / llamacpp_server.sh LLAMACPP_BACKEND=vulkan). A server that cannot run a
#   setting fails its step (RESULT ... ERROR, llamacpp_start-vulkan.log): recorded as a difference, never replaced silently.
#   "vulkan_kv": "per-slot" (4 slots of 36864 tokens, no -kvu), "unified" (4 slots share one 65536-token pool, -kvu, as the ROCm
#   baseline) or "auto" (default: per-slot, except unified when the server drafts with DFlash). b12211's Vulkan backend has no
#   fused flash attention over K/V rows (the server logs "assigned to device CPU"), so with -kvu it attends the whole pool with a
#   dense mask: decode_32k and 4 streams lose 15-20 %; per-slot caches avoid it, but b12211 aborts a DFlash server with 4
#   concurrent streams on them (get_sub_batch: failed to add token). Every server argument is recorded: ingest the difference
#   with make_info.py perf --differs.
#   out/ also holds llamacpp_args-vulkan.txt (the exact server arguments), llamacpp_release-vulkan.sha256 and
#   programs_sha256.txt (the card's programs this job fetched: make_info.py perf --fetched-programs).
# Variant V: {"name": "card"}                                    the card's own programs, as published
#            {"name": "fun", "card": "loom-fun/<repo>"}              another card's published programs next to this job's card (a Strix
#                                                                    A/B of the staging package against the loom-fun one: ab / perf / textmatch)
#            {"name": "y", "card": "ORG/REPO@REV", "program_fixes": true}   those published programs with the kit's fixes of programs
#                                                                    it cannot regenerate (starter/vt_pages.py; out/program_fixes_y.log)
#            {"name": "x", "build": {"ENV": "1"}, "build_args": [...], "ref": "origin/main",
#             "execution": {"draft_depth": 3}, "double": ["llm_verify:g_head_mv", "*:g_mv_q8_0"]}
#            "context": N: the served context of a reduced-context model on the R9700 (execution context_capacity / pool_capacity N;
#            a rebuild also gets --context N --pool N); rows beyond it are refused by the server (HTTP 400) and skipped by perf.py.
#            config: generator-config overrides for a rebuild (e.g. {"layers": 12}: timing only)
#            build: build.py with these env vars (and extra flags); ref: build with that commit's starter AND its knowledge base (skills/loom-kb:
#            the choices the rebuild resolves; ab_jobs.py --base-ref/--head-ref --build writes fun/staging this way);
# SDK per variant (SDK A/B, fleet/regen.py plan --mode sdk-ab): {"sdk": "0.1.0" | "0.2.0" | "card"} on a variant = the hrx-loom the variant is
#            SERVED with. "card" (the default) = the pin of the package it serves (its llm_config.json "sdk", none = 0.1.0): ensure_sdk.sh gives
#            every distinct SDK its own root ($WORK/loom-sdk-<version>, installed once per runner) and serve.sh runs with that root's VENV, so an
#            old card on 0.1.0 and a package built from this checkout on 0.2.0 are measured in ONE job, ABBA (the steps list the order:
#            perf:fun:1 perf:staging:1 perf:staging:1 perf:fun:1 ...). out/sdk_<variant>.json = the root's loom-install.json, install_<variant>.log.
#            Job (or experiment) "sdk": the SDK of the TOOLS (build.py, perf.py, install.log = the identity ingest reads): a package built here
#            is built and stamped by it; without it the tools come from the job card's own pin. A card is always fetched with the SDK it pins.
#            The single-server `ab` step hosts all its variants in one loom-serve, so it refuses variants whose SDKs differ.
# Job "require_preset_r9700": true (r9700_jobs.py, a package with a fit-row r9700_execution): serving fails unless the card has its <first>-r9700 preset.
#            "gpu_preset": {"row": FIT_ROW, "ctx": N} (a built variant, device_jobs.py --build): the device's <first><suffix> preset is added to the
#            built model.json with card_lib.with_fit_preset (what make_info.py build --fit writes), so the job serves what the card will.
#            serve_args: extra loom-serve flags; execution: model.json overrides (every preset); double: ablation (each kernel.launch in PROGRAM matching REGEX twice).
#            {"name": "parked", "active_wait": false}: the card's programs served with the SDK's default completion wait
#            (LOOM_ACTIVE_WAIT=0 in serve.sh) instead of the active wait every other variant gets.
# Job/experiment "env": {"NAME": "value"}: environment for every step.
# Job "thinking": off (default) | on: chat_template_kwargs.enable_thinking sent to BOTH engines in every step.
# Sampled rows (methodology rule 19): "+s" after the kind of a perf, c4, llama, llamac4, vllm, vllmc4, gufoperf, gufoc4 or gufoc4d step runs
#   that step again under the model's recommended sampling (perf.py / c4_steady.py --sampling NAME, fixed seeds, the same request fields on
#   every engine), e.g. perf+s:card:3, perf+s:card:3:long, c4+s:card, llama@rocm.np1+s:3, llamac4@rocm.nodraft+s, gufoperf+s:3, gufoc4+s.
#   Its rows go to out/sampled/ under the greedy step's file names (make_info.py perf --loom-jsonl-sampled, --c4-loom-sampled ...); a sampled
#   perf step measures the decode rows only (prefill does not sample). NAME: the card's recommended sampling (model.json's first preset
#   options.sampling), else job or experiment "sampling" (sampling_setting.py's syntax, t1_p0.95_k20 = temperature 1.0, top_p 0.95,
#   top_k 20); neither: the step fails. Greedy steps (no "+s") are unchanged.
# Steps S: ab:R[:on|off][:SAMP]  every variant in ONE loom-serve (small context), ab_decode.py R interleaved rounds; SAMP: ab_decode.py
#                               --sampling list (t0,t0.7,t0.7_k20,...: the rounds once per seeded sampling setting)
#          image:R              image TTFT (image_ttft.py) of every variant in ONE loom-serve (small context), R interleaved rounds
#          perf:V:N:ctx         perf.py --decode-ctx 16000,124000 (decode_tps_16k / decode_tps_128k rows)
#          perf:V:N[:long]      V served alone with its own settings: perf.py N times (+ --long); N runs = one session (its value: the median of
#                               its samples); one run per session = perf:V:1 repeated (a round each). Job "repeat_rows": R (fast models: 3) adds --repeat-rows R
#          profile:V[:LIST]     per-kernel device time of one prefill (pf2k, pf8k) and one drafted decode (dec): V served per scenario with --print_device_statistics
#                               (the HAL's per-function dispatch statistics at shutdown), profile_requests.py + profile_stats.py: out/profile_V_<scenario>.{md,json,serve.log}
#          observe:V[:LIST]     diagnostic trace plus bounded Linux CPU/thread/wait/IO snapshots (observer; never a primary perf input)
#          timeline:V[:LIST]    the same requests with the raw HAL bundle: out/timeline_V_<scenario>.irpf (dispatch start/end ticks, host queue events)
#          trace:V[:LIST]       same diagnostic requests as profile without HAL timestamps (default: dec); observer-effect control
#          c4:V[:N]             c4_steady.py N (default 4) streams on V
#          llama:N[:long|-][:M] llama.cpp (card build + llama_spec, n-max M) perf.py N times, llama_decode.py tokens/step
#          llamac4[:M]          c4_steady.py on llama.cpp
#          (llama[@vulkan|@rocm], llamac4[@vulkan|@rocm]: the same with the Vulkan build; files perf_llamacpp-vulkan_nN.jsonl. Modifiers
#          after @backend pick the server configuration, e.g. llama@vulkan.np1:2 : .np1 one slot (Vulkan 36864 tokens, ROCm 65536;
#          no 4-stream step), .perslot (Vulkan) 4 slots of 36864, .mmap adds -lm mmap (a memory-matched column, with make_info.py perf --baseline-label, for a model whose
#          per-layer embedding table llama.cpp otherwise copies into RAM: make_info.py perf --backend rocm-mmap); files perf_llamacpp-vulkan.np1_nN.jsonl)
#          textmatch:V          text_match.py: first 50 tokens of perf.py's prompts on V, then on llama.cpp
#          consistency:V:N      consistency.py N times (NOT DETERMINISTIC / concurrent mismatch counts)
#          determinism:V:C:R    determinism.py (issue #39's script, when present)
#          coldrepeat:V[:N]     cold_repeat.py: N (default 4) fresh servers of V, each a cold ~16k-token greedy request and a warm one
#                               (resumes a prefix checkpoint); every run's text must match per kind (coldrepeat_V.jsonl)
#          admit:V[:TOKENS]     ctx_admit.py on V served alone: a prompt of TOKENS (default: its context minus the answer) is admitted or refused (admit_V*.txt)
#          vllm:N[:long]        vLLM ROCm (vllm_server.sh --install) serving the card's checkpoint, the card's drafting (job "vllm_spec" = the --speculative-config JSON), perf.py --kind vllm N times
#                               (job "vllm_max_len": --max-model-len, default the served context); perf_vllm_nN.jsonl, vllm_args_on.txt, vllm_kv_on.txt, vllm_version.txt (a card with no llama.cpp baseline)
#          vllmc4[:N]           4 streams on vLLM without drafting, N (default 3) runs of c4_steady.py: c4_vllm_nN.txt
#          gufoperf:N[:long]    Gufo (job/experiment "gufo": {"image": DOCKER_IMAGE@sha256, "model": "OWNER/REPO@REV/FILE", "draft": "OWNER/REPO@REV/FILE",
#                               "speculative": "dflash2"|"mtp" (mtp passes the draft as --mtp-model), "projector": "OWNER/REPO@REV/FILE" (--mmproj),
#                               "context": 65536}; a split GGUF names its -00001-of-N shard, the rest are fetched/mounted beside it) serving ITS OWN model through its OpenAI server (gufo serve llm, the release
#                               container under docker), perf.py --kind gufo N times (client-timed like Loom): perf_gufo.jsonl, gufo_args_on.txt,
#                               gufo_version.txt, gufo_model.txt (file + sha256), gufo_metrics_on_*.txt (its /metrics after each session: drafted acceptance)
#          gufoc4[:N]           4 streams on Gufo without drafting (--speculative off --sessions 4), N (default 3) runs of c4_steady.py: c4_gufo.txt
#          gufoc4d[:N]          4 streams on Gufo with its drafting (the job's speculative/draft, --sessions 4), N (default 3) runs: c4_gufo_drafted.txt
#                               (methodology rule 4: the card counts Gufo's faster load, make_info.py perf --c4-llama-drafted; SKIP when "speculative" is off)
# Local-machine evidence (a dev machine measuring a card at a non-default power mode, make_info.py perf --source-kind local):
#   POWER_LOG=1      out/power.tsv (epoch, package W, GPU MHz every 0.2 s from the amdgpu hwmon) and out/step_times.tsv (step, start, end);
#                    at the end power_steps.py writes out/power_steps.json (per step and per engine: median W and GHz of the busy samples).
#   MIN_MEMAVAIL_GB=N  refuse to start any server while MemAvailable is below N GB (a 27B server next to a leftover one OOMs a 128 GB machine).
#          fullctx:V[:TOKENS]   ctx_admit.py --complete: a request of ~the served context (or TOKENS) is prefilled to the end and answered (fullctx_V*.txt)
#          fullctxf:V[:TOKENS]  the same with every feature the card advertises (ctx_admit.py --features: thinking, a tool definition, the image
#                               and its question after the text; then the image question alone): fullctxf_V*.txt / fullctxf_V.json
#          cancelreuse:V[:TOKENS] cancel_reuse.py: a conversation of ~TOKENS (default 31000) tokens (a long list prompt and its greedy reply)
#                               cancelled, then a follow-up reusing its prompt cache must be answered and the server stay healthy
#                               (PASS / FAIL / INCONCLUSIVE when a reply ends before the cancel point)
#          coldcapacity:V      opt-in experiment: cold sampled memory, exact full-context completion and structured overflow rejection
#          longout:V[:N]        V served alone: one greedy request with max_tokens N (default: the served preset's max_tokens, at most 8192) is accepted and stops only
#                               at the cap (r9700_func.py --max-tokens; longout_V.json): the check of a changed max_tokens setting
#                               ; a second request with NO max_tokens must run to the served preset's max_tokens (--default-max-tokens)
#          func:V               V served alone: the functional checks the card claims (chat, tool calling, image input;
#                               r9700_func.py: the same checks as the Windows red-team harness), out/func_V.json
#          logits:V[:N]         host logits readback (loom-skills#736): V's package through the Gufo bundle (loom-gufo-extension
#                               validation/devlab/build_bundle.sh: gufo + libloom_text_embed.so with their own loader; $GUFO_BUNDLE, or job/
#                               experiment "bundle": {"url": TARBALL, "sha256": H}; the devlab-perf workflow builds it in the run for a job with "bundle": {"build": {...}} and sets $GUFO_BUNDLE), logits_check.py: embed_probe (argmax of every returned row ==
#                               the device's token), gufo's host-sampled logprobs vs llama.cpp (same GGUF, undrafted), greedy text unchanged by
#                               the capability; logits_V.json (gate `logits`, make_info.py gates). N prompts (default 6). Without a bundle
#                               the step is "not supported" (never replaced by another path).
#          klref:SHARD|all|short  the KL accuracy gate's reference (loom-kb topic benchmark): llama.cpp's CPU backend on the card's GGUF dequantized
#                               to f32 (kl/kl_job.sh ref), data/kl/shardN.txt at KL_CTX (2048) -> out/ref_shardN.npz; short: the short-prompt set
#                               (data/kl/short_prompts.json under the card's chat template, llama-server on the CPU) -> out/short/; env KL_REF_GPU=1:
#                               llama.cpp ROCm instead (a stand-in, e.g. KL_CTX=8192 on every shard, "all", where the CPU cannot run the long-context kernels)
#          kl:V[:decode|prefill[:S]|short]  V's next-token distributions at the reference's positions (kl_dump through the Gufo bundle), scored:
#                               mean / p99 KL, top-1, PPL; the reference is KL_REF_DIR, else this job's klref output, else .github/devlab/kl/<card repo
#                               name> (short: its short/); a build whose scores are committed there (scores/, by pkg_hash) is not scored again
#          klllama[:LABEL[:short]]  llama.cpp ROCm (the card's build) scored the same way; env KL_LLAMA_ARGS: its other legitimate numerics
#          klverdict:V[:B]      the KL gate: V vs B (default the job's card; in an A/B the live card) on the committed f32 reference and its
#                               reference.json (tolerances, llama.cpp's worst setting, baseline); needs kl:X:decode, kl:X:prefill and, with a
#                               short set, kl:X:short for X = V and B first; exports KL_VERDICT, so a later gates step runs the `kl` gate and may
#                               record covered divergences as KL-INFO
#          gufo:V               Gufo conformance on V's package served with --loom-logits=on (validation/devlab/run_conformance.sh: conformance.py
#                               --logits + gufo's logits_check.py); conformance_V.json (gate `gufo`), the raw files in out/gufo_V/
#          vllmdet:V            (safetensors card, or env REFERENCE_CHECKPOINT=ORG/REPO on a GGUF card) vLLM's run-to-run determinism: the dev golden set recorded twice
#          gates:V:LEVEL        with a safetensors card (llm_config source.kind) or REFERENCE_CHECKPOINT the reference is vLLM (scripts/vllm_reference.md), not llama.cpp
#          ktest:V              make_kernel_tests.py + run_kernel_tests.sh with V's kit
#          vtest:V[:HxW]        the image tower (a package with image input): starter/vision/tests (encoder kernels vs NumPy), then the whole encoder
#                               at HxW pixels (default 320x224) on the package's weights (a safetensors package: the checkpoint's own tensors) vs
#                               ref_vit.py, every output within 1.0 + 3 % of the reference; vtest_V.log, vtest_encoder_V.log
#          gates:V:LEVEL        gates.sh against llama.cpp
#            "elastic": true (variant): serve with --memory_bytes (the elastic state backing) on any GPU, instead of the device's card serve_args
#            (Strix Halo and the R9700: --pool_backing=fixed, no --memory_bytes; added to every variant that brings no serve_args with --pool_backing
#            and no memory_bytes of its own). The single-server `ab` step is always elastic (several models share one budget).
# Job "group": "NAME": the workflow runs the jobs of one group one after another on ONE runner (same runner kind), so they share the
#   card download (fetch_card reuses WORK/_card); without it every job takes its own runner and downloads the card again (median
#   2 min, 26 min for a 104 GB card; Nov 21 - Dec 5 2026: 23 % of all DevLab runner time was card downloads). Keep jobs apart only
#   when they must land on different runners (ab_jobs.py --replicas). A group's artifact is devlab-perf-GROUP with one JOB/out/ per
#   job: fleet/regen.py and other readers of devlab-perf-JOB do not read it, so do not group jobs those tools consume.
# Runner: "runner": "strix" (default) | "r9700" on the experiment or a job picks the DevLab runner (workflow runs-on). On the
#   R9700 (gfx1201, 32 GB VRAM, 31 GB host RAM, no HIP headers, no Vulkan loader) this script installs libvulkan1 +
#   mesa-vulkan-drivers (sudo -n apt-get), sets LOOM_MEMORY_CAP_GIB=34 (the budget is VRAM there, not host RAM: memcheck.sh
#   would otherwise refuse anything above 60 % of the host's RAM) and clamps memory_bytes to 34000000000, the R9700 pool the card's Quick start states (card_lib.GPUS; override with
#   "memory_bytes_r9700" on the job/experiment: the per-model budget from fit/verdict.json). llama.cpp ROCm = lemonade's
#   gfx120X build (fetch_llamacpp.sh finds it), Vulkan = b12211. A registration failure of a package (today: WMMA kernels
#   before the gfx12 twins land) ends that step at once as ERROR with the first diagnostics in the log.
#
# KERNEL TEST ON THE R9700 (copy into .github/devlab/perf.json on your branch, label your PR devlab-perf; the dual-target
# twins K_rdna4 run on gfx12 through run_kernel_tests.sh once the package carries them; "build": {} rebuilds the package from
# this branch with the card's own settings; a job that only tests kernels sets "kit" to the model's kit or null):
#   {"card": "loom-fun/unsloth-Qwen3-0.6B-loom", "memory_bytes": 34000000000, "kit": null, "llamacpp": "b1375",
#    "runner": "r9700",
#    "jobs": [{"name": "ktest-r9700", "variants": [{"name": "dual", "build": {}}], "steps": ["ktest:dual"]}]}
#   result: "PASS (N/N passed; M skipped)" in summary.json; per-case lines in ktest_dual.log (artifact devlab-perf-ktest-r9700).
#   Add "LOOM_RDNA4": "1" to the variant's build env when the branch's default is off; steps "perf:dual:1" / "c4:dual" time the
#   rebuilt package on the R9700 and "llama@vulkan.np1:1" / "llamac4" run the baselines on the same runner.
# Writes WORK/<job>/out (summary.json, *.jsonl, *.log). Every server it starts is stopped at exit.
set -uo pipefail
exp=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); job=${2:?usage: devlab_perf.sh EXPERIMENT.json JOB}
here=$(cd "$(dirname "$0")/../.." && pwd); SK=$here/skills
export LOOM_KB_ROOT=${LOOM_KB_ROOT:-$SK/loom-kb}   # kits copied out of the skills tree (ktest, --build) resolve choices from this checkout's knowledge base
B=$SK/loom-benchmark/scripts; SV=$SK/loom-setup/scripts
WORK=${WORK:-$HOME/devlab-perf}; mkdir -p "$WORK"; WORK=$(cd "$WORK" && pwd)
D=$WORK/$job; out=$D/out; rm -rf "$D"; mkdir -p "$out"
export LOOM_SERVE_STATE=$D/state LLAMACPP_STATE=$D/llstate PYTHONDONTWRITEBYTECODE=1
PORT=${LOOM_PORT:-8161}; LLAMA_PORT=${LLAMA_PORT:-8131}; url=http://127.0.0.1:$PORT; lurl=http://127.0.0.1:$LLAMA_PORT
t0=$(date +%s); step() { echo "== $* ($(date +%T), +$(( $(date +%s) - t0 ))s)"; }
q() { python3 -c "import json,sys; e=json.load(open('$exp')); j=next(j for j in e['jobs'] if j['name']=='$job'); $1"; }
qv() { python3 -c "import json,sys; e=json.load(open('$exp')); j=next(j for j in e['jobs'] if j['name']=='$job'); v=next(v for v in j['variants'] if v['name']=='$1'); $2"; }
# a card reference is ORG/REPO or ORG/REPO@REV (job "card" and variant "card"): REV pins the commit fetched instead of main
repo_ref=$(q "print(j.get('card') or e['card'])"); repo=${repo_ref%@*}; mem=$(q "print(j.get('memory_bytes') or e['memory_bytes'])")
kit=$(q "print((j['kit'] if 'kit' in j else e.get('kit')) or '-')"); tag=$(q "print(j.get('llamacpp') or e.get('llamacpp') or '-')"); variants=$(q "print(' '.join(v['name'] for v in j['variants']))")
steps=$(q "print(' '.join(j['steps']))")
uplift=$(q "print(int(j.get('uplift') is True))")
carried=$(q "print(int(j.get('carried') is True))")   # an uplift of a package from a kit not in this repo (fleet/carried.json)
vtag=$(q "print(j.get('llamacpp_vulkan') or e.get('llamacpp_vulkan') or '-')")
vkv=$(q "print(j.get('vulkan_kv') or e.get('vulkan_kv') or 'auto')")
lkv=$(q "print(j.get('llama_kv_rocm') or '')")   # ROCm llama.cpp KV pool tokens when 65536 does not fit the GPU (r9700_jobs.py sets it)
lvkv=$(q "v=j.get('llama_kv_vulkan'); assert v is None or (type(v) is int and v > 0), 'llama_kv_vulkan must be a positive integer'; print(v if v is not None else '')") || exit 1
# "repeat_rows": 3 on a job (a fast model, published decode > 100 tok/s: methodology rule 5): every perf.py run measures decode_2k,
# decode_32k and prefill_8k that many times (perf.py --repeat-rows); a session's value is the median of its samples
rrows=$(q "print(j.get('repeat_rows') or e.get('repeat_rows') or 1)")
# "prompts_2k": N on a job (a slow model, published decode < 20 tok/s: methodology rule 5, card_lib.prompts_2k): every perf.py run of every
# engine decodes N decode_2k prompts (perf.py --prompts-2k) instead of prompt_set.PERF_2K_PROMPTS; rows and cache keys name it ("p4-2k2")
p2k=$(q "print(j.get('prompts_2k') or e.get('prompts_2k') or '')")
RUNNER=$(q "print(j.get('runner') or e.get('runner') or 'strix')")
# "env": {"NAME": "value"} on the experiment or a job: exported for every step (gates.sh switches; the job's wins)
eval "$(q "import shlex; print('\n'.join(f'export {k}={shlex.quote(str(v))}' for k, v in {**(e.get('env') or {}), **(j.get('env') or {})}.items()))")"
# a runner other than strix is a device with its own memory pool (the registry's device.json: skills/loom-kb, runner_device.py): RDEV is its
# device key, RPOOL its memory_bytes, RSUF its preset suffix; the job's "memory_bytes_<runner>" / "require_preset_<runner>" are keyed by the runner
RDEV=""; RPOOL=0; RSUF=-
if [ "$RUNNER" != strix ]; then
  read -r RDEV RPOOL RSUF < <(python3 -I "$here/.github/scripts/runner_device.py" "$RUNNER") || { echo "unknown runner $RUNNER"; exit 1; }
fi
if [ -n "$RDEV" ]; then
  rm9=$(q "print(j.get('memory_bytes_$RUNNER') or e.get('memory_bytes_$RUNNER') or '')")
  if [ -n "$rm9" ]; then mem=$rm9; elif [ "$RPOOL" -gt 0 ] && [ "$mem" -gt "$RPOOL" ]; then echo "$RUNNER: memory_bytes $mem clamped to $RPOOL (the $RDEV pool, card_lib.GPUS)"; mem=$RPOOL; fi
  export LOOM_MEMORY_CAP_GIB=${LOOM_MEMORY_CAP_GIB:-$((RPOOL / 1000000000))}   # the budget lives in VRAM: memcheck.sh's 60 %-of-host-RAM rule does not apply
  if ! ldconfig -p 2>/dev/null | grep -q 'libvulkan\.so\.1' || ! ls /usr/share/vulkan/icd.d/radeon_icd*.json >/dev/null 2>&1; then
    { sudo -n apt-get install -y libvulkan1 mesa-vulkan-drivers || { sudo -n apt-get update -qq && sudo -n apt-get install -y libvulkan1 mesa-vulkan-drivers; }; } >/dev/null 2>&1 \
      || echo "WARNING: could not install libvulkan1 mesa-vulkan-drivers (the @vulkan steps will fail)"
  fi
fi
BK=rocm; bkt=-   # the llama.cpp backend of the step running (set by the "@vulkan" suffix) and its file-name infix
echo "job $job: variants $variants; steps $steps; runner $RUNNER $(hostname); memory_bytes $mem"
hostname > "$out/runner.txt"
# the host limits the default parameter mode's io_uring staging depends on (a stock 8 MiB RLIMIT_MEMLOCK fails its buffer pins: device READMEs)
echo "memlock $(ulimit -l) KiB; io_uring_disabled $(cat /proc/sys/kernel/io_uring_disabled 2>/dev/null || echo n/a); kernel $(uname -r)" | tee "$out/host_io.txt"

VPORT=${VLLM_PORT:-8132}; vurl=http://127.0.0.1:$VPORT; vpid=$D/vllm-$VPORT.pid
vllm_down() {   # stop the vLLM OpenAI server this job started (its process group: the API server and its EngineCore child)
  [ -f "$vpid" ] || return 0
  local p; p=$(cat "$vpid"); kill -- -"$p" 2>/dev/null || kill "$p" 2>/dev/null
  for _ in $(seq 120); do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done
  kill -9 -- -"$p" 2>/dev/null; rm -f "$vpid"
  # the recorded pid can be a launcher that already exited (the final MXFP4 card job: the spec-on server kept answering for 180 s after vllm_down, and the
  # no-draft c4 row failed): stop whatever serves this port by its command line, then the engine core it leaves behind
  pkill -TERM -f "vllm.entrypoints.openai.api_server.*--port $VPORT( |\$)" 2>/dev/null
  for _ in $(seq 60); do curl -sf "$vurl/v1/models" >/dev/null 2>&1 || break; sleep 1; done
  pkill -9 -f "vllm.entrypoints.openai.api_server.*--port $VPORT( |\$)" 2>/dev/null; pkill -9 -f "VLLM::EngineCore" 2>/dev/null
  return 0
}
GPORT=${GUFO_PORT:-8133}; gurl=http://127.0.0.1:$GPORT; GCONT=gufo-$job-$$
gufo_down() {   # stop the Gufo container this job started (docker), and wait until its port is closed
  [ -n "${GUFO_MODE:-}" ] || return 0
  docker rm -f "$GCONT" >/dev/null 2>&1
  for _ in $(seq 60); do curl -sf "$gurl/v1/models" >/dev/null 2>&1 || break; sleep 1; done
  GUFO_MODE=; return 0
}
mem_guard() {   # mem_guard WHAT: MIN_MEMAVAIL_GB (default 0: off) GB of MemAvailable before a server starts
  local need=${MIN_MEMAVAIL_GB:-0} avail; [ "$need" -gt 0 ] || return 0
  for _ in $(seq 60); do
    avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$avail" -ge "$need" ] && { echo "MemAvailable ${avail} GB before $1" >> "$out/memavail.txt"; return 0; }
    sleep 2
  done
  echo "FAIL: MemAvailable ${avail} GB < $need GB before $1" | tee -a "$out/memavail.txt"; return 1
}
cleanup() {
  coldcapacity_stop
  vllm_down
  gufo_down
  [ -n "${PLOG_PID:-}" ] && kill "$PLOG_PID" 2>/dev/null
  for f in "$LOOM_SERVE_STATE"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done
  "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1; VLLM_STATE=$D/vllm-state "$B/vllm_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1
  cp "$D"/vllm-state/vllm-*.{log,mem} "$out/" 2>/dev/null
  cp "$LOOM_SERVE_STATE"/*.log "$LLAMACPP_STATE"/*.log "$LLAMACPP_STATE"/*.mem "$out/" 2>/dev/null   # *.mem: MemAvailable/RssAnon of llama-server
  echo "devlab_perf.sh: servers stopped"
}
trap cleanup EXIT

coldcapacity_stop() {
  if [ -n "${CAPACITY_MONITOR_PID:-}" ]; then
    touch "$CAPACITY_MONITOR_DIR/monitor.stop"
    wait "$CAPACITY_MONITOR_PID" || true
    CAPACITY_MONITOR_PID=""
  fi
}

# 1. Loom SDK + tools venv: the SDK the card pins in its llm_config.json (ensure_sdk.sh), else the default
step "Loom SDK"
curl -fsSL --retry 3 "https://huggingface.co/$repo/resolve/$([[ $repo_ref == *@* ]] && echo "${repo_ref#*@}" || echo main)/llm_config.json" -o "$out/llm_config.json" || { echo "FAIL: no llm_config.json in $repo"; exit 1; }
ROOT_BASE=${LOOM_ROOT:-$WORK/loom}
root=$("$SV/ensure_sdk.sh" "$ROOT_BASE" "$out/llm_config.json" 2> "$out/install.log") || { tail "$out/install.log"; exit 1; }   # the job card's own SDK (loom-fetch of the card)
# Explicit CI pins contain a colon, which uv rejects in a venv path (PATH separator).
# Keep the selector intact for installation and normalize only the directory name.
# job "sdk": the tools' SDK differs from the card's pin (an old card on 0.1.0 next to a package built here on 0.2.0): install.log is that SDK's
jsdk=$(q "print(j.get('sdk') or e.get('sdk') or 'card')"); troot=$root
if [ "$jsdk" != card ]; then
  troot=$(LOOM_VERSION=$jsdk "$SV/ensure_sdk.sh" "$WORK/loom-sdk-${jsdk//:/-}" "" 2> "$out/install.log") || { tail "$out/install.log"; echo "FAIL: SDK $jsdk"; exit 1; }
fi
export LOOM_ROOT=$troot VENV=$troot/.venv; T=$troot/.tools/bin/python
echo "SDK roots: tools $troot (job sdk $jsdk); job card $root"
declare -A SDKROOT
sdk_root() {   # sdk_root VARIANT -> SDKR = the root of the SDK the variant is served with (variant "sdk"; "card" = the pin of its package, a built package = the tools' SDK)
  local v=$1 s r; SDKR=
  [ -n "${SDKROOT[$v]:-}" ] && { SDKR=${SDKROOT[$v]}; return 0; }
  s=$(qv "$v" "print(v.get('sdk') or 'card')")
  if [ "$s" != card ]; then r=$(LOOM_VERSION=$s "$SV/ensure_sdk.sh" "$WORK/loom-sdk-${s//:/-}" "" 2> "$out/install_$v.log") || { tail -5 "$out/install_$v.log" >&2; return 1; }
  elif [ "$(qv "$v" "print('build' in v)")" = True ]; then r=$troot
  else r=$("$SV/ensure_sdk.sh" "$ROOT_BASE" "$D/$v/pkg/llm_config.json" 2> "$out/install_$v.log") || { tail -5 "$out/install_$v.log" >&2; return 1; }; fi
  SDKROOT[$v]=$r; SDKR=$r; cp "$r/loom-install.json" "$out/sdk_$v.json" 2>/dev/null
  echo "variant $v: SDK $s -> root $r ($(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('hrx_loom'), d.get('source'), str(d.get('hrx_system_sha'))[:12])" "$r/loom-install.json" 2>/dev/null))"
}

# 2. The card (fetched once per runner and card)
fetch_card() {   # fetch_card REF -> sets CARD_DIR, CARD_BASE, CARD_REV: the card's files at one commit (REF = ORG/REPO[@REV]; a variant "card": REF fetches another card)
  local ref=$1 r=${1%@*} want=main rv bs
  [[ $ref == *@* ]] && want=${ref#*@}   # pinned: that revision instead of main (an old published revision, or a commit of the staging card)
  CARD_DIR=$WORK/_card/${r//\//_}; rv=$(curl -fsS --retry 3 "https://huggingface.co/api/models/$r/revision/$want" | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])') || rv=$want
  [ "$want" = main ] || CARD_DIR=${CARD_DIR}@${rv:0:12}   # a pinned card has its own directory next to the same card at main
  # the files are fetched at one commit (resolve/main can serve an older revision for a while after a publish), and a card
  # directory left by an earlier job on this runner is reused only when it holds that commit
  bs=https://huggingface.co/$r/resolve/$rv; CARD_BASE=$bs; CARD_REV=$rv
  # FETCH_ALL_PARAMS=1 (a job that rebuilds a variant): the preset fetched also gets the parameter files of every other program set
  # (one preset per set). A rebuild builds every set: the default set on an R9700 runner (the image projector of a card whose
  # published R9700 set had no image programs), and the R9700 set on a Strix Halo runner (its own MTP sidecar GGUF)
  local mark=$rv cur; [ "${FETCH_ALL_PARAMS:-0}" = 1 ] && mark="$rv allsets"; cur=$(cat "$CARD_DIR/.fetched" 2>/dev/null)
  if [ "$rv" = main ] || { [ "$cur" != "$mark" ] && [ "$cur" != "$rv allsets" ]; }; then
    step "fetch $r"; rm -rf "$CARD_DIR" "$CARD_DIR.all" "$WORK/fetch-cache" "$WORK/hf-home"   # a fetch-cache left by a job that stopped mid-fetch
    # Card directories of earlier jobs stay on the runner for reuse; a big card (Flash-Next: 104 GB, fetched into a cache then
    # copied = twice that while it installs) fails with ENOSPC behind them. Evict other cards, least recently fetched first,
    # until FETCH_FREE_GB (default 240) are free.
    need=$(( ${FETCH_FREE_GB:-240} * 1024 * 1024 ))
    for old in $(ls -dtr "$WORK"/_card/*/ 2>/dev/null); do
      [ "$(df -Pk "$WORK" | awk 'NR == 2 {print $4}')" -ge "$need" ] && break
      case " ${CARDS_THIS_JOB:-} $CARD_DIR " in *" ${old%/} "*) continue;; esac   # never a card this job uses
      { echo "evict ${old%/} (free $(df -Ph "$WORK" | awk 'NR == 2 {print $4}'))"; rm -rf "${old%/}"; }
    done
    df -Ph "$WORK" | awk 'NR == 2 {print "free before fetch: " $4}'
    # a card with several presets (the R9700's `<first>-r9700`) needs one named: install the first (the default), then add the others' blocks
    # to the installed model.json (same variant and programs, so they only name other execution settings): both can then be served
    curl -fsSL --retry 3 "$bs/model.json" -o "$out/model_card.json" || { echo "FAIL: no model.json in $r"; exit 1; }
    # a device preset with its own program set (model.json "programs", e.g. chat-r9700 -> program/rdna4/) is the one fetched on its device
    pf=$(python3 -c "import json,sys; p=json.load(open(sys.argv[1]))['presets']; f=next(iter(p)); d=f+sys.argv[2]; print('--preset=' + (d if d in p and p[d].get('programs') != p[f].get('programs') else f) if len(p) > 1 else '')" "$out/model_card.json" "$RSUF")
    # LOCAL_HF_CACHE=1 (a dev machine, not a runner): the weights come from (and stay shared with) the user's own HF cache,
    # never a second download or copy of a multi-GB GGUF
    # On a runner the download cache and the card live on one filesystem: `auto` hardlinks the weights into the card (one copy on
    # disk; a 104 GB card fetched with `copy` needed ~210 GB and failed with ENOSPC on hosts with 184 GB free), and the cache is
    # then removed below. A shared file that fell back to a symlink into the cache is copied before that.
    if [ "${LOCAL_HF_CACHE:-0}" = 1 ]; then hfh=${HF_HOME:-$HOME/.cache/huggingface}; mat=share; else hfh=$WORK/hf-home; mat=${FETCH_MATERIALIZE:-auto}; fi
    HF_HOME="$hfh" HF_HUB_CACHE="$hfh/hub" "$root/.venv/bin/loom-fetch" "$bs/model.json" $pf --no-input --materialize=$mat --cache "$WORK/fetch-cache" --output="$CARD_DIR" > "$out/fetch.log" 2>&1 || { tail "$out/fetch.log"; echo "FAIL: loom-fetch $r"; exit 1; }
    [ -z "$pf" ] || python3 - "$out/model_card.json" "$CARD_DIR/model.json" <<'EOF' || exit 1
import json, sys
src, dst = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
for n, p in src["presets"].items():
    if n not in dst["presets"] and p["variant"] in dst["variants"] and p["programs"] in dst["programs"]:
        dst["presets"][n] = p   # a preset of another program set is not installed (another device's)
json.dump(dst, open(sys.argv[2], "w"), indent=1)
print("presets:", list(dst["presets"]))
EOF
    if [ -n "$pf" ] && [ "$mark" != "$rv" ]; then   # the other program sets' parameter files too (the HF cache above still holds the shared GGUFs)
      ops=$(python3 -c "import json,sys; p=json.load(open(sys.argv[1]))['presets']; got=p[sys.argv[2]].get('programs'); seen={got}
for n, v in p.items():
    if v.get('programs') not in seen: seen.add(v.get('programs')); print(n)" "$out/model_card.json" "${pf#--preset=}") || { echo "FAIL: the program sets of $r"; exit 1; }
      for op in $ops; do
        HF_HOME="$hfh" HF_HUB_CACHE="$hfh/hub" "$root/.venv/bin/loom-fetch" "$bs/model.json" --preset="$op" --no-input --materialize=$mat --cache "$WORK/fetch-cache" --output="$CARD_DIR.all" > "$out/fetch_all_$op.log" 2>&1 || { tail "$out/fetch_all_$op.log"; echo "FAIL: loom-fetch $r (preset $op)"; exit 1; }
        for f in "$CARD_DIR.all"/parameter/*; do
          [ -e "$CARD_DIR/parameter/$(basename "$f")" ] || { { ln "$f" "$CARD_DIR/parameter/" 2>/dev/null || cp -P "$f" "$CARD_DIR/parameter/"; } && echo "added $(basename "$f") (preset $op)"; } || exit 1
        done
        rm -rf "$CARD_DIR.all"
      done
    fi
    curl -fsSL --retry 3 "$bs/llm_config.json" -o "$CARD_DIR/llm_config.json" || exit 1
    [ -e "$CARD_DIR/llm_config_r9700.json" ] || curl -fsSL --retry 3 "$bs/llm_config_r9700.json" -o "$CARD_DIR/llm_config_r9700.json" 2>/dev/null || rm -f "$CARD_DIR/llm_config_r9700.json"   # a card's R9700 program set config (absent on most cards)
    if [ "${LOCAL_HF_CACHE:-0}" != 1 ]; then
      find "$CARD_DIR" -type l | while read -r l; do
        t=$(readlink -f "$l"); case "$t" in "$WORK/fetch-cache"/*|"$WORK/hf-home"/*) cp --remove-destination "$t" "$l" || exit 1;; esac
      done || { echo "FAIL: materializing $r's shared files"; exit 1; }
    fi
    rm -rf "$WORK/fetch-cache" "$WORK/hf-home"; echo "$mark" > "$CARD_DIR/.fetched"
  fi
  CARDS_THIS_JOB="${CARDS_THIS_JOB:-} $CARD_DIR"
}
FETCH_ALL_PARAMS=$(q "print(int(any('build' in v for v in j['variants'])))") fetch_card "$repo_ref"; card=$CARD_DIR; base=$CARD_BASE
echo "$repo@$CARD_REV" > "$out/card_revision.txt"   # the commit of the job's card this job fetched (a pinned REV resolved to the full sha)
python3 - "$card" <<'EOF' || { echo "FAIL: the fetched card's model.json and llm_config.json disagree (a stale fetch?)"; exit 1; }
import json, os, sys
m = json.load(open(os.path.join(sys.argv[1], "model.json"))); c = json.load(open(os.path.join(sys.argv[1], "llm_config.json")))
first = next(iter(m["presets"]))   # a device preset (<first>-r9700) serves its own program set, whose config is llm_config_r9700.json
dev = os.path.join(sys.argv[1], "llm_config_" + first.rsplit("-", 1)[-1] + ".json") if "-" in first else ""
if dev and os.path.exists(dev):
    c = json.load(open(dev))
depth = m["presets"][first]["execution"].get("draft_depth", 0)
want = (c.get("draft") or {}).get("depth", 0)
sys.exit(0 if depth == want else f"model.json draft_depth {depth} != llm_config.json draft depth {want}")
EOF
curl -fsSL --retry 3 "$base/model.json" -o "$out/model_card.json" || { echo "FAIL: no model.json in $repo"; exit 1; }   # the published model.json at the fetched commit (a reused card dir skips fetch_card's copy)
"$T" -c "import json, sys; sys.path.insert(0, sys.argv[1]); from card_lib import published_programs_sha256; print(published_programs_sha256(json.load(open(sys.argv[3])), sys.argv[4], sys.argv[2]))" \
  "$here/skills/loom-benchmark/scripts/card" "$card" "$out/model_card.json" "$base" > "$out/programs_sha256.txt"   # the published programs this job fetched (every program set of a multi-set package)
# build.py's config: the card's llm_config.json with its GGUFs pointed at the fetched files, plus the tensor table
"$T" - "$card" "$D/cfg.json" "$here/skills/loom-port-llm/starter" <<'EOF' || exit 1
import json, os, sys
import gguf
card, dst, starter = sys.argv[1:]
sys.path.insert(0, starter)
from formats import split_parts
c = json.load(open(os.path.join(card, "llm_config.json")))
par = lambda f: os.path.join(card, "parameter", os.path.basename(f))
if (c.get("source") or {}).get("kind") == "safetensors":   # an HF safetensors checkpoint: the tensor table from its header (HTTP range reads), the weights as fetched
    import inspect_safetensors
    src = inspect_safetensors.load_hf(c["source"]["repo"], c["source"]["revision"])
    bc = inspect_safetensors.build_config(src, drop_chat=True)
    c["tensors"] = bc["tensors"]
    for k in ("vision", "mrope"):   # the image tower is part of the config the branch's starter derives from the checkpoint
        if bc.get(k):
            c[k] = bc[k]
    c["weights"] = {"format": "safetensors", "files": [par(f) for f in c["source"]["files"]]}
else:
    c["gguf"] = par(c["gguf"])
    if c.get("vision"):
        c["vision"]["mmproj"] = par(c["vision"]["mmproj"])
    for k in ("drafter", "assistant"):
        if c.get(k) and c[k].get("gguf"):
            c[k]["gguf"] = par(c[k]["gguf"]) if os.path.exists(par(c[k]["gguf"])) else None
    # every part of a split GGUF (the later layers' tensors are in the later parts)
    c["tensors"] = {t.name: {"type": t.tensor_type.name.lower(), "shape": [int(x) for x in t.shape]} for p in split_parts(c["gguf"]) for t in gguf.GGUFReader(p).tensors}
for k in ("model_id", "draft"):
    c.pop(k, None)
json.dump(c, open(dst, "w"), indent=1)
EOF
# the reference's model: the GGUF llama.cpp loads, or (a safetensors card) the checkpoint repo vLLM loads, pinned to the card's source revision
gguf=$("$T" -c "import json; c=json.load(open('$D/cfg.json')); s=c.get('source') or {}; print(s['repo'] if s.get('kind') == 'safetensors' else c.get('gguf') or '')")
safetensors=$("$T" -c "import json; print(1 if (json.load(open('$D/cfg.json')).get('source') or {}).get('kind') == 'safetensors' else '')")
[ -n "${REFERENCE_CHECKPOINT:-}" ] && { safetensors=1; gguf=$REFERENCE_CHECKPOINT; }   # vLLM forced on a GGUF package (adapter check)
[ -n "$safetensors" ] && [ -z "${REFERENCE_CHECKPOINT:-}" ] && export VLLM_REVISION=$("$T" -c "import json; print(json.load(open('$D/cfg.json'))['source'].get('revision') or '')")
[ -n "$safetensors" ] && export VLLM_STATE=$D/vllm-state
drafter=$("$T" -I -c "
import json, os, sys
sys.path.insert(0, sys.argv[1]); from matched_spec import drafter_file
f = drafter_file(json.load(open(sys.argv[2])))   # the drafter / assistant GGUF the package ships (fetched into the card's parameter dir)
p = os.path.join(sys.argv[3], 'parameter', os.path.basename(f)) if f else ''
print(p if p and os.path.exists(p) else '')" "$here/skills/loom-benchmark/scripts/card" "$card/llm_config.json" "$card")
cardid=$("$T" -c "import json; print(json.load(open('$card/model.json'))['model']['id'])")
# the card's own build settings (model id, depth, context, pool): v0.2 kits have no --pool (the server sizes the pool); a v0.1 card's pool_capacity is not passed to them
POOLFLAG=0; grep -q -- '"--pool"' "$SK/loom-port-llm/starter/build.py" && POOLFLAG=1
cardargs=$("$T" -c "
import json; m=json.load(open('$card/model.json')); c=json.load(open('$card/llm_config.json')); ex=next(iter(m['presets'].values()))['execution']
a=['--context', str(ex['context_capacity']), *(['--pool', str(ex.get('pool_capacity') or ex['context_capacity'])] if '$POOLFLAG' == '1' else []), '--prefill', str(ex['prefill_capacity'])]
d=c.get('draft') or {}
a += (['--draft', d['kind'], '--draft-depth', str(d['depth'])] if d.get('kind') else [])
print(' '.join(a))")

slug_arg() {   # slug_arg BUILD_PY CARD_REPO -> "--slug <repo name>" when that build.py takes one (a kit without it has no slug-matched choices), else nothing
  grep -q -- '"--slug"' "$1" && echo "--slug ${2##*/}"
  return 0
}
hf_sub() {   # {hf:OWNER/REPO/FILE}, or immutable {hf:OWNER/REPO@40HEX/FILE#64HEXSHA256}; pinned cache bytes are always verified
  local t=$1 h
  for h in $(echo "$t" | grep -oE '\{hf:[^}]+\}' | sort -u); do
    local f=${h#\{hf:}; f=${f%\}}; local dst=$WORK/hf/$f r=${f%/*}
    if [[ "$r" == *@* || "$f" == *#* ]]; then
      local rev name digest actual part
      if [[ ! "$f" =~ ^([A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*)@([0-9a-f]{40})/([A-Za-z0-9][A-Za-z0-9_.-]*)#([0-9a-f]{64})$ ]]; then
        echo "FAIL: invalid pinned HF marker (need OWNER/REPO@40HEX/FILE#64HEXSHA256): $f" >&2; return 1
      fi
      r=${BASH_REMATCH[1]}; rev=${BASH_REMATCH[2]}; name=${BASH_REMATCH[3]}; digest=${BASH_REMATCH[4]}
      dst=$WORK/hf-pinned/$r/$rev/$name
      if [ ! -f "$dst" ]; then
        mkdir -p "${dst%/*}" && part=$(mktemp "$dst.part.XXXXXX") || return 1
        curl -fsSL --retry 3 ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} \
          "https://huggingface.co/$r/resolve/$rev/$name" -o "$part" || { rm -f "$part"; echo "FAIL: fetch $f" >&2; return 1; }
        actual=$(sha256sum "$part") || { rm -f "$part"; return 1; }
        if [ "${actual%% *}" != "$digest" ]; then
          rm -f "$part"; echo "FAIL: checksum mismatch for pinned HF download $f" >&2; return 1
        fi
        mv "$part" "$dst" || return 1
      else
        actual=$(sha256sum "$dst") || return 1
        [ "${actual%% *}" = "$digest" ] || { echo "FAIL: checksum mismatch for pinned HF cache $f" >&2; return 1; }
      fi
      t=${t//"$h"/$dst}; continue
    fi
    [ -f "$dst" ] || { mkdir -p "${dst%/*}" && curl -fsSL --retry 3 ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} \
      "https://huggingface.co/$(echo "$f" | cut -d/ -f1-2)/resolve/main/$(echo "$f" | cut -d/ -f3-)" -o "$dst.part" && mv "$dst.part" "$dst"; } || { echo "FAIL: fetch $f" >&2; return 1; }
    t=${t//"$h"/$dst}
  done
  printf '%s\n' "$t"
}
# 3. Packages: D/<variant>/pkg (+ D/<variant>/kit for kernel tests)
declare -A KIT KBV
kit_for() {   # kit_for VARIANT REF -> builds D/<variant>/kit from REF's starter (or this checkout); KBV[v]: REF's knowledge base (the build resolves its choices from it)
  local v=$1 ref=$2 PL=$SK/loom-port-llm
  if [ -n "$ref" ]; then
    git -C "$here" fetch -q origin "${ref#origin/}" 2>/dev/null
    rm -rf "$D/$v/src"; mkdir -p "$D/$v/src"
    git -C "$here" archive "$ref" skills/loom-port-llm skills/loom-kb skills/loom-setup | tar -x -C "$D/$v/src" || { echo "FAIL: no $ref"; return 1; }
    PL=$D/$v/src/skills/loom-port-llm; KBV[$v]=$D/$v/src/skills/loom-kb; echo "starter from $ref ($(git -C "$here" log -1 --format=%h:%s "$ref" | cut -c1-80))"
  fi
  if [ "$kit" != - ]; then "$PL/reference/apply_example.sh" "$kit" "$D/$v/kit" | tail -1 >/dev/null || return 1
  else cp -r "$PL/starter" "$D/$v/kit" && "$T" "$D/$v/kit/kit_source.py" write "$D/$v/kit" --skills-dir "$PL" || return 1; fi
  KIT[$v]=$D/$v/kit
}
for v in $variants; do
  pkg=$D/$v/pkg; mkdir -p "$D/$v"
  if [ "$(qv "$v" "print('build' in v)")" = True ]; then
    kit_for "$v" "$(qv "$v" "print(v.get('ref') or '')")" || exit 1
    extra=$(qv "$v" "print(' '.join(v.get('build_args') or []) + (f\" --context {v['context']}\" + (f\" --pool {v['context']}\" if '$POOLFLAG' == '1' else '') if v.get('context') else ''))")   # "context": N = the served context of a reduced-context model (later flags win)
    extra=$(hf_sub "$extra") || exit 1   # a build_args {hf:OWNER/REPO/FILE} (a Hub drafter the card does not ship)
    envs=$(qv "$v" "print(' '.join(f'{k}={x}' for k, x in (v.get('build') or {}).items()))")
    # the card's slug (its repo name): the knowledge base's model node of the package (exec.*, the kernel choices of its format) applies to a rebuild only with it
    slugarg=$(slug_arg "${KIT[$v]}/build.py" "$repo")
    step "build $v: env $envs; build.py $slugarg $cardargs $extra"
    # "config": generator-config overrides for this variant's rebuild (e.g. {"layers": 12}: a truncated model; the step
    # time minus the layer-proportional part is the per-step fixed cost; outputs are garbage, only timing counts)
    vcfg=$(qv "$v" "print(json.dumps(v.get('config') or {}))")
    vcfg=$(hf_sub "$vcfg") || exit 1   # {hf:...} in a config value: e.g. {"assistant": {"gguf": "{hf:...}"}}, a Gemma-4 assistant the card does not ship
    "$T" - "$D/cfg.json" "$D/$v/cfg.json" "$vcfg" <<'EOF2'
import json, sys
c = json.load(open(sys.argv[1])); c.update(json.loads(sys.argv[3])); json.dump(c, open(sys.argv[2], "w"), indent=1)
EOF2
    # the package's slug (the card's repo name) selects the knowledge base's slug-matched model nodes, as fleet/build_fleet.py's canonical build does:
    # without it a model's program-level choices (e.g. Qwen3.6-35B-A3B decode.attn.kv_once.d256 on rdna4) are missing and the programs differ from the published ones
    ( cd "${KIT[$v]}" && env $envs ${KBV[$v]:+LOOM_KB_ROOT=${KBV[$v]}} "$T" build.py "$D/$v/cfg.json" "$pkg" $slugarg --tokenizer "$card/tokenizer.json" --model-id "$cardid" $cardargs $extra ) > "$out/build_$v.log" 2>&1 \
      || { tail -30 "$out/build_$v.log"; echo "FAIL: build $v"; exit 1; }
    tail -3 "$out/build_$v.log"
    if [ "$uplift" = 1 ] && [ "$(qv "$v" "print(v.get('sdk', ''))")" = "0.3.0" ]; then
      "$T" "$here/skills/loom-migrate/scripts/sdk030_proposal_counts.py" "$pkg" || exit 1
    fi
  else
    kit_for "$v" "" || exit 1
    vcard=$card; vrepo=$(qv "$v" "print(v.get('card') or '')")   # variant "card": ORG/REPO = that card's published programs (e.g. loom-fun's, next to the staging card's)
    if [ -n "$vrepo" ]; then fetch_card "$vrepo"; vcard=$CARD_DIR; echo "${vrepo%@*}@$CARD_REV" > "$out/card_revision_$v.txt"; fi
    # every program set directory (program/, and a published card's older program_r9700/ layout)
    mkdir -p "$pkg"; cp -r "$vcard"/program "$vcard"/program_* "$vcard/model.json" "$vcard/tokenizer.json" "$vcard"/*.loom "$pkg/" 2>/dev/null
    ln -sfn "$vcard/parameter" "$pkg/parameter"
    # every other data file a program input names (model.json programs.*.inputs[].data, e.g. a device program set's llm_config_r9700.json)
    "$T" -c "import json, os, shutil, sys; m = json.load(open(os.path.join(sys.argv[1], 'model.json'))); [shutil.copyfile(os.path.join(sys.argv[1], d), os.path.join(sys.argv[2], d)) for g in (m.get('programs') or {}).values() for i in g.get('inputs') or [] if isinstance(i, dict) for d in [x['path'] if isinstance(x, dict) else x for x in i.get('data') or []] if not os.path.exists(os.path.join(sys.argv[2], d)) and os.path.isfile(os.path.join(sys.argv[1], d))]" "$vcard" "$pkg" || exit 1
    "$T" - "$vcard" "$pkg" <<'EOF'
import json, os, sys
card, pkg = sys.argv[1:]
c = json.load(open(os.path.join(card, "llm_config.json")))
par = lambda f: os.path.join(card, "parameter", os.path.basename(f))
if (c.get("source") or {}).get("kind") == "safetensors":
    c["weights"] = {"format": "safetensors", "files": [par(f) for f in c["source"]["files"]]}
else:
    c["gguf"] = par(c["gguf"])
if c.get("vision") and c["vision"].get("mmproj"):   # a safetensors tower has no projector file
    c["vision"]["mmproj"] = par(c["vision"]["mmproj"])
for k in ("draft", "drafter", "assistant"):
    if isinstance(c.get(k), dict) and c[k].get("gguf"):
        c[k]["gguf"] = par(c[k]["gguf"])
json.dump(c, open(os.path.join(pkg, "llm_config.json"), "w"), indent=1)
EOF
    # "carry": true (an SDK uplift of a package the kit cannot regenerate, fleet/uplift_qualify.py): the published programs on the
    # variant's SDK, with that SDK version's mechanical program migration (skills/loom-migrate/versions)
    if [ "$(qv "$v" "print(v.get('carry') is True)")" = True ]; then
      csdk=$(qv "$v" "print(v.get('sdk', ''))")
      [ "$csdk" = "0.3.0" ] || { echo "FAIL: carried variant $v: no program migration to SDK '$csdk' (only 0.3.0: sdk030_proposal_counts.py)"; exit 1; }
      rm -rf "$pkg/program" && cp -rL "$vcard/program" "$pkg/program" || exit 1   # its own files: the card's stay as published (the baseline serves them)
      "$T" "$here/skills/loom-migrate/scripts/sdk030_proposal_counts.py" "$pkg" || { echo "FAIL: SDK 0.3.0 program migration of $v"; exit 1; }
    fi
  fi
  # "program_fixes": true (a card variant): the kit's fixes of published programs it cannot regenerate (starter/vt_pages.py)
  if [ "$(qv "$v" "print(bool(v.get('program_fixes')) and 'build' not in v)")" = True ]; then
    for f in "$pkg"/program/llm.loom "$pkg"/program/*/llm.loom; do
      [ -f "$f" ] || continue
      rm -f "$f.fix"; "$T" "${KIT[$v]}/vt_pages.py" "$f" "$f.fix" | sed "s|^|${f#"$pkg"/}: |" >> "$out/program_fixes_$v.log" || exit 1
      mv "$f.fix" "$f"
    done
    cat "$out/program_fixes_$v.log"
  fi
  # ablation: every kernel.launch in PROGRAM matching REGEX ("PROGRAM:REGEX", PROGRAM * = any) runs twice
  "$T" - "$pkg/program/llm.loom" "$(qv "$v" "print(json.dumps(v.get('double') or []))")" <<'EOF'
import json, re, sys
p, rules = sys.argv[1], [r.split(":", 1) for r in json.loads(sys.argv[2])]
if rules:
    out, prog, n = [], None, 0
    for ln in open(p).read().split("\n"):
        m = re.match(r"command\.(program\.)?def\b.*\s@(\w+)\(", ln)
        if m:
            prog = m.group(2)
        out.append(ln)
        if re.match(r"\s*(kernel\.launch @|template\.apply<@)", ln) and any(pr in ("*", prog) and re.search(rx, ln) for pr, rx in rules):
            out.append(ln); n += 1
    open(p, "w").write("\n".join(out)); print(f"ablation: doubled {n} launches")
EOF
  "$T" - "$pkg/model.json" "$(qv "$v" "print(json.dumps(v.get('execution') or {}))")" "$cardid-$v" "$(qv "$v" "print(json.dumps(v.get('cap_pool')))")" "$(qv "$v" "print(json.dumps(v.get('preset_execution')))")" \
    "$(qv "$v" "print(json.dumps(v.get('gpu_preset') if 'build' in v else None))")" "$here/skills/loom-benchmark/scripts/card" "$RDEV" "$RSUF" "$cardid" <<'EOF' || exit 1
import copy, json, sys
m = json.load(open(sys.argv[1]))
m.setdefault("model", {})["id"] = sys.argv[10]   # one served model id for every variant: a variant of another card ("card": ORG/REPO) keeps the job's id, the id every step requests
gp = json.loads(sys.argv[6])   # "gpu_preset" (device_jobs.py --build): {"row": fit row, "ctx": served context}, the preset the card will carry
if gp is not None:
    assert sys.argv[8], "gpu_preset on a runner without a device preset"
    sys.path.insert(0, sys.argv[7]); import card_lib
    m = card_lib.with_fit_preset(m, gp["row"], gp.get("ctx"), sys.argv[8]) or m   # what make_info.py build --fit writes
ex = next(iter(m["presets"].values()))["execution"]
presets = json.loads(sys.argv[5])
if presets:
    default = next(iter(m["presets"]))
    assert default in presets, f"rebuilt default preset {default!r} is absent from the published package"
    base = m["presets"][default]
    for name, execution in presets.items():
        m["presets"].setdefault(name, copy.deepcopy(base))
        target = m["presets"][name]["execution"]
        target.update({k: v for k, v in execution.items() if k != "pool_capacity" or k in target})
cap = json.loads(sys.argv[4])   # "cap_pool": N (R9700, fixed backing commits the pool eagerly): a pool above N shrinks to N, the context with it
for pr in m["presets"].values():   # the overrides apply to every preset (build.py --prefill-r9700 adds a second one)
    # a v0.2 package has no pool_capacity (the server derives the pool): an override of it is dropped there (and the served context is context_capacity)
    pr["execution"].update({k: x for k, x in json.loads(sys.argv[2]).items() if k != "pool_capacity" or "pool_capacity" in pr["execution"]})
    if cap and (pr["execution"].get("pool_capacity") or 0) > cap:
        pr["execution"]["pool_capacity"] = cap
        pr["execution"]["context_capacity"] = min(pr["execution"]["context_capacity"], cap)
json.dump(m, open(sys.argv[1], "w"), indent=1)
# a small-context copy with its own model id, for several packages in one loom-serve (ab steps); it keeps only the preset this runner
# serves (pkg_preset: the device's <first><suffix> when present, else the first), as loom-serve cannot pick one of several for a package
names = list(m["presets"]); keep = names[0] + sys.argv[9] if sys.argv[8] and names[0] + sys.argv[9] in names else names[0]
m["presets"] = {keep: m["presets"][keep]}; ex = m["presets"][keep]["execution"]
m["model"]["id"] = sys.argv[3]; ex["context_capacity"] = 16384
if "pool_capacity" in ex:   # a v0.1 card; a v0.2 card has none (the server derives the pool from --memory_bytes)
    ex["pool_capacity"] = 32768
json.dump(m, open(sys.argv[1].replace("model.json", "model_ab.json"), "w"), indent=1)
print("execution", {k: ex[k] for k in ex if k in ("draft_depth", "rows", "prefill_capacity")})
EOF
  cp "$pkg/model.json" "$out/model_$v.json"; sha256sum "$pkg"/program/*.loom > "$out/programs_$v.sha256"
  "$T" -I -c "import sys; sys.path.insert(0, sys.argv[1]); from card_lib import programs_sha256; print(programs_sha256(sys.argv[2]))" \
    "$here/skills/loom-benchmark/scripts/card" "$pkg" > "$out/programs_sha256_$v.txt" 2>/dev/null   # the aggregate hash of THIS variant's programs (a built variant's: make_info.py --fetched-programs)
done

probe_kit() {   # probe_kit V -> the LOOM_KIT whose chat_probe renders V's package as its control program does (bench_common.Package refuses
  # a kit-only call format without one): V's kit, or for a carried package (fleet/carried.json) its renderers/<call_format>
  local k=${KIT[$1]:-} cf
  if [ "$carried" = 1 ]; then
    cf=$("$T" -c "import json,sys; print((json.load(open(sys.argv[1])).get('chat') or {}).get('call_format') or '-')" "$D/$1/pkg/llm_config.json")
    [ -f "$B/renderers/$cf/chat_probe.py" ] && k=$B/renderers/$cf
  fi
  echo "$k"
}
pkg_preset() {   # pkg_preset MODEL_JSON -> the preset this runner serves ("" for a card with one preset): the R9700's <first><suffix> when it has one, else the first
  "$T" -c "import json,sys; p=list(json.load(open(sys.argv[1]))['presets']); r=p[0] + sys.argv[3]; print((r if sys.argv[2] and r in p else p[0]) if len(p) > 1 else '')" "$1" "$RDEV" "$RSUF"
}
check_registration() {
  local variant=$1 log=$out/serve_$1.out
  if ! grep -q "^FAILED perf-$variant$" "$log"; then
    return 0
  fi
  echo "REGISTRATION FAILED on $RUNNER for variant $variant (see serve_$variant.out):"
  grep -m6 -E 'AMDGPU|error|ERROR' "$log" | cut -c1-300
  if [ "$uplift" = 1 ]; then
    # This is loom-serve's terminal registration status. Further starts repeat the
    # same compile and cannot supply a paired qualification.
    printf '%s\t%s\n' "$variant" "${s:-}" > "$out/uplift_registration_failure.tsv"
    exit 2
  fi
  return 1
}
# A variant that failed to come up twice in a row (registration error, or the model did not load in 5 minutes) is not served again in
# this job: each further attempt costs the GPU up to 5 minutes and measured nothing in the run that showed it (8 retries of two
# variants = 50 min of a Flash-Next job). Its later steps are ERROR at once; the last failure's evidence stays in out/; a profiling or cold-capacity serve does not count.
declare -A loadfail=()
serve_alone() { # serve_alone VARIANT
  if [ "${loadfail[$1]:-0}" -ge 2 ]; then
    echo "serve $1: not started again (it failed to load ${loadfail[$1]} times in a row in this job; cold_first_serve_$1.* hold the last failure's evidence)"; return 1
  fi
  vllm_down; gufo_down
  for f in "$LOOM_SERVE_STATE"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done
  "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1; VLLM_STATE=$D/vllm-state "$B/vllm_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1
  local aw sa rp vmem; aw=$(qv "$1" "print(0 if v.get('active_wait') is False else 1)")
  sa=$(qv "$1" "print(' '.join(v.get('serve_args') or []))")   # "serve_args": extra loom-serve flags
  # a package with a `<first preset>-r9700` preset (build.py --prefill-r9700) serves it on the R9700, as the card's R9700 Quick start does
  rp=""; [ -n "$RDEV" ] && rp=$("$T" -c "import json,sys; p=list(json.load(open(sys.argv[1]))['presets']); print(p[0] + sys.argv[2] if p[0] + sys.argv[2] in p else p[0] if p[0].endswith(sys.argv[2]) else '')" "$D/$1/pkg/model.json" "$RSUF")   # a device preset with its own program set is installed alone (fetch_card): it is the first
  # (the job's "require_preset_r9700" covers the job's own card; a variant of another card, e.g. the old package of an A/B, has no R9700 preset unless it sets the key itself)
  if [ -z "$rp" ] && [ -n "$RDEV" ] && [ "$(qv "$1" "print(v['require_preset_$RUNNER'] if 'require_preset_$RUNNER' in v else (j.get('require_preset_$RUNNER') or '') if 'card' not in v else '')")" = True ]; then
    echo "FAIL: the card has no <first>$RSUF preset (its fit row has ${RUNNER}_execution): publish the package with it first"; return 1; fi
  # Multi-preset cards also require a name on runners without a dedicated preset.
  [ -z "$rp" ] && rp=$(pkg_preset "$D/$1/pkg/model.json")
  if [ -n "$rp" ] && [[ "$sa" != *--preset=* ]]; then sa="--preset=$rp $sa"; fi
  SERVED_PRESET=$rp; [[ "$sa" =~ --preset=([^[:space:]]+) ]] && SERVED_PRESET=${BASH_REMATCH[1]}   # gates.sh PRESET: a text-only device preset gets no projector
  vmem=$(qv "$1" "print(v.get('memory_bytes') or '$mem')")   # variant "memory_bytes": "none" with --pool_backing=fixed
  sdk_root "$1" || { echo "FAIL: SDK of variant $1"; return 1; }; local vroot=$SDKR
  # every GPU is served as its card's Quick start serves it: the registry device's card.serve_args (card_lib.GPUS "serve_args": --pool_backing=fixed on the
  # R9700 and on Strix Halo, no --memory_bytes; the R9700's elastic trim + compaction stalls the long-prefill rows, hrx-loom 0.2.0's elastic backing
  # costs Strix prefill, notes u1_rootcause), unless the variant brings its own serve_args/memory_bytes or is "elastic": true (--memory_bytes on any GPU)
  # The installed SDK controls legacy preload independently of the generator's package pin.
  local gsa
  gsa=$("$T" -I -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib; print(' '.join(card_lib.package_serve_args(sys.argv[2], sys.argv[3], card_lib.load_json(sys.argv[4]))))" "$here/skills/loom-benchmark/scripts/card" "${RDEV:-strix-halo}" "$D/$1/pkg" "$vroot/loom-install.json") \
    || { echo "FAIL: card_lib.package_serve_args(${RDEV:-strix-halo}) (the device's card serve flags)"; return 1; }
  local memneed=""
  if [ -n "$gsa" ] && [[ "$sa" != *--pool_backing=* ]] && [ "$(qv "$1" "print(bool(v.get('elastic') or v.get('memory_bytes')))")" = False ]; then
    [[ "$sa" == *--parameter_mode=* ]] && gsa=$(printf '%s\n' $gsa | grep -v -- '^--parameter_mode=' | tr '\n' ' ')   # the variant's own parameter mode wins
    sa="$gsa $sa"
    memneed=$vmem   # the elastic budget bounds what fixed backing commits: serve.sh's memcheck still guards the host (Strix memory is host RAM)
    vmem=none
  fi
  export LOOM_ROOT=$vroot VENV=$vroot/.venv   # the variant's SDK serves it (and runs gates / kernel tests on it)
  [ -n "${PROFILE_SA:-}" ] && sa="$sa $PROFILE_SA"   # the profile step: --print_device_statistics
  # VRAM still held by the process that was just stopped (a vLLM / llama.cpp server, the reference fill, the last loom-serve) makes the load fail
  # (RESOURCE_EXHAUSTED / "model is unavailable"): wait until it is released, and log what was held (vram_log.txt)
  "$B/wait_vram.sh" "serve $1" 1024 180 "$out/vram_log.txt"
  if [ -n "${COLD_CAPACITY_DIR:-}" ]; then
    CAPACITY_MONITOR_DIR=$COLD_CAPACITY_DIR; mkdir -p "$CAPACITY_MONITOR_DIR"
    rm -f "$CAPACITY_MONITOR_DIR/monitor.ready" "$CAPACITY_MONITOR_DIR/monitor.stop"
    printf 'cold' > "$CAPACITY_MONITOR_DIR/phase"
    "$T" "$here/.github/scripts/cold_capacity.py" monitor --pid-file "$LOOM_SERVE_STATE/perf-$1.pid" \
      --model "$D/$1/pkg/model.json" --out "$CAPACITY_MONITOR_DIR" > "$CAPACITY_MONITOR_DIR/monitor.log" 2>&1 &
    CAPACITY_MONITOR_PID=$!
    for _ in $(seq 50); do [ -f "$CAPACITY_MONITOR_DIR/monitor.ready" ] && break; sleep 0.1; done
    [ -f "$CAPACITY_MONITOR_DIR/monitor.ready" ] || { echo "FAIL: cold capacity monitor has no baseline"; coldcapacity_stop; return 1; }
    printf '%s\n' "${rp:-}" > "$CAPACITY_MONITOR_DIR/preset.txt"
  fi
  mem_guard "serve $1" || return 1
  step "serve $1 (SDK root $vroot)"; LOOM_MEMNEED=$memneed LOOM_ACTIVE_WAIT=$aw "$SV/serve.sh" "perf-$1" "$PORT" amdgpu "$vmem" "$D/$1/pkg/model.json" ${sa:+-- $sa} > "$out/serve_$1.out" 2>&1; tail -2 "$out/serve_$1.out"
  # from here on a failure is the package's or the server's, not the job's setup. A plain serve's failure counts in loadfail;
  # a profiling or cold-capacity serve's does not (its extra flags or monitor can fail where the plain serve works)
  local lfn=1; [ -z "${PROFILE_SA:-}${COLD_CAPACITY_DIR:-}" ] || lfn=0
  check_registration "$1" || { loadfail[$1]=$(( ${loadfail[$1]:-0} + lfn )); return 1; }
  curl -sf "$url/v1/models" >/dev/null || return 1   # not counted: a runner or serve.sh state can refuse it
  # "ready" is the compiled registration; the weights load on the FIRST request, and until then every request is refused. Wait for that
  # first answer before any step sends its own (a cold runner lost the first server of a job to it: func, gates, consistency failed
  # for a reason that is not theirs). A model that does not load in 5 minutes FAILS the step (no restart that would make it pass): the
  # first-load failure is a user-facing bug; its evidence (the server's answer and log) is kept as cold_first_serve_V.txt.
  if ! "$T" "$B/wait_model.py" "$url" --wait 300 | tee "$out/cold_first_serve_$1.txt"; then
    echo "serve $1: the model did not load (cold_first_serve_$1.txt)"; cp "$LOOM_SERVE_STATE/perf-$1.log" "$out/cold_first_serve_$1.log" 2>/dev/null
    loadfail[$1]=$(( ${loadfail[$1]:-0} + lfn )); return 1
  fi
  rm -f "$out/cold_first_serve_$1.txt"; loadfail[$1]=0
  [ -z "${COLD_CAPACITY_DIR:-}" ] || printf 'loaded' > "$COLD_CAPACITY_DIR/phase"
  return 0
}
gufo_bundle() {   # gufo_bundle -> exports GUFO_BUNDLE (the experiment's/job's "bundle" tarball, fetched once per runner), or fails
  [ -n "${GUFO_BUNDLE:-}" ] && [ -x "$GUFO_BUNDLE/run.sh" ] && return 0
  local u h d; u=$(q "print((j.get('bundle') or e.get('bundle') or {}).get('url') or '')"); h=$(q "print((j.get('bundle') or e.get('bundle') or {}).get('sha256') or '')")
  [ -n "$u" ] && [ -n "$h" ] || return 1
  d=$WORK/_gufo-bundle/${h:0:12}
  if [ ! -x "$d/run.sh" ]; then
    step "fetch gufo bundle $u"; rm -rf "$d"; mkdir -p "$d"
    curl -fsSL --retry 5 ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} "$u" -o "$d.tgz" && [ "$(sha256sum "$d.tgz" | cut -d' ' -f1)" = "$h" ] \
      && tar -xzf "$d.tgz" -C "$d" --strip-components=1 || { echo "FAIL: gufo bundle $u (fetch, sha256 or untar)"; rm -rf "$d" "$d.tgz"; return 1; }
    rm -f "$d.tgz"
  fi
  export GUFO_BUNDLE=$d
}
free_gpu() { for f in "$LOOM_SERVE_STATE"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done; "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1; }
LSPEC=""
# Baseline perf cache (owner ruling 2026-12-06; skills/loom-benchmark/scripts/baseline_cache.py): llama.cpp and Gufo rows are recorded once per
# (engine build, GGUF, device, workload, sampling) in .github/devlab/baseline_cache/ and reused: a hit restores the rows and launches no engine; a miss
# (or BASELINE_REFRESH=1 / job "baseline_refresh": true) measures and writes the entry to out/baseline_cache_new/ (the artifact: commit it; jobs cannot push).
# a multi-run perf step whose fresh server failed to start: the step is an ERROR and its log goes back to its length before the step (no
# partial session that make_info.py / strix_ab_compare.py would merge into the next session of that log; no cache entry)
step_start() { rf=; pl=$(stat -c %s "$1" 2>/dev/null || echo 0); }
step_failed() { [ -n "$rf" ] || return 1; truncate -s "$pl" "$1" 2>/dev/null; echo "$2: the fresh server of run $rf did not start"; }
bc_key() {   # bc_key ENGINE BUILD MODEL CONFIG -> BCA (the cache key arguments of the step $s), BCOK=1; refused (BCOK=0) when the build or GGUF is not identified
  BCOK=0; [ "${BASELINE_CACHE:-1}" = 0 ] && return 1
  [ -n "${2:-}" ] && [ "$2" != - ] && [ -n "${3:-}" ] || return 1
  # a perf.py workload names its prompt set (prompt_set.py; the 4-stream c4_steady.py steps do not use it): rows of another set miss and are measured once
  local wl=${s/+s/} ps; case $wl in llamac4*|gufoc4*|vllmc4*|c4*) ;; *)
    ps=$("$T" -I -c "import sys; sys.path.insert(0, sys.argv[1]); from prompt_set import row_label; print(row_label(prompts_2k=int(sys.argv[2] or 0), repeat_rows=int(sys.argv[3])))" "$B" "${p2k:-}" "${rrows:-1}") && [ -n "$ps" ] \
      || { echo "baseline cache: the perf prompt set is unreadable: not cacheable"; return 1; }
    wl="$wl;prompts=$ps";; esac   # the label perf.py logs (prompt_set.row_label: "p4", a slow model's job "p4-2k2")
  BCA=(--engine "$1" --build "$2" --model "$3" --device "$RUNNER" --workload "$wl" --config "$4" --sampling "${SN:-greedy}"); BCOK=1
}
bc_try() {   # bc_try -> BCRES (the step's result) and success when the step is settled: a hit restores the rows into out/ ("CACHED ..."), an empty or
  # corrupt entry is an ERROR (never re-measured over it); a miss (or a refresh) fails: the step measures. Every miss is a line of the job summary.
  local rc
  [ "$BCOK" = 1 ] || { echo "baseline cache: $s is not cacheable (build or GGUF not identified): measuring"; return 1; }
  if [ "${BASELINE_REFRESH:-0}" = 1 ]; then bc_note "baseline cache REFRESH: $s measured again"; return 1; fi
  BCMSG=$("$T" -I "$B/baseline_cache.py" get "${BCA[@]}" --into "$out" 2>&1); rc=$?
  case $rc in
    0) BCRES="CACHED $BCMSG"; echo "$BCMSG"; return 0;;
    3) BCRES="ERROR (baseline cache entry unusable: $BCMSG)"; echo "$BCRES"; bc_note "$BCRES"; return 0;;
    *) bc_note "$BCMSG"; return 1;;
  esac
}
bc_note() {   # a line in the Actions job summary (and the log) for what the baseline cache did not serve
  echo "$1"; [ -n "${GITHUB_STEP_SUMMARY:-}" ] && echo "- $1" >> "$GITHUB_STEP_SUMMARY"; return 0
}
bc_snap() {   # bc_snap FILE... : the line count of each appended file before the step measures
  local f; for f in "$@"; do BCN0[$f]=$(wc -l < "$out/$f" 2>/dev/null || echo 0); done
}
bc_save() {   # bc_save APPENDED_FILE... -- WHOLE_FILE... : this step's new rows (and the files that name the build / arguments) into the pending entry
  [ "$BCOK" = 1 ] || return 0
  local f w=0 tmp; tmp=$(mktemp)
  for f in "$@"; do
    [ "$f" = -- ] && { w=1; continue; }
    [ -f "$out/$f" ] || continue
    if [ $w = 1 ]; then cp "$out/$f" "$tmp"; else tail -n +$((BCN0[$f] + 1)) "$out/$f" > "$tmp"; fi
    "$T" -I "$B/baseline_cache.py" put "${BCA[@]}" --out "$out" --file "$f" --rows "$tmp" $([ $w = 1 ] && echo --replace) --run-id "${GITHUB_RUN_ID:-local}" --runner "${RUNNER_NAME:-$(hostname)}"
  done
  rm -f "$tmp"
}
declare -A BCN0=()
bc_llama() {   # bc_llama [N_MAX] -> the step's cache key (engine llama.cpp-BACKEND): build, the card's GGUFs by sha256, the server's drafting and slots
  local b=$tag spec m= kvp ex=${LLAMACPP_EXTRA_ARGS:-} h
  [ "$BK" = vulkan ] && b=$vtag
  kvp=$(q "print(j.get('vulkan_kv') or e.get('vulkan_kv') or 'auto')")   # the job's setting (not the global vkv: the vllm step reuses that name)
  [ -n "$gguf" ] && [ -z "$safetensors" ] && m=$("$T" -I "$B/baseline_cache.py" lock-model "$card")   # the GGUFs by sha256 (the card revision does not matter: only the weights do)
  spec=$(llama_spec_raw "${1:-}") || { BCOK=0; return 1; }
  # a drafter named {hf:OWNER/REPO/FILE} moves with the repo: only the pinned form {hf:OWNER/REPO@40HEX/FILE#64HEXSHA256} identifies its bytes
  for h in $(grep -oE '\{hf:[^}]*\}' <<< "$spec"); do
    [[ $h =~ ^\{hf:[^@}]+@[0-9a-f]{40}/[^#}]+#[0-9a-f]{64}\}$ ]] || { echo "baseline cache: $h is not pinned to a revision and sha256: not cacheable"; BCOK=0; return 1; }
  done
  bc_key "llama.cpp-$BK" "$b" "$m" "thinking=$TH;mods=$MODS;kv=$lkv/$lvkv/$kvp;extra=$ex;spec=$spec"
}
bc_gufo() {   # bc_gufo MODE -> the step's cache key (engine gufo): the release image digest, the GGUFs at their commits, the drafting
  local g img m; g=$(q "import json; print(json.dumps(j.get('gufo') or e.get('gufo') or {}))")
  img=$("$T" -c "import json,sys; print(json.loads(sys.argv[1]).get('image') or '-')" "$g")
  # model, draft and projector are OWNER/REPO@COMMIT_SHA/FILE: a branch name or no revision moves, so it is not identified
  m=$("$T" -c "
import json, re, sys
g = json.loads(sys.argv[1]); pin = re.compile(r'^[^/@]+/[^/@]+@[0-9a-f]{40}/.+')
print(g['model'] if all(pin.match(g.get(f) or '') for f in ('model', 'draft', 'projector') if g.get(f) or f == 'model') else '')" "$g")
  [[ $img == *@sha256:* ]] || img=-
  bc_key gufo "$img" "$m" "thinking=$TH;mode=$1;gufo=$g"
}
llama_spec_raw() {   # llama_spec_raw [N_MAX] -> the llama.cpp drafting arguments of this step before the runner paths are filled in (also the cache key's config)
  local spec; spec=$(q "print(j['llama_spec'] if 'llama_spec' in j else e.get('llama_spec') or 'matched')")
  [ "$BK" = vulkan ] && { local vs; vs=$(q "print(j.get('llama_spec_vulkan') or e.get('llama_spec_vulkan') or '')"); [ -n "$vs" ] && spec=$vs; }
  [ "$spec" = matched ] && { spec=$("$T" -I "$here/skills/loom-benchmark/scripts/card/matched_spec.py" "$repo") || { echo "FAIL: $repo is not in data/drafting_classification.json" >&2; return 1; }; }
  [[ $MODS == *nodraft* ]] && spec=""   # .nodraft: a 4-stream server without drafting (methodology rule 4 measures llama.cpp's 4 streams both ways)
  [[ $MODS == *mmap* ]] && spec="$spec -lm mmap"   # .mmap: memory-mapped weights (a per-layer embedding table stays file-backed, read on demand; default load mode "none" copies it into RAM)
  # N_MAX (the step's last parameter): a number sets --spec-draft-n-max (adding it when the spec has none), "d" = llama.cpp's
  # default (the flag removed). Diagnostic n-max sweep only (llama@rocm.np1:3:-:N); card runs use no N.
  if [ -n "${1:-}" ] && [ -n "$spec" ]; then
    spec=$(echo "$spec" | sed -E "s/ ?--spec-draft-n-max [0-9]+//")
    [ "$1" = d ] || spec="$spec --spec-draft-n-max $1"
  fi
  echo "$spec"
}
llama_up() {   # llama_up [N_MAX]: llama.cpp with the experiment's llama_spec (n-max overridden), restarted on change
  for f in "$LOOM_SERVE_STATE"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done
  # llama_spec absent or "matched": the package's own drafting (matched_spec.py: same method, same drafter GGUF, n-max = Loom's
  # depth; none when the package does not draft). Any other value is an explicit override (a drafter the card doesn't ship...).
  local spec; spec=$(llama_spec_raw "${1:-}") || return 1
  spec=${spec//'{drafter}'/$drafter}
  spec=$(hf_sub "$spec") || return 1   # {hf:OWNER/REPO/FILE}, fetched once per runner
  spec="$BK$MODS|$spec"   # the backend and its modifiers are part of what runs
  [ "$spec" = "$LSPEC" ] && curl -sf "$lurl/health" >/dev/null 2>&1 && return 0
  "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1; gufo_down
  local dir
  if [ "$BK" = rocm ]; then
    LLAMACPP_DIR=${LLAMACPP_DIR:-$("$B/fetch_llamacpp.sh" "$WORK/llamacpp" "$tag" | tail -1)}; export LLAMACPP_DIR LLAMA_CACHE_BUILD=$tag; dir=$LLAMACPP_DIR
  else   # the official ggml-org Vulkan release: only this server uses it (LLAMACPP_DIR and the gates' ROCm build stay)
    dir=$(LLAMACPP_BACKEND=$BK "$B/fetch_llamacpp.sh" "$WORK/llamacpp-$BK" "$vtag" | tail -1) || return 1
    cp "$dir/release.sha256" "$out/llamacpp_release$bkt.sha256" 2>/dev/null
  fi
  export LLAMA_SPEC=${spec#*|}; LSPEC=$spec
  step "llama.cpp $BK ${dir##*/}: $LLAMA_SPEC"
  local np=4 kv=(65536 unified)   # one KV pool shared by 4 slots (-kvu)
  [[ $MODS == *np1* ]] && { np=1; kv=(65536); }   # .np1: one slot, the single-stream rows (the same slot policy as Loom's)
  [ "$BK" = rocm ] && [ -n "$lkv" ] && kv[0]=$lkv   # a model whose 65536-token KV pool does not fit beside its weights (32 GB R9700)
  if [ "$BK" = vulkan ]; then   # modifiers: .np1 (one slot of 36864 tokens), .perslot (4 slots of 36864); else vulkan_kv
    if [[ $MODS == *np1* ]]; then np=1; kv=(36864)
    elif [[ $MODS == *perslot* ]]; then kv=(36864)
    # auto: per-slot unless the server drafts with DFlash (b12211 aborts a DFlash server with 4 concurrent streams on per-slot caches)
    elif [ "$vkv" = per-slot ] || { [ "$vkv" = auto ] && [[ "$LLAMA_SPEC" != *draft-dflash* ]]; }; then kv=(36864); fi
    [ -z "$lvkv" ] || kv[0]=$lvkv
  fi
  mem_guard "llama.cpp $BK" || return 1
  LLAMACPP_BACKEND=$BK LLAMACPP_DIR=$dir LLAMACPP_ARGS_FILE=$out/llamacpp_args$bkt.txt "$B/llamacpp_server.sh" "$gguf" "$LLAMA_PORT" $np "${kv[@]}" | tail -1
  sed -i -e "s#$WORK/hf/#hf:#g" -e "s#$card/#card:#g" "$out/llamacpp_args$bkt.txt" 2>/dev/null   # runner paths out of the recorded arguments
  [ "${PIPESTATUS[0]}" = 0 ] || { cp "$LLAMACPP_STATE/llamacpp-$LLAMA_PORT.log" "$out/llamacpp_start$bkt.log" 2>/dev/null; return 1; }
}
vllm_up() {   # vllm_up on|off: vLLM ROCm (vllm_server.sh --install: the pinned wheel in a venv) serving the card's checkpoint as an OpenAI server, out of the box
  # (--max-model-len and, for "on", the job's "vllm_spec" --speculative-config are the only arguments); one engine at a time on the GPU.
  # A server already up in the same mode is reused (vllm:N and vllm:N:long are one load: 27B takes minutes to load); any other engine stops it.
  [ -f "$vpid" ] && [ "${VLLM_MODE:-}" = "$1" ] && kill -0 "$(cat "$vpid")" 2>/dev/null && curl -sf "$vurl/v1/models" >/dev/null 2>&1 && return 0
  vllm_down; gufo_down
  # the old server must be gone (its port closed) before the next one starts: a server that is still shutting down answered the new one's
  # readiness probe and the c4 rows ran on it (with drafting on)
  for _ in $(seq 180); do curl -sf "$vurl/v1/models" >/dev/null 2>&1 || break; sleep 1; done
  curl -sf "$vurl/v1/models" >/dev/null 2>&1 && { echo "the previous vLLM server still answers on $VPORT"; return 1; }
  for f in "$LOOM_SERVE_STATE"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done
  "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1
  [ -x "$B/vllm_server.sh" ] || { echo "no vllm_server.sh in this checkout (vLLM reference engine, PR #875)"; return 1; }
  export VLLM_STATE=$out
  local vpy ml spec ck rev args
  vpy=$("$B/vllm_server.sh" --install | tail -1) || return 1
  [ -x "$vpy" ] || { echo "vLLM install failed: $vpy"; return 1; }
  eval "$("$B/vllm_server.sh" --env)"   # the venv's own environment (MPI libs, the HIP dev packages Quark's MXFP4 emulation JIT-compiles with): one place, vllm_server.sh
  ml=$(q "print(j.get('vllm_max_len') or j.get('served_context') or 65536)")
  spec=$(q "print(j.get('vllm_spec') or '')")
  read -r ck rev < <("$T" -c "import json; s=json.load(open('$card/llm_config.json'))['source']; print(s['repo'], s.get('revision') or 'main')")
  args="--max-model-len $ml"; [ "$1" = on ] && [ -n "$spec" ] && args="$args --speculative-config '$spec'"
  echo "$args" > "$out/vllm_args_$1.txt"; "$vpy" -c "import vllm; print(vllm.__version__.split('+')[0])" > "$out/vllm_version.txt" 2>/dev/null
  "$B/wait_vram.sh" "vllm serve ($1)" 1024 180 "$out/vram_log.txt"
  step "vllm serve $ck@${rev:0:8}: $args"
  eval env VLLM_ROCM_USE_AITER=${VLLM_ROCM_USE_AITER:-0} ${VLLM_EXTRA_ENV:-} setsid nohup "$vpy" -m vllm.entrypoints.openai.api_server --model "$ck" --revision "$rev" \
    --served-model-name vllm-card --port "$VPORT" $args > "$out/vllm_serve_$1.log" 2>&1 &
  echo $! > "$vpid"; VLLM_MODE=$1
  for _ in $(seq 1800); do
    curl -sf "$vurl/v1/models" >/dev/null 2>&1 && {
      echo "vLLM ready"
      # what the engine can hold at once (a request longer than the KV cache never finishes) and what it spent its memory on
      { grep -m1 -o "GPU KV cache size: [0-9,]* tokens" "$out/vllm_serve_$1.log"; grep -m1 -o "Model loading took [0-9.]* GiB" "$out/vllm_serve_$1.log"
        grep -m1 -o "Available KV cache memory: [0-9.]* GiB" "$out/vllm_serve_$1.log"; } | tee "$out/vllm_kv_$1.txt"
      return 0; }
    kill -0 "$(cat "$vpid")" 2>/dev/null || { echo "vLLM died:"; tail -15 "$out/vllm_serve_$1.log" | cut -c1-250; return 1; }
    sleep 1
  done
  echo "vLLM did not come up in 30 min"; return 1
}
gufo_sha() {   # gufo_sha FILE -> its content sha256: an HF cache snapshot entry links to blobs/<sha256> (one level: a deduplicating
  # store may link that blob on to a file named by another hash), else hash the file (a download into $WORK/hf)
  local b; b=$(basename "$(readlink "$1" 2>/dev/null)")
  if [[ $b =~ ^[0-9a-f]{64}$ ]]; then echo "$b"; else sha256sum "$1" | cut -d' ' -f1; fi
}
gufo_path() {   # gufo_path OWNER/REPO[@REV]/FILE -> a local file: the user's HF cache (LOCAL_HF_CACHE=1, never copied), else a download into $WORK/hf
  local f=$1 r rev=main name   # OWNER/REPO[@REV]/PATH, PATH may name a subdirectory (MTP/x.gguf)
  r=$(cut -d/ -f1-2 <<< "$f"); name=$(cut -d/ -f3- <<< "$f"); [[ $r == *@* ]] && { rev=${r#*@}; r=${r%@*}; }
  if [ "${LOCAL_HF_CACHE:-0}" = 1 ]; then
    local hub=${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${r//\//--} c
    for c in "$hub"/snapshots/$([ "$rev" = main ] && echo '*' || echo "$rev")*/"$name"; do [ -f "$c" ] && { echo "$c"; return 0; }; done
  fi
  local dst=$WORK/hf/$r/$rev/$name n k all=${name##*/}
  if [[ $name =~ ^(.*)-00001-of-([0-9]{5})\.gguf$ ]]; then all=; n=$((10#${BASH_REMATCH[2]}))   # a split GGUF: every shard, same directory
    for k in $(seq 1 $n); do all="$all $(printf '%s-%05d-of-%s.gguf' "${BASH_REMATCH[1]##*/}" "$k" "${BASH_REMATCH[2]}")"; done; fi
  for k in $all; do local d=${dst%/*}/$k
    [ -f "$d" ] || { mkdir -p "${d%/*}" && curl -fsSL --retry 3 ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} "https://huggingface.co/$r/resolve/$rev/$( [[ $name == */* ]] && echo "${name%/*}/" )${k##*/}" -o "$d.part" && mv "$d.part" "$d"; } || return 1
  done
  echo "$dst"
}
gufo_up() {   # gufo_up on|off|c4on: Gufo's OpenAI server (gufo serve llm) in its release container, serving the job's "gufo" model; on = its drafting
  # (--speculative dflash2 with the draft, 1 session), off = no drafting, 4 sessions, c4on = its drafting with 4 sessions (the streams4 rule:
  # both 4-stream loads are measured). Reused while up in the same mode.
  [ "${GUFO_MODE:-}" = "$1" ] && curl -sf "$gurl/v1/models" >/dev/null 2>&1 && return 0
  gufo_down; vllm_down
  for f in "$LOOM_SERVE_STATE"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done
  "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1
  command -v docker >/dev/null || { echo "no docker: the Gufo steps run its release container"; return 1; }
  local img model draft spec ctx proj mf df pf args vols m
  img=$(q "print((j.get('gufo') or e.get('gufo') or {}).get('image') or '')"); model=$(q "print((j.get('gufo') or e.get('gufo') or {}).get('model') or '')")
  draft=$(q "print((j.get('gufo') or e.get('gufo') or {}).get('draft') or '')"); spec=$(q "print((j.get('gufo') or e.get('gufo') or {}).get('speculative') or 'off')")
  ctx=$(q "print((j.get('gufo') or e.get('gufo') or {}).get('context') or 65536)"); proj=$(q "print((j.get('gufo') or e.get('gufo') or {}).get('projector') or '')")
  [ -n "$img" ] && [ -n "$model" ] || { echo "job/experiment \"gufo\" needs image and model"; return 1; }
  mf=$(gufo_path "$model") || { echo "FAIL: gufo model $model"; return 1; }
  args="--model $mf --served-model-name gufo-card --context $ctx"
  if [ -n "$proj" ]; then pf=$(gufo_path "$proj") || { echo "FAIL: gufo projector $proj"; return 1; }; args="$args --mmproj $pf"; fi
  if [ "$1" != off ] && [ "$spec" != off ]; then
    local ns=1; [ "$1" = c4on ] && ns=4
    df=$(gufo_path "$draft") || { echo "FAIL: gufo draft $draft"; return 1; }
    if [ "$spec" = mtp ]; then args="$args --speculative mtp --mtp-model $df --sessions $ns"; else args="$args --speculative $spec --dflash-model $df --sessions $ns"; fi
  else args="$args --speculative off --sessions 4"; fi
  # read-only mounts at the same paths, so the server keeps the file names (a split GGUF finds its other shards beside the first):
  # the whole HF hub for cache files (snapshot entries link into blobs/, which may link on into a deduplicating store), else each file's directory
  local hub=${HF_HOME:-$HOME/.cache/huggingface}/hub rargs=$args; vols=
  for m in "$mf" ${df:+"$df"} ${pf:+"$pf"}; do
    local d=${m%/*}; [[ $m == "$hub"/* ]] && d=$hub
    [[ $vols == *"-v $d:"* ]] || vols="$vols -v $d:$d:ro"   # one mount per directory (docker refuses a duplicate mount point)
  done
  echo "$args" | sed -e "s#${HF_HOME:-$HOME/.cache/huggingface}/hub/#hfcache:#g" -e "s#$WORK/hf/#hf:#g" > "$out/gufo_args_$1.txt"
  { echo "image $img"; docker image inspect --format '{{index .RepoDigests 0}}' "${img%@*}" 2>/dev/null; docker run --rm "$img" gufo --version 2>/dev/null | head -3; } > "$out/gufo_version.txt"
  { echo "model $model sha256 $(gufo_sha "$mf")"
    if [[ $mf =~ -00001-of-([0-9]{5})\.gguf$ ]]; then local k sh; for k in $(seq 2 $((10#${BASH_REMATCH[1]}))); do
      sh=${mf/-00001-of-/$(printf -- '-%05d-of-' "$k")}; echo "shard $k sha256 $(gufo_sha "$sh")"; done; fi
    [ -n "${df:-}" ] && echo "draft $draft sha256 $(gufo_sha "$df")"; [ -n "${pf:-}" ] && echo "projector $proj sha256 $(gufo_sha "$pf")"; } > "$out/gufo_model.txt"
  "$B/wait_vram.sh" "gufo serve ($1)" 1024 180 "$out/vram_log.txt"
  mem_guard "gufo $1" || return 1
  step "gufo serve ($1): $(cat "$out/gufo_args_$1.txt")"
  docker rm -f "$GCONT" >/dev/null 2>&1
  docker run -d --name "$GCONT" --network host --device /dev/kfd --device /dev/dri --ulimit memlock=-1 \
    --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" $vols \
    "$img" gufo serve --host 127.0.0.1 --port "$GPORT" llm $rargs > "$out/gufo_cid_$1.txt" 2>&1 || { cat "$out/gufo_cid_$1.txt"; return 1; }
  GUFO_MODE=$1
  for _ in $(seq 900); do
    curl -sf "$gurl/v1/models" >/dev/null 2>&1 && { echo "gufo ready"; return 0; }
    [ "$(docker inspect -f "{{.State.Running}}" "$GCONT" 2>/dev/null)" = true ] || { docker logs "$GCONT" > "$out/gufo_serve_$1.log" 2>&1; echo "gufo died:"; tail -15 "$out/gufo_serve_$1.log"; return 1; }
    sleep 1
  done
  echo "gufo did not come up in 15 min"; return 1
}
[ "${POWER_LOG:-0}" = 1 ] && BASELINE_CACHE=0   # a power-mode job measures its own baselines (methodology rule 18)
[ "$(q "print(j.get('baseline_refresh') or e.get('baseline_refresh') or '')")" = True ] && BASELINE_REFRESH=1   # re-measure the baseline engines and write new cache entries
TH=$(q "print(j.get('thinking') or 'off')")   # chat_template_kwargs.enable_thinking sent to both engines
echo "thinking: $TH (sent to both engines)"
SAMP=$(q "print(j.get('sampling') or e.get('sampling') or '')")   # the "+s" steps' sampling NAME when the card records none (methodology rule 19)
samp_name() {   # the card's recommended sampling (its first preset's options.sampling), else the job's "sampling", else nothing
  local c
  c=$("$T" -c "import json, sys; sys.path.insert(0, sys.argv[2]); from sampling_setting import sampling_name
p = json.load(open(sys.argv[1]))['presets']; print(sampling_name((p[next(iter(p))].get('options') or {}).get('sampling')) or '')" "$out/model_card.json" "$B" 2>/dev/null)
  echo "${c:-$SAMP}"
}
declare -A res
if [ "${POWER_LOG:-0}" = 1 ]; then   # local evidence of the power mode: package W and GPU clock through every step
  hw=$(ls -d /sys/class/drm/card*/device/hwmon/hwmon* 2>/dev/null | while read -r h; do [ "$(cat "$h/name" 2>/dev/null)" = amdgpu ] && [ -e "$h/freq1_input" ] && echo "$h"; done | head -1)
  if [ -n "$hw" ]; then
    echo "$hw" > "$out/power_source.txt"
    ( while :; do p=$(cat "$hw/power1_input" 2>/dev/null || cat "$hw/power1_average" 2>/dev/null); f=$(cat "$hw/freq1_input" 2>/dev/null)
        echo "$(date +%s.%N) ${p:-0} ${f:-0}"; sleep 0.2; done > "$out/power.tsv" ) & PLOG_PID=$!
  else echo "POWER_LOG=1: no amdgpu hwmon with freq1_input" | tee "$out/power_source.txt"; fi
fi
queue=($steps); qi=0   # a queue, not a fixed list: the step extend:TO:HAVE:ROT appends sessions (ab_extend.py)
# Job "base_if_fail": {"STEP": "CANDIDATE_STEP", ...}: STEP (the unchanged baseline's gates, kernel tests, logits or functional checks)
# runs only when CANDIDATE_STEP, earlier in the list, did not pass: a baseline whose evidence is already published only needs re-running
# in the same job to tell a candidate's failure from a pre-existing one (decisions.md section 5). Skipped, its result is
# "SKIP (baseline not needed: CANDIDATE_STEP passed)". Nov 21 - Dec 5 2026: the SDK uplift's baseline gates, kernel tests and logits
# took 32 runner-hours, all of it on candidates that passed.
declare -A BASE_IF_FAIL=()
eval "$(q "import shlex; print('\n'.join(f'BASE_IF_FAIL[{shlex.quote(k)}]={shlex.quote(v)}' for k, v in (j.get('base_if_fail') or {}).items()))")"
while [ "$qi" -lt "${#queue[@]}" ]; do
  [ -n "${sprev:-}" ] && printf '%s\t%s\t%s\n' "$sprev" "$st0" "$(date +%s.%N)" >> "$out/step_times.tsv"   # the previous step's span (also one that ended on an error)
  s=${queue[$qi]}; qi=$((qi + 1)); st0=$(date +%s.%N); sprev=$s
  IFS=: read -r kind p1 p2 p3 <<< "$s"
  SA=(); SD=; SN=   # a "+s" step: the same step under the sampling setting (SA: the scripts' flag), its rows under out/sampled/ (SD)
  if [[ $kind == *+s* ]]; then
    kind=${kind/+s/}
    case ${kind%%@*} in perf|c4|llama|llamac4|vllm|vllmc4|gufoperf|gufoc4|gufoc4d) ;;
      *) echo "$s: +s (sampled rows) is a modifier of perf, c4, llama, llamac4, vllm, vllmc4, gufoperf, gufoc4 and gufoc4d"; res[$s]=ERROR; continue;; esac
    SN=$(samp_name)
    [ -n "$SN" ] || { echo "$s: no sampling setting (the card's options.sampling, or job \"sampling\")"; res[$s]=ERROR; continue; }
    SA=(--sampling "$SN"); SD=sampled/; mkdir -p "$out/sampled"
  fi
  bt=${BASE_IF_FAIL[$s]:-}
  if [ -n "$bt" ] && [[ "${res[$bt]:-}" =~ ^((GATES|LOGITS)\ )?(PASS|pass)([^A-Za-z]|$) ]]; then
    res[$s]="SKIP (baseline not needed: $bt passed)"; echo "RESULT $job $s: ${res[$s]}"; continue
  fi
  BK=rocm; bkt=; MODS=; case $kind in *@*) bkt=-${kind#*@}; BK=${kind#*@}; MODS=${BK#"${BK%%.*}"}; BK=${BK%%.*}; kind=${kind%@*};; esac   # llama@vulkan: the other backend's build
  [ "$BK" = rocm ] || [ "$vtag" != - ] || { echo "$s: set llamacpp_vulkan"; res[$s]=ERROR; continue; }
  [ "${p2:-}" = - ] && p2=""
  case $kind in
    ab)
      abr=(); for v in $variants; do sdk_root "$v" >/dev/null 2>&1; abr+=("${SDKR:-?}"); done
      abroots=$(printf '%s\n' "${abr[@]}" | sort -u | wc -l)
      [ "$abroots" -le 1 ] || { echo "ERROR: step $s hosts all variants in ONE loom-serve, but the variants use $abroots different SDKs (variant \"sdk\"): use perf:/c4: steps (one server per variant)"; res[$s]="ERROR: variants with different SDKs cannot share the ab server"; echo "RESULT $job $s: ${res[$s]}"; continue; }
      for f in "$LOOM_SERVE_STATE"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done
      "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1
      ms=(); ids=(); for v in $variants; do ms+=("$D/$v/pkg/model_ab.json"); ids+=("$cardid-$v"); done
      nv=${#ms[@]}; abmem=$(( 11000000000 * nv + 4000000000 )); [ -n "$RDEV" ] && [ "$abmem" -gt "$mem" ] && abmem=$mem
      [ "$mem" -gt "$abmem" ] && abmem=$mem   # a large model's packages: the job's budget (on a device runner, mem is already within its pool; 15 GB starved one 21 GB package, whose server died at its first request)
      "$B/wait_vram.sh" "ab serve" 1024 180 "$out/vram_log.txt"
      step "ab: one loom-serve with $nv packages ($abmem bytes)"
      "$SV/serve.sh" abserve "$PORT" amdgpu "$abmem" "${ms[@]}" | tail -2
      "$T" "$here/.github/scripts/ab_decode.py" "$url" "${ids[@]}" --rounds "$p1" --think "${p2:-$TH}" ${p3:+--sampling "$p3"} --log "$out/ab.jsonl" 2>&1 | tee "$out/ab.log"
      res[$s]=$(grep -c SUMMARY "$out/ab.log")" variants measured"
      "$SV/stop.sh" abserve >/dev/null 2>&1;;
    image)   # image:R  image time-to-first-token (image_ttft.py: the vision gate's images, a fresh pixel nonce per request), every variant in ONE loom-serve, R interleaved rounds
      for f in "$LOOM_SERVE_STATE"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done
      "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1
      ms=(); ids=(); for v in $variants; do ms+=("$D/$v/pkg/model_ab.json"); ids+=("$cardid-$v"); done
      nv=${#ms[@]}; abmem=$(( 11000000000 * nv + 4000000000 )); [ -n "$RDEV" ] && [ "$abmem" -gt "$mem" ] && abmem=$mem
      [ "$mem" -gt "$abmem" ] && abmem=$mem   # a large model's packages: the job's budget for both
      step "image TTFT: one loom-serve with $nv packages ($abmem bytes)"
      "$SV/serve.sh" abserve "$PORT" amdgpu "$abmem" "${ms[@]}" | tail -2
      "$T" "$B/image_ttft.py" "$url" "$(IFS=,; echo "${ids[*]}")" --rounds "${p1:-5}" --json "$out/image_ttft.json" 2>&1 | tee "$out/image_ttft.log" | grep -v "^round"
      res[$s]=$(grep -q "^IMAGE_TTFT" "$out/image_ttft.log" && echo "$nv variants measured" || echo ERROR)
      "$SV/stop.sh" abserve >/dev/null 2>&1;;
    extend)   # extend:TO:HAVE:ROT: methodology "sequential" (2+2 sessions -> 6+6 where a ratio is within 2 points of its reject threshold)
      more=$("$T" "$here/.github/scripts/ab_extend.py" "$out" --to "$p1" --have "$p2" --rot "${p3:-0}" 2> "$out/extend.log"); cat "$out/extend.log"
      queue+=($more); res[$s]="$(echo $more | wc -w) more sessions"
      echo "$(echo "$more" | tr '\n' ' ')" > "$out/extended_steps.txt";;
    perf)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      step "perf $p1 x $p2 ${p3:-} (thinking $TH${SN:+, sampling $SN})"
      step_start "$out/${SD}perf_$p1.jsonl"
      for i in $(seq 1 "$p2"); do
        # Every run (an uplift's too) decodes perf.py's fixed prompts (methodology rule 5): every variant, SDK and engine the same texts
        # on a fresh server: a resumed prompt (a retained conversation, the prefix cache) recomputes its tail with other kernels
        if [ "$i" -gt 1 ]; then serve_alone "$p1" || { rf=$i; break; }; fi
        (cd "$out" && "$T" "$B/perf.py" "$url" "$p1" --model "$cardid" --no-campaign --thinking "$TH" --repeat-rows "$rrows" ${p2k:+--prompts-2k "$p2k"} --log "${SD}perf_$p1.jsonl" "${SA[@]}" $([ "${p3:-}" = ctx ] && echo --decode-ctx 16000,124000 || echo ${p3:+--long}) | tail -1)
      done
      step_failed "$out/${SD}perf_$p1.jsonl" "perf $p1" && { res[$s]=ERROR; continue; }
      echo "{\"session_end\": \"$p1\"}" >> "$out/${SD}perf_$p1.jsonl"   # one serve session ends (strix_ab_compare.py: per-session medians)
      "$T" "$here/.github/scripts/ab_decode.py" "$url" "$cardid" --rounds 2 --think "$TH" ${SN:+--sampling "$SN"} --log "$out/${SD}tps_$p1.jsonl" | grep SUMMARY
      res[$s]=$("$T" -c "
import json,statistics as st; r=[json.loads(l) for l in open('$out/${SD}perf_$p1.jsonl')]
k='decode_tps_124k' if '${p3:-}' == 'ctx' else 'decode_tps_32k' if '${p3:-}' else 'decode_tps'
print('$p1', k, [x.get(k) for x in r if x.get(k)], 'median', round(st.median(v), 2) if (v := [x[k] for x in r if x.get(k)]) else 'n/a (no row served: beyond the served context)')");;
    profile|trace|observe|timeline)   # profile:V[:SCENARIOS] (comma list of probe,pf1k,pf2k,pf8k,pf16k,pf32k,dec; default all but probe): V served alone per scenario with --print_device_statistics (the HAL's
               # per-function dispatch statistics, printed at shutdown); one session per scenario, so each table holds only that scenario's requests
      capture_kind=$kind   # trace uses the same requests without device profiling (observer-effect control)
      capture_failed=0
      capture_scenarios=${p2:-pf2k,pf8k,dec}
      [ "$capture_kind" = profile ] || capture_scenarios=${p2:-dec}
      for sc in $(echo "$capture_scenarios" | tr ',' ' '); do
        profile_flags=""
        [ "$capture_kind" != profile ] || profile_flags="--device_profiling_mode=dispatch-events,executable-metadata --device_profiling_flush_interval_ms=5 --print_device_statistics"
        # timeline: the raw HAL bundle (every dispatch's start/end tick + queue events) for overlap and launch-gap analysis (loom-optimize timeline.py)
        [ "$capture_kind" != timeline ] || profile_flags="--device_profiling_mode=dispatch-events,executable-metadata,queue-events --device_profiling_flush_interval_ms=5 --device_profiling_output=$out/timeline_${p1}_$sc.irpf"
        PROFILE_SA="$profile_flags" serve_alone "$p1" || { capture_failed=1; break; }
        step "$capture_kind $p1 $sc"
        capture_request_ok=1
        observer_pid=; observer_stop="$out/observe_${p1}_$sc.stop"
        if [ "$capture_kind" = observe ]; then
          rm -f "$observer_stop"
          "$T" "$B/thread_snapshot.py" "$(cat "$LOOM_SERVE_STATE/perf-$p1.pid")" --duration 120 --interval 0.2 --stacks \
            --stop-file "$observer_stop" --output "$out/observe_${p1}_$sc.threads.jsonl" > "$out/observe_${p1}_$sc.sampler.log" 2>&1 &
          observer_pid=$!
        fi
        ( cd "$B" && "$T" profile_requests.py "$url" "$cardid" "$sc" ) > "$out/${capture_kind}_${p1}_$sc.req.json" 2> "$out/${capture_kind}_${p1}_$sc.req.err" || capture_request_ok=0; tail -c 600 "$out/${capture_kind}_${p1}_$sc.req.json"; tail -3 "$out/${capture_kind}_${p1}_$sc.req.err"
        if [ -n "$observer_pid" ]; then
          touch "$observer_stop"
          wait "$observer_pid" || capture_request_ok=0
          "$T" -c 'import json,sys; rows=[json.loads(line) for line in open(sys.argv[1])]; assert any(row.get("event")=="sample" for row in rows), "no process/thread samples"' \
            "$out/observe_${p1}_$sc.threads.jsonl" || capture_request_ok=0
        fi
        "$SV/stop.sh" "perf-$p1" | tail -1; sleep 2   # a graceful stop: the statistics are printed at shutdown
        cp "$LOOM_SERVE_STATE/perf-$p1.log" "$out/${capture_kind}_${p1}_$sc.serve.log" 2>/dev/null
        [ "$capture_request_ok" = 1 ] || { capture_failed=1; break; }
        [ "$capture_kind" = profile ] || continue
        grep -c "dispatch " "$out/${capture_kind}_${p1}_$sc.serve.log" | sed "s/^/dispatch rows: /"; grep -A6 "IREE HAL device statistics" "$out/${capture_kind}_${p1}_$sc.serve.log" | head -8
        [ "$sc" = probe ] || { steps_n=0; [ "$sc" = dec ] && steps_n=$(python3 -c "
import json; r=json.loads(open('$out/${capture_kind}_${p1}_$sc.req.json').read().splitlines()[-1]); d=r.get('draft') or {}; w=r.get('warmup_draft') or {}; print(round((d.get('draft_proposed_tokens', 0) + w.get('draft_proposed_tokens', 0)) / ${depth:-3}))" 2>/dev/null || echo 0)
          "$T" "$B/profile_stats.py" "$out/${capture_kind}_${p1}_$sc.serve.log" "$out/${capture_kind}_${p1}_$sc.req.json" --steps "$steps_n" --families "$B/profile_families.json" \
            --md "$out/${capture_kind}_${p1}_$sc.md" --json "$out/${capture_kind}_${p1}_$sc.json" > "$out/${capture_kind}_${p1}_$sc.table.txt" 2>&1; head -14 "$out/${capture_kind}_${p1}_$sc.table.txt" | cut -c1-200; }
      done
      if [ "$capture_failed" = 1 ]; then
        res[$s]="ERROR: diagnostic request failed"
      elif [ "$capture_kind" = profile ]; then
        res[$s]="$(ls "$out"/profile_${p1}_*.md 2>/dev/null | wc -l) tables"
      else
        res[$s]="$(ls "$out"/${capture_kind}_${p1}_*.req.json 2>/dev/null | wc -l) $capture_kind captures"
      fi;;
    specranks)   # specranks:V: per-step packed records of a rank-probe build (spec_ranks.py), a drafting diagnostic
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      step "spec ranks $p1"; mkdir -p "$out/ranks_$p1"
      ( cd "$B" && "$T" "$here/.github/scripts/spec_ranks.py" "$url" "$out/ranks_$p1" "${p2:-}" ) > "$out/ranks_$p1.log" 2>&1; tail -12 "$out/ranks_$p1.log"
      res[$s]="$(grep -c clean "$out/ranks_$p1.log") clean, $(grep -c 'BAD at' "$out/ranks_$p1.log") bad";;
    usedseq)   # usedseq:V[:ROUNDS]: 12 long prompts at 1 stream, then at 4, ROUNDS times on ONE server of V, event log on; judged against the undrafted
               # replies in long_ref.jsonl.gz with llama.cpp's near-tie rule, plus empty / short replies and runs of 1-token steps (stuck.py)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      us="$here/.github/scripts"; zcat "$us/long_ref.jsonl.gz" > "$out/long_ref.jsonl"; ures=""
      curl -sN -H "X-Loom-Model: $cardid" "$url/logz/stream" > "$out/logz_$p1.txt" & upid=$!
      for i in $(seq "${p2:-1}"); do for n in 1 4; do
        step "used server $p1, round $i, $n streams"
        "$T" "$us/long_spec.py" "$url" "$out/used_${p1}_${i}_$n.jsonl" "$n" > "$out/used_${p1}_${i}_$n.log" 2>&1 || ures="$ures record $i/$n FAILED;"
        tail -1 "$out/used_${p1}_${i}_$n.log"; "$T" "$us/shortrep.py" "$out/used_${p1}_${i}_$n.jsonl" | tee -a "$out/short_$p1.txt"
      done; done
      curl -s "$url/metrics" > "$out/metrics_$p1.txt"; kill $upid; "$T" "$us/stuck.py" "$out/logz_$p1.txt" | tee "$out/stuck_$p1.txt"
      cp "$LOOM_SERVE_STATE/perf-$p1.log" "$out/server_$p1.log" 2>/dev/null
      llama_up || ures="$ures no llama.cpp;"
      for i in $(seq "${p2:-1}"); do for n in 1 4; do
        LOOM_KIT=$(probe_kit "$p1") timeout 1500 "$T" "$B/spec_check.py" compare "$out/long_ref.jsonl" "$out/used_${p1}_${i}_$n.jsonl" --pkg "$D/$p1/pkg" --llama "$lurl" > "$out/usedcmp_${p1}_${i}_$n.log" 2>&1
        cat "$out/usedcmp_${p1}_${i}_$n.log"; ures="$ures $i/$n: $(grep SPEC_CHECK "$out/usedcmp_${p1}_${i}_$n.log" | cut -c12-70 || true);"
      done; done
      res[$s]="$(cut -d' ' -f2- "$out/stuck_$p1.txt");$ures";;
    mixspec)   # mixspec:V[:ROUNDS]: two 32K replies at a time next to a stream of 1- to 24-token replies (mix_spec.py), event log on, judged like usedseq
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      us="$here/.github/scripts"; zcat "$us/long_ref.jsonl.gz" > "$out/long_ref.jsonl"; ures=""
      curl -sN -H "X-Loom-Model: $cardid" "$url/logz/stream" > "$out/logz_$p1.txt" & upid=$!
      step "mixed streams $p1"
      PYTHONPATH="$B" "$T" "$us/mix_spec.py" "$url" "$out/mix_$p1.jsonl" "${p2:-4}" "$out/long_ref.jsonl" "$out/mix_ref_$p1.jsonl" > "$out/mix_$p1.log" 2>&1 || ures=" record FAILED;"
      tail -1 "$out/mix_$p1.log"; "$T" "$us/shortrep.py" "$out/mix_$p1.jsonl" | tee "$out/short_$p1.txt"
      curl -s "$url/metrics" > "$out/metrics_$p1.txt"; kill $upid; "$T" "$us/stuck.py" "$out/logz_$p1.txt" | tee "$out/stuck_$p1.txt"
      llama_up || ures="$ures no llama.cpp;"
      LOOM_KIT=$(probe_kit "$p1") timeout 2400 "$T" "$B/spec_check.py" compare "$out/mix_ref_$p1.jsonl" "$out/mix_$p1.jsonl" --pkg "$D/$p1/pkg" --llama "$lurl" > "$out/mixcmp_$p1.log" 2>&1
      tail -40 "$out/mixcmp_$p1.log"; res[$s]="$(cut -d' ' -f2- "$out/stuck_$p1.txt");$ures $(tail -1 "$out/mix_$p1.log"); $(grep SPEC_CHECK "$out/mixcmp_$p1.log" | cut -c12-90 || true)";;
    longspec)   # longspec:V[:NODRAFT[:STREAMS]]: 12 long replies of V at 1, 2, 3 and 4 streams (or the listed ones, e.g. 1,4) against NODRAFT's at 1 stream (long_spec.py, spec_check.py compare)
      nd=${p2:-nodraft}; ln=${p3:-1,2,3,4}; ln=${ln//,/ }; lres=""
      for pass in "$p1" "$nd"; do
        serve_alone "$pass" || { lres=ERROR; break; }
        for n in $([ "$pass" = "$nd" ] && echo 1 || echo $ln); do
          step "long replies $pass, $n streams"
          "$T" "$here/.github/scripts/long_spec.py" "$url" "$out/long_${pass}_$n.jsonl" "$n" > "$out/long_${pass}_$n.log" 2>&1 || lres="$lres record $pass $n FAILED;"
          tail -1 "$out/long_${pass}_$n.log"
        done
      done
      llama_up || lres="$lres no llama.cpp;"
      for n in $ln; do
        LOOM_KIT=$(probe_kit "$p1") "$T" "$B/spec_check.py" compare "$out/long_${nd}_1.jsonl" "$out/long_${p1}_$n.jsonl" --pkg "$D/$p1/pkg" --llama "$lurl" > "$out/longcmp_${p1}_$n.log" 2>&1
        cat "$out/longcmp_${p1}_$n.log"; lres="$lres $n streams: $(grep SPEC_CHECK "$out/longcmp_${p1}_$n.log" | cut -c12-90);"
      done
      res[$s]="$lres";;
    specllama)   # specllama:LIST: llama.cpp on spec_ranks.py's prompts (texts only)
      llama_up || { res[$s]=ERROR; continue; }
      mkdir -p "$out/ranks_llama"; ( cd "$B" && "$T" "$here/.github/scripts/spec_ranks.py" "$lurl" "$out/ranks_llama" "$p1" ) > "$out/ranks_llama.log" 2>&1; tail -13 "$out/ranks_llama.log"
      res[$s]="$(grep -c clean "$out/ranks_llama.log") clean, $(grep -c 'BAD at' "$out/ranks_llama.log") bad";;
    probe)   # probe:V: stall_probe.py (when does a prefill stall? TTFT + GPU clocks per request)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      step "stall probe $p1"
      # telemetry during the probe: /logz/stream (records, incl. the --heartbeat_ms snapshots) and /v1/observe; /metrics every 50 ms
      curl -sN -H "X-Loom-Model: $cardid" "$url/logz/stream" > "$out/logz_$p1.txt" 2>&1 & lp1=$!
      ( while true; do echo "T $(date +%s.%N)"; curl -s "$url/v1/sessions"; echo; curl -s "$url/v1/requests"; echo; sleep 0.1; done > "$out/sessions_$p1.txt" 2>&1 ) & lp2=$!
      lp3=$lp2
      "$T" "$here/.github/scripts/stall_probe.py" "$url" "$cardid" "$out/probe_$p1.jsonl" > "$out/probe_$p1.log" 2>&1; tail -3 "$out/probe_$p1.log" | cut -c1-200
      kill $lp1 $lp2 $lp3 2>/dev/null
      cp "$LOOM_SERVE_STATE/perf-$p1.log" "$out/servelog_$p1.log" 2>/dev/null   # heartbeat telemetry (--heartbeat_ms=N in serve_args)
      res[$s]="$(wc -l < "$out/probe_$p1.jsonl") requests";;
    c4)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      step "c4 $p1${SN:+ (sampling $SN)}"
      cn=${p2:-4}; cf=${SD}c4_$p1$([ "$cn" = 4 ] || echo "_n$cn").txt   # c4:V[:N] N concurrent streams (default 4)
      (cd "$out" && "$T" "$B/c4_steady.py" "$url" "$cn" --model "$cardid" --thinking "$TH" "${SA[@]}" --runs 3 | grep --line-buffered '^{' | tee -a "$cf")   # one warm-up, 3 timed runs
      echo "{\"session_end\": \"$p1\"}" >> "$out/$cf"   # one serve session ends
      res[$s]=$("$T" -c "import json,statistics as st; print('$p1 c4$([ "$cn" = 4 ] || echo " n$cn") median', st.median(r['agg_tps'] for l in open('$out/$cf') if 'agg_tps' in (r := json.loads(l))))");;
    llama)   # llama:N[:long|-][:N_MAX]
      bc_llama "${p3:-}"; bc_try && { res[$s]=$BCRES; continue; }
      llama_up "${p3:-}" || { res[$s]=ERROR; continue; }
      nm=$(echo "$LSPEC" | grep -oE "n-max [0-9]+" | grep -oE "[0-9]+"); nm=${nm:-0}; lf=${SD}perf_llamacpp${bkt}_n$nm.jsonl
      bc_snap "$lf" "tps_llamacpp${bkt}_n$nm.jsonl"
      cp "$out/llamacpp_args$bkt.txt" "$out/llamacpp_args$bkt.n$nm.txt" 2>/dev/null   # the arguments of THIS n-max (the plain file is overwritten per server start)
      step "llama.cpp$bkt n-max $nm perf x $p1 ${p2:-} (thinking $TH${SN:+, sampling $SN})"
      step_start "$out/$lf"
      for i in $(seq 1 "$p1"); do
        # every run on a fresh server: perf.py decodes the same fixed texts each run (methodology rule 5), and a server's state from an
        # earlier run (ngram-mod's n-gram pool persists across requests) would otherwise draft them from run 1's text
        if [ "$i" -gt 1 ]; then LSPEC=; llama_up "${p3:-}" || { rf=$i; break; }; fi
        (cd "$out" && "$T" "$B/perf.py" "$lurl" "llamacpp${bkt}-n$nm" --kind llama --no-campaign --thinking "$TH" --repeat-rows "$rrows" ${p2k:+--prompts-2k "$p2k"} --log "$lf" "${SA[@]}" ${p2:+--long} | tail -1)
        echo "{\"session_end\": \"llamacpp$bkt-n$nm\"}" >> "$out/$lf"   # each llama.cpp run is a session (on its own server): make_info.py perf takes the median of the runs
      done
      step_failed "$out/$lf" llama.cpp && { res[$s]=ERROR; continue; }
      [ -z "${p2:-}" ] && [ -z "$SN" ] && "$T" "$here/.github/scripts/llama_decode.py" "$lurl" 2 --think "$TH" --log "$out/tps_llamacpp${bkt}_n$nm.jsonl"
      bc_save "$lf" "tps_llamacpp${bkt}_n$nm.jsonl" -- "llamacpp_args$bkt.n$nm.txt" "llamacpp_release$bkt.sha256"
      res[$s]=$("$T" -c "
import json,statistics as st; r=[json.loads(l) for l in open('$out/$lf')]
k='decode_tps_32k' if '${p2:-}' else 'decode_tps'
print('llamacpp$bkt n-max $nm', k, [x.get(k) for x in r if x.get(k)], 'median', round(st.median(v), 2) if (v := [x[k] for x in r if x.get(k)]) else 'n/a (no row served: beyond the served context)')");;
    vllm)   # vllm:N[:long]: the vLLM baseline of a safetensors card, N runs, each on a fresh server (the card's drafting config), perf.py --kind vllm
      vllm_up on || { res[$s]=ERROR; echo "vllm: $(tail -2 "$out/vllm_serve_on.log" 2>/dev/null | tr '\n' ' ' | cut -c1-300)" > "$out/vllm_error.txt"; continue; }
      vllmkv=$(grep -o "cache size: [0-9][0-9,]* tokens" "$out/vllm_kv_on.txt" 2>/dev/null | grep -o "[0-9][0-9,]*" | tr -d ',')
      if [ -n "${p2:-}" ] && [ -n "$vllmkv" ] && [ "$vllmkv" -lt 40000 ]; then   # the long rows (8k/16k/32k documents, decode after 32k) can never finish: vLLM would wait for KV blocks forever
        echo "vLLM's KV cache holds $vllmkv tokens: the 8k/16k/32k rows are not measured" | tee "$out/vllm_note.txt"
        res[$s]="SKIP (vLLM KV cache $vllmkv tokens)"; continue
      fi
      step "vllm perf x $p1 ${p2:-} (thinking $TH${SN:+, sampling $SN})"
      step_start "$out/${SD}perf_vllm_n$p1.jsonl"
      for i in $(seq 1 "$p1"); do
        if [ "$i" -gt 1 ]; then VLLM_MODE=; vllm_up on || { rf=$i; break; }; fi   # every run on a fresh server (its prefix cache holds run 1's texts)
        (cd "$out" && timeout 3600 "$T" "$B/perf.py" "$vurl" vllm --kind vllm --model vllm-card --no-campaign --thinking "$TH" --repeat-rows "$rrows" ${p2k:+--prompts-2k "$p2k"} --log "${SD}perf_vllm_n$p1.jsonl" "${SA[@]}" ${p2:+--long} | tail -1)
        echo "{\"session_end\": \"vllm\"}" >> "$out/${SD}perf_vllm_n$p1.jsonl"
        cp "$out/vllm_serve_on.log" "$out/vllm_serve_on.run$i.log" 2>/dev/null   # every run's server log (the next run's start replaces it)
      done
      step_failed "$out/${SD}perf_vllm_n$p1.jsonl" vllm && { res[$s]=ERROR; continue; }
      res[$s]=$("$T" -c "
import json,statistics as st; r=[json.loads(l) for l in open('$out/${SD}perf_vllm_n$p1.jsonl') if l.startswith('{\"label')]
k='decode_tps_32k' if '${p2:-}' else 'decode_tps'
print('vllm', k, [x.get(k) for x in r if x.get(k)], 'median', round(st.median(v), 2) if (v := [x[k] for x in r if x.get(k)]) else 'n/a')");;
    vllmc4)   # vllmc4:N: 4 streams on vLLM without drafting (its drafted load is not measured: the card says so), N runs of c4_steady.py
      vllm_up off || { res[$s]=ERROR; echo "vllm: $(tail -2 "$out/vllm_serve_off.log" 2>/dev/null | tr '\n' ' ' | cut -c1-300)" > "$out/vllm_error.txt"; continue; }
      step "vllm c4"
      cn=${p1:-3}
      (cd "$out" && timeout $((1800 * cn)) "$T" "$B/c4_steady.py" "$vurl" 4 --model vllm-card --kind vllm --thinking "$TH" "${SA[@]}" --runs "$cn" 2> "c4_vllm_err.txt" | grep --line-buffered '^{' | tee -a "${SD}c4_vllm_n$cn.txt")   # one warm-up, cn timed runs
      # 4 streams that never decode together (the engine serves fewer at a time: KV / state blocks): the engine's own message is the card's note
      grep -q agg_tps "$out/${SD}c4_vllm_n$cn.txt" 2>/dev/null || { echo "vLLM could not run 4 concurrent streams: $(tail -1 "$out/c4_vllm_err.txt" | cut -c1-200)" > "$out/vllm_note_c4.txt"; res[$s]="no 4-stream rate (vllm_note_c4.txt)"; vllm_down; continue; }
      echo "{\"session_end\": \"vllm\"}" >> "$out/${SD}c4_vllm_n$cn.txt"
      res[$s]=$("$T" -c "import json,statistics as st; print('vllm c4 median', st.median(r['agg_tps'] for l in open('$out/${SD}c4_vllm_n$cn.txt') if 'agg_tps' in (r := json.loads(l))))");;
    gufoperf)   # gufoperf:N[:long]: Gufo serving its own model with its drafting, perf.py --kind gufo N times, each on a fresh server (each run a session, as llama.cpp's)
      bc_gufo on; bc_try && { res[$s]=$BCRES; continue; }
      gufo_up on || { res[$s]=ERROR; continue; }
      bc_snap "${SD}perf_gufo.jsonl"
      step "gufo perf x $p1 ${p2:-} (thinking $TH${SN:+, sampling $SN})"
      step_start "$out/${SD}perf_gufo.jsonl"
      for i in $(seq 1 "$p1"); do
        if [ "$i" -gt 1 ]; then GUFO_MODE=; gufo_up on || { rf=$i; break; }; fi   # every run on a fresh server (methodology rule 5: the same texts each run)
        (cd "$out" && timeout 3600 "$T" "$B/perf.py" "$gurl" gufo --kind gufo --model gufo-card --no-campaign --thinking "$TH" --repeat-rows "$rrows" ${p2k:+--prompts-2k "$p2k"} --log "${SD}perf_gufo.jsonl" "${SA[@]}" ${p2:+--long} | tail -1)
        echo "{\"session_end\": \"gufo\"}" >> "$out/${SD}perf_gufo.jsonl"
        curl -sf "$gurl/metrics" > "$out/gufo_metrics_on_$(date +%s).txt" 2>/dev/null
        docker logs "$GCONT" > "$out/gufo_serve_on.run$i.log" 2>&1   # every run's server log (the next run replaces the container)
      done
      step_failed "$out/${SD}perf_gufo.jsonl" gufo && { res[$s]=ERROR; continue; }
      bc_save "${SD}perf_gufo.jsonl" -- gufo_args_on.txt gufo_version.txt gufo_model.txt
      res[$s]=$("$T" -c "
import json,statistics as st; r=[json.loads(l) for l in open('$out/${SD}perf_gufo.jsonl') if l.startswith('{\"label')]
k='decode_tps_32k' if '${p2:-}' else 'decode_tps'
print('gufo', k, [x.get(k) for x in r if x.get(k)], 'median', round(st.median(v), 2) if (v := [x[k] for x in r if x.get(k)]) else 'n/a')");;
    gufoc4)   # gufoc4[:N]: 4 streams on Gufo without drafting (4 sessions), N (default 3) runs of c4_steady.py
      bc_gufo off; bc_try && { res[$s]=$BCRES; continue; }
      gufo_up off || { res[$s]=ERROR; continue; }
      bc_snap "${SD}c4_gufo.txt"
      step "gufo c4"
      (cd "$out" && timeout $((1800 * ${p1:-3})) "$T" "$B/c4_steady.py" "$gurl" 4 --model gufo-card --thinking "$TH" "${SA[@]}" --runs "${p1:-3}" | grep --line-buffered '^{' | tee -a "${SD}c4_gufo.txt")   # one warm-up, N timed runs
      echo "{\"session_end\": \"gufo\"}" >> "$out/${SD}c4_gufo.txt"
      docker logs "$GCONT" > "$out/gufo_serve_off.log" 2>&1
      bc_save "${SD}c4_gufo.txt" -- gufo_args_off.txt gufo_version.txt gufo_model.txt
      res[$s]=$("$T" -c "import json,statistics as st; print('gufo c4 median', st.median(r['agg_tps'] for l in open('$out/${SD}c4_gufo.txt') if 'agg_tps' in (r := json.loads(l))))");;
    gufoc4d)   # gufoc4d[:N]: 4 streams on Gufo with its drafting (4 sessions), N (default 3) runs of c4_steady.py
      [ "$(q "print((j.get('gufo') or e.get('gufo') or {}).get('speculative') or 'off')")" != off ] || { res[$s]="SKIP (gufo speculative off: no drafted load)"; continue; }
      bc_gufo c4on; bc_try && { res[$s]=$BCRES; continue; }
      gufo_up c4on || { res[$s]=ERROR; continue; }
      bc_snap "${SD}c4_gufo_drafted.txt"
      step "gufo c4 drafted"
      (cd "$out" && timeout $((1800 * ${p1:-3})) "$T" "$B/c4_steady.py" "$gurl" 4 --model gufo-card --thinking "$TH" "${SA[@]}" --runs "${p1:-3}" | grep --line-buffered '^{' | tee -a "${SD}c4_gufo_drafted.txt")   # one warm-up, N timed runs
      echo "{\"session_end\": \"gufo\"}" >> "$out/${SD}c4_gufo_drafted.txt"
      docker logs "$GCONT" > "$out/gufo_serve_c4on.log" 2>&1
      bc_save "${SD}c4_gufo_drafted.txt" -- gufo_args_c4on.txt gufo_version.txt gufo_model.txt
      res[$s]=$("$T" -c "import json,statistics as st; print('gufo c4 drafted median', st.median(r['agg_tps'] for l in open('$out/${SD}c4_gufo_drafted.txt') if 'agg_tps' in (r := json.loads(l))))");;
    llamac4)   # llamac4[:N_MAX]
      bc_llama "${p1:-}"; bc_try && { res[$s]=$BCRES; continue; }
      llama_up "${p1:-}" || { res[$s]=ERROR; continue; }
      nm=$(echo "$LSPEC" | grep -oE "n-max [0-9]+" | grep -oE "[0-9]+"); nm=${nm:-0}   # 0: no drafting
      bc_snap "${SD}c4_llamacpp${bkt}_n$nm.txt"
      step "llama.cpp$bkt n-max $nm c4${SN:+ (sampling $SN)}"
      (cd "$out" && "$T" "$B/c4_steady.py" "$lurl" 4 --thinking "$TH" "${SA[@]}" --runs 3 | grep --line-buffered '^{' | tee -a "${SD}c4_llamacpp${bkt}_n$nm.txt")   # one warm-up, 3 timed runs
      echo "{\"session_end\": \"llamacpp$bkt-n$nm\"}" >> "$out/${SD}c4_llamacpp${bkt}_n$nm.txt"
      bc_save "${SD}c4_llamacpp${bkt}_n$nm.txt" -- "llamacpp_args$bkt.txt" "llamacpp_release$bkt.sha256"
      res[$s]=$("$T" -c "import json,statistics as st; print('llamacpp$bkt n-max $nm c4 median', st.median(r['agg_tps'] for l in open('$out/${SD}c4_llamacpp${bkt}_n$nm.txt') if 'agg_tps' in (r := json.loads(l))))");;
    textmatch)   # textmatch:V: first 50 generated tokens of perf.py's prompts, Loom V then llama.cpp (one at a time)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      "$T" "$B/text_match.py" save "$url" "$out/text_$p1.json" --model "$cardid" --tokenizer "$card/tokenizer.json" --thinking "$TH" | tail -1
      llama_up || { res[$s]=ERROR; continue; }
      "$T" "$B/text_match.py" compare "$lurl" "$out/text_$p1.json" --tokenizer "$card/tokenizer.json" --thinking "$TH" | tee "$out/textmatch_$p1.log"
      res[$s]=$(grep TEXT_MATCH "$out/textmatch_$p1.log" | cut -c1-200);;
    consistency)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      # as gates.sh runs it: --pkg and a llama.cpp reference (no drafting) to judge any divergence as a near-tie
      LLAMACPP_DIR=${LLAMACPP_DIR:-$("$B/fetch_llamacpp.sh" "$WORK/llamacpp" "$tag" | tail -1)}; export LLAMACPP_DIR
      ( unset LLAMA_SPEC; "$B/llamacpp_server.sh" "$gguf" "$LLAMA_PORT" 1 8192 | tail -1 )
      step "consistency $p1 x $p2"; nd=0; np=0; nc=0
      for i in $(seq 1 "$p2"); do
        LOOM_KIT=$(probe_kit "$p1") "$T" "$B/consistency.py" "$url" --model "$cardid" --pkg "$D/$p1/pkg" --llama "$lurl" > "$out/consistency_${p1}_$i.log" 2>&1
        grep -q "NOT DETERMINISTIC" "$out/consistency_${p1}_$i.log" && nd=$((nd + 1))
        grep -q "^PASS$" "$out/consistency_${p1}_$i.log" && np=$((np + 1))
        grep -q "identical when concurrent: \[.*False" "$out/consistency_${p1}_$i.log" && nc=$((nc + 1))
        echo "  $i: $(grep -E "^(PASS|FAIL)$" "$out/consistency_${p1}_$i.log") $(head -1 "$out/consistency_${p1}_$i.log" | cut -c1-200)"
      done
      "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1
      res[$s]="PASS $np/$p2, nondeterministic $nd/$p2, concurrent near-tie divergences $nc/$p2";;
    determinism)
      [ -f "$B/determinism.py" ] || { res[$s]="no determinism.py"; continue; }
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      step "determinism $p1 conc $p2 reps $p3"
      "$T" "$B/determinism.py" "$url" --model "$cardid" --conc "$p2" --reps "$p3" --log "$out/determinism_${p1}_c$p2.jsonl" \
        > "$out/determinism_${p1}_c$p2.log" 2>&1
      tail -3 "$out/determinism_${p1}_c$p2.log"; res[$s]=$(tail -1 "$out/determinism_${p1}_c$p2.log" | cut -c1-120);;
    coldrepeat)   # coldrepeat:V[:N]: N fresh servers, cold + warm long greedy requests; all runs' texts identical per kind
      rm -f "$out/coldrepeat_$p1.jsonl"; crok=1; crn=${p2:-4}
      for i in $(seq 1 "$crn"); do
        serve_alone "$p1" || { crok=0; break; }
        step "coldrepeat $p1 run $i"
        "$T" "$B/cold_repeat.py" run "$url" --model "$cardid" --log "$out/coldrepeat_$p1.jsonl" > "$out/coldrepeat_${p1}_$i.log" 2>&1 \
          || { crok=0; tail -3 "$out/coldrepeat_${p1}_$i.log"; break; }
        tail -3 "$out/coldrepeat_${p1}_$i.log"
      done
      [ $crok = 1 ] || { res[$s]="ERROR: a server or request failed (coldrepeat_${p1}_*.log)"; continue; }
      "$T" "$B/cold_repeat.py" check "$out/coldrepeat_$p1.jsonl" --runs "$crn" | tee "$out/coldrepeat_$p1.log"
      res[$s]=$(tail -1 "$out/coldrepeat_$p1.log" | cut -c1-200);;
    ktest)
      fam=$("$T" -c "import json, sys; print((json.load(open(sys.argv[1])).get('family') or {}).get('name') or '')" "$D/$p1/pkg/llm_config.json" 2>/dev/null)
      if [ -n "$fam" ]; then   # a family generator's templates: their library's loom_test targets (kernel_tests.py), on the GPU
        for f in "$LOOM_SERVE_STATE"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done
        step "kernel tests $p1 ($fam templates)"; kt=$D/$p1/ktest; rm -rf "$kt"; mkdir -p "$kt"
        tar xzf "${KIT[$p1]:-$SK/loom-port-llm/starter}/$fam/kernel_tests.tar.gz" -C "$kt" || { res[$s]=ERROR; continue; }
        sdk_root "$p1" || { res[$s]=ERROR; continue; }   # the SDK the variant is served with (its templates' ABI)
        "$T" "$B/kernel_tests.py" "$kt" "$(cd "$kt" && ls -d model/*/*/test | head -1)" --loom-test "$SDKR/.venv/bin/loom-test" --loom-link "$SDKR/.venv/bin/loom-link" \
          --device amdgpu -o "$out/ktest_$p1.json" > "$out/ktest_$p1.log" 2>&1; rc=$?
        tail -5 "$out/ktest_$p1.log" | cut -c1-240
        tot=$(grep -oE "^[0-9]+/[0-9]+ passed" "$out/ktest_$p1.log" | tail -1)   # the PASS/FAIL prefix is what uplift_qualify.py read_gates reads
        res[$s]="$([ $rc = 0 ] && [ -n "$tot" ] && [ "${tot%%/*}" = "$(echo "${tot#*/}" | cut -d' ' -f1)" ] && echo PASS || echo FAIL) ($tot; $fam templates)"; continue
      fi
      grep -q '"catalog"' "$card/llm_config.json" && { res[$s]="SKIP (catalog package: no generated kernel tests)"; continue; }
      [ "$carried" = 1 ] && { res[$s]="SKIP (a package from a kit not in this repo, fleet/carried.json: no generated kernel tests)"; continue; }
      serve_alone "$p1" >/dev/null 2>&1; for f in "$LOOM_SERVE_STATE"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done
      step "kernel tests $p1"; kt=$D/$p1/ktest; rm -rf "$kt"
      kenv=$(qv "$p1" "print(' '.join(f'{k}={x}' for k, x in (v.get('build') or {}).items()))")   # the variant's build env (e.g. GEMM_F16O) shapes the test cases too
      # the choices the knowledge base resolved for the rebuilt package (resolved.env of its llm_config.json: a model node's rules, not only the variant's build env) shape the cases too
      renv=$("$T" -c "import json, sys; print(' '.join(f'{k}={x}' for k, x in ((json.load(open(sys.argv[1])).get('resolved') or {}).get('env') or {}).items() if x is not None))" "$D/$p1/pkg/llm_config.json" 2>/dev/null)
      # Test discovery resolves pkg/program relative to the config. Keep it within this variant.
      if [ ! -f "$D/$p1/cfg.json" ]; then cp "$D/cfg.json" "$D/$p1/cfg.json" || exit 1; fi
      # A package whose presets select different program sets (model.json "programs": e.g. chat-r9700 -> program/rdna4/):
      # the cases test the llm.loom of the preset this runner serves (a fixture package whose program/ is that set's directory)
      kpkg=$D/$p1/pkg; kcfg=$D/$p1/cfg.json
      klib=$("$T" -c "import json, sys, pathlib; m = json.load(open(sys.argv[1])); p = m['presets'][sys.argv[2] or next(iter(m['presets']))]; prov = p.get('programs'); libs = ((m.get('programs') or {}).get(prov) or {}).get('libraries') or [] if isinstance(prov, str) else []; libs = [l['path'] if isinstance(l, dict) else l for l in libs]; print(next((l for l in libs if pathlib.Path(l).name == 'llm.loom'), ''))" "$kpkg/model.json" "$(pkg_preset "$kpkg/model.json")") || klib=""
      if [ -n "$klib" ] && [ "$klib" != program/llm.loom ] && [ -f "$kpkg/$klib" ]; then
        kfx=$D/$p1/kt-fixture; rm -rf "$kfx"; mkdir -p "$kfx/pkg"; cp "$kcfg" "$kfx/cfg.json"
        for f in "$kpkg"/*; do b=$(basename "$f"); if [ "$b" = program ]; then ln -s "$kpkg/$(dirname "$klib")" "$kfx/pkg/program"; else ln -s "$f" "$kfx/pkg/$b"; fi; done
        echo "kernel tests of $klib (the preset this runner serves)"; kpkg=$kfx/pkg; kcfg=$kfx/cfg.json
        # that set's own resolved choices (llm_config_<set>.json next to llm_config.json: e.g. its context cap and QSA cache layout)
        kset=$D/$p1/pkg/llm_config_$(basename "$(dirname "$klib")").json
        [ -f "$kset" ] && renv=$("$T" -c "import json, sys; print(' '.join(f'{k}={x}' for k, x in ((json.load(open(sys.argv[1])).get('resolved') or {}).get('env') or {}).items() if x is not None))" "$kset" 2>/dev/null)
        # and the fixture config carries that set's resolved block, so kb_choices.apply_for_tests does not add the default set's
        # switches the set leaves unset (e.g. a Strix Halo-only context lift or recurrence variant on the R9700 set)
        # and that set's own MTP sidecar (llm_config mtp.gguf_device: this runner fetched only that set's parameter files)
        [ -f "$kset" ] && { "$T" -c "import json, os, sys; c = json.load(open(sys.argv[1])); s = json.load(open(sys.argv[2])); c['resolved'] = s.get('resolved'); m = (s.get('mtp') or {}).get('gguf'); c.update(mtp=dict(c['mtp'], gguf=os.path.basename(m))) if m and c.get('mtp') else None; json.dump(c, open(sys.argv[1], 'w'), indent=1)" "$kcfg" "$kset" || exit 1; }
      fi
      ( cd "${KIT[$p1]}" && env $renv $kenv LLM_DRAFT="$("$T" -c "import json, sys; print(json.dumps(json.load(open(sys.argv[1])).get('draft')))" "$D/$p1/pkg/llm_config.json")" \
          "$T" make_kernel_tests.py "$kcfg" "$kt" ) > "$out/ktest_make_$p1.log" 2>&1 || { tail "$out/ktest_make_$p1.log"; res[$s]=ERROR; continue; }
      "${KIT[$p1]}/run_kernel_tests.sh" "$kpkg" "$kt" > "$out/ktest_$p1.log" 2>&1; rc=$?
      mkdir -p "$out/ktest_err_$p1"; cp "$kt"/err*.txt "$out/ktest_err_$p1/" 2>/dev/null; [ -d "$kt/each" ] && cp "$kt"/each/*.err "$out/ktest_err_$p1/" 2>/dev/null   # loom-test diagnostics (a device fault's per-case runs)
      grep -v "^PASS" "$out/ktest_$p1.log" | tail -15
      tot=$(grep -oE "^[0-9]+/[0-9]+ passed" "$out/ktest_$p1.log" | tail -1)
      res[$s]="$([ $rc = 0 ] && [ -n "$tot" ] && [ "${tot%%/*}" = "$(echo "${tot#*/}" | cut -d' ' -f1)" ] && echo PASS || echo FAIL) ($tot; $(grep -c '^SKIP' "$out/ktest_$p1.log") skipped)";;
    vtest)   # vtest:V[:HxW]  the image tower on this GPU: the encoder kernel cases vs NumPy, then the whole encoder on the package's own weights vs ref_vit.py
      python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('vision') else 1)" "$D/$p1/pkg/llm_config.json" || { res[$s]="SKIP (no image input)"; continue; }
      for f in "$LOOM_SERVE_STATE"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done
      step "vision tests $p1"; vt=$D/$p1/vtest; rm -rf "$vt"; mkdir -p "$vt"; vh=${p2:-320x224}
      export VISION_TEST_DIR=$vt VENV=${VENV:-$root/.venv} PY=$T; [ -n "$RDEV" ] && export VISION_TEST_RDNA4=1   # gfx12: the kernel cases launch the K_rdna4 twins
      ( cd "${KIT[$p1]}/vision/tests" && bash run_tests.sh ) > "$out/vtest_$p1.log" 2>&1; rc=$?
      # the whole encoder: a safetensors package reads the checkpoint's tensors (CFG.json CHECKPOINT), a GGUF package its mmproj
      eargs=$(c="$D/$p1/pkg/llm_config.json"; if [ "$("$T" "$B/pkg_file.py" "$c" vision.source)" = safetensors ]; then echo "$c $("$T" "$B/pkg_file.py" "$c" weights.files.0)"; else "$T" "$B/pkg_file.py" "$c" vision.mmproj; fi)
      venv_env=$("$T" -c "import json,sys; print(' '.join(f'{k}={v}' for k, v in (json.load(open(sys.argv[1])).get('resolved') or {}).get('env', {}).items() if k.startswith('VISION_')))" "$D/$p1/pkg/llm_config.json")
      vbenv=$(qv "$p1" "print(' '.join(f'{k}={x}' for k, x in (v.get('build') or {}).items() if k.startswith('VISION_')))")   # and the variant's build env (an A/B of a vision choice)
      ( cd "${KIT[$p1]}/vision" && env $venv_env $vbenv "$T" test_encoder.py --nowrite $eargs "${vh%x*}" "${vh#*x}" ) > "$out/vtest_encoder_$p1.log" 2>&1   # the package's resolved vision choices
      tail -3 "$out/vtest_encoder_$p1.log"
      grep -q "^ENCODER PASS" "$out/vtest_encoder_$p1.log" || rc=1
      res[$s]="$([ $rc = 0 ] && echo PASS || echo FAIL) ($(grep -c '^PASS' "$out/vtest_$p1.log") kernel cases passed, $(grep -c '^FAIL\|^COMPILE' "$out/vtest_$p1.log") failed; encoder $vh: $(grep -o '^ENCODER [A-Z]*' "$out/vtest_encoder_$p1.log" | tail -1))";;
    logits)   # logits:V[:N_PROMPTS]  (loom-skills#736): V's package through the Gufo bundle with the logits capability on, checked on this GPU
      free_gpu   # the GPU is the bundle's (and the undrafted llama.cpp reference's) alone
      gufo_bundle || { echo '{"verdict": "NOT_SUPPORTED", "note": "no gufo bundle on this job (set bundle or GUFO_BUNDLE)", "gates": {}}' > "$out/logits_$p1.json"; res[$s]="not supported (no gufo bundle)"; continue; }
      LLAMACPP_DIR=${LLAMACPP_DIR:-$("$B/fetch_llamacpp.sh" "$WORK/llamacpp" "$tag" | tail -1)}; export LLAMACPP_DIR
      ( unset LLAMA_SPEC; "$B/llamacpp_server.sh" "$gguf" "$LLAMA_PORT" 1 8192 | tail -1 ) || { res[$s]=ERROR; continue; }
      step "logits $p1 (bundle $GUFO_BUNDLE)"
      budget_args=()
      if [ -n "$RDEV" ] && [ -f "$GUFO_BUNDLE/embed_probe_memory_bytes" ]; then
        vmem=$(qv "$p1" "print(v.get('memory_bytes') or '$mem')")
        if [[ "$vmem" =~ ^[1-9][0-9]*$ ]]; then budget_args=(--memory-bytes "$vmem"); fi
      fi
      LOOM_KIT=$(probe_kit "$p1") "$T" "$here/.github/scripts/logits_check.py" "$D/$p1/pkg" "$out/logits_$p1.json" --bundle "$GUFO_BUNDLE" --llama "$lurl" --llama-stop "$B/llamacpp_server.sh --stop $LLAMA_PORT" --prompts "${p2:-6}" --preset "$(pkg_preset "$D/$p1/pkg/model.json")" \
        "${budget_args[@]}" > "$out/logits_$p1.log" 2>&1; rc=$?
      tail -3 "$out/logits_$p1.log" | cut -c1-300
      "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1
      res[$s]=$(grep -h "^LOGITS" "$out/logits_$p1.log" | tail -1 | cut -c1-300); [ -n "${res[$s]}" ] || res[$s]="ERROR rc=$rc";;
    gufo)   # gufo:V  Gufo conformance on V's package (gufo run_conformance.sh: --loom-logits=on, conformance.py --logits, logits_check.py)
      free_gpu
      gufo_bundle || { echo '{"verdict": "NOT_SUPPORTED", "note": "no gufo bundle on this job (set bundle or GUFO_BUNDLE)", "gates": {}}' > "$out/conformance_$p1.json"; res[$s]="not supported (no gufo bundle)"; continue; }
      step "gufo conformance $p1 (bundle $GUFO_BUNDLE)"
      gp=$(pkg_preset "$D/$p1/pkg/model.json")
      EXTRA_GUFO_ARGS="${gp:+--loom-preset $gp}" BUNDLE=$GUFO_BUNDLE "$GUFO_BUNDLE/validation/devlab/run_conformance.sh" "$D/$p1/pkg" "$out/gufo_$p1" 8181 > "$out/gufo_$p1.log" 2>&1; rc=$?
      tail -4 "$out/gufo_$p1.log" | cut -c1-300
      res[$s]=$("$T" "$here/.github/scripts/gufo_gate.py" "$out/gufo_$p1" "$out/conformance_$p1.json" "$rc" 2>&1 | tail -1 | cut -c1-300);;
    smoke)   # smoke:V  one served chat request (the iterate preset's whole functional check: build, serve, answer; func:V is the full list)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      step "smoke $p1"
      "$T" - "$url" "$cardid" > "$out/smoke_$p1.log" 2>&1 <<'PY'
import json, sys, urllib.request
url, model = sys.argv[1:3]
req = urllib.request.Request(url + "/v1/chat/completions", json.dumps({"model": model, "max_tokens": 16, "temperature": 0,
        "messages": [{"role": "user", "content": "Reply with one short sentence about the sea."}]}).encode(), {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=300))
m = r["choices"][0]["message"]
t = (m.get("content") or m.get("reasoning_content") or m.get("reasoning") or "").strip()
print("SMOKE", "PASS" if t else "FAIL", repr(t[:80]))
sys.exit(0 if t else 1)
PY
      res[$s]=$(tail -1 "$out/smoke_$p1.log" | cut -c1-200); [ -n "${res[$s]}" ] || res[$s]=ERROR;;
    overcapacity)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      LOOM_KIT=$(probe_kit "$p1") "$T" "$B/ctx_admit.py" "$D/$p1/pkg" "$url" --preset "$(pkg_preset "$D/$p1/pkg/model.json")" \
        --over-capacity --out "$out/overcapacity_$p1.json" > "$out/overcapacity_$p1.log" 2>&1
      res[$s]=$([ $? = 0 ] && echo PASS || echo FAIL);;
    longout)   # longout:V[:N]: one request of N output tokens (default: the served preset's max_tokens, at most 8192) runs to the cap (r9700_func.py --max-tokens)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      step "long output $p1"
      dm=$("$T" -c "import json,sys; m=json.load(open(sys.argv[1])); p=sys.argv[2] or next(iter(m['presets'])); print(m['presets'][p]['execution'].get('max_tokens') or '')" "$D/$p1/pkg/model.json" "$SERVED_PRESET")
      lo=${p2:-$(( ${dm:-0} < 8192 ? ${dm:-0} : 8192 ))}   # the explicit request: N, or the default capped at 8192 (a request a model writes past; a natural end before N fails)
      [ "$lo" = 0 ] && lo=
      [ -n "$lo" ] || { res[$s]="ERROR: the served preset sets no max_tokens: give longout:$p1:N"; continue; }
      # the preset's default too: a request without max_tokens runs to it (a package without a preset max_tokens has no default to check)
      "$T" "$here/.github/scripts/r9700_func.py" "$url" "$cardid" "$out/longout_$p1.json" --max-tokens "$lo" ${dm:+--default-max-tokens "$dm"} \
        --only max_output_tokens,default_output_tokens 2>&1 | tee "$out/longout_$p1.log"
      if [ -n "$dm" ]; then lod=", default $dm"; else lod=", no preset default"; fi
      res[$s]="$(tail -1 "$out/longout_$p1.log") (max_tokens $lo$lod)";;
    func)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      step "functional checks $p1"
      curl -fsSL --retry 2 "$base/info.json" -o "$out/info_card.json" 2>/dev/null || rm -f "$out/info_card.json"
      fa=(); { grep -q '"vision"' "$card/llm_config.json" || grep -q '"vision"' "$D/$p1/pkg/llm_config.json"; } 2>/dev/null && fa+=(--vision)   # the card's, or the rebuilt package's image input
      "$T" "$here/.github/scripts/r9700_func.py" "$url" "$cardid" "$out/func_$p1.json" ${fa[@]+"${fa[@]}"} $([ -f "$out/info_card.json" ] && echo --info "$out/info_card.json") 2>&1 | tee "$out/func_$p1.log"
      curl -s --max-time 20 "$url/v1/status" > "$out/status_$p1.json" 2>/dev/null   # per component: phase, and the load error of a failed one
      res[$s]=$(tail -1 "$out/func_$p1.log");;
    vllmdet)   # vllmdet:V : vLLM's run-to-run determinism: the dev golden prompt set recorded twice (salts a, b), token for token; the card's golden2 question
      [ -n "$safetensors" ] || { res[$s]="ERROR: not a safetensors package"; continue; }
      free_gpu   # nothing else on the GPU: only the reference runs
      export VLLM_VENV=$WORK/vllm-venv-${VLLM_VERSION:-0.18.0} LLAMA_CACHE=$D/$p1/bench/det_cache LLAMA_CACHE_BUILD=vllm-${VLLM_VERSION:-0.18.0}
      step "vLLM determinism $p1"; t1=$(date +%s)
      "$B/vllm_server.sh" "$gguf" "$LLAMA_PORT" 4096 > "$out/vllm_start.log" 2>&1; tail -2 "$out/vllm_start.log"
      ( export LOOM_KIT; LOOM_KIT=$(probe_kit "$p1"); cd "$D/$p1" && mkdir -p bench && cd bench && for salt in a b; do
          "$T" "$B/golden.py" "$D/$p1/pkg" "det_$salt.json" --llama "$lurl" --short 20 --long 1000,2000 --salt $salt || exit 1; done
        "$T" - <<'PY'
import json
a, b = (json.load(open(f"det_{s}.json")) for s in "ab")
same = sum(x["ids"] == y["ids"] for x, y in zip(a, b)); print(f"DETERMINISM {same}/{len(a)} prompts identical across two recordings")
PY
      ) > "$out/vllmdet_$p1.log" 2>&1; tail -1 "$out/vllmdet_$p1.log"
      cp "$D/$p1"/bench/det_*.json "$out/" 2>/dev/null; VLLM_STATE=$D/vllm-state "$B/vllm_server.sh" --stop "$LLAMA_PORT"
      res[$s]="$(grep -h DETERMINISM "$out/vllmdet_$p1.log" | tail -1) ($(( $(date +%s) - t1 )) s incl. install+load)";;
    admit)   # admit:V[:TOKENS]: ctx_admit.py on V served as configured (its execution context/pool): is a request of TOKENS (default ~ the served context) admitted? (the card's served context on the device)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      step "context admission $p1 ${p2:-}"
      (cd "$out" && LOOM_KIT=$(probe_kit "$p1") LOOM_PRESET=${SERVED_PRESET:-} "$T" "$B/ctx_admit.py" "$D/$p1/pkg" "$url" ${p2:+--tokens "$p2"} 2>&1 | tee "admit_${p1}${p2:+_$p2}.txt" | tail -3)
      res[$s]=$(tail -1 "$out/admit_${p1}${p2:+_$p2}.txt" | cut -c1-200);;
    fullctx)   # fullctx:V[:TOKENS]: one request of ~the served context that must finish (ctx_admit.py --complete): the card's context is a measured one
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      step "full-context request $p1 ${p2:-}"
      (cd "$out" && LOOM_KIT=$(probe_kit "$p1") LOOM_PRESET=${SERVED_PRESET:-} "$T" "$B/ctx_admit.py" "$D/$p1/pkg" "$url" ${p2:+--tokens "$p2"} --complete 2>&1 | tee "fullctx_${p1}${p2:+_$p2}.txt" | tail -3)
      res[$s]=$(tail -1 "$out/fullctx_${p1}${p2:+_$p2}.txt" | cut -c1-200);;
    fullctxf)   # fullctxf:V[:TOKENS]: fullctx with every advertised feature (ctx_admit.py --complete --features: thinking, a tool, the image)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      step "full-context request with every feature $p1 ${p2:-}"
      (cd "$out" && LOOM_KIT=$(probe_kit "$p1") LOOM_PRESET=${SERVED_PRESET:-} "$T" "$B/ctx_admit.py" "$D/$p1/pkg" "$url" ${p2:+--tokens "$p2"} --complete 3600 --features --out "fullctxf_${p1}.json" 2>&1 | tee "fullctxf_${p1}${p2:+_$p2}.txt" | tail -3)
      res[$s]=$(tail -1 "$out/fullctxf_${p1}${p2:+_$p2}.txt" | cut -c1-200);;
    cancelreuse)   # cancelreuse:V[:TOKENS]: cancel_reuse.py: a conversation of ~TOKENS (default 31000) tokens cancelled, then a follow-up that reuses its prompt cache must be answered and the server stay healthy
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      step "cancel and reuse $p1 ${p2:-}"
      (cd "$out" && LOOM_KIT=$(probe_kit "$p1") "$T" "$B/cancel_reuse.py" "$D/$p1/pkg" "$url" ${p2:+--tokens "$p2"} --out "cancelreuse_${p1}.json" 2>&1 | tee "cancelreuse_${p1}.txt" | tail -3)
      res[$s]=$(tail -1 "$out/cancelreuse_${p1}.txt" | cut -c1-200);;
    coldcapacity)   # explicitly selected experimental step; all ordinary serve/gate/perf paths are unchanged
      capdir="$out/coldcapacity_$p1"
      if COLD_CAPACITY_DIR="$capdir" serve_alone "$p1"; then
        cappreset=$(cat "$capdir/preset.txt")
        "$T" "$here/.github/scripts/cold_capacity.py" probe "$D/$p1/pkg" "$url" \
          ${cappreset:+--preset "$cappreset"} --out "$capdir" > "$capdir/probe.log" 2>&1
        caprc=$?
      else caprc=1; fi
      coldcapacity_stop
      if [ "$caprc" = 0 ] && "$T" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(not(d["identity_ok"] and d["amd_cards_observed"] and d["driver_used_counters_observed"] and d["stopped_by_marker"]))' "$capdir/memory_summary.json"; then
        res[$s]=PASS
      else res[$s]=ERROR; fi
      tail -1 "$capdir/probe.log" 2>/dev/null;;
    gates)
      serve_alone "$p1" || { res[$s]=ERROR; continue; }
      if [ -n "$safetensors" ]; then   # the reference is vLLM (gates.sh picks it from source.kind); VLLM_VERSION / VLLM_ROCM_VARIANT / VLLM_EXTRA_ENV come from the job's "env"
        export VLLM_VENV=$WORK/vllm-venv-${VLLM_VERSION:-0.18.0}   # one install per runner and version, reused by later jobs
      else
        LLAMACPP_DIR=${LLAMACPP_DIR:-$("$B/fetch_llamacpp.sh" "$WORK/llamacpp" "$tag" | tail -1)}; export LLAMACPP_DIR LLAMA_CACHE_BUILD=$tag
      fi
      export LOOM_KIT=${KIT[$p1]}
      if [ "$carried" = 1 ]; then   # carried (fleet/carried.json): no kit models the package's chat program; its renderers/<call_format> does
        cf=$("$T" -c "import json,sys; print((json.load(open(sys.argv[1])).get('chat') or {}).get('call_format') or '-')" "$D/$p1/pkg/llm_config.json")
        [ -f "$B/renderers/$cf/chat_probe.py" ] || { res[$s]="ERROR: carried package with call_format '$cf' has no renderers/$cf"; echo "RESULT $job $s: ${res[$s]}"; continue; }
        export LOOM_KIT=$B/renderers/$cf
      fi
      # The reference outputs are invariant inputs: they are restored before gates.sh runs, so a run whose requests are all cached never loads the
      # reference engine (vLLM was 72 % of a typical job). The committed store .github/devlab/reference_cache/<org>__<repo>__<ENGINE>.tgz
      # (skills/loom-benchmark/scripts/reference_cache.py), automatically: ENGINE = vllm-<VERSION> for a safetensors package (its checkpoint's repo),
      # llama-<BUILD> for a GGUF card (the card's repo). Keys: engine version + checkpoint revision / GGUF + request (prompt set, sampling): exact hits only.
      #  - "reference_cache": "PATH.tgz" (a job field, relative to the checkout) in addition: references an earlier job recorded (its gates_V/llama_cache.tgz);
      #    "reference_cache": "none" skips both (a deliberate cold recording).
      # A miss is recorded by this job (its llama_cache.tgz: `reference_cache.py merge` adds it to the store).
      rcache=$(q "print(j.get('reference_cache') or '')"); nref0=0; nref_hit=0
      mkdir -p "$D/$p1/bench"
      if [ "$rcache" != none ]; then
        if [ -n "$safetensors" ]; then
          rrepo=$("$T" -c "import json,sys; print((json.load(open(sys.argv[1])).get('source') or {}).get('repo', ''))" "$D/$p1/pkg/llm_config.json"); reng=vllm-${VLLM_VERSION:-0.18.0}
        else
          rrepo=$(q "print((j.get('card') or e.get('card') or '').split('@')[0])"); reng=llama-$tag
        fi
        [ -n "$rrepo" ] && nref_hit=$("$T" "$B/reference_cache.py" restore --repo "$rrepo" --engine "$reng" --into "$D/$p1/bench" 2>/dev/null || echo 0)
        echo "reference cache: $nref_hit entries restored from the committed store ($rrepo, $reng)"
      fi
      if [ -n "$rcache" ] && [ "$rcache" != none ]; then
        tar -xzf "$here/$rcache" -C "$D/$p1/bench" && echo "reference cache restored from $rcache"
      fi
      nref0=$("$T" "$B/reference_cache.py" count "$D/$p1/bench" 2>/dev/null || echo 0)
      # A package whose own GGUF llama.cpp cannot load (reference_models.json, keyed by its checkpoint): the reference loads the
      # publisher's mainline-layout file of the same tensors, sha256-pinned and fetched once per runner, and its answers are keyed by that file.
      rgguf=$gguf; rref=
      if [ -z "$safetensors" ]; then
        rref=$("$T" "$B/reference_model.py" "$D/$p1/pkg" --cache "$WORK/reference-gguf" --tag "$tag" 2> "$out/reference_model_$p1.log") \
          || { tail -2 "$out/reference_model_$p1.log"; res[$s]="ERROR: reference GGUF ($(tail -1 "$out/reference_model_$p1.log" | cut -c1-200))"; echo "RESULT $job $s: ${res[$s]}"; continue; }
        [ -n "$rref" ] && { rgguf=$rref; cat "$out/reference_model_$p1.log"; }
      fi
      step "gates $p1 LEVEL=$p2"
      ( unset LLAMA_SPEC; [ -n "$rref" ] && export REFERENCE_GGUF=$rref
        FORCE=1 LEVEL=$p2 PRESET=${SERVED_PRESET:-} "$B/gates.sh" "$D/$p1/pkg" "$url" "$rgguf" "$D/$p1/bench" "$LLAMA_PORT" ) > "$out/gates_$p1.out" 2>&1; rc=$?
      mkdir -p "$out/gates_$p1"; cp "$D/$p1"/bench/gates.json "$D/$p1"/bench/gates_*.log "$out/gates_$p1/" 2>/dev/null
      cp "$LOOM_SERVE_STATE/perf-$p1.log" "$out/gates_$p1/serve.log" 2>/dev/null   # the server's own log: why a request was dropped
      if [ -n "$safetensors" ]; then   # the card's reference statement, install/load/memory logs of the vLLM reference
        cp "$D/$p1"/bench/reference.json "$D/vllm-state"/vllm-*.{log,mem,json} "$out/gates_$p1/" 2>/dev/null
      fi
      # the recorded references (reusable: keyed by engine version + checkpoint / GGUF + request): `reference_cache.py merge` adds them to the committed store
      tar -C "$D/$p1/bench" -czf "$out/gates_$p1/llama_cache.tgz" llama_cache $([ -f "$D/$p1/bench/reference.json" ] && echo reference.json) 2>/dev/null
      nref1=$("$T" "$B/reference_cache.py" count "$D/$p1/bench" 2>/dev/null || echo 0)
      vl=n/a; [ -n "$safetensors" ] && { vl=no; [ -f "$D/vllm-state/vllm-$LLAMA_PORT.log" ] && vl=yes; }   # vllm-PORT.log exists only when vllm_server.sh started the engine
      echo "references: $nref0 cached before gates, $(( nref1 - nref0 )) recorded in this job, vLLM loaded: $vl" | tee "$out/gates_$p1/reference_cache.txt"
      res[$s]=$(grep -h "^GATES" "$out/gates_$p1.out" | tail -1 | cut -c1-300); [ -n "${res[$s]}" ] || res[$s]="rc=$rc"
      [ -f "$out/gates_$p1/reference_cache.txt" ] && res[$s]="${res[$s]} [$(cat "$out/gates_$p1/reference_cache.txt")]";;
    klref)   # klref:SHARD|short  the KL gate's f32 reference of corpus shard SHARD or of the short-prompt set (CPU only: kl/kl_job.sh)
      free_gpu
      LLAMACPP_DIR=${LLAMACPP_DIR:-$("$B/fetch_llamacpp.sh" "$WORK/llamacpp" "$tag" | tail -1)}; export LLAMACPP_DIR
      step "klref $p1"
      if [ "$p1" = short ]; then
        LOOM_KIT=$(probe_kit card) GGUF=$gguf KL_WORK=$D/kl KL_KIT_PY=$T "$B/kl/kl_job.sh" short-ref "$D/card/pkg" "$out" > "$out/klref_$p1.out" 2>&1; rc=$?
      else
        GGUF=$gguf KL_WORK=$D/kl "$B/kl/kl_job.sh" ref "$p1" "$out" > "$out/klref_$p1.out" 2>&1; rc=$?
      fi
      tail -8 "$out/klref_$p1.out"
      res[$s]=$(grep -h "^KLREF\|^FAIL" "$out/klref_$p1.out" | tail -1); [ -n "${res[$s]}" ] || res[$s]="ERROR rc=$rc";;
    kl|klllama)   # kl:V[:decode|prefill[:STRIDE]|short]  V's distributions vs the f32 reference, via the Gufo bundle; klllama[:LABEL[:short]]: llama.cpp (the card's build, GPU; KL_LLAMA_ARGS)
      # the reference: KL_REF_DIR, else shards this job made (klref steps), else the committed ones (.github/devlab/kl); short: its short/
      krd=${KL_REF_DIR:-}; [ -n "$krd" ] || { ls "$out"/ref_shard*.npz >/dev/null 2>&1 && krd=$out || krd=$here/.github/devlab/kl/$(basename "${repo_ref%@*}"); }
      short=; [ "$p2" = short ] && short=1
      if [ -n "$short" ]; then [ -s "$out/short/ref_shard0.npz" ] && krd=$out/short || krd=${KL_REF_DIR:-$here/.github/devlab/kl/$(basename "${repo_ref%@*}")}/short; fi
      free_gpu
      if [ "$kind" = klllama ]; then
        LLAMACPP_DIR=${LLAMACPP_DIR:-$("$B/fetch_llamacpp.sh" "$WORK/llamacpp" "$tag" | tail -1)}; export LLAMACPP_DIR
        step "kl llama.cpp ${p1:-llama}${short:+ short} ${KL_LLAMA_ARGS:-}"; kf=$out/kl_${p1:-llama}${short:+_short}.out
        GGUF=$gguf KL_REF_DIR=$krd KL_WORK=$D/kl "$B/kl/kl_job.sh" ${short:+short-}llama "$out" "${p1:-llama}" > "$kf" 2>&1; rc=$?
      else
        gufo_bundle || { res[$s]="not supported (no gufo bundle)"; echo "RESULT $job $s: ${res[$s]}"; continue; }
        km=${p2:-decode}; ks=${p3:-1}; [ "$km" = prefill ] && [ -z "$p3" ] && ks=32
        lab=${p1}_$km$ks; [ -n "$short" ] && { km=prefill; ks=1; lab=${p1}_short1; }
        step "kl $p1 ${short:+short }$km stride $ks"; kf=$out/kl_$lab.out
        KL_REF_DIR=$krd KL_WORK=$D/kl "$B/kl/kl_job.sh" loom "$D/$p1/pkg" "$(pkg_preset "$D/$p1/pkg/model.json")" "$km" "$ks" "$lab" "$out" > "$kf" 2>&1; rc=$?
      fi
      tail -4 "$kf"
      res[$s]=$(grep -h "^KL \|FAIL" "$kf" | tail -1 | cut -c1-400); [ -n "${res[$s]}" ] || res[$s]="ERROR rc=$rc";;
    klverdict)   # klverdict:V[:B]  the KL gate on V vs B (default: the job's card): needs kl:X:decode, kl:X:prefill (and kl:X:short when the
      # reference has a short set) for X = V and B earlier in the job, all on the committed reference (.github/devlab/kl/<card repo name>,
      # with its reference.json); exports KL_VERDICT for later steps
      kb=${p2:-card}; vf=$out/klverdict_$p1.json; krd=$here/.github/devlab/kl/$(basename "${repo_ref%@*}")
      if [ "$p1" = "$kb" ]; then res[$s]="ERROR: klverdict judges a build against another one (V = B)"; echo "RESULT $job $s: ${res[$s]}"; continue; fi
      ks_v=-; ks_b=-; [ -f "$krd/short/SHA256SUMS" ] && { ks_v=$out/kl_${p1}_short1.npz; ks_b=$out/kl_${kb}_short1.npz; }
      step "kl verdict $p1 vs $kb"
      KL_REF_DIR=$krd KL_WORK=$D/kl "$B/kl/kl_job.sh" verdict "$out/kl_${p1}_decode1.npz" "$out/kl_${kb}_decode1.npz" "$out/kl_${p1}_prefill32.npz" \
        "$out/kl_${kb}_prefill32.npz" "$ks_v" "$ks_b" "$D/$p1/pkg" "${repo_ref}" "$vf" > "$out/klverdict_$p1.out" 2>&1; rc=$?
      cat "$out/klverdict_$p1.out"
      [ -s "$vf" ] && export KL_VERDICT=$vf
      res[$s]=$(grep -h "^KLGATE\|FAIL" "$out/klverdict_$p1.out" | tail -1 | cut -c1-400); [ -n "${res[$s]}" ] || res[$s]="ERROR rc=$rc";;
    *) echo "unknown step $s"; res[$s]=ERROR;;
  esac
  echo "RESULT $job $s: ${res[$s]}"
done
[ -n "${sprev:-}" ] && printf '%s\t%s\t%s\n' "$sprev" "$st0" "$(date +%s.%N)" >> "$out/step_times.tsv"
[ -n "${PLOG_PID:-}" ] && { kill "$PLOG_PID" 2>/dev/null; "$T" "$here/.github/scripts/power_steps.py" "$out" ${POWER_BAND:+--band $POWER_BAND} > "$out/power_steps.txt" 2>&1; cat "$out/power_steps.txt"; }
for s in "${queue[@]}"; do echo "$s	${res[$s]:-}"; done > "$out/results.tsv"
"$T" - "$job" "$out" <<'EOF'
import json, os, sys
name, out = sys.argv[1:]
rows = [l.rstrip("\n").split("\t", 1) for l in open(os.path.join(out, "results.tsv"))]
json.dump({"job": name, "runner": open(os.path.join(out, "runner.txt")).read().strip(), "results": dict(rows)},
          open(os.path.join(out, "summary.json"), "w"), indent=1)
EOF
echo "SUMMARY $job"; cat "$out/results.tsv"

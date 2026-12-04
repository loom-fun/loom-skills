#!/bin/bash
# Same-runner A/B of generator switches on a model that has no published card yet (an optimization lane during a port):
# port_e2e.sh runs it when the job's env sets PORT_AB=<json under the checkout>; PORT_AB_ONLY=1 (default) runs it right
# after port.sh (no qualify / finalize: the A/B and profiles only), PORT_AB_ONLY=0 after finalize (the job's gates and
# llama.cpp rows are then the winner's, and the A/B adds the other variants on the same runner).
#
#   port_ab.sh AB.json WORK OUT PORT LLAMA_PORT
#
# AB.json: {"context": 40960 (each variant's --context; omit = the port's),
#           "variants": [{"name": "base", "build": {"ENV": "0"}}, {"name": "x", "build": {}}],   (build.py env per variant; the
#                         first is the A/B base; build_args: extra build.py flags)
#           "steps": ["ab:decode,decode_2k,decode_32k,c4:5",   every variant vs the first in ONE loom-serve (ab_perf.py, R rounds)
#                     "image:5",                              image TTFT (image_ttft.py) of every variant, interleaved, same server
#                     "perf:V",                               perf.py (+ --long) on V served alone (--no-campaign)
#                     "c4:V",                                 c4_steady.py on V served alone
#                     "profile:V:dec,dec32k,pf2k",            per-kernel device time (profile_requests.py + profile_stats.py)
#                     "llama_image:5", "llama_perf"]}         llama.cpp ROCm (the port's pick, else the latest lemonade build) on
#                                                              the same GGUF (+ mmproj): image TTFT / perf.py --kind llama (+ --long)
# Out: OUT/ab/ (build logs, ab_log.jsonl, image_ttft_*.json, profile_*, perf_*.jsonl), summary in OUT/ab/summary.txt.
set -uo pipefail
ab=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); W=${2:?}; OUT=${3:?}/ab; port=${4:-8160}; lport=${5:-8130}
here=$(cd "$(dirname "$0")/../.." && pwd); SK=$here/skills
B=$SK/loom-benchmark/scripts; SV=$SK/loom-setup/scripts; O=$SK/loom-optimize
mkdir -p "$OUT"; cd "$W" || exit 1
[ -s "$W/loom_root" ] && export LOOM_ROOT=$(cat "$W/loom_root")
export VENV=${LOOM_ROOT:?}/.venv; T=$LOOM_ROOT/.tools/bin/python
K=${LOOM_KIT:-$SK/loom-port-llm/starter}; [ -d "$W/kit" ] && K=$W/kit
url=http://127.0.0.1:$port; lurl=http://127.0.0.1:$lport
t0=$(date +%s); step() { echo "== $* ($(date +%T), +$(( $(date +%s) - t0 ))s)" | tee -a "$OUT/summary.txt"; }
q() { "$T" -c "import json,sys; e=json.load(open('$ab')); $1"; }
names=$(q "print(' '.join(v['name'] for v in e['variants']))"); base=${names%% *}
ctx=$(q "print(e.get('context') or '')")
gguf=$(ls "$W"/gguf/*.gguf | grep -v -i mmproj | head -1)
mmproj=$("$T" -c "import json; print((json.load(open('$W/pkg/llm_config.json')).get('vision') or {}).get('mmproj', ''))" 2>/dev/null)
for f in "${LOOM_SERVE_STATE:-$HOME/.cache/loom-serve}"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done   # port.sh's server (PORT_AB_ONLY) or finalize's

declare -A MEM
for v in $names; do
  envs=$(q "v=next(v for v in e['variants'] if v['name']=='$v'); print(' '.join(f'{k}={x}' for k, x in (v.get('build') or {}).items()))")
  bargs=$(q "v=next(v for v in e['variants'] if v['name']=='$v'); print(' '.join(v.get('build_args') or []))")
  step "build $v: $envs $bargs"
  rm -rf "ab/$v"; mkdir -p "ab/$v"
  ( env $envs "$T" "$K/build.py" cfg.json "ab/$v/pkg" --tokenizer tok/tokenizer.json --model-id "ab-$v" ${ctx:+--context $ctx} $bargs ) > "$OUT/build_$v.log" 2>&1 \
    || { tail -5 "$OUT/build_$v.log"; echo "FAIL build $v"; exit 1; }
  MEM[$v]=$(grep -o -- "--memory_bytes=[0-9]*" "$OUT/build_$v.log" | cut -d= -f2)
  ( cd "ab/$v/pkg" && find program gen -name '*.loom' 2>/dev/null | sort | xargs sha256sum ) > "$OUT/programs_$v.sha256"
done
for v in $names; do [ "$v" = "$base" ] || { cmp -s "$OUT/programs_$base.sha256" "$OUT/programs_$v.sha256" && echo "NOTE: $v programs == $base programs" | tee -a "$OUT/summary.txt"; }; done

serve_all() {   # every variant in one loom-serve (elastic budget: the sum of the packages' figures + 4 GB)
  local tot=4000000000 pk=()
  for v in $names; do tot=$((tot + ${MEM[$v]:-8000000000})); pk+=("ab/$v/pkg/model.json"); done
  "$SV/stop.sh" ab >/dev/null 2>&1
  "$SV/serve.sh" ab "$port" amdgpu "$tot" "${pk[@]}" > "$OUT/serve_ab.txt" 2>&1 || { tail -5 "$OUT/serve_ab.txt"; return 1; }
}
serve_one() {   # serve_one V [extra flags]: V alone
  local v=$1; shift
  for f in "${LOOM_SERVE_STATE:-$HOME/.cache/loom-serve}"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done   # every other server (the port is shared)
  local extra=(); [ $# -gt 0 ] && extra=(-- "$@")
  "$SV/serve.sh" "one-$v" "$port" amdgpu "${MEM[$v]}" "ab/$v/pkg/model.json" "${extra[@]}" > "$OUT/serve_one_$v.txt" 2>&1 || { tail -5 "$OUT/serve_one_$v.txt"; return 1; }
}
llama_up() {
  local dir; dir=$("$T" -c "import json; r=json.load(open('$W/bench/llamacpp_pick.json'))['ranked']; print(r[0]['dir'] if r else '')" 2>/dev/null)
  if [ -z "$dir" ]; then
    export LLAMACPP_HOME=${LLAMACPP_HOME:-$W/../llamacpp}; mkdir -p "$LLAMACPP_HOME"
    "$B/fetch_llamacpp.sh" > "$OUT/fetch_llamacpp.log" 2>&1; dir=$(ls -d "$LLAMACPP_HOME"/*/ 2>/dev/null | sort | tail -1)
  fi
  [ -n "$dir" ] || { echo "no llama.cpp build"; return 1; }
  echo "llama.cpp: $dir" | tee -a "$OUT/summary.txt"
  MMPROJ=$mmproj LLAMACPP_DIR=$dir LLAMACPP_STATE=$W/llstate_ab "$B/llamacpp_server.sh" "$gguf" "$lport" 4 65536 unified > "$OUT/llama_start.log" 2>&1
}
llama_down() { LLAMACPP_STATE=$W/llstate_ab "$B/llamacpp_server.sh" --stop "$lport" >/dev/null 2>&1; }

for s in $(q "print(' '.join(e['steps']))"); do
  IFS=: read -r kind p1 p2 <<< "$s"
  case $kind in
    ab)
      serve_all || continue
      for v in $names; do
        [ "$v" = "$base" ] && continue
        cmp -s "ab/$base/pkg/program/llm.loom" "ab/$v/pkg/program/llm.loom" && { echo "ab: $v has $base's text program (llm.loom): skipped" | tee -a "$OUT/summary.txt"; continue; }
        step "ab $base vs $v: $p1 x${p2:-5}"
        ( cd "$OUT" && "$T" "$O/ab_perf.py" "$url" "ab-$base" "ab-$v" --metrics "$p1" --rounds "${p2:-5}" --log ab_log.jsonl --label "$v" ) 2>&1 | tail -8 | tee -a "$OUT/summary.txt"
      done;;
    image)
      serve_all || continue
      step "image TTFT: $names x${p1:-5}"
      curl -s "$url/v1/status" > "$OUT/status_ab.json"
      ok=""; for v in $names; do
        if "$T" "$B/image_ttft.py" "$url" "ab-$v" --rounds 1 --cases shapes > "$OUT/probe_$v.log" 2>&1; then ok="$ok,ab-$v"; else echo "image probe $v FAILED: $(tail -1 "$OUT/probe_$v.log")" | tee -a "$OUT/summary.txt"; curl -s "$url/v1/status" > "$OUT/status_after_$v.json"; fi
      done
      [ -n "$ok" ] && "$T" "$B/image_ttft.py" "$url" "${ok#,}" --rounds "${p1:-5}" --json "$OUT/image_ttft_loom.json" 2>&1 | grep -v "^round" | tee -a "$OUT/summary.txt";;
    perf)
      serve_one "$p1" || continue
      step "perf $p1"
      ( cd "$OUT" && "$T" "$B/perf.py" "$url" "ab-$p1" --model "ab-$p1" --no-campaign --long --log "perf_$p1.jsonl" ) > "$OUT/perf_$p1.log" 2>&1; tail -12 "$OUT/perf_$p1.log" | tee -a "$OUT/summary.txt";;
    c4)
      serve_one "$p1" || continue
      step "c4 $p1"
      ( cd "$OUT" && "$T" "$B/c4_steady.py" "$url" --model "ab-$p1" ) > "$OUT/c4_$p1.log" 2>&1; tail -3 "$OUT/c4_$p1.log" | tee -a "$OUT/summary.txt";;
    profile)
      for sc in $(echo "${p2:-dec,dec32k}" | tr ',' ' '); do
        serve_one "$p1" --device_profiling_mode=dispatch-events,executable-metadata --device_profiling_flush_interval_ms=5 --print_device_statistics || continue
        step "profile $p1 $sc"
        ( cd "$B" && "$T" profile_requests.py "$url" "ab-$p1" "$sc" ) > "$OUT/profile_${p1}_$sc.req.json" 2> "$OUT/profile_${p1}_$sc.req.err"
        "$SV/stop.sh" "one-$p1" | tail -1; sleep 2
        cp "${LOOM_SERVE_STATE:-$HOME/.cache/loom-serve}/one-$p1.log" "$OUT/profile_${p1}_$sc.serve.log" 2>/dev/null
        "$T" "$B/profile_stats.py" "$OUT/profile_${p1}_$sc.serve.log" "$OUT/profile_${p1}_$sc.req.json" --families "$B/profile_families.json" \
          --md "$OUT/profile_${p1}_$sc.md" --json "$OUT/profile_${p1}_$sc.json" > "$OUT/profile_${p1}_$sc.table.txt" 2>&1
        head -30 "$OUT/profile_${p1}_$sc.table.txt" | cut -c1-200 | tee -a "$OUT/summary.txt"
      done;;
    llama_image)
      "$SV/stop.sh" ab >/dev/null 2>&1; llama_up || continue
      step "llama.cpp image TTFT x${p1:-5}"
      "$T" "$B/image_ttft.py" "$lurl" "" --rounds "${p1:-5}" --json "$OUT/image_ttft_llama.json" 2>&1 | grep -v "^round" | tee -a "$OUT/summary.txt"
      llama_down;;
    llama_perf)
      "$SV/stop.sh" ab >/dev/null 2>&1; llama_up || continue
      step "llama.cpp perf"
      ( cd "$OUT" && "$T" "$B/perf.py" "$lurl" llama --kind llama --no-campaign --long --log perf_llama.jsonl ) > "$OUT/perf_llama.log" 2>&1; tail -12 "$OUT/perf_llama.log" | tee -a "$OUT/summary.txt"
      llama_down;;
    *) echo "unknown step $s";;
  esac
done
"$SV/stop.sh" ab >/dev/null 2>&1; for v in $names; do "$SV/stop.sh" "one-$v" >/dev/null 2>&1; done; llama_down
step done

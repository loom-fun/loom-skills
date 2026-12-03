# Issue #1901 probe, sourced by devlab_perf.sh's step script:fn1901:MODE (experiment only, do not merge).
#   loom  : every variant served alone, the agent-gate task-2 prompt greedy (cold, repeat, after the task-1 history)
#   llama : llama.cpp ROCm (default, -ub 128, -ub 2048, -fa off), Vulkan and CPU, top-10 at prompt + 14 tokens
#   gufo  : Gufo serving the same GGUF, the same messages greedy (+ log-probs)
X=$here/.github/devlab/fn1901.py; export BENCH=$B LLAMA_CACHE=$D/fn_llcache; mkdir -p "$LLAMA_CACHE"
P0=$D/card/pkg
case "$p2" in
  loom)
    for v in card nodraft; do
      [ -d "$D/$v/pkg" ] || continue
      serve_alone "$v" || { echo "serve $v failed"; continue; }
      "$T" "$X" loom "$D/$v/pkg" "$url" "$out/fn_loom_$v.json" 2>&1 | tail -8
    done
    free_gpu;;
  llama)
    free_gpu; gufo_down
    RD=$("$B/fetch_llamacpp.sh" "$WORK/llamacpp" "$tag" | tail -1)
    VD=$(LLAMACPP_BACKEND=vulkan "$B/fetch_llamacpp.sh" "$WORK/llamacpp-vulkan" "$vtag" | tail -1)
    fnrun() {   # fnrun LABEL BACKEND DIR [SPEC...]
      local label=$1 bk=$2 dir=$3; shift 3
      "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1
      step "fn1901 llama.cpp $label: $*"
      if ! LLAMA_SPEC="$*" LLAMACPP_BACKEND=$bk LLAMACPP_DIR=$dir "$B/llamacpp_server.sh" "$gguf" "$LLAMA_PORT" 1 8192 | tail -1; then
        cp "$LLAMACPP_STATE/llamacpp-$LLAMA_PORT.log" "$out/fn_llama_$label.log" 2>/dev/null; return 1; fi
      LLAMACPP_DIR=$dir LLAMA_CACHE_BUILD=$label timeout 3600 "$T" "$X" llama "$P0" "$lurl" "$out/fn_llama_$label.json" "$label" 2>&1 | tail -3
      cp "$LLAMACPP_STATE/llamacpp-$LLAMA_PORT.log" "$out/fn_llama_$label.log" 2>/dev/null
      "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1
    }
    fnrun rocm rocm "$RD"
    fnrun rocm_ub128 rocm "$RD" -ub 128
    fnrun rocm_ub2048 rocm "$RD" -ub 2048 -b 2048
    fnrun rocm_faoff rocm "$RD" -fa off
    fnrun vulkan vulkan "$VD"
    fnrun cpu rocm "$RD" -ngl 0 --no-op-offload -nkvo -fa off --no-repack -lm mmap;;
  gufo)
    gufo_up off || { echo "gufo failed"; exit 1; }
    "$T" "$X" gufo "$P0" "$gurl" "$out/fn_gufo.json" 2>&1 | tail -4
    docker logs "$GCONT" > "$out/fn_gufo_serve.log" 2>&1; gufo_down;;
esac

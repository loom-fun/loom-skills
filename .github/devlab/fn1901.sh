# Issue #1901 probe, sourced by devlab_perf.sh's step script:fn1901:MODE (experiment only, do not merge).
#   loom  : every variant served alone, the agent-gate task-2 prompt greedy (cold, repeat, after the task-1 history)
#   llama : llama.cpp ROCm (default, -ub 128, -ub 2048, -fa off), Vulkan and CPU, top-10 at prompt + 14 tokens
#   gufo  : Gufo serving the same GGUF, the same messages greedy (+ log-probs)
X=$here/.github/devlab/fn1901.py; export BENCH=$B LLAMA_CACHE=$D/fn_llcache; mkdir -p "$LLAMA_CACHE"
P0=$D/${variants%% *}/pkg
case "$p2" in
  loom)
    for v in $variants; do
      serve_alone "$v" || { echo "serve $v failed"; continue; }
      "$T" "$X" loom "$D/$v/pkg" "$url" "$out/fn_loom_$v.json" 2>&1 | tail -8
      for t in 0.5 1.0; do "$T" "$X" sample "$D/$v/pkg" "$url" "$out/fn_sample_${v}_$t.json" "$t" 2>&1 | tail -2; done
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
  emul)   # the patched upstream CPU build: FN_BF16 masks (fn1901_llama.patch), one batch + decode path at token 14
    free_gpu; gufo_down
    ED=$WORK/_fnllama/x; rm -rf "$ED"; mkdir -p "$ED"; tar -xzf "$WORK"/_fnllama/fn-llama.tar.gz -C "$ED" || exit 1; ED=$ED/bin
    for mask in ${FN_MASKS:-0 1 2 4 8 16 3 15 31}; do
      step "fn1901 emul FN_BF16=$mask"
      FN_BF16=$mask LD_LIBRARY_PATH=$ED nohup "$ED/llama-server" -m "$gguf" -ngl 0 --no-op-offload -nkvo -fa off -nr -lm mmap -c 8192 -np 1 -cram 0 \
          -t 16 --port "$LLAMA_PORT" --host 127.0.0.1 > "$out/fn_emul_$mask.log" 2>&1 &
      echo $! > "$D/fnemul.pid"
      for _ in $(seq 600); do curl -s "$lurl/health" | grep -q ok && break; kill -0 "$(cat "$D/fnemul.pid")" 2>/dev/null || break; sleep 1; done
      LLAMACPP_DIR=$ED LLAMA_CACHE_BUILD=emul$mask timeout 3600 "$T" "$X" llama "$P0" "$lurl" "$out/fn_emul_$mask.json" "emul$mask" 2>&1 | tail -2
      kill "$(cat "$D/fnemul.pid")" 2>/dev/null; for _ in $(seq 60); do kill -0 "$(cat "$D/fnemul.pid")" 2>/dev/null || break; sleep 1; done
      kill -9 "$(cat "$D/fnemul.pid")" 2>/dev/null; pkill -f "$ED/llama-server" 2>/dev/null; sleep 2
    done;;
esac

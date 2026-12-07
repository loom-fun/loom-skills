#!/bin/bash
# DevLab driver of the KL accuracy gate (loom-kb topic benchmark, "KL accuracy gate"), called by devlab_perf.sh's steps klref / kl / klllama.
#   kl_job.sh ref SHARD|all OUT_DIR        f32 reference of corpus shard SHARD (data/kl/shardN.txt): GGUF -> f32 GGUF (kl_f32.py),
#                                          llama-perplexity on the CPU backend, kl_ref.py pack -> OUT_DIR/ref_shardN.npz
#   kl_job.sh loom PKG PRESET MODE STRIDE LABEL OUT_DIR   Loom's distributions (kl_dump, through the Gufo bundle) at the reference's
#                                          positions, scored: OUT_DIR/kl_LABEL.{npz,json}
#   kl_job.sh verdict CAND_D CARD_D CAND_P CARD_P PKG CARD_LABEL OUT.json   the gate (kl_ref.py verdict): V vs the card, decode and
#                                          prefill scores, against the committed calibrated reference KL_REF_DIR
#   kl_job.sh llama OUT_DIR [LABEL]        llama.cpp (GPU, the card's build, the GGUF as published) on every shard, scored: OUT_DIR/kl_LABEL.{npz,json}
#                                          (LABEL default llama; KL_LLAMA_ARGS: extra llama-perplexity options, e.g. llama.cpp's other
#                                          legitimate numerics -fa on / -ub 512, for llama.cpp's own variation)
# Environment: GGUF (the card's GGUF), LLAMACPP_DIR (llama.cpp build), KL_REF_DIR (the shard references: ref_shard*.npz),
# GUFO_BUNDLE (loom), KL_WORK (scratch, big: the f32 GGUF is ~4x the Q4 file), KL_THREADS.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); data=$here/../../data/kl
mode=$1; shift
W=${KL_WORK:?KL_WORK}; mkdir -p "$W"
CTX=${KL_CTX:-2048}
venv() {   # numpy + gguf-py for the converter and the scorer (pinned)
  [ -x "$W/venv/bin/python" ] || { python3 -m venv "$W/venv" && "$W/venv/bin/pip" -q install "gguf==0.19.0" "numpy>=2" >/dev/null; } || { echo "FAIL: venv"; exit 1; }
  PY=$W/venv/bin/python
}
sums() {   # a committed reference's shards must match its SHA256SUMS
  [ -f "$KL_REF_DIR/SHA256SUMS" ] || return 0
  ( cd "$KL_REF_DIR" && sha256sum -c --quiet SHA256SUMS ) || { echo "FAIL: $KL_REF_DIR differs from its SHA256SUMS"; exit 1; }
}
lib() { export LD_LIBRARY_PATH=$LLAMACPP_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}; }
case $mode in
  ref)
    shard=$1; out=$2; venv; lib
    f32=$W/f32.gguf; txt=$data/shard$shard.txt
    if [ "$shard" = all ]; then cat $(ls "$data"/shard[0-9]*.txt | sort -V) > "$W/shardall.txt"; txt=$W/shardall.txt; fi   # long contexts (KL_CTX 8192+)
    if [ "${KL_REF_GPU:-0}" = 1 ]; then   # a stand-in reference for pipeline tests only: the GGUF as is, on the GPU
      "$LLAMACPP_DIR/llama-perplexity" -m "$GGUF" -f "$txt" -c "$CTX" -ngl 999 --kl-divergence-base "$W/base$shard.bin" > "$out/kl_ref_shard$shard.log" 2>&1 \
        || { tail -5 "$out/kl_ref_shard$shard.log"; echo "FAIL: llama-perplexity GPU"; exit 1; }
      "$PY" "$here/kl_ref.py" pack "$W/base$shard.bin" "$out/ref_shard$shard.npz" --k "${KL_K:-128}" --kind llama-gpu 2>/dev/null || { echo "FAIL: pack"; exit 1; }
      rm -f "$W/base$shard.bin"; echo "KLREF PASS shard $shard (llama.cpp GPU stand-in: scores only, never a verdict)"; exit 0
    fi
    src=$GGUF
    if [[ "$GGUF" =~ -00001-of-[0-9]{5}\.gguf$ ]]; then   # a split GGUF: kl_f32.py reads one file, so merge the shards first
      src=$W/merged.gguf
      [ -s "$src" ] || "$LLAMACPP_DIR/llama-gguf-split" --merge "$GGUF" "$src" > "$out/kl_merge.log" 2>&1 || { tail -5 "$out/kl_merge.log"; echo "FAIL: gguf-split --merge"; exit 1; }
    fi
    if [ ! -s "$f32.done" ]; then
      echo "== kl ref: $src -> f32 ($(df -Ph "$W" | awk 'NR==2 {print $4}') free)"; t=$(date +%s)
      "$PY" "$here/kl_f32.py" "$src" "$f32" --jobs 8 > "$out/kl_f32.log" 2>&1 || { tail -5 "$out/kl_f32.log"; echo "FAIL: kl_f32"; exit 1; }
      tail -1 "$out/kl_f32.log"; echo "$(( $(date +%s) - t )) s" > "$f32.done"
    fi
    echo "== kl ref: llama-perplexity CPU f32 on shard $shard ($(nproc) threads, MemAvailable $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) GiB)"
    t=$(date +%s)
    # the CPU backend only (no GPU device, no op offload), f32 KV cache, no flash attention; the model's f16 storage options are
    # GPU-only already (llama.cpp resolves them off on CPU layers) and are switched off explicitly too
    LLAMA_HC_NORM_F16=0 LLAMA_HC_GATE_F16=0 LLAMA_HC_MIX_F16=0 LLAMA_MOE_F16=0 LLAMA_GDN_NORM_F16=0 LLAMA_BF16_TWINS=0 \
    /usr/bin/time -v "$LLAMACPP_DIR/llama-perplexity" -m "$f32" -f "$txt" -c "$CTX" -b $((2 * CTX)) -ub $((2 * CTX)) \
      --device none -ngl 0 -t "${KL_THREADS:-$(nproc)}" -ctk f32 -ctv f32 -fa off --kl-divergence-base "$W/base$shard.bin" \
      > "$out/kl_ref_shard$shard.log" 2>&1 || { tail -20 "$out/kl_ref_shard$shard.log"; echo "FAIL: llama-perplexity"; exit 1; }
    grep -E "seconds per pass|Final estimate|Maximum resident|Elapsed" "$out/kl_ref_shard$shard.log"
    echo "perplexity $(( $(date +%s) - t )) s"
    "$PY" "$here/kl_ref.py" pack "$W/base$shard.bin" "$out/ref_shard$shard.npz" --k "${KL_K:-128}" --kind f32-cpu 2>/dev/null || { echo "FAIL: pack"; exit 1; }
    sha256sum "$out/ref_shard$shard.npz" | tee "$out/ref_shard$shard.sha256"
    rm -f "$W/base$shard.bin"
    echo "KLREF PASS shard $shard";;
  loom)
    pkg=$1; preset=$2; m=$3; stride=$4; label=$5; out=$6; venv; sums
    [ -x "${GUFO_BUNDLE:-}/run.sh" ] || { echo "KL NOT_SUPPORTED: no gufo bundle"; exit 2; }
    "$PY" "$here/kl_ref.py" merge "$W/ref.npz" $(ls "$KL_REF_DIR"/ref_shard*.npz | sort -V) >/dev/null || { echo "FAIL: merge"; exit 1; }
    if [ ! -x "$W/kl_dump" ]; then
      ext=${KL_EXT:-loom-fun/loom-gufo-extension@45b2bc0062e73d9fcce8d3d71be9a85a2bfe448f}
      curl -fsSL --retry 3 "https://raw.githubusercontent.com/${ext%@*}/${ext#*@}/loom-embed/loom_text_embed.h" -o "$W/loom_text_embed.h" || { echo "FAIL: header"; exit 1; }
      cc -O2 -o "$W/kl_dump" "$here/kl_dump.c" -I "$W" -L "$GUFO_BUNDLE/lib" -l:libloom_text_embed.so -lm -Wl,--allow-shlib-undefined \
        || { echo "FAIL: cc kl_dump"; exit 1; }
    fi
    "$PY" "$here/kl_ref.py" loom-input "$W/ref.npz" "$W/in_$label.bin" --stride "$stride"
    t=$(date +%s)
    "$GUFO_BUNDLE/lib/ld-linux-x86-64.so.2" --library-path "$GUFO_BUNDLE/lib" "$W/kl_dump" "$pkg" "${preset:--}" "$W/in_$label.bin" "$W/dump_$label.bin" "$m" \
      > "$out/kl_$label.log" 2>&1 || { tail -5 "$out/kl_$label.log"; echo "KL FAIL: kl_dump rc $?"; exit 1; }
    tail -2 "$out/kl_$label.log"; echo "kl_dump $(( $(date +%s) - t )) s"
    "$PY" "$here/kl_ref.py" cand-loom "$W/ref.npz" "$W/in_$label.bin" "$W/dump_$label.bin" "$out/kl_$label.npz" >/dev/null || { echo "FAIL: cand-loom"; exit 1; }
    "$PY" "$here/kl_ref.py" score "$W/ref.npz" "$out/kl_$label.npz" --json "$out/kl_$label.json" --label "$label"
    rm -f "$W/dump_$label.bin" "$W/in_$label.bin";;
  llama)
    out=$1; lab=${2:-llama}; venv; lib; sums
    parts=(); refs=()
    for r in $(ls "$KL_REF_DIR"/ref_shard*.npz | sort -V); do
      n=$(basename "$r" .npz); n=${n#ref_shard}
      "$LLAMACPP_DIR/llama-perplexity" -m "$GGUF" -f "$data/shard$n.txt" -c "$CTX" -ngl 999 ${KL_LLAMA_ARGS:-} --kl-divergence-base "$W/lbase$n.bin" > "$out/kl_${lab}_shard$n.log" 2>&1 \
        || { tail -5 "$out/kl_${lab}_shard$n.log"; echo "FAIL: llama-perplexity GPU shard $n"; exit 1; }
      "$PY" "$here/kl_ref.py" cand-llama "$r" "$W/lbase$n.bin" "$W/lc$n.npz" >/dev/null || { echo "FAIL: cand-llama $n"; exit 1; }
      rm -f "$W/lbase$n.bin"; parts+=("$W/lc$n.npz"); refs+=("$r")
    done
    "$PY" "$here/kl_ref.py" merge "$W/ref.npz" $(ls "$KL_REF_DIR"/ref_shard*.npz | sort -V) >/dev/null
    "$PY" "$here/kl_ref.py" merge "$out/kl_$lab.npz" "${parts[@]}" --refs "${refs[@]}" >/dev/null || { echo "FAIL: merge"; exit 1; }
    "$PY" "$here/kl_ref.py" score "$W/ref.npz" "$out/kl_$lab.npz" --json "$out/kl_$lab.json" --label "$lab";;
  verdict)   # verdict CAND_DECODE CARD_DECODE CAND_PREFILL CARD_PREFILL PKG CARD_LABEL OUT.json (KL_REF_DIR: a committed, calibrated reference)
    venv; sums
    g=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['gguf'])" "$KL_REF_DIR/reference.json" 2>/dev/null)
    f=$( [ -n "$g" ] && find -L "$5" -name "$g" -type f | head -1)
    sha=$( [ -n "$f" ] && sha256sum "$f" | cut -c1-64)
    echo "package GGUF ${f:-none} sha256 ${sha:-none}"
    "$PY" "$here/kl_ref.py" verdict "$KL_REF_DIR" "$1" "$2" "$3" "$4" --pkg "$5" --gguf-sha "${sha:-none}" --card-label "$6" --out "$7";;
  *) echo "usage: kl_job.sh ref|loom|llama|verdict ..."; exit 2;;
esac

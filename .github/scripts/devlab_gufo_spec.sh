#!/bin/bash
# Experiment (do not merge). Discussion 9 replay (.github/devlab/hf9/cat.py) on Gufo stock. Builds Gufo (gufo-org/gufo@$REV) twice in Nix-in-Docker: "stock" as shipped (adaptive MTP length up to 7,
# sampled chains gated at q < 0.95, prompt-lookup copies, AR back-off) and "fixed2" (max 2 drafts, no gate, no lookup, no back-off),
# serves the target GGUF with the MTP sidecar (--speculative mtp --mtp-model, 1 session) and runs gufo_spec_probe.py on each.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); repo_root=$(cd "$here/../.." && pwd)
W=${WORK:?WORK}; O=$W/out; mkdir -p "$O" "$W/src" "$W/hf"
REV=${GUFO_REV:-bf79d7141767a2722f0e429d487e0784806f9d23}
# loom-fun Q4_K_M fails to load in Gufo (token_embd.weight Q4_K unsupported): Gufo's own target, unsloth UD-Q4_K_XL (2 shards)
MODEL=${MODEL_FILE:-unsloth/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf}   # the reporter's quant
MTP=${MTP_FILE:-ggml-org/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf}
VOL=gufo-sdk-nix; port=18742
NIXCONF='experimental-features = nix-command flakes
sandbox = false
build-users-group =
accept-flake-config = true
extra-substituters = https://gufo.cachix.org
extra-trusted-public-keys = gufo.cachix.org-1:rfZe3n4lHINgyoACKzs5EthIZmBNvEyCCtufUpth0PE='
nixrun() {   # nixrun GPU(0|1) CMD
  local gpu=()
  [ "$1" = 1 ] && gpu=(--device /dev/kfd --device /dev/dri --ulimit memlock=-1 --security-opt seccomp=unconfined --ipc=host)
  docker run --rm ${NAME:+--name "$NAME"} --network host "${gpu[@]}" -v "$VOL":/nix -v "$W":"$W" -e HOME=/root \
    nixos/nix:latest sh -c "mkdir -p /root/.config/nix && printf '%s\n' '$NIXCONF' > /root/.config/nix/nix.conf && git config --global --add safe.directory '*' && $2; rc=\$?; chown -R $(id -u):$(id -g) $W 2>/dev/null; exit \$rc"
}
fetch() {   # fetch OWNER/REPO/FILE -> $W/hf/OWNER/REPO/FILE
  local r name d; r=$(cut -d/ -f1-2 <<< "$1"); name=$(cut -d/ -f3- <<< "$1"); d=$W/hf/$r/$name
  [ -s "$d" ] || { mkdir -p "${d%/*}" && curl -fsSL --retry 3 ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} "https://huggingface.co/$r/resolve/main/$name" -o "$d.part" && mv "$d.part" "$d"; } || return 1
  echo "$d"
}
docker volume create "$VOL" >/dev/null
docker run --rm -v "$W":"$W" nixos/nix:latest chown -R "$(id -u):$(id -g)" "$W" 2>/dev/null || true
{ date -Is; uname -r; grep -m1 "model name" /proc/cpuinfo; free -g | head -2; } > "$O/runner.txt"
mf=$(fetch "$MODEL") || { echo "FAIL: fetch $MODEL"; exit 1; }
[[ $MODEL == *-00001-of-00002.gguf ]] && { fetch "${MODEL/-00001-of-/-00002-of-}" >/dev/null || { echo "FAIL: fetch shard 2"; exit 1; }; }
df=$(fetch "$MTP") || { echo "FAIL: fetch $MTP"; exit 1; }
{ echo "model $MODEL $(sha256sum "$mf" | cut -c1-16)"; echo "mtp $MTP $(sha256sum "$df" | cut -c1-16)"; } > "$O/files.txt"

for v in ${VARIANTS:-stock fixed2}; do
  src=$W/src/$v
  rm -rf "$src"; git clone -q https://github.com/gufo-org/gufo "$src" && git -C "$src" checkout -q --force "$REV" || { echo "clone failed"; exit 1; }
  if [ $v = fixed2 ]; then
    e=$src/src/families/qwen/qwen4exp_engine
    sed -i 's/\.max_draft_tokens = 7,/.max_draft_tokens = 2,/' "$src/src/models/qwen4_35b_a3b/provider.cpp"
    sed -i 's/std::uint32_t max_draft_tokens = kMaxMtpDraftTokens;/std::uint32_t max_draft_tokens = 2;/' "$e/engine.hpp"   # serve leaves ModelOptions at its default
    sed -i 's/pending->gated = true;/pending->gated = false;/' "$e/engine.cpp"
    sed -i 's/pending->lookup_cap = lookup_.Step(base) ? cap : 0;/pending->lookup_cap = 0;/' "$e/engine.cpp"
    sed -i 's/if (cap == 0 || state_.retry_tokens != 0) {/if (cap == 0) {/' "$e/mtp_policy.hpp"
    git -C "$src" diff > "$O/fixed2.patch"
    [ "$(grep -c '^+' "$O/fixed2.patch")" -ge 9 ] || { cat "$O/fixed2.patch"; echo "FAIL: patch did not apply (5 edits expected)"; exit 1; }
    git -C "$src" -c user.email=x@y -c user.name=x commit -qam fixed2   # the flake reads committed sources
  fi
  echo "== build $v"; start=$(date +%s)
  nixrun 0 "cd $src && nix build path:$src#default --out-link $W/gufo-$v -L" > "$O/build_$v.log" 2>&1 || { tail -40 "$O/build_$v.log"; echo "BUILD FAILED: $v"; exit 1; }
  echo "built $v in $(( $(date +%s) - start )) s"
done

for v in ${VARIANTS:-stock fixed2}; do
  d=$O/$v; mkdir -p "$d"
  NAME=gufo-spec-serve nixrun 1 "$W/gufo-$v/bin/gufo serve llm --model $mf --speculative mtp --mtp-model $df --sessions 1 --context 65536 --host 127.0.0.1 --port $port --log-level=info --log-progress" > "$d/serve.log" 2>&1 &
  spid=$!; up=0
  for _ in $(seq 1 900); do
    curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { up=1; break; }
    kill -0 $spid 2>/dev/null || break; sleep 2
  done
  if [ $up = 1 ]; then
    CAT_DEFAULTS=1 CAT_GREEDY=1 CAT_SAMPLED=16 CAT_CONC=1 python3 "$repo_root/.github/devlab/hf9/cat.py" "http://127.0.0.1:$port" auto "$d" 2>&1 | tee "$d/cat.log"
  else echo "SERVE FAILED: $v"; tail -30 "$d/serve.log"; fi
  docker kill gufo-spec-serve >/dev/null 2>&1; wait $spid 2>/dev/null; sleep 5
done
{ for f in "$O"/*/cat.log; do echo "## $f"; tail -25 "$f"; done; } > "$O/summary.md" 2>/dev/null; cat "$O/summary.md"

#!/bin/bash
# Gufo Loom SDK bump check on ONE DevLab runner (.github/workflows/devlab-gufo-sdk.yml, experiment .github/devlab/gufo-sdk.json).
# Builds the base and candidate Gufo (`nix build .#default`, Nix in Docker with a persistent store volume, gufo.cachix.org),
# then for each model of this device's shard, for each variant: `gufo model install loom-fun/X` (the variant's SDK picks the
# package revision), `gufo serve llm --model loom-fun/X`, bench.py (both) and conformance.py (cand), then the model is removed.
#
#   WORK=DIR devlab_gufo_sdk.sh EXPERIMENT.json DEVICE SHARD
# Writes $WORK/out/<model>/<variant>/{install,serve,bench,conformance}.*, $WORK/out/results.jsonl, $WORK/out/summary.md.
set -uo pipefail
exp=$(realpath "$1"); dev=$2; shard=$3; here=$(cd "$(dirname "$0")" && pwd); repo_root=$(cd "$here/../.." && pwd)
W=${WORK:?WORK}; O=$W/out; mkdir -p "$O" "$W/src" "$W/hf"
VOL=${GUFO_SDK_NIX_VOLUME:-gufo-sdk-nix}
q() { python3 -c "import json,sys; e=json.load(open('$exp')); $1"; }
NIXCONF='experimental-features = nix-command flakes
sandbox = false
build-users-group =
accept-flake-config = true
extra-substituters = https://gufo.cachix.org
extra-trusted-public-keys = gufo.cachix.org-1:rfZe3n4lHINgyoACKzs5EthIZmBNvEyCCtufUpth0PE='
HFH=${HF_HOME:-$HOME/.cache/huggingface}; mkdir -p "$HFH"
nixrun() {   # nixrun GPU(0|1) CMD
  local gpu=()
  [ "$1" = 1 ] && gpu=(--device /dev/kfd --device /dev/dri --ulimit memlock=-1 --security-opt seccomp=unconfined --ipc=host)
  docker run --rm ${NAME:+--name "$NAME"} --network host "${gpu[@]}" -v "$VOL":/nix -v "$W":"$W" -v "$HFH":"$HFH" \
    -v "$repo_root":"$repo_root":ro -e HOME=/root -e HF_HOME="$HFH" -e HF_TOKEN -e HF_ENDPOINT -e GUFO_MODELS_DIR \
    nixos/nix:latest sh -c "mkdir -p /root/.config/nix && printf '%s\n' '$NIXCONF' > /root/.config/nix/nix.conf && git config --global --add safe.directory '*' && $2; rc=\$?; chown -R $(id -u):$(id -g) $W 2>/dev/null; exit \$rc"
}
docker volume create "$VOL" >/dev/null
docker run --rm -v "$W":"$W" nixos/nix:latest chown -R "$(id -u):$(id -g)" "$W" 2>/dev/null || true
{ date -Is; uname -r; grep -m1 "model name" /proc/cpuinfo; free -g | head -2; df -h "$W" "$HFH" | tail -2; echo "HF_ENDPOINT=${HF_ENDPOINT:-}"; } > "$O/runner.txt"

# ---- builds
for v in base cand; do
  spec=$(q "print(e['variants']['$v'])"); vrepo=${spec%@*}; vrev=${spec#*@}; src=$W/src/$v
  [ -d "$src/.git" ] || git clone -q "https://github.com/$vrepo" "$src"
  git -C "$src" fetch -q origin "$vrev" 2>/dev/null || git -C "$src" fetch -q origin
  git -C "$src" checkout -q --force "$vrev"; git -C "$src" log --oneline -1 > "$O/rev_$v.txt"
  echo "== build $v ($vrepo@$vrev)"; start=$(date +%s)
  nixrun 0 "cd $src && nix build path:$src#default --out-link $W/gufo-$v -L" > "$O/build_$v.log" 2>&1 || { tail -40 "$O/build_$v.log"; echo "BUILD FAILED: $v"; exit 1; }
  echo "built $v in $(( $(date +%s) - start )) s"
done

# ---- models of this shard
mapfile -t models < <(q "d=e['devices']['$dev']; m=d['models']; print('\n'.join(m[$shard::d['shards']]))")
args=$(q "print(e.get('serve_args',''))"); reps=$(q "print(e.get('bench_reps',2))")
doc=$repo_root/skills/loom-benchmark/data/doc_2000.txt; port=18741
echo "shard $shard of $dev: ${#models[@]} models"
for m in "${models[@]}"; do
  for v in base cand; do
    d=$O/${m#*/}/$v; mkdir -p "$d"; export GUFO_MODELS_DIR=$W/models-$v; rm -rf "$GUFO_MODELS_DIR"; mkdir -p "$GUFO_MODELS_DIR"
    t0=$(date +%s); status=ok; lg=""; load_s=0
    echo "== $m $v $(date -Is)"
    ok=0; for attempt in 1 2 3 4; do
      nixrun 0 "$W/gufo-$v/bin/gufo model install $m" >> "$d/install.log" 2>&1 && { ok=1; break; }
      echo "install attempt $attempt failed: $(tail -1 "$d/install.log")"; sleep 30
    done
    if [ $ok = 0 ]; then status=install_failed; else
      t1=$(date +%s)
      NAME=gufo-sdk-serve nixrun 1 "$W/gufo-$v/bin/gufo serve llm --model $m --host 127.0.0.1 --port $port $args" > "$d/serve.log" 2>&1 &
      spid=$!; up=0
      for _ in $(seq 1 900); do
        curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1 && { up=1; break; }
        kill -0 $spid 2>/dev/null || break; sleep 2
      done
      load_s=$(( $(date +%s) - t1 ))
      if [ $up = 0 ]; then status=serve_failed; tail -15 "$d/serve.log"; else
        id=$(curl -fsS "http://127.0.0.1:$port/v1/models" | python3 -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])")
        lg=""; grep -q "loom: logits on" "$d/serve.log" && lg=--logits
        if [ $v = cand ]; then
          timeout 3600 python3 "$W/src/cand/src/models/loom/tools/validation/conformance.py" "http://127.0.0.1:$port" "$d/conformance.json" $lg > "$d/conformance.log" 2>&1 || true
        fi
        timeout 3600 python3 "$W/src/cand/src/models/loom/tools/validation/bench.py" "http://127.0.0.1:$port" "$id" "$d/bench.json" --doc "$doc" --reps "$reps" > "$d/bench.log" 2>&1 || status=bench_failed
      fi
      docker kill gufo-sdk-serve >/dev/null 2>&1; wait $spid 2>/dev/null; sleep 3
      grep -m1 -E "preset|loom: " "$d/serve.log" > "$d/serve_head.txt" 2>/dev/null || true
    fi
    rev=$(grep -rhoE "@[0-9a-f]{8}" "$d/install.log" | head -1)
    python3 - "$d" "$m" "$v" "$dev" "$status" "${load_s:-0}" "$(( $(date +%s) - t0 ))" "$rev" "${lg:-}" >> "$O/results.jsonl" <<'PY'
import json, os, sys
d, m, v, dev, status, load_s, wall, rev, lg = sys.argv[1:]
def load(p):
    try: return json.load(open(os.path.join(d, p)))
    except Exception: return None
row = {"model": m, "variant": v, "device": dev, "status": status, "load_s": int(load_s), "wall_s": int(wall), "rev": rev, "logits": bool(lg)}
b = load("bench.json")
if b: row["bench"] = {k: b.get(k) for k in ("decode", "prefill", "c4", "correctness") if k in b}
c = load("conformance.json")
if c:
    res = c.get("results", [])
    row["conformance"] = {s: sum(r.get("status") == s for r in res) for s in ("pass", "fail", "gap")}
    row["conformance_bad"] = [r.get("check") for r in res if r.get("status") != "pass"]
print(json.dumps(row))
PY
    tail -1 "$O/results.jsonl"
    rm -rf "$GUFO_MODELS_DIR"
  done
done
python3 "$here/gufo_sdk_summary.py" "$O/results.jsonl" > "$O/summary.md"; cat "$O/summary.md"

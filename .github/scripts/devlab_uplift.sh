#!/usr/bin/env bash
# Run the single-model plan on a DevLab GPU runner and write a replayable result.
set -euo pipefail
here=$(cd "$(dirname "$0")/../.." && pwd)
plan=$(cd "${1:?plan directory}" && pwd)
mkdir -p "${2:?artifact directory}"
result=$(cd "$2" && pwd)
: "${WORK:?set the runner work directory}"
unset LOOM_VERSION
export LOOM_SKILLS_COMMIT
export PYTHONHASHSEED=0
LOOM_SKILLS_COMMIT=$(git -C "$here" rev-parse HEAD)
python3 - "$plan/request.json" "$LOOM_SKILLS_COMMIT" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    request = json.load(f)
if request["generator_revision"] != sys.argv[2]:
    sys.exit("DevLab checkout differs from the generator commit in the plan")
PY
job=sdk-uplift
perf_rc=0
bash "$here/.github/scripts/devlab_perf.sh" "$plan/experiment.json" "$job" || perf_rc=$?
echo "DevLab measurement exit code: $perf_rc"
if [ -d "$WORK/$job/out" ]; then
  cp -a "$WORK/$job/out" "$result/out"
fi
python3 "$here/fleet/uplift_qualify.py" collect --plan "$plan" --job-dir "$WORK/$job" --output "$result"

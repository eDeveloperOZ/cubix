#!/bin/bash
# Run from a Cubix development environment with the optional Viewer bridge built.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${STEEL_METAL_PATH:?Set STEEL_METAL_PATH to the built Steel checkout}"
scene="${1:?Pass a saved SO-101 Newton folder}"
run="${2:-runs/smoke}"
args=("$scene" --task examples/so101.json --run "$run")
"$root/Tools/gpu_lock.sh" cubix all "${args[@]}"
python - "$run/evaluation.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    result = json.load(f)
assert result["expert"]["successes"] == 32
assert result["mlx"]["successes"] > result["hold"]["successes"]
assert result["mlx"]["successes"] >= 30
PY
"$root/Tools/gpu_lock.sh" cubix view "${args[@]}" --check
"$root/Tools/gpu_lock.sh" cubix view "${args[@]}" --check --replay

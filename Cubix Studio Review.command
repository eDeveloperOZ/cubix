#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUBIX_CACHE="$PWD/.build/product"
export STEEL_GPU_LOCK_OWNER=cubix-studio-review
unset CUBIX_NO_PYTHON CUBIX_QUIT_AFTER CUBIX_WORKSPACE_CHECK CUBIX_PYTHON
if [[ -x "$PWD/.venv/bin/python" ]]; then export CUBIX_PYTHON="$PWD/.venv/bin/python"; fi
run="$PWD/runs/studio-review"
export CUBIX_SCENES="$run/Scenes"
app="$PWD/.build/Cubix Studio Review.app/Contents/MacOS/Cubix Studio"
lock="$CUBIX_CACHE/steel-metal/0b8ca0ed1701fe8fa2762837487976920c57d829/Tools/gpu_lock.sh"
test -x "$app" && test -x "$lock" || { echo 'Local review bundle or GPU lock missing.' >&2; exit 1; }
mkdir -p "$CUBIX_SCENES"
echo "Cubix Studio Review · Waiting for the shared GPU. Quit Studio to release it."
exec "$lock" "$app" --run "$run"

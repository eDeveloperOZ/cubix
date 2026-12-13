#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUBIX_CACHE="$PWD/.build/product"
export STEEL_GPU_LOCK_OWNER=cubix-preview-01
export CUBIX_NO_PYTHON=1
run="$PWD/runs/preview-01"
export CUBIX_SCENES="$run/Scenes"
app="$PWD/.build/Cubix Preview 01.app/Contents/MacOS/Cubix Studio"
lock="$CUBIX_CACHE/steel-metal/0b8ca0ed1701fe8fa2762837487976920c57d829/Tools/gpu_lock.sh"
test -x "$app" && test -x "$lock" || { echo 'Local preview bundle or GPU lock missing.' >&2; exit 1; }
mkdir -p "$CUBIX_SCENES"
echo "Cubix Preview 01 · Waiting for the shared GPU. Quit Studio to release it."
exec "$lock" "$app" --run "$run"

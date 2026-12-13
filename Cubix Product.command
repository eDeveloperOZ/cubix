#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUBIX_CACHE="$PWD/.build/product" CUBIX_SCENES="$PWD/runs/scenes"
export STEEL_GPU_LOCK_OWNER=cubix-product
app="$PWD/.build/Cubix Studio.app/Contents/MacOS/Cubix Studio"
lock="$CUBIX_CACHE/steel-metal/0b8ca0ed1701fe8fa2762837487976920c57d829/Tools/gpu_lock.sh"
if [[ ! -x "$app" || ! -x "$lock" ]]; then
    echo "Run CUBIX_CACHE=\"\$PWD/.build/product\" ./scripts/build-app.sh first." >&2
    exit 1
fi
exec "$lock" "$app" "$@"

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
app="${CUBIX_APP_DIR:-$PWD/.build/Cubix Studio.app}/Contents/MacOS/Cubix Studio"
test -x "$app"
mkdir -p runs
trial=$(mktemp -d "$PWD/runs/visual-benchmark.XXXXXX")
echo "Visual benchmark output in $trial"
python tests/visual_benchmark.py prepare "$trial" "$@"
mkdir "$trial/Scenes"
touch "$trial/.workspace-test"
CUBIX_NO_PYTHON=1 CUBIX_SCENES="$trial/Scenes" CUBIX_WORKSPACE_CHECK=visualBenchmark \
    "$STEEL_METAL_PATH/Tools/gpu_lock.sh" "$app" --run "$trial" 2>&1 | tee "$trial/benchmark.log"
VECLIB_MAXIMUM_THREADS=1 python tests/visual_benchmark.py report "$trial"

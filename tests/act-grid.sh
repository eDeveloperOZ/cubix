#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 1 ]]; then echo "Usage: $0 runs/authoring.XXXXXX/visualPlacement/Transfer" >&2; exit 2; fi
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
app="${CUBIX_APP_DIR:-$PWD/.build/Cubix Studio.app}/Contents/MacOS/Cubix Studio"
test -x "$app"
mkdir -p runs
trial=$(mktemp -d "$PWD/runs/act-grid.XXXXXX")
echo "ACT grid output in $trial"
python tests/act_grid.py prepare "$trial" "$1"
mkdir "$trial/Scenes"
touch "$trial/.workspace-test"
CUBIX_NO_PYTHON=1 CUBIX_SCENES="$trial/Scenes" CUBIX_WORKSPACE_CHECK=actGrid \
    "$STEEL_METAL_PATH/Tools/gpu_lock.sh" "$app" --run "$trial" 2>&1 | tee "$trial/grid.log"
VECLIB_MAXIMUM_THREADS=1 python tests/act_grid.py report "$trial" "$1"

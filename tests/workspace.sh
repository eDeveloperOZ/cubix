#!/bin/bash
# All projects, recently opened paths and scene exports stay in the disposable run.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
mkdir -p runs
dir=$(mktemp -d "$PWD/runs/workspace.XXXXXX")
echo "Workspace acceptance $dir"
native="${CUBIX_APP_DIR:-$PWD/.build/Cubix Studio.app}/Contents/MacOS/Cubix Studio"
check() {
    local run=$1 mode=$2 timeout=${3:-20}
    mkdir -p "$run"
    touch "$run/.workspace-test"
    CUBIX_SCENES="$dir/Scenes" CUBIX_NO_PYTHON=1 CUBIX_WORKSPACE_CHECK="$mode" CUBIX_QUIT_AFTER="$timeout" \
        "$STEEL_METAL_PATH/Tools/gpu_lock.sh" "$native" --run "$run"
}
check "$dir" motion
check "$dir" create
check "$dir" reopen
check "$dir" layout
if [[ ${1:-} == --headless ]]; then exit 0; fi
check "$dir/ui" ui
test -f "$dir/ui/ui-ok"
if [[ ${1:-} == --screens ]]; then
    for mode in screen evaluate empty tour quick; do
        check "$dir" "$mode" 7
        test -s "$dir/$mode.png"
    done
    test -s "$dir/mark.png"
fi
echo "Workspace integration passed"

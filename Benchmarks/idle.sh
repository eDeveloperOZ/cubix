#!/bin/bash
# Sample the PID of our own auto-closing window under the shared GPU lock.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
bundle="${CUBIX_INSTALLED_APP:-$PWD/.build/Cubix Studio.app}"
app="$bundle/Contents/MacOS/Cubix Studio"
trial=$(mktemp -d "$PWD/runs/idle.XXXXXX")
"$STEEL_METAL_PATH/Tools/gpu_lock.sh" /bin/bash -eu -c '
    CUBIX_QUIT_AFTER=9 CUBIX_SCENES="$2/Scenes" "$1" --run "$2" &
    child=$!
    sleep 4
    for i in 1 2 3 4; do
        ps -p "$child" -o etime=,rss=,time=
        sleep 1
    done
    wait "$child"
' _ "$app" "$trial"

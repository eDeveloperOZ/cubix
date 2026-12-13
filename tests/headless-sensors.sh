#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
plan=${1:?Path to a two-layout command plan}
[[ -f "$plan" && ( $# == 1 || ( $# == 2 && $2 == --audit ) ) ]] || {
    echo "Usage: $0 PLAN.json [--audit]" >&2
    exit 2
}
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
source scripts/link.sh
mkdir -p .build/sensor-check runs
swiftc -target arm64-apple-macosx14.0 -swift-version 5 -O -parse-as-library -j 4 \
    -I "$products" Sources/CubixRuntime/*.swift Sources/CubixSteel/*.swift \
    tests/SensorProbe/*.swift "${steelObjects[@]}" -o .build/sensor-check/probe
out=$(mktemp -d "$PWD/runs/sensors.XXXXXX")
echo "Output $out"
revision=$(git -C "$STEEL_METAL_PATH" rev-parse HEAD)
export STEEL_GPU_LOCK_WAIT=0 STEEL_GPU_LOCK_OWNER=cubix-sensors
lock=${STEEL_GPU_LOCK:-$HOME/Library/Caches/steel-metal/gpu.lock}
for mode in hold pulse motion; do
    for index in 0 1; do
        # Give an interactive session first choice between short episodes.
        # Only gpu_lock.sh can grant ownership, including after a race.
        deadline=$((SECONDS + 180))
        while true; do
            if [[ ! -d "$lock" ]]; then
                sleep 3
                [[ -d "$lock" ]] || break
            fi
            if (( SECONDS >= deadline )); then echo "GPU still reserved" >&2; exit 3; fi
            sleep 3
        done
        "$STEEL_METAL_PATH/Tools/gpu_lock.sh" /usr/bin/env -i HOME="$HOME" PATH="" \
            STEEL_METAL_RESOURCES="$products" "$PWD/.build/sensor-check/probe" \
            "$plan" "$out" "$index" "$mode" "$revision"
    done
done
if [[ ${2:-} == --audit ]]; then
    .venv/bin/python -B tests/check_sensors.py "$plan" "$out"
fi

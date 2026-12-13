#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
if [[ ${1:-} == native ]]; then export CUBIX_NATIVE_BUILD=1; fi
mkdir -p runs
source scripts/setup.sh
export CUBIX_BENCH=1
entry=(cubix studio)
if [[ ${1:-} == native ]]; then entry=(".build/Cubix Studio.app/Contents/MacOS/Cubix Studio"); fi
root=$(mktemp -d "$PWD/runs/bench.XXXXXX")
for i in 1 2 3; do
    CUBIX_QUIT_AFTER=1 "$STEEL_METAL_PATH/Tools/gpu_lock.sh" /usr/bin/time -l "${entry[@]}" --run "$root/$i"
    CUBIX_AUTHOR_CHECK=1 "$STEEL_METAL_PATH/Tools/gpu_lock.sh" /usr/bin/time -l "${entry[@]}" --run "$root/$i"
done

#!/bin/bash
# Verify the CLI sidecars in a fresh working directory with no interpreter on PATH.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
lock="$STEEL_METAL_PATH/Tools/gpu_lock.sh"
scene=${SCENE:?Absolute path to a saved SO-101 scene}
root=$(mktemp -d "${TMPDIR:-/tmp}/Cubix CLI.XXXXXX")
echo "$root"
cp -R .build/{Frameworks,so101.json,cubix-native,steel-metal_*.bundle} "$root/"
cd "$root"
for op in train evaluate; do
    "$lock" /usr/bin/env -i HOME="$HOME" PATH="$root" STEEL_METAL_RESOURCES="$root" \
        "$root/cubix-native" "$op" "$scene" "$root/Imitation.safetensors" 4
done

#!/bin/bash
# Run tests/authoring.sh rgbPair first. Only copy its disposable, bowl-free fixture.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
sourceRun=${1:?Provide the authoring run containing rgbPair}
test -f "$sourceRun/rgbPair/.workspace-test"
app="${CUBIX_APP_DIR:-$PWD/.build/Cubix Review.app}/Contents/MacOS/Cubix Studio"
dir=$(mktemp -d "$PWD/runs/review.XXXXXX")
echo "$dir"
touch "$dir/.workspace-test"
cp -R "$sourceRun/rgbPair/Wrist" "$dir/Wrist"
for check in watchWindow compareWindow; do
    CUBIX_NO_PYTHON=1 CUBIX_SCENES="$dir/Scenes" CUBIX_WORKSPACE_CHECK="$check" CUBIX_QUIT_AFTER=45 \
        "$STEEL_METAL_PATH/Tools/gpu_lock.sh" "$app" --run "$dir"
    test -s "$dir/$check-ok"
done
for name in recordings video compare; do test -s "$dir/$name.png"; done

#!/bin/bash
# After scripts/build-app.sh and scripts/build-runtime.sh. Never run against
# an original project: copy a snapshot under a fresh run root for evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
lock="$STEEL_METAL_PATH/Tools/gpu_lock.sh"
app=".build/Cubix Studio.app/Contents/MacOS/Cubix Studio"
mkdir -p runs
trial=$(mktemp -d "$PWD/runs/native-check.XXXXXX")
echo "Native check output: $trial"
CUBIX_NO_PYTHON=1 CUBIX_AUTHOR_CHECK=window "$lock" "$app" --run "$trial/window"
CUBIX_NO_PYTHON=1 CUBIX_AUTHOR_CHECK=1 "$lock" "$app" --run "$trial/standalone"
python tests/check_native_artifacts.py "$trial/standalone"
CUBIX_EXPORT_NPZ=1 CUBIX_AUTHOR_CHECK=1 "$lock" "$app" --run "$trial/author"
"$lock" python tests/check_authoring.py "$trial/author"
"$lock" python tests/check_policies.py "$trial"/author/projects/*/experiments/*/RGB.safetensors
CUBIX_NO_PYTHON=1 CUBIX_TUTORIAL_CHECK=1 "$lock" "$app" --run "$trial/tutorial" --pick --wrist
for preset in tray 1; do
    CUBIX_NO_PYTHON=1 CUBIX_GOAL_CHECK=$preset "$lock" "$app" --run "$trial/$preset"
    "$lock" python tests/check_planner.py "$trial/$preset"
    python tests/check_native_artifacts.py "$trial/$preset"
done
CUBIX_VISION_CHECK=1 "$lock" "$app" --run "$trial/vision"
"$lock" python tests/check_vision.py "$trial/vision"
CUBIX_TRACK_CHECK=1 "$lock" "$app" --run "$trial/track"
if [[ -n ${SCENE:-} ]]; then
    CUBIX_NO_PYTHON=1 CUBIX_WORLD_CHECK="$SCENE" "$lock" "$app" --run "$trial/reach"
    "$lock" python tests/check_native.py "$SCENE"
fi
if [[ -n ${CUBIX_REFERENCE_PROJECT:-} ]]; then
    mkdir -p "$trial/reopen/projects"
    cp -R "$CUBIX_REFERENCE_PROJECT" "$trial/reopen/projects/"
    CUBIX_REOPEN_CHECK="$(basename "$CUBIX_REFERENCE_PROJECT")" CUBIX_NO_PYTHON=1 "$lock" "$app" --run "$trial/reopen"
fi

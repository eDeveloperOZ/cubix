#!/bin/bash
# Build both products first. Use only disposable copies for evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
lock="$STEEL_METAL_PATH/Tools/gpu_lock.sh"
app="$PWD/.build/Cubix Studio.app/Contents/MacOS/Cubix Studio"
bundle=$(cd "${CUBIX_INSTALLED_APP:-$PWD/.build/Cubix Studio.app}" && pwd -P)
nativeApp="$bundle/Contents/MacOS/Cubix Studio"
mkdir -p runs
trial=$(mktemp -d "$PWD/runs/native-check.XXXXXX")
echo "Native check output: $trial"
standalone=$(mktemp -d "${TMPDIR:-/tmp}/Cubix runs.XXXXXX")
echo "Isolated working directory: $standalone"
native() {
    local check=$1 run=$2
    shift 2
    # Keep the lock in the real user's cache. Strip the app's environment only.
    local isolation=CUBIX_NO_PYTHON=0
    if [[ -z ${CUBIX_INSTALLED_APP:-} ]]; then isolation=CUBIX_NO_PYTHON=1; fi
    (cd "$standalone" && "$lock" /usr/bin/env -i HOME="$HOME" PATH="$standalone" \
        CUBIX_SCENES="$standalone/Scenes" CUBIX_STANDALONE_CHECK=1 "$isolation" \
        CUBIX_BENCH="${CUBIX_BENCH:-0}" "$check" "$nativeApp" --run "$trial/$run" "$@")
}
native CUBIX_AUTHOR_CHECK=window window
native CUBIX_JOB_CHECK=1 job
native CUBIX_AUTHOR_CHECK=1 standalone
python tests/check_native_artifacts.py "$trial/standalone"
CUBIX_EXPORT_NPZ=1 CUBIX_AUTHOR_CHECK=1 "$lock" "$app" --run "$trial/author"
"$lock" python tests/check_authoring.py "$trial/author"
"$lock" python tests/check_policies.py "$trial"/author/projects/*/experiments/*/RGB.safetensors
native CUBIX_TUTORIAL_CHECK=1 tutorial --pick --wrist
for preset in tray 1; do
    native "CUBIX_GOAL_CHECK=$preset" "$preset"
    python tests/check_planner.py "$trial/$preset"
    python tests/check_native_artifacts.py "$trial/$preset"
done
native CUBIX_VISION_CHECK=1 camera
native CUBIX_TRACK_CHECK=1 feedback
CUBIX_VISION_CHECK=1 "$lock" "$app" --run "$trial/vision"
"$lock" python tests/check_vision.py "$trial/vision"
CUBIX_TRACK_CHECK=1 "$lock" "$app" --run "$trial/track"
if [[ -n ${SCENE:-} ]]; then
    native "CUBIX_WORLD_CHECK=$SCENE" reach
    "$lock" python tests/check_native.py "$SCENE"
fi
if [[ -n ${CUBIX_REFERENCE_PROJECT:-} ]]; then
    mkdir -p "$trial/reopen/projects"
    cp -R "$CUBIX_REFERENCE_PROJECT" "$trial/reopen/projects/"
    native "CUBIX_REOPEN_CHECK=$(basename "$CUBIX_REFERENCE_PROJECT")" reopen
    if [[ -n ${SCENE:-} ]] && compgen -G "$CUBIX_REFERENCE_PROJECT/experiments/*/Imitation-train.npz" >/dev/null; then
        python tests/compare_training.py "$trial/reach" "$CUBIX_REFERENCE_PROJECT"
    fi
fi
python tests/check_standalone.py "$trial"
echo "Native integration passed"

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
mkdir -p runs
trial=$(mktemp -d "$PWD/runs/authoring.XXXXXX")
echo "$trial"
app="${CUBIX_APP_DIR:-$PWD/.build/Authoring Studio.app}/Contents/MacOS/Cubix Studio"
test -x "$app"
if [[ $# -eq 0 ]]; then set -- geometry cameras; fi
for mode in "$@"; do
    dir="$trial/$mode"
    mkdir "$dir"
    touch "$dir/.workspace-test"
    if [[ "$mode" == legacyGeometry ]]; then
        cp -R "${CUBIX_LEGACY_FIXTURE:?Supply a disposable stock legacy scene}" "$dir/Legacy"
    fi
    CUBIX_NO_PYTHON=1 CUBIX_SCENES="$trial/Scenes" CUBIX_WORKSPACE_CHECK="$mode" CUBIX_QUIT_AFTER=7 \
        "$STEEL_METAL_PATH/Tools/gpu_lock.sh" "$app" --run "$dir"
    case "$mode" in
        templateClick|emptyClick) test -s "$dir/click-ok" && test -s "$dir/templateClick.png" || exit 1 ;;
        typing) test -s "$dir/typed-ok" ;;
        cavity|rimFeedback|prop|goalUI|cameraUI) test -s "$dir/$mode.png" ;;
    esac
done

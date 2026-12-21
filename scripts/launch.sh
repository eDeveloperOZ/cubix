#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/paths.sh
if [[ $(uname -sm) != "Darwin arm64" ]]; then
    echo "Open Terminal natively on an Apple silicon Mac running macOS 14 or later." >&2
    exit 1
fi
if ! command -v xcrun >/dev/null || ! xcrun --find swiftc >/dev/null 2>&1 || ! command -v python3 >/dev/null; then
    echo "Install Swift 6.3 or newer Command Line Tools with xcode-select --install." >&2
    exit 1
fi
app="$PWD/.build/Cubix Studio.app"
binary="$app/Contents/MacOS/Cubix Studio"
lock="$steel_root/Tools/gpu_lock.sh"
stamp=.build/studio-inputs
inputs=$(python3 scripts/studio.py fingerprint)
if [[ ${CUBIX_REBUILD:-0} == 1 || ! -x "$binary" || ! -x "$lock" || ! -f "$stamp" ||
      $(cat "$stamp") != "$inputs" || ! -s "$app/Contents/Frameworks/mlx.metallib" ||
      ! -s "$app/Contents/Resources/tabletop/base.xml" ]] ||
   ! python3 scripts/studio.py verify "$app/Contents/Info.plist" >/dev/null 2>&1; then
    echo "Preparing native Cubix Studio. First build can take several minutes."
    export CUBIX_APP_DIR="$app"
    ./scripts/build-app.sh
fi
python3 scripts/studio.py verify "$app/Contents/Info.plist"
[[ -x "$lock" ]] || { echo "Missing Steel GPU lock at $lock. Check STEEL_METAL_PATH." >&2; exit 1; }
export STEEL_GPU_LOCK_OWNER="${STEEL_GPU_LOCK_OWNER:-cubix-studio}"
echo "Waiting for the shared GPU. Quit Studio to release it."
exec "$lock" "$binary" "$@"

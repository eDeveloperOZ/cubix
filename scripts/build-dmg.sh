#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
app="${CUBIX_APP_DIR:-$PWD/.build/Cubix Studio.app}"
if [[ -z "${CUBIX_APP_DIR:-}" ]]; then
    if [[ ! -f .build/studio-inputs || "$(cat .build/studio-inputs)" != "$(python3 scripts/studio.py fingerprint)" || ! -x "$app/Contents/MacOS/Cubix Studio" ]]; then
        scripts/build-app.sh
    fi
fi
python3 scripts/studio.py verify "$app/Contents/Info.plist"
python3 scripts/studio.py check
stage=$(mktemp -d "$PWD/.build/volume.XXXXXX")
ditto "$app" "$stage/Cubix Studio.app"
ln -s /Applications "$stage/Applications"
output="$PWD/.build/$(python3 scripts/studio.py artifact)"
[[ ! -e "$output" ]] || { echo "Move the existing $output aside before repackaging." >&2; exit 1; }
hdiutil create -quiet -volname Cubix -format UDZO -srcfolder "$stage" "$output"
hdiutil verify -quiet "$output"
echo "$output"

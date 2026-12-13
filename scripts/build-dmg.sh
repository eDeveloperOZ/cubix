#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
app=".build/Cubix Studio.app"
[[ -x "$app/Contents/MacOS/Cubix Studio" ]] || scripts/build-app.sh
stage=$(mktemp -d "$PWD/.build/volume.XXXXXX")
ditto "$app" "$stage/Cubix Studio.app"
ln -s /Applications "$stage/Applications"
revision=$(git rev-parse --short HEAD 2>/dev/null || echo archive)
output="$PWD/.build/Cubix-$revision-$(date +%Y%m%d%H%M%S).dmg"
hdiutil create -quiet -volname Cubix -format UDZO -srcfolder "$stage" "$output"
hdiutil verify -quiet "$output"
echo "$output"

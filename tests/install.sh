#!/bin/bash
# Install from a verified disk image into a new, private Applications folder.
set -euo pipefail
image=${1:?Path to Cubix.dmg}
root=$(mktemp -d "${TMPDIR:-/tmp}/Cubix installation.XXXXXX")
mkdir "$root/Applications" "$root/volume"
hdiutil verify -quiet "$image"
hdiutil attach -quiet -readonly -nobrowse -mountpoint "$root/volume" "$image"
trap 'hdiutil detach -quiet "$root/volume"' EXIT
app="$root/Applications/Cubix Studio.app"
ditto "$root/volume/Cubix Studio.app" "$app"
plutil -lint "$app/Contents/Info.plist" >&2
for file in "$app/Contents/MacOS/Cubix Studio" "$app"/Contents/Frameworks/*.dylib; do
    [[ $(otool -l "$file" | awk '/minos /{print $2}') == 14.0 ]]
    if otool -L "$file" | tail -n +2 | grep -E 'Python|/Users/|/private/|/opt/|\.venv'; then
        echo "Nonportable linkage: $file" >&2
        exit 1
    fi
done
[[ -z $(find "$app" \( -type l -o -name '*.py' -o -name '*.pyc' \) -print -quit) ]]
"$(dirname "$0")/check_metal.sh" "$app" >&2
(cd "$app" && pwd -P)

#!/bin/bash
set -euo pipefail
iconset=.build/Cubix.iconset
mkdir -p "$iconset"
for size in 16 32 128 256 512; do
    for scale in 1 2; do
        pixels=$((size * scale))
        suffix=""
        if [[ $scale == 2 ]]; then suffix="@2x"; fi
        sips -z "$pixels" "$pixels" Apps/CubixStudio/Brand/cubix-app.png \
            --out "$iconset/icon_${size}x${size}$suffix.png" >/dev/null
    done
done
iconutil -c icns "$iconset" -o "$1/Cubix.icns"
cp Apps/CubixStudio/Brand/cubix-small.png "$1/"

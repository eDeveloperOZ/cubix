#!/bin/bash
# Only run on our private, pinned cache. The standalone Command Line Tools
# SDK can advertise @State without shipping the corresponding compiler macro.
set -euo pipefail
for source in ObjectProperties SceneGalleryView; do
    file="$1/Viewer/Sources/SteelViewer/$source.swift"
    if grep -q '@State ' "$file"; then
        sed -i '' 's/@State /@CubixViewState /g' "$file"
        printf '\n// Cubix compatibility change for standalone Command Line Tools.\nprivate typealias CubixViewState<Value> = SwiftUI.State<Value>\n' >> "$file"
    fi
done

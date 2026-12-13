#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
source scripts/link.sh
editor="$STEEL_METAL_PATH/Viewer/Sources/SteelViewerEditor"
mkdir -p .build/contacts
swiftc -target arm64-apple-macosx14.0 -swift-version 5 -O -j 4 -package-name viewer \
    -I "$products" Sources/CubixRuntime/*.swift Sources/CubixSteel/*.swift \
    "$editor"/{EditorScene,EditorSceneFolder,SceneComposition,SceneEntity,CatalogRobotAssets,EditorSolverSettings}.swift \
    Tools/Contacts/*.swift "${steelObjects[@]}" -o .build/contacts/check

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
source scripts/mlx.sh
source scripts/link.sh
editor="$STEEL_METAL_PATH/Viewer/Sources/SteelViewerEditor"
python viewer/prepare_editor.py "$editor" .build/Editor
sources=()
for file in "$editor"/*.swift; do
    case "${file##*/}" in
        EditorScene.swift|SceneEditor.swift|SceneEditorWindow.swift|EditorSolverSettings.swift|EditorSceneFolder.swift) file=".build/Editor/${file##*/}" ;;
    esac
    sources+=("$file")
done
swiftc -target arm64-apple-macosx14.0 -typecheck -whole-module-optimization -swift-version 5 -package-name viewer -D NATIVE \
    -I "$products" "${mlxFlags[@]}" viewer/*.swift Apps/CubixStudio/*.swift Sources/*/*.swift "${sources[@]}"
swift run -c release RuntimeChecks

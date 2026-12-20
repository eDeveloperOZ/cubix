#!/bin/bash
# Compile the editor sources in the bridge module, so the UI can share its live
# document and preview. All Swift modules come from the same pinned checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${STEEL_METAL_PATH:?Set STEEL_METAL_PATH to a built steel-metal checkout}"
products="$root/Viewer/.build/release"
editor="$root/Viewer/Sources/SteelViewerEditor"
if [[ ! -f "$editor/RobotJointControls.swift" ]]; then
    echo 'This checkout needs the Steel scene editor and joint controls. Unset STEEL_METAL_PATH to use the pinned build.' >&2
    exit 1
fi
mkdir -p .build
python3 viewer/prepare_editor.py "$editor" .build/Editor
sources=()
for file in "$editor"/*.swift; do
    case "${file##*/}" in
        EditorScene.swift|SceneEditor.swift|SceneEditorWindow.swift|EditorSolverSettings.swift|EditorSceneFolder.swift) file=".build/Editor/${file##*/}" ;;
    esac
    sources+=("$file")
done
swiftc -swift-version 5 -package-name viewer -O -emit-library -module-name CubixViewer -I "$products" \
  viewer/*.swift Sources/CubixSteel/SteelInput.swift "${sources[@]}" "$products"/{SteelViewer,SteelViewerRender,MetalSimRenderer,Assets,Solver,Collision,Scene,Geometry,Utils}.o \
  -o .build/libCubixViewer.dylib

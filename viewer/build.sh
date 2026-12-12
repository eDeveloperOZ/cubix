#!/bin/bash
# Build against the same local SteelViewer modules used for the editor.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${STEEL_METAL_PATH:?Set STEEL_METAL_PATH to a built steel-metal checkout}"
products="$root/Viewer/.build/release"
mkdir -p .build
swiftc -swift-version 5 -O -emit-library -module-name CubixViewer -I "$products" \
  viewer/Bridge.swift viewer/Tabletop.swift viewer/Studio.swift viewer/StudioView.swift "$products"/{SteelViewer,SteelViewerRender,MetalSimRenderer,Assets,Solver,Collision,Scene,Geometry,Utils}.o \
  -o .build/libCubixViewer.dylib

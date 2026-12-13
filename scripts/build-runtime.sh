#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
source scripts/link.sh
cp -R "$products"/steel-metal_*.bundle .build/
cp examples/so101.json .build/so101.json
swiftc -target arm64-apple-macosx14.0 -swift-version 5 -O -emit-library -module-name CubixSteel -I "$products" \
  Sources/CubixRuntime/*.swift Sources/CubixSteel/*.swift Bindings/SteelAPI.swift \
  "${steelObjects[@]}" -o .build/libCubixSteel.dylib
source scripts/mlx.sh
source scripts/link.sh
mkdir -p .build/Frameworks
cp "$MLX_ROOT"/lib/{libmlx.dylib,libjaccl.dylib,mlx.metallib} .build/Frameworks/
swiftc -target arm64-apple-macosx14.0 -swift-version 5 -O -module-name CubixCLI -I "$products" "${mlxFlags[@]}" \
  Sources/*/*.swift Apps/CubixCLI/main.swift "${steelObjects[@]}" "${mlxObjects[@]}" \
  -Xlinker -rpath -Xlinker @executable_path/Frameworks -o .build/cubix-native

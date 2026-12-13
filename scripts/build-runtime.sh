#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
source scripts/link.sh
swiftc -swift-version 5 -O -emit-library -module-name CubixSteel -I "$products" \
  Sources/CubixRuntime/*.swift Sources/CubixSteel/*.swift Bindings/SteelAPI.swift \
  "${steelObjects[@]}" -o .build/libCubixSteel.dylib

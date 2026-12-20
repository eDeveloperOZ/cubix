#!/bin/bash
# Exercise the same legacy settings as tests/test_steel_input.py without starting a simulation.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
products="$STEEL_METAL_PATH/.build/release"
swiftc -target arm64-apple-macosx14.0 -parse-as-library -swift-version 5 -I "$products" \
    Sources/CubixSteel/SteelInput.swift tests/SteelInputChecks.swift \
    "$products"/{Assets,Solver,Collision,Scene,Geometry,Utils}.o -o .build/SteelInputChecks
.build/SteelInputChecks

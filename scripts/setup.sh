#!/bin/bash
# Sourced by the launchers from the root of a Cubix checkout.
set -euo pipefail
if ! command -v uv >/dev/null; then export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"; fi
if [[ $(uname -sm) != "Darwin arm64" ]]; then echo "Cubix needs an Apple silicon Mac and a native Terminal." >&2; exit 1; fi
command -v uv >/dev/null || { echo "Install uv first (brew install uv) and reopen Cubix." >&2; exit 1; }
xcrun --find swift >/dev/null || { echo "Run xcode-select --install first." >&2; exit 1; }
source scripts/paths.sh
if [[ ${CUBIX_NATIVE_BUILD:-0} == 1 ]]; then
    toolchain=$(xcrun swiftc --version | head -1)
    if ! echo "$toolchain" | awk '/Swift version/ { for(i=1; i<=NF; i++) if ($i=="version") { split($(i+1),v,"."); ok=(v[1]>6 || (v[1]==6 && v[2]>=4)) } } END { exit !ok }'; then
        echo "Install Swift 6.4 or newer Command Line Tools. Found $toolchain." >&2
        exit 1
    fi
fi
if [[ -z "${STEEL_METAL_PATH:-}" ]]; then
    if [[ -n ${METAL_SIM_RENDERER_PATH:-} ]]; then
        echo "Unset METAL_SIM_RENDERER_PATH for the pinned build, or supply an explicit STEEL_METAL_PATH for development." >&2
        exit 1
    fi
    export STEEL_METAL_PATH="$steel_root"
    root="$STEEL_METAL_PATH"
    if [[ ! -e "$root/.git" ]]; then
        mkdir -p "$root"
        git -C "$root" init -q
    fi
    if ! git -C "$root" rev-parse --verify HEAD >/dev/null 2>&1; then
        echo "Downloading Steel Metal for this Mac…"
        git -C "$root" fetch --no-tags --depth=1 "$steel_url" "$rev"
        git -C "$root" checkout --detach "$rev"
    fi
    [[ $(git -C "$root" rev-parse HEAD) = "$rev" ]] || { echo "Unexpected revision in $root" >&2; exit 1; }
else
    root="$(cd "$STEEL_METAL_PATH" && pwd)"
    export STEEL_METAL_PATH="$root"
fi
mkdir -p .build
signature="$( { printf '%s\n' "$root" "$PWD"; cat pyproject.toml "$root/python/pyproject.toml" scripts/build-constraints.txt; } | shasum -a 256 )"
if [[ ! -x .venv/bin/cubix || ! -f .build/environment || "$(cat .build/environment)" != "$signature" ]]; then
    if [[ ! -d .venv ]]; then uv venv --python 3.12; fi
    .venv/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || {
        echo "This checkout needs a Python 3.12 .venv. Move the existing .venv aside and retry." >&2
        exit 1
    }
    uv pip install --python .venv/bin/python -c scripts/build-constraints.txt -e "$root/python" -e '.[learn,lerobot]'
    echo "$signature" > .build/environment
fi
export PATH="$PWD/.venv/bin:$PATH"
python examples/tabletop/fetch.py
if [[ ! -f "$root/.build/release/libSteelC.dylib" ]]; then
    echo "Building physics. This can take several minutes on first launch."
    swift build --cache-path "$CUBIX_CACHE/swiftpm" -c release -j 4 --package-path "$root" --product SteelC
fi
if [[ ! -e "$root/Viewer/.build/release/SteelViewer.o" ]]; then
    echo "Building the Swift viewer…"
    swift build --cache-path "$CUBIX_CACHE/swiftpm" --force-resolved-versions -c release -j 4 --package-path "$root/Viewer" --product steel-viewer
fi
bridgeid="$( { printf '%s\n' "$signature"; cat viewer/*.swift Sources/CubixSteel/SteelInput.swift viewer/build.sh viewer/prepare_editor.py; stat -f '%m' "$root/Viewer/.build/release/SteelViewer.o"; } | shasum -a 256 )"
if [[ ${CUBIX_NATIVE_BUILD:-0} != 1 && ( ! -f .build/libCubixViewer.dylib || ! -f .build/bridge || "$(cat .build/bridge)" != "$bridgeid" ) ]]; then
    ./viewer/build.sh
    echo "$bridgeid" > .build/bridge
fi
export STEEL_METAL_RESOURCES="$root/Viewer/.build/release"
export CUBIX_VIEWER_LIB="$PWD/.build/libCubixViewer.dylib"

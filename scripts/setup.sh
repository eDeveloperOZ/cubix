#!/bin/bash
# Sourced by the launchers from the root of a Cubix checkout.
set -euo pipefail
if ! command -v uv >/dev/null; then export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"; fi
if [[ $(uname -sm) != "Darwin arm64" ]]; then echo "Cubix needs an Apple silicon Mac and a native Terminal." >&2; exit 1; fi
command -v uv >/dev/null || { echo "Install uv first (brew install uv) and reopen Cubix." >&2; exit 1; }
xcrun --find swift >/dev/null || { echo "Run xcode-select --install first." >&2; exit 1; }
rev=0b8ca0ed1701fe8fa2762837487976920c57d829
export CUBIX_CACHE="${CUBIX_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/cubix}"
[[ $CUBIX_CACHE = /* ]] || { echo "CUBIX_CACHE must be absolute." >&2; exit 1; }
if [[ -z "${STEEL_METAL_PATH:-}" ]]; then
    export STEEL_METAL_PATH="$CUBIX_CACHE/steel-metal/$rev"
    root="$STEEL_METAL_PATH"
    if [[ ! -e "$root/.git" ]]; then
        mkdir -p "$root"
        git -C "$root" init -q
    fi
    if ! git -C "$root" rev-parse --verify HEAD >/dev/null 2>&1; then
        echo "Downloading Steel Metal for this Mac…"
        git -C "$root" fetch --depth=1 https://github.com/eDeveloperOZ/steel-metal.git "$rev"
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
    swift build --cache-path "$CUBIX_CACHE/swiftpm" -c release -j 4 --package-path "$root/Viewer" --product steel-viewer
fi
bridgeid="$( { printf '%s\n' "$signature"; cat viewer/*.swift viewer/build.sh viewer/prepare_editor.py; stat -f '%m' "$root/Viewer/.build/release/SteelViewer.o"; } | shasum -a 256 )"
if [[ ${CUBIX_NATIVE_BUILD:-0} != 1 && ( ! -f .build/libCubixViewer.dylib || ! -f .build/bridge || "$(cat .build/bridge)" != "$bridgeid" ) ]]; then
    ./viewer/build.sh
    echo "$bridgeid" > .build/bridge
fi
export STEEL_METAL_RESOURCES="$root/Viewer/.build/release"
export CUBIX_VIEWER_LIB="$PWD/.build/libCubixViewer.dylib"

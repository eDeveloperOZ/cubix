# Shared by the source launcher, app builder and reference setup.
steel_url=https://github.com/skild-ai/steel-metal.git
rev=7b26b7710090424dbf8b76e7f762de7d121d95af
export CUBIX_CACHE="${CUBIX_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/cubix}"
[[ $CUBIX_CACHE = /* ]] || { echo "CUBIX_CACHE must be an absolute path." >&2; exit 1; }
steel_root="${STEEL_METAL_PATH:-$CUBIX_CACHE/steel-metal/$rev}"

# The linker steps read per-module objects, modules and bundles from
# <package>/.build/release, the Swift Build engine's layout. Swift 6.3 ships
# that engine behind --build-system swiftbuild and writes the same products
# to .build/out/Products/Release. Select it explicitly and link the release
# path to SwiftPM's reported bin path when that path is missing or stale.
swift_build_release() {
    local package=$1
    shift
    local flags=(--build-system swiftbuild -c release --package-path "$package" "$@")
    swift build "${flags[@]}"
    local bin release="$package/.build/release"
    bin=$(swift build "${flags[@]}" --show-bin-path)
    if [[ -L $release || ! -e $release ]] &&
       [[ $(cd "$bin" && pwd -P) != $(cd "$release" 2>/dev/null && pwd -P) ]]; then
        ln -sfn "$bin" "$release"
    fi
}

#!/bin/bash
# Build a Git snapshot without inheriting an interpreter, source tree, or dependency caches.
# The host's installed CLT and uv are prerequisites. Do not change the real GPU lock.
set -euo pipefail
cd "$(dirname "$0")/.."
snapshot=$(git rev-parse --verify "${1:-HEAD}^{tree}")
root=$(mktemp -d "/private/tmp/Cubix clean.XXXXXX")
echo "Clean build root: $root"
echo "Git tree: $snapshot"
mkdir -p "$root"/{bin,source,home,cache,tmp,empty}
ln -s "$(command -v uv)" "$root/bin/uv"
git archive "$snapshot" | tar -xf - -C "$root/source"
cd "$root/source"
env -i HOME="$root/home" CFFIXED_USER_HOME="$root/home" TMPDIR="$root/tmp/" \
    PATH="$root/bin:/usr/bin:/bin:/usr/sbin:/sbin" LANG=en_US.UTF-8 \
    GIT_TERMINAL_PROMPT=0 GIT_CONFIG_NOSYSTEM=1 \
    CUBIX_CACHE="$root/cache/cubix" UV_CACHE_DIR="$root/cache/uv" \
    UV_PYTHON_INSTALL_DIR="$root/home/python" UV_MANAGED_PYTHON=1 \
    CLANG_MODULE_CACHE_PATH="$root/cache/clang" SWIFT_MODULECACHE_PATH="$root/cache/swift" \
    /bin/bash -eu -o pipefail -c '
        sw_vers
        swift --version
        uv --version
        ./scripts/build-app.sh
        ./scripts/build-runtime.sh
        ./scripts/check-swift.sh
        .venv/bin/python -c "import pathlib,sys; print(sys.base_prefix); assert pathlib.Path(sys.base_prefix).is_relative_to(pathlib.Path.home())"
        .build/release/RuntimeChecks ".build/Cubix Studio.app/Contents/Resources/tabletop" | .venv/bin/python tests/check_ik.py
        ./scripts/build-dmg.sh > .build/image.path
    '
# Run as the actual desktop user. The lock must use the same HOME as other agents.
app=$(./tests/install.sh "$(tail -1 .build/image.path)")
echo "Installed: $app"
steel=("$root"/cache/cubix/steel-metal/*)
[[ ${#steel[@]} == 1 ]]
for target in Collision Solver; do
    diff -qr "${steel[0]}/Sources/$target/Shaders" \
        "$app/Contents/Resources/steel-metal_$target.bundle/Contents/Resources/Shaders"
done
diff -qr .build/Frameworks "$app/Contents/Frameworks"
# Steel can fall back to its compile-time source path. Make that path and
# the freshly installed interpreter unavailable for the entire app run.
run=$(mktemp -d "$root/run.XXXXXX")
(
    cd "$root/empty"
    offline=$(mktemp -d "$root/offline.XXXXXX")
    trap 'mv "$offline"/* "$root/"' EXIT
    mv "$root/source" "$root/cache" "$root/home" "$offline/"
    [[ ! -e "$root/source" && ! -e "$root/cache" && ! -e "$root/home" ]]
    "$offline"/cache/cubix/steel-metal/*/Tools/gpu_lock.sh /usr/bin/env -i HOME="$HOME" PATH="$PWD" \
        CUBIX_STANDALONE_CHECK=1 CUBIX_SCENES="$run/scenes" CUBIX_AUTHOR_CHECK=1 \
        "$app/Contents/MacOS/Cubix Studio" --run "$run"
)
.venv/bin/python tests/check_native_artifacts.py "$run"
echo "Clean build and installed Metal smoke passed: $snapshot"

#!/bin/bash
# Verify the stock, locally assembled bundle even on a Mac with no build cache.
# Update these reference digests only alongside an audited dependency change.
set -euo pipefail
export LC_ALL=C
cd "${1:?Path to Cubix Studio.app}/Contents"
# Unmodified payload from the macOS 14 arm64 wheel pinned in scripts/metal.sh.
(cd Frameworks && shasum -a 256 -c - <<'HASHES'
ee8911b8e4e73aeb311d8c2a9a9d471dbe2b2530956c92cf25d63512c01958ea  libjaccl.dylib
2b59923a28080f99d6bff87cf9432f1da5bc641ffab03df6bb8daece764cc2c7  libmlx.dylib
ec8ff5107227f9f683f1d61c7940dbfc2a90fb199bf41dce11beb0db5393fca0  mlx.metallib
HASHES
)
# Hash the ordered SHA-256 listing, including relative names. Reference trees
# are Sources/{Solver,Collision}/Shaders at the pinned Steel commit.
check_shaders() {
    local target=$1 expected=$2 actual
    actual=$(
        cd "Resources/steel-metal_$target.bundle/Contents/Resources/Shaders" || exit 1
        find . -type f -name '*.metal' | sort |
            while IFS= read -r file; do shasum -a 256 "$file"; done |
            shasum -a 256 | cut -d' ' -f1
    )
    if [[ $actual != "$expected" ]]; then
        echo "Missing, modified or unexpected $target Metal sources" >&2
        return 1
    fi
    echo "$target shaders OK"
}
check_shaders Solver f911b389e8145309077259c1c8ccd6926b76c99b1e57ea56528e59170a32c8fd
check_shaders Collision 64393b5ba043b9a17a607d6ce676e61627d821b1a20fdc8192c4d0ce5e93a5a2

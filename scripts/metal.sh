# Source from the repository root. Select the same arm64 kernels on all
# build hosts, independent of the Python interpreter's deployment target.
wheel=mlx_metal-0.32.5-py3-none-macosx_14_0_arm64.whl
sha=c662c3543b9c5da2cbe121269cdf099d14447a48dac2d4d3e96965df3629c787
url="https://files.pythonhosted.org/packages/82/9f/de0f97f5f59cef6335c5a22ce9f262da0f1743f70e7ab080286f5fb3bdee/$wheel"
archive="$CUBIX_CACHE/$wheel"
mkdir -p "$CUBIX_CACHE"
if [[ ! -f "$archive" ]]; then
    temp=$(mktemp "$archive.XXXXXX")
    curl --silent --show-error --fail --location --retry 3 --output "$temp" "$url"
    [[ $(shasum -a 256 "$temp" | cut -d' ' -f1) == "$sha" ]] || { echo "Invalid MLX archive" >&2; exit 1; }
    mv "$temp" "$archive"
fi
export MLX_ROOT="$PWD/.build/metal/$sha/mlx"
if [[ ! -f "$MLX_ROOT/.ready" ]]; then
    [[ $(shasum -a 256 "$archive" | cut -d' ' -f1) == "$sha" ]] || { echo "Invalid MLX archive: $archive" >&2; exit 1; }
    mkdir -p "$MLX_ROOT"
    unzip -qo "$archive" 'mlx/*' -d "$MLX_ROOT/.."
    for asset in libmlx.dylib libjaccl.dylib mlx.metallib; do
        [[ -s "$MLX_ROOT/lib/$asset" ]] || { echo "Missing MLX runtime asset: $asset" >&2; exit 1; }
    done
    touch "$MLX_ROOT/.ready"
fi

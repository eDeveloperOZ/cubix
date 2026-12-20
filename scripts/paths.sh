# Shared by the source launcher, app builder and reference setup.
rev=0b8ca0ed1701fe8fa2762837487976920c57d829
export CUBIX_CACHE="${CUBIX_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/cubix}"
[[ $CUBIX_CACHE = /* ]] || { echo "CUBIX_CACHE must be an absolute path." >&2; exit 1; }
steel_root="${STEEL_METAL_PATH:-$CUBIX_CACHE/steel-metal/$rev}"

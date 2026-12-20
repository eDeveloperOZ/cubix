# Shared by the source launcher, app builder and reference setup.
steel_url=https://github.com/skild-ai/steel-metal.git
rev=7b26b7710090424dbf8b76e7f762de7d121d95af
export CUBIX_CACHE="${CUBIX_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/cubix}"
[[ $CUBIX_CACHE = /* ]] || { echo "CUBIX_CACHE must be an absolute path." >&2; exit 1; }
steel_root="${STEEL_METAL_PATH:-$CUBIX_CACHE/steel-metal/$rev}"

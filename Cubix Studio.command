#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
app=".build/Cubix Studio.app/Contents/MacOS/Cubix Studio"
if [[ -x "$app" && ${CUBIX_LEGACY:-0} != 1 && ( $# == 0 || ( $# == 2 && $1 == --run ) ) ]]; then
    exec "$app" "$@"
fi
source scripts/setup.sh
exec cubix studio "$@"

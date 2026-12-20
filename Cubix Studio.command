#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${CUBIX_LEGACY:-0} != 1 && ( $# == 0 || ( $# == 2 && $1 == --run ) ) ]]; then
    exec /bin/bash scripts/launch.sh "$@"
fi
source scripts/setup.sh
exec cubix studio "$@"

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
app=".build/Cubix Studio.app/Contents/MacOS/Cubix Studio"
if [[ -x "$app" && ${CUBIX_LEGACY:-0} != 1 && ( $# == 0 || ( $# == 1 && $1 == --wrist ) ) ]]; then
    exec "$app" --pick "$@"
fi
source scripts/setup.sh
if ! python -c 'from pathlib import Path;import json;from cubix.tabletop import source_id;p=Path("runs/tabletop/replay.json");exit(0 if p.exists() and json.loads(p.read_text()).get("source_id")==source_id(Path("examples/tabletop")) else 1)'; then
    echo "Collecting the four demonstrations and fitting the first transfer on Metal…"
    "$STEEL_METAL_PATH/Tools/gpu_lock.sh" cubix tabletop run
fi
exec cubix tabletop view "$@"

#!/bin/bash
# Run only on disposable scenes. Never open an application or modify a project.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/build-contacts.sh
check=.build/contacts/check
mkdir -p runs
out=$(mktemp -d "$PWD/runs/contacts.XXXXXX")
echo "Contact report directory $out"
catalog() {
    mkdir "$2"
    python - "$1" "$2" <<'PY'
from pathlib import Path
import sys
from cubix.catalog import prepare
prepare(*map(Path, sys.argv[1:]))
PY
}
assets=${CUBIX_CONTACT_CATALOG:-$out/catalog}
if [[ -z ${CUBIX_CONTACT_CATALOG:-} ]]; then catalog examples/tabletop/scene.xml "$assets"; fi
replay() {
    sleep 3
    STEEL_GPU_LOCK_OWNER=cubix-contacts STEEL_GPU_LOCK_WAIT=180 \
        "$STEEL_METAL_PATH/Tools/gpu_lock.sh" "$check" "$@"
}
case "${1:-}" in
    --upgrade)
        [[ $# == 2 ]]
        "$check" --upgrade "$assets" "$2" "$out/upgraded"
        exit ;;
    --replay)
        [[ $# == 3 ]]
        replay --replay "$2" "$3" "$out/replay.json"
        python tests/check_contacts.py report "$out/replay.json"
        exit ;;
    --compare)
        [[ $# == 1 ]]
        git show bcaf9c377204e84393eb12d58b8c9b1756a9c7b2:examples/tabletop/scene.xml > "$out/legacy.xml"
        ln -s "$PWD/examples/tabletop/assets" "$out/assets"
        catalog "$out/legacy.xml" "$out/legacy"
        "$check" --fixture "$out/legacy" "$out/old"
        "$check" --upgrade "$assets" "$out/old" "$out/upgraded"
        if "$check" --upgrade "$assets" "$out/upgraded" "$out/twice" > "$out/rejected.log"; then exit 1; fi
        if "$check" --upgrade "$assets" "$out/old" "$out/old" >> "$out/rejected.log"; then exit 1; fi
        echo "Rejected repeated upgrade and overwrite" ;;
    "") [[ $# == 0 ]] ;;
    *) echo "Usage: $0 [--compare | --upgrade SCENE | --replay SCENE PLAN]" >&2; exit 2 ;;
esac
"$check" --fixture "$assets" "$out/current"
python tests/check_contacts.py plans "$out"
replay --live "$assets" "$out/probes.json" "$out/live.json"
replay --replay "$out/current" "$out/grasp.json" "$out/grip.json"
if [[ -d "$out/old" ]]; then
    for name in old upgraded; do
        replay --replay "$out/$name" "$out/probes.json" "$out/$name.json"
    done
fi
python tests/check_contacts.py audit "$out" | tee "$out/summary.txt"

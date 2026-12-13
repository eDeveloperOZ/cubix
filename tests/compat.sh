#!/bin/bash
# Supply a private installation and reference runs, never modify original models.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
lock="$STEEL_METAL_PATH/Tools/gpu_lock.sh"
app="${CUBIX_INSTALLED_APP:?Installed app required}/Contents/MacOS/Cubix Studio"
root=$(mktemp -d "$PWD/runs/compat.XXXXXX")
echo "$root"
mkdir -p "$root/restore/projects" "$root/table" "$root/empty"
isolated() {
    (cd "$root" && "$lock" /usr/bin/env -i HOME="$HOME" PATH="$root/empty" CUBIX_STANDALONE_CHECK=1 \
        CUBIX_SCENES="$root/scenes" "$1" "$app" --run "$root/$2" "${@:3}")
}
cp "${CUBIX_WRIST_RUN:?Wrist run required}"/{xy.safetensors,vision.safetensors,vision-results.json} "$root/table/"
cp "${CUBIX_TUTORIAL_RUN:?Tutorial run required}/transfer.safetensors" "$root/table/"
isolated CUBIX_TUTORIAL_CHECK=1 table --pick --wrist
isolated CUBIX_TRANSFER_CHECK=1 table
"$lock" python tests/check_transfer.py "$root/table"
for project in "$@"; do
    cp -R "$project" "$root/restore/projects/"
    isolated "CUBIX_REOPEN_CHECK=$(basename "$project")" restore
done
# A converter which exits immediately should leave a usable native episode.
CUBIX_PYTHON=/usr/bin/false CUBIX_AUTHOR_CHECK=1 "$lock" "$app" --run "$root/failed" > "$root/converter.log"
grep 'LeRobot export failed' "$root/converter.log"
python tests/check_native_artifacts.py "$root/failed"

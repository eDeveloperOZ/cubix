#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
python viewer/prepare_editor.py "$STEEL_METAL_PATH/Viewer/Sources/SteelViewerEditor" .build/Editor
source scripts/mlx.sh
source scripts/link.sh
app="${CUBIX_APP_DIR:-$PWD/.build/Cubix Studio.app}/Contents"
resources="$app/Resources"
mkdir -p "$app"/{Resources,MacOS,Frameworks}
cp "$MLX_ROOT"/lib/{libmlx.dylib,libjaccl.dylib,mlx.metallib} "$app/Frameworks/"
cp -R "$products"/*.bundle "$resources/"
cp LICENSE NOTICE "$resources/"
cp docs/THIRD_PARTY.md "$resources/"
cp docs/RELEASE.md "$resources/"
bash scripts/app-icon.sh "$resources"
cp "$source_dir/LICENSE" "$resources/LICENSE.mlx-swift"
cp "$source_dir/Source/Cmlx/mlx-c/LICENSE" "$resources/LICENSE.mlx-c"
cp "$PWD/.venv/lib/python3.12/site-packages/mlx-0.32.5.dist-info/licenses/LICENSE" "$resources/LICENSE.mlx"
cp -f "$swiftmlx/.build/checkouts/swift-numerics/LICENSE.txt" "$resources/LICENSE.numerics"
cp "$STEEL_METAL_PATH/LICENSE" "$resources/LICENSE.steel"
cp "$STEEL_METAL_PATH/NOTICE" "$resources/NOTICE.steel"
cp "$STEEL_METAL_PATH/Documentation/THIRD_PARTY_NOTICES.md" "$resources/THIRD_PARTY_NOTICES.steel.md"
cp "$STEEL_METAL_PATH/Documentation/AUTHORS" "$resources/AUTHORS.steel"
mkdir -p "$resources/tabletop"
cp -RL examples/tabletop/{assets,*.json,scene.xml} "$resources/tabletop/"
python scripts/arm.py "$resources/tabletop"
python - "$resources/tabletop" <<'PY'
import sys, json, tempfile, shutil
from pathlib import Path
from cubix import catalog, workspace
root = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as tmp:
    catalog.prepare(root / 'scene.xml', Path(tmp))
    for part in ['base.xml','bowl.xml']:
        shutil.copy(Path(tmp) / part, root)
task=json.loads((root/'task.json').read_text())
task.update(low=workspace.LOW.tolist(), high=workspace.HIGH.tolist(),
            validation=json.loads((root/'validation.json').read_text()),
            demos=[row['mm'] for row in json.loads((root/'grid.json').read_text())])
(root/'studio.json').write_text(json.dumps(task))
PY
python scripts/studio.py plist "$app/Info.plist"
editor="$STEEL_METAL_PATH/Viewer/Sources/SteelViewerEditor"
sources=()
for file in "$editor"/*.swift; do
    case "${file##*/}" in
        EditorScene.swift|SceneEditor.swift|SceneEditorWindow.swift|EditorSolverSettings.swift|EditorSceneFolder.swift) file=".build/Editor/${file##*/}" ;;
    esac
    sources+=("$file")
done
shopt -s nullglob
swiftc -target arm64-apple-macosx14.0 -swift-version 5 -package-name viewer -O -j 4 -D NATIVE -module-name CubixStudio -I "$products" \
    "${mlxFlags[@]}" viewer/*.swift Apps/CubixStudio/*.swift Sources/*/*.swift "${sources[@]}" \
    "${steelObjects[@]}" "${mlxObjects[@]}" -Xlinker -rpath -Xlinker @executable_path/../Frameworks \
    -framework AVKit -o "$app/MacOS/Cubix Studio"
python scripts/studio.py verify "$app/Info.plist"
if [[ "${app%/Contents}" == "$PWD/.build/Cubix Studio.app" ]]; then
    python scripts/studio.py fingerprint > .build/studio-inputs
fi
echo "Built ${app%/Contents}"

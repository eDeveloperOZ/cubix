#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBIX_NATIVE_BUILD=1
source scripts/setup.sh
python viewer/prepare_editor.py "$STEEL_METAL_PATH/Viewer/Sources/SteelViewerEditor" .build/Editor
source scripts/mlx.sh
source scripts/link.sh
app="$PWD/.build/Cubix Studio.app/Contents"
resources="$app/Resources"
mkdir -p "$app"/{Resources,MacOS,Frameworks}
cp "$MLX_ROOT"/lib/{libmlx.dylib,libjaccl.dylib,mlx.metallib} "$app/Frameworks/"
cp -R "$products"/*.bundle "$resources/"
cp LICENSE NOTICE "$resources/"
cp "$source_dir/LICENSE" "$resources/LICENSE.mlx-swift"
cp "$source_dir/Source/Cmlx/mlx-c/LICENSE" "$resources/LICENSE.mlx-c"
cp "$MLX_ROOT/../mlx-0.32.5.dist-info/licenses/LICENSE" "$resources/LICENSE.mlx"
cp "$swiftmlx/.build/checkouts/swift-numerics/LICENSE.txt" "$resources/LICENSE.numerics"
cp "$STEEL_METAL_PATH/LICENSE" "$resources/LICENSE.steel"
mkdir -p "$resources/tabletop"
cp -RL examples/tabletop/{assets,*.json,scene.xml} "$resources/tabletop/"
python - "$resources/tabletop" <<'PY'
import sys, json, tempfile, shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from cubix import catalog, workspace
root = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as tmp:
    catalog.prepare(root / 'scene.xml', Path(tmp))
    for part in ['base.xml','bowl.xml']:
        shutil.copy(Path(tmp) / part, root)
task=json.loads((root/'task.json').read_text())
scene = ET.parse(root / "scene.xml")
limits = [list(map(float, scene.find(f".//joint[@name='{name}']").get("range").split())) for name in task["joints"]]
(root / "limits.json").write_text(json.dumps(limits))
task.update(low=workspace.LOW.tolist(), high=workspace.HIGH.tolist(),
            validation=json.loads((root/'validation.json').read_text()),
            demos=[row['mm'] for row in json.loads((root/'grid.json').read_text())])
(root/'studio.json').write_text(json.dumps(task))
PY
cat > "$app/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>org.cubixrobotics.studio</string>
<key>CFBundleName</key><string>Cubix Studio</string>
<key>CFBundleExecutable</key><string>Cubix Studio</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>2</string>
<key>CFBundleShortVersionString</key><string>0.2.0</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
editor="$STEEL_METAL_PATH/Viewer/Sources/SteelViewerEditor"
sources=()
for file in "$editor"/*.swift; do
    case "${file##*/}" in
        EditorScene.swift|SceneEditor.swift|SceneEditorWindow.swift) file=".build/Editor/${file##*/}" ;;
    esac
    sources+=("$file")
done
shopt -s nullglob
swiftc -swift-version 5 -package-name viewer -O -j 4 -D NATIVE -module-name CubixStudio -I "$products" \
    "${mlxFlags[@]}" viewer/*.swift Apps/CubixStudio/*.swift Sources/*/*.swift "${sources[@]}" \
    "${steelObjects[@]}" "${mlxObjects[@]}" -Xlinker -rpath -Xlinker @executable_path/../Frameworks \
    -o "$app/MacOS/Cubix Studio"
echo "Built .build/Cubix Studio.app"

#!/bin/bash
# Use Apple's prebuilt Metal kernels + C++ runtime from mlx-metal, without
# importing Python or rebuilding the shaders with Xcode.
set -euo pipefail
source_dir="$PWD/.build/mlx-swift"
if [[ ! -d "$source_dir/.git" ]]; then
    git clone --depth 1 -b 0.32.3 https://github.com/ml-explore/mlx-swift.git "$source_dir"
fi
[[ $(git -C "$source_dir" rev-parse HEAD) == 19601207e9a0de51e03ee6ec0c3c5f3784275075 ]]
git -C "$source_dir" submodule update --init --depth 1 Source/Cmlx/mlx-c
export MLX_ROOT="$PWD/.venv/lib/python3.12/site-packages/mlx"
[[ -f "$MLX_ROOT/lib/mlx.metallib" ]] || { echo 'Missing mlx-metal. Run setup first.' >&2; exit 1; }
[[ -d "$PWD/.venv/lib/python3.12/site-packages/mlx_metal-0.32.5.dist-info" ]] || {
    echo "The native bridge needs mlx and mlx-metal 0.32.5" >&2; exit 1;
}
stamp=.build/SwiftMLX/bindings.stamp
if [[ -f .build/SwiftMLX/.build/release/Modules/MLX.swiftmodule && "$stamp" -nt scripts/Bindings.swift && "$stamp" -nt scripts/mlx.sh ]]; then return 0; fi
mkdir -p .build/SwiftMLX
# Stage only the C bridge, without the shader sources. 0.32.5 added
# optional global_scale to gather_qmm before sorted_indices.
mkdir -p .build/SwiftMLX/Source/Cmlx/mlx-c/mlx
for name in MLX cLogSupport; do
    ln -sfn "../../mlx-swift/Source/$name" ".build/SwiftMLX/Source/$name"
done
cp -R "$source_dir/Source/Cmlx/include" .build/SwiftMLX/Source/Cmlx/
cp -R "$source_dir/Source/Cmlx/mlx-c/mlx/c" .build/SwiftMLX/Source/Cmlx/mlx-c/mlx/
sed -i '' '1711s/sorted_indices,/std::nullopt, sorted_indices,/' .build/SwiftMLX/Source/Cmlx/mlx-c/mlx/c/ops.cpp
sed -i '' '642s/std::string(mask_mode)/-1, std::string(mask_mode)/' .build/SwiftMLX/Source/Cmlx/mlx-c/mlx/c/fast.cpp
cp scripts/Bindings.swift .build/SwiftMLX/Package.swift
swift build --build-system native -c release --package-path .build/SwiftMLX -j 4 --target MLX
touch "$stamp"

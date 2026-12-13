# Sourced in Bash after setup and mlx.sh.
products="$STEEL_METAL_PATH/Viewer/.build/release"
swiftmlx="$PWD/.build/SwiftMLX"
modules="$swiftmlx/.build/release"
mlxFlags=(-I "$modules" -I "$swiftmlx/Source/Cmlx/include"
    -Xcc "-fmodule-map-file=$swiftmlx/.build/out/Intermediates.noindex/GeneratedModuleMaps/cLogSupport.modulemap"
    -I "$swiftmlx/.build/checkouts/swift-numerics/Sources/_NumericsShims/include")
mlxObjects=("$modules"/{Cmlx,MLX,ComplexModule,Numerics,RealModule,_NumericsShims,cLogSupport}.o
    -lc++ -L "${MLX_ROOT:-}/lib" -lmlx)
steelObjects=("$products"/{SteelViewer,SteelViewerRender,MetalSimRenderer,Assets,Solver,Collision,Scene,Geometry,Utils}.o)

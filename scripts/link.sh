# Sourced in Bash after setup and mlx.sh.
products="$STEEL_METAL_PATH/Viewer/.build/release"
swiftmlx="$PWD/.build/SwiftMLX"
modules="$swiftmlx/.build/release"
mlxFlags=(-I "$modules/Modules" -I "$swiftmlx/Source/Cmlx/include" -I "$modules/cLogSupport.build"
    -I "$swiftmlx/.build/checkouts/swift-numerics/Sources/_NumericsShims/include")
mlxObjects=("$modules"/*.build/*.o "$modules"/Cmlx.build/mlx-c/mlx/c/*.o -lc++ -L "${MLX_ROOT:-}/lib" -lmlx)
steelObjects=("$products"/{SteelViewer,SteelViewerRender,MetalSimRenderer,Assets,Solver,Collision,Scene,Geometry,Utils}.o)

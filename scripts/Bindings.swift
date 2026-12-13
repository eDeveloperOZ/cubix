// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "Bindings", platforms: [.macOS(.v14)],
    dependencies: [.package(url: "https://github.com/apple/swift-numerics", exact: "1.1.1")],
    targets: [
        .target(name: "Cmlx", path: "Source/Cmlx", sources: ["mlx-c/mlx/c"],
                publicHeadersPath: "include", cxxSettings: [.headerSearchPath("mlx-c"),
                    .unsafeFlags(["-I", Context.environment["MLX_ROOT"]! + "/include"])]),
        .target(name: "cLogSupport", path: "Source/cLogSupport", publicHeadersPath: "include"),
        .target(name: "MLX", dependencies: ["Cmlx", "cLogSupport",
            .product(name: "Numerics", package: "swift-numerics")],
            path: "Source/MLX", exclude: ["GPU+CUDA.swift"])
    ], cxxLanguageStandard: .gnucxx20)

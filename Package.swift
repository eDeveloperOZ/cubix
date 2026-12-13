// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "Cubix", platforms: [.macOS(.v14)],
    products: [
        .library(name: "CubixRuntime", targets: ["CubixRuntime"])
    ],
    targets: [
        .target(name: "CubixRuntime"),
        .executableTarget(name: "RuntimeChecks", dependencies: ["CubixRuntime"], path: "RuntimeChecks"),
    ])

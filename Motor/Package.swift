// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "Motor",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [.library(name: "TripoSG", targets: ["TripoSG"])],
    dependencies: [.package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.1")],
    targets: [
        .target(name: "TripoSG", dependencies: [.product(name: "MLX", package: "mlx-swift")], swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(name: "ProbarMotor", dependencies: ["TripoSG"], swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)

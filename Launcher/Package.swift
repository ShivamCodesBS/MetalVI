// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "GTALauncher",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .executable(name: "GTALauncher", targets: ["GTALauncher"])
    ],
    targets: [
        .executableTarget(
            name: "GTALauncher",
            path: "Sources/GTALauncher",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)

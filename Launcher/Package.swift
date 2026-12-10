// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "CapriLauncher",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .executable(name: "CapriLauncher", targets: ["CapriLauncher"])
    ],
    targets: [
        .executableTarget(
            name: "CapriLauncher",
            path: "Sources/CapriLauncher",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)

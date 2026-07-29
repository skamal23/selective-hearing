// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "selective-hearing-person-mask",
    platforms: [.macOS(.v14)],
    products: [
        .executable(
            name: "selective-hearing-person-mask",
            targets: ["selective-hearing-person-mask"]
        )
    ],
    targets: [
        .executableTarget(
            name: "selective-hearing-person-mask",
            path: "Sources/selective-hearing-person-mask"
        )
    ]
)

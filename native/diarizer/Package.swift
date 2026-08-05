// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SelectiveHearingDiarizer",
    platforms: [.macOS(.v14)],
    dependencies: [
        .package(
            url: "https://github.com/FluidInference/FluidAudio.git",
            revision: "5fc19fcde8aff5970ab18c974b109891479384c2"
        )
    ],
    targets: [
        .executableTarget(
            name: "selective-hearing-diarizer",
            dependencies: [
                .product(name: "FluidAudio", package: "FluidAudio")
            ]
        ),
        .executableTarget(
            name: "selective-hearing-transcriber",
            dependencies: [
                .product(name: "FluidAudio", package: "FluidAudio")
            ]
        )
    ]
)

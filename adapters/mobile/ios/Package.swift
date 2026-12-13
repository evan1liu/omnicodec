// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "OmniMobileRuntime",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "OmniMobileDecoder",
            targets: ["OmniMobileDecoder"]
        ),
    ],
    targets: [
        .target(
            name: "OmniMobileDecoder",
            path: "Sources/OmniMobileDecoder"
        ),
    ]
)

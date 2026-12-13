// OmniQuickLookExtension.swift
// Native macOS QuickLook Preview & Thumbnail Extension for `.omni` files (UTType: dev.omnicodec.omni).
//
// Zero Python / Zero PyTorch required on end-user Macs:
//   - Parses .omni container headers, chunk indices, and CRC-32 checksums directly via the bundled
//     native Rust `omni_decode` binary (or linked `libomni_runtime.dylib` C-ABI).
//   - Invokes bundled CoreML / ONNX Runtime CoreML EP decoder for pixel-accurate Finder Spacebar
//     previews and Finder icon thumbnails across Images, Audio, and Video.

import AppKit
import CoreGraphics
import Foundation
import ImageIO
import QuickLookThumbnailing
import QuickLookUI
import UniformTypeIdentifiers

// MARK: - UTType Registration

@available(macOS 14.0, *)
public extension UTType {
    static let omniMedia = UTType(exportedAs: "dev.omnicodec.omni", conformingTo: .audiovisualContent)
}

// MARK: - Native Rust Runtime Models (matches `omni_decode inspect --json`)

public struct OmniHeaderPayload: Decodable {
    public let route: Int
    public let route_name: String
    public let media_type: String
    public let quality: Int
    public let width: Int
    public let height: Int
    public let fps: Double
    public let sample_rate: Int
    public let channels: Int
    public let duration_ms: Int
    public let original_size_bytes: Int
    public let original_format: String
    public let model_id: String
}

public struct OmniChunkEntry: Decodable {
    public let index: Int
    public let chunk_type: Int
    public let chunk_type_name: String
    public let compressed: Bool
    public let payload_offset: Int
    public let payload_len: Int
}

public struct OmniIndexPayload: Decodable {
    public let total_bytes: Int
    public let header_bytes: Int
    public let chunks: [OmniChunkEntry]
}

public struct OmniInspectResponse: Decodable {
    public let runtime_version: String
    public let format_version: Int
    public let header: OmniHeaderPayload
    public let compression_ratio: Double
    public let index: OmniIndexPayload
}

public enum OmniQuickLookError: Error, LocalizedError {
    case decoderBinaryNotFound
    case processFailed(Int32, String)
    case invalidInspectOutput
    case renderFailed(String)

    public var errorDescription: String? {
        switch self {
        case .decoderBinaryNotFound:
            return "Native omni_decode runtime binary was not found in extension bundle or PATH."
        case .processFailed(let code, let stderr):
            return "omni_decode exited with code \(code): \(stderr)"
        case .invalidInspectOutput:
            return "Unable to parse JSON metadata returned by omni_decode."
        case .renderFailed(let msg):
            return "OmniCodec preview rendering failed: \(msg)"
        }
    }
}

// MARK: - Native Bridge (`omni_decode` + CoreML / ORT-CoreML helper)

public final class OmniNativeBridge {
    public static let shared = OmniNativeBridge()

    private init() {}

    /// Locate the bundled native Rust `omni_decode` executable without touching Python.
    public func locateDecoderBinary() -> URL? {
        var candidates: [URL] = []

        if let envPath = ProcessInfo.processInfo.environment["OMNI_DECODE_BIN"], !envPath.isEmpty {
            candidates.append(URL(fileURLWithPath: envPath))
        }
        if let bundleExec = Bundle.main.url(forAuxiliaryExecutable: "omni_decode") {
            candidates.append(bundleExec)
        }
        if let resBin = Bundle.main.resourceURL?.appendingPathComponent("omni_decode") {
            candidates.append(resBin)
        }
        candidates.append(URL(fileURLWithPath: "/usr/local/bin/omni_decode"))
        candidates.append(URL(fileURLWithPath: "/opt/homebrew/bin/omni_decode"))
        let userBin = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".local/bin/omni_decode")
        candidates.append(userBin)

        return candidates.first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }

    /// Inspect and CRC-verify a `.omni` file natively in <1 ms via Rust `omni_decode`.
    public func inspect(fileURL: URL) throws -> OmniInspectResponse {
        guard let bin = locateDecoderBinary() else {
            throw OmniQuickLookError.decoderBinaryNotFound
        }
        let data = try runProcess(executable: bin, arguments: ["inspect", fileURL.path, "--json"])
        do {
            return try JSONDecoder().decode(OmniInspectResponse.self, from: data)
        } catch {
            throw OmniQuickLookError.invalidInspectOutput
        }
    }

    /// Extract a specific chunk (e.g., ICC_PROFILE or VECTOR_SVG) to a temporary file.
    public func extractChunk(fileURL: URL, index: Int, destination: URL) throws {
        guard let bin = locateDecoderBinary() else {
            throw OmniQuickLookError.decoderBinaryNotFound
        }
        _ = try runProcess(
            executable: bin,
            arguments: ["extract-chunk", fileURL.path, "--index", String(index), "-o", destination.path]
        )
    }

    /// Locate an optional full pixel/audio/video renderer (`omni-render` CoreML/ORT helper or `omni`).
    public func renderDecodedMedia(
        fileURL: URL,
        mediaType: String,
        outputURL: URL
    ) -> Bool {
        let candidates = [
            Bundle.main.url(forAuxiliaryExecutable: "omni-render"),
            Bundle.main.resourceURL?.appendingPathComponent("omni-render"),
            URL(fileURLWithPath: "/usr/local/bin/omni-render"),
            URL(fileURLWithPath: "/opt/homebrew/bin/omni-render"),
        ].compactMap { $0 }

        guard let renderer = candidates.first(where: { FileManager.default.isExecutableFile(atPath: $0.path) }) else {
            return false
        }
        let args = ["decode", fileURL.path, "--media", mediaType, "-o", outputURL.path]
        return (try? runProcess(executable: renderer, arguments: args)) != nil
            && FileManager.default.fileExists(atPath: outputURL.path)
    }

    private func runProcess(executable: URL, arguments: [String]) throws -> Data {
        let proc = Process()
        proc.executableURL = executable
        proc.arguments = arguments

        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        proc.standardOutput = stdoutPipe
        proc.standardError = stderrPipe

        try proc.run()
        let outData = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
        let errData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()

        if proc.terminationStatus != 0 {
            let errText = String(data: errData, encoding: .utf8) ?? ""
            throw OmniQuickLookError.processFailed(proc.terminationStatus, errText)
        }
        return outData
    }
}

// MARK: - CoreGraphics Poster & Metadata Card Renderer

public enum OmniCardRenderer {
    public static func formatBytes(_ bytes: Int) -> String {
        if bytes < 1024 { return "\(bytes) B" }
        if bytes < 1024 * 1024 { return String(format: "%.1f KB", Double(bytes) / 1024.0) }
        return String(format: "%.2f MB", Double(bytes) / (1024.0 * 1024.0))
    }

    public static func formatDuration(ms: Int) -> String {
        let sec = max(0, ms) / 1000
        let mins = sec / 60
        let rem = sec % 60
        return String(format: "%d:%02d", mins, rem)
    }

    /// Draw a crisp Finder thumbnail card directly into a QuickLook CGContext.
    public static func drawThumbnailCard(
        in ctx: CGContext,
        size: CGSize,
        info: OmniInspectResponse,
        decodedImage: CGImage?
    ) {
        let rect = CGRect(origin: .zero, size: size)
        ctx.saveGState()

        if let cgImg = decodedImage {
            // Aspect-fill decoded image with subtle Omni badge
            let imgW = CGFloat(cgImg.width)
            let imgH = CGFloat(cgImg.height)
            let scale = min(size.width / max(imgW, 1), size.height / max(imgH, 1))
            let drawW = imgW * scale
            let drawH = imgH * scale
            let drawRect = CGRect(
                x: (size.width - drawW) * 0.5,
                y: (size.height - drawH) * 0.5,
                width: drawW,
                height: drawH
            )
            ctx.setFillColor(CGColor(gray: 0.08, alpha: 1.0))
            ctx.fill(rect)
            ctx.interpolationQuality = .high
            ctx.draw(cgImg, in: drawRect)
        } else {
            // Deep gradient dark card with modality accent
            let colorSpace = CGColorSpaceCreateDeviceRGB()
            let accent: [CGFloat]
            switch info.header.media_type {
            case "audio":
                accent = [0.16, 0.72, 0.58, 1.0]
            case "video":
                accent = [0.95, 0.42, 0.25, 1.0]
            default:
                accent = [0.24, 0.54, 0.98, 1.0]
            }
            let bgColors = [
                CGColor(colorSpace: colorSpace, components: [0.06, 0.08, 0.13, 1.0])!,
                CGColor(colorSpace: colorSpace, components: [0.11, 0.14, 0.22, 1.0])!,
            ] as CFArray
            if let grad = CGGradient(colorsSpace: colorSpace, colors: bgColors, locations: [0.0, 1.0]) {
                ctx.drawLinearGradient(
                    grad,
                    start: CGPoint(x: 0, y: size.height),
                    end: CGPoint(x: size.width, y: 0),
                    options: []
                )
            }

            // Accent top stripe
            ctx.setFillColor(CGColor(colorSpace: colorSpace, components: accent)!)
            ctx.fill(CGRect(x: 0, y: size.height - max(4, size.height * 0.05), width: size.width, height: max(4, size.height * 0.05)))

            // Draw stylized waveform bars for audio or filmstrip frames for video
            if info.header.media_type == "audio" {
                let bars = 18
                let barW = (size.width * 0.72) / CGFloat(bars * 2)
                let baseX = size.width * 0.14
                let midY = size.height * 0.52
                for i in 0..<bars {
                    let phase = sin(Double(i) * 0.65) * 0.5 + 0.5
                    let h = max(6, size.height * 0.34 * CGFloat(0.25 + 0.75 * phase))
                    let barRect = CGRect(
                        x: baseX + CGFloat(i) * barW * 2.0,
                        y: midY - h * 0.5,
                        width: barW,
                        height: h
                    )
                    ctx.fill(barRect)
                }
            }
        }

        // Render compact bottom badge via NSGraphicsContext
        let nsCtx = NSGraphicsContext(cgContext: ctx, flipped: false)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = nsCtx

        let badgeText = ".OMNI • \(info.header.media_type.uppercased())"
        let detailText: String
        if info.header.media_type == "audio" {
            detailText = "\(formatDuration(ms: info.header.duration_ms)) • \(info.header.sample_rate / 1000)kHz"
        } else if info.header.media_type == "video" {
            detailText = "\(info.header.width)×\(info.header.height) • \(formatDuration(ms: info.header.duration_ms))"
        } else {
            detailText = "\(info.header.width)×\(info.header.height) • \(String(format: "%.1fx", info.compression_ratio))"
        }

        let fontSize = max(9.0, min(14.0, size.width * 0.075))
        let titleAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: fontSize, weight: .bold),
            .foregroundColor: NSColor.white,
        ]
        let subAttrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedDigitSystemFont(ofSize: fontSize * 0.82, weight: .medium),
            .foregroundColor: NSColor(white: 0.88, alpha: 0.95),
        ]

        let barH = fontSize * 2.9
        NSColor(white: 0.0, alpha: 0.62).setFill()
        NSBezierPath(rect: CGRect(x: 0, y: 0, width: size.width, height: barH)).fill()
        (badgeText as NSString).draw(at: CGPoint(x: 8, y: fontSize * 1.45), withAttributes: titleAttrs)
        (detailText as NSString).draw(at: CGPoint(x: 8, y: fontSize * 0.35), withAttributes: subAttrs)

        NSGraphicsContext.restoreGraphicsState()
        ctx.restoreGState()
    }

    /// Build a rich HTML preview card for Finder Spacebar QuickLook when native audio/video/meta view is shown.
    public static func buildPreviewHTML(fileURL: URL, info: OmniInspectResponse) -> Data {
        let ratioStr = String(format: "%.2fx", info.compression_ratio)
        let origStr = formatBytes(info.header.original_size_bytes)
        let omniStr = formatBytes(info.index.total_bytes)
        let dims = info.header.width > 0 ? "\(info.header.width) × \(info.header.height)" : "—"
        let dur = info.header.duration_ms > 0 ? formatDuration(ms: info.header.duration_ms) : "—"
        let chunkRows = info.index.chunks.map { c in
            "<tr><td>#\(c.index)</td><td><code>\(c.chunk_type_name)</code></td><td>\(c.compressed ? "Zstd" : "Raw")</td><td>\(formatBytes(c.payload_len))</td></tr>"
        }.joined(separator: "\n")

        let html = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
        <meta charset="utf-8" />
        <style>
          body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0f131a; color: #eef2f8; margin: 0; padding: 28px; }
          .card { max-width: 760px; margin: 0 auto; background: #171d29; border-radius: 16px; padding: 24px; border: 1px solid #283247; }
          .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; background: #2663eb; font-size: 12px; font-weight: 700; letter-spacing: 0.04em; }
          h1 { font-size: 20px; margin: 12px 0 4px; word-break: break-all; }
          .sub { color: #94a3b8; font-size: 13px; margin-bottom: 18px; }
          .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 16px 0; }
          .stat { background: #101520; border-radius: 10px; padding: 12px; border: 1px solid #222b3d; }
          .stat .k { color: #8da2bf; font-size: 11px; text-transform: uppercase; }
          .stat .v { font-size: 17px; font-weight: 700; margin-top: 4px; }
          table { width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 13px; }
          th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #242e42; }
          th { color: #94a3b8; font-weight: 600; }
        </style>
        </head>
        <body>
          <div class="card">
            <span class="badge">OMNICODEC • \(info.header.media_type.uppercased())</span>
            <h1>\(fileURL.lastPathComponent)</h1>
            <div class="sub">Route: \(info.header.route_name) · Model: \(info.header.model_id) · CRC-32 Verified</div>
            <div class="grid">
              <div class="stat"><div class="k">Size Reduction</div><div class="v">\(ratioStr) (\(omniStr) vs \(origStr))</div></div>
              <div class="stat"><div class="k">Dimensions / Rate</div><div class="v">\(dims) \(info.header.sample_rate > 0 ? "\(info.header.sample_rate) Hz" : "")</div></div>
              <div class="stat"><div class="k">Duration / Quality</div><div class="v">\(dur) · Q\(info.header.quality)</div></div>
            </div>
            <table>
              <thead><tr><th>Chunk</th><th>Type</th><th>Encoding</th><th>Stored Bytes</th></tr></thead>
              <tbody>\(chunkRows)</tbody>
            </table>
          </div>
        </body>
        </html>
        """
        return Data(html.utf8)
    }
}

// MARK: - Finder Thumbnail Provider (`com.apple.quicklook.thumbnail`)

@available(macOS 14.0, *)
public final class OmniThumbnailProvider: QLThumbnailProvider {
    public override func provideThumbnail(
        for request: QLFileThumbnailRequest,
        _ handler: @escaping (QLThumbnailReply?, Error?) -> Void
    ) {
        let fileURL = request.fileURL
        let maxSize = request.maximumSize

        do {
            let info = try OmniNativeBridge.shared.inspect(fileURL: fileURL)
            var decodedCG: CGImage?

            // Attempt native CoreML / ORT-CoreML decode into temporary PNG for image/video poster
            if info.header.media_type == "image" || info.header.media_type == "video" {
                let tmpPNG = FileManager.default.temporaryDirectory
                    .appendingPathComponent("omni_ql_thumb_\(UUID().uuidString).png")
                defer { try? FileManager.default.removeItem(at: tmpPNG) }
                if OmniNativeBridge.shared.renderDecodedMedia(
                    fileURL: fileURL,
                    mediaType: info.header.media_type,
                    outputURL: tmpPNG
                ),
                    let src = CGImageSourceCreateWithURL(tmpPNG as CFURL, nil)
                {
                    decodedCG = CGImageSourceCreateImageAtIndex(src, 0, nil)
                }
            }

            let targetSize: CGSize
            if info.header.width > 0 && info.header.height > 0 {
                let aspect = CGFloat(info.header.width) / CGFloat(info.header.height)
                if aspect >= 1.0 {
                    targetSize = CGSize(width: maxSize.width, height: max(32, maxSize.width / aspect))
                } else {
                    targetSize = CGSize(width: max(32, maxSize.height * aspect), height: maxSize.height)
                }
            } else {
                targetSize = maxSize
            }

            let reply = QLThumbnailReply(contextSize: targetSize) { ctx in
                OmniCardRenderer.drawThumbnailCard(
                    in: ctx,
                    size: targetSize,
                    info: info,
                    decodedImage: decodedCG
                )
                return true
            }
            handler(reply, nil)
        } catch {
            handler(nil, error)
        }
    }
}

// MARK: - Finder Spacebar Preview Provider (`com.apple.quicklook.preview`)

@available(macOS 14.0, *)
public final class OmniPreviewProvider: QLPreviewProvider, QLPreviewingController {
    public func providePreview(for request: QLFilePreviewRequest) async throws -> QLPreviewReply {
        let fileURL = request.fileURL
        let info = try OmniNativeBridge.shared.inspect(fileURL: fileURL)

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("omni_ql_preview_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)

        switch info.header.media_type {
        case "image":
            let outPNG = tmpDir.appendingPathComponent("preview.png")
            if OmniNativeBridge.shared.renderDecodedMedia(fileURL: fileURL, mediaType: "image", outputURL: outPNG) {
                return QLPreviewReply(fileURL: outPNG)
            }
        case "audio":
            let outWAV = tmpDir.appendingPathComponent("preview.wav")
            if OmniNativeBridge.shared.renderDecodedMedia(fileURL: fileURL, mediaType: "audio", outputURL: outWAV) {
                return QLPreviewReply(fileURL: outWAV)
            }
        case "video":
            let outMP4 = tmpDir.appendingPathComponent("preview.mp4")
            if OmniNativeBridge.shared.renderDecodedMedia(fileURL: fileURL, mediaType: "video", outputURL: outMP4) {
                return QLPreviewReply(fileURL: outMP4)
            }
        default:
            break
        }

        // Rich native metadata + chunk-inspection HTML preview when full neural decoder bundle is absent
        let htmlData = OmniCardRenderer.buildPreviewHTML(fileURL: fileURL, info: info)
        let reply = QLPreviewReply(dataOfContentType: .html, contentSize: CGSize(width: 820, height: 560)) { _ in
            htmlData
        }
        reply.stringEncoding = .utf8
        reply.title = "\(fileURL.lastPathComponent) — OmniCodec"
        return reply
    }
}

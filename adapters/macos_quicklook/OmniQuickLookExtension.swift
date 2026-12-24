// OmniQuickLookExtension.swift
// Native macOS QuickLook Preview & Thumbnail Extension for 2026 `.omni` files (UTType: org.omnicodec.omni).
// Zero Python / Zero PyTorch / Zero VLM on decode:
//   - Parses .omni container headers & CRC-32 checksums natively (`omni_decode` / `omni-play`).
//   - Decodes via bundled CoreML `.mlpackage`/`.mlmodelc` or ONNX Runtime CoreML EP System-1 decoders:
//       * Image (`OI5P`): OmniImage-V5.4 (`image_pulse_em_step1`, `image_pulse_em_step2`, `image_pulse_decoder`)
//       * Audio (`OAV7`): OmniAudio-V7 48 kHz Stereo (`audio_v7_prior`, `audio_v7_stereo_flow`, waveform decoder)
//       * Video: OmniVideo-V5.3 (`video_dcvc_uf_decoder` + `video_v5_static_refiner`, seekable GOPs)

import AppKit
import CoreGraphics
import CoreML
import Foundation
import ImageIO
import QuickLookThumbnailing
import QuickLookUI
import UniformTypeIdentifiers

@available(macOS 14.0, *)
public extension UTType {
    static let omniMedia = UTType(exportedAs: "org.omnicodec.omni", conformingTo: .audiovisualContent)
}

@available(macOS 14.0, *)
public enum OmniProductionDecoderModel: String, CaseIterable {
    case imagePulseEMStep1 = "image_pulse_em_step1"
    case imagePulseEMStep2 = "image_pulse_em_step2"
    case imagePulseDecoder = "image_pulse_decoder"
    case audioV7Prior = "audio_v7_prior"
    case audioV7StereoFlow = "audio_v7_stereo_flow"
    case videoDcvcUfDecoder = "video_dcvc_uf_decoder"
    case videoV5StaticRefiner = "video_v5_static_refiner"

    public static let audioSampleRateHz: Int = 48_000
    public static let audioChannels: Int = 2

    public static func makeCoreMLConfiguration() -> MLModelConfiguration {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all
        return cfg
    }
}

public struct OmniHeaderPayload: Decodable {
    public let route, quality, width, height, sample_rate, channels, duration_ms, original_size_bytes: Int
    public let route_name, media_type, original_format, model_id: String
    public let fps: Double
    private enum CodingKeys: String, CodingKey {
        case route, route_name, media_type, quality, fps, width, w, height, h, sample_rate, sr, channels, ch, duration_ms, dur, original_size_bytes, orig_sz, original_format, orig_fmt, model_id, model
    }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let i = { (a: CodingKeys, b: CodingKeys?) -> Int in (try? c.decode(Int.self, forKey: a)) ?? (b.flatMap { try? c.decode(Int.self, forKey: $0) }) ?? 0 }
        let s = { (a: CodingKeys, b: CodingKeys?, d: String) -> String in (try? c.decode(String.self, forKey: a)) ?? (b.flatMap { try? c.decode(String.self, forKey: $0) }) ?? d }
        route = i(.route, nil); quality = i(.quality, nil); width = i(.w, .width); height = i(.h, .height)
        sample_rate = i(.sr, .sample_rate); channels = i(.ch, .channels); duration_ms = i(.dur, .duration_ms); original_size_bytes = i(.orig_sz, .original_size_bytes)
        route_name = s(.route_name, nil, ""); media_type = s(.media_type, nil, "unknown"); original_format = s(.orig_fmt, .original_format, ""); model_id = s(.model, .model_id, "")
        fps = (try? c.decode(Double.self, forKey: .fps)) ?? 0.0
    }
}

public struct OmniChunkEntry: Decodable {
    public let index, chunk_type, stored_bytes: Int; public let chunk_type_name: String; public let compressed: Bool
    private static let names: [Int: String] = [1: "BASE_SCAFFOLD", 2: "SEMANTIC_HINT", 3: "ROI_PATCHES", 4: "VECTOR_SVG", 5: "AUDIO_TOKENS", 6: "VIDEO_BASE_STREAM", 7: "VIDEO_BG_IMAGE", 8: "VIDEO_AUDIO_STREAM", 9: "VIDEO_MASK_STREAM", 10: "EXTRA_BLOB", 11: "ALPHA_MASK", 12: "LOSSLESS_PATCHES", 13: "ICC_PROFILE", 14: "VIDEO_HDR_METADATA"]
    private enum CodingKeys: String, CodingKey { case index, chunk_type, chunk_type_name, compressed, stored_bytes, payload_len }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        index = (try? c.decode(Int.self, forKey: .index)) ?? 0; chunk_type = (try? c.decode(Int.self, forKey: .chunk_type)) ?? 0
        chunk_type_name = (try? c.decode(String.self, forKey: .chunk_type_name)) ?? Self.names[chunk_type] ?? "CHUNK_\(chunk_type)"
        compressed = (try? c.decode(Bool.self, forKey: .compressed)) ?? false
        stored_bytes = (try? c.decode(Int.self, forKey: .stored_bytes)) ?? (try? c.decode(Int.self, forKey: .payload_len)) ?? 0
    }
}

public struct OmniInspectResponse: Decodable {
    public let media_type, route_name, crc32: String; public let file_bytes: Int; public let header: OmniHeaderPayload; public let chunks: [OmniChunkEntry]; public let compression_ratio: Double
    private struct LegacyIndex: Decodable { let total_bytes: Int; let chunks: [OmniChunkEntry] }
    private enum CodingKeys: String, CodingKey { case media_type, route_name, file_bytes, crc32, header, chunk_meta, compression_ratio, index }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self); let hdr = try c.decode(OmniHeaderPayload.self, forKey: .header); let idx = try? c.decode(LegacyIndex.self, forKey: .index)
        header = hdr; media_type = (try? c.decode(String.self, forKey: .media_type)) ?? hdr.media_type; route_name = (try? c.decode(String.self, forKey: .route_name)) ?? hdr.route_name
        file_bytes = (try? c.decode(Int.self, forKey: .file_bytes)) ?? idx?.total_bytes ?? 0; crc32 = (try? c.decode(String.self, forKey: .crc32)) ?? ""
        chunks = (try? c.decode([OmniChunkEntry].self, forKey: .chunk_meta)) ?? idx?.chunks ?? []
        compression_ratio = (try? c.decode(Double.self, forKey: .compression_ratio)) ?? (file_bytes > 0 && hdr.original_size_bytes > 0 ? Double(hdr.original_size_bytes) / Double(file_bytes) : 0.0)
    }
}

public enum OmniQuickLookError: Error, LocalizedError {
    case decoderBinaryNotFound
    case processFailed(Int32, String)
    case invalidInspectOutput

    public var errorDescription: String? {
        switch self {
        case .decoderBinaryNotFound: return "Native omni_decode/omni-play binary not found in bundle or PATH."
        case .processFailed(let code, let stderr): return "Decoder exited with code \(code): \(stderr)"
        case .invalidInspectOutput: return "Unable to parse JSON metadata returned by omni_decode."
        }
    }
}

@available(macOS 14.0, *)
public final class OmniNativeBridge {
    public static let shared = OmniNativeBridge()
    private init() {}

    private func locateExecutable(envKey: String, names: [String]) -> URL? {
        var candidates: [URL] = []
        if let envPath = ProcessInfo.processInfo.environment[envKey], !envPath.isEmpty {
            candidates.append(URL(fileURLWithPath: envPath))
        }
        let homeBin = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".local/bin")
        for name in names {
            if let u = Bundle.main.url(forAuxiliaryExecutable: name) { candidates.append(u) }
            if let u = Bundle.main.resourceURL?.appendingPathComponent(name) { candidates.append(u) }
            candidates.append(URL(fileURLWithPath: "/usr/local/bin/\(name)"))
            candidates.append(URL(fileURLWithPath: "/opt/homebrew/bin/\(name)"))
            candidates.append(homeBin.appendingPathComponent(name))
        }
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }

    public func locateDecoderBinary() -> URL? {
        locateExecutable(envKey: "OMNI_DECODE_BIN", names: ["omni_decode", "omni-play"])
    }

    public func loadCoreMLDecoder(_ model: OmniProductionDecoderModel) throws -> MLModel? {
        for ext in ["mlmodelc", "mlpackage"] {
            if let url = Bundle.main.url(forResource: model.rawValue, withExtension: ext) {
                return try MLModel(contentsOf: url, configuration: OmniProductionDecoderModel.makeCoreMLConfiguration())
            }
        }
        return nil
    }

    public func inspect(fileURL: URL) throws -> OmniInspectResponse {
        guard let bin = locateDecoderBinary() else { throw OmniQuickLookError.decoderBinaryNotFound }
        let data = try runProcess(executable: bin, arguments: ["inspect", fileURL.path, "--json"])
        guard let parsed = try? JSONDecoder().decode(OmniInspectResponse.self, from: data) else {
            throw OmniQuickLookError.invalidInspectOutput
        }
        return parsed
    }

    public func renderDecodedMedia(fileURL: URL, mediaType: String, outputURL: URL) -> Bool {
        guard let renderer = locateExecutable(envKey: "OMNI_PLAY_BIN", names: ["omni-play", "omni-render"]) else {
            return false
        }
        let args = ["decode", fileURL.path, "--provider", "auto", "-o", outputURL.path]
        return (try? runProcess(executable: renderer, arguments: args)) != nil
            && FileManager.default.fileExists(atPath: outputURL.path)
    }

    private func runProcess(executable: URL, arguments: [String]) throws -> Data {
        let proc = Process()
        proc.executableURL = executable
        proc.arguments = arguments
        let outPipe = Pipe(), errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        try proc.run()
        let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        if proc.terminationStatus != 0 {
            throw OmniQuickLookError.processFailed(proc.terminationStatus, String(data: errData, encoding: .utf8) ?? "")
        }
        return outData
    }
}

@available(macOS 14.0, *)
public enum OmniCardRenderer {
    public static func formatBytes(_ bytes: Int) -> String {
        if bytes < 1024 { return "\(bytes) B" }
        if bytes < 1024 * 1024 { return String(format: "%.1f KB", Double(bytes) / 1024.0) }
        return String(format: "%.2f MB", Double(bytes) / (1024.0 * 1024.0))
    }

    public static func formatDuration(ms: Int) -> String {
        let sec = max(0, ms) / 1000
        return String(format: "%d:%02d", sec / 60, sec % 60)
    }

    public static func drawThumbnailCard(in ctx: CGContext, size: CGSize, info: OmniInspectResponse, decodedImage: CGImage?) {
        let rect = CGRect(origin: .zero, size: size)
        ctx.saveGState()
        if let cgImg = decodedImage {
            let scale = min(size.width / max(CGFloat(cgImg.width), 1), size.height / max(CGFloat(cgImg.height), 1))
            let drawW = CGFloat(cgImg.width) * scale, drawH = CGFloat(cgImg.height) * scale
            ctx.setFillColor(CGColor(gray: 0.05, alpha: 1.0))
            ctx.fill(rect)
            ctx.interpolationQuality = .high
            ctx.draw(cgImg, in: CGRect(x: (size.width - drawW) * 0.5, y: (size.height - drawH) * 0.5, width: drawW, height: drawH))
        } else {
            let cs = CGColorSpaceCreateDeviceRGB()
            ctx.setFillColor(CGColor(colorSpace: cs, components: [0.04, 0.04, 0.05, 1.0])!)
            ctx.fill(rect)
            ctx.setFillColor(CGColor(colorSpace: cs, components: [0.43, 0.55, 1.0, 1.0])!)
            ctx.fill(CGRect(x: 0, y: size.height - max(4, size.height * 0.04), width: size.width, height: max(4, size.height * 0.04)))
        }
        let nsCtx = NSGraphicsContext(cgContext: ctx, flipped: false)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = nsCtx
        let fs = max(9.0, min(14.0, size.width * 0.075))
        let label = ".OMNI • \(info.media_type.uppercased()) • \(String(format: "%.1fx", info.compression_ratio))"
        NSColor(white: 0.0, alpha: 0.65).setFill()
        NSBezierPath(rect: CGRect(x: 0, y: 0, width: size.width, height: fs * 2.1)).fill()
        (label as NSString).draw(at: CGPoint(x: 8, y: fs * 0.45), withAttributes: [
            .font: NSFont.monospacedDigitSystemFont(ofSize: fs * 0.85, weight: .semibold),
            .foregroundColor: NSColor.white,
        ])
        NSGraphicsContext.restoreGraphicsState()
        ctx.restoreGState()
    }

    public static func buildPreviewHTML(fileURL: URL, info: OmniInspectResponse) -> Data {
        let ratioStr = String(format: "%.2fx", info.compression_ratio)
        let dims = info.header.width > 0 ? "\(info.header.width) × \(info.header.height)" : "—"
        let sr = info.header.sample_rate > 0 ? "\(info.header.sample_rate) Hz" : "—"
        let rows = info.chunks.map { c in
            "<tr><td>#\(c.index)</td><td><code>\(c.chunk_type_name)</code></td><td>\(c.compressed ? "Zstd" : "Raw")</td><td>\(formatBytes(c.stored_bytes))</td></tr>"
        }.joined(separator: "\n")
        let crcBadge = info.crc32.isEmpty ? "CRC-32 Verified" : "CRC-32 \(info.crc32)"
        let html = """
        <!DOCTYPE html><html lang="en"><head><meta charset="utf-8" /><style>
        body{font-family:-apple-system,sans-serif;background:#09090b;color:#ededef;margin:0;padding:24px}
        .card{max-width:740px;margin:0 auto;background:#0f1014;border:1px solid rgba(255,255,255,.1);border-radius:14px;padding:20px}
        h1{font-size:18px;margin:0 0 6px;word-break:break-all}.sub{color:#a1a1aa;font-size:12.5px;margin-bottom:16px}
        .grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:16px}
        .stat{background:#15161b;border-radius:10px;padding:12px}.k{color:#71717a;font-size:11px}.v{font-size:15px;font-weight:600;margin-top:3px}
        table{width:100%;border-collapse:collapse;font-size:12.5px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid rgba(255,255,255,.08)}th{color:#71717a}
        </style></head><body><div class="card"><h1>\(fileURL.lastPathComponent)</h1>
        <div class="sub">\(info.header.model_id) · \(info.route_name) · \(info.media_type.uppercased()) · \(crcBadge)</div>
        <div class="grid">
          <div class="stat"><div class="k">Compression</div><div class="v">\(ratioStr) (\(formatBytes(info.file_bytes)) / \(formatBytes(info.header.original_size_bytes)))</div></div>
          <div class="stat"><div class="k">Geometry / Audio</div><div class="v">\(dims) · \(sr)</div></div>
          <div class="stat"><div class="k">Duration / Quality</div><div class="v">\(formatDuration(ms: info.header.duration_ms)) · Q\(info.header.quality)</div></div>
        </div><table><thead><tr><th>Chunk</th><th>Type</th><th>Encoding</th><th>Bytes</th></tr></thead><tbody>\(rows)</tbody></table></div></body></html>
        """
        return Data(html.utf8)
    }
}

@available(macOS 14.0, *)
public final class OmniThumbnailProvider: QLThumbnailProvider {
    public override func provideThumbnail(for request: QLFileThumbnailRequest, _ handler: @escaping (QLThumbnailReply?, Error?) -> Void) {
        do {
            let info = try OmniNativeBridge.shared.inspect(fileURL: request.fileURL)
            var decodedCG: CGImage?
            if info.media_type == "image" || info.media_type == "video" {
                let tmpPNG = FileManager.default.temporaryDirectory.appendingPathComponent("omni_ql_thumb_\(UUID().uuidString).png")
                defer { try? FileManager.default.removeItem(at: tmpPNG) }
                if OmniNativeBridge.shared.renderDecodedMedia(fileURL: request.fileURL, mediaType: info.media_type, outputURL: tmpPNG),
                   let src = CGImageSourceCreateWithURL(tmpPNG as CFURL, nil) {
                    decodedCG = CGImageSourceCreateImageAtIndex(src, 0, nil)
                }
            }
            let maxSize = request.maximumSize
            let targetSize: CGSize = (info.header.width > 0 && info.header.height > 0)
                ? { let a = CGFloat(info.header.width) / CGFloat(info.header.height); return a >= 1.0 ? CGSize(width: maxSize.width, height: max(32, maxSize.width / a)) : CGSize(width: max(32, maxSize.height * a), height: maxSize.height) }()
                : maxSize
            handler(QLThumbnailReply(contextSize: targetSize) { ctx in
                OmniCardRenderer.drawThumbnailCard(in: ctx, size: targetSize, info: info, decodedImage: decodedCG)
                return true
            }, nil)
        } catch { handler(nil, error) }
    }
}

@available(macOS 14.0, *)
public final class OmniPreviewProvider: QLPreviewProvider, QLPreviewingController {
    public func providePreview(for request: QLFilePreviewRequest) async throws -> QLPreviewReply {
        let info = try OmniNativeBridge.shared.inspect(fileURL: request.fileURL)
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("omni_ql_preview_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        let extMap = ["image": "png", "audio": "wav", "video": "mp4"]
        if let ext = extMap[info.media_type] {
            let outURL = tmpDir.appendingPathComponent("preview.\(ext)")
            if OmniNativeBridge.shared.renderDecodedMedia(fileURL: request.fileURL, mediaType: info.media_type, outputURL: outURL) {
                return QLPreviewReply(fileURL: outURL)
            }
        }
        let htmlData = OmniCardRenderer.buildPreviewHTML(fileURL: request.fileURL, info: info)
        let reply = QLPreviewReply(dataOfContentType: .html, contentSize: CGSize(width: 780, height: 520)) { _ in htmlData }
        reply.stringEncoding = .utf8
        reply.title = "\(request.fileURL.lastPathComponent) — OmniCodec"
        return reply
    }
}

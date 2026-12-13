// OmniMobileDecoder.swift
// Production iOS / iPadOS / macOS Swift Package wrapping Pure 2026 V4 OmniCodec (.omni) System-1
// decoders via CoreML / Metal (ANE + GPU, ZERO VLM on decode!):
//   - Image (`OMV4`): Microsoft CVPR 2026 `DCVC-UF-Intra` (`image_base_decoder`) + `image_res8_decoder` + `image_res8_prior`
//   - Audio (`OA4\x01`): April 2026 `MOSS-Audio-Tokenizer-v2` (48 kHz Native Stereo, 12.5 Hz, 32-layer RLFQ,
//                        80 ms streaming via `AVAudioEngine` + `audio_v4_predictor`)
//   - Video: Microsoft CVPR 2026 `DCVC-UF HT-L` (120.54M, `video_dcvc_uf_decoder`) + ~2s GOP streaming seek
//            rendered via `AVSampleBufferDisplayLayer` (`CVPixelBuffer` / `CMSampleBuffer`)

import AVFoundation
import CoreGraphics
import CoreMedia
import CoreML
import CoreVideo
import CryptoKit
import Foundation

// MARK: - Pure 2026 V4 Constants & Decoder Model Specs

public enum OmniMobileV4Spec {
    public static let containerMagic: [UInt8] = [0x4F, 0x4D, 0x4E, 0x49] // "OMNI"
    public static let imageV4Magic: [UInt8] = [0x4F, 0x4D, 0x56, 0x34]   // "OMV4"
    public static let audioV4Magic: [UInt8] = [0x4F, 0x41, 0x34, 0x01]   // "OA4\x01"
    public static let formatVersion: UInt8 = 1
    public static let audioSampleRate: Double = 48_000.0
    public static let audioChannels: AVAudioChannelCount = 2
    public static let audioDownsample: Int = 3_840                       // 48000 / 3840 = 12.5 Hz
    public static let audioFrameMs: UInt64 = 80
    public static let videoV2ZeroDriftFlag: UInt8 = 0x80
    public static let videoHtlFrameDelay: Int = 8
}

public enum OmniMobileV4Model: String, CaseIterable, Sendable {
    case imageBaseDecoder = "image_base_decoder"       // DCVC-UF-Intra (y_hat_16, q_dec -> rgb_16)
    case imageRes8Decoder = "image_res8_decoder"       // Sparse 8x Detail Residual (y8_hat -> delta_rgb)
    case imageRes8Prior = "image_res8_prior"           // Sparse 8x Detail Residual prior
    case audioV4Predictor = "audio_v4_predictor"       // OmniAudioPredictorV4 (MOSS-v2 48 kHz Stereo)
    case videoDcvcUfDecoder = "video_dcvc_uf_decoder"  // DCVC-UF HT-L 8-frame chunk decoder
}

public enum OmniMobileDecoderError: Error, LocalizedError {
    case invalidContainer(String)
    case crcMismatch(actual: UInt32, expected: UInt32)
    case invalidStreamHeader(String)
    case modelNotFound(String)
    case sha256Mismatch(model: String, expected: String, actual: String)
    case inferenceFailed(String)
    case audioEngineError(String)
    case videoBufferError(String)

    public var errorDescription: String? {
        switch self {
        case .invalidContainer(let msg): return "Invalid .omni container: \(msg)"
        case .crcMismatch(let a, let e): return String(format: "CRC-32 mismatch (0x%08x != 0x%08x)", a, e)
        case .invalidStreamHeader(let msg): return "Invalid OmniCodec V4 header: \(msg)"
        case .modelNotFound(let name): return "CoreML model not found: \(name)"
        case .sha256Mismatch(let m, let e, let a): return "SHA-256 mismatch for \(m): expected \(e), got \(a)"
        case .inferenceFailed(let msg): return "CoreML V4 inference failed: \(msg)"
        case .audioEngineError(let msg): return "AVAudioEngine 48 kHz stereo error: \(msg)"
        case .videoBufferError(let msg): return "AVSampleBufferDisplayLayer video error: \(msg)"
        }
    }
}

// MARK: - Bit-Exact Binary Header Parsers & IEEE CRC-32

public struct OmniImageV4Header: Sendable, Equatable {
    public let formatV4: UInt8
    public let origH: UInt16
    public let origW: UInt16
    public let paddedH: Int
    public let paddedW: Int
    public let qp: UInt8
    public let flags: UInt8
    public let hasRes8: Bool
    public let uniformGain: Bool
    public let gainBytes: UInt32
    public let zBytes: UInt32
    public let yBytes: UInt32
    public let res8Bytes: UInt32
}

public struct OmniAudioV4Window: Sendable, Equatable {
    public let subIndex: Int
    public let startFrame: UInt64
    public let frameCount: UInt32
    public let startMs: UInt64
    public let endMs: UInt64
    public let byteOffset: Int
    public let byteLength: Int
}

public struct OmniAudioV4StreamHeader: Sendable, Equatable {
    public let nCodebooks: UInt8
    public let codedWithPredictor: Bool
    public let windowFrames: UInt16
    public let totalFrames12_5Hz: UInt32
    public let headroomScale: Float
    public let origSamples48k: UInt32
    public let durationMs: UInt64
    public let windows: [OmniAudioV4Window]
}

public struct OmniVideoV4ChunkHeader: Sendable, Equatable {
    public let origH: UInt16
    public let origW: UInt16
    public let qp: UInt8
    public let isV2ZeroDrift: Bool
    public let zBytes: UInt32
    public let yBytes: UInt32
}

public enum OmniBinaryParser {
    private static let crc32Table: [UInt32] = {
        (0..<256).map { i -> UInt32 in
            var c = UInt32(i)
            for _ in 0..<8 {
                c = (c & 1) != 0 ? (0xEDB8_8320 ^ (c >> 1)) : (c >> 1)
            }
            return c
        }
    }()

    public static func crc32(_ data: Data, count: Int) -> UInt32 {
        var c: UInt32 = 0xFFFF_FFFF
        data.withUnsafeBytes { raw in
            guard let ptr = raw.bindMemory(to: UInt8.self).baseAddress else { return }
            for i in 0..<count {
                c = crc32Table[Int((c ^ UInt32(ptr[i])) & 0xFF)] ^ (c >> 8)
            }
        }
        return c ^ 0xFFFF_FFFF
    }

    private static func readU16BE(_ data: Data, at offset: Int) -> UInt16 {
        (UInt16(data[offset]) << 8) | UInt16(data[offset + 1])
    }

    private static func readU32BE(_ data: Data, at offset: Int) -> UInt32 {
        (UInt32(data[offset]) << 24)
            | (UInt32(data[offset + 1]) << 16)
            | (UInt32(data[offset + 2]) << 8)
            | UInt32(data[offset + 3])
    }

    /// Validate `.omni` magic bytes, version, and trailing IEEE CRC-32 checksum.
    public static func verifyContainerEnvelope(_ data: Data) throws -> (version: UInt8, routeId: UInt8, headerLen: UInt32) {
        guard data.count >= 17 else {
            throw OmniMobileDecoderError.invalidContainer("Container shorter than 17 bytes")
        }
        guard Array(data.prefix(4)) == OmniMobileV4Spec.containerMagic else {
            throw OmniMobileDecoderError.invalidContainer("Missing OMNI magic bytes")
        }
        let payloadEnd = data.count - 4
        let expectedCrc = readU32BE(data, at: payloadEnd)
        let actualCrc = crc32(data, count: payloadEnd)
        guard actualCrc == expectedCrc else {
            throw OmniMobileDecoderError.crcMismatch(actual: actualCrc, expected: expectedCrc)
        }
        let version = data[4]
        guard version == OmniMobileV4Spec.formatVersion else {
            throw OmniMobileDecoderError.invalidContainer("Unsupported format version \(version)")
        }
        let routeId = data[6]
        let headerLen = readU32BE(data, at: 7)
        return (version, routeId, headerLen)
    }

    /// Parse OmniImage-V4 (`OMV4`) 27-byte bitstream header (`>4sBHHBBIIII`).
    public static func parseImageV4Header(_ blob: Data) throws -> OmniImageV4Header {
        guard blob.count >= 27, Array(blob.prefix(4)) == OmniMobileV4Spec.imageV4Magic else {
            throw OmniMobileDecoderError.invalidStreamHeader("Missing OMV4 magic or truncated header")
        }
        let formatV4 = blob[4]
        guard formatV4 == 1 else {
            throw OmniMobileDecoderError.invalidStreamHeader("Unsupported OMV4 format version \(formatV4)")
        }
        let origH = readU16BE(blob, at: 5)
        let origW = readU16BE(blob, at: 7)
        let qp = blob[9]
        let flags = blob[10]
        let gainBytes = readU32BE(blob, at: 11)
        let zBytes = readU32BE(blob, at: 15)
        let yBytes = readU32BE(blob, at: 19)
        let res8Bytes = readU32BE(blob, at: 23)
        let totalExpected = 27 + Int(gainBytes) + Int(zBytes) + Int(yBytes) + Int(res8Bytes)
        guard totalExpected <= blob.count else {
            throw OmniMobileDecoderError.invalidStreamHeader("OMV4 payload lengths exceed buffer bounds")
        }
        return OmniImageV4Header(
            formatV4: formatV4,
            origH: origH,
            origW: origW,
            paddedH: ((Int(origH) + 63) / 64) * 64,
            paddedW: ((Int(origW) + 63) / 64) * 64,
            qp: qp,
            flags: flags,
            hasRes8: (flags & 0x01) != 0,
            uniformGain: (flags & 0x02) != 0,
            gainBytes: gainBytes,
            zBytes: zBytes,
            yBytes: yBytes,
            res8Bytes: res8Bytes
        )
    }

    /// Parse OmniAudio-V4 (`OA4\x01`) 20-byte header (`>4sBBHIfI`) and index seekable 12.5 Hz stereo windows.
    public static func parseAudioV4Header(_ blob: Data) throws -> OmniAudioV4StreamHeader {
        guard blob.count >= 20, Array(blob.prefix(4)) == OmniMobileV4Spec.audioV4Magic else {
            throw OmniMobileDecoderError.invalidStreamHeader("Missing OA4\\x01 magic or truncated header")
        }
        let nq = blob[4]
        let codedFlag = blob[5]
        let rawWin = readU16BE(blob, at: 6)
        let winFrames: UInt16 = rawWin == 0 ? 128 : rawWin
        let totalFrames = readU32BE(blob, at: 8)
        let scaleBits = readU32BE(blob, at: 12)
        let scale = Float(bitPattern: scaleBits)
        let origSamples = readU32BE(blob, at: 16)
        let durationMs = (UInt64(origSamples) * 1000 + 24_000) / 48_000

        var windows: [OmniAudioV4Window] = []
        let wf = UInt64(winFrames)
        if codedFlag == 1 {
            guard blob.count >= 22 else {
                throw OmniMobileDecoderError.invalidStreamHeader("Truncated OA4 rANS chunk table")
            }
            let nChunks = Int(readU16BE(blob, at: 20))
            var off = 22
            for ci in 0..<nChunks {
                guard off + 4 <= blob.count else {
                    throw OmniMobileDecoderError.invalidStreamHeader("Truncated OA4 rANS chunk length")
                }
                let clen = Int(readU32BE(blob, at: off))
                off += 4
                guard off + clen <= blob.count else {
                    throw OmniMobileDecoderError.invalidStreamHeader("OA4 rANS chunk payload exceeds bounds")
                }
                let startFrame = UInt64(ci) * wf
                let remain = UInt64(totalFrames) > startFrame ? UInt64(totalFrames) - startFrame : 0
                let tw = UInt32(min(wf, remain))
                windows.append(OmniAudioV4Window(
                    subIndex: ci,
                    startFrame: startFrame,
                    frameCount: tw,
                    startMs: startFrame * OmniMobileV4Spec.audioFrameMs,
                    endMs: (startFrame + UInt64(tw)) * OmniMobileV4Spec.audioFrameMs,
                    byteOffset: off,
                    byteLength: clen
                ))
                off += clen
            }
        } else {
            let nWin = totalFrames == 0 ? 0 : Int((UInt64(totalFrames) + wf - 1) / wf)
            for wi in 0..<nWin {
                let startFrame = UInt64(wi) * wf
                let remain = UInt64(totalFrames) > startFrame ? UInt64(totalFrames) - startFrame : 0
                let tw = UInt32(min(wf, remain))
                windows.append(OmniAudioV4Window(
                    subIndex: wi,
                    startFrame: startFrame,
                    frameCount: tw,
                    startMs: startFrame * OmniMobileV4Spec.audioFrameMs,
                    endMs: (startFrame + UInt64(tw)) * OmniMobileV4Spec.audioFrameMs,
                    byteOffset: 20,
                    byteLength: max(0, blob.count - 20)
                ))
            }
        }

        return OmniAudioV4StreamHeader(
            nCodebooks: nq,
            codedWithPredictor: codedFlag == 1,
            windowFrames: winFrames,
            totalFrames12_5Hz: totalFrames,
            headroomScale: scale,
            origSamples48k: origSamples,
            durationMs: durationMs,
            windows: windows
        )
    }

    /// Parse 13-byte header (`>HHBII`) of an OmniVideo-V4 DCVC-UF HT-L v2 zero-drift 8-frame chunk.
    public static func parseVideoV4ChunkHeader(_ blob: Data) throws -> OmniVideoV4ChunkHeader {
        guard blob.count >= 13 else {
            throw OmniMobileDecoderError.invalidStreamHeader("Video chunk shorter than 13 bytes")
        }
        let origH = readU16BE(blob, at: 0)
        let origW = readU16BE(blob, at: 2)
        let qpFlag = blob[4]
        let zBytes = readU32BE(blob, at: 5)
        let yBytes = readU32BE(blob, at: 9)
        guard 13 + Int(zBytes) + Int(yBytes) <= blob.count else {
            throw OmniMobileDecoderError.invalidStreamHeader("Video chunk lengths exceed buffer bounds")
        }
        return OmniVideoV4ChunkHeader(
            origH: origH,
            origW: origW,
            qp: qpFlag & 0x7F,
            isV2ZeroDrift: (qpFlag & OmniMobileV4Spec.videoV2ZeroDriftFlag) != 0,
            zBytes: zBytes,
            yBytes: yBytes
        )
    }
}

// MARK: - Streaming 48 kHz Stereo AVAudioEngine Player (MOSS-Audio-Tokenizer-v2, 80 ms frames)

@available(iOS 17.0, macOS 14.0, *)
public final class OmniStereoAudioEnginePlayer {
    private let engine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    public let stereoFormat: AVAudioFormat

    public init() throws {
        guard let fmt = AVAudioFormat(
            standardFormatWithSampleRate: OmniMobileV4Spec.audioSampleRate,
            channels: OmniMobileV4Spec.audioChannels
        ) else {
            throw OmniMobileDecoderError.audioEngineError("Failed creating 48 kHz 2-channel stereo AVAudioFormat")
        }
        self.stereoFormat = fmt
        engine.attach(playerNode)
        engine.connect(playerNode, to: engine.mainMixerNode, format: stereoFormat)
    }

    public func start() throws {
        if !engine.isRunning {
            try engine.start()
        }
        if !playerNode.isPlaying {
            playerNode.play()
        }
    }

    /// Schedule one decoded 48 kHz stereo PCM buffer (e.g., 80 ms = 3,840 frames per MOSS-v2 step).
    public func enqueueStereoPCM(left: [Float], right: [Float]) throws {
        let frameCount = min(left.count, right.count)
        guard frameCount > 0 else { return }
        guard let pcmBuf = AVAudioPCMBuffer(
            pcmFormat: stereoFormat,
            frameCapacity: AVAudioFrameCount(frameCount)
        ), let channelData = pcmBuf.floatChannelData else {
            throw OmniMobileDecoderError.audioEngineError("Failed allocating stereo AVAudioPCMBuffer")
        }
        pcmBuf.frameLength = AVAudioFrameCount(frameCount)
        left.withUnsafeBufferPointer { srcL in
            if let base = srcL.baseAddress {
                channelData[0].update(from: base, count: frameCount)
            }
        }
        right.withUnsafeBufferPointer { srcR in
            if let base = srcR.baseAddress {
                channelData[1].update(from: base, count: frameCount)
            }
        }
        playerNode.scheduleBuffer(pcmBuf, completionHandler: nil)
    }

    /// Flush queued audio immediately when seeking to a new 12.5 Hz OA4 window.
    public func flushAndSeek() {
        playerNode.stop()
        if engine.isRunning {
            playerNode.play()
        }
    }

    public func stop() {
        playerNode.stop()
        engine.stop()
    }
}

// MARK: - 2s GOP Video Presenter (`AVSampleBufferDisplayLayer` + `CVPixelBuffer`)

@available(iOS 17.0, macOS 14.0, *)
public final class OmniVideoGopDisplayPresenter {
    public let displayLayer: AVSampleBufferDisplayLayer

    public init(displayLayer: AVSampleBufferDisplayLayer = AVSampleBufferDisplayLayer()) {
        self.displayLayer = displayLayer
        self.displayLayer.videoGravity = .resizeAspect
    }

    /// Enqueue one decoded DCVC-UF HT-L BGRA frame with exact presentation timestamp (PTS).
    public func enqueueBGRAFrame(
        bgraBytes: Data,
        width: Int,
        height: Int,
        ptsSeconds: Double,
        frameDurationSeconds: Double
    ) throws {
        var pixelBuffer: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
            kCVPixelBufferMetalCompatibilityKey: true,
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pixelBuffer
        )
        guard status == kCVReturnSuccess, let pb = pixelBuffer else {
            throw OmniMobileDecoderError.videoBufferError("CVPixelBufferCreate failed (\(status))")
        }

        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        if let dstBase = CVPixelBufferGetBaseAddress(pb) {
            let dstBytesPerRow = CVPixelBufferGetBytesPerRow(pb)
            let srcBytesPerRow = width * 4
            bgraBytes.withUnsafeBytes { srcRaw in
                guard let srcPtr = srcRaw.baseAddress else { return }
                for y in 0..<height {
                    let dstRow = dstBase.advanced(by: y * dstBytesPerRow)
                    let srcRow = srcPtr.advanced(by: y * srcBytesPerRow)
                    memcpy(dstRow, srcRow, min(dstBytesPerRow, srcBytesPerRow))
                }
            }
        }

        var formatDesc: CMVideoFormatDescription?
        let fdStatus = CMVideoFormatDescriptionCreateForImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: pb,
            formatDescriptionOut: &formatDesc
        )
        guard fdStatus == noErr, let desc = formatDesc else {
            throw OmniMobileDecoderError.videoBufferError("CMVideoFormatDescription creation failed (\(fdStatus))")
        }

        var timing = CMSampleTimingInfo(
            duration: CMTime(seconds: frameDurationSeconds, preferredTimescale: 90_000),
            presentationTimeStamp: CMTime(seconds: ptsSeconds, preferredTimescale: 90_000),
            decodeTimeStamp: .invalid
        )
        var sampleBuf: CMSampleBuffer?
        let sbStatus = CMSampleBufferCreateReadyWithImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: pb,
            formatDescription: desc,
            sampleTiming: &timing,
            sampleBufferOut: &sampleBuf
        )
        guard sbStatus == noErr, let sb = sampleBuf else {
            throw OmniMobileDecoderError.videoBufferError("CMSampleBuffer creation failed (\(sbStatus))")
        }

        displayLayer.sampleBufferRenderer.enqueue(sb)
    }

    /// Flush display queue cleanly when random-seeking across ~2s DCVC-UF HT-L GOP boundaries.
    public func flushForGopSeek() {
        displayLayer.sampleBufferRenderer.flush(removingDisplayedImage: false, completionHandler: nil)
    }
}

// MARK: - Main CoreML / Metal Pure 2026 V4 System-1 Decoder

@available(iOS 17.0, macOS 14.0, *)
public final class OmniMobileDecoder {
    private let modelsDirectory: URL
    private let computeUnits: MLComputeUnits
    private var loadedModels: [OmniMobileV4Model: MLModel] = [:]

    public init(modelsDirectory: URL, computeUnits: MLComputeUnits = .all) {
        self.modelsDirectory = modelsDirectory
        self.computeUnits = computeUnits
    }

    /// Verify SHA-256 digest of a downloaded `.mlpackage` or binary artifact.
    public static func sha256Hex(of data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// Compile (if needed) and load a Pure 2026 V4 System-1 CoreML decoder (ANE + Metal GPU, ZERO VLM).
    public func loadModel(_ model: OmniMobileV4Model) throws -> MLModel {
        if let existing = loadedModels[model] {
            return existing
        }
        let compiledURL = modelsDirectory.appendingPathComponent("\(model.rawValue).mlmodelc")
        let pkgURL = modelsDirectory.appendingPathComponent("\(model.rawValue).mlpackage")
        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits

        let loaded: MLModel
        if FileManager.default.fileExists(atPath: compiledURL.path) {
            loaded = try MLModel(contentsOf: compiledURL, configuration: cfg)
        } else if FileManager.default.fileExists(atPath: pkgURL.path) {
            let compiledTemp = try MLModel.compileModel(at: pkgURL)
            loaded = try MLModel(contentsOf: compiledTemp, configuration: cfg)
        } else {
            throw OmniMobileDecoderError.modelNotFound(model.rawValue)
        }
        loadedModels[model] = loaded
        return loaded
    }

    /// Decode OmniImage-V4 (`DCVC-UF-Intra` `image_base_decoder` + optional `image_res8_decoder`) on ANE/Metal.
    public func decodeImageBase(
        yHat16: MLMultiArray,
        qDec: MLMultiArray,
        y8Hat: MLMultiArray? = nil
    ) throws -> (rgb16: MLMultiArray, deltaRgb: MLMultiArray?) {
        let baseModel = try loadModel(.imageBaseDecoder)
        let baseInput = try MLDictionaryFeatureProvider(dictionary: [
            "y_hat_16": MLFeatureValue(multiArray: yHat16),
            "q_dec": MLFeatureValue(multiArray: qDec),
        ])
        let baseOut = try baseModel.prediction(from: baseInput)
        guard let rgb16 = baseOut.featureValue(for: "rgb_16")?.multiArrayValue else {
            throw OmniMobileDecoderError.inferenceFailed("Missing rgb_16 output from image_base_decoder")
        }

        var deltaRgb: MLMultiArray?
        if let y8 = y8Hat {
            let resModel = try loadModel(.imageRes8Decoder)
            let resInput = try MLDictionaryFeatureProvider(dictionary: [
                "y8_hat": MLFeatureValue(multiArray: y8),
            ])
            let resOut = try resModel.prediction(from: resInput)
            deltaRgb = resOut.featureValue(for: "delta_rgb")?.multiArrayValue
        }
        return (rgb16, deltaRgb)
    }

    /// Predict causal token logits for OmniAudio-V4 (`MOSS-Audio-Tokenizer-v2` 48 kHz Stereo) via `audio_v4_predictor`.
    public func predictAudioV4Logits(audioCodes: MLMultiArray) throws -> MLMultiArray {
        let model = try loadModel(.audioV4Predictor)
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "audio_codes": MLFeatureValue(multiArray: audioCodes),
        ])
        let out = try model.prediction(from: input)
        guard let logits = out.featureValue(for: "token_logits")?.multiArrayValue else {
            throw OmniMobileDecoderError.inferenceFailed("Missing token_logits output from audio_v4_predictor")
        }
        return logits
    }

    /// Decode an 8-frame Microsoft CVPR 2026 `DCVC-UF HT-L` video chunk on ANE/Metal.
    public func decodeVideoChunk8Frames(
        yHat: MLMultiArray,
        ctx: MLMultiArray,
        qDec: MLMultiArray
    ) throws -> (framesRgb: MLMultiArray, nextFeature: MLMultiArray) {
        let model = try loadModel(.videoDcvcUfDecoder)
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "y_hat": MLFeatureValue(multiArray: yHat),
            "ctx": MLFeatureValue(multiArray: ctx),
            "q_dec": MLFeatureValue(multiArray: qDec),
        ])
        let out = try model.prediction(from: input)
        guard let frames = out.featureValue(for: "frames_rgb")?.multiArrayValue,
              let nextFeat = out.featureValue(for: "next_feature")?.multiArrayValue
        else {
            throw OmniMobileDecoderError.inferenceFailed("Missing outputs from video_dcvc_uf_decoder")
        }
        return (frames, nextFeat)
    }
}

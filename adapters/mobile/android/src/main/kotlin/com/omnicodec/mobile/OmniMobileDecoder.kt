package com.omnicodec.mobile

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.media.MediaCodec
import android.media.MediaFormat
import android.view.Surface
import java.io.Closeable
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.security.MessageDigest
import java.util.zip.CRC32

/**
 * Pure 2026 V4 OmniCodec (.omni) Android Mobile Runtime.
 *
 * ZERO Python, ZERO PyTorch, ZERO VLM on decode:
 *   - Image (`OMV4`): Microsoft CVPR 2026 `DCVC-UF-Intra` (`image_base_decoder`) + `image_res8_decoder` + `image_res8_prior`
 *   - Audio (`OA4\x01`): April 2026 OpenMOSS `MOSS-Audio-Tokenizer-v2` (48 kHz Native Stereo, 12.5 Hz, 32-layer RLFQ,
 *                        80 ms streaming via `AudioTrack` + `audio_v4_predictor`)
 *   - Video: Microsoft CVPR 2026 `DCVC-UF HT-L` (120.54M, `video_dcvc_uf_decoder`) + ~2s GOP seek via `MediaCodec` / `Surface`
 *   - Hardware acceleration: ONNX Runtime NNAPI / QNN (Qualcomm Hexagon NPU) / XNNPACK with automatic CPU fallback.
 */
object OmniAndroidV4Spec {
    val CONTAINER_MAGIC = byteArrayOf(0x4F, 0x4D, 0x4E, 0x49) // "OMNI"
    val IMAGE_V4_MAGIC = byteArrayOf(0x4F, 0x4D, 0x56, 0x34)  // "OMV4"
    val AUDIO_V4_MAGIC = byteArrayOf(0x4F, 0x41, 0x34, 0x01)  // "OA4\x01"
    const val FORMAT_VERSION: Int = 1
    const val AUDIO_SAMPLE_RATE: Int = 48_000
    const val AUDIO_CHANNELS: Int = 2
    const val AUDIO_DOWNSAMPLE: Int = 3_840                    // 48000 / 3840 = 12.5 Hz (80 ms/frame)
    const val AUDIO_FRAME_MS: Long = 80L
    const val VIDEO_V2_ZERO_DRIFT_FLAG: Int = 0x80
    const val VIDEO_HTL_FRAME_DELAY: Int = 8
}

enum class OmniV4Model(val modelName: String) {
    IMAGE_BASE_DECODER("image_base_decoder"),       // DCVC-UF-Intra (y_hat_16, q_dec -> rgb_16)
    IMAGE_RES8_DECODER("image_res8_decoder"),       // Sparse 8x Detail Residual (y8_hat -> delta_rgb)
    IMAGE_RES8_PRIOR("image_res8_prior"),           // Sparse 8x Detail Residual prior
    AUDIO_V4_PREDICTOR("audio_v4_predictor"),       // OmniAudioPredictorV4 (MOSS-v2 48 kHz Stereo)
    VIDEO_DCVC_UF_DECODER("video_dcvc_uf_decoder"), // DCVC-UF HT-L 8-frame chunk decoder
}

enum class OmniAndroidAccelerator {
    QNN,
    NNAPI,
    XNNPACK,
    CPU,
}

data class OmniImageV4Header(
    val formatV4: Int,
    val origH: Int,
    val origW: Int,
    val paddedH: Int,
    val paddedW: Int,
    val qp: Int,
    val flags: Int,
    val hasRes8: Boolean,
    val uniformGain: Boolean,
    val gainBytes: Long,
    val zBytes: Long,
    val yBytes: Long,
    val res8Bytes: Long,
)

data class OmniAudioV4Window(
    val subIndex: Int,
    val startFrame: Long,
    val frameCount: Int,
    val startMs: Long,
    val endMs: Long,
    val byteOffset: Int,
    val byteLength: Int,
)

data class OmniAudioV4Header(
    val nCodebooks: Int,
    val codedWithPredictor: Boolean,
    val windowFrames: Int,
    val totalFrames12_5Hz: Long,
    val headroomScale: Float,
    val origSamples48k: Long,
    val durationMs: Long,
    val windows: List<OmniAudioV4Window>,
)

data class OmniVideoChunkV2Header(
    val origH: Int,
    val origW: Int,
    val qp: Int,
    val isV2ZeroDrift: Boolean,
    val zBytes: Long,
    val yBytes: Long,
)

data class OmniContainerEnvelope(
    val version: Int,
    val routeId: Int,
    val headerLen: Int,
)

object OmniAndroidBinaryParser {
    private fun u16be(b: ByteArray, off: Int): Int =
        ((b[off].toInt() and 0xFF) shl 8) or (b[off + 1].toInt() and 0xFF)

    private fun u32be(b: ByteArray, off: Int): Long =
        ((b[off].toLong() and 0xFFL) shl 24) or
            ((b[off + 1].toLong() and 0xFFL) shl 16) or
            ((b[off + 2].toLong() and 0xFFL) shl 8) or
            (b[off + 3].toLong() and 0xFFL)

    /** Verify `.omni` container magic, version, and trailing IEEE CRC-32 checksum. */
    fun verifyEnvelope(raw: ByteArray): OmniContainerEnvelope {
        require(raw.size >= 17) { "Invalid .omni container: shorter than 17 bytes" }
        for (i in 0..3) {
            require(raw[i] == OmniAndroidV4Spec.CONTAINER_MAGIC[i]) { "Invalid .omni magic bytes" }
        }
        val payloadEnd = raw.size - 4
        val expectedCrc = u32be(raw, payloadEnd)
        val crc = CRC32().apply { update(raw, 0, payloadEnd) }.value
        require(crc == expectedCrc) {
            "Corrupted .omni file: CRC32 mismatch (0x${crc.toString(16)} != 0x${expectedCrc.toString(16)})"
        }
        val version = raw[4].toInt() and 0xFF
        require(version == OmniAndroidV4Spec.FORMAT_VERSION) { "Unsupported .omni version: $version" }
        val routeId = raw[6].toInt() and 0xFF
        val headerLen = u32be(raw, 7).toInt()
        return OmniContainerEnvelope(version = version, routeId = routeId, headerLen = headerLen)
    }

    /** Parse OmniImage-V4 (`OMV4`) 27-byte header (`>4sBHHBBIIII`). */
    fun parseImageV4Header(blob: ByteArray): OmniImageV4Header {
        require(blob.size >= 27) { "OMV4 bitstream shorter than 27 bytes" }
        for (i in 0..3) {
            require(blob[i] == OmniAndroidV4Spec.IMAGE_V4_MAGIC[i]) { "Invalid OMV4 magic" }
        }
        val formatV4 = blob[4].toInt() and 0xFF
        require(formatV4 == 1) { "Unsupported OMV4 format version $formatV4" }
        val origH = u16be(blob, 5)
        val origW = u16be(blob, 7)
        val qp = blob[9].toInt() and 0xFF
        val flags = blob[10].toInt() and 0xFF
        val gainBytes = u32be(blob, 11)
        val zBytes = u32be(blob, 15)
        val yBytes = u32be(blob, 19)
        val res8Bytes = u32be(blob, 23)
        require(27L + gainBytes + zBytes + yBytes + res8Bytes <= blob.size.toLong()) {
            "OMV4 section lengths exceed payload size"
        }
        return OmniImageV4Header(
            formatV4 = formatV4,
            origH = origH,
            origW = origW,
            paddedH = ((origH + 63) / 64) * 64,
            paddedW = ((origW + 63) / 64) * 64,
            qp = qp,
            flags = flags,
            hasRes8 = (flags and 0x01) != 0,
            uniformGain = (flags and 0x02) != 0,
            gainBytes = gainBytes,
            zBytes = zBytes,
            yBytes = yBytes,
            res8Bytes = res8Bytes,
        )
    }

    /** Parse OmniAudio-V4 (`OA4\x01`) 20-byte header (`>4sBBHIfI`) and index seekable 12.5 Hz stereo windows. */
    fun parseAudioV4Header(blob: ByteArray): OmniAudioV4Header {
        require(blob.size >= 20) { "OA4 stream shorter than 20 bytes" }
        for (i in 0..3) {
            require(blob[i] == OmniAndroidV4Spec.AUDIO_V4_MAGIC[i]) { "Invalid OA4\\x01 magic" }
        }
        val nq = blob[4].toInt() and 0xFF
        val codedFlag = blob[5].toInt() and 0xFF
        val rawWin = u16be(blob, 6)
        val winFrames = if (rawWin == 0) 128 else rawWin
        val totalFrames = u32be(blob, 8)
        val scale = ByteBuffer.wrap(blob, 12, 4).order(ByteOrder.BIG_ENDIAN).float
        val origSamples = u32be(blob, 16)
        val durationMs = (origSamples * 1000L + 24_000L) / 48_000L

        val windows = mutableListOf<OmniAudioV4Window>()
        if (codedFlag == 1) {
            require(blob.size >= 22) { "Truncated OA4 rANS chunk count" }
            val nChunks = u16be(blob, 20)
            var off = 22
            for (ci in 0 until nChunks) {
                require(off + 4 <= blob.size) { "Truncated OA4 rANS chunk length" }
                val clen = u32be(blob, off).toInt()
                off += 4
                require(off + clen <= blob.size) { "OA4 rANS chunk exceeds bounds" }
                val startFrame = ci.toLong() * winFrames.toLong()
                val tw = minOf(winFrames.toLong(), maxOf(0L, totalFrames - startFrame)).toInt()
                windows.add(
                    OmniAudioV4Window(
                        subIndex = ci,
                        startFrame = startFrame,
                        frameCount = tw,
                        startMs = startFrame * OmniAndroidV4Spec.AUDIO_FRAME_MS,
                        endMs = (startFrame + tw.toLong()) * OmniAndroidV4Spec.AUDIO_FRAME_MS,
                        byteOffset = off,
                        byteLength = clen,
                    )
                )
                off += clen
            }
        } else {
            val nWin = if (totalFrames == 0L) 0 else ((totalFrames + winFrames - 1) / winFrames).toInt()
            for (wi in 0 until nWin) {
                val startFrame = wi.toLong() * winFrames.toLong()
                val tw = minOf(winFrames.toLong(), maxOf(0L, totalFrames - startFrame)).toInt()
                windows.add(
                    OmniAudioV4Window(
                        subIndex = wi,
                        startFrame = startFrame,
                        frameCount = tw,
                        startMs = startFrame * OmniAndroidV4Spec.AUDIO_FRAME_MS,
                        endMs = (startFrame + tw.toLong()) * OmniAndroidV4Spec.AUDIO_FRAME_MS,
                        byteOffset = 20,
                        byteLength = maxOf(0, blob.size - 20),
                    )
                )
            }
        }

        return OmniAudioV4Header(
            nCodebooks = nq,
            codedWithPredictor = codedFlag == 1,
            windowFrames = winFrames,
            totalFrames12_5Hz = totalFrames,
            headroomScale = scale,
            origSamples48k = origSamples,
            durationMs = durationMs,
            windows = windows,
        )
    }

    /** Parse 13-byte header (`>HHBII`) of an OmniVideo-V4 DCVC-UF HT-L v2 zero-drift chunk. */
    fun parseVideoChunkV2Header(blob: ByteArray): OmniVideoChunkV2Header {
        require(blob.size >= 13) { "DCVC-UF chunk shorter than 13 bytes" }
        val origH = u16be(blob, 0)
        val origW = u16be(blob, 2)
        val qpFlag = blob[4].toInt() and 0xFF
        val zBytes = u32be(blob, 5)
        val yBytes = u32be(blob, 9)
        require(13L + zBytes + yBytes <= blob.size.toLong()) { "Video chunk payload exceeds bounds" }
        return OmniVideoChunkV2Header(
            origH = origH,
            origW = origW,
            qp = qpFlag and 0x7F,
            isV2ZeroDrift = (qpFlag and OmniAndroidV4Spec.VIDEO_V2_ZERO_DRIFT_FLAG) != 0,
            zBytes = zBytes,
            yBytes = yBytes,
        )
    }

    /** Unpack bit-tight 10-bit OmniAudio-V4 (MOSS-v2) codes `(n_q, t_len)` in `[0..1023]`. */
    fun unpackAudioV410BitCodes(payload: ByteArray, nq: Int, tLen: Int): IntArray {
        val n = nq * tLen
        val nGroups = (n + 3) / 4
        require(payload.size >= nGroups * 5) { "OA4 10-bit payload truncated" }
        val out = IntArray(n)
        var dst = 0
        for (g in 0 until nGroups) {
            val o = g * 5
            val packed40 = (payload[o].toLong() and 0xFFL) or
                ((payload[o + 1].toLong() and 0xFFL) shl 8) or
                ((payload[o + 2].toLong() and 0xFFL) shl 16) or
                ((payload[o + 3].toLong() and 0xFFL) shl 24) or
                ((payload[o + 4].toLong() and 0xFFL) shl 32)
            for (k in 0..3) {
                if (dst < n) {
                    out[dst++] = ((packed40 ushr (10 * k)) and 0x3FFL).toInt()
                }
            }
        }
        return out
    }
}

/**
 * Streaming 48 kHz Native Stereo `AudioTrack` sink for OmniAudio-V4 (`MOSS-Audio-Tokenizer-v2`, 80 ms frames).
 */
class OmniStereoAudioTrackPlayer : Closeable {
    private val minBufBytes: Int = AudioTrack.getMinBufferSize(
        OmniAndroidV4Spec.AUDIO_SAMPLE_RATE,
        AudioFormat.CHANNEL_OUT_STEREO,
        AudioFormat.ENCODING_PCM_FLOAT,
    ).coerceAtLeast(OmniAndroidV4Spec.AUDIO_DOWNSAMPLE * OmniAndroidV4Spec.AUDIO_CHANNELS * 4)

    private val track: AudioTrack = AudioTrack.Builder()
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                .build()
        )
        .setAudioFormat(
            AudioFormat.Builder()
                .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                .setSampleRate(OmniAndroidV4Spec.AUDIO_SAMPLE_RATE)
                .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                .build()
        )
        .setBufferSizeInBytes(minBufBytes * 2)
        .setTransferMode(AudioTrack.MODE_STREAM)
        .build()

    fun play() {
        track.play()
    }

    /** Write interleaved stereo Float32 PCM `[L0, R0, L1, R1, ...]` at 48 kHz. */
    fun writeInterleavedStereo(pcmStereo: FloatArray): Int =
        track.write(pcmStereo, 0, pcmStereo.size, AudioTrack.WRITE_BLOCKING)

    fun flushForSeek() {
        track.pause()
        track.flush()
        track.play()
    }

    override fun close() {
        track.stop()
        track.release()
    }
}

/**
 * `MediaCodec` + `Surface` display sink for OmniVideo-V4 (`DCVC-UF HT-L`) ~2s GOP streaming playback.
 */
class OmniVideoSurfaceRenderer(
    private val outputSurface: Surface,
    private val width: Int,
    private val height: Int,
) : Closeable {
    private var codec: MediaCodec? = null

    fun configureHardwarePassthrough(mimeType: String = MediaFormat.MIMETYPE_VIDEO_AVC) {
        val format = MediaFormat.createVideoFormat(mimeType, width, height)
        val mc = MediaCodec.createDecoderByType(mimeType)
        mc.configure(format, outputSurface, null, 0)
        mc.start()
        codec = mc
    }

    fun flushForGopSeek() {
        codec?.flush()
    }

    override fun close() {
        codec?.stop()
        codec?.release()
        codec = null
    }
}

/**
 * Main ONNX Runtime Android Pure 2026 V4 System-1 Decoder (NNAPI / QNN / XNNPACK / CPU, ZERO VLM on decode).
 */
class OmniMobileDecoder(
    private val modelsDir: File,
    private val preferredAccelerators: List<OmniAndroidAccelerator> = listOf(
        OmniAndroidAccelerator.QNN,
        OmniAndroidAccelerator.NNAPI,
        OmniAndroidAccelerator.XNNPACK,
        OmniAndroidAccelerator.CPU,
    ),
) : Closeable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val sessions = mutableMapOf<OmniV4Model, OrtSession>()

    fun sha256Hex(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(1 shl 16)
            while (true) {
                val n = input.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    private fun buildSessionOptions(): OrtSession.SessionOptions {
        val opts = OrtSession.SessionOptions()
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        opts.setIntraOpNumThreads(4)
        for (acc in preferredAccelerators) {
            when (acc) {
                OmniAndroidAccelerator.QNN -> runCatching {
                    opts.addQnn(mapOf("backend_path" to "libQnnHtp.so"))
                }
                OmniAndroidAccelerator.NNAPI -> runCatching {
                    opts.addNnapi()
                }
                OmniAndroidAccelerator.XNNPACK -> runCatching {
                    opts.addXnnpack(mapOf("intra_op_num_threads" to "4"))
                }
                OmniAndroidAccelerator.CPU -> Unit
            }
        }
        return opts
    }

    fun getOrLoadSession(model: OmniV4Model, expectedSha256: String? = null): OrtSession {
        sessions[model]?.let { return it }
        val candidates = listOf(
            File(modelsDir, "${model.modelName}/${model.modelName}.fp16.onnx"),
            File(modelsDir, "${model.modelName}/${model.modelName}.fp32.onnx"),
            File(modelsDir, "${model.modelName}.onnx"),
        )
        val modelFile = candidates.firstOrNull { it.isFile }
            ?: throw IllegalStateException("ONNX V4 decoder missing for ${model.modelName} under ${modelsDir.path}")
        if (expectedSha256 != null) {
            val got = sha256Hex(modelFile)
            require(got.equals(expectedSha256, ignoreCase = true)) {
                "SHA-256 mismatch for ${model.modelName}: expected $expectedSha256, got $got"
            }
        }
        val opts = buildSessionOptions()
        val session = env.createSession(modelFile.absolutePath, opts)
        sessions[model] = session
        return session
    }

    /** Execute `image_base_decoder` (`DCVC-UF-Intra`: `y_hat_16` + `q_dec`) + optional `image_res8_decoder`. */
    fun decodeImageLatents(
        yHat16: FloatArray,
        qDec: FloatArray,
        h16: Int,
        w16: Int,
        y8Hat: FloatArray? = null,
    ): FloatArray {
        val baseSess = getOrLoadSession(OmniV4Model.IMAGE_BASE_DECODER)
        val yTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(yHat16), longArrayOf(1, 256, h16.toLong(), w16.toLong()))
        val qTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(qDec), longArrayOf(1, 384, 1, 1))
        val rgb = yTensor.use { yt ->
            qTensor.use { qt ->
                baseSess.run(mapOf("y_hat_16" to yt, "q_dec" to qt)).use { res ->
                    val outTensor = res[0] as OnnxTensor
                    val buf = outTensor.floatBuffer
                    FloatArray(buf.remaining()).also { buf.get(it) }
                }
            }
        }
        if (y8Hat != null) {
            val resSess = getOrLoadSession(OmniV4Model.IMAGE_RES8_DECODER)
            OnnxTensor.createTensor(env, FloatBuffer.wrap(y8Hat), longArrayOf(1, 32, (h16 * 2).toLong(), (w16 * 2).toLong())).use { y8t ->
                resSess.run(mapOf("y8_hat" to y8t)).use { res ->
                    val deltaBuf = (res[0] as OnnxTensor).floatBuffer
                    val n = minOf(rgb.size, deltaBuf.remaining())
                    for (i in 0 until n) {
                        rgb[i] = (rgb[i] + deltaBuf.get(i)).coerceIn(0f, 1f)
                    }
                }
            }
        }
        return rgb
    }

    /** Execute `audio_v4_predictor` (`OmniAudioPredictorV4` for 48 kHz Stereo `MOSS-Audio-Tokenizer-v2`). */
    fun predictAudioV4Logits(audioCodes: LongArray, numCodebooks: Int, numFrames: Int): FloatArray {
        val sess = getOrLoadSession(OmniV4Model.AUDIO_V4_PREDICTOR)
        return OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(audioCodes),
            longArrayOf(1, numCodebooks.toLong(), numFrames.toLong()),
        ).use { codesTensor ->
            sess.run(mapOf("audio_codes" to codesTensor)).use { res ->
                val outBuf = (res[0] as OnnxTensor).floatBuffer
                FloatArray(outBuf.remaining()).also { outBuf.get(it) }
            }
        }
    }

    /** Execute `video_dcvc_uf_decoder` (`DCVC-UF HT-L`) for an 8-frame video chunk. */
    fun decodeVideoChunk8Frames(
        yHat: FloatArray,
        ctx: FloatArray,
        qDec: FloatArray,
        h16: Int,
        w16: Int,
    ): Pair<FloatArray, FloatArray> {
        val sess = getOrLoadSession(OmniV4Model.VIDEO_DCVC_UF_DECODER)
        val yT = OnnxTensor.createTensor(env, FloatBuffer.wrap(yHat), longArrayOf(1, 256, h16.toLong(), w16.toLong()))
        val ctxT = OnnxTensor.createTensor(env, FloatBuffer.wrap(ctx), longArrayOf(1, 512, (h16 * 2).toLong(), (w16 * 2).toLong()))
        val qT = OnnxTensor.createTensor(env, FloatBuffer.wrap(qDec), longArrayOf(1, 512, 1, 1))
        return yT.use { yt ->
            ctxT.use { ct ->
                qT.use { qt ->
                    sess.run(mapOf("y_hat" to yt, "ctx" to ct, "q_dec" to qt)).use { res ->
                        val framesBuf = (res[0] as OnnxTensor).floatBuffer
                        val featBuf = (res[1] as OnnxTensor).floatBuffer
                        val frames = FloatArray(framesBuf.remaining()).also { framesBuf.get(it) }
                        val feat = FloatArray(featBuf.remaining()).also { featBuf.get(it) }
                        Pair(frames, feat)
                    }
                }
            }
        }
    }

    override fun close() {
        sessions.values.forEach { it.close() }
        sessions.clear()
    }
}

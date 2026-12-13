# OmniCodec V4 Android Mobile Adapter (`adapters/mobile/android/`)

Native Kotlin Android Library module (`com.omnicodec.mobile`) for decoding and playing Pure 2026 V4 `.omni` media on **Android 8.0+ (API 26+)** via **ONNX Runtime Android (QNN / NNAPI / XNNPACK / CPU)** — with **ZERO VLM on decode**.

## Pure 2026 V4 Components
- **Container & Bitstream Parsing**: `OmniAndroidBinaryParser` verifies `.omni` IEEE CRC-32 envelopes and parses `OMV4` (`DCVC-UF-Intra`), `OA4\x01` (`MOSS-Audio-Tokenizer-v2` 48 kHz Stereo, 12.5 Hz, 32-layer RLFQ + 10-bit unpacking), and `DCVC-UF HT-L` v2 zero-drift chunk headers.
- **Hardware-Accelerated System-1 ONNX Decoders**: `OmniMobileDecoder` runs `image_base_decoder`, `image_res8_decoder`, `image_res8_prior`, `audio_v4_predictor`, and `video_dcvc_uf_decoder` across Qualcomm QNN, Android NNAPI, and ARM XNNPACK with SHA-256 verification.
- **48 kHz Stereo Streaming Audio**: `OmniStereoAudioTrackPlayer` streams 80 ms stereo Float32 PCM buffers via `AudioTrack` (`MODE_STREAM`, `48000 Hz`, `CHANNEL_OUT_STEREO`) with instant seek flushing.
- **~2s GOP Video Playback**: `OmniVideoSurfaceRenderer` wires `MediaCodec` + `Surface` display output with instant GOP seek flushes.

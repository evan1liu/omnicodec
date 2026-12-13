# OmniCodec V4 iOS / iPadOS Mobile Adapter (`adapters/mobile/ios/`)

Native Swift Package (`OmniMobileRuntime`) for decoding and playing Pure 2026 V4 `.omni` media on **iOS 17+ / iPadOS 17+** (and macOS 14+) using **CoreML (Apple Neural Engine + Metal GPU)** — with **ZERO VLM on decode**.

## Pure 2026 V4 Components
- **Container & Bitstream Parsing**: Pure-Swift `OmniBinaryParser` with IEEE CRC-32 verification, `OMV4` (`DCVC-UF-Intra`), `OA4\x01` (`MOSS-Audio-Tokenizer-v2` 48 kHz Stereo, 12.5 Hz, 32-layer RLFQ), and `DCVC-UF HT-L` v2 zero-drift chunk headers.
- **CoreML / Metal System-1 Decoders**: `OmniMobileDecoder` wraps `image_base_decoder`, `image_res8_decoder`, `image_res8_prior`, `audio_v4_predictor`, and `video_dcvc_uf_decoder` using `MLComputeUnits.all` (ANE + Metal).
- **48 kHz Stereo Streaming Audio**: `OmniStereoAudioEnginePlayer` streams 80 ms (3,840-sample) stereo PCM frames through `AVAudioEngine` with instant window seeking.
- **~2s GOP Video Playback**: `OmniVideoGopDisplayPresenter` renders decoded `DCVC-UF HT-L` frames via `CVPixelBuffer` + `CMSampleBuffer` onto `AVSampleBufferDisplayLayer` with zero-glitch GOP seek flushes.

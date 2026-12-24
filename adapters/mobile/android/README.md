# OmniCodec v1.0 Android Mobile Adapter (`adapters/mobile/android/`)

Native Kotlin Android Library module (`com.omnicodec.mobile`) skeleton targeting **Android 8.0+ (API 26+)** via **ONNX Runtime Android (QNN / NNAPI / XNNPACK / CPU)** and the `omni-runtime-v3.2.0` exported decoder bundle — with **ZERO VLM on decode**.

## v1.0 Architecture (`omni-runtime-v3.2.0`)
- **Container & Bitstream Formats**: `.omni` v1 container (`application/vnd.omnicodec.omni`) with IEEE CRC-32 verification and bounded Zstd/MessagePack headers across `OI5P` (OmniImage-V5.5 `PULSE-L` + 64-Bank MetaPrior rANS), `OAV7` (OmniAudio-V7 Descript `DAC-44k` + 8-pass `BiHierAudioPriorV7` `PG01` rANS + 48 kHz Stereo Rectified Flow), and `OVY5` (OmniVideo-V5.4 `DCVC-UF HT-L` + `PGV5` rANS).
- **Hardware-Accelerated System-1 ONNX Decoders (`omni-runtime-v3.2.0`)**: `image_pulse_em_step1`, `image_pulse_em_step2`, `image_pulse_decoder`, `audio_v7_prior`, `audio_v7_dac_decoder`, `audio_v7_stereo_flow`, `video_dcvc_uf_decoder` (plus `video_dcvc_uf_mem_*` / `video_dcvc_uf_prior_v5_*` and opt-in `video_v5_static_refiner`) across Qualcomm QNN, Android NNAPI, and ARM XNNPACK with SHA-256 verification.
- **48 kHz Stereo Audio Output**: `OmniStereoAudioTrackPlayer` streams decoded 48 kHz stereo Float32 PCM buffers via `AudioTrack` (`MODE_STREAM`, `48000 Hz`, `CHANNEL_OUT_STEREO`) with instant seek flushing.
- **~2s GOP Video Playback**: `OmniVideoSurfaceRenderer` wires `MediaCodec` + `Surface` display output for `DCVC-UF HT-L` (`OVY5`) GOP playback with instant seek flushes.

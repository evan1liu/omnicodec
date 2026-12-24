# OmniCodec v1.0 iOS / iPadOS Mobile Adapter (`adapters/mobile/ios/`)

Native Swift Package (`OmniMobileRuntime`) skeleton targeting **iOS 17+ / iPadOS 17+** (and macOS 14+) using **CoreML (Apple Neural Engine + Metal GPU)** and the `omni-runtime-v3.2.0` exported decoder bundle — with **ZERO VLM on decode**.

## v1.0 Architecture (`omni-runtime-v3.2.0`)
- **Container & Bitstream Formats**: `.omni` v1 container (`application/vnd.omnicodec.omni`, UTI `org.omnicodec.omni`) with IEEE CRC-32 verification and bounded Zstd/MessagePack headers across `OI5P` (OmniImage-V5.5 `PULSE-L` + 64-Bank MetaPrior rANS), `OAV7` (OmniAudio-V7 Descript `DAC-44k` + 8-pass `BiHierAudioPriorV7` `PG01` rANS + 48 kHz Stereo Rectified Flow), and `OVY5` (OmniVideo-V5.4 `DCVC-UF HT-L` + `PGV5` rANS).
- **CoreML / Metal System-1 Decoders (`omni-runtime-v3.2.0`)**: `image_pulse_em_step1`, `image_pulse_em_step2`, `image_pulse_decoder`, `audio_v7_prior`, `audio_v7_dac_decoder`, `audio_v7_stereo_flow`, `video_dcvc_uf_decoder` (plus `video_dcvc_uf_mem_*` / `video_dcvc_uf_prior_v5_*` and opt-in `video_v5_static_refiner`) using `MLComputeUnits.all` (ANE + Metal).
- **48 kHz Stereo Audio Output**: `OmniStereoAudioEnginePlayer` schedules decoded 48 kHz stereo PCM buffers through `AVAudioEngine` with seek flushing.
- **~2s GOP Video Playback**: `OmniVideoGopDisplayPresenter` renders decoded `DCVC-UF HT-L` (`OVY5`) frames via `CVPixelBuffer` + `CMSampleBuffer` onto `AVSampleBufferDisplayLayer` with zero-glitch GOP seek flushes.

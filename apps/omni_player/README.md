# OmniPlayer Desktop App (macOS & Windows)

Lightweight native Tauri v2 desktop media player for `.omni` **Images**, **48 kHz Stereo Audio**, and **Video (+ embedded soundtrack)**.

## Key Features
- **Native `.omni` File Association:** Double-click `.omni` files in macOS Finder (`org.omnicodec.omni` UTI) or Windows Explorer (NSIS + MSI installers).
- **100% Offline Local Decoding:** Bundles the verified `web_player/` zero-drift rANS decoders and local `onnxruntime-web` (WebGPU + WASM SIMD) runtime. ONNX weights download once from Hugging Face into the OS cache directory (`~/Library/Caches/org.omnicodec.player/exported_decoders` on macOS, `%LOCALAPPDATA%\org.omnicodec.player\exported_decoders` on Windows) — or load directly from a user-selected local folder (`OMNI_MODELS_DIR`).
- **3-Modality Native Controls:**
  - Images: Fit / 100% / 2× / 4× zoom, click-drag pan, ICC/EXIF/chunk metadata inspector, native PNG export.
  - Audio: Interactive 48 kHz stereo waveform scrubber, play/pause, native WAV export.
  - Video: Synced audio playback, frame-accurate scrubber (`-1f` / `+1f`), frame PNG export.

## Build Locally
```bash
cd apps/omni_player
npm install
npm run sync
npx tauri build
```
Built artifacts appear under `src-tauri/target/release/bundle/`.

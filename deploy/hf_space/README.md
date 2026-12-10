---
title: OmniCodec Studio (.omni)
emoji: ⚡
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
license: mit
---

# OmniCodec (`.omni`) — Auto-Routing Neural Media Codec

Drop any **Photo, Portrait, Screenshot, Anime/Illustration, Logo, Audio clip, or Video** to compress with OmniCodec’s Mixture-of-Experts neural architecture:

- **Natural Photos (`OmniCodec-N2`):** Pure end-to-end latent-space 1-step diffusion (`OneDC + DiffO`) + bit-exact Rust `rANS`
- **Retina Screenshots / UI (`OmniMRC-JB2`):** 3-layer background + vector lines + 2-bit antialiased JBIG2 glyph dictionary (**45×–100×**)
- **Logos / Icons (`IMAGE_VECTOR`):** Scalable SVG bezier curves + Zstd (**100×–1000×**)
- **Anime / Digital Art (`IMAGE_ILLUSTRATION`):** Edge-preserving 4:4:4 chroma codec
- **Human Speech (`AUDIO_SPEECH`):** Kyutai Mimi 12.5 Hz + **`OmniAudioPrior`** (causal Transformer future-predictor + bit-exact Rust rANS)
- **Music & Animal/Nature SFX (`AUDIO_MUSIC` / `AUDIO_AMBIENT_SFX`):** Descript Audio Codec (`DAC 44.1 kHz`) + automatic mixed-track scene switching
- **Video (`VIDEO_TALKING_HEAD` / `VIDEO_SCREEN` / `VIDEO_STATIC_CAM` / `VIDEO_GENERAL`):** Static-BG neural lock, crisp VFR screen coding, and shot-aware compression

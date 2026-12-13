---
title: OmniCodec Studio (.omni)
emoji: ✨
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.49.1
python_version: 3.11
suggested_hardware: zero-a10g
app_file: app.py
pinned: false
license: mit
---

# OmniCodec (`.omni`) — Unified Neural Media Codec

One generalized Dual-System end-to-end neural codec per modality (**Image**, **Audio**, and **Video**), paired with bit-exact cross-platform probability coding (`rANS`) and a post-training encode-time compression knob (**Maximum Compression** / **Balanced** / **Highest Quality**) — zero hand-coded edge-case routers, zero VLM loaded on decode.

- **Images (`OmniImage-V4`):** Microsoft CVPR 2026 `DCVC-UF-Intra` (`42.18M`, ~25 MB 8-bit viewer decoder, ~30 ms encode, zero GAN hallucinations) + encoder-only Dec-2026 `Qwen4-35B-A3B` Vision Tower (446.6M, 0 MB on viewers) + `SpatialImportanceController` + `Sparse8xDetailResidual` + 4-group zero-drift Rust rANS, trained with `ColorVideoVDP` (JPEG AIC2026 #1 JND), `TOPIQ-FR-PIPAL`, and `VisualQuality-R1` / `DeQA-Score`.
- **Audio (`OmniAudio-V4`):** April 2026 OpenMOSS `MOSS-Audio-Tokenizer-v2` (Apache 2.0, **48 kHz native stereo**, 12.5 Hz pure causal Transformer, 80 ms native streaming) + pretrained `OmniAudioPredictorV4` causal audio predictor (Shannon prediction-as-compression -> ~2.0–2.8 kbps studio stereo, 550×–750× smaller than WAV), audited with `Meta Audiobox Aesthetics` (2025) & `Fraunhofer ODAQ`.
- **Video (`OmniVideo-V4`):** Microsoft CVPR 2026 flagship `DCVC-UF HT-L` (`120.54M`, 8-frame joint spatiotemporal chunks, continuous 64-level QP knob) + equal paused-frame training (zero blurry paused frames!) + `Qwen4` 3D Vision + `OmniImage-V4` keyframes + `OmniAudio-V4` 48 kHz stereo soundtracks + zero-drift `v2` Rust rANS, audited with `ColorVideoVDP` & `FineVQ` (CVPR 2025).
- **Weights & Datasets:** [`evan1liu/omnicodec-weights`](https://huggingface.co/evan1liu/omnicodec-weights) · [`evan1liu/omnicodec-datasets`](https://huggingface.co/datasets/evan1liu/omnicodec-datasets) · [GitHub](https://github.com/evan1liu/omnicodec)

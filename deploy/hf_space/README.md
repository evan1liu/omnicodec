---
title: OmniCodec Studio (.omni)
emoji: ✨
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.20.0
python_version: 3.11
suggested_hardware: zero-a10g
app_file: app.py
pinned: false
license: mit
---

# OmniCodec (`.omni`) — Unified Neural Media Codec

One generalized Dual-System end-to-end neural codec per modality (**Image**, **Audio**, and **Video**), paired with bit-exact cross-platform probability coding (`rANS`) and a post-training encode-time compression knob (**Maximum Compression** / **Balanced** / **Highest Quality**) — zero hand-coded edge-case routers, zero VLM loaded on decode.

- **Images (`OmniImage-V3`):** Encoder-only frozen `SigLIP-2 NaFlex` open-world vision guide + spatially-adaptive neural codec (`MS-ILLM` backbone + `SpatialImportanceController` + `Sparse8xDetailResidual` + `11.9M` checkerboard Gaussian prior), trained on pure open-world media with `ColorVideoVDP`, distilled `DeepGazeIIE` human eye-tracking, and `TOPIQ-FR-PIPAL` (1.13M human ratings).
- **Audio (`OmniAudio-V3`):** Full-band 44.1 kHz 18-codebook stereo neural audio codec (`DAC 44.1 kHz`) + `16.5M` 11-stage bi-directional Gated Dilated 1D ConvNet probability model (`int64` fixed-point `65,536` CDF, zero-ULP cross-platform `rANS`), fine-tuned with `CDPAM` human audio JND + `WavLM-Base+`.
- **Video (`OmniVideo-UF`):** Pretrained MIT Microsoft `DCVC-UF (HT-S)` (`81.2M` weights, 8-frame joint spatiotemporal chunks, continuous 64-level QP knob) + `OmniImage-V3` keyframes + `OmniAudio-V3` soundtracks, fine-tuned with 30 fps `ColorVideoVDP` spatiotemporal flicker/blur loss + `SigLIP-2` on everyday video (YouTube, handheld phone, screen recordings, Pexels, Vimeo).
- **Weights & Datasets:** [`evan1liu/omnicodec-weights`](https://huggingface.co/evan1liu/omnicodec-weights) · [`evan1liu/omnicodec-datasets`](https://huggingface.co/datasets/evan1liu/omnicodec-datasets) · [GitHub](https://github.com/evan1liu/omnicodec)

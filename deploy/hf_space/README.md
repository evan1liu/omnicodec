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

- **Images (`OmniImage-V5.4`):** End-to-end unfrozen Microsoft Research Asia `PULSE-L` (`17.74M`, MIT license, `refiner=None`, 64-bank `MetaPrior` + Microsoft `PULSE` C++ `MLCodec_extensions_cpp` integer-CDF rANS, ~15–25 ms decode, 0 MB VLM on viewers), trained on native `>=768px` open-world images with `ColorVideoVDP`, `DeepGazeIII`, `518px` `DINOv2` surprise + local `128×128` ROI perceptual loss + unscaled `DinoDiscriminator`, gated non-circularly on unseen `TOPIQ-FR-PIPAL` + 110 forensic criteria.
- **Audio (`OmniAudio-V7`):** Descript `DAC-44k` (MIT license) + adaptive Mid/Side variable-rate RVQ with Bark psychoacoustic masking + 8-pass bidirectional hierarchical RVQ Transformer (`BiHierAudioPriorV7`, `23.18M`) + vectorized Zero-Drift `constriction` Rust `rANS` with `PG01` phase-guarded exact-integer cross-hardware PMFs + 48 kHz joint-stereo 2-step Rectified Conditional Flow (`OmniStereoFlowV7`, `8.00M`), gated non-circularly on unseen `Meta Audiobox Aesthetics` + 116 forensic criteria (`~5–10 kbps` stereo).
- **Video (`OmniVideo-V5.3`):** End-to-end 2-chunk unfrozen Microsoft Research Asia `DCVC-UF HT-L` (CVPR 2026, `120.54M`, MIT license, 8-frame joint spatiotemporal chunks, continuous 64-level QP knob) + drift-free non-recursive `TemporalStaticLockRefinerV5.2` (`2.80M`) + `OmniImage-V5.4` keyframes + `OmniAudio-V7` 48 kHz stereo soundtracks + Dolby Vision / QuickTime HDR preservation + `constriction` Rust `rANS`, gated non-circularly on unseen `TOPIQ-FR-PIPAL` + 110 forensic criteria.
- **Blind Self-Test (`/eval`):** Click **Blind Test** in the top-right bar to test your own eyes and ears against untouched Originals across unseen public stock photos, 48 kHz stereo audio, and HD video.
- **Weights & Datasets:** [`evan1liu/omnicodec-weights`](https://huggingface.co/evan1liu/omnicodec-weights) · [`evan1liu/omnicodec-eval-public`](https://huggingface.co/datasets/evan1liu/omnicodec-eval-public) · [`evan1liu/omnicodec-datasets`](https://huggingface.co/datasets/evan1liu/omnicodec-datasets) · [GitHub](https://github.com/evan1liu/omnicodec)

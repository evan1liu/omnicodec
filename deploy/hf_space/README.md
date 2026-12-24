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

One generalized end-to-end neural codec per modality (**Image**, **Audio**, and **Video**), paired with bit-exact cross-platform probability coding (`rANS`) and three unified quality presets (**Compact** / **Balanced** / **High Quality**) — zero hand-coded category routers, zero VLM loaded on decode.

- **Images (`OmniImage-V5.5`):** End-to-end unfrozen Microsoft Research Asia `PULSE-L` (`18.55M`, MIT license, `refiner=None`, 64-bank 16-iteration `MetaPrior` + Microsoft `PULSE` C++ `MLCodec_extensions_cpp` integer-CDF `rANS`, 0 MB VLM on viewers), trained on native `>=768px` open-world images with `ColorVideoVDP`, `DeepGazeIII`, `518px` `DINOv2` surprise + local `128×128` ROI perceptual loss + unscaled `DinoDiscriminator`, evaluated at 100% native full resolution on `Kodak24` and `CLIC2021_valid`.
- **Audio (`OmniAudio-V7`):** Descript `DAC-44k` (MIT license, `54.09M` decoder) + adaptive Mid/Side variable-rate RVQ with Bark psychoacoustic masking + 8-pass bidirectional hierarchical RVQ Transformer (`BiHierAudioPriorV7`, `23.18M`) + vectorized Zero-Drift `constriction` Rust `rANS` with `PG01` phase-guarded exact-integer cross-hardware PMFs + 48 kHz joint-stereo 2-step Rectified Conditional Flow (`OmniStereoFlowV7`, `8.00M`; `85.27M` total decoder), evaluated on held-out 48 kHz stereo audio (`~3–11 kbps`).
- **Video (`OmniVideo-V5.4`, `refiner=None` default, shipped `PGV5`/`OVY5` `v5` `rANS`):** End-to-end 3-chunk (`25`-frame) unfrozen Microsoft Research Asia `DCVC-UF HT-L` (CVPR 2026, `120.54M`, MIT license, 8-frame joint spatiotemporal chunks, continuous 64-level QP knob, opt-in `TemporalStaticLockRefinerV5.2` disabled by default) + FP32-pinned `PGV5` (`OVY5` / `v5`) quantized per-element Gaussian `scales_k` `constriction` Rust `rANS` + `OmniImage-V5.5` keyframes + `OmniAudio-V7` 48 kHz stereo soundtracks + Dolby Vision / QuickTime HDR metadata preservation.
- **Blind Self-Test (`/eval`) & Live MUSHRA (`/mushra`):** Test your own eyes and ears against untouched Originals across unseen public stock photos, 48 kHz stereo audio, and HD video.
- **Weights, Datasets & Desktop `OmniPlayer`:** [`evan1liu/omnicodec-weights`](https://huggingface.co/evan1liu/omnicodec-weights) · [`evan1liu/omnicodec-eval-public`](https://huggingface.co/datasets/evan1liu/omnicodec-eval-public) · [`evan1liu/omnicodec-datasets`](https://huggingface.co/datasets/evan1liu/omnicodec-datasets) · [GitHub & Desktop Player Releases](https://github.com/evan1liu/omnicodec)

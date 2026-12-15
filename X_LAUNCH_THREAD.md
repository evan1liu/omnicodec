# OmniCodec (`.omni`) — X Launch Thread Draft

> **Note:** Numeric placeholders marked `[PENDING_FINAL_AUDIT]` will be filled strictly with verified post-training Stage-5 (`2,500+` file zero-shot audit + 2025–2026 human judges + `Qwen4-35B-A3B` critic) measurements before posting.

---

### Tweet 1 — The Hero Drop (Attach `01_hero_omnicodec_showcase.mp4`)

One file format (`.omni`).
One generalized 2026 frontier neural codec per modality (Images, Audio, Video).
Zero hardcoded category splitters. Zero hand-patched edge cases.

Trained & verified end-to-end with 2025–2026 human perception judges: `ColorVideoVDP` (normal + 1:1 zoom), `DeepGazeIIE -> Qwen4` human eye-tracking, `TOPIQ-FR-PIPAL` + `DeQA-Score` / `VisualQuality-R1`, Meta 2025 `Audiobox Aesthetics` + Fraunhofer `ODAQ`, `FineVQ`, and `Qwen4-35B-A3B`.

Open-source & live to try: https://github.com/evan1liu/omnicodec

---

### Tweet 2 — Zero-Shot Generalization, Not Edge-Case Whack-a-Mole (Attach `02_edge_cases_stress_test.mp4`)

Traditional codecs and brittle routers break the second real media gets messy: QR codes, pixel art, optical illusions, Display P3 wide gamut, alpha transparency, night skies, technical blueprints, tiny multilingual text.

Inspired by robotics VLAs (System 2 + System 1):
- **Encode time:** Frozen Dec-2026 `Qwen4-35B-A3B` Vision Tower steers per-block spatial bit allocation over Microsoft CVPR 2026 `DCVC-UF-Intra` + a sparse `8×` detail residual (`0 bytes` when idle).
- **Decode time:** **Zero VLM loaded** (`~25 MB` 8-bit decoder) — fast, deterministic, bit-exact Universal Zero-Drift Rust `rANS` across NVIDIA BF16, x86, and Apple Silicon.

Trained strictly on open-world real media — multilingual scripts, QR codes, blueprints, pixel art, and illusions are tested **zero-shot**.

---

### Tweet 3 — Honest Head-to-Head at Matched Human Quality (Attach `03_head_to_head_vs_all_codecs.mp4`)

No cherry-picked low-bitrate screenshots. Every comparison matches real-world perceptual quality against `JPEG`, `WebP`, `AVIF`, `MP3`, `Opus`, `H.264`, and `H.265` — reporting honest ratios **vs. the original file**:

- **Images (`OmniImage-V4` — Microsoft CVPR 2026 `DCVC-UF-Intra` + `Qwen4` Vision + `Sparse8x`):** `[PENDING_FINAL_AUDIT]`
- **Audio (`OmniAudio-V6.3` — 48 kHz True Stereo Zero-Noise Psychoacoustic Neural MDCT + Intensity Stereo + Encode-Only `Qwen3-Omni` Human Masking + `~2.8 MB` 2D ConvNeXt Viewer Restorer):** `[PENDING_FINAL_AUDIT]`
- **Video (`OmniVideo-V4` — Microsoft CVPR 2026 `DCVC-UF HT-L` 120.5M + Equal Paused-Frame Fix + shared `OmniImage-V4` keyframes & `OmniAudio-V6.3`):** `[PENDING_FINAL_AUDIT]`
- **2,500+ File Zero-Shot Multi-Modal Audit + `Qwen4-35B-A3B` & 2025–2026 Human Judges:** `[PENDING_FINAL_AUDIT]`

---

### Tweet 4 — How It Actually Works (Attach `04_how_omnicodec_works_3b1b.mp4`)

Want to understand *how* an asymmetric Dual-System neural codec + Universal Zero-Drift Rust `rANS` beats 30-year-old hand-crafted transforms without hallucinating pixels?

Full 7-minute visual walkthrough from first principles (3Blue1Brown / Welch Labs style):

---

### Tweet 5 — Try It Yourself / Reproducible Code & Weights

```bash
uv sync --python 3.11
uv run omni compress photo.heic -o photo.omni
uv run omni decompress photo.omni -o restored.png
uv run omni serve --port 8000
```

- GitHub (MIT): https://github.com/evan1liu/omnicodec
- Weights & Audit Report: `v1.0.0` Release
- Live ZeroGPU Studio: https://huggingface.co/spaces/evan1liu/omnicodec-studio
- Weights & Eval Suite: https://huggingface.co/evan1liu/omnicodec-weights

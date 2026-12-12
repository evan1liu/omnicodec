# OmniCodec (`.omni`)

> **One file format. One generalized Dual-System neural codec per modality. Human-indistinguishable compression across Images, Audio, and Video.**

Traditional codecs (`JPEG`, `PNG`, `MP3`, `H.264`) rely on fixed hand-crafted transforms, while brittle category routers and hand-coded edge-case patches break on real-world hybrid media (frosted-glass UI over clouds, dense multilingual typography over architectural CAD, speech over orchestral music).

Following the **Bitter Lesson** and modern robotics VLA (**Dual-System**) architectures, **OmniCodec (`.omni`)** uses **ZERO category splitters and ZERO hand-coded edge-case short-fixes** — just **one generalized neural codec per modality**, trained on **broad open-world real media** with **real human-labeled perceptual models and 2026 frontier VLMs**:

1. **Images (`OmniImage-V3` Dual-System):**
   - **System 2 (Encoder-Only, NEVER loaded on decode):** Frozen pretrained **`SigLIP-2 NaFlex`** (`92.9M` params) produces dense open-world `16×16` semantic features across all languages, objects, diagrams, and scenes zero-shot.
   - **System 1 (Fast Zero-VLM Decoder):** Spatially-adaptive neural `MS-ILLM` backbone + 5-slice checkerboard probability coder (`11.9M` weights) + **`SpatialImportanceController`** (`gain_idx ∈ {0..7}` per `16×16` block) + **`Sparse8xDetailResidual`** (fires only where `8×` sub-pixel precision is needed; 1-byte zero-skip when idle), all coded bit-exact with Rust `rANS`.
   - **Human-Perception Training Judges:** `ColorVideoVDP` (SIGGRAPH 2024 psychophysics at both normal `ppd=60` and 2.5× zoomed-in `ppd=24`), distilled `DeepGazeIIE` real human eye-tracking fixations, `TOPIQ-FR-PIPAL` (1.13M human ratings of neural artifacts), `SigLIP-2` semantic patch minimax, and `Qwen3-VL` worst-crop critic.
   - **Container Metadata Preserved Bit-Exact:** Display P3 / AdobeRGB ICC profiles, straight-alpha RGBA, EXIF orientation.
2. **Audio (`OmniAudio-V3`):**
   - Full-band **44.1 kHz 18-codebook stereo** neural audio codec (Descript DAC backbone jointly fine-tuned end-to-end for variable-bitrate coding) + **11-stage bi-directional Gated Dilated 1D ConvNet hierarchical prior** (`16.5M` weights) with **zero-ULP `int64` fixed-point Rust `rANS`** (identical decoding across CUDA, x86, and Apple Silicon).
   - **Human-Perception Training Judges:** `CDPAM` (real human audio JND), `WavLM-Base+` acoustic semantics, Bark/Fletcher-Munson human-ear weighted Multi-Resolution STFT, and Top-10% worst-window transient minimax.
3. **Video (`OmniVideo-UF`):**
   - **Pretrained MIT-licensed Microsoft `DCVC-UF (HT-S)` (CVPR 2026, `81.2M` params, `~162 MB` fp16)** encoding **8-frame joint spatiotemporal chunks** with native 64-level continuous QP quality control (`-31.6%` BD-rate vs H.266/VVC, `-58.8%` on video conferencing), paired directly with **`OmniImage-V3` keyframes** (zero duplicate intra codec!), BT.709/BT.2020 color preservation, bit-exact Rust `rANS`, and unified **`OmniAudio-V3`** 44.1 kHz soundtracks.
   - **Human-Perception Training Judges & Everyday Corpus:** Fine-tuned end-to-end with `ColorVideoVDP` 30 fps spatiotemporal video JOD (flicker + motion blur) + `SigLIP-2` semantic anchor + Top-5% worst-patch minimax across everyday developed-country video (YouTube/tutorials/gaming, handheld phone/Ego4D, real Chrome/mobile screen recordings, Pexels, Vimeo-90k).

Supports common formats out of the box: `.jpg`, `.jpeg`, `.png`, `.webp`, `.avif`, `.heic`, `.heif`, `.gif`, `.bmp`, `.tiff`, `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`.

---

## Core Architecture

| Modality | System 2 (Encode-Only / Judge) | System 1 Neural Codec (Zero-VLM Decode) | Probability Coder | Container Metadata |
| :--- | :--- | :--- | :--- | :--- |
| **Image** | Frozen `SigLIP-2 NaFlex` (`92.9M`) + `ColorVideoVDP` / `DeepGazeIIE` / `TOPIQ-FR-PIPAL` / `Qwen3-VL` | `OmniImage-V3` (`206.9M`): Spatially-Adaptive MS-ILLM + `SpatialImportanceController` + `Sparse8xDetailResidual` | 5-slice checkerboard Gaussian prior + zero-skipping bit-exact Rust `rANS` | Bit-exact ICC (Display P3 / AdobeRGB), straight RGBA alpha, EXIF |
| **Audio** | `WavLM-Base+` + `CDPAM` Human JND + Bark STFT | `OmniAudio-V3`: Unified E2E 44.1 kHz 18-Codebook Stereo Neural DAC (`76.7M`) | 11-stage bi-directional Gated Dilated 1D ConvNet prior (`16.5M`) + `int64` fixed-point `rANS` | Native stereo / sample rate preservation |
| **Video** | `ColorVideoVDP` Spatiotemporal (`BCFHW`) + `SigLIP-2` | `OmniVideo-UF`: Pretrained MIT Microsoft `DCVC-UF (HT-S)` (`81.2M` 8-frame chunk neural motion codec) + `OmniImage-V3` keyframes | 4-pass checkerboard Gaussian + monotonic hyperprior via bit-exact Rust `rANS` | BT.709 / 10-bit BT.2020 HDR color tags + unified `OmniAudio-V3` 44.1 kHz audio |

---

## Quickstart

```bash
# Install with uv (Python 3.11+)
uv sync --python 3.11

# Compress any image, audio, or video -> .omni
uv run omni compress photo.heic -o photo.omni
uv run omni compress screenshot.png -o screenshot.omni
uv run omni compress song.wav -o song.omni
uv run omni compress clip.mp4 -o clip.omni

# Inspect container metadata & layer-by-layer byte breakdown
uv run omni inspect photo.omni

# Restore back to PNG / WAV / MP4
uv run omni decompress photo.omni -o photo_restored.png

# Launch the Two-Stage Interactive Web Studio
# (Curtain Slider, 2x/4x Loupe, Instant Local Original vs .omni Switcher for Video & Audio)
uv run omni serve --port 8000
```

---

## Reproducible Training & Zero-Shot Verification

All training, H100/G4 availability watching, and zero-shot verification scripts live in `training/` and `benchmarks/`:

- **Automated 0-CU/hr `H100` / `G4` Availability Watcher:** [`training/wait_for_colab_gpu.py`](training/wait_for_colab_gpu.py)
- **Master Multi-Stage Pipeline:** [`training/colab_master_runner.py`](training/colab_master_runner.py)
- **Dual-System Open-World Image V3 (`SigLIP-2` + `Sparse8x` + `ColorVideoVDP`/`DeepGazeIIE`/`TOPIQ-FR-PIPAL`):** [`training/train_image_v3_dual.py`](training/train_image_v3_dual.py)
- **44.1 kHz Studio Audio V3 (`CDPAM` + `WavLM` + Bark STFT):** [`training/train_audio_v2_e2e.py`](training/train_audio_v2_e2e.py)
- **Pretrained MIT `DCVC-UF (HT-S)` Neural Video Fine-Tune (`81.2M`, `ColorVideoVDP` 30 fps + `SigLIP-2`):** [`training/train_video_dcvc_uf.py`](training/train_video_dcvc_uf.py)
- **2,500+ File Zero-Shot Multi-Modal Audit + `Qwen3-VL` Perceptual Critic:** [`benchmarks/stress_audit_1000_colab.py`](benchmarks/stress_audit_1000_colab.py), [`benchmarks/qwen3vl_critic.py`](benchmarks/qwen3vl_critic.py)
- **Empirical Human-Calibrated Quality Knob Curve (Post-Training Temperature-Style Knob):** [`benchmarks/calibrate_perceptual_curve.py`](benchmarks/calibrate_perceptual_curve.py)
- **Live ZeroGPU Studio (Free Cloud GPU):** [`https://huggingface.co/spaces/evan1liu/omnicodec-studio`](https://huggingface.co/spaces/evan1liu/omnicodec-studio)
- **Pretrained Weights & Held-Out Eval Suite:** [`evan1liu/omnicodec-weights`](https://huggingface.co/evan1liu/omnicodec-weights) · [`evan1liu/omnicodec-datasets`](https://huggingface.co/datasets/evan1liu/omnicodec-datasets)
- **Automated Test Suite (`25+` passing):** `uv run pytest -v`

---

## Deployment

- **Cloudflare Workers (Global Edge UI):**
  ```bash
  cd deploy/cloudflare && npx wrangler deploy
  npx wrangler secret put OMNI_BACKEND_URL
  ```
- **Hugging Face Spaces ZeroGPU (`deploy/hf_space/`):** `HF_TOKEN=hf_... uv run python training/publish_hf.py`
- **Docker / Modal Serverless GPU:** [`deploy/Dockerfile`](deploy/Dockerfile), [`deploy/modal_app.py`](deploy/modal_app.py) (`OMNI_PUBLIC_UI=1` hides all developer-only telemetry automatically).

---

## Honest Trade-Offs (Transparency First)

- **Shared Codec Weights:** Like `libjpeg` or `dav1d`, neural codecs amortize model weights once per installation; reported file sizes are exact `.omni` wire/storage payload sizes.
- **Zero-VLM Decode:** The frozen `SigLIP-2 NaFlex` encoder runs **only at encode time** to guide spatial bit allocation — decoding `.omni` images requires zero VLM weights and zero extra decode latency.
- **Honest Baselines & Zero-Shot Integrity:** Benchmarks compare `.omni` against standard real-world defaults (`JPEG q85`, `WebP q80`, `AVIF q63`), report ratios primarily **vs. the original input file**, and hold multilingual scripts (CJK/JA/KO/receipts), QR codes, pixel art, starfields, and optical illusions strictly out of training as **zero-shot generalization tests**.

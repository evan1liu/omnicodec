# OmniCodec (`.omni`)

> **One file format. One generalized 2026 frontier neural codec per modality. Human-indistinguishable compression across Images, Audio, and Video.**

Traditional codecs (`JPEG`, `PNG`, `MP3`, `H.264`) rely on fixed hand-crafted transforms, while brittle category routers and hand-coded edge-case patches break on real-world hybrid media (frosted-glass UI over clouds, dense multilingual typography over architectural CAD, speech over orchestral music).

Following the **Bitter Lesson** and modern robotics VLA (**Dual-System**) architectures, **OmniCodec V4 (`.omni`)** uses **ZERO category splitters and ZERO hand-coded edge-case short-fixes** — just **one generalized 2026 frontier neural codec per modality**, backed by **Universal Zero-Drift Rust `rANS`** and trained/evaluated on **broad open-world real media** with **2025–2026 human-labeled perceptual judges**:

1. **Images (`OmniImage-V4` Dual-System):**
   - **System 2 (Encoder-Only, NEVER loaded on decode):** Frozen Dec-2026 Alibaba **`Qwen4-35B-A3B` Vision Tower** (`446.6M` params, 27 layers, `1152`-dim, `omnicodec/neural/vision_qwen4.py`) extracts dense open-world `16×16` semantic context across all languages, objects, diagrams, and scenes zero-shot.
   - **System 1 (Fast Zero-VLM Decoder, `~25 MB` 8-bit):** **Microsoft CVPR 2026 `DCVC-UF-Intra`** (`42.2M` params, `~21 MB` 8-bit decoder, 64 continuous QP levels) + **`SpatialImportanceController`** (`gain_idx ∈ {0..7}` per `16×16` patch) + **`Sparse8xDetailResidual`** (bias-free GELU `8×` detail residual with exact zero-skip when idle), coded bit-exact via **Universal Zero-Drift Rust `rANS`** (`omnicodec/neural/image_dcvc_uf.py`).
   - **2025–2026 Human Perceptual Judges:** `ColorVideoVDP` (normal `ppd=60` + 1:1 zoomed `ppd=24`, official `JPEG AIC2026` JND proxy), `A-FINE` / `DiffIQA` (CVPR 2025), `VisualQuality-R1` (`TianheWu/VisualQuality-R1-7B`, NeurIPS 2025 Spotlight), `DeQA-Score` (`zhiyuanyou/DeQA-Score-Mix3`, CVPR 2025), `TOPIQ-FR-PIPAL` (1.13M human ratings), distilled `DeepGazeIIE -> Qwen4` human eye-tracking fixations, `JPEG AIC2026` / `VPA-JND`, and `Qwen/Qwen4-35B-A3B` worst-crop critic.
   - **Container Metadata Preserved Bit-Exact:** Display P3 / AdobeRGB ICC profiles, straight-alpha RGBA, EXIF orientation.

2. **Audio (`OmniAudio-V6.3` Native 48 kHz True Stereo):**
   - **Residual Neural MDCT (`N=1024, hop=512`, `0–19.5 kHz` exact-phase full-band stereo)** with 24-band Bark RMS envelope normalization, encode-only **648M `Qwen3-Omni` Audio Tower** perceptual step controller (0 MB on viewers), viewer-only **1.88M (`~1.9 MB`) 2D Time-Frequency ConvNeXt U-Net restorer**, and **Universal Zero-Drift 4×4 Block-Skip Rust `rANS`** (`omnicodec/neural/audio_v6_codec.py`, `omnicodec/neural/audio_v6_mdct.py`).
   - **2025–2026 Human Perceptual Judges:** **Meta 2025 `Audiobox Aesthetics`** (`facebook/audiobox-aesthetics` PQ / PC / CE / CU), **Fraunhofer-IIS `ODAQ`** lab MUSHRA listening calibration, `SongEval` (2025–2026), and sliced 250 ms / 1 s Forensic QC (`wSDR`, `air`, `side`, `stereo width`, `LUFS`).

3. **Video (`OmniVideo-V4` Flagship HT-L):**
   - **Microsoft CVPR 2026 `DCVC-UF HT-L` (`120.54M` flagship)** encoding **8-frame joint spatiotemporal chunks** with native 64-level continuous QP control, **Equal Paused-Frame Fix** (eliminating Microsoft Issue #167 paused-frame quality dips), scene-cut keyframes, **`OmniImage-V4` keyframes** (zero duplicate intra codec!), **`OmniAudio-V6.3`** 48 kHz full-band stereo soundtracks, BT.709 / 10-bit Dolby Vision & Apple QuickTime HDR preservation, **Universal Zero-Drift `v4` Sparse Rust `rANS`** (`omnicodec/neural/video_rans.py`), and **Native FP16 + 387 NHWC `LinearConv1x1` + dynamic-shape `torch.compile` + Direct NV12** GPU acceleration (`omnicodec/neural/video_fast_gpu.py`).
   - **2025–2026 Human Perceptual Judges & Everyday Corpus:** Fine-tuned end-to-end with `ColorVideoVDP` (30 fps spatiotemporal + single paused frames), Dec-2026 **`Qwen4` 3D Vision** spatiotemporal semantic anchor, `TOPIQ-FR-PIPAL`, `FineVD` / `FineVQ` (`IntMeGroup/FineVQ_score`, CVPR 2025 Highlight), `KVQ` / `LPVQ` (CVPR 2025), and `Qwen/Qwen4-35B-A3B` paused-frame critic across broad everyday real video (YouTube/tutorials/gaming, handheld phone/Ego4D, real desktop & mobile screen recordings, Pexels, Vimeo-90k).

Supports common formats out of the box: `.jpg`, `.jpeg`, `.png`, `.webp`, `.avif`, `.heic`, `.heif`, `.gif`, `.bmp`, `.tiff`, `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`.

---

## Core Architecture

| Modality | System 2 (Encode-Only / Human Judges) | System 1 Neural Codec (Zero-VLM Decode) | Probability Coder | Container Metadata |
| :--- | :--- | :--- | :--- | :--- |
| **Image** | Frozen Dec-2026 `Qwen4-35B-A3B` Vision (`446.6M`) + `ColorVideoVDP` / `DeepGazeIIE -> Qwen4` / `TOPIQ-FR-PIPAL` / `DeQA-Score` / `VisualQuality-R1` / `A-FINE` / `Qwen4` Critic | `OmniImage-V4`: Microsoft CVPR 2026 `DCVC-UF-Intra` (`42.2M`, `~21 MB` 8-bit) + `SpatialImportanceController` + `Sparse8xDetailResidual` | 4-pass checkerboard + Universal Zero-Drift Rust `rANS` | Bit-exact ICC (Display P3 / AdobeRGB), straight RGBA alpha, EXIF |
| **Audio** | Encode-only `Qwen3-Omni` Audio Tower (`648M`) + Meta 2025 `Audiobox Aesthetics` + `ODAQ` + `SongEval` | `OmniAudio-V6.3`: 48 kHz True Stereo Zero-Noise Psychoacoustic Neural MDCT + Intensity Stereo + Harmonic SBR + `~2.8 MB` 2D TF ConvNeXt restorer | 4×4 Block-Skip Laplace Universal Zero-Drift Rust `rANS` | Native 48 kHz true stereo / sample rate preservation |
| **Video** | Dec-2026 `Qwen4` 3D Vision + `ColorVideoVDP` (30 fps + paused) + `FineVQ` + `KVQ`/`LPVQ` + `Qwen4` Paused Critic | `OmniVideo-V4`: Microsoft CVPR 2026 `DCVC-UF HT-L` (`120.54M`, Equal Paused-Frame Fix, FP16 + NHWC Linear1x1 + dynamic `torch.compile`) + `OmniImage-V4` keyframes | 4-pass checkerboard + Universal Zero-Drift `v4` Sparse Rust `rANS` | BT.709 / 10-bit BT.2020 Dolby Vision & Apple QuickTime HDR + `OmniAudio-V6.3` 48 kHz stereo audio |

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

All training, H100/G4 availability watching, and 2025–2026 human-judge verification scripts live in `training/` and `benchmarks/`:

- **Automated 0-CU/hr `H100` / `G4` Availability Watcher:** [`training/wait_for_colab_gpu.py`](training/wait_for_colab_gpu.py)
- **Shared Open-World Data & DeepGazeIIE->Qwen4 Loaders:** [`training/datasets_open_world.py`](training/datasets_open_world.py)
- **OmniImage-V4 (`DCVC-UF-Intra` + `Qwen4` Vision + `Sparse8x` + `ColorVideoVDP`/`DeepGazeIIE`/`TOPIQ-FR-PIPAL`):** [`training/train_image_v4_dcvc.py`](training/train_image_v4_dcvc.py)
- **OmniAudio-V6.3 (48 kHz True Stereo Zero-Noise Psychoacoustic Neural MDCT + Intensity Stereo + Harmonic SBR + Encode-Only `Qwen3-Omni` Human Masking + `~2.8 MB` 2D ConvNeXt Restorer + `SongEval` / `MusicEval` / `ODAQ`):** [`training/train_audio_v6_mdct.py`](training/train_audio_v6_mdct.py)
- **OmniVideo-V4 (`DCVC-UF HT-L` `120.54M` + Equal Paused-Frame Fix + `Qwen4` 3D Vision + `ColorVideoVDP`):** [`training/train_video_dcvc_uf.py`](training/train_video_dcvc_uf.py)
- **2025–2026 Unified Human Perceptual Judge Toolkit (`ColorVideoVDP`, `DeQA-Score`, `VisualQuality-R1`, `TOPIQ-FR-PIPAL`, `Audiobox Aesthetics`, `ODAQ`, `FineVQ`):** [`benchmarks/human_judges_2026.py`](benchmarks/human_judges_2026.py)
- **2,500+ File Zero-Shot Multi-Modal Audit + `Qwen4` Perceptual Critic:** [`benchmarks/stress_audit_1000_colab.py`](benchmarks/stress_audit_1000_colab.py), [`benchmarks/qwen3vl_critic.py`](benchmarks/qwen3vl_critic.py)
- **Empirical Human-Calibrated Quality Knob Curve:** [`benchmarks/calibrate_perceptual_curve.py`](benchmarks/calibrate_perceptual_curve.py)
- **Live ZeroGPU Studio (Free Cloud GPU):** [`https://huggingface.co/spaces/evan1liu/omnicodec-studio`](https://huggingface.co/spaces/evan1liu/omnicodec-studio)
- **Pretrained Weights & Held-Out Eval Suite:** [`evan1liu/omnicodec-weights`](https://huggingface.co/evan1liu/omnicodec-weights) · [`evan1liu/omnicodec-datasets`](https://huggingface.co/datasets/evan1liu/omnicodec-datasets)
- **Automated Test Suite:** `uv run pytest -v`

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
- **Zero-VLM Decode:** The frozen Dec-2026 `Qwen4-35B-A3B` Vision Tower runs **only at encode time** to guide spatial bit allocation — decoding `.omni` images requires zero VLM weights (`~25 MB` 8-bit System 1 decoder) and zero extra decode latency.
- **Honest Baselines & Zero-Shot Integrity:** Benchmarks compare `.omni` against standard real-world defaults (`JPEG q85`, `WebP q80`, `AVIF q63`), report ratios primarily **vs. the original input file**, and hold multilingual scripts (CJK/JA/KO/receipts), QR codes, pixel art, starfields, and optical illusions strictly out of training as **zero-shot generalization tests**.

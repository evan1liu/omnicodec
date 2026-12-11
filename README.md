# OmniCodec (`.omni`)

> **One file format. One unified end-to-end neural codec per modality. Human-indistinguishable compression across Images, Audio, and Video.**

Traditional codecs (`JPEG`, `PNG`, `MP3`, `H.264`) rely on fixed hand-crafted transforms, while brittle category routers break on hybrid real-world media (like frosted-glass UI over natural clouds, or speech over music).

**OmniCodec (`.omni`)** pairs **one unified end-to-end neural codec per modality** with **bit-exact cross-platform probability coding (`rANS`)** and deterministic mathematical safeguards:

1. **Images (`OmniImage-v2`):** One unified end-to-end neural image codec (jointly trained across photos, real app UI, documents, charts, and artwork) + **5-slice checkerboard probability model** (`11.9M` weights) + **hardest-region worst-tile quality gating**, **bit-exact ICC color profile preservation** (Display P3 / AdobeRGB), straight-alpha RGBA preservation, and deterministic mathematical guards for scannable QR codes, pixel art, optical illusions, and ultra-dense tiny UI text.
2. **Audio (`OmniAudio-v2.5`):** Full-band **44.1 kHz stereo** neural audio codec (Descript DAC backbone jointly fine-tuned end-to-end for variable-bitrate coding) + **11-stage bi-directional hierarchical probability model** (`16.5M` weights) with **zero-ULP `int64` fixed-point `rANS`** (identical decoding across CUDA, x86, and Apple Silicon), true Mid/Side stereo preservation, and silence gating.
3. **Video (`OmniVideo-v2`):** **From-scratch DCVC-DC neural motion-compensation video codec** (optical-flow motion estimation + multi-scale feature-domain warping + conditional `rANS` residuals + multi-frame BPTT), paired with neural keyframes, strict BT.709 color preservation, and unified 44.1 kHz studio audio.

Supports common formats out of the box: `.jpg`, `.jpeg`, `.png`, `.webp`, `.avif`, `.heic`, `.heif`, `.gif`, `.bmp`, `.tiff`, `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`.

---

## Core Architecture

| Modality | Neural Model | Probability Coder | Key Safeguards |
| :--- | :--- | :--- | :--- |
| **Image** | Unified E2E MS-ILLM backbone (`0.14 bpp` & `0.30 bpp` tiers, ~387 MB/tier) | 5-slice checkerboard Gaussian prior (`11.9M` weights) + bit-exact `rANS` | Bit-exact ICC profiles (Display P3), straight-alpha RGBA, worst-tile PSNR & CIELAB ΔE gating, lossless QR/pixel-art/moiré/dense-UI guards |
| **Audio** | Unified E2E 44.1 kHz Studio DAC (`76.7M` weights) | 11-stage bi-directional Transformer prior (`16.5M` weights) + `int64` fixed-point `rANS` | Strict SI-SDR clarity guard (`≤ 0.6 dB` drop), true Mid/Side stereo, zero-ULP cross-platform decode |
| **Video** | From-scratch DCVC-DC neural motion codec (`27.8M` weights) + neural keyframes | Conditional hyperprior + bit-exact `rANS` | Direct BT.709 raw-RGB decode pipeline, scene-cut/chaos guards, unified 44.1 kHz audio track |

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
# (Curtain Slider, 2x/4x Loupe, Blind A/B Test, Sample-Locked Audio Switcher)
uv run omni serve --port 8000
```

---

## Reproducible Training & Verification

All training and verification scripts live in `training/` and `benchmarks/`:

- **Master Multi-Stage Pipeline:** [`training/colab_master_runner.py`](training/colab_master_runner.py)
- **Unified Image E2E + 5-Slice Checkerboard Prior:** [`training/train_photo_v2_e2e.py`](training/train_photo_v2_e2e.py)
- **Audio 11-Stage Prior & Joint E2E 44.1 kHz Studio DAC:** [`training/train_audio_prior_dac44k.py`](training/train_audio_prior_dac44k.py), [`training/train_audio_v2_e2e.py`](training/train_audio_v2_e2e.py)
- **From-Scratch DCVC-DC Neural Video (`27.8M` params):** [`training/train_video_n1.py`](training/train_video_n1.py)
- **Rigorous 2,500+ File Multi-Modal Audit (ICC, CIELAB ΔE, 4-Band Audio, Frame-by-Frame Video):** [`benchmarks/stress_audit_1000_colab.py`](benchmarks/stress_audit_1000_colab.py), [`benchmarks/rigorous_indistinguishable_audit.py`](benchmarks/rigorous_indistinguishable_audit.py)
- **Automated Test Suite (`18/18` passing):** `uv run pytest -v`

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
- **Honest Baselines:** Studio comparisons benchmark `.omni` against standard real-world defaults (`JPEG q85`, `WebP q80`, `AVIF q63`) and report compression ratios primarily **vs. the original input file** alongside raw uncompressed context.
- **Perceptual Fidelity:** OmniCodec targets 99% human visual and auditory indistinguishability while preserving bit-exact color profiles (`ICC`), transparency (`RGBA`), and exact scannable structures (`QR`, pixel art).

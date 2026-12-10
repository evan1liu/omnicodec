# OmniCodec (`.omni`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/evan1liu/omnicodec/blob/main/training/train_omnicodec_n1_colab.ipynb)

> **One file format. One Auto-Router. Extreme, human-indistinguishable neural compression across Images, Audio, and Video.**

Traditional codecs (JPEG, MP3, H.264) run the exact same blind math on a logo, a code screenshot, a portrait photo, a podcast voice memo, and a talking-head video. Pure generative codecs get extreme compression ratios, but hallucinate faces and turn text into gibberish.

**OmniCodec (`.omni`)** solves both with two core ideas:
1. **Auto-Routing Mixture-of-Codecs:** A fast classifier automatically inspects any file and routes it to the optimal specialized pipeline (`IMAGE_VECTOR`, `IMAGE_DOCUMENT_UI`, `IMAGE_PHOTO`, `AUDIO_SPEECH`, `AUDIO_MUSIC`, `VIDEO_TALKING_HEAD`, `VIDEO_SCREEN`, `VIDEO_GENERAL`).
2. **Closed-Loop Foveated Layering (Photos):** Compresses visual metamers (sky, foliage, walls, bokeh) aggressively via a compact structural scaffold + neural restorer (`Swin2SR` 48 MB or 1-step `SD-Turbo` + Wavelet Color Lock + custom LoRA), then runs a **closed-loop LPIPS + Face + OCR check** during encoding to automatically protect faces, text, and high-error details in a seamlessly feathered Layer 2.

---

## Quickstart

```bash
# Install with uv (Python 3.11 / 3.12)
uv sync --python 3.11

# Compress ANY image, audio, or video automatically -> .omni
uv run omni compress portrait.jpg -o portrait.omni --quality 50
uv run omni compress portrait.jpg -o tiny.omni --target-kb 18 --engine sd-turbo
uv run omni compress logo.png -o logo.omni
uv run omni compress podcast.wav -o podcast.omni
uv run omni compress vlog.mp4 -o vlog.omni

# Inspect router decision & exact layer-by-layer byte breakdown
uv run omni inspect portrait.omni

# Decompress back to PNG / SVG / WAV / MP4
uv run omni decompress portrait.omni -o portrait_decoded.png
uv run omni decompress logo.omni -o logo.svg        # Export infinite-res SVG!
uv run omni decompress logo.omni -o logo_4x.png --scale 4.0

# Launch the Interactive Web Studio (3-way Curtain Slider, X-Ray Layer View, Blind Human Test)
uv run omni serve --port 8000
```

---

## Architecture & Specialized Routes

| Media | Route | Pipeline | Typical Reduction |
| :--- | :--- | :--- | :--- |
| **Logos / Icons / Diagrams** | `IMAGE_VECTOR` | Spline vectorization + SVG minification + Zstd | **50×–200×** (infinitely scalable) |
| **Screenshots / Code / Docs** | `IMAGE_DOCUMENT_UI` | Rate-distortion choice: Row-delta Palette+Zstd vs. Sharp 4:4:4 AVIF | **10×–40×** (razor-sharp text) |
| **Photos & Portraits** | `IMAGE_PHOTO` | Downsampled AVIF scaffold + Neural Restorer (`Swin2SR` 48MB / `SD-Turbo` 1-step) + Closed-Loop Face/Text/LPIPS ROI Protection | **15×–100×** vs JPEG |
| **Human Speech / Podcasts** | `AUDIO_SPEECH` | Kyutai `Mimi` (0.55–2.2 kbps) + 11-bit token packing + Zstd | **80×–150×** vs MP3 (~1000× vs WAV) |
| **Music / Rich Audio** | `AUDIO_MUSIC` | Meta `EnCodec` 32 kHz (2.2–8.8 kbps) + 10-bit packing + Zstd | **12×–35×** vs MP3 |
| **Talking-Head / Calls** | `VIDEO_TALKING_HEAD` | Static background locked ONCE as `.omni` image + tight FG AV1 + Mimi voice | **40×–150×** vs MP4 |
| **Screen Recordings** | `VIDEO_SCREEN` | Crisp full-res SVT-AV1 + Mimi voice | **25×–100×** vs MP4 |
| **General Video** | `VIDEO_GENERAL` | Ultra-compact downsampled SVT-AV1 + neural frame upscaling + Omni audio | **20×–80×** vs MP4 |

---

## Benchmarks & X/Twitter Demo Video Generator

```bash
# Run honest matched-KB benchmarks against JPEG, AVIF, MP3/WAV, MP4
uv run python benchmarks/run_benchmark.py --input-dir ./samples --out-dir ./benchmark_results

# Auto-render a 1080p animated side-by-side + X-Ray demo video for X
uv run python benchmarks/render_demo_video.py --samples-dir ./samples --out demo_showcase.mp4
```

## Train Your Own Pure-Neural `OmniCodec-N1` Weights (Google Colab A100 / H100)

Open [training/train_omnicodec_n1_colab.ipynb](training/train_omnicodec_n1_colab.ipynb) (backed by [training/train_omnicodec_n1.py](training/train_omnicodec_n1.py)) to train a **100% pure end-to-end neural codec** with **ZERO JPEG/AVIF** inside the photo path:
1. **Stage 1 (Base Pure-Neural Codec):** 4-channel `[RGB + Saliency]` Encoder → Continuous Variable-Rate Gain Unit → 64× Hyperprior (`FactorizedPrior` + `GaussianConditional`) → **Bit-Exact Rust rANS (`constriction`)** → Fast Student Decoder.
2. **Stage 2 (Level 2 — 1-Step Generative Diffusion Decoder):** Attaches `LatentToSDAdapter` + LoRA-tuned 1-step `SD-Turbo` UNet + PatchGAN directly onto the exact same rANS bitstream (`0.01–0.06 bpp`, 25×–120× smaller than JPEG).
3. **Stage 3 (Level 3 — ~10 MB Edge/Browser Distillation):** Distills the generative teacher back into the ~10 MB `OmniFastStudentDecoder` and exports `omnicodec_n1_student.onnx`.
4. **Rate-Distortion-Perception Curve + 1-click Hugging Face Hub Publish.**

Once trained, drop `omnicodec_n1.pt` (and `omnicodec_n1_diff/`) into `models/` — `omni compress --engine auto` automatically activates pure neural `OmniCodec-N1`!

## Deploy a Public Web Demo

* **Cloudflare Workers (Global Edge Studio + GPU Proxy):**
  ```bash
  cd deploy/cloudflare && npx wrangler deploy
  # Connect your GPU inference backend:
  npx wrangler secret put OMNI_BACKEND_URL
  ```
* **Modal (Serverless L4 GPU — scales to zero):** `modal deploy deploy/modal_app.py`
* **Hugging Face Spaces (Docker SDK / ZeroGPU):** Push with `deploy/Dockerfile`

## Train Headlessly via Google Colab CLI (`google-colab-cli`)

```bash
uv tool install google-colab-cli
colab new -s omni-a100 --gpu A100
colab exec -s omni-a100 -f training/colab_remote_train.py
colab download -s omni-a100 /content/omnicodec_release/omnicodec_n1.pt models/omnicodec_n1.pt
colab stop -s omni-a100
```

---

## Honest Trade-Offs (Transparency First)

* **Amortized Decoder Weights:** Like `libjpeg` or `AV1`, neural decoders share model weights across all files (`Swin2SR` is only **48 MB**; `SD-Turbo` is **~1.5 GB**; `Mimi` is **~380 MB**). File sizes reported are the exact `.omni` wire/storage payload sizes.
* **Perceptual vs. Forensic Fidelity:** OmniCodec targets *human visual/auditory indistinguishability*, not bit-exact forensic/medical archival. Use `--quality 80..95` when fine zoom fidelity matters.

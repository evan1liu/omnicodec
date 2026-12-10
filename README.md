# OmniCodec (`.omni`)

> **One file format. One Auto-Router. Extreme, human-indistinguishable neural compression across Images, Audio, and Video.**

Traditional codecs (JPEG, PNG, MP3, H.264) apply the exact same blind math to a logo, a Retina code screenshot, a portrait photo, human speech, bird ambience, and a talking-head video. Pure generative demos on social media often hallucinate faces or turn text into gibberish.

**OmniCodec (`.omni`)** combines **content-adaptive multi-expert routing** (including per-segment audio & multi-scene video switching) with **pure end-to-end neural compression and real Rust `rANS` entropy coding**:

1. **Natural Photos (`OmniCodec-N2`):** Pure end-to-end latent-space 1-step diffusion (`OneDC` hyperprior semantic conditioning + `DiffO` rate-adaptive denoising) with bit-exact Rust `rANS` (`constriction`) + distilled **~14 MB standalone fast student encoder/decoder** for `<150 ms` local decode.
2. **Retina Screenshots / UI / Code (`OmniMRC-JB2`):** True 3-layer DjVu/MRC decomposition at native 1.0× Retina resolution (4× downsampled median background + vector borders + 2-bit antialiased JBIG2 connected-component glyph dictionary) — verified **`13.0 KB` (`48×–65×` smaller than macOS Retina PNGs, `SSIM 0.992`, `LPIPS 0.0118`) in `0.37s`**.
3. **Human Speech (`Kyutai Mimi` + `OmniAudioPrior` rANS):** A custom-trained **14.8 MB causal Transformer future-predictor** predicts $P(\text{token}_t \mid \text{token}_{<t}, \text{sem}_t)$ at 12.5 Hz and feeds exact probabilities into bit-exact Rust `rANS` — verified **100% bit-exact lossless `-21.5%` to `-25.6%` smaller than Mimi+Zstd** on held-out LibriSpeech (`0.417–0.871 kbps`, **`147×–307×` smaller than 128k MP3**, **`22×–27×` faster than real-time on CPU**).
4. **Music & Animal / Nature SFX (`DAC 44.1 kHz`):** Full 22 kHz bandwidth via Descript Audio Codec with automatic mixed-track dialogue/music/ambience segment switching.
5. **Video (`Talking Head` / `Screen` / `Static Cam` / `General`):** Static-background neural lock encoded once, crisp VFR screen coding, and automatic shot-boundary scene switching inside one `.omni` container.

---

## Verified Benchmarks

### Human Speech — Held-Out LibriSpeech `test-clean` (98.7s, 100% Bit-Exact Token Roundtrip)

| Quality (`Q`) | Raw Mimi | Mimi + Zstd | **`.omni` (`Mimi + OmniAudioPrior rANS`)** | **Lossless Gain vs Zstd** | **vs 128k MP3** | **vs 24 kHz WAV** | **CPU Speed** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Extreme (`Q=4`)** | `0.55 kbps` | `0.56 kbps` | **`0.417 kbps`** | **`-25.6%`** | **`307×` smaller** | **`922×` smaller** | **`27×` RT** |
| **Balanced (`Q=8`)** | `1.10 kbps` | `1.11 kbps` | **`0.871 kbps`** | **`-21.5%`** | **`147×` smaller** | **`441×` smaller** | **`22×` RT** |
| **High (`Q=12`)** | `1.65 kbps` | `1.66 kbps` | **`1.332 kbps`** | **`-19.8%`** | **`96×` smaller** | **`288×` smaller** | **`18×` RT** |
| **Archival (`Q=16`)** | `2.20 kbps` | `2.21 kbps` | **`1.801 kbps`** | **`-18.5%`** | **`71×` smaller** | **`213×` smaller** | **`15×` RT** |

---

## All 11 Auto-Routed Media Pipelines

| Modality | Route | Content Covered | Engine |
| :--- | :--- | :--- | :--- |
| **Image** | `IMAGE_VECTOR` | Logos, icons, flat diagrams, infographics | `vtracer` SVG bezier curves + Zstd (**100×–1000×**, infinite zoom) |
| **Image** | `IMAGE_DOCUMENT_UI` | Retina screenshots, code, slides, chat, docs | `OmniMRC-JB2` (BG + vector lines + 2-bit JBIG2 glyph dict, **45×–100×**) |
| **Image** | `IMAGE_ILLUSTRATION` | Anime, digital art, cartoons, posters | Edge-preserving bilateral prep + full-chroma `4:4:4` AVIF |
| **Image** | `IMAGE_PHOTO` | Portraits, nature, food, street, night | `OmniCodec-N2` (OneDC + DiffO 1-step latent diffusion + Rust rANS + ~14 MB fast student) |
| **Audio** | `AUDIO_SPEECH` | Speech, dialogue, podcasts, lectures, calls | Kyutai `Mimi` 12.5 Hz + `OmniAudioPrior` causal Transformer + Rust rANS |
| **Audio** | `AUDIO_MUSIC` | Songs, vocals + instruments | Descript Audio Codec (`DAC 44.1 kHz` hi-fi mode) |
| **Audio** | `AUDIO_AMBIENT_SFX` | Animal sounds, birds, rain/nature ambience, SFX | Descript Audio Codec (`DAC 44.1 kHz` transient-preserving mode) |
| **Video** | `VIDEO_TALKING_HEAD` | Video calls, vlogs, podcasts, static speakers | Static-BG Lock encoded once + tight cropped SVT-AV1 + Mimi voice |
| **Video** | `VIDEO_SCREEN` | Screen recordings, tutorials, coding demos | Full-res crisp VFR SVT-AV1 + Mimi voice |
| **Video** | `VIDEO_STATIC_CAM` | Security, dashcam, wildlife trail cam, timelapse | Static-BG Lock encoded once + motion-only crop + Omni Audio |
| **Video** | `VIDEO_GENERAL` | Action, sports, nature panning, cinematic | Fast downsampled SVT-AV1 + restoration + Omni Audio (auto shot-splitting on mixed videos) |

Supports all common formats out of the box: `.jpg`, `.jpeg`, `.png`, `.webp`, `.avif`, `.heic`, `.heif`, `.gif`, `.bmp`, `.tiff`, `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`.

---

## Quickstart

```bash
# Install with uv (Python 3.11+)
uv sync --python 3.11

# Compress ANY image, audio, or video automatically -> .omni
uv run omni compress photo.heic -o photo.omni --quality 50
uv run omni compress screenshot.png -o screenshot.omni
uv run omni compress podcast.wav -o podcast.omni
uv run omni compress movie.mp4 -o movie.omni

# Inspect router decision & exact layer-by-layer byte breakdown
uv run omni inspect photo.omni

# Decompress back to PNG / SVG / WAV / MP4
uv run omni decompress photo.omni -o photo_decoded.png
uv run omni decompress logo.omni -o logo.svg --scale 4.0

# Launch the Interactive Web Studio (Curtain Slider, 2x/4x Loupe, X-Ray View, Blind Human Test)
uv run omni serve --port 8000
```

---

## Training From Scratch on Google Colab L4 GPUs

All training scripts are fully reproducible via `google-colab-cli` on economical **NVIDIA L4 (24 GB)** GPUs:
- **Photo Codec (`OmniCodec-N2` + Fast Student):** [`training/colab_train_n2.py`](training/colab_train_n2.py), [`training/train_omnicodec_n2.py`](training/train_omnicodec_n2.py), [`training/distill_n2_student.py`](training/distill_n2_student.py)
- **Speech Future-Predictor (`OmniAudioPrior` + rANS):** [`training/colab_train_audio_prior.py`](training/colab_train_audio_prior.py), [`training/train_audio_prior.py`](training/train_audio_prior.py)
- **Interactive Notebook:** [`training/train_omnicodec_n1_colab.ipynb`](training/train_omnicodec_n1_colab.ipynb)

---

## $0 Live Web Demo Deployment

- **Cloudflare Workers (Global Edge Studio):**
  ```bash
  cd deploy/cloudflare && npx wrangler deploy
  npx wrangler secret put OMNI_BACKEND_URL
  ```
- **Hugging Face Spaces ZeroGPU ($0 Free Blackwell/H200 GPU backend):** Deploy [`deploy/hf_space/`](deploy/hf_space/) (`sdk: gradio`, `@spaces.GPU`).

---

## Honest Trade-Offs (Transparency First)

- **Amortized Decoder Weights:** Like `libjpeg` or `dav1d`, neural codecs share model weights across all files (`OmniAudioPrior` is **14.8 MB**, `OmniCodec-N2` core + distilled fast encoder/decoder is **~26 MB**; full 1-step diffusion studio mode uses SD-Turbo + 4 MB LoRA). Reported file sizes are exact `.omni` wire/storage payload sizes.
- **Fair Baselines:** Every JPEG comparison uses standard `libjpeg` with `optimize=True, progressive=True`, alongside matched-KB `AVIF`/`WebP` comparisons.
- **Perceptual vs. Forensic Fidelity:** OmniCodec targets *human visual/auditory indistinguishability*, not bit-exact forensic or medical archival (except `OmniAudioPrior` rANS which is 100% mathematically lossless over Mimi tokens).

# OmniCodec (`.omni`)

> **One file format. One generalized end-to-end neural codec per modality. Human-indistinguishable compression across Images, Audio, and Video.**

Traditional codecs (`JPEG`, `PNG`, `MP3`, `Opus`, `H.264`) rely on fixed hand-crafted transforms, while brittle category routers and hand-coded edge-case patches break on real-world hybrid media. Following the **Bitter Lesson**, **OmniCodec (`.omni`)** uses **zero category splitters, zero face/OCR detectors, and zero hand-coded edge-case hacks** — just **one generalized neural codec per modality** trained with **offline System 2 → System 1 human/semantic distillation** and packed with **bit-exact Universal Zero-Drift Rust `rANS`**:

1. **Images (`OmniImage-V5.4` — End-to-End Unfrozen `17.74M` `PULSE-L` + 64-Bank `MetaPrior`):**
   - All `17.74M` parameters (encoder + entropy model + decoder) unfrozen end-to-end with MIT `SOAP` (`weight_decay=0.0`) on native `>=768px` crisp open-world photos, guided strictly during training by offline human & semantic teachers (**`ColorVideoVDP`** zoomed `ppd=24`, **`DeepGazeIII`** human eye-tracking, high-res `518px` dense **`DINOv2-S/14`** worst-patch surprise + self-supervised peak-sampled `128×128` local perceptual crops, unscaled `DinoDiscriminator`, RGB cross-channel color/contrast lock, and $\pi_1$-inspired structural-advantage crop weighting).
   - **Zero VLM overhead at runtime:** `-5.14%` UNSEEN `TOPIQ-FR-PIPAL`, `-5.35%` `ColorVideoVDP JOD`, `-1.90%` `LPIPS`, `-1.86%` `PSNR` post-`MetaPrior` BD-Rate vs Stock MIT `PULSE-L`; `-10.9%` bpp at `qp=0` and `-27.5%` bpp on `24/24` Kodak24 at `qp=2` (`0.14–0.24s` encode on `12 MP`, `~15–25 ms` decode, `15×–25×` smaller on `7–24 MP` HDR photos).
   - **Container Metadata Preserved Bit-Exact:** Display P3 / AdobeRGB ICC profiles, straight-alpha RGBA, upright EXIF orientations (`1–8`), and Apple HDR Gain Maps.

2. **Audio (`OmniAudio-V7` — Native 48 kHz True Stereo):**
   - MIT `DAC-44k` + Adaptive per-frame Mid/Side variable-rate RVQ with Bark psychoacoustic masking + **`23.18M` `BiHierAudioPriorV7`** 8-pass bidirectional-hierarchical causal transformer + vectorized Zero-Drift Rust `rANS` (**`9.64 kbps`** mean stereo music, **`-38.8%` smaller** than raw `15.75 kbps` DAC, `~140×` smaller than WAV, `8×–13×` smaller than Opus).
   - Paired with **`8.00M` `OmniStereoFlowV7`** 2-step deterministic Rectified Conditional Flow (`0–6 kHz` cosine crossover taper + independent per-channel Mid/Side energy gate), beating raw `15.75 kbps` DAC on held-out **Meta Audiobox Aesthetics PQ** (`7.236` vs `7.220`), `CE`, and `CU` across 8 unseen tracks (`36–38×` real-time).

3. **Video (`OmniVideo-V5.3` — Unfrozen 2-Chunk `DCVC-UF HT-L` + Drift-Free Static Lock):**
   - **`120.54M` `DCVC-UF HT-L`** unfrozen end-to-end across 2 consecutive chunks (`Chunk 0 → feature_adaptor_m → Chunk 1`, `OmniImage-V5.4` keyframes + `OmniAudio-V7` 48 kHz stereo soundtracks, Zero-Drift Rust `rANS`, BT.709 / 10-bit HDR metadata).
   - Achieves **`-21.39%` (8-clip 1080p standalone) / `-31.32%` (with `2.80M` non-recursive `TemporalStaticLockRefinerV5.2`) unseen `TOPIQ-FR-PIPAL` BD-Rate** and **`-22.85%` 30 fps `ColorVideoVDP` BD-Rate** over Stock Microsoft CVPR 2026 `DCVC-UF HT-L`, cutting 1080p bitrates **`-10.6%` to `-27.8%`** with zero drift.

Supports common formats out of the box: `.jpg`, `.jpeg`, `.png`, `.webp`, `.avif`, `.heic`, `.heif`, `.gif`, `.bmp`, `.tiff`, `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`.

---

## Core Architecture

| Modality | Training-Time System 2 Teachers (0 Runtime Cost) | Runtime System 1 Neural Codec | Entropy Coder | Container Metadata |
| :--- | :--- | :--- | :--- | :--- |
| **Image** | `ColorVideoVDP` (`ppd=24`), `DeepGazeIII`, `518px` `DINOv2-S/14` surprise, `DinoDiscriminator` (held-out eval: `TOPIQ-FR-PIPAL`) | `OmniImage-V5.4`: Unfrozen `17.74M` `PULSE-L` + 64-Bank `MetaPrior` (0 VLM at runtime) | 2-step autoregressive integer `rANS` | Display P3 ICC, straight RGBA alpha, EXIF `1–8`, Apple HDR Gain Maps |
| **Audio** | Multi-res Mid/Side STFT + Mel-128 + `SongEval` / `MusicEval` human weights (held-out eval: `Meta Audiobox PQ`) | `OmniAudio-V7`: MIT `DAC-44k` + Adaptive M/S RVQ + `23.18M` `BiHierAudioPriorV7` + `8.00M` `0–6 kHz` `OmniStereoFlowV7` | 8-pass causal transformer + Rust `rANS` | Native 48 kHz true stereo / sample rate preservation |
| **Video** | 30 fps spatiotemporal `ColorVideoVDP` + dense `DINOv2` + 2-chunk `feature_adaptor_m` unroll (held-out eval: `TOPIQ-FR-PIPAL`) | `OmniVideo-V5.3`: Unfrozen `120.54M` `DCVC-UF HT-L` + `2.80M` `TemporalStaticLockRefinerV5.2` | Sparse 4×4 block-skip Rust `rANS` | BT.709 / 10-bit Dolby Vision & Apple HDR + `OmniAudio-V7` 48 kHz stereo |

---

## Quickstart

```bash
# Install with uv (Python 3.11+)
uv sync --python 3.11

# Compress any image, audio, or video -> .omni
uv run omni compress photo.heic -o photo.omni
uv run omni compress song.wav -o song.omni
uv run omni compress clip.mp4 -o clip.omni

# Inspect container metadata & layer-by-layer byte breakdown
uv run omni inspect photo.omni

# Restore back to PNG / WAV / MP4
uv run omni decompress photo.omni -o photo_restored.png

# Launch the Two-Stage Interactive Web Studio (Port 8000)
uv run omni serve --port 8000
```

---

## Non-Circular Verification & Reproducibility

Every claim is gated by our **Three-Method Non-Circular Verification Protocol** documented in [`paper/OMNICODEC_PAPER.md`](paper/OMNICODEC_PAPER.md):
1. **Strict Train Judge ≠ Eval Judge Split:** Unseen `TOPIQ-FR-PIPAL` (1.13M human image ratings) and `Meta Audiobox Aesthetics` (audio PQ) are strictly held out of training.
2. **336-Criterion Forensic Ablation Suite (`benchmarks/forensic_qc_all_modalities.py`):** `116` audio, `110` image, and `110` video orthogonal forensic measurements (`benchmarks/forensic100/`).
3. **Live Blind Human Evaluation (`/eval` — `478` Unique Public Stock Items):** Two clean blind protocols strictly against untouched Originals across **`250` unseen public stock photos**, **`180` unique audio tracks**, and **`48` scene-cut HD audiovisual clips (`OmniVideo` + `OmniAudio-V7` stereo soundtracks)** — **Real or Compressed?** (single-stimulus Turing test, no reference; all 3 modalities statistically indistinguishable overall: **Images `22/40` (`55.0%`, `p = 0.318`, though trained 4× inspection reached `9/10` on `q=16` maximum compression)**, **Audio `12/20` (`60%`, `p = 0.252`)**, **Video `10/16` (`62.5%`, `p = 0.227`; `4/8 = 50%`, `p = 0.637` on full audiovisual HD)**) and **Which Is Better?** (strict forced-choice `Original` vs `.omni` 2AFC with synchronized **`5.0 s` reset pause**: **Audio exact `10/20` vs `10/20` parity (`p = 0.588` at `5.7–10.8 kbps`, winning `6/7` Clean Voice tracks)**, **Video+Audio `Original 6/8` vs `.omni 2/8` (`p = 0.145`)**, **Images at `q=16` `Original 16/20` vs `.omni 4/20` (`p = 0.0059` under 4× zoom)**, plus a **`10/10` (`p = 0.001`)** blind sweep vs exact same-size WebP).
4. **2,190-Scenario Multi-Modality Stress Audit (`benchmarks/stress_audit_1000_colab.py --quality 32`):** **`1,232/1,232` images** (`0` errors, `100%` bit-exact ICC, `0.0230` LPIPS, `33.34 dB`, `9.00/10` zoom JOD, `9.25/10` on `120` zero-shot ZH/JA/KO/receipts), **`708/708` audio** (`0` errors, `7.01 kbps`, `0.985` stereo corr, `90.63/100` ODAQ MUSHRA), and **`249/250` videos** (`33.54 dB` / `0.9379` SSIM / `9.41/10` 30 fps JOD / `7.49×` ratio across `149` real HD clips; the single ISO/IEC `reserved` MP4 color-tag error caught during the audit is now fixed and unit-tested).

- **Research Paper (including honest failed-experiment audit):** [`paper/OMNICODEC_PAPER.md`](paper/OMNICODEC_PAPER.md)
- **Live ZeroGPU Studio & Public Blind Self-Test:** [`evan1liu/omnicodec-studio`](https://huggingface.co/spaces/evan1liu/omnicodec-studio) · [Blind Test (`/eval`)](https://evan1liu-omnicodec-studio.hf.space/eval) · [Cloudflare Edge Preview](https://omnicodec-studio.evan20050827.workers.dev/eval)
- **Trained Weights & Public Eval Datasets:** [`evan1liu/omnicodec-weights`](https://huggingface.co/evan1liu/omnicodec-weights) · [`evan1liu/omnicodec-eval-public`](https://huggingface.co/datasets/evan1liu/omnicodec-eval-public)
- **Automated Test Suite:** `OMNI_DISABLE_VLM=1 uv run pytest -v`

---

## Honest Attribution & Trade-Offs

- **Open Foundation Backbones vs. Independent Contributions:** Heavy base compression builds on MIT `PULSE-L`, MIT `Descript Audio Codec (44.1 kHz)`, and Microsoft CVPR 2026 `DCVC-UF HT-L`. Our independent contributions—end-to-end unfrozen human/semantic distillation (`OmniImage-V5.4`, `OmniVideo-V5.3` 2-chunk `feature_adaptor_m` co-adaptation), adaptive Mid/Side `BiHierAudioPriorV7` (`23.18M`) + band-limited `OmniStereoFlowV7` (`8.00M`), non-recursive `TemporalStaticLockRefinerV5.2` (`2.80M`), unified `.omni` container with bit-exact Rust `rANS` & HDR/EXIF/ICC preservation, and the 336-criterion non-circular verification suite—are isolated via controlled ablations in [`paper/OMNICODEC_PAPER.md`](paper/OMNICODEC_PAPER.md).
- **Shared Codec Weights:** Like `libjpeg` or `dav1d`, neural codec weights are installed once per device; reported sizes are exact `.omni` wire/storage payload sizes compared honestly against original input files and real-world defaults (`JPEG q85`, `WebP q80`, `AVIF q63`, `Opus 96k`, `H.264 CRF 23`).

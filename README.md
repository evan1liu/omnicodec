# OmniCodec (`.omni`)

> **One file format. One generalized neural codec per modality. Tunable high-compression to studio-fidelity neural coding across Images, 48 kHz Stereo Audio, and Video.**

> **Naming Disambiguation:** **OmniCodec (`.omni`)** is an independent open-source multi-modal `.omni` binary container and three-modality neural codec suite spanning Images (`OmniImage-V5.5`), 48 kHz Stereo Audio (`OmniAudio-V7`), and Video (`OmniVideo-V5.4`). It is **unrelated** to **[`ASLP-lab/OmniCodec`](https://github.com/ASLP-lab/OmniCodec)** (*"OmniCodec: Low Frame Rate Universal Audio Codec with Semantic–Acoustic Disentanglement"*, `arXiv:2603.20638`, March 2026, Northwestern Polytechnical University), which is an audio-only speech/music/SFX codec.

Traditional codecs (`JPEG`, `PNG`, `MP3`, `Opus`, `H.264`) rely on fixed hand-crafted transforms, while brittle category routers and hand-coded edge-case patches break on real-world hybrid media. Following the **Bitter Lesson**, **OmniCodec (`.omni`)** uses **zero category splitters, zero face/OCR detectors, and zero hand-coded edge-case hacks** — just **one generalized neural codec per modality** built atop permissively MIT-licensed upstream foundations, improved via **offline System 2 → System 1 human/semantic distillation** and **zero-drift integer entropy coding**:

1. **Images (`OmniImage-V5.5` — End-to-End Unfrozen `17.74M` Microsoft Research Asia `PULSE-L` + `1024px+` 1:1 `DISTS`/`LPIPS` & 16-Iter 64-Bank `MetaPrior`, `refiner=None`):**
   - All `17.74M` parameters (encoder + entropy model + decoder) of **Microsoft Research Asia `PULSE-L`** (`arXiv:2609.18602`, Sept 2026, MIT license) unfrozen end-to-end with `PULSE`'s `SOAP` optimizer (`weight_decay=0.0`) on `9,966` native `>=768px` crisp open-world photos (`V5.4`), guided strictly during training by offline human & semantic teachers (**`ColorVideoVDP`** zoomed `ppd=24`, **`DeepGazeIII`** human eye-tracking, high-res `518px` dense **`DINOv2-S/14`** worst-patch surprise + self-supervised peak-sampled `128×128` local perceptual crops, unscaled `PULSE DinoDiscriminator`, RGB cross-channel color/contrast lock, and $\pi_1$-inspired structural-advantage crop weighting), then polished at native `1024px+` 1:1 `DISTS`/`LPIPS` fidelity (`1,600` steps + soup) with a **16-iteration 64-bank `MetaPrior`** calibrated on `3,500` high-resolution images (`V5.5`, cutting `-16.85%` DISTS & `-10.38%` LPIPS vs `V5.4` on `CLIC2021_valid`).
   - **Production runtime (`omnicodec/codecs/image_photo.py`):** Runs pure end-to-end fine-tuned `PULSE-L` with **`refiner=None`** (`0` runtime VLM overhead), viewing-acuity QP scaling, **Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` integer-CDF rANS**, and **client-side WebGPU photo encoding** (`24.5 MB` FP16 ONNX + pure-JS `PulseRansEncoder` / `.omni` packer).
   - **Verified Standard Matched-Rate BD-Rate (`Kodak24` `N=24` / `CLIC2021_valid` `N=41`):** **`14/14` clean sweep vs Stock Microsoft `PULSE-L`** across all 7/7 metrics on `Kodak24` (**`-17.78%`** unseen `TOPIQ-FR-PIPAL`, **`-6.40%`** std `ColorVideoVDP`, **`-4.49%`** `DISTS`, **`-3.91%`** zoom `ColorVideoVDP`, **`-2.97%`** `PSNR`, **`-0.80%`** `SSIM`, **`-0.49%`** `LPIPS`) and all 7/7 on `CLIC2021_valid` (**`-10.97%`** unseen `TOPIQ-FR-PIPAL`, **`-10.18%`** std `ColorVideoVDP`, **`-7.54%`** `LPIPS`, **`-6.66%`** zoom `ColorVideoVDP`, **`-6.37%`** `PSNR`, **`-4.29%`** `SSIM`, **`-2.52%`** `DISTS`); strictly dominates Fraunhofer **`VVC (H.266)` Intra** non-overlappingly on both `LPIPS` and `DISTS` across both corpora while halving `VVC`'s `Kodak24` `TOPIQ` gap (`+12.23% → +6.44%`, vs Stock `+25.12%`) and narrowing `CLIC` `SSIM` to `+3.97%`; flips `Kodak24` `AVIF` zoom `ColorVideoVDP` negative (**`-2.59%`**) while sweeping `AVIF` across all perceptual judges on `CLIC2021_valid`; and sweeps `JPEG XL` and `WebP` on every metric across both corpora.
   - **Container Metadata Preserved Bit-Exact:** `Display P3`, `Adobe RGB`, and `Camera RGB` ICC profiles (`100%` across `1,232` stress images, guarded from Canvas 2D sRGB stripping in Studio), straight-alpha RGBA, upright EXIF orientations (`1–8`), and Apple HDR Gain Maps.

2. **Audio (`OmniAudio-V7` — Native 48 kHz True Stereo I/O on Descript `DAC-44k` + `PG01` Cross-Hardware Rust `rANS`):**
   - Frozen **Descript `DAC-44k`** (Kumar et al., NeurIPS 2023 Spotlight, MIT license; internal `44.1 kHz` core polyphase-resampled to/from `48 kHz` stereo) + adaptive per-frame Mid/Side variable-rate RVQ with Bark psychoacoustic masking + **`23.18M` `BiHierAudioPriorV7`** 8-pass parallel bidirectional-hierarchical Transformer + **`PG01` phase-guarded exact-integer cross-hardware `constriction` Rust `rANS`** (`0 / 7,805` MPS/CPU/ONNX mismatches, `148.76 dB` PSNR) + **`8.00M` `OmniStereoFlowV7`** 2-step deterministic Rectified Conditional Flow (`0–6 kHz` cosine crossover taper + independent per-channel M/S energy gate, `36–38×` real-time).
   - **Verified Standard `N=30` 48 kHz Stereo RD (`5.1–62.4 kbps`) & Learned VBR v2 (`423K` params):**
     - **Learned VBR v2 (`OmniAudioV7VBRRouter`, `1.63 MB`):** Beats `OmniAudio-V7 CBR` by **`-13.44%` Audiobox PQ**, **`-7.19%` CLAP-FAD**, and **`-10.50%` SI-SDR** (peaking at **`PQ 6.2085 @ 8.87 kbps`**, exceeding full 18-book CBR `6.2018 @ 10.54 kbps` and `Raw DAC 2×9` `6.1901 @ 15.54 kbps`), and beats Heuristic VBR on `CLAP-FAD` (`-2.73%`) and `SI-SDR` (`-0.91%`).
     - **vs Standard Anchors:** Beats **`Opus`** by **`-74.88%` to `-75.10%` PQ**, **`-70.15%` to `-76.14%` MR-STFT**, **`-54.30%` to `-58.46%` CLAP-FAD**, and **`-49.27%` to `-50.51%` SI-SDR**; beats **Apple-decoded `xHE-AAC` (USAC)** by **`-75.90%` to `-78.09%` PQ** (`-81.17%` Side corr); beats **native Apple `HE-AAC v2`** by **`-78.48%` to `-81.62%` PQ**, **`-80.57%` to `-82.39%` CLAP-FAD**, and **`-68.75%` to `-77.27%` MR-STFT**; beats **`Raw DAC-44k`** by **`-52.07%` PQ** (`9.64 kbps` music, `-38.8%` smaller).

3. **Video (`OmniVideo-V5.4` — 3-Chunk `25f` Unfrozen Microsoft Research Asia `DCVC-UF HT-L` + Drift-Free Static Lock):**
   - **`120.54M` Microsoft Research Asia `DCVC-UF HT-L`** (CVPR 2026, `arXiv:2606.04410`, MIT license) unfrozen end-to-end across **3 consecutive chunks (`25f`)** (`1,600` steps on `2,032` open-world clips, balancing `ColorVideoVDP 30fps + Paused-JOD + MSE`, `gan_w=0.0`; eliminating 1-chunk `feature_adaptor_m` `18.96M` zero-gradient starvation and `V5.3`'s Paused-JOD/PSNR regression by `-27.68%` / `-13.07%`), paired with sparse 4×4 block-skip **`constriction` Rust `rANS`**, `2.80M` non-recursive `TemporalStaticLockRefinerV5.2`, `OmniImage-V5.5` keyframes, `OmniAudio-V7` 48 kHz stereo soundtracks, and BT.709 / 10-bit HDR metadata.
   - **Verified Official 96-Frame `UVG 7×1080p` & `MCL-JCV 6×1080p` BD-Rate:** **Perfect 6/6 sweep vs Fraunhofer `VVC (H.266)` Low-Delay** on UVG (**`-13.99%`** unseen `TOPIQ`, **`-9.58%`** 30 fps JOD, **`-6.44%`** PSNR, **`-5.34%`** SSIM, **`-4.54%`** LPIPS, **`-2.83%`** Paused-JOD) + beats **`VVC` Random-Access** on `30 fps JOD` (**`-8.21%`**); **perfect 6/6 sweep vs Low-Delay `SVT-AV1 v4.3.0`** on UVG (**`-43.03%`** TOPIQ, **`-37.52%`** SSIM, **`-36.90%`** Paused-JOD, **`-34.61%`** 30 fps JOD, **`-27.67%`** PSNR, **`-27.64%`** LPIPS; 5/6 on MCL-JCV) + beats **RA `SVT-AV1`** on unseen `TOPIQ` (**`-2.97%`**); **perfect 6/6 sweep vs `x265`** on UVG (`-0.15%` to `-39.65%`); and beats **Stock `DCVC-UF HT-L`** on 5/6 UVG (`-21.51%` JOD30, `-18.37%` TOPIQ, `-13.29%` Paused-JOD, `-9.35%` LPIPS, `-3.98%` SSIM; PSNR `+9.81%`, cut `-17.1 pp` vs `V5.3`) and `MCL-JCV` (`-18.68%` TOPIQ, `-18.38%` JOD30, `-12.78%` SSIM, `-12.31%` LPIPS, `-11.38%` Paused-JOD; **`-0.82%`** PSNR across `qp=24..60`, sweeping all 6/6). Controlled `1/2/3-chunk` unrolling isolates `feature_adaptor_m` grad `0.0000 → 0.6018 → 0.7810`, while an empirical `VVC RA vs LD` control isolates `-38.56%` PSNR / `-40.37%` LPIPS / `-33.92%` Paused-JOD purely to 32-frame bidirectional lookahead.

Supports common formats out of the box: `.jpg`, `.jpeg`, `.png`, `.webp`, `.avif`, `.heic`, `.heif`, `.gif`, `.bmp`, `.tiff`, `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`.

---

## Core Architecture (Production Runtime)

| Modality | Upstream Foundation (MIT License) | Training-Time System 2 Teachers (0 Runtime Cost) | Active Production Runtime Codec | Exact Entropy Coder | Container Metadata |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Image** | Microsoft Research Asia `PULSE-L` (`arXiv:2609.18602`, Sept 2026) | `ColorVideoVDP` (`ppd=24`), `DeepGazeIII`, `518px` `DINOv2-S/14` surprise, `1024px+` 1:1 `DISTS`/`LPIPS`, `PULSE DinoDiscriminator` (held-out eval: `TOPIQ-FR-PIPAL`) | `OmniImage-V5.5`: Unfrozen `17.74M` `PULSE-L` + 16-Iter 64-Bank `MetaPrior` (**`refiner=None`**, 0 VLM at runtime) + `24.5 MB` FP16 WebGPU encoder | Microsoft `PULSE` C++ `MLCodec_extensions_cpp` / pure-JS integer-CDF rANS | Display P3 / Adobe RGB / Camera RGB ICC, straight RGBA alpha, EXIF `1–8`, Apple HDR Gain Maps |
| **Audio** | Descript `DAC-44k` (Kumar et al., NeurIPS 2023) | Multi-res Mid/Side STFT + Mel-128 + `SongEval` / `MusicEval` weights (held-out eval: `Meta Audiobox Aesthetics` & `CLAP-FAD`) | `OmniAudio-V7`: Frozen `DAC-44k` (48 kHz I/O) + Adaptive M/S RVQ (shipping Heuristic VBR; `423K` Learned VBR v2 released) + `23.18M` `BiHierAudioPriorV7` + `8.00M` `0–6 kHz` `OmniStereoFlowV7` | **`PG01`** phase-guarded exact-integer `constriction` Rust `rANS` (`0 / 7,805` drift, `148.76 dB` PSNR) | Native 48 kHz true stereo / channel & sample-rate preservation |
| **Video** | Microsoft Research Asia `DCVC-UF HT-L` (CVPR 2026, `arXiv:2606.04410`) | 30 fps + paused `ColorVideoVDP` + `MSE` + dense `DINOv2` + 3-chunk (`25f`) `feature_adaptor_m` unroll (held-out eval: `TOPIQ-FR-PIPAL`) | `OmniVideo-V5.4`: 3-Chunk Unfrozen `120.54M` `DCVC-UF HT-L` + `2.80M` non-recursive `TemporalStaticLockRefinerV5.2` | Sparse 4×4 block-skip `constriction` Rust `rANS` (`uint16` PMFs) | BT.709 / 10-bit Dolby Vision & Apple HDR + `OmniAudio-V7` 48 kHz stereo |

---

## Unified 3-Knob Perceptual Presets (`omnicodec/presets.py`)

OmniCodec ships three unified per-modality operating points with **`Balanced`** as the default tier:

| Preset Tier | Per-Modality Quality (`Img / Aud / Vid`) | Typical Operating Rates & Verified Benchmarks | Perceptual Scope & Pilot Blind Findings |
| :--- | :---: | :--- | :--- |
| **`Maximum Compression`** | **`24 / 16 / 16`** | Images `~0.18–0.36 bpp` · Audio `~5.3–9.6 kbps` · Video `~509 kbps` median (720p `/eval`) | Aggressive compression tier. In `N=1` pilot trials at `q=16`: Images sweep matched-size WebP `10/10` (`p=0.001`), while close 4× inspection detects differences vs untouched Originals (`9/10` Turing Session 4 `p=0.011`; `16/20` Original in 4× zoom 2AFC `p=0.0059`). Audio tied untouched 48 kHz WAV `10–10` (`p=0.588`, `N=20`); `V5.2` video pilot was `6/8` Original (`p=0.145`, `N=8`). |
| **`Balanced` *(Default)*** | **`42 / 32 / 32`** | Stress audit (`q=32`, `2,190` files): Images `0.367 bpp` (`33.34 dB`, `0.0230` LPIPS, `9.00/10` zoom JOD) · Audio `7.01 kbps` (`10.16 dB` SI-SDR, `0.985` stereo corr) · Video `7.49×` (`33.54 dB`, `9.41/10` 30 fps JOD) | Everyday default calibrated for high perceptual fidelity across photos, documents, stereo music, speech, and HD video. |
| **`Highest Quality`** | **`75 / 55 / 65`** | Images `PULSE qp = 5–6` · Audio `~9.5–15 kbps` full-depth stereo · High-QP 1080p/4K video | Studio headroom tier for critical 4× pixel inspection, dense micro-textures, and archival workflows. |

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

## Standardized Community Benchmarks, Stress Audit & Live MUSHRA

Every architectural claim is gated by our **Three-Method Non-Circular Verification Protocol** documented in [`paper/OMNICODEC_PAPER.md`](paper/OMNICODEC_PAPER.md):

1. **Strict Train Judge ≠ Eval Judge Split:** Unseen `TOPIQ-FR-PIPAL` (1.13M human image ratings), `Meta Audiobox Aesthetics`, and `CLAP-FAD` are strictly held out of training.
2. **Standardized Community Matched-Rate Benchmarks (`benchmarks/results_standard_2026/*.json`):**

| Modality | Standard Benchmark / Protocol | Matched-Rate Anchors | Verified Results (PCHIP BD-Rate ↓ = Better) |
| :--- | :--- | :--- | :--- |
| **Images (`OmniImage-V5.5`)** | `Kodak24` (`N=24`) + `CLIC2021_valid` (`N=41`) GPU Matched-Rate (`PSNR`, `SSIM`, `LPIPS`, `DISTS`, `TOPIQ`, `CVVDP`) | Stock `PULSE-L`, `OmniImage-V5.4`, Fraunhofer **`VVC (H.266)` Intra**, `AVIF` (`libaom 3.8.2`), `JPEG XL`, `WebP` | **`14/14` clean sweep vs Stock `PULSE-L`**: Kodak `-17.78%` TOPIQ / `-6.40%` std / `-4.49%` DISTS / `-3.91%` zoom / `-2.97%` PSNR / `-0.80%` SSIM / `-0.49%` LPIPS; CLIC `-10.97%` TOPIQ / `-10.18%` std / `-7.54%` LPIPS / `-6.66%` zoom / `-6.37%` PSNR / `-4.29%` SSIM / `-2.52%` DISTS (`-16.85%` DISTS / `-10.38%` LPIPS vs `V5.4`); dominates **`VVC` Intra** on LPIPS/DISTS on both corpora (`Kodak` TOPIQ `+6.44%`, `CLIC` SSIM `+3.97%`); flips Kodak `AVIF` zoom `-2.59%` & sweeps CLIC `AVIF` perceptual judges (`-22.49%` SSIM, `-17.51%` TOPIQ, `-13.80%` std); sweeps `JXL` & `WebP` on every metric |
| **Audio (`OmniAudio-V7`)** | `N=30` 48 kHz Stereo (`Audiobox PQ`, `CLAP-FAD`, `SI-SDR`, `MR-STFT`, `M/S Side`) + **Learned VBR v2 (`423K`)** + **Live ITU-R BS.1534 MUSHRA (`/mushra`)** | `Opus 10–24k`, Apple-decoded **`xHE-AAC` (USAC)**, native Apple **`HE-AAC v2`**, `Raw DAC-44k`, `OmniAudio-V7 CBR` | **Learned VBR v2** beats CBR **`-13.44%` PQ / `-7.19%` FAD / `-10.50%` SI-SDR** (peak **`PQ 6.2085 @ 8.87 kbps`**), beats Heuristic VBR **`-2.73%` FAD / `-0.91%` SI-SDR**, and beats `Opus` **`-74.88%` PQ / `-70.15%` MR-STFT / `-54.30%` FAD / `-50.51%` SI-SDR**; beats Apple-decoded **`xHE-AAC`** **`-75.90%` to `-78.09%` PQ** (`-81.17%` Side corr) and native Apple **`HE-AAC v2`** **`-78.48%` to `-81.62%` PQ / `-80.57%` to `-82.39%` FAD / `-68.75%` to `-77.27%` MR-STFT**; `N >= 15` MUSHRA collecting live on `/mushra` |
| **Video (`OmniVideo-V5.4`)** | Official 96f `UVG 7×1080p` + `MCL-JCV 6×1080p` + **`1/2/3-Chunk` Unrolling Ablation** + Empirical **`VVC RA vs LD`** Control | **Fraunhofer `VVC (H.266)` LD & RA**, **Low-Delay `SVT-AV1 v4.3.0`**, `x265`, Stock `DCVC-UF HT-L`, `OmniVideo-V5.3`, RA `SVT-AV1` | **Perfect 6/6 UVG sweep vs `VVC` LD** (`-13.99%` TOPIQ, `-9.58%` JOD30, `-6.44%` PSNR, `-5.34%` SSIM, `-4.54%` LPIPS, `-2.83%` Paused-JOD) + beats **`VVC` RA** on `JOD30` (`-8.21%`); **perfect 6/6 UVG sweep vs LD `SVT-AV1 v4.3.0`** (`-43.03%` TOPIQ, `-37.52%` SSIM, `-36.90%` Paused-JOD, `-34.61%` JOD30, `-27.67%` PSNR, `-27.64%` LPIPS; 5/6 MCL-JCV) + beats **RA `SVT-AV1`** on `TOPIQ` (`-2.97%`); **6/6 vs `x265`**; beats **Stock `DCVC-UF`** on 5/6 UVG (`-21.51%` JOD30, `-18.37%` TOPIQ, `-13.29%` Paused-JOD) & `MCL-JCV` (6/6 on `qp=24..60`, `-0.82%` PSNR); beats `V5.3` `-27.68%` Paused-JOD / `-24.18%` JOD30; **`VVC RA vs LD`** control isolates `-38.56%` PSNR / `-40.37%` LPIPS / `-33.92%` Paused-JOD to 32f lookahead |

3. **2,190-Scenario Multi-Modality Stress Audit (`benchmarks/stress_audit_1000_colab.py --quality 32`):**
   - **Images (`1,232/1,232`, `0` errors):** `100%` bit-exact ICC, `0.367 bpp`, `0.0230` LPIPS, `33.34 dB` PSNR, `9.003/10` zoom JOD, `9.246/10` on `120` zero-shot ZH/JA/KO/receipts.
   - **Audio (`708/708`, `0` errors):** `7.01 kbps` mean, `SI-SDR 10.16 dB`, `log-spec L1 0.0767`, `0.9851` stereo correlation, `Audiobox PQ 6.106` (`ΔPQ -0.238`).
   - **Video (`249/250`, `1` ISO `reserved` MP4 color-tag bug caught & fixed with regression test):** `33.54 dB` PSNR / `0.9379` SSIM / `9.406/10` 30 fps JOD / `7.49×` ratio across `149` real HD clips.
4. **Unified Client-Side WebGPU Studio & Zero-PyTorch Runtime:**
   - **Web Studio (`/studio`) & Offline Player (`/player`):** Client-side WebGPU `PULSE-L` photo encoding (`24.5 MB` FP16 ONNX, pure-JS `rANS`) with automatic wide-gamut ICC/HDR/alpha guard, 3-modality offline `.omni` WebGPU/WASM decoding (Images + Audio + Video), and direct per-visitor Hugging Face ZeroGPU CORS (`evan1liu/omnicodec-studio`).
   - **Zero-PyTorch Offline CLI:** `adapters/native_player/omni-play decode photo.omni -o restored.png` (`95.05 dB` Image / `89.92 dB` Video / `148.76 dB` `PG01` Audio ONNX FP32; `11.66 MB` FP16 & `11.69 MB` CoreML `.mlpackage` Image decoder).
- **Links:** [omnicodec.org](https://omnicodec.org) · [Live Studio (`/studio`)](https://omnicodec.org/studio) · [Offline WebGPU Player (`/player`)](https://omnicodec.org/player) · [Blind Test (`/eval`)](https://omnicodec.org/eval) · [MUSHRA Study (`/mushra`)](https://omnicodec.org/mushra) · [Research Paper (`/paper`)](https://omnicodec.org/paper) · [IANA #1499931 Spec (`/spec`)](https://omnicodec.org/spec) · [Weights (`evan1liu/omnicodec-weights`)](https://huggingface.co/evan1liu/omnicodec-weights) · [Eval Dataset (`evan1liu/omnicodec-eval-public`)](https://huggingface.co/datasets/evan1liu/omnicodec-eval-public)
- **Automated Test Suite:** `OMNI_DISABLE_VLM=1 uv run pytest -v`

---

## Attribution & Architecture Scope

- **Upstream Foundations vs. Independent Contributions:** Base compression builds on MIT-licensed **Microsoft Research Asia `PULSE-L`** (`arXiv:2609.18602`), **Descript `DAC-44k`** (Kumar et al., NeurIPS 2023), and **Microsoft Research Asia `DCVC-UF HT-L`** (CVPR 2026, `arXiv:2606.04410`). Independent contributions—end-to-end unfrozen human/semantic distillation (`OmniImage-V5.5` `14/14` sweep, `OmniVideo-V5.4` 3-chunk `25f` `feature_adaptor_m` co-adaptation sweeping `VVC` LD 6/6), adaptive Mid/Side `BiHierAudioPriorV7` (`23.18M`) + `PG01` exact-integer cross-hardware Rust `rANS` + Learned VBR v2 (`423K`) + band-limited `OmniStereoFlowV7` (`8.00M`), non-recursive `TemporalStaticLockRefinerV5.2` (`2.80M`), unified `.omni` container with HDR/EXIF/ICC preservation, client-side WebGPU encoding/decoding, and the 336-criterion non-circular verification suite—are isolated via controlled ablations in [`paper/OMNICODEC_PAPER.md`](paper/OMNICODEC_PAPER.md).
- **Shared Codec Weights:** Like `libjpeg` or `dav1d`, neural codec weights are installed once per device; reported sizes are exact `.omni` wire/storage payload sizes compared against original input files and matched-rate codec anchors.

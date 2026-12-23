# OmniCodec (`.omni`)

> **One file format. One generalized neural codec per modality. Tunable high-compression to studio-fidelity neural coding across Images, 48 kHz Stereo Audio, and Video.**

> **Naming Disambiguation:** **OmniCodec (`.omni`)** is an independent open-source multi-modal `.omni` binary container and three-modality neural codec suite spanning Images (`OmniImage-V5.4`), 48 kHz Stereo Audio (`OmniAudio-V7`), and Video (`OmniVideo-V5.3`). It is **unrelated** to **[`ASLP-lab/OmniCodec`](https://github.com/ASLP-lab/OmniCodec)** (*"OmniCodec: Low Frame Rate Universal Audio Codec with Semantic–Acoustic Disentanglement"*, `arXiv:2603.20638`, March 2026, Northwestern Polytechnical University), which is an audio-only speech/music/SFX codec.

Traditional codecs (`JPEG`, `PNG`, `MP3`, `Opus`, `H.264`) rely on fixed hand-crafted transforms, while brittle category routers and hand-coded edge-case patches break on real-world hybrid media. Following the **Bitter Lesson**, **OmniCodec (`.omni`)** uses **zero category splitters, zero face/OCR detectors, and zero hand-coded edge-case hacks** — just **one generalized neural codec per modality** built atop permissively MIT-licensed upstream foundations, improved via **offline System 2 → System 1 human/semantic distillation** and **zero-drift integer entropy coding**:

1. **Images (`OmniImage-V5.4` — End-to-End Unfrozen `17.74M` Microsoft Research Asia `PULSE-L` + 64-Bank `MetaPrior`, `refiner=None`):**
   - All `17.74M` parameters (encoder + entropy model + decoder) of **Microsoft Research Asia `PULSE-L`** (`arXiv:2609.18602`, Sept 2026, MIT license) unfrozen end-to-end with `PULSE`'s `SOAP` optimizer (`weight_decay=0.0`) on `9,966` native `>=768px` crisp open-world photos, guided strictly during training by offline human & semantic teachers (**`ColorVideoVDP`** zoomed `ppd=24`, **`DeepGazeIII`** human eye-tracking, high-res `518px` dense **`DINOv2-S/14`** worst-patch surprise + self-supervised peak-sampled `128×128` local perceptual crops, unscaled `PULSE DinoDiscriminator`, RGB cross-channel color/contrast lock, and $\pi_1$-inspired structural-advantage crop weighting).
   - **Production runtime (`omnicodec/codecs/image_photo.py`):** Runs pure end-to-end fine-tuned `PULSE-L` with **`refiner=None`** (`0` runtime VLM overhead), viewing-acuity QP scaling, **Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` integer-CDF rANS**, and **client-side WebGPU photo encoding** (`24.5 MB` FP16 ONNX + pure-JS `PulseRansEncoder` / `.omni` packer).
   - **Verified Standard Matched-Rate BD-Rate (`Kodak24` `N=24` / `CLIC2021_valid` `N=41`):** vs Stock Microsoft `PULSE-L`: **`-10.53% / -4.04%`** unseen `TOPIQ-FR-PIPAL`, **`-5.12% / -4.76%`** std `ColorVideoVDP` (`ppd=60`), **`-1.73% / -1.66%`** zoom `ColorVideoVDP` (`ppd=24`), **`-1.91% / -2.42%`** `PSNR`, **`-0.53% / -2.03%`** `SSIM`; vs Fraunhofer **`VVC (H.266)` Intra**: **`-67.15%`** `CLIC` `LPIPS` (strictly dominating `Kodak` LPIPS/DISTS and `CLIC` DISTS); beats `AVIF` (`libaom 3.8.2`) across all perceptual judges on `CLIC2021_valid` and sweeps `JPEG XL` and `WebP` on every metric across both corpora.
   - **Container Metadata Preserved Bit-Exact:** `Display P3`, `Adobe RGB`, and `Camera RGB` ICC profiles (`100%` across `1,232` stress images, guarded from Canvas 2D sRGB stripping in Studio), straight-alpha RGBA, upright EXIF orientations (`1–8`), and Apple HDR Gain Maps.

2. **Audio (`OmniAudio-V7` — Native 48 kHz True Stereo I/O on Descript `DAC-44k` + `PG01` Cross-Hardware Rust `rANS`):**
   - Frozen **Descript `DAC-44k`** (Kumar et al., NeurIPS 2023 Spotlight, MIT license; internal `44.1 kHz` core polyphase-resampled to/from `48 kHz` stereo) + adaptive per-frame Mid/Side variable-rate RVQ with Bark psychoacoustic masking + **`23.18M` `BiHierAudioPriorV7`** 8-pass parallel bidirectional-hierarchical Transformer + **`PG01` phase-guarded exact-integer cross-hardware `constriction` Rust `rANS`** (`0 / 7,805` MPS/CPU/ONNX mismatches, `148.76 dB` PSNR) + **`8.00M` `OmniStereoFlowV7`** 2-step deterministic Rectified Conditional Flow (`0–6 kHz` cosine crossover taper + independent per-channel M/S energy gate, `36–38×` real-time).
   - **Verified Standard `N=30` 48 kHz Stereo RD (`5.1–62.4 kbps`) & Learned VBR v2 (`423K` params):**
     - **Learned VBR v2 (`OmniAudioV7VBRRouter`, `1.63 MB`):** Beats `OmniAudio-V7 CBR` by **`-13.44%` Audiobox PQ**, **`-7.19%` CLAP-FAD**, and **`-10.50%` SI-SDR** (peaking at **`PQ 6.2085 @ 8.87 kbps`**, exceeding full 18-book CBR `6.2018 @ 10.54 kbps` and `Raw DAC 2×9` `6.1901 @ 15.54 kbps`), and beats Heuristic VBR on `CLAP-FAD` (`-2.73%`) and `SI-SDR` (`-0.91%`).
     - **vs Standard Anchors:** Beats **`Opus`** by **`-74.88%` to `-75.10%` PQ**, **`-70.15%` to `-76.14%` MR-STFT**, **`-54.30%` to `-58.46%` CLAP-FAD**, and **`-49.27%` to `-50.51%` SI-SDR**; beats **Apple-decoded `xHE-AAC` (USAC)** by **`-75.90%` to `-78.09%` PQ** (`-81.17%` Side corr); beats **native Apple `HE-AAC v2`** by **`-78.48%` to `-81.62%` PQ**, **`-80.57%` to `-82.39%` CLAP-FAD**, and **`-68.75%` to `-77.27%` MR-STFT**; beats **`Raw DAC-44k`** by **`-52.07%` PQ** (`9.64 kbps` music, `-38.8%` smaller).

3. **Video (`OmniVideo-V5.3` — Multi-Chunk Unfrozen Microsoft Research Asia `DCVC-UF HT-L` + Drift-Free Static Lock):**
   - **`120.54M` Microsoft Research Asia `DCVC-UF HT-L`** (CVPR 2026, `arXiv:2606.04410`, MIT license) unfrozen end-to-end across consecutive chunks (`Chunk 0 → feature_adaptor_m → Chunk 1`, eliminating 1-chunk `feature_adaptor_m` `18.96M` zero-gradient starvation), paired with sparse 4×4 block-skip **`constriction` Rust `rANS`**, `2.80M` non-recursive `TemporalStaticLockRefinerV5.2`, `OmniImage-V5.4` keyframes, `OmniAudio-V7` 48 kHz stereo soundtracks, and BT.709 / 10-bit HDR metadata.
   - **Verified Official 96-Frame `UVG 7×1080p` & `MCL-JCV 6×1080p` BD-Rate:** Sweeps **Low-Delay `SVT-AV1 v4.3.0`** across **all 6/6 UVG metrics** (`-41.77%` LPIPS, `-32.60%` TOPIQ, `-30.16%` SSIM, `-25.98%` PSNR, `-20.97%` Paused JOD, `-20.44%` 30 fps JOD; MCL-JCV `-18.20%` TOPIQ, `-15.51%` SSIM, `-12.99%` LPIPS, `-3.92%` 30 fps JOD), sweeps **`x265`** across **all 6/6 UVG metrics** (`-14.42%` to `-31.61%`), beats **Low-Delay Fraunhofer `VVC (H.266)`** on UVG `LPIPS` (`-23.94%`), `PSNR` (`-4.36%`), and `TOPIQ` (`-0.29%`), and improves perceptual RD over Stock `DCVC-UF HT-L` (`-26.16% / -11.97%` LPIPS, `-4.59% / -12.69%` TOPIQ, `-0.75% / -5.65%` 30 fps JOD). Controlled `1/2/3-chunk` unrolling isolates `feature_adaptor_m` grad `0.0000 → 0.6018 → 0.7810` with monotonic UVG gains (`-37.25%` LPIPS at 3 chunks), while an empirical `VVC RA vs LD` control isolates `-38.56%` PSNR / `-40.37%` LPIPS / `-33.92%` Paused JOD purely to 32-frame bidirectional lookahead.

Supports common formats out of the box: `.jpg`, `.jpeg`, `.png`, `.webp`, `.avif`, `.heic`, `.heif`, `.gif`, `.bmp`, `.tiff`, `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`.

---

## Core Architecture (Production Runtime)

| Modality | Upstream Foundation (MIT License) | Training-Time System 2 Teachers (0 Runtime Cost) | Active Production Runtime Codec | Exact Entropy Coder | Container Metadata |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Image** | Microsoft Research Asia `PULSE-L` (`arXiv:2609.18602`, Sept 2026) | `ColorVideoVDP` (`ppd=24`), `DeepGazeIII`, `518px` `DINOv2-S/14` surprise, `PULSE DinoDiscriminator` (held-out eval: `TOPIQ-FR-PIPAL`) | `OmniImage-V5.4`: Unfrozen `17.74M` `PULSE-L` + 64-Bank `MetaPrior` (**`refiner=None`**, 0 VLM at runtime) + `24.5 MB` FP16 WebGPU encoder | Microsoft `PULSE` C++ `MLCodec_extensions_cpp` / pure-JS integer-CDF rANS | Display P3 / Adobe RGB / Camera RGB ICC, straight RGBA alpha, EXIF `1–8`, Apple HDR Gain Maps |
| **Audio** | Descript `DAC-44k` (Kumar et al., NeurIPS 2023) | Multi-res Mid/Side STFT + Mel-128 + `SongEval` / `MusicEval` weights (held-out eval: `Meta Audiobox Aesthetics` & `CLAP-FAD`) | `OmniAudio-V7`: Frozen `DAC-44k` (48 kHz I/O) + Adaptive M/S RVQ (shipping Heuristic VBR; `423K` Learned VBR v2 released) + `23.18M` `BiHierAudioPriorV7` + `8.00M` `0–6 kHz` `OmniStereoFlowV7` | **`PG01`** phase-guarded exact-integer `constriction` Rust `rANS` (`0 / 7,805` drift, `148.76 dB` PSNR) | Native 48 kHz true stereo / channel & sample-rate preservation |
| **Video** | Microsoft Research Asia `DCVC-UF HT-L` (CVPR 2026, `arXiv:2606.04410`) | 30 fps spatiotemporal `ColorVideoVDP` + dense `DINOv2` + multi-chunk `feature_adaptor_m` unroll (held-out eval: `TOPIQ-FR-PIPAL`) | `OmniVideo-V5.3`: Unfrozen `120.54M` `DCVC-UF HT-L` + `2.80M` non-recursive `TemporalStaticLockRefinerV5.2` | Sparse 4×4 block-skip `constriction` Rust `rANS` (`uint16` PMFs) | BT.709 / 10-bit Dolby Vision & Apple HDR + `OmniAudio-V7` 48 kHz stereo |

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
| **Images** | `Kodak24` (`N=24`) + `CLIC2021_valid` (`N=41`) GPU Matched-Rate (`PSNR`, `SSIM`, `LPIPS`, `DISTS`, `TOPIQ`, `CVVDP`) | Stock `PULSE-L`, Fraunhofer **`VVC (H.266)` Intra**, `AVIF` (`libaom 3.8.2`), `JPEG XL`, `WebP` | vs Stock `PULSE-L`: **`-10.53% / -4.04%`** TOPIQ, **`-5.12% / -4.76%`** std JOD, **`-1.73% / -1.66%`** zoom JOD, **`-1.91% / -2.42%`** PSNR, **`-0.53% / -2.03%`** SSIM; vs **`VVC` Intra**: **`-67.15%`** CLIC LPIPS & dominates Kodak LPIPS/DISTS and CLIC DISTS (`+51–55%` MSE PSNR per Blau & Michaeli); vs `AVIF` on CLIC: **`-19.09%`** SSIM / **`-14.19%`** TOPIQ / **`-7.84%`** std JOD; sweeps `JXL` & `WebP` on every metric |
| **Audio** | `N=30` 48 kHz Stereo (`Audiobox PQ`, `CLAP-FAD`, `SI-SDR`, `MR-STFT`, `M/S Side`) + **Learned VBR v2 (`423K`)** + **Live ITU-R BS.1534 MUSHRA (`/mushra`)** | `Opus 10–24k`, Apple-decoded **`xHE-AAC` (USAC)**, native Apple **`HE-AAC v2`**, `Raw DAC-44k`, `OmniAudio-V7 CBR` | **Learned VBR v2** beats CBR **`-13.44%` PQ / `-7.19%` FAD / `-10.50%` SI-SDR** (peak **`PQ 6.2085 @ 8.87 kbps`**), beats Heuristic VBR **`-2.73%` FAD / `-0.91%` SI-SDR**, and beats `Opus` **`-74.88%` PQ / `-70.15%` MR-STFT / `-54.30%` FAD / `-50.51%` SI-SDR**; beats Apple-decoded **`xHE-AAC`** **`-75.90%` to `-78.09%` PQ** (`-81.17%` Side corr) and native Apple **`HE-AAC v2`** **`-78.48%` to `-81.62%` PQ / `-80.57%` to `-82.39%` FAD / `-68.75%` to `-77.27%` MR-STFT**; `N >= 15` MUSHRA collecting live on `/mushra` |
| **Video** | Official 96f `UVG 7×1080p` + `MCL-JCV 6×1080p` + **`1/2/3-Chunk` Unrolling Ablation** + Empirical **`VVC RA vs LD`** Control | **Low-Delay `SVT-AV1 v4.3.0`**, **Fraunhofer `VVC (H.266)` LD & RA**, `x265`, Stock `DCVC-UF HT-L`, RA `SVT-AV1` | **Sweeps Low-Delay `SVT-AV1 v4.3.0` 6/6 on UVG** (`-41.77%` LPIPS, `-32.60%` TOPIQ, `-30.16%` SSIM, `-25.98%` PSNR, `-20.97%` Paused JOD, `-20.44%` 30 fps JOD; MCL-JCV `-18.20%` TOPIQ, `-15.51%` SSIM, `-12.99%` LPIPS, `-3.92%` 30 fps JOD); beats **`VVC` LD** on LPIPS (`-23.94%`), PSNR (`-4.36%`), TOPIQ (`-0.29%`); sweeps **`x265` 6/6 on UVG**; **`VVC RA vs LD`** control isolates `-38.56%` PSNR / `-40.37%` LPIPS / `-33.92%` Paused JOD to 32f bidirectional lookahead; `1/2/3-chunk` unroll proves `feature_adaptor_m` grad `0.0000 → 0.6018 → 0.7810` with monotonic UVG gains |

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

- **Upstream Foundations vs. Independent Contributions:** Base compression builds on MIT-licensed **Microsoft Research Asia `PULSE-L`** (`arXiv:2609.18602`), **Descript `DAC-44k`** (Kumar et al., NeurIPS 2023), and **Microsoft Research Asia `DCVC-UF HT-L`** (CVPR 2026, `arXiv:2606.04410`). Independent contributions—end-to-end unfrozen human/semantic distillation (`OmniImage-V5.4`, `OmniVideo-V5.3` multi-chunk `feature_adaptor_m` co-adaptation), adaptive Mid/Side `BiHierAudioPriorV7` (`23.18M`) + `PG01` exact-integer cross-hardware Rust `rANS` + Learned VBR v2 (`423K`) + band-limited `OmniStereoFlowV7` (`8.00M`), non-recursive `TemporalStaticLockRefinerV5.2` (`2.80M`), unified `.omni` container with HDR/EXIF/ICC preservation, client-side WebGPU encoding/decoding, and the 336-criterion non-circular verification suite—are isolated via controlled ablations in [`paper/OMNICODEC_PAPER.md`](paper/OMNICODEC_PAPER.md).
- **Shared Codec Weights:** Like `libjpeg` or `dav1d`, neural codec weights are installed once per device; reported sizes are exact `.omni` wire/storage payload sizes compared against original input files and matched-rate codec anchors.

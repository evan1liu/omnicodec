# OmniCodec (`.omni`)

> **One file format. One generalized neural codec per modality. Tunable high-compression to studio-fidelity neural coding across Images, 48 kHz Stereo Audio, and Video.**

> **Naming Disambiguation:** **OmniCodec (`.omni`)** is an independent open-source multi-modal `.omni` binary container and three-modality neural codec suite spanning Images (`OmniImage-V5.4`), 48 kHz Stereo Audio (`OmniAudio-V7`), and Video (`OmniVideo-V5.3`). It is **unrelated** to **[`ASLP-lab/OmniCodec`](https://github.com/ASLP-lab/OmniCodec)** (*"OmniCodec: Low Frame Rate Universal Audio Codec with Semantic–Acoustic Disentanglement"*, `arXiv:2603.20638`, March 2026, Northwestern Polytechnical University), which is an audio-only speech/music/SFX codec.

Traditional codecs (`JPEG`, `PNG`, `MP3`, `Opus`, `H.264`) rely on fixed hand-crafted transforms, while brittle category routers and hand-coded edge-case patches break on real-world hybrid media. Following the **Bitter Lesson**, **OmniCodec (`.omni`)** uses **zero category splitters, zero face/OCR detectors, and zero hand-coded edge-case hacks** — just **one generalized neural codec per modality** built atop permissively MIT-licensed upstream foundations, improved via **offline System 2 → System 1 human/semantic distillation** and **zero-drift integer entropy coding**:

1. **Images (`OmniImage-V5.4` — End-to-End Unfrozen `17.74M` Microsoft Research Asia `PULSE-L` + 64-Bank `MetaPrior`, `refiner=None`):**
   - All `17.74M` parameters (encoder + entropy model + decoder) of **Microsoft Research Asia `PULSE-L`** (`arXiv:2609.18602`, Sept 2026, MIT license) unfrozen end-to-end with `PULSE`'s `SOAP` optimizer (`weight_decay=0.0`) on `9,966` native `>=768px` crisp open-world photos, guided strictly during training by offline human & semantic teachers (**`ColorVideoVDP`** zoomed `ppd=24`, **`DeepGazeIII`** human eye-tracking, high-res `518px` dense **`DINOv2-S/14`** worst-patch surprise + self-supervised peak-sampled `128×128` local perceptual crops, unscaled `PULSE DinoDiscriminator`, RGB cross-channel color/contrast lock, and $\pi_1$-inspired structural-advantage crop weighting).
   - **Production runtime (`omnicodec/codecs/image_photo.py`):** Runs pure end-to-end fine-tuned `PULSE-L` with **`refiner=None`** (our earlier frozen-backbone `1.55M` `OmniImageRefinerV5` post-refiner is documented in the paper's ablations after E2E `V5.4` outperformed it), **zero runtime VLM overhead**, viewing-acuity QP scaling, and **Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` integer-CDF rANS entropy coder**.
   - **Verified delta vs Stock Microsoft `PULSE-L`:** `-5.14%` UNSEEN `TOPIQ-FR-PIPAL`, `-5.35%` `ColorVideoVDP JOD`, `-1.90%` `LPIPS`, `-1.86%` `PSNR` post-`MetaPrior` BD-Rate on Kodak24; `-10.9%` bpp at `qp=0` and `-27.5%` bpp on `24/24` Kodak24 at `qp=2` (`0.14–0.24s` encode on `12 MP`, `~15–25 ms` decode).
   - **Container Metadata Preserved Bit-Exact:** Display P3 / AdobeRGB ICC profiles, straight-alpha RGBA, upright EXIF orientations (`1–8`), and Apple HDR Gain Maps.

2. **Audio (`OmniAudio-V7` — Native 48 kHz True Stereo I/O on Descript `DAC-44k`):**
   - Frozen **Descript `DAC-44k`** (Kumar et al., NeurIPS 2023 Spotlight, MIT license; internal `44.1 kHz` core polyphase-resampled to/from `48 kHz` stereo) + Adaptive per-frame Mid/Side variable-rate RVQ with Bark psychoacoustic masking + **`23.18M` `BiHierAudioPriorV7`** 8-pass parallel bidirectional-hierarchical Transformer + vectorized Zero-Drift **`constriction` Rust `rANS` with deterministic `1/128`-quantized fp64 PMFs** (**`9.64 kbps`** mean stereo music, **`-38.8%` smaller** than raw `15.75 kbps` DAC, `~140×` smaller than uncompressed WAV).
   - Paired with **`8.00M` `OmniStereoFlowV7`** 2-step deterministic Rectified Conditional Flow (`0–6 kHz` cosine crossover taper + independent per-channel Mid/Side energy gate), beating raw `15.75 kbps` DAC on held-out **Meta Audiobox Aesthetics PQ** (`7.236` vs `7.220`), `CE`, and `CU` across 8 unseen tracks (`36–38×` real-time).

3. **Video (`OmniVideo-V5.3` — 2-Chunk Unfrozen Microsoft Research Asia `DCVC-UF HT-L` + Drift-Free Static Lock):**
   - **`120.54M` Microsoft Research Asia `DCVC-UF HT-L`** (CVPR 2026, `arXiv:2606.04410`, MIT license) unfrozen end-to-end across 2 consecutive chunks (`Chunk 0 → feature_adaptor_m → Chunk 1`, fixing single-chunk `feature_adaptor_m` zero-gradient starvation), paired with sparse 4×4 block-skip **`constriction` Rust `rANS`** (quantized fp64 PMFs), `2.80M` non-recursive `TemporalStaticLockRefinerV5.2`, `OmniImage-V5.4` keyframes, `OmniAudio-V7` 48 kHz stereo soundtracks, and BT.709 / 10-bit HDR metadata.
   - Achieves **`-21.39%` (8-clip 1080p standalone, `1,568` frames) / `-31.32%` (4-clip with `RefinerV5.2`) unseen `TOPIQ-FR-PIPAL` BD-Rate** and **`-22.85%` 30 fps `ColorVideoVDP` BD-Rate** over Stock Microsoft `DCVC-UF HT-L`, cutting 1080p bitrates **`-10.6%` to `-27.8%`** with zero long-horizon drift.

Supports common formats out of the box: `.jpg`, `.jpeg`, `.png`, `.webp`, `.avif`, `.heic`, `.heif`, `.gif`, `.bmp`, `.tiff`, `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`.

---

## Core Architecture (Production Reality)

| Modality | Upstream Foundation (MIT License) | Training-Time System 2 Teachers (0 Runtime Cost) | Active Production Runtime Codec | Exact Entropy Coder | Container Metadata |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Image** | Microsoft Research Asia `PULSE-L` (`arXiv:2609.18602`, Sept 2026) | `ColorVideoVDP` (`ppd=24`), `DeepGazeIII`, `518px` `DINOv2-S/14` surprise, `PULSE DinoDiscriminator` (held-out eval: `TOPIQ-FR-PIPAL`) | `OmniImage-V5.4`: Unfrozen `17.74M` `PULSE-L` + 64-Bank `MetaPrior` (**`refiner=None`**, 0 VLM at runtime) | Microsoft `PULSE` C++ `MLCodec_extensions_cpp` integer-CDF rANS | Display P3 ICC, straight RGBA alpha, EXIF `1–8`, Apple HDR Gain Maps |
| **Audio** | Descript `DAC-44k` (Kumar et al., NeurIPS 2023) | Multi-res Mid/Side STFT + Mel-128 + `SongEval` / `MusicEval` weights (held-out eval: `Meta Audiobox Aesthetics`) | `OmniAudio-V7`: Frozen `DAC-44k` (48 kHz I/O) + Adaptive M/S RVQ + `23.18M` `BiHierAudioPriorV7` + `8.00M` `0–6 kHz` `OmniStereoFlowV7` | `constriction` Rust `rANS` (deterministic `1/128`-quantized fp64 PMFs) | Native 48 kHz true stereo / channel & sample-rate preservation |
| **Video** | Microsoft Research Asia `DCVC-UF HT-L` (CVPR 2026, `arXiv:2606.04410`) | 30 fps spatiotemporal `ColorVideoVDP` + dense `DINOv2` + 2-chunk `feature_adaptor_m` unroll (held-out eval: `TOPIQ-FR-PIPAL`) | `OmniVideo-V5.3`: Unfrozen `120.54M` `DCVC-UF HT-L` + `2.80M` non-recursive `TemporalStaticLockRefinerV5.2` | Sparse 4×4 block-skip `constriction` Rust `rANS` (quantized fp64 PMFs) | BT.709 / 10-bit Dolby Vision & Apple HDR + `OmniAudio-V7` 48 kHz stereo |

---

## Operating Points & Honest Perceptual Trade-Offs

OmniCodec exposes three primary user operating points (`quality` `1–100`) rather than claiming a single universal "indistinguishable" tier:

| Preset (`quality`) | Typical Image Rate (`OmniImage-V5.4`) | Typical Audio Rate (`OmniAudio-V7`) | Typical Video Rate (`OmniVideo-V5.3`) | Honest Perceptual & Pilot Blind Findings |
| :--- | :--- | :--- | :--- | :--- |
| **`Maximum Compression` (`q = 16`)** | `~0.356 bpp` mean on `/eval` (`0.363 bpp` Kodak24; `0.07–0.87 bpp` across resolutions) | `~6.07 kbps` voice · `~9.64 kbps` stereo music | `~509 kbps` median (720p `/eval`) | **Aggressive compression tier.** In `N=1` author pilot trials: **Images** are *not* indistinguishable under close inspection (`9/10` live Turing Session 4 `p=0.011`; `16/20` Original preferred at 4× zoom 5 s pause `p=0.0059`), though `.omni` sweeps matched-size WebP `10/10` (`p=0.001`). **Audio** tied untouched 48 kHz WAV `10–10` (`p=0.588`, `N=20`). **Video** (`V5.2` pilot) showed `6/8` Original (`p=0.145`, underpowered `N=8`). |
| **`Balanced` (`q = 32`)** | `~0.367 bpp` across 1,232-file stress audit (`33.34 dB`, `0.0230` LPIPS, `9.00/10` zoom JOD) | `~7.01 kbps` mean across 708-clip stress audit (`10.16 dB` SI-SDR, `0.985` stereo corr) | `~7.49×` ratio across 149 real HD clips (`33.54 dB`, `0.9379` SSIM, `9.41/10` 30 fps JOD) | **Recommended everyday default** for high visual/audio fidelity across diverse real-world photos, documents, music, and HD video. |
| **`Highest Quality` (`q = 55`)** | Higher `PULSE` `qp = 4–6` (`~0.25–0.60+ bpp`) | `~13–15 kbps` full-depth `M9/S9` stereo | High-QP 1080p/4K headroom | **Studio headroom tier** for critical 4× pixel inspection, fine text/micro-textures, and archival workflows. |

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

## Non-Circular Verification, Stress Audit & Forthcoming Standard Benchmarks

Every architectural claim is gated by our **Three-Method Non-Circular Verification Protocol** documented in [`paper/OMNICODEC_PAPER.md`](paper/OMNICODEC_PAPER.md):

1. **Strict Train Judge ≠ Eval Judge Split:** Unseen `TOPIQ-FR-PIPAL` (1.13M human image ratings) and `Meta Audiobox Aesthetics` (audio PQ/PC/CE/CU) are strictly held out of training.
2. **336-Criterion Forensic Ablation Suite (`benchmarks/forensic_qc_all_modalities.py`):** `116` audio, `110` image, and `110` video orthogonal forensic measurements (`benchmarks/forensic100/`).
3. **`N = 1` Pilot Blind Human Evaluation (`/eval` — `478` Unique Public Stock Items):** Two blind protocols strictly against untouched Originals across `250` public stock photos, `180` unique audio tracks, and `48` scene-cut HD audiovisual clips (`Real or Compressed?` Turing test and strict forced-choice `Which Is Better?` 2AFC with synchronized `5.0 s` reset pause). All results reported so far are **single-observer (`N = 1`, author) pilot sessions** (Images `q=16`: `22/40` pooled Turing `p=0.318` / `9/10` Session 4 `p=0.011`, `16/20` Original preferred at 4× zoom `p=0.0059`, `10/10` vs exact same-KB WebP `p=0.001`; Stereo Audio `q=16`: `12/20` Turing `p=0.252`, `10–10` tie vs WAV `p=0.588`; Video `q=16` `V5.2`: `4/8` audiovisual Turing `p=0.637`, `6/8` Original 2AFC `p=0.145`).
4. **2,190-Scenario Multi-Modality Stress Audit (`benchmarks/stress_audit_1000_colab.py --quality 32`):**
   - **Images (`1,232/1,232`, `0` errors):** `100%` bit-exact ICC, `0.367 bpp`, `0.0230` LPIPS, `33.34 dB` PSNR, `9.003/10` zoom JOD, `9.246/10` on `120` zero-shot ZH/JA/KO/receipts.
   - **Audio (`708/708`, `0` errors):** `7.01 kbps` mean, `SI-SDR 10.16 dB`, `log-spec L1 0.0767`, `0.9851` stereo correlation, `Audiobox PQ 6.106` (`ΔPQ -0.238`). *(Note: an earlier uncalibrated `odaq_mushra_proxy` formula has been removed from `benchmarks/human_judges_2026.py`; genuine objective audio metrics are reported directly without synthetic MUSHRA numbers.)*
   - **Video (`249/250`, `1` ISO `reserved` MP4 color-tag bug caught & fixed with regression test):** `33.54 dB` PSNR / `0.9379` SSIM / `9.406/10` 30 fps JOD / `7.49×` ratio across `149` real HD clips.
5. **Forthcoming Standard Community Benchmarks & Multi-Listener MUSHRA (`paper/OMNICODEC_PAPER.md` §5.7):**

| Modality | Standard Benchmark / Protocol | Matched-Rate Anchors | Status |
| :--- | :--- | :--- | :--- |
| **Images** | `Kodak24` (`N=24`) + `CLIC2021_valid` (`N=41`) GPU Matched-Rate BD-Rate (`PSNR`, `SSIM`, `LPIPS`, `DISTS`, `TOPIQ`, `CVVDP JOD`) | Stock Microsoft `PULSE-L`, `AVIF` (`avifenc -s 6`), `JPEG XL` (`cjxl -e 7`), `WebP` | **Done (GPU judges):** vs Stock `PULSE-L` **`-10.53%` TOPIQ / `-5.12%` JOD** (Kodak24) & **`-4.76%` JOD / `-4.04%` TOPIQ / `-2.42%` PSNR** (CLIC2021); vs `AVIF` on CLIC **`-19.09%` SSIM / `-14.19%` TOPIQ / `-7.84%` JOD** + >3.2× smaller at better LPIPS/DISTS (`+19.2%` PSNR); beats `JXL` & `WebP` on every metric |
| **Audio** | `5.1–29.2 kbps` GPU Perceptual RD (`N=30`: `Audiobox PQ`, `CLAP-FAD`, `SI-SDR`, `MR-STFT`) + **Learned VBR** + **Live ITU-R BS.1534 MUSHRA (`/mushra`)** | `Opus 10–24k`, Apple `HE-AAC v2 20–24k`, Raw `DAC-44k 6–9b`, `OmniAudio-V7 CBR` | **Done (GPU judges + Learned VBR):** shipping V7 beats `Opus` by **`-75.1%` PQ / `-58.5%` CLAP-FAD / `-76.1%` MR-STFT** (`6.88 kbps` beats `Opus 24k` on PQ) & Raw `DAC-44k` by **`-52.1%` PQ / `-51.4%` CLAP-FAD**; new `423K` **Learned VBR Router** beats `CBR` (`-12.8%` SI-SDR, `-4.5%` PQ; `8.57 kbps` beats full `10.54 kbps` CBR) and cuts Heuristic VBR `MR-STFT` **`-34.0%`**; live `/mushra` collecting `N >= 15` |
| **Video** | `UVG 7×1080p` + `MCL-JCV 6×1080p` (`96f`) Matched-Rate BD-Rate (`PSNR`, `SSIM`, `LPIPS`, `TOPIQ`, `CVVDP 30fps`) | Stock Microsoft `DCVC-UF HT-L`, `x265 (medium)`, `SVT-AV1 v4.3.0 (p6 RA)` | **Done (GPU judges):** vs Stock `DCVC-UF`: **`-26.2%` LPIPS / `-4.6%` TOPIQ** (UVG) & **`-12.7%` TOPIQ / `-12.0%` LPIPS / `-5.7%` 30fps JOD / `-4.9%` SSIM** (MCL-JCV); beats **`x265` on every UVG metric** (`-14.4%` to `-31.6%`); edges RA `SVT-AV1` on UVG LPIPS (`-1.3%` / `-8.4%` ref) while bidirectional 32f `SVT-AV1` wins PSNR/JOD (`1/2/3-chunk` training ablation running) |

- **Website, Offline WebGPU Player & Live Studies:** [omnicodec.org](https://omnicodec.org) · [Offline WebGPU Player (`/player`)](https://omnicodec.org/player) · [Live Studio (`/studio`)](https://omnicodec.org/studio) · [Blind Test (`/eval`)](https://omnicodec.org/eval) · [MUSHRA Study (`/mushra`)](https://omnicodec.org/mushra) · [IANA #1499931 Spec (`/spec`)](https://omnicodec.org/spec)
- **Zero-PyTorch Offline CLI:** `adapters/native_player/omni-play decode photo.omni -o restored.png` (`95.05 dB` Image / `89.92 dB` Video / `93.33 dB` Audio ONNX FP32; `11.66 MB` FP16 & `11.69 MB` CoreML `.mlpackage` Image decoder)
- **Research Paper (including honest negative-results audit):** [`paper/OMNICODEC_PAPER.md`](paper/OMNICODEC_PAPER.md) · [omnicodec.org/paper](https://omnicodec.org/paper)
- **Trained Weights & Public Eval Datasets:** [`evan1liu/omnicodec-weights`](https://huggingface.co/evan1liu/omnicodec-weights) · [`evan1liu/omnicodec-eval-public`](https://huggingface.co/datasets/evan1liu/omnicodec-eval-public)
- **Automated Test Suite:** `OMNI_DISABLE_VLM=1 uv run pytest -v`

---

## Honest Attribution & Trade-Offs

- **Upstream Foundation Backbones vs. Independent Contributions:** Heavy base compression builds on **Microsoft Research Asia `PULSE-L`** (`arXiv:2609.18602`, MIT license), **Descript `DAC-44k`** (Kumar et al., NeurIPS 2023, MIT license), and **Microsoft Research Asia `DCVC-UF HT-L`** (CVPR 2026, `arXiv:2606.04410`, MIT license). Our independent contributions—end-to-end unfrozen human/semantic distillation (`OmniImage-V5.4`, `OmniVideo-V5.3` 2-chunk `feature_adaptor_m` co-adaptation), adaptive Mid/Side `BiHierAudioPriorV7` (`23.18M`) + `constriction` Rust `rANS` + band-limited `OmniStereoFlowV7` (`8.00M`), non-recursive `TemporalStaticLockRefinerV5.2` (`2.80M`), unified `.omni` container with HDR/EXIF/ICC preservation, and the 336-criterion non-circular verification suite—are isolated via controlled ablations in [`paper/OMNICODEC_PAPER.md`](paper/OMNICODEC_PAPER.md).
- **Shared Codec Weights:** Like `libjpeg` or `dav1d`, neural codec weights are installed once per device; reported sizes are exact `.omni` wire/storage payload sizes compared against original input files and matched/standard codec anchors.

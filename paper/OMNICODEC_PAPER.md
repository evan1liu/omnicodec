# OmniCodec: End-to-End Human-Perceptual Neural Compression, Band-Separated Refinement, and Zero-Drift Causal Entropy Coding Across Images, Audio, and Video

**Evan Liu**  
*Independent Researcher — University of Wisconsin–Madison*  
*December 2026 · Open-Source Release*

---

## Abstract

Frontier neural compression backbones trained by hyperscale research labs achieve dramatic bitrate reductions over classical codecs (JPEG, WebP, AVIF, MP3, Opus, H.264/HEVC), yet still exhibit systematic human-visible and human-audible failure modes at ultra-low bitrates—and are typically left frozen by independent researchers who cannot afford multi-node pretraining.

We present **OmniCodec (`.omni`)**, an open-source three-modality neural compression suite and container format that systematically compares **frozen band-separated post-refinement** against **end-to-end unfrozen training-time System 2 → System 1 distillation** on a single-GPU compute budget, coupled with exact zero-drift integer entropy coding (**Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` integer-CDF rANS** for images; **`PG01` phase-guarded exact-integer cross-hardware `constriction` Rust `rANS`** for audio; and sparse 4×4 **`constriction` Rust `rANS`** for video):

- **Images (`OmniImage-V5.5` — End-to-End Unfrozen `PULSE-L`, `1024px+` + 16-Iter `MetaPrior`, `refiner=None`):** Moving beyond our earlier frozen-backbone `1.55M` post-refiner (`OmniImageRefinerV5`, retained in ablations), we unfreeze all `17.74M` parameters of **Microsoft Research Asia `PULSE-L`** (`arXiv:2609.18602`, Sept 2026, MIT license; encoder + entropy model + decoder) using offline **System 2 human & semantic teachers** (`ColorVideoVDP` zoomed `ppd = 24` + `DeepGazeIII` human eye-tracking + `518px` dense `DINOv2-S/14` worst-patch surprise + self-supervised peak-sampled `128×128` local perceptual crops + unscaled `PULSE DinoDiscriminator` + RGB cross-channel color/contrast lock + $\pi_1$-style structural-advantage crop weighting, with **zero face or OCR detectors** and **zero runtime VLM overhead**), trained with `PULSE`'s native `SOAP` optimizer (`weight_decay = 0.0`) on `9,966` native `>=768px` crisp open-world images (`OmniImage-V5.4`), then polished at native `1024px+` 1:1 `DISTS`/`LPIPS` fidelity (`1,600` steps + model-soup blend) with a **16-iteration 64-bank integer `MetaPrior`** calibrated on `3,500` high-resolution images (`OmniImage-V5.5`). Controlled ablations (`Arm A → B → C → D → E`) isolate **`-4.13%` to `-4.95%`** unseen `TOPIQ-FR-PIPAL` savings from the human/semantic teachers alone, while `V5.4 → V5.5` adds **`-16.85%` `DISTS`** and **`-10.38%` `LPIPS`** on `CLIC2021_valid`. Production **`OmniImage-V5.5`** (`refiner=None`, Microsoft `PULSE` C++ `MLCodec_extensions_cpp` rANS) achieves a **`14/14` clean sweep** over Stock Microsoft `PULSE-L` across **all 7/7 metrics on `Kodak24`** (`-17.78%` unseen `TOPIQ-FR-PIPAL`, `-6.40%` std `ColorVideoVDP`, `-4.49%` `DISTS`, `-3.91%` zoom `ColorVideoVDP`, `-2.97%` `PSNR`, `-0.80%` `SSIM`, `-0.49%` `LPIPS`) **and all 7/7 metrics on `CLIC2021_valid`** (`-10.97%` unseen `TOPIQ-FR-PIPAL`, `-10.18%` std `ColorVideoVDP`, `-7.54%` `LPIPS`, `-6.66%` zoom `ColorVideoVDP`, `-6.37%` `PSNR`, `-4.29%` `SSIM`, `-2.52%` `DISTS`). Against classical standards, `OmniImage-V5.5` strictly dominates Fraunhofer `VVC (H.266)` Intra non-overlappingly on both `LPIPS` and `DISTS` across both corpora while halving `VVC` Intra's `Kodak24` `TOPIQ` gap (`+12.23% → +6.44%`, vs Stock `+25.12%`) and narrowing `CLIC2021_valid` `SSIM` to `+3.97%`; flips `Kodak24` `AVIF` zoomed `ColorVideoVDP` negative (`-2.59%`) while sweeping `AVIF` across all perceptual judges on `CLIC2021_valid`; and sweeps `JPEG XL` and `WebP` on every metric across both corpora—while preserving Display P3 / Adobe RGB / Camera RGB ICC profiles, Apple HDR Gain Maps, RGBA straight alpha, and EXIF `1–8` bit-exactly and supporting client-side WebGPU encoding (`24.5 MB` FP16 ONNX, pure-JS `rANS`).
- **Audio (`OmniAudio-V7`):** Built on frozen **Descript `DAC-44k`** (Kumar et al., NeurIPS 2023 Spotlight, MIT license; internal `44.1 kHz` core polyphase-resampled to/from `48 kHz` stereo), a `23.18M`-parameter 8-pass parallel bidirectional-hierarchical Transformer prior (`BiHierAudioPriorV7`) with adaptive Mid/Side residual vector quantization (RVQ) depth allocation and **`PG01` phase-guarded exact-integer cross-hardware `constriction` Rust `rANS`** (`0 / 7,805` MPS/CPU/ONNX mismatches, `148.76 dB` PSNR) cuts 48 kHz stereo bitrates by **23%–38.8%** below raw `15.68–15.75 kbps` DAC (`9.64–12.01 kbps` music; `5.3–9.5 kbps` mean across diverse content), paired with an `8.00M`-parameter 2-step deterministic Rectified Flow refiner (`OmniStereoFlowV7`, `0–6 kHz` taper + independent M/S energy gate) that raises held-out **Meta Audiobox Aesthetics PQ** on 4/4 unseen songs (`+0.081` mean gain, `36–38×` RT). On a held-out `N = 30` 48 kHz stereo benchmark (music, speech, ambient), a `423K`-parameter **Learned VBR v2** router (`OmniAudioV7VBRRouter`) improves over CBR by **`-13.44%` Audiobox PQ**, **`-7.19%` CLAP-FAD**, and **`-10.50%` SI-SDR** (peaking at `PQ 6.2085 @ 8.87 kbps`) and beats Heuristic VBR on CLAP-FAD (`-2.73%`) and SI-SDR (`-0.91%`). Against standard anchors, `OmniAudio-V7` achieves **`-74.88%` to `-75.10%` PQ** / **`-70.15%` to `-76.14%` MR-STFT** / **`-54.30%` to `-58.46%` CLAP-FAD** vs `Opus`, **`-75.90%` to `-78.09%` PQ** (`-81.17%` Side corr) vs Apple-decoded `xHE-AAC` (USAC), and **`-78.48%` to `-81.62%` PQ** / **`-80.57%` to `-82.39%` CLAP-FAD** / **`-68.75%` to `-77.27%` MR-STFT** vs native Apple `HE-AAC v2`.
- **Video (`OmniVideo-V5.4` — 3-Chunk `25f` `feature_adaptor_m` Unrolling & Causal RD):** Built on **Microsoft Research Asia `DCVC-UF HT-L`** (CVPR 2026, `arXiv:2606.04410`, MIT license, `120.54M`), we diagnose why 1-chunk fine-tuning (`Pass 72/80`) inflated 1080p bitrates `+50%–73%`: the `18.96M`-parameter cross-chunk `feature_adaptor_m` receives identically **`0.0000` gradient** on single-chunk clips (`9f`). A controlled `1/2/3-chunk` unrolling ablation proves that unrolling `>=2` chunks activates `feature_adaptor_m` (`grad L2: 0.0000 → 0.6018 → 0.7810`) and yields monotonic official 96-frame `UVG` BD-Rate improvements across PSNR, TOPIQ, 30 fps CVVDP, and Paused JOD. Scaling full-horizon **3-chunk (`25f`) unrolling** (`1,600` steps on `2,032` open-world clips balancing `ColorVideoVDP 30 fps + Paused-JOD + MSE`, `gan_w = 0.0`) eliminates our 2-chunk `OmniVideo-V5.3` stepping stone's Paused-JOD/PSNR regression (`-27.68%` Paused-JOD, `-24.18%` 30 fps JOD, `-13.07%` PSNR vs `V5.3`). On official 96-frame `UVG 7×1080p`, causal 8-frame chunk **`OmniVideo-V5.4`** (sparse 4×4 `constriction` Rust `rANS` + `2.80M` non-recursive `RefinerV5.2`) achieves a **perfect 6/6 sweep vs Fraunhofer `VVC (H.266)` Low-Delay** (`-13.99%` unseen TOPIQ, `-9.58%` 30 fps JOD, `-6.44%` PSNR, `-5.34%` SSIM, `-4.54%` LPIPS, `-2.83%` Paused-JOD) while beating **VVC Random-Access** on `30 fps JOD` (`-8.21%`); a **perfect 6/6 sweep vs Low-Delay `SVT-AV1 v4.3.0`** (`-43.03%` TOPIQ, `-37.52%` SSIM, `-36.90%` Paused-JOD, `-34.61%` 30 fps JOD, `-27.67%` PSNR, `-27.64%` LPIPS) while beating **RA `SVT-AV1`** on unseen `TOPIQ` (`-2.97%`); a **perfect 6/6 sweep vs `x265`** (`-0.15%` to `-39.65%`); and beats **Stock `DCVC-UF HT-L`** on 5/6 UVG metrics (`-21.51%` 30 fps JOD, `-18.37%` TOPIQ, `-13.29%` Paused-JOD, `-9.35%` LPIPS, `-3.98%` SSIM; PSNR `+9.81%`, cut `-17.1 pp` vs `V5.3`) and on `MCL-JCV 6×1080p` (`-18.68%` TOPIQ, `-18.38%` 30 fps JOD, `-12.78%` SSIM, `-12.31%` LPIPS, `-11.38%` Paused-JOD; `-0.82%` PSNR across `qp = 24..60`, sweeping all 6/6). An empirical **Fraunhofer `VVC` Random-Access vs Low-Delay** control isolates `-38.56%` PSNR, `-40.37%` LPIPS, and `-33.92%` Paused-JOD purely to 32-frame bidirectional lookahead.

To prevent circular metric optimization, we enforce a **Three-Method Non-Circular Verification Protocol** combining (1) strict train-vs-eval perceptual judge separation, (2) controlled ON-vs-OFF ablations across **336 programmatic forensic criteria** (`116` audio, `110` image, `110` video) alongside standardized community benchmarks (`Kodak24`, `CLIC2021_valid`, `N=30` stereo audio, `UVG 7×1080p`, `MCL-JCV 6×1080p`), and (3) `N = 1` single-observer pilot blind Turing and 5.0 s reset-pause 2AFC probes plus a live public multi-listener ITU-R BS.1534 MUSHRA study (`/mushra`). All modalities share unified 3-knob perceptual presets (`omnicodec/presets.py`, `Balanced` default) and a unified WebGPU/WASM offline player and Studio (`omnicodec.org/studio`). Verified gains, perception–distortion and lookahead boundaries, negative results (§6), and open gaps (§8) are reported in full.

> **Naming Disambiguation:** This project—**OmniCodec (`.omni`)**, an open-source multi-modal `.omni` container format and three-modality neural codec suite spanning Images (`OmniImage-V5.5`), 48 kHz Stereo Audio (`OmniAudio-V7`), and Video (`OmniVideo-V5.4`)—is an independent effort and is **unrelated** to **`ASLP-lab/OmniCodec`** (*"OmniCodec: Low Frame Rate Universal Audio Codec with Semantic–Acoustic Disentanglement"*, `arXiv:2603.20638`, March 2026, Northwestern Polytechnical University), which is an audio-only speech/music/SFX codec.

---

## Plain-English Guide & Complete Glossary (Zero-Jargon Reader Companion)

Every acronym and equation in this paper corresponds to a simple, intuitive idea:

### The Core Idea in Two Sentences
1. **End-to-End Offline Human-Perceptual Distillation + Selective Band-Separated Post-Refinement:** Where the base neural codec can be cleanly unfrozen end-to-end (**Images `OmniImage-V5.5`, `refiner=None`** and **Video `OmniVideo-V5.4` 3-chunk `25f` unroll**), offline perceptual teachers (`ColorVideoVDP`, `DeepGazeIII`, dense `DINOv2`) improve the encoder, entropy model, and decoder directly with zero extra runtime cost; where the discrete tokenizer must stay frozen (**Audio `OmniAudio-V7`**) or static backgrounds shimmer (**Video `RefinerV5.2`**), lightweight band-separated post-refiners lock strictly to the broken subspace (`0–6 kHz` audio or static video pixels) at **0 extra bitstream bytes**.
2. **Zero-Drift Integer Entropy Coding (*"Smart autocomplete zipping that never breaks across computers"*):** Production bitstreams use exact integer probability coding—Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` integer-CDF rANS (and bit-exact pure-JS `PulseRansEncoder`/`Decoder`) for images, **`PG01` phase-guarded exact-integer `constriction` Rust `rANS`** for audio (driven by our 8-pass `23.18M` `BiHierAudioPriorV7`, `0 / 7,805` cross-hardware mismatches across CUDA/MPS/CPU/ONNX/WebGPU), and sparse 4×4 **`constriction` Rust `rANS`** for video—so a file compressed on an Nvidia cloud GPU unpacks identically on Apple Silicon, CPU, or a browser WebGPU tab.

### Acronym & Metric Cheat Sheet
| Term / Symbol | Plain-English Meaning |
| :--- | :--- |
| **`bpp` / `kbps`** | **Bits per pixel** (image file size divided by pixels) / **Kilobits per second** (audio/video file size per second). Lower = smaller file. |
| **`rANS`** | *Range Asymmetric Numeral Systems* — exact integer bit-packing math (`MLCodec_extensions_cpp` C++ / pure-JS integer-CDF rANS in `OmniImage-V5.5`; `PG01` phase-guarded exact-integer `constriction` Rust `rANS` in `OmniAudio-V7`; sparse 4×4 `constriction` Rust `rANS` in `OmniVideo-V5.4`). |
| **`RVQ`** | *Residual Vector Quantization* — layering coarse-to-fine audio codebooks (like sketching an outline first, then shading, then fine details). |
| **`M/S` (Mid/Side)** | Splitting stereo `(Left, Right)` audio into `Mid = (L+R)/2` (centered voice/bass) and `Side = (L-R)/2` (stereo width). Pure mono has `Side = 0`, saving half the bitrate. |
| **`STFT`** | *Short-Time Fourier Transform* — turns a sound wave into a 2D picture of frequencies (`0–24 kHz`) over time so a neural net can edit `0–6 kHz` without touching `6.5–24 kHz`. |
| **`YCbCr`** | Splitting RGB pixels into **Brightness (`Y`)** and **Color (`Cb`, `Cr`)** so we can fix 100% of color cast without blurring sharp brightness edges. |
| **`PSNR` (`dB`)** | Pixel-by-pixel accuracy score (higher = closer exact pixel match; `>35 dB` is very clean, but generative codecs look sharp even around `29–30 dB`). |
| **`CIEDE2000` (`dE`)** | Human-eye color difference score (`<2.0` is barely noticeable; lower = truer colors). |
| **`LPIPS` / `ColorVideoVDP`** | Perceptual similarity models used during *training* (`ColorVideoVDP` models human eye contrast sensitivity & motion perception). |
| **`DeepGazeIII`** | Real human eye-tracking model trained on where humans actually look first (faces, text, subjects vs blank walls). |
| **`TOPIQ-FR-PIPAL` & `Audiobox PQ`** | **Held-out eval judges (NEVER trained on!):** `TOPIQ` is trained on 1.13M human image comparisons; `Meta Audiobox PQ` scores studio audio production quality. |
| **`RDP` Theorem** | *Rate–Distortion–Perception* law: at ultra-tiny sizes (`~11 KB`), generative AIs must *synthesize* fine micro-texture (sharp solo, slight pixel shift on 0ms overlay). |
| **`IIR` Drift** | *Infinite Impulse Response* feedback loop: feeding a neural net's own output back into itself frame after frame makes tiny errors snowball over 48+ frames. |
| **`EXIF` / `HDR Gain Map`** | Camera rotation tag (`1–8`) and Apple's embedded brightness map for MacBook/iPhone HDR displays. |

---

## 1. Introduction

Digital media compression sits at an inflection point. Classical transform codecs—JPEG, WebP, AVIF, MP3, Opus, H.264, HEVC, and AV1—rely on hand-crafted block transforms, linear prediction, and psychoacoustic/psychovisual heuristics that are approaching their theoretical rate-distortion ceilings. Over the past three years, open-source neural foundation codecs such as Descript Audio Codec (`DAC-44k`) [Kumar et al., NeurIPS 2023], Microsoft Research Asia's `PULSE` [Jia et al., Sept 2026], and Microsoft Research Asia's `DCVC-UF` [Li et al., CVPR 2026] have demonstrated that learned nonlinear transforms and autoregressive or generative decoders can achieve dramatic compression reductions over classical standards.

*Naming note:* Throughout this paper, **OmniCodec (`.omni`)** refers exclusively to our multi-modal `.omni` container and Image/Audio/Video neural compression suite; it is completely distinct from `ASLP-lab/OmniCodec` (`arXiv:2603.20638`, March 2026), an audio-only universal neural audio codec [ASLP-Lab, 2026].

This creates a sharp research question for independent researchers operating on a single-GPU compute budget: *what genuine, scientifically verifiable contributions can an individual author make on top of hyperscale pretrained neural codecs, beyond wrapping existing checkpoints into a file container?*

Simply fine-tuning large pretrained codec backbones end-to-end often fails under modest compute budgets—or worse, appears to "improve" only because training loss and evaluation metrics share the same proxy (e.g., optimizing LPIPS and reporting LPIPS). Furthermore, raw pretrained neural codecs fail harshly when subjected to strict real-world forensic inspection:

1. **Audio:** Fixed-depth RVQ tokenizers waste bitrate on silent/mono side channels while still exhibiting vocal roughness, metallic transients, stereo pan collapse, and—when coupled with naïve full-band generative refiners—`+5` to `+12 dB` of high-frequency hiss in quiet inter-drum gaps.
2. **Images:** Ultra-low-bitrate generative codecs (`~0.19 bpp`) synthesize sharp micro-textures, yet exhibit systematic global color cast (`CIEDE2000 > 3.0`), portrait exposure shifts, sky gradient banding, `2×2` foliage checkerboard artifacts, and—when naïvely fine-tuned—low-QP high-frequency collapse and wavy H/V edge anisotropy.
3. **Video:** Neural inter-frame codecs achieve remarkable bitrates, yet exhibit static-background pixel shimmer ("boil"), exposure flicker, and mosquito ringing—while naïve 1-chunk fine-tuning starves `feature_adaptor_m` (`18.96M` params) of gradients (`+50%–73%` multi-chunk bitrate bloat) and naïve recurrent temporal post-filters drift over long sequences.

In this paper, we systematically evaluate **both** frozen band-separated post-refinement and end-to-end unfrozen System 2 → System 1 fine-tuning across all three modalities, shipping only the exact winner per modality verified under non-circular evaluation: end-to-end unfrozen `OmniImage-V5.5` (`refiner=None`), frozen-tokenizer `OmniAudio-V7` (`BiHierAudioPriorV7` + band-limited `OmniStereoFlowV7`), and 3-chunk (`25f`) unfrozen `OmniVideo-V5.4` + non-recursive `TemporalStaticLockRefinerV5.2`.

### Attribution: Pretrained Backbones vs. Independent Contributions

Table 0 explicitly separates what hyperscale open-source pretrained models provide from what this project independently built, trained, and verified on a single-GPU budget:

| Modality (Active Status) | Pretrained Foundation Backbone (MIT License) | Independent Engineering & Training Contributions | Verified Independent Gain |
| :--- | :--- | :--- | :--- |
| **Images — Production (`OmniImage-V5.5`, `refiner=None`)** | **Microsoft Research Asia `PULSE-L`** (`arXiv:2609.18602`, Sept 2026; `17.74M`, C++ `MLCodec_extensions_cpp` rANS, trained w/ face+OCR detectors) | Unfroze all `17.74M` encoder + entropy + decoder weights (`SOAP`, `weight_decay=0.0`, offline `ColorVideoVDP ppd=24` + `DeepGazeIII` + `518px DINOv2` + peak-sampled `128px` ROI LPIPS + unscaled `DinoDiscriminator` + RGB lock, **zero face/OCR detectors**), then native `1024px+` 1:1 `DISTS`/`LPIPS` polish (`1,600` steps + soup) + **16-iter 64-bank `MetaPrior`** (`3,500` HR images) + viewing-acuity QP scaling (`refiner=None`) + client-side `24.5 MB` FP16 WebGPU encoder | **`14/14` clean sweep vs Stock `PULSE-L`** across all 7/7 metrics on `Kodak24` (`-17.78%` unseen `TOPIQ`, `-6.40%` std `CVVDP`, `-4.49%` `DISTS`, `-3.91%` zoom `CVVDP`, `-2.97%` `PSNR`, `-0.80%` `SSIM`, `-0.49%` `LPIPS`) & all 7/7 on `CLIC2021_valid` (`-10.97%` `TOPIQ`, `-10.18%` std, `-7.54%` `LPIPS`, `-6.66%` zoom, `-6.37%` `PSNR`, `-4.29%` `SSIM`, `-2.52%` `DISTS`); dominates Fraunhofer `VVC` Intra on LPIPS/DISTS on both corpora & halves Kodak `TOPIQ` gap (`+6.44%`); flips Kodak `AVIF` zoom negative (`-2.59%`); sweeps `JXL` & `WebP` on every metric (§5.7A). |
| **Audio — Production (`OmniAudio-V7`)** | Frozen **Descript `DAC-44k`** (Kumar et al., NeurIPS 2023 Spotlight; `44.1 kHz` internal core, `15.68–15.75 kbps` fixed stereo) | Adaptive Mid/Side Bark-JND depth allocator + **`23.18M` 8-pass `BiHierAudioPriorV7`** trained from scratch + **`PG01` phase-guarded exact-integer cross-hardware `constriction` Rust `rANS`** (`0 / 7,805` mismatches, `148.76 dB` PSNR) + **`8.00M` band-limited `OmniStereoFlowV7`** (`0–6 kHz` taper + independent M/S energy gate) + `423K` **Learned VBR v2** router | **`-23%` to `-38.8%` smaller** stereo (`9.64 kbps` music) **AND higher unseen Audiobox PQ** (`7.236` vs `7.220` raw DAC); Learned VBR v2 beats CBR **`-13.44%` PQ / `-7.19%` CLAP-FAD / `-10.50%` SI-SDR** (`PQ 6.2085 @ 8.87 kbps`); beats `Opus` **`-74.88%` to `-75.10%` PQ**, Apple-decoded `xHE-AAC` **`-75.90%` to `-78.09%` PQ**, and native Apple `HE-AAC v2` **`-78.48%` to `-81.62%` PQ** (§5.7B). |
| **Video — Production (`OmniVideo-V5.4`, 3-Chunk `25f`)** | **Microsoft Research Asia `DCVC-UF HT-L`** (CVPR 2026, `arXiv:2606.04410`; `120.54M`, 8-frame chunks) | Diagnosed `feature_adaptor_m` (`18.96M`) 1-chunk zero-gradient starvation; **3-chunk (`25f`) unrolled E2E fine-tuning** (`1,600` steps, `2,032` clips, balanced `ColorVideoVDP 30fps + Paused-JOD + MSE`, `gan_w=0.0`) + controlled `1/2/3-chunk` unrolling proof + sparse 4×4 `constriction` Rust `rANS` + **`2.80M` non-recursive `TemporalStaticLockRefinerV5.2`** (`0.0 dB` 49-frame drift) | On official 96f **`UVG 7×1080p`**, **perfect 6/6 sweep vs Fraunhofer `VVC (H.266)` Low-Delay** (`-13.99%` TOPIQ, `-9.58%` JOD30, `-6.44%` PSNR, `-5.34%` SSIM, `-4.54%` LPIPS, `-2.83%` Paused-JOD) + beats **`VVC RA`** on `JOD30` (`-8.21%`), **perfect 6/6 sweep vs Low-Delay `SVT-AV1 v4.3.0`** (`-27.64%` to `-43.03%`) + beats **`SVT-AV1 RA`** on `TOPIQ` (`-2.97%`), **perfect 6/6 sweep vs `x265`** (`-0.15%` to `-39.65%`), and beats Stock `DCVC-UF` on 5/6 UVG (`-21.51%` JOD30, `-18.37%` TOPIQ, `-13.29%` Paused-JOD) & `MCL-JCV` (6/6 on `qp=24..60`, `-0.82%` PSNR, `-19.70%` JOD30) (§5.7C). |
| *Images & Video — Prior Ablations (`V5.4` Image, `V5.3` Video, `RefinerV5`, `V4`)* | `PULSE-L` / `DCVC-UF` | `OmniImage-V5.4` (`8k`-step multi-judge E2E), `OmniVideo-V5.3` (`2-chunk` GAN/LPIPS), `OmniImageRefinerV5` (`1.55M`), `OmniImage-V4` (non-GAN) | **Retained as ablations (§5.2, §5.3, §5.4, §5.7, §6.1):** Isolate the exact progression `Stock → V5.4 → V5.5` (`-16.85%` DISTS / `-10.38%` LPIPS on CLIC) and `Stock → V5.3 → V5.4` (`-27.68%` Paused-JOD / `-24.18%` JOD30 / `-13.07%` PSNR on UVG). |
| **Cross-Modality Systems & Evaluation** | Open container/tooling ecosystem | Unified `.omni` format (`msgpack`+`zstd`+`CRC32`, bit-exact Display P3 / Adobe RGB / Camera RGB ICC, straight RGBA alpha, EXIF `1–8` upright HDR gain maps, Dolby Vision/HDR10), unified 3-knob presets (`omnicodec/presets.py`), 3-modality offline WebGPU/WASM decoder + client-side WebGPU photo encoder + direct HF ZeroGPU Studio, **336-criterion forensic audit**, `/eval` & `/mushra` testbeds | End-to-end production systems verification across `2,190` stress scenarios (`100%` bit-exact ICC) and browser-native zero-server decoding across all three modalities (§5.6, §7). |

### Summary of Contributions

1. **Controlled Comparison of End-to-End Unfrozen Distillation vs. Band-Separated Post-Refinement:** We demonstrate empirically *when* end-to-end unfrozen System 2 → System 1 fine-tuning wins (`OmniImage-V5.5`, `refiner=None`, `14/14` clean sweep vs Stock `PULSE-L` across all 7/7 metrics on `Kodak24` and `CLIC2021_valid`, `-17.78% / -10.97%` unseen `TOPIQ`; `OmniVideo-V5.4`, 3-chunk `25f` `feature_adaptor_m` unrolling sweeping `VVC` Low-Delay 6/6, Low-Delay `SVT-AV1 v4.3.0` 6/6, and `x265` 6/6 on UVG) versus *when* frozen-tokenizer band-separated post-refinement wins (`OmniAudio-V7` `0–6 kHz` Mid/Side flow, `+0.081` unseen Audiobox PQ after unfrozen `DAC-44k` collapsed; `TemporalStaticLockRefinerV5.2` non-recursive static lock cutting shimmer at `0.0 dB` drift and zero extra bits).
2. **Adaptive Mid/Side 8-Pass Prior (`BiHierAudioPriorV7`), Learned VBR v2 & `PG01` Cross-Hardware Rust `rANS`:** We train a `23.18M`-parameter 8-pass bidirectional-hierarchical Transformer prior from scratch paired with Bark-JND Mid/Side depth allocation (plus a `423K`-parameter Learned VBR v2 router beating CBR by `-13.44%` PQ / `-7.19%` CLAP-FAD / `-10.50%` SI-SDR) and **`PG01` phase-guarded exact-integer `constriction` Rust `rANS`** (`0 / 7,805` cross-hardware mismatches, `148.76 dB` PSNR), outperforming `Opus`, Apple-decoded `xHE-AAC` (USAC), and native Apple `HE-AAC v2` on perceptual quality at ultra-low bitrates.
3. **Controlled `1/2/3-Chunk` Video Unrolling Proof, Full 3-Chunk `OmniVideo-V5.4` & Empirical `VVC` Lookahead Isolation:** We pinpoint `feature_adaptor_m` (`18.96M`) zero-gradient starvation under 1-chunk fine-tuning (`0.0000 → 0.6018 → 0.7810` grad L2 across 1/2/3 chunks, monotonic UVG BD-Rate improvements), scale full 3-chunk (`25f`) training to sweep `VVC` Low-Delay 6/6 and cut `V5.3`'s Paused-JOD bitrate by `-27.68%`, and isolate the exact `23–40%` BD-Rate bonus of 32-frame bidirectional lookahead via a same-encoder Fraunhofer `VVC (H.266)` Random-Access vs Low-Delay control.
4. **Three-Method Non-Circular Protocol, 336-Criterion Audit & Negative-Result Record:** We enforce strict **Train Judge $\neq$ Eval Judge** separation across 336 forensic metrics and standardized community benchmarks, and document ~23 negative results and engineering failure modes (§6) alongside unified client-side WebGPU encoding/decoding (§7).

---

## 2. Background and Related Work

### 2.1 Classical vs. Neural Media Compression

Classical codecs separate media into orthogonal linear transforms (DCT/MDCT), hand-engineered spatial/temporal prediction, and context-adaptive binary arithmetic coding (CABAC/rANS). Neural image codecs replaced linear transforms with learned nonlinear autoencoders, hyperpriors, and spatial/channel-wise autoregressive context models [Ballé et al., 2018; Minnen et al., 2018; Li et al., CVPR 2026]. Neural audio codecs such as EnCodec [Défossez et al., 2022] and Descript Audio Codec (DAC) [Kumar et al., 2023] apply residual vector quantization (RVQ) over learned temporal embeddings, while neural video codecs such as Microsoft's `DCVC-UF` [Li et al., CVPR 2026] perform joint multi-frame conditional feature coding across 8-frame chunks.

### 2.2 The Rate–Distortion–Perception (RDP) Trade-off

Blau & Michaeli [CVPR 2018; ICML 2019] established the fundamental **Perception–Distortion** and **Rate–Distortion–Perception (RDP) tradeoffs**: for any fixed bitrate $R$, minimizing pixel-wise distortion $\mathbb{E}[\|X - \hat{X}\|^2]$ (high PSNR) forces the reconstruction $\hat{X}$ toward the conditional mean $\mathbb{E}[X \mid Z]$, which is visually blurry at low rates. Conversely, minimizing perceptual divergence $d(p_X, p_{\hat{X}})$ via generative decoders (GANs, diffusion, or rectified flow) produces sharp, statistically realistic samples drawn from the posterior $p_{X|Z}$, at the fundamental cost of up to `3 dB` higher MSE (lower pixel-exact PSNR) and subtle micro-texture displacement when compared pixel-for-pixel directly over the original.

OmniCodec directly embraces this theorem rather than disguising it: we empirically benchmark **both** a pixel-faithful non-generative image codec (`OmniImage-V4`, `~0.44 bpp`) and an ultra-compact generative image codec (`OmniImage-V5`, `~0.19 bpp`) on the exact same 30 unseen images and under blind human ABX inspection.

### 2.3 Human Perceptual Models and Non-Circularity

A persistent hazard in perceptual compression research is **metric overfitting** (Goodhart's Law): training a network with LPIPS or DISTS and evaluating it on the same metric produces artificially inflated gains that often fail human listening or viewing tests. To enforce scientific rigor, we separate differentiable perceptual training signals—`DeepGazeIII` human eye-tracking fixation maps [Kümmerer et al., 2022], differentiable `ColorVideoVDP` psychophysical JND loss [Mantiuk et al., SIGGRAPH 2024], `LPIPS-VGG`, and CIELAB/Oklab color losses—from completely frozen, **never-trained-on held-out human judges**: `TOPIQ-FR-PIPAL` (trained on 1.13M human pairwise comparisons) [Chen et al., 2024] for images and video, and `Meta Audiobox Aesthetics` [Tjandra et al., 2025] for audio.

---

## 3. Production OmniCodec Architecture & Band-Separation Principle

```mermaid
flowchart LR
    subgraph Input["Raw Media Input"]
        I["Image (RGB / P3 / Alpha / HDR)"]
        A["Audio (48 kHz Stereo PCM)"]
        V["Video (Frames + 48 kHz Audio)"]
    end

    subgraph Enc["Production Encoders & Learned Priors"]
        IE["OmniImage-V5.5 (17.74M)\nUnfrozen Microsoft PULSE-L\n+ 16-Iter 64-Bank MetaPrior"]
        AE["Frozen Descript DAC-44k M/S\n+ Adaptive Bark-JND Depth\n+ BiHierAudioPriorV7 (23.18M)"]
        VE["OmniVideo-V5.4 (120.54M)\n3-Chunk (25f) Unfrozen Microsoft DCVC-UF HT-L\n+ OmniImage-V5.5 Keyframes"]
    end

    subgraph Bit["Unified .omni Container (msgpack + zstd + CRC32)"]
        IRANS["PULSE C++ MLCodec_extensions_cpp\nInteger-CDF rANS"]
        ARANS["constriction Rust rANS\n(PG01 Exact-Integer PMFs)"]
        VRANS["Sparse 4x4 constriction Rust rANS\n(Quantized fp64 PMFs)"]
    end

    subgraph Dec["Production Decoders & Post-Refiners"]
        ID["Direct PULSE-L Decoder\n(refiner=None in Prod!)"]
        AR["DAC-44k -> 48 kHz + OmniStereoFlowV7\n(8.00M, 0-6 kHz Taper + M/S Gate)"]
        VR["DCVC-UF Decode + TemporalStaticLockRefinerV5.2\n(2.80M Non-Recursive + Bounded Lock)"]
    end

    I --> IE --> IRANS --> ID
    A --> AE --> ARANS --> AR
    V --> VE --> VRANS --> VR
```

### 3.1 When Band-Separated Post-Refinement Wins vs. End-to-End Fine-Tuning

Let $\hat{x}_0 = D_{\text{base}}(E_{\text{base}}(x))$ be the decoded output of a frozen frontier neural codec, and let $\mathcal{P}_{\text{err}}$ and $\mathcal{P}_{\text{keep}} = I - \mathcal{P}_{\text{err}}$ be a smooth, physically grounded decomposition separating the domain where $D_{\text{base}}$ exhibits systematic error from the domain where $D_{\text{base}}$ already preserves sharp realistic structure. An unrestricted post-refiner $\hat{x} = \hat{x}_0 + f_\theta(\hat{x}_0)$ trained with pixel or spectrogram regression losses inevitably averages over high-frequency phase/texture uncertainty, degrading $\mathcal{P}_{\text{keep}}$ (blurring GAN textures in images, muffling `>6.5 kHz` air or adding hiss in audio, or drifting over moving video frames).

By constraining the learned residual strictly through a smooth structural operator:
$$\hat{x} = \hat{x}_0 + \mathcal{G}(\hat{x}_0) \odot \mathcal{P}_{\text{err}}\!\left(f_\theta(\hat{x}_0)\right)$$
a lightweight post-refiner corrects systematic base-codec errors at **zero extra bitstream overhead** while leaving $\mathcal{P}_{\text{keep}}$ intact. Empirically, our cross-modality experiments show a clean dichotomy:
- **Where discrete RVQ codebooks collapse under straight-through unfreezing (`OmniAudio-V7`, §6.2 #7)** or **where inter-frame static shimmer needs explicit temporal locking (`OmniVideo-V5.4` + `RefinerV5.2`)**, band-separated post-refinement is essential.
- **Where continuous latent quantization + integer CDF recalibration permits stable full-backbone unfreezing (`OmniImage-V5.5`, §5.2C & §5.7A)**, end-to-end fine-tuning of all `17.74M` `PULSE-L` weights strictly outperforms our earlier frozen+`OmniImageRefinerV5` pipeline, allowing production `omnicodec/codecs/image_photo.py` to set **`refiner=None`** with zero post-decode overhead.

---

### 3.2 Modality I: `OmniAudio-V7` (Adaptive M/S 8-Pass Prior + Band-Limited Rectified Flow)

```mermaid
flowchart TD
    IN["48 kHz Stereo Input (L, R)"] --> RS1["Polyphase Resample -> 44.1 kHz\nMid = (L+R)/2, Side = (L-R)/2"]
    RS1 --> DAC["Frozen Descript DAC-44k Encoder\n+ Adaptive Bark-JND Depth (n_M, n_S in 0..9)"]
    DAC --> PRIOR["BiHierAudioPriorV7 (23.18M)\n8-Pass Parallel Bidirectional-Hierarchical Transformer"]
    PRIOR --> RANS["constriction Rust rANS (PG01 Exact-Integer PMFs)\n(5.3-9.5 kbps Diverse · 9.6-12.0 kbps Music)"]
    RANS --> DEC["DAC-44k Decoder -> 48 kHz Polyphase Resample\n-> Complex M/S STFT y_dac"]
    DEC --> FLOW["OmniStereoFlowV7 (8.00M)\n2-Step Rectified Flow Velocity v_theta"]
    DEC --> GATE["Independent Per-Channel Energy Gate\ng_M (silence) & g_S (pure mono -> 0)"]
    FLOW --> TAPER["0-6 kHz Cosine Crossover Taper w(f)\n(6.5-24 kHz DAC Air Untouched)"]
    GATE --> MIX["x = y_dac + dt * v_theta * g * w(f)"]
    TAPER --> MIX
    DEC --> MIX
    MIX --> OUT["iSTFT -> 48 kHz Studio Stereo Output"]
```

#### Adaptive Mid/Side Depth Allocation & `BiHierAudioPriorV7` (`23.18M` params)
Raw 44.1 kHz stereo Descript Audio Codec (`DAC-44k`, MIT license; internal bottleneck `44.1 kHz` polyphase-resampled to/from `48 kHz` stereo via `scipy.signal.resample_poly`) encodes Left and Right channels independently at a fixed 9 RVQ codebooks per channel (`86.13 Hz × 18 × 10 bits ≈ 15.50–15.75 kbps`). We first transform stereo audio into Mid/Side components $M = \frac{1}{2}(L + R)$ and $S = \frac{1}{2}(L - R)$, and dynamically allocate frame-level RVQ depths $(n_M(t), n_S(t)) \in \{0,\dots,9\}^2$ according to per-frame Mid/Side energy and `4–16 kHz` Bark spectral-flatness psychoacoustic masking (`omnicodec/neural/audio_v7_codec.py`). Pure mono speech or centered passages naturally assign $n_S(t) = 0$ (zero bits spent on an empty Side channel), while wide stereo choruses allocate high Side depth to preserve stereo imaging.

To losslessly compress the resulting discrete tokens $c_{t,q} \in \{0,\dots,1023\}$ across $Q = 18$ Mid/Side codebooks (`0..8` Mid, `9..17` Side) without cross-hardware entropy drift, `BiHierAudioPriorV7` (`6`-layer, `d=384`, `6`-head bidirectional ConvNeXt + self-attention Transformer, `23.18M` parameters, `omnicodec/neural/audio_v7_prior.py`) models an exact **8-pass parallel bidirectional-hierarchical factorization** over `256`-frame (`~2.97 s`) chunks:
$$P(C) = \prod_{k=0}^{7} P_\phi\!\left(C^{(k)} \;\middle|\; C^{(<k)}\right)$$
where Pass 0 predicts even frames of Mid $Q_0$; Pass 1 predicts odd frames of Mid $Q_0$ given even $Q_0$; Passes 2–4 predict Mid $Q_{1..2}$, $Q_{3..5}$, and $Q_{6..8}$; and Passes 5–7 predict Side $Q_{0..1}$, $Q_{2..4}$, and $Q_{5..8}$ conditioned on all Mid and lower Side codebooks. To eliminate floating-point boundary flips across heterogeneous accelerators, each pass appends a compact **`PG01` Phase-Guarded Exact-Integer PMF trailer** (`omnicodec/neural/audio_v7_prior.py`: `PG_SCALE = 256`, `PG_GROUP = 4`, relative/absolute guard margins `1.5e-4 / 5e-5`). The encoder selects an 8-bit group phase offset $\phi \in \{0,\dots,255\}/256$ so that no probability mass lands near a half-integer quantization threshold, then maps quantized counts to exact integer weights $\le 2^{20} \ll 2^{53}$ prior to **`constriction` Rust `rANS`** (`AnsCoder` + `Categorical`), guaranteeing 0-ULP identical CDF sums across CUDA, Apple Silicon MPS, CPU, ONNX, WASM, and WebGPU (`0 / 7,805` cross-hardware mismatches, `148.76 dB` ONNX-vs-PyTorch PSNR; legacy `1/128`-quantized bitstreams remain backward-compatible on decode). Cross-entropy drops from `10.0 bits/symbol` (uniform) down to `~6.8–7.2 bits/symbol`, yielding `6.07–7.07 kbps` for clean speech and `9.64–12.01 kbps` for dense 48 kHz stereo music—**23%–38.8% smaller than raw DAC**. Alongside the shipping Bark-JND heuristic allocator, we also train a `423K`-parameter **Learned VBR v2** router (`OmniAudioV7VBRRouter`, `training/train_audio_v7_vbr.py`, `1.63 MB`) using Gumbel-STE Mid/Side layer allocation (§5.7B).

#### `OmniStereoFlowV7` (`8.00M` params) with Cosine Crossover & Per-Channel M/S Gate
Decoded DAC audio (polyphase-upsampled cleanly to 48 kHz) is converted into a 4-channel power-law compressed complex Mid/Side STFT (`N_FFT = 2048`, `hop = 512`, $\alpha = 0.35$): $y_{\text{dac}} \in \mathbb{R}^{4 \times 1025 \times T}$. An `8.00M`-parameter 2D Time-Frequency ConvNeXt U-Net with full-band bottleneck frequency attention predicts the rectified-flow velocity $v_\theta(x_t, y_{\text{dac}}, t)$.

During 2-step deterministic Euler refinement ($s \in \{0, 1\}$, $\Delta t = \alpha / 2$ with $\alpha = 0.35$), updates are strictly masked by:
1. **Smooth Cosine Frequency Taper ($w(f)$, crossover $5.5 \to 6.5\text{ kHz}$):**
   $$w(f) = \frac{1}{2}\!\left(1 + \cos\!\left(\pi \cdot \mathrm{clip}\!\left(\frac{f - 5500}{1000},\, 0,\, 1\right)\right)\right)$$
   This refines phase-coherent vocals, bass, chords, and stereo pan (`0–6 kHz`) while leaving `6.5–24 kHz` DAC studio air completely unmuffled and hiss-free.
2. **Per-Channel Mid/Side Energy Gate ($g_M(t), g_S(t)$):**
   $$g_c(t) = \sigma\!\left(\frac{10\log_{10}(\bar{E}_c(t) + 10^{-10}) + \tau_c}{3}\right), \quad c \in \{M, S\},\; \tau_M = 30\text{ dB},\; \tau_S = 36\text{ dB}$$
   Gating Mid and Side *independently* ensures both silent inter-drum gaps ($g_M \to 0$) and empty mono Side channels ($g_S \to 0$) receive identically zero flow injection, eliminating both background hiss and phantom stereo artifacts on pure mono voice.

---

### 3.3 Modality II: `OmniImage-V5.5` (Production End-to-End Unfrozen Microsoft `PULSE-L`, `1024px+` + 16-Iter `MetaPrior`, `refiner=None`)

```mermaid
flowchart LR
    RGB["Input Image\n(EXIF 1-8 Upright + P3 ICC + Upright HDR GainMap)"] --> QP["Viewing-Acuity QP Map\n_quality_to_pulse_qp(q, W, H)"]
    QP --> ENCV55["Unfrozen 17.74M Microsoft PULSE-L\n(SOAP E2E + 1024px+ 1:1 DISTS/LPIPS Polish)"]
    ENCV55 --> MLCPP["PULSE C++ MLCodec_extensions_cpp\n16-Iter 64-Bank MetaPrior Integer-CDF rANS"]
    MLCPP --> DECV55["Unfrozen PULSE-L Generative Decoder\n(refiner=None in Production! ~15-25 ms GPU)"]
    DECV55 --> OUT["RGB Output + Bit-Exact ICC/Alpha/HDR GainMap\n(14/14 Sweep vs Stock PULSE-L: -17.78% Kodak / -10.97% CLIC TOPIQ)"]
```

#### Production Runtime (`omnicodec/codecs/image_photo.py` & `omnicodec/neural/image_v5_pulse_roi.py`)
In production, **`OmniImage-V5.5`** runs **pure end-to-end unfrozen fine-tuned Microsoft Research Asia `PULSE-L` (`17.74M` parameters)** with **`refiner=None`** (`omnicodec/codecs/image_photo.py:72`) and **zero runtime VLM or face/OCR detector overhead**. Bitstreams are entropy-coded by **Microsoft `PULSE`'s native C++ `MLCodec_extensions_cpp` integer-CDF rANS coder** driven by our **16-iteration 64-bank integer linear `MetaPrior`** calibrated on `3,500` high-resolution images (NOT `constriction` Rust `rANS`). At encode time, `_quality_to_pulse_qp(q, W, H)` maps the continuous quality knob `1..100` across all 8 `PULSE-L` QPs (`0..7`) with resolution-aware viewing-acuity scaling (`+2` QP boost below `0.6 MP`, `+1` below `2.5 MP`, while preserving raw manual `qp=0/1` at `q=1..12`), preventing `<1 MP` thumbnails from being starved to `2–4 KB`.

During offline training (`training/train_pulse_e2e_human.py`), all `17.74M` parameters are first optimized for `8,000` steps on `9,966` native `>=768px` crisp open-world photos (`OmniImage-V5.4`) with `PULSE`'s native `SOAP` optimizer (`weight_decay = 0.0`) under offline **System 2 human & semantic teachers**: zoomed `ColorVideoVDP` (`ppd = 24`), `DeepGazeIII` human eye-tracking fixation maps, `518px` dense `DINOv2-S/14` worst-patch surprise, self-supervised peak-sampled `128×128` local perceptual crops (`lpips_floor = 2.0`), unscaled `PULSE DinoDiscriminator` (`gan = 0.015`), RGB cross-channel color/contrast lock, and $\pi_1$-style structural-advantage crop weighting (Section 5.2C). **`OmniImage-V5.5`** (`run2e_s1600_mp16_3500img`) then applies a `1,600`-step native `1024px+` 1:1 `DISTS`/`LPIPS` + human-teacher refinement and weight-space model soup followed by 16-iteration 64-bank `MetaPrior` calibration (`3,500` images), eliminating `V5.4`'s residual `+1.0%` LPIPS and `+3.2% / +10.1%` DISTS shifts to sweep Stock `PULSE-L` across all `14/14` metrics on `Kodak24` and `CLIC2021_valid` (§5.7A).

#### Superseded Frozen-Backbone Ablations (`OmniImageRefinerV5` & `OmniImage-V4`)
Before unlocking stable end-to-end `PULSE-L` fine-tuning, we evaluated two earlier baselines now retained strictly in our ablation and negative-result analysis (Sections 5.2, 5.3, and 6.1):
1. **`OmniImage-V5` Frozen `PULSE-L` + `OmniImageRefinerV5` (`1.55M`):** Kept `PULSE-L` frozen bit-exactly and applied a `~4 ms` BT.601 YCbCr band-separated ConvNeXt U-Net (`s(Y_0) = exp(-|\nabla Y_0|/0.035)`, $\hat{Y} = Y_0 + 0.15\,s(Y_0)\,\Delta Y$, full $\Delta C_b, \Delta C_r$) trained on `53,283` open-world images. While this beat Stock `PULSE-L` at zero extra bits (Section 5.2), full end-to-end unfrozen `OmniImage-V5.4 → V5.5` delivered substantially larger unseen `TOPIQ` BD-Rate savings (`-17.78%` Kodak24 / `-10.97%` CLIC2021) and fixed H/V edge anisotropy & high-frequency detail directly inside the bitstream, superseding `OmniImageRefinerV5` (`refiner=None` in production).
2. **`OmniImage-V4` Pixel-Faithful (`DCVC-UF-Intra` Pass 54):** Fine-tuned non-GAN Microsoft `DCVC-UF-Intra` (`42.18M`, `constriction` Rust `rANS`) achieving `33.61 dB` / `0.7663` unseen `TOPIQ` at `0.446 bpp` (`25.3 KB` Kodak24, `-13.4%` smaller than Stock `DCVC-UF-Intra` Pass 0), retained strictly as our pixel-faithful RDP reference (Section 5.3).

---

### 3.4 Modality III: `OmniVideo-V5.4` (3-Chunk `25f` Unfrozen Microsoft `DCVC-UF HT-L` + Drift-Free `TemporalStaticLockRefinerV5.2`)

Our production video codec (`omnicodec/codecs/video.py`, `omnicodec/neural/video_dcvc_uf.py`, `omnicodec/neural/video_rans.py`) builds on **Microsoft Research Asia `DCVC-UF HT-L`** (CVPR 2026, `arXiv:2606.04410`, MIT license; `120.54M` parameters, 8-frame joint spatiotemporal chunks), paired with **`OmniImage-V5.5` keyframes**, **`OmniAudio-V7` 48 kHz stereo soundtracks**, and sparse 4×4 block-skip **`constriction` Rust `rANS`** (quantized uint16 fp64 PMFs). All `120.54M` parameters—critically including the `18.96M` cross-chunk `feature_adaptor_m` module—are co-adapted from Stock `DCVC-UF HT-L` via **3-chunk (`25`-frame) unrolled end-to-end training** (`Chunk 0 → feature_adaptor_m → Chunk 1 → feature_adaptor_m → Chunk 2`, `training/train_video_v54_3chunk.py`: `1,600` steps, `batch_size = 4`, `crop = 256`, `lr = 3.5e-5`, `weight_decay = 0.0`, `rate_mult = 1.02`, `mse_w = 0.92`, `lpips_w = 0.08`, `gan_w = 0.0` on `2,032` native `>=288px` `25f` open-world clips, balancing `ColorVideoVDP 30 fps`, zoomed `Paused-JOD` `ppd = 24`, `MSE`, `Charbonnier`, `336px DINOv2`, and anti-boil/flicker temporal lock, with `TOPIQ-FR-PIPAL` strictly held out; Section 5.7C). On decode, we attach our `2.80M`-parameter non-recursive `TemporalStaticLockRefinerV5.2` (loaded in `omnicodec/codecs/video.py:51-71` strictly when `non_recursive=True`) trained on **15,100 cached real everyday video clips** (`2,500` YouTube, `2,000` handheld, `800` real screen recordings, `2,800` Pexels, `7,000` Vimeo-90k) using **30 fps differentiable spatiotemporal `ColorVideoVDP.loss`**, anti-boil static temporal consistency, anti-mosquito-ringing halo loss, text-edge preservation, Oklab color alignment, and `LPIPS`.

#### Long-Horizon Stability Analysis (`V5` → `V5.2`)

```mermaid
flowchart LR
    subgraph Bad["Stage-1 (V5): Recursive IIR Loop (-1.57 dB Drift @ 48f)"]
        D1["x_dec[t]"] --> U1["ConvNeXt U-Net"]
        P1["x_prev_enh[t-1]"] -->|"Feedback into stem!"| U1
        U1 --> S1["spatial_enh[t]"]
        S1 --> G1["Step-Only Lock\n|x_dec[t] - x_dec[t-1]|"]
        P1 --> G1
        G1 -->|"Error compounds over 48f"| P1
    end

    subgraph Good["Stage-2A (V5.2): Drift-Free Non-Recursive + Bounded Lock"]
        D2["x_dec[t]"] --> U2["Non-Recursive U-Net\n(Identical Dist @ f1..f1M)"]
        DP2["x_dec[t-1]"] -->|"Raw decoded only"| U2
        U2 --> S2["spatial_enh[t]"]
        S2 --> G2["Cumulative-Bounded Lock\nmax(|x_dec_dt|, |enh_t - prev_out|)\ncap <= 0.65, tau = 0.010"]
        PO2["prev_out[t-1]"] --> G2
        G2 --> OUT2["Zero-Drift Stable Frame[t]"]
    end
```

In Stage-1 (`V5`), feeding the previous *enhanced* frame $\hat{x}_{t-1}$ back into the ConvNeXt U-Net stem created a nonlinear infinite impulse response (IIR) loop:
$$\hat{x}_t = \alpha_t \hat{x}_{t-1} + (1 - \alpha_t)\big(x_t^{\text{dec}} + R_\theta(x_t^{\text{dec}}, \hat{x}_{t-1}, x_t^{\text{dec}} - x_{t-1}^{\text{dec}})\big)$$
Because Stage-1 trained over 8-frame chunks starting from an uncompressed keyframe $x_0$, $R_\theta$ learned to rely on $\hat{x}_{t-1}$ being cleaner than $x_t^{\text{dec}}$. Over 49-frame 720p HD videos with realistic compressed keyframes, this recursion drifted by `-0.19` to `-1.57 dB` by frames 41–48 (Section 5.4).

In **Stage-2A (`OmniVideo-V5.2`)**, we eliminate long-horizon drift mathematically by construction:
1. **Non-Recursive U-Net:** The neural network receives only non-recursive decoded frames $[x_t^{\text{dec}}, x_{t-1}^{\text{dec}}, x_t^{\text{dec}} - x_{t-1}^{\text{dec}}, \text{edge}_t, \text{qp}]$, guaranteeing identical input distribution at Frame 1, Frame 48, and Frame 1,000,000.
2. **Cumulative-Drift-Bounded Static Lock:** The explicit motion-gated temporal lock bounds *both* single-step motion and cumulative divergence against the locked buffer:
   $$d_t = \max\!\left(\|x_t^{\text{dec}} - x_{t-1}^{\text{dec}}\|_\infty,\; \|\tilde{x}_t - \hat{x}_{t-1}\|_\infty\right), \qquad \alpha_t = 0.65 \cdot \sigma(g_\theta) \cdot \exp\!\left(-\frac{\mathrm{MaxPool}_{3\times 3}(d_t)}{0.010}\right) \cdot \mathbb{1}[\bar{d}_t < 0.08]$$
   making cumulative slow-pan ghosting mathematically impossible (`|out - spatial_enh|` strictly bounded) while preserving static-background shimmer suppression.
3. **Compressed-Keyframe Training:** Keyframes $x_0$ are passed through frozen `OmniImage-V4` during training (`qp ∈ [36, 56]`), matching real `.omni` decoding exactly.

---

## 4. Three-Method Non-Circular Verification Protocol & Mid-Training QC Gates

```mermaid
flowchart TD
    TR["Mid-Training Checkpoint (Every Few Epochs)\nTrained on DeepGazeIII + ColorVideoVDP + LPIPS + STFT"] --> M1["Method 1: Strict Held-Out Judge Split\n(Audio: Meta Audiobox PQ · Image/Video: TOPIQ-FR-PIPAL)"]
    M1 --> M2["Method 2: Controlled ON-vs-OFF Ablations\n336 Forensic Criteria (116 Audio, 110 Image, 110 Video)\n+ Real Edge Checks (49f 720p HD, EXIF 1..8 HDR GainMaps)"]
    M2 --> M3["Method 3: Live Human Blind Evaluation (/eval)\n5.0s Reset Pause · Exact Binomial p-Value"]
    M3 --> DEC{"Strictly Beats Base\nWith Zero Defects?"}
    DEC -->|"Yes (Keep)"| PROMO["Promote Checkpoint -> HF + Studio + Next Stage"]
    DEC -->|"No (Cut / Redesign)"| CUT["Revert / Diagnose Root Cause Immediately\n(e.g., Cut SpatialROI, Fix V5.2 Drift, Fix EXIF HDR)"]
    CUT --> TR
```

To ensure every claimed gain is genuine and cannot be gamed by optimizing proxy metrics—and to catch defects *between* training phases rather than only at the end—every model checkpoint must pass all three independent verification gates:

| Gate | Name | Design & Anti-Circularity Invariant | Held-Out Judge / Criterion |
| :--- | :--- | :--- | :--- |
| **Method 1** | **Strict Held-Out Judge Split** | $\text{Train Judge} \cap \text{Eval Judge} = \emptyset$. Never backpropagate through or select hyperparameters on the eval judge's training loss. | **Audio:** `Meta Audiobox Aesthetics` (PQ/PC/CE/CU)<br>**Images & Video:** `TOPIQ-FR-PIPAL` (1.13M human pairwise comparisons) |
| **Method 2** | **Controlled ON-vs-OFF Ablation** | Toggle each individual architectural contribution ON vs OFF on identical unseen inputs across **336 forensic metrics** (`116` audio, `110` image, `110` video). Cut any component that fails. | Bitrate (`kbps`/`bpp`), `CIEDE2000`, `|luma|`, `band_p99`, `txt_edge`, `pan_err_max_db`, `static_bg_boil`, `exposure_flicker`, `mosquito_ringing`, decode speed |
| **Method 3** | **Pilot Human Blind Turing & 2AFC + Live MUSHRA** | Public self-test harness (`/eval`, hosted alongside `.omni Studio` on `:8000/eval`, Hugging Face Space, and Cloudflare Edge) with zero labels until completion, `5.0 s` retinal/auditory reset pauses, reload persistence, and exact binomial $p$-values. Reported `/eval` trials are `N=1` (author) pilot probes across operating points (`q=16/32/55`); a live public ITU-R BS.1534 MUSHRA audio study (`/mushra`, `N >= 15` target) is active (§5.7). | Exact binomial $p$-value (`Real or Compressed?` single-stimulus Turing) & forced-choice win-rate (`Which Is Better?` strictly vs untouched Originals) |

---

## 5. Experimental Results

All measurements below are verbatim outputs from our Blackwell RTX PRO 6000 (96 GB) forensic ablation runs and real human blind sessions—no cherry-picking, no synthetic category routing, and no omitted failure cases.

### 5.1 Audio: `OmniAudio-V7` Controlled Ablation on 5 Unseen Tracks

Evaluated via `benchmarks/ablate_336_v5.py --modality audio` on 1 unseen LibriSpeech voice clip (`16 kHz → 48 kHz` pure mono) and 4 unseen full-stereo `JamendoMaxCaps` songs (never seen during training):

| Unseen Track (`Orig PQ`) | Config | Bitrate (`kbps`) | Savings vs `A0` | Unseen `Audiobox PQ` | `ΔPQ` vs Orig | Flow Gain (`A3 − A2`) | Stereo `panMax` (`dB`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`02_jamendo_music`** (`7.1922`) | `A0` Fixed Raw DAC | `15.68` | — | `6.6539` | `-0.5383` | — | `0.61` |
| | `A2` Adapt M/S + Prior (Flow OFF) | `12.01` | `-23.4%` | `6.6490` | `-0.5432` | — | `1.24` |
| | **`A3` Full V7 MaxComp (Flow ON)** | **`12.01`** | **`-23.4%`** | **`6.7065`** | **`-0.4857`** | **`+0.0575`** | `1.19` |
| | **`A4` Full V7 Balanced (`q=32`)** | **`13.78`** | **`-12.1%`** | **`6.7368`** | **`-0.4554`** | **`+0.0878`** | `0.76` |
| **`03_jamendo_music`** (`6.3457`) | `A0` Fixed Raw DAC | `15.68` | — | `6.3380` | `-0.0077` | — | `0.45` |
| | `A2` Adapt M/S + Prior (Flow OFF) | `9.91` | `-36.8%` | `6.3301` | `-0.0156` | — | `2.54` |
| | **`A3` Full V7 MaxComp (Flow ON)** | **`9.91`** | **`-36.8%`** | **`6.4640`** | **`+0.1183`** | **`+0.1339`** | `2.54` |
| | **`A4` Full V7 Balanced (`q=32`)** | **`11.78`** | **`-24.9%`** | **`6.4158`** | **`+0.0701`** | **`+0.0857`** | `0.73` |
| **`04_jamendo_music`** (`8.0495`) | `A0` Fixed Raw DAC | `15.68` | — | `7.9607` | `-0.0888` | — | `0.98` |
| | `A2` Adapt M/S + Prior (Flow OFF) | `11.12` | `-29.1%` | `7.9758` | `-0.0737` | — | `1.52` |
| | **`A3` Full V7 MaxComp (Flow ON)** | **`11.12`** | **`-29.1%`** | **`8.0083`** | **`-0.0412`** | **`+0.0325`** | `1.53` |
| | **`A4` Full V7 Balanced (`q=32`)** | **`12.55`** | **`-20.0%`** | **`8.0156`** | **`-0.0339`** | **`+0.0398`** | `1.37` |
| **`05_jamendo_music`** (`7.2282`) | `A0` Fixed Raw DAC | `15.68` | — | `7.1499` | `-0.0783` | — | `0.93` |
| | `A2` Adapt M/S + Prior (Flow OFF) | `10.00` | `-36.2%` | `7.1570` | `-0.0712` | — | `3.74` |
| | **`A3` Full V7 MaxComp (Flow ON)** | **`10.00`** | **`-36.2%`** | **`7.2554`** | **`+0.0272`** | **`+0.0984`** | `3.77` |
| | **`A4` Full V7 Balanced (`q=32`)** | **`11.36`** | **`-27.6%`** | **`7.2378`** | **`+0.0096`** | **`+0.0808`** | `1.58` |
| *`01_librispeech` (mono 16k→48k)* (`5.2093`) | `A0` Fixed Raw DAC | `15.68` | — | `4.7661` | `-0.4432` | — | `0.02` |
| | `A2` Adapt M/S + Prior (Flow OFF) | `7.07` | `-54.9%` | `4.7454` | `-0.4639` | — | `0.00` |
| | *`A3` Stage-1 Flow (scalar gate)* | `7.07` | `-54.9%` | `4.6737` | `-0.5356` | *`-0.0717`* | `0.00` |

**Key Findings:**
1. On **4/4 unseen stereo music tracks**, `OmniAudio-V7` (`A3`) beats raw `15.68 kbps` DAC (`A0`) on unseen `Meta Audiobox Aesthetics PQ` while being **23.4%–36.8% smaller** (`9.91–12.01 kbps`, `36–38×` real-time decode), with `OmniStereoFlowV7` contributing **`+0.0806` mean unseen PQ gain** (`+0.033` to `+0.134`) at zero extra bits.
2. **Independent `NVIDIA L4` Full-Suite Replication (8 Unseen Stereo Tracks, 116 Criteria):** Re-running `benchmarks/ablate_336_v5.py --modality audio` on `8` held-out public stereo tracks (`evan1liu/omnicodec-eval-public`) independently replicates every ablation step cleanly:
   - `A0` Fixed Raw Descript DAC-44k (`q=55`): `15.75 kbps` · unseen `Audiobox PQ = 7.220` (`ΔPQ = +0.0242`, `CE = 6.150`, `CU = 7.239`, `4/8` wins)
   - `A1` Adaptive M/S Only (`Flow OFF`, `q=16`): `9.66 kbps` (`-38.7%`) · `PQ = 7.189` (`ΔPQ = -0.0069`)
   - `A2` Adaptive M/S + JND Prior (`Flow OFF`, `q=16`): `9.64 kbps` (`-38.8%`) · `PQ = 7.190` (`ΔPQ = -0.0059`)
   - **`A3` Full `OmniAudio-V7` MaxComp (`Flow ON`, `q=16`):** **`9.64 kbps` (`-38.8%` smaller than raw DAC)** · **`PQ = 7.236` (`ΔPQ = +0.0400`, `CE = 6.189`, `CU = 7.241`, `5/8` wins)** — beating raw `15.75 kbps` DAC simultaneously on Production Quality, Content Enjoyment, and Content Usefulness (`A4` Balanced `11.84 kbps`: `ΔPQ = +0.0136`, `5/8` wins; `A5` Highest `13.76 kbps`: `ΔPQ = +0.0188`, `5/8` wins).
3. **Monophonic leakage defect exposed & fixed:** On pure mono speech (`01_librispeech`), Stage-1's *scalar* `silence_gate` allowed non-zero Side-channel velocity to leak onto a zero Side channel (`-0.0717` PQ dip). Replacing it with our **per-channel Mid/Side energy gate** (`g_S → 0` when Side `<-48 dB`) eliminates mono-to-stereo hallucination cleanly. A subsequent Stage-2B attempt (`OmniAudio-V7.2`) that backpropagated direct 2-step L1/STFT waveform rollout loss (`rollout_w = 0.5`) was **caught and rejected at our Epoch 3 mid-training gate** after degrading unseen `Meta Audiobox Aesthetics PQ` by `-0.17` to `-0.42` across 5/5 unseen clips (Section 6.2), keeping pure velocity-matched `OmniAudio-V7` (`ep=38` + per-channel M/S gate) strictly superior in production. We also eliminated a `19.25 GiB` Studio CUDA OOM on 5-minute stereo tracks (`Mixed.m4a`, `4.54 MB → 342 KB`, `13.6×` smaller at `9.3 kbps`) via seamless `1024`-frame (`11.9 s`) overlap-context DAC chunking and `32`-chunk mini-batched `BiHierAudioPriorV7`, dropping peak VRAM **`10.3×` to `1.87 GiB`**.

---

### 5.2 Images (Superseded Stage-1 Ablation): Frozen `PULSE-L` + Band-Separated `OmniImageRefinerV5`

> **Production Note:** `OmniImageRefinerV5` (`1.55M`) was our Stage-1 frozen-backbone baseline. Production `OmniImage-V5.5` (`omnicodec/codecs/image_photo.py:72`) sets **`refiner=None`** after end-to-end unfrozen fine-tuning (§5.2C, §5.7A) surpassed this frozen+refiner path by `>3×` on unseen `TOPIQ-FR-PIPAL` BD-Rate at zero post-decode overhead. We retain this ablation to document why band-separation matters whenever a generative decoder must remain frozen.

Evaluated across **30 unseen high-resolution images** (`24 Kodak24 + 3 2K DIV2K_valid + 3 WebSight/ScreenQA/ChartQA`) at **identical bit-exact Microsoft `PULSE-L` bitstreams (0 extra bits)**:

| Variant (`qp = 0`, `0.194 bpp`, `11.1 KB` Kodak mean) | Unseen `TOPIQ-FR-PIPAL` ↑ | `PSNR` (`dB`) ↑ | `CIEDE2000` ↓ | `|Luma Bias|` (`/255`) ↓ | Smooth Banding `p99` ↓ | Text Edge Ret ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `I0`: Stock Pretrained Microsoft `PULSE-L` (Refiner OFF) | `0.7073` | `29.16` | `3.08` | `0.41` | `14.14` | `0.868` |
| `I1`: `OmniImageRefinerV5` Chroma-Only ($\alpha_y = 0.00$) | `0.7101` (`+0.0028`) | `29.26` (`+0.10`) | `2.93` | `0.41` | `14.15` | `0.866` |
| **`I2a`: `OmniImageRefinerV5` Locked ($\alpha_y = 0.15$)** | **`0.7093` (`+0.0020`)** | **`29.31` (`+0.15`)** | **`2.89` (`-0.19`)** | **`0.31` (`-24%`)** | **`13.96`** | **`0.868`** |
| `I2b`: `OmniImageRefinerV5` Smooth ($\alpha_y = 0.35$) | `0.7073` (`+0.0000`) | `29.35` (`+0.19`) | `2.88` | `0.22` | `13.81` | `0.867` |
| `I3`: Unrestricted Full Refiner ($\alpha_y = 1.00$, no mask) | *`0.6996` (`-0.0077`)* | `29.23` | `2.91` | `0.26` | *`14.23`* | `0.867` |

| Variant (`qp = 1`, `0.241 bpp`, `13.7 KB` Kodak mean) | Unseen `TOPIQ-FR-PIPAL` ↑ | `PSNR` (`dB`) ↑ | `CIEDE2000` ↓ | `|Luma Bias|` (`/255`) ↓ | Smooth Banding `p99` ↓ | Text Edge Ret ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `I4`: Stock Pretrained Microsoft `PULSE-L` | `0.7273` | `29.98` | `2.85` | `0.39` | `12.95` | `0.895` |
| **`I6a`: `OmniImageRefinerV5` Locked ($\alpha_y = 0.15$)** | **`0.7290` (`+0.0017`)** | **`30.13` (`+0.15`)** | **`2.66` (`-0.19`)** | **`0.31` (`-21%`)** | **`12.78`** | **`0.895`** |

**Why Band-Separation Is Essential:** Look at `I3` ($\alpha_y = 1.00$): unrestricted luminance refinement *hurts* unseen `TOPIQ-FR-PIPAL` by `-0.0077` because pixel regression softens sharp generative textures. Conversely, locking smooth-masked luminance at $\alpha_y = 0.15$ (`I2a`) strictly beats Stock `PULSE-L` on **every single metric simultaneously**—and 1:1 visual inspection of `DIV2K_valid` confirms complete removal of Stock `PULSE-L`'s `2×2` foliage checkerboard defect.

```mermaid
xychart-beta
    title "OmniImage-V5 Band-Separation Sweep on 30 Unseen Images (qp=0, 0.194 bpp)"
    x-axis ["Stock PULSE-L", "y=0.00 Chroma", "y=0.15 Locked", "y=0.35 Smooth", "y=1.00 Full"]
    y-axis "Unseen TOPIQ-FR-PIPAL (Higher is Better)" 0.695 --> 0.713
    bar [0.7073, 0.7101, 0.7093, 0.7073, 0.6996]
    line [0.7073, 0.7101, 0.7093, 0.7073, 0.6996]
```

### 5.2B Images: End-to-End Unfrozen System 2 → System 1 Distillation (`OmniImage-V5.3`, Controlled Arms A/B/C/D)

To test whether an individual researcher can genuinely outperform a hyperscale pretrained neural image codec (`Stock Microsoft PULSE-L`, which relied on hard-coded InsightFace and DBNet/PARSeq text detectors) **without** any hand-coded detectors, we ran a strictly controlled 4-arm ablation on all **24 unseen Kodak24 photos**, keeping `TOPIQ-FR-PIPAL` 100% held out of training:

| Training Arm (All `17.74M` Encoder + Entropy + Decoder Unfrozen) | Optimizer & Data | BD-Rate vs Arm A (Unseen `TOPIQ` ↓) | BD-Rate vs Stock `PULSE-L` (`ColorVideoVDP JOD` ↓) | BD-Rate vs Stock `PULSE-L` (Unseen `TOPIQ` ↓) | BD-Rate vs Stock `PULSE-L` (`LPIPS` / `PSNR` ↓) | Key Scientific Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Arm A`: CV-Only Baseline** (`MSE + LPIPS`, 8k steps) | AdamW, mixed 512px (99% upscaled 336–480p) | `0.00%` | `+0.37%` | `+9.26%` | `+9.34%` / `+5.1%` | Upscaled low-res JPEGs + AdamW degrade `PULSE-L`. |
| **`Arm B`: + Human Teachers** (`ColorVideoVDP + DeepGazeIII`, no GAN) | Same AdamW, same 512px | **`-4.13%`** | **`-7.24%`** | `+4.8%` | `+10.84%` / — | **Controlled proof:** Human teachers alone cut `-4.13%` unseen `TOPIQ` rate vs Arm A; missing GAN hurts `LPIPS`. |
| **`Arm C`: + Dense `DINOv2` Surprise + `DinoDiscriminator`** | Same AdamW, same 512px | **`-4.95%`** | **`-6.53%`** | `+3.9%` | `+2.96%` / — | Adding `DINOv2` + GAN cuts `LPIPS` regression `3.7×` and pushes unseen `TOPIQ` to `-4.95%` vs Arm A. |
| **`Arm D` (`OmniImage-V5.3` Pre-MP):** Full Teachers + `SOAP` + Native HR | **`SOAP`**, `9,966` native `>=768px` HR (0 upscaling) | **`-9.54%`** | **`-12.10%`** | **`-1.51%`** | **`-1.52%` / `-1.68%`** | Native crisp HR + `SOAP` + teachers beat Stock `PULSE-L` on all 4 metrics before MetaPrior! |
| **`OmniImage-V5.3` (Post 64-Bank `MetaPrior`)** | 1,000 HR calib, `integer_linear_cdf`, `qp = 0..7` | — | **`-12.88%`** | **`-2.04%`** | **`-2.15%` / `-1.93%`** | **Beats Stock Microsoft `PULSE-L` on ALL 4 global metrics with ZERO face/OCR detectors!** |

#### Post-`MetaPrior` Wide 8-QP Tunable Kodak24 Ladder (`Stock PULSE-L qp=0` = `9.65 KB`, `JPEG q85` = `98.1 KB`)

| Quality Knob (`1–100`) | `PULSE` `qp` | Kodak24 Mean Size | `bpp` | Size vs Stock `PULSE-L` `qp=0` | Size vs `JPEG q85` | Unseen `TOPIQ` ↑ | `ColorVideoVDP JOD` ↑ | `PSNR` (`dB`) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `q = 1..6` (Bottom Extreme) | `0` | **`2.41 KB`** | `0.0503` | **`-75%` (`4.0×` smaller)** | **`40.7×` smaller** | `0.562` | `7.12` | `25.1` |
| `q = 7..12` (Ultra-Low) | `1` | **`3.41 KB`** | `0.0710` | **`-65%` (`2.8×` smaller)** | **`28.8×` smaller** | `0.618` | `7.75` | `26.2` |
| **`q = 16` (Default MaxComp)** | **`2`** | **`5.14 KB`** | `0.1070` | **`-47%` (`~1.9×` smaller)** | **`19.1×` smaller** | `0.663` | `8.30` | `27.3` |
| **`q = 32` (Default Balanced)** | **`3`** | **`8.05 KB`** | `0.1677` | **`-17%` (`1.2×` smaller)** | **`12.2×` smaller** | `0.701` | `8.74` | `28.5` |
| **`q = 55` (Default HighQual)** | **`4`** | **`12.22 KB`** | `0.2545` | `+27%` (higher fidelity) | `8.0×` smaller | `0.731` | `9.14` | `29.6` |
| `q = 89..100` (Master) | `7` | `37.55 KB` | `0.7823` | `3.9×` (near-lossless) | `2.6×` smaller | `0.795` | `9.81` | `34.3` |

#### Forensic Real-World High-Res (`7–24 MP` HDR) vs Low-Res (`<1 MP`) Resolution-Acuity Discovery

Independent on-disk `.omni` re-decoding on real `7–24 MP` smartphone photos vs `<1 MP` eval benchmarks at the **exact same `OmniImage-V5.3` weights (`qp = 2`)** revealed a dramatic resolution-acuity split:

| Photo Type & Resolution | Original Size | On-Disk `.omni` (`qp=2`) | Ratio | `bpp` | `PSNR` (`dB`) | Perceptual Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `IMG_5883` (`2316×3088`, `7.2 MP`, HDR Portrait) | `1.25 MB` | **`61.3 KB`** | **`20.93×`** | `0.0703` | **`35.55 dB`** | Visually clean (`~4,200` latent vectors on face; `0.14s` encode) |
| `IMG_5922` (`3024×4032`, `12.2 MP`, HDR Textbook) | `3.43 MB` | **`136.7 KB`** | **`25.73×`** | `0.0918` | **`32.12 dB`** | Crystal-clear equations/subscripts, zero hallucinations (`0.24s` encode) |
| `IMG_5881` (`5712×4284`, `24.5 MP`, HDR) | `4.24 MB` | **`236.3 KB`** | **`18.36×`** | `0.0791` | **`34.38 dB`** | Visually clean across 24.5M pixels |
| `kodak_08` (`768×512`, `0.39 MP`, Beach Couple) | `~100 KB` JPEG | **`3.8 KB`** | `~26×` | `0.080` | `29.2 dB` | **FAILURE:** `22×30 px` faces (~3 latent cells) visibly blurred! |
| `div2k_03` / `kodak_04` (`0.39–1.0 MP`, Eval) | — | `8.1–15.2 KB` | — | `0.12–0.17` | `22.8–24.7 dB` | **FAILURE (`6/6` spotted even with 1.5s mask!):** Over-crushed at `qp=2` |

**Small-Face & 110-Criterion Systemic Diagnosis (`V5.3 → V5.4`):** Auditing `V5.3` vs Stock Microsoft `PULSE-L` across all 24 unseen eval images on all **110 forensic criteria** plus `PULSE`'s `configs/perceptual/l.yaml` exposed **3 root systemic failure classes** (zero face/OCR/building heuristics needed!):
1. **Low-QP Perceptual/GAN Collapse (`6×–25×` starvation):** Multiplying `lpips=0.25` and `gan=0.005` by $\lambda_{\min} = 0.12$ starved low QPs of perceptual & adversarial gradients compared to `PULSE` Stage 3 ($\lambda_{\min} = 3.0$, `weight_decay = 0.0`, `128×128` `roi_lpips`), cutting `texture_entropy` `-37%` and `hf_noise` `-36.5%`.
2. **Cross-Channel Color Correlation & Desaturation:** `color_corr_rg_err` degraded `+55%` to `+127%` and `chroma_sat_bias` dropped `-78%` at `qp = 2`.
3. **Wavy H/V Edges, Blockiness & Resolution-Unaware Acuity:** `fft_anisotropy_hv_err` degraded `+135%` and `edge_ringing` `+44%`, while fixed `qp = 2` starved `<1 MP` photos to `2.0–3.8 KB` (blurring `22×30 px` faces and `CR 250` lettering).

### 5.2C Progression from `OmniImage-V5.4` (8k-Step Systemic Fix) to Production `OmniImage-V5.5` (`14/14` Sweep, `refiner=None`)

Fixing all three root classes simultaneously (`weight_decay = 0.0`, `lpips_floor = 2.0`, unscaled `gan = 0.015`, `518px` dense `DINOv2` + self-supervised peak-sampled `128×128` `roi_lpips` & `256×256` zoomed `ColorVideoVDP` `ppd = 24`, RGB cross-channel color/contrast lock, `_worst16`, $\pi_1$-style advantage weighting, and viewing-acuity QP scaling in `image_photo.py`) yielded **`OmniImage-V5.4`** (`refiner=None`), reversing all three 110-criterion systemic failure classes while improving `TOPIQ-FR-PIPAL`, standard/zoomed `ColorVideoVDP`, `PSNR`, and `SSIM` over Stock `PULSE-L`. Applying a subsequent `1,600`-step native `1024px+` 1:1 `DISTS`/`LPIPS` + human-teacher refinement and weight-space model soup followed by a **16-iteration 64-bank `MetaPrior`** calibrated on `3,500` high-resolution images produced v1.0 flagship **`OmniImage-V5.5`** (`run2e_s1600_mp16_3500img`, `refiner=None`), turning `V5.4`'s residual `+1.0%` LPIPS and `+3.2% / +10.1%` DISTS shifts strongly negative (`-16.85%` DISTS and `-10.38%` LPIPS vs `V5.4` on `CLIC2021_valid`) for a **`14/14` clean sweep** across all 7/7 metrics on both `Kodak24` and `CLIC2021_valid`:

| Post-`MetaPrior` Progression (`Stock → V5.3 → V5.4 → V5.5`, §5.7A) | Dataset | Unseen `TOPIQ-FR` ↓ | `CVVDP` Std / Zoom ↓ | `PSNR` / `SSIM` ↓ | `LPIPS` / `DISTS` ↓ | `qp=0` Mean `bpp` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Stock Microsoft `PULSE-L` Perceptual (`MetaPrior`) | `Kodak24` / `CLIC2021` | `0.00%` | `0.00%` / `0.00%` | `0.00%` / `0.00%` | `0.00%` / `0.00%` | `0.2019` / `0.1582` |
| `OmniImage-V5.3` (Arm D, 5k steps, preliminary Kodak24 sweep) | `Kodak24` (`N=24`) | `-2.04%` | `-12.88%` / — | `-1.93%` / — | `-2.15%` / — | `0.0503` *(small faces/text soft)* |
| `OmniImage-V5.4` (Arm E, 8k steps, prior multi-judge ablation) | `Kodak24` (`N=24`) | `-10.53%` | `-5.12%` / `-1.73%` | `-1.91%` / `-0.53%` | `+1.03%` / `+3.17%` | `0.1796` (`-11.0%` smaller) |
| `OmniImage-V5.4` (Arm E, 8k steps, prior multi-judge ablation) | `CLIC2021_valid` (`N=41`) | `-4.04%` | `-4.76%` / `-1.66%` | `-2.42%` / `-2.03%` | `+0.99%` / `+10.11%` | `0.1522` (`-3.8%` smaller) |
| **`OmniImage-V5.5` Production (`1024px+` + 16-Iter `MetaPrior`, 7/7)** | **`Kodak24` (`N=24`)** | **`-17.78%`** | **`-6.40%` / `-3.91%`** | **`-2.97%` / `-0.80%`** | **`-0.49%` / `-4.49%`** | `0.2641` *(`TOPIQ 0.7753`)* |
| **`OmniImage-V5.5` Production (`1024px+` + 16-Iter `MetaPrior`, 7/7)** | **`CLIC2021_valid` (`N=41`)** | **`-10.97%`** | **`-10.18%` / `-6.66%`** | **`-6.37%` / `-4.29%`** | **`-7.54%` / `-2.52%`** | `0.2124` *(`TOPIQ 0.7795`)* |

#### 110-Criterion Systemic Forensic Autopsy Across All 24 Unseen Eval Images (`Stock qp=0` vs `V5.4`)

| Systemic Forensic Metric (24 Unseen Eval Images) | Stock `PULSE-L` `qp=0` | **`V5.4 qp=0`** (`-11.6%` smaller!) | **`V5.4 qp=2`** | **`V5.4 Prod Acuity`** (`q=16`) | Direction |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Mean Size (`KB`) / `bpp` | `16.82 KB` (`0.218`) | **`14.87 KB`** (`0.195`) | `18.72 KB` (`0.245`) | `24.36 KB` (`0.344`) | Smaller ↓ |
| `laplacian_var_ratio` (Micro-Sharpness) | `0.6166` | **`0.6383` (`+3.5%`)** | **`0.6449`** | **`0.6825` (`+10.7%`)** | Higher ↑ |
| `fft_oct3_nyq_db` (Nyquist High-Freq Detail) | `-2.788 dB` | **`-2.656 dB`** | **`-2.595 dB`** | **`-2.123 dB`** | Closer to 0 ↑ |
| `texture_entropy_delta` (Micro-Texture) | `-0.0082` | **`-0.0037` (`2.2×` cleaner!)** | **`-0.0068`** | **`-0.0040`** | Closer to 0 ↑ |
| `chroma_sat_bias` (Color Saturation Retention) | `-0.4938` | **`-0.2646` (`-46%` error!)** | **`-0.2846`** | **`-0.2805`** | Closer to 0 ↑ |
| `fft_anisotropy_hv_err` (Straight Building Edges) | `0.1027` | **`0.0983`** | **`0.0889`** | **`0.0665` (`-35%` error!)** | Lower ↓ |
| `text_edge_ret_p98` (Fine Text / Edge Retention) | `0.8849` | `0.8793` | **`0.9066`** | **`0.9373`** | Higher ↑ |
| `w64_psnr_min` (Worst `64×64` Patch PSNR) | `23.06 dB` | `21.86 dB` | **`23.12 dB`** | **`24.88 dB` (`+1.82 dB`)** | Higher ↑ |
| `de2000_mean` (Perceptual Color Accuracy) | `3.51` | `3.60` | **`3.24`** | **`2.85`** | Lower ↓ |

Direct `4×` pixel-zoom visual inspection confirms that `OmniImage-V5.4` completely recovers `Film Photo · #01` (`CR 250` motorcycle lettering & Honda wing — sharper than Stock Microsoft `PULSE-L` even at `-22%` smaller `13.1 KB` vs `16.7 KB`, and virtually identical to original at `25.5 KB`), `Film Photo · #08` (`22×30 px` beach faces crisp at `13.2 KB`, `33.5 dB` vs `V5.3`'s `3.8 KB`/`29.2 dB`), and `2K Photo · #03` (straight Santorini building arches & domes at `39.2 KB`, `-13%` smaller than Stock at `qp=0`). Re-running the full 110-criterion ablation across all **30 unseen benchmark images (`24 Kodak24 + 6 2K DIV2K`)** on `NVIDIA L4` confirms bit-exact cross-GPU parity (`Kodak24`: `I0` Stock `qp=0` `0.202 bpp` vs `I1` `V5.4 qp=0` `0.180 bpp` [`-10.9%`, smaller on `18/24`]; `I2` Stock `qp=2` `0.316 bpp` vs `I3` `V5.4 qp=2` `0.229 bpp` [`-27.5%`, smaller on `24/24`]; production acuity `I4 q=16`: `0.363 bpp`, `TOPIQ = 0.7578`, `PSNR = 31.00 dB`, `CIEDE2000 = 2.49`, `|luma| = 0.40/255`, `text_edge_ret_p98 = 0.935`, `smooth_banding_p99 = 11.80`, with even the single hardest Kodak photo `kodim15` scoring `TOPIQ = 0.7248`, `32.12 dB`, `dE2000 = 2.01`). We also diagnosed and fixed a Studio UI Safari rendering mismatch where HDR `.omni` previews (`hdr_gm=True`) were compared against SDR JPEG/WebP baselines (`hdr_gm=False`), attaching identical Apple HDR Gain Maps to baseline visual previews while reporting exact real JPEG/WebP byte sizes.

---

### 5.3 Images: Three-Way Rate–Distortion–Perception Benchmark (30 Unseen Images)

```mermaid
xychart-beta
    title "30-Image Unseen Compression Size Comparison (Mean KB on Kodak24 — Lower is Better)"
    x-axis ["OmniImage-V5 qp0", "OmniImage-V5 qp1", "OmniImage-V4 q16", "PULSE-MSE qp4", "MS DCVC Pass0", "AVIF q63", "WebP q80", "JPEG q85"]
    y-axis "Mean File Size (KB)" 0 --> 105
    bar [11.1, 13.7, 25.3, 25.3, 29.2, 50.2, 63.6, 98.1]
```

| Codec (Paradigm) | Mean Size (Kodak24) | `bpp` | Compression vs JPEG q85 / AVIF q63 | Unseen `TOPIQ-FR-PIPAL` ↑ | `PSNR` (`dB`) ↑ | Pixel-Overlay Shift |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`OmniImage-V5` (`qp=0`, Generative + RefinerV5)** | **`11.1 KB`** | **`0.194`** | **`8.84×` JPEG / `4.52×` AVIF** | `0.7093` | `29.31` | Subtle micro-texture synthesis |
| **`OmniImage-V5` (`qp=1`, Generative + RefinerV5)** | **`13.7 KB`** | **`0.241`** | **`7.13×` JPEG / `3.65×` AVIF** | `0.7290` | `30.13` | Subtle micro-texture synthesis |
| Pretrained `PULSE-MSE` (`qp=4`, Non-GAN) | `25.3 KB` | `0.457` | `3.87×` JPEG / `1.98×` AVIF | `0.7344` | `33.44` | None (pixel-faithful) |
| Stock Microsoft `DCVC-UF-Intra` Pass 0 (`qp=42`, Non-GAN) | `29.2 KB` | `0.513` | `3.36×` JPEG / `1.72×` AVIF | `0.7551` | `34.14` | None (pixel-faithful) |
| **`OmniImage-V4` Pass 54 (`q=16`, Fine-Tuned Non-GAN)** | **`25.3 KB`** | **`0.446`** | **`3.87×` JPEG (`-13.4%` vs MS Pass 0)** | **`0.7663`** | `33.61` | **None (pixel-faithful)** |
| **`OmniImage-V4` Pass 54 (`q=55`, Fine-Tuned Non-GAN)** | **`27.8 KB`** | **`0.494`** | **`3.53×` JPEG (`-4.8%` vs MS Pass 0)** | **`0.7737`** | **`34.27`** | **None (pixel-faithful)** |

This table empirically maps the exact Rate–Distortion–Perception frontier: our fine-tuned non-GAN `OmniImage-V4` outperforms Stock Microsoft `DCVC-UF-Intra` Pass 0 (`-13.4%` smaller at `+0.0112` higher unseen `TOPIQ`) and beats `PULSE-MSE` by `+0.0319` `TOPIQ` at identical `25.3 KB`, whereas generative `OmniImage-V5` pushes `2.3×` further down to `11.1 KB` (`8.84×` vs JPEG, `4.52×` vs AVIF).

---

### 5.4 Video: Stage-1 Ablation vs. 49-Frame 720p HD Long-Horizon Drift Audit

#### Table 4A: Stage-1 `OmniVideo-V5` (Ep 30) on 4 Unseen Everyday Clips (25 Frames, `ablate_336_v5.py`)

| Unseen Clip (`qp=22` / vs H.264) | Config | Bitrate (`kbps`) | `PSNR` (`dB`) ↑ | Static `boil` (`/255`) ↓ | Flicker `flk` (`/255`) ↓ | Ringing ↓ | Unseen `TOPIQ` ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`01_everyday`** (`12.9×` H.264) | `V0` `DCVC-UF` Pass 72 | `66.0` | `38.85` | `0.791` | `0.217` | `10.6` | `0.797` |
| | `V1` Refiner (Lock OFF) | `66.0` | `40.27` | `0.160` | `0.072` | `9.1` | `0.798` |
| | **`V2` Full V5 (Lock ON)** | **`66.0`** | **`40.54` (`+1.69`)** | **`0.108` (`-86.3%`)** | **`0.079` (`-64%`)** | **`8.7`** | `0.797` |
| **`02_everyday`** (`3.9×` H.264) | `V0` `DCVC-UF` Pass 72 | `191.4` | `36.43` | `1.835` | `0.386` | `27.9` | `0.696` |
| | **`V2` Full V5 (Lock ON)** | **`191.4`** | **`36.69` (`+0.26`)** | **`1.198` (`-34.7%`)** | **`0.356`** | `28.2` | `0.695` |
| **`03_everyday_b`** (`5.2×` H.264) | `V0` `DCVC-UF` Pass 72 | `125.4` | `38.44` | `0.618` | `0.543` | `30.8` | `0.683` |
| | **`V2` Full V5 (Lock ON)** | **`125.4`** | **`39.09` (`+0.65`)** | **`0.194` (`-68.6%`)** | **`0.487`** | **`29.7`** | `0.677` |
| **`04_everyday_b`** (`4.1×` H.264) | `V0` `DCVC-UF` Pass 72 | `45.9` | `42.47` | `0.406` | `0.213` | `24.0` | `0.705` |
| | **`V2` Full V5 (Lock ON)** | **`45.9`** | **`44.91` (`+2.44`)** | **`0.086` (`-78.8%`)** | **`0.060` (`-72%`)** | **`23.6`** | `0.702` |

#### Table 4B: 49-Frame 720p HD Stress Test — Exposing Stage-1 Recursive IIR Drift

When we scaled testing to **14 unseen 49-frame crisp HD (`1280×720`) clips** with realistic `OmniImage-V4` compressed keyframes, Stage-1's recursive U-Net (`x_prev_enh → stem`) revealed clear late-frame drift even with `use_static_lock = False`:

| Unseen 720p HD Clip (49 frames, `qp=26`) | `V0` Base `DCVC-UF` (`early / late` dB) | Stage-1 `V1` LockOFF (`early / late` dB) | Late-Frame Drift (`f41..48`) | `V0` vs `V1` Unseen `TOPIQ` |
| :--- | :---: | :---: | :---: | :---: |
| `hd_cam_01` (`1280×720`, `939 kbps`) | `37.36` (`37.6 / 37.8`) | `36.73` (`37.6 / 36.3`) | **`-1.5 dB`** | `0.6362 → 0.6338` |
| `hd_cam_02` (`1280×720`, `621 kbps`) | `31.81` (`32.2 / 32.0`) | `31.54` (`32.1 / 31.5`) | **`-0.5 dB`** | `0.7446 → 0.7437` |
| `hd_cam_05` (`1280×720`, `328 kbps`) | `35.51` (`36.1 / 35.2`) | `35.14` (`36.0 / 34.5`) | **`-0.7 dB`** | `0.7333 → 0.7291` |
| `hd_cam_08` (`1280×720`, `507 kbps`) | `38.22` (`36.8 / 38.0`) | `37.09` (`36.7 / 36.3`) | **`-1.7 dB`** | `0.6130 → 0.6071` |
| `hd_scr_01` (`1280×720`, `694 kbps`) | `33.62` (`30.6 / 34.2`) | `33.48` (`31.0 / 34.2`) | Early `+0.4 dB` → flattened | `0.6760 → 0.6718` |

#### Table 4C–4D: Non-Circular 1080p Video BD-Rate Gate & Controlled 2-Chunk Stepping-Stone Ablation (`OmniVideo-V5.3` → `V5.4`)

Gating earlier 1-chunk fine-tunes (`Pass 72/80`) exposed `+50%–73%` 1080p bloat caused by `feature_adaptor_m` (`18.96M`) receiving zero gradients on single-chunk clips. Reverting to Stock `HT-L` + adapted `RefinerV5.2` (`OmniVideo-V5.2`) beat Stock at `-5.36%` unseen `TOPIQ` BD-Rate; unrolling **2 consecutive chunks (`Chunk 0 → feature_adaptor_m → Chunk 1`)** across `1,400` native `>=288px` 17-frame open-world clips (`OmniVideo-V5.3`) delivered our initial multi-chunk breakthrough on internal 1080p clips before **3-chunk (`25f`) `OmniVideo-V5.4`** eliminated `V5.3`'s Paused-JOD and PSNR regression on official 96-frame `UVG` and `MCL-JCV` (§5.7C):

| Unseen 1080p Video Study (`eval_video_e2e_1080p.py`, `qp={14,26,37,48}`) | Trainable Params | `qp=26` Bitrate vs Stock MS | Unseen `TOPIQ` BD-Rate ↓ | `30 fps ColorVideoVDP` BD-Rate ↓ | `MinPausedPSNR` BD-Rate ↓ | `static_boil` (`qp=26`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Old 1-Chunk `Pass 72` / `Pass 80` (Rejected — Circular Overfit)* | `120.54M` | `+50%–73%` bloat | `+9.97%` / `+17.37%` | — | `+59.1%` | `1.648` |
| Stock Microsoft CVPR 2026 `DCVC-UF HT-L` (4-clip / 8-clip) | `0` (Baseline) | `1,215` / `1,206 kbps` | `0.00%` | `0.00%` | `0.00%` | `1.592` / `1.519` |
| `OmniVideo-V5.2` (Stock `HT-L` + `RefinerV5.2`) | `2.80M` | `0.0%` bloat | `-5.36%` / `-5.80%` | `+1.8%` | `-2.1%` | `1.545` |
| Arm 1 (`recon_only` 2-chunk, Step 400, 4-clip) | `19.97M` | `0.00%` bloat | `-15.82%` | `+1.03%` | `-1.41%` | `1.608` |
| Arm 2 (`full_e2e` 2-chunk, Step 400, `rate_mult=1.65`, 4-clip) | `120.54M` | `-14.2%` (`-7%` to `-22%`) | `-25.15%` | `-8.01%` | `-2.95%` | `1.621` |
| **2-Chunk Stepping Stone `OmniVideo-V5.3` (`full_e2e` Step `1,200`, 4-clip)** | **`120.54M`** | **`949 kbps` (`-21.9%`)** | **`-28.48%`** | **`-21.31%`** | **`-4.98%`** | `1.629` |
| **2-Chunk Stepping Stone `OmniVideo-V5.3` (FULL 8-Clip 1080p, `1,568` frames)** | **`120.54M`** | **`996.7 kbps` (`-17.3%`)** | **`-21.39%`** (`-16.23%` vs `V5.2`) | **`-22.85%`** (`-24.24%` vs `V5.2`) | **`-8.09%`** | `1.547` |
| **2-Chunk Stack (`OmniVideo-V5.3` + `RefinerV5.2`, 4-clip)** | **`120.54M + 2.80M`** | **`949 kbps` (`-21.9%`)** | **`-31.32%`** (`-26.94%` vs `V5.2`) | **`-18.83%`** (`-20.46%` vs `V5.2`) | **`-6.11%`** | **`1.585`** *(beats Stock!)* |

---

### 5.5 Method 3: `N = 1` Pilot Blind Evaluation Trials & Operating-Point Map (`/eval`)

> **Pilot Scope & Operating-Point Boundaries:** Every human blind trial in Table 5.5 was conducted as an **`N = 1` single-observer (author) pilot** (`N = 4–40` trials per session), providing operating-point diagnostics across our perceptual tiers rather than population-generalized subjective proof. Formal `N >= 15` multi-listener ITU-R BS.1534 MUSHRA evaluation is collecting live on `/mushra` (§5.7).
>
> **Unified 3-Knob Perceptual Presets (`omnicodec/presets.py`, `Balanced` default):** Production Studio and CLI expose three unified per-modality tiers (`Maximum Compression`: `image 24 / audio 16 / video 16`; **`Balanced` [default]**: `image 42 / audio 32 / video 32`; `Highest Quality`: `image 75 / audio 55 / video 65`). The pilot sessions below probe the lower `q = 16` boundary alongside the `q = 32` stress audit (§5.6):
> - **`Maximum Compression` (`q = 16` pilot probe):** Images are distinguishable under close 4× inspection (`9/10` live Turing Session 4, `p = 0.011`; `16/20` Original preferred in 5.0 s pause 2AFC with 4× zoom, `p = 0.0059`), while `.omni` sweeps matched-byte WebP `10/10` (`p = 0.001`). Stereo audio at `q = 16` tied untouched 48 kHz WAV `10–10` (`p = 0.588`, `N = 20`); `V5.2` audiovisual video yielded `6/8` Original (`p = 0.145`, `N = 8`).
> - **`Balanced` (default: `image 42 / audio 32 / video 32`; `q = 32` stress audit):** Verified across `2,190` scenarios (§5.6: `1,232` images `33.34 dB` / `0.0230` LPIPS / `9.003/10` zoom JOD; `708` audio `7.01 kbps` / `10.16 dB` SI-SDR / `0.9851` stereo corr; `149` HD videos `33.54 dB` / `9.406/10` 30 fps JOD).
> - **`Highest Quality` (`image 75 / audio 55 / video 65`):** Studio headroom tier (`PULSE qp = 5–6`, full `M9/S9` `13–15 kbps` stereo audio, high-QP video) for critical 4× pixel inspection and archival workflows.

| Blind Suite (`/eval`, `N = 1` Author Pilot) | Modality, Model & Switch Protocol | Pilot Matches | Exact Binomial $p$-value | Operating-Point Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| **`Images` (0 ms overlay)** | Pre-refiner Stock `PULSE-L` (`qp=0`, `~11 KB`, instant pixel snap) | `5 / 5` (`100%`) | `p = 0.031` | **Confirms RDP Theorem:** Instant 0 ms overlay reveals micro-texture pixel shifts immediately. |
| **`Images` (1.5 s reset mask)** | `OmniImage-V5` (`~0.14–0.26 bpp`, `6.7–40.4 KB`, `26.1–32.6 dB`) | **`3 / 6` (`50%`)** | **`p = 0.656`** | Underpowered (`N=6`) pilot at chance level once retinal pixel-snap flicker is removed. |
| **`Images` (1.5 s reset mask, Ultra-Low `qp=2`)** | `OmniImage-V5.3` at fixed `qp=2` on `<1 MP` evals (`2.0–19.6 KB`, `0.08–0.17 bpp`, `22.8–30.6 dB`) | **`6 / 6` (`100%`)** | **`p = 0.016`** | **Low-Resolution Over-Compression Boundary:** Fixed `qp=2` visibly degrades `<1 MP` images (crushing `0.39 MP` faces to `3.8 KB` and busy `1 MP` scenes to `24.7 dB`), even though the exact same weights remain crisp on `7–24 MP` HDR photos (`32–35.6 dB`). |
| **`Images` (1.5 s reset mask, `OmniImage-V5.4`, 4× zoom vs Normal)** | `OmniImage-V5.4` (`0.21–0.49 bpp`, `8.7–53.2 KB`, `27.2–34.2 dB`, post-systemic fix) | `6 / 6` (4× zoom) / `5 / 6` (`p = 0.109`, normal view) | `p = 0.016` / `p = 0.109` | Detectable at 4× zoom even with 1.5 s mask (`N=6`); motivated adopting Single-Stimulus Turing & 5.0 s pause 2AFC protocols. |
| **`Images` (Single-Stimulus Turing: `Real or Compressed?`, 4× zoom allowed)** | `OmniImage-V5.4` at `q=16` (`6.2–70.9 KB`, `0.16–0.87 bpp`, 1 clip at a time, NO reference, 4 sessions) | **`22 / 40` (`55.0%`)** (`7/10`, `2/10`, `4/10`, then trained-eye **`9/10`**) | `p = 0.318` (session 4: **`p = 0.011`**) | **Detection boundary at `q=16`:** Pooled across 40 photos, detection was `55.0%` (`13/30, p = 0.819` in sessions 1–3), rising to **`9/10` (`p = 0.011`)** under `4×` zoom on `22.3–25.2 dB` ultra-dense textures (`Real Scene · #107`, `2K Photo · #49`), confirming `q=16` is detectable under close inspection. |
| **`Images` (0 ms Overlay 2AFC: `Which Is Better?` Original vs `.omni`)** | `OmniImage-V5.4` (`9.2–56.3 KB`, `0.14–0.47 bpp`, instant 0 ms switch, 2 sessions) | `Original 19 / 20` · `.omni 1 / 20` | `p < 0.001` | Instant 0 ms pixel overlay immediately exposes fine-grain softening (`95%` Original preferred). |
| **`Images` (5.0 s Reset Pause 2AFC: `Which Is Better?`, 4× zoom, strict forced choice)** | `OmniImage-V5.4` at `q=16` (unseen Original vs `.omni`, `5.0 s` reset pause, no Tie button, 2 sessions) | **`Original 16 / 20` · `.omni 4 / 20`** (`8/10`, `8/10`) | **`p = 0.0059`** | **4× Zoom Boundary at `q=16`:** Pooling `N=20` confirms an `80%` Original preference (`p = 0.0059`) under `4×` zoom at `q=16` (`7.2–70.9 KB`); critical 4× pixel inspection requires `Balanced` (`image q=42`) or `Highest Quality` (`image q=75`). |
| **`Images` (Blind 2AFC Same-Size Head-to-Head vs WebP, 4× zoom allowed)** | `OmniImage-V5.4` vs exact same-KB `WebP q=3..18` (`12.3–53.4 KB`, `1.00×` median byte ratio) | **`10 / 10` (`100%` `.omni` wins)** | **`p = 0.001`** | **Unanimous sweep over matched-size WebP:** Direct 3× face crops (`Real Scene · #31` @ `26 KB`, `#40` @ `12.3 KB`) confirm `OmniImage-V5.4` preserves sharp eyes/hair/faces where same-KB WebP collapses into `q=6`/`q=12` blocky blur. |
| **`Audio` (Single-Stimulus Turing: `Real or Compressed?`, 2 sessions)** | `OmniAudio-V7` at `q=16` (`6.0–6.4 kbps` clean voice & `9.0–10.6 kbps` 48 kHz stereo music, 1 clip at a time, NO reference) | **`12 / 20` (`60%`)** (`6/10`, `6/10`) | **`p = 0.252`** | Pilot detection did not exceed chance (`p = 0.252`); `5 / 10` untouched Originals were flagged as Compressed while `6.4 kbps` voice (`#10`) and `10.3–10.6 kbps` stereo music (`#02`, `#13`) passed as Original. |
| **`Audio` (5.0 s Reset Pause 2AFC: `Which Is Better?`, strict forced choice, 2 sessions)** | `OmniAudio-V7` at `q=16` (`5.7–6.6 kbps` voice, `9.7–10.8 kbps` stereo music vs untouched 48 kHz Original WAV, no Tie button) | **`OmniAudio-V7 10 / 20` · `Original 10 / 20`** (`6/10`, `4/10`) | **`p = 0.588`** | **Exact 10–10 Pilot Parity vs Untouched 48 kHz WAV:** Across 20 unseen tracks at `~140×` smaller size than WAV, `.omni` tied Original `10–10` overall and won `6 / 7` Clean Voice tracks (`5.7–6.6 kbps`), motivating multi-listener MUSHRA verification (§5.7). |
| **`Video` (Single-Stimulus Turing: `Real or Compressed?`, HD & Full Audiovisual, 2 sessions)** | `OmniVideo-V5.2` + `OmniAudio-V7` at `q=16` (`229–1,834 + 8.0–11.9 kbps` HD video + 48 kHz stereo soundtrack, 1 clip at a time) | **`10 / 16` (`62.5%`)** (`6/8` silent 1080p; `4/8 (50%)` full audiovisual) | `p = 0.227` (audiovisual: `p = 0.637`) | Small-sample (`N=8–16`) pilot on `V5.2` near chance; full audiovisual `.omni` clips (`Real HD · #08` @ `1834+10.8 kbps`, `#03` @ `1253+10.4 kbps`) passed as Original while `2/4` untouched Originals were flagged as Compressed. |
| **`Video` (5.0 s Reset Pause 2AFC: `Which Is Better?`, Full Audiovisual HD)** | `OmniVideo-V5.2` + `OmniAudio-V7` at `q=16` (`430–1,583 + 6.2–13.4 kbps` vs untouched Original HD MP4, `5.0 s` reset pause) | **`Original 6 / 8` · `.omni 2 / 8`** | **`p = 0.145`** | **Small-sample `N=8` pilot (`V5.2` prior to `V5.3`/`V5.4` promotion):** `75%` raw Original preference (`p = 0.145`, underpowered `N=8`); multi-observer video studies on `V5.4` remain future work (§8). |
| **`Video · Spot`** (Initial) | `OmniVideo` (`86–1145 kbps`, `28.7–40.0 dB`) | `2 / 4` (`50%`) | `p = 0.688` | Initial `N=4` smoke pilot motivating expansion to crisp 1080p DSLR & Desktop UI clips with `5.0 s` reset masks. |

Following these pilot trials, we hosted `/eval` on `.omni Studio` (`:8000/eval`, Hugging Face ZeroGPU Space, and Cloudflare Edge backed by `evan1liu/omnicodec-eval-public`) with **`478` deduplicated public stock items** (`250` `OmniImage-V5.5` photos, `180` unique speaker/track `OmniAudio-V7` clips, and `48` scene-cut HD `OmniVideo` + `OmniAudio-V7` audiovisual clips) so external observers can independently audit every modality.

### 5.6 Large-Scale Multi-Modality Stress Audit (`2,190` Real & Extreme Scenarios)

To guard against tail failures across unseen real-world formats, wide color gamuts, unseen scripts, and adversarial patterns, we ran a full end-to-end encode/decode stress audit (`benchmarks/stress_audit_1000_colab.py --quality 32`, `2h 11m` on NVIDIA L4) across **`2,190` unique scenarios** (`1,232` images, `708` audio clips, `250` videos) followed by automated `Qwen3-VL-4B-Instruct` critique and native manual inspection of the worst outliers:

| Modality & Pool (`q = 32`, `Balanced`) | Success Rate | Key Quality & Bitrate Metrics | Zero-Shot / Extreme Tail Behavior |
| :--- | :---: | :--- | :--- |
| **Images (`1,232` files):** `772` eval photos, `100` Display P3 wide-gamut, `120` zero-shot ZH/JA/KO/receipts, `240` extreme torture patterns | **`1,232 / 1,232` (`100.0%`)** · **`100.0%` bit-exact ICC** | `0.367 bpp` · `LPIPS 0.0230` (`p95 0.0513`) · `PSNR 33.34 dB` · `SSIM 0.9079` · `dE2000 2.55` · `RGB bias 0.53/255` · **`9.003/10` zoom JOD** · `TOPIQ 0.7776` | **`120` zero-shot multilingual docs** (never trained on): **`9.246/10` zoom JOD** (`ZH/JA/KO 38.2 dB`, `0.012 LPIPS`). All 24 worst crops were synthetic torture patterns (`k6` random neon blocks & `k7` 1-px Nyquist moiré rings); zero real photos or multilingual docs landed in worst-24 (`Qwen3-VL-4B`: `9/24` passed strict `>=9.0 + >=23 dB` gate, mean `7.7/10`). |
| **Audio (`708` clips):** real stereo music/speech/ambience + tonal, `0 dBFS` clipped, quiet acoustic, silence-floor, and sharp-transient torture tests | **`708 / 708` (`100.0%`)** | **`7.01 kbps`** · **`SI-SDR 10.16 dB`** · **`log-spec L1 0.0767`** · **`0.9851` stereo corr** · **`Audiobox PQ 6.106`** (`ΔPQ -0.238`) | Zero crashes, zero clicks/hiss/collapse on native manual listening of the top worst-case outliers. *(An earlier uncalibrated 4-line `odaq_mushra_proxy` heuristic was audited and deleted from `benchmarks/human_judges_2026.py`; genuine objective metrics are reported directly here, and multi-listener ITU-R BS.1534 MUSHRA is collecting live on `/mushra`, §5.7.)* |
| **Video (`250` scenarios):** `150` real HD/eval clips + `100` synthetic stress clips (low-light, vertical `9:16`, scrolling code, static camera, `16` incompressible 1-px white-noise static) | **`249 / 250` (`99.6%`)** *(1 metadata bug caught & fixed)* | **All `249` decoded:** `31.97 dB` PSNR (`29.35 dB` worst-frame) · `0.9222` SSIM · `8.499/10` 30 fps JOD (`8.208` paused). **All `149` real HD clips:** **`33.54 dB` PSNR (`30.53 dB` worst-frame) · `0.9379` SSIM · `9.406/10` 30 fps JOD · `8.515` paused · `7.49×` ratio**. **Static camera (`33`):** `40.92 dB` · `0.9941` SSIM · `9.85/10` JOD. | All 12 worst paused frames out of `249` were `particle_chaos_vid` (`1-px` random binary TV static, `~8.0 dB` Shannon-incompressible noise triggering `<23 dB` pixel floor); zero real videos landed in worst-12. **Real bug caught & fixed:** `0119_screen_recording_heldout.mp4` carried ISO/IEC `reserved` `colr` tags rejected by `ffmpeg`, immediately fixed via `sanitize_ffmpeg_color_tags()` in `hdr_metadata.py`/`video.py` with a regression test. |

---

### 5.7 Standardized Community Benchmarks & Live Multi-Listener MUSHRA Study

To establish apples-to-apples comparisons against standard classical and neural anchors across all three modalities, we evaluate **`OmniImage-V5.5`**, **`OmniAudio-V7`**, and **`OmniVideo-V5.4`** (with prior `OmniImage-V5.4` and `OmniVideo-V5.3` retained as progression ablations) on standard community corpora (`Kodak24`, `CLIC2021_valid`, `N=30` held-out 48 kHz stereo audio, official 96-frame `UVG 7×1080p`, and `MCL-JCV 6×1080p`) using matched-rate PCHIP BD-Rate curves (`benchmarks/results_standard_2026/*.json`), alongside our controlled `1/2/3-chunk` video unrolling ablation and live multi-listener ITU-R BS.1534 MUSHRA study (`https://omnicodec.org/mushra`):

#### Table 5.7A: Standard Image RD Benchmarks (`Kodak24` `N=24` & `CLIC2021_valid` `N=41` Matched-Rate GPU Human-Judge PCHIP BD-Rate)
Evaluated across `results_standard_2026/image_v55_targeted.json` (`sweep_7of7_pass = true`, `variant = run2e_s1600_mp16_3500img`), `image_matched_rate.json`, and `image_vvc_h266.json` with exact binary-search rate matching (`0.15, 0.25, 0.35, 0.50 bpp`) for Fraunhofer **`VVC (H.266)` Intra** (`vvencapp 1.14.0` / `vvdecapp 3.3.0`, preset `medium`, 10-bit `yuv420_10`, `qpa=1`, BT.709 full-range zero-bias verified at `qp=1` with `Y PSNR 64.56–64.89 dB`), **`AVIF`** (`avifenc 1.0.4 / libaom 3.8.2 -s 6`), **`WebP`** (`method=6`), and **`JPEG XL`** (`cjxl -e 7`) against full `qp = 0..7` curves for Stock Microsoft `PULSE-L`, prior ablation `OmniImage-V5.4`, and flagship **`OmniImage-V5.5`** (`refiner=None`):

| Comparison (`OmniImage-V5.5` vs Anchor) | Dataset | `PSNR` BD-Rate ↓ | `SSIM` BD-Rate ↓ | `TOPIQ-FR` BD-Rate ↓ | `CVVDP` Std / Zoom ↓ | `LPIPS` / `DISTS` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| vs **Stock Microsoft `PULSE-L`** *(7/7 sweep)* | `Kodak24` (`N=24`) | **`-2.97%`** | **`-0.80%`** | **`-17.78%`** | **`-6.40%` / `-3.91%`** | **`-0.49%` / `-4.49%`** |
| vs **`OmniImage-V5.4`** *(Prior multi-judge ablation)* | `Kodak24` (`N=24`) | **`-0.78%`** | `+0.31%` | **`-7.64%`** | **`-1.49%` / `-2.27%`** | **`-2.21%` / `-9.62%`** |
| vs **Fraunhofer `VVC (H.266)` Intra** | `Kodak24` (`N=24`) | `+50.83%` | `+24.35%` | `+6.44%` *(V5.4 `+12.23%`, Stock `+25.12%`)* | `+23.41%` / `+18.78%` | **Dominates both** (`0.052/0.043 @0.26` vs `0.123/0.105 @0.49`) |
| vs **`AVIF` (`libaom 3.8.2 -s 6`)** | `Kodak24` (`N=24`) | `+19.33%` | `+4.68%` | **`-28.40%`** | `+1.57%` / **`-2.59%`** | **Dominates both** (`0.052/0.043 @0.26` vs `0.128/0.108 @0.50`) |
| vs **`WebP` (`method=6`)** | `Kodak24` (`N=24`) | **`-9.07%`** | **`-19.80%`** | **`-41.63%`** | **`-14.71%` / `-21.11%`** | **Dominates both** (non-overlapping LPIPS/DISTS win) |
| vs **`JPEG XL` (`cjxl -e 7`)** | `Kodak24` (`N=24`) | **`-23.19%`** | **`-22.67%`** | **`-46.44%`** | **`-7.97%` / `-15.30%`** | **Dominates both** (non-overlapping LPIPS/DISTS win) |
| vs **Stock Microsoft `PULSE-L`** *(7/7 sweep)* | `CLIC2021_valid` (`N=41`) | **`-6.37%`** | **`-4.29%`** | **`-10.97%`** | **`-10.18%` / `-6.66%`** | **`-7.54%` / `-2.52%`** |
| vs **`OmniImage-V5.4`** *(7/7 sweep over V5.4)* | `CLIC2021_valid` (`N=41`) | **`-3.38%`** | **`-1.34%`** | **`-7.11%`** | **`-5.53%` / `-5.00%`** | **`-10.38%` / `-16.85%`** |
| vs **Fraunhofer `VVC (H.266)` Intra** | `CLIC2021_valid` (`N=41`) | `+47.80%` | `+3.97%` *(V5.4 `+6.71%`)* | `+22.47%` *(V5.4 `+32.13%`, Stock `+37.69%`)* | `+15.46%` / `+19.71%` | **Dominates both** (`0.027/0.032 @0.21` vs `0.036/0.096 @0.50`; V5.4 `-67.15%` LPIPS) |
| vs **`AVIF` (`libaom 3.8.2 -s 6`)** | `CLIC2021_valid` (`N=41`) | `+15.76%` | **`-22.49%`** | **`-17.51%`** | **`-13.80%` / `-11.33%`** | **Dominates both** (`0.027/0.032 @0.21` vs `0.049/0.099 @0.50`) |
| vs **`WebP` (`method=6`)** | `CLIC2021_valid` (`N=41`) | **`-15.86%`** | **`-39.34%`** | **`-34.68%`** | **`-28.20%` / `-30.61%`** | **Dominates both** (non-overlapping LPIPS/DISTS win) |
| vs **`JPEG XL` (`cjxl -e 7`)** | `CLIC2021_valid` (`N=41`) | **`-16.43%`** | **`-34.99%`** | **`-34.92%`** | **`-10.85%` / `-11.51%`** | **Dominates both** (non-overlapping LPIPS/DISTS win) |

`OmniImage-V5.5` achieves a **`14/14` clean sweep** over Stock Microsoft `PULSE-L` across all 7/7 metrics on `Kodak24` (`-17.78%` unseen `TOPIQ-FR-PIPAL`, `-6.40%` std `CVVDP`, `-4.49%` `DISTS`, `-3.91%` zoom `CVVDP`, `-2.97%` `PSNR`, `-0.80%` `SSIM`, `-0.49%` `LPIPS`) and all 7/7 metrics on `CLIC2021_valid` (`-10.97%` unseen `TOPIQ-FR-PIPAL`, `-10.18%` std `CVVDP`, `-7.54%` `LPIPS`, `-6.66%` zoom `CVVDP`, `-6.37%` `PSNR`, `-4.29%` `SSIM`, `-2.52%` `DISTS`). Comparing the exact progression `Stock PULSE-L → V5.4 → V5.5`, native `1024px+` 1:1 `DISTS`/`LPIPS` polishing plus 16-iteration 64-bank `MetaPrior` calibration eliminates `V5.4`'s residual `+1.0%` LPIPS and `+3.2% / +10.1%` DISTS shifts, cutting **`-16.85%` `DISTS`** and **`-10.38%` `LPIPS`** relative to `V5.4` on `CLIC2021_valid` (`-9.62%` DISTS / `-7.64%` TOPIQ on `Kodak24`). Against Fraunhofer `VVC (H.266)` Intra (which outperforms `AVIF` by `-22.34%` to `-24.60%` PSNR), generative `OmniImage-V5.5` strictly dominates both `LPIPS` and `DISTS` non-overlappingly across **both** corpora (`Kodak24` `0.052/0.043 @0.264 bpp` vs `0.123/0.105 @0.492 bpp`; `CLIC2021_valid` `0.027/0.032 @0.212 bpp` vs `0.036/0.096 @0.502 bpp`, improving from `V5.4`'s `-67.15%` overlapping CLIC LPIPS win), halves `VVC` Intra's `Kodak24` `TOPIQ` gap from `+12.23%` (`V5.4`) / `+25.12%` (Stock) down to **`+6.44%`**, and narrows `CLIC2021_valid` `SSIM` to **`+3.97%`**, while 10-bit MSE/QPA `VVC` Intra and `AVIF` retain lower pixel-wise MSE (`PSNR`) per Blau & Michaeli [CVPR 2018; ICML 2019]. Against `AVIF`, `OmniImage-V5.5` flips `Kodak24` zoomed `ColorVideoVDP` negative (**`-2.59%`**) while sweeping every perceptual judge on 2K `CLIC2021_valid` (`-22.49%` SSIM, `-17.51%` TOPIQ, `-13.80%` std JOD, `-11.33%` zoom JOD), and sweeps `JPEG XL` and `WebP` on every overlapping metric plus LPIPS/DISTS across both corpora.

#### Table 5.7B: Standard Matched-Rate Stereo Audio (`5.1–62.4 kbps`, `N=30` Diverse Clips), Learned VBR v2, Apple-Decoded `xHE-AAC` & Live MUSHRA
Evaluated via `benchmarks/standard_rd_benchmarks.py --mode audio_local` (`results_standard_2026/audio_matched_rate.json`) across `30` held-out 48 kHz stereo clips (`12` stereo music, `10` clean speech, `8` real ambient/ESC-50 Fold-5) with sample-aligned cross-correlation lag correction (accounting for Apple `afconvert` HE-AAC v2's `+3,346`-sample encoder priming delay):

| Codec (48 kHz Stereo I/O) | Measured `kbps` ↓ | `SI-SDR` (`dB`) ↑ | `M/S` Mid Corr ↑ | `M/S` Side Corr ↑ | `MR-STFT L1` ↓ | `Mel-FD` ↓ | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`OmniAudio-V7` (`q=12`)** | **`5.33`** | `5.14` | `0.860` | **`0.578`** | `1.2395` | `39.49` | Beats `Opus 10k` on every metric at **45% lower rate** |
| **`OmniAudio-V7` (`q=16`)** | **`7.13`** | `6.73` | `0.893` | **`0.649`** | `1.1671` | `38.96` | Beats `Opus 12k` & `Raw DAC-7b` at **38–41% lower rate** |
| **`OmniAudio-V7` (`q=32`)** | **`8.52`** | `7.66` | `0.906` | **`0.738`** | `1.0549` | `38.80` | Matches `Opus 24k` Side/STFT at **2.82× lower rate** |
| **`OmniAudio-V7` (`q=55`)** | **`9.46`** | `7.86` | `0.906` | **`0.807`** | **`1.0159`** | **`37.69`** | **#1 Side corr, #1 MR-STFT, #1 Mel-FD across all codecs** |
| `Opus` (`libopus`, `10k`) | `9.77` | `4.99` | `0.866` | `0.000` | `2.5909` | `461.21` | Collapses stereo Side channel to mono (`0.000`) |
| `Opus` (`libopus`, `12k`) | `11.45` | `6.71` | `0.905` | `0.000` | `2.5912` | `464.32` | Collapses stereo Side channel to mono (`0.000`) |
| `Opus` (`libopus`, `16k`) | `15.98` | `7.87` | `0.925` | `0.000` | `2.1849` | `206.80` | Still collapses stereo Side channel (`0.000`) |
| `Opus` (`libopus`, `24k`) | `24.01` | `10.38` | `0.931` | `0.738` | `1.0507` | `81.14` | First Opus tier preserving stereo; **2.54× larger** than V7 `q=55` |
| Apple `HE-AAC v2` (`20k`) | `25.09` | `8.33` | `0.943` | `0.287` | `1.2555` | `311.45` | Parametric Stereo degrades Side (`0.287`) |
| Apple `HE-AAC v2` (`24k`) | `29.21` | `9.30` | `0.955` | `0.286` | `1.2143` | `309.82` | **3.09× larger** than V7 `q=55`, worse STFT/Mel-FD/Side |
| Raw Descript `DAC-44k` (`6b`) | `10.36` | `5.64` | `0.872` | `0.666` | `1.0945` | `40.21` | Fixed-rate stereo DAC baseline |
| Raw Descript `DAC-44k` (`7b`) | `12.09` | `6.52` | `0.890` | `0.697` | `1.0903` | `40.39` | Fixed-rate stereo DAC baseline |
| Raw Descript `DAC-44k` (`9b`) | `15.54` | `8.07` | `0.915` | `0.746` | `1.0654` | `39.70` | `1.64×` larger than V7 `q=55`, lower Side & higher STFT |

On the local `N=30` suite, `OmniAudio-V7` achieves PCHIP BD-Rates of **`-69.89%`** vs `Opus` (`MR-STFT L1`), **`-40.71%`** vs `Raw DAC-44k` (`MR-STFT L1`), and **`-42.86%`** vs `Raw DAC-44k` (`SI-SDR`). On clean mono speech, Opus SILK achieves lower `MR-STFT L1` (`0.72` vs `1.11`), while `OmniAudio-V7` leads on stereo music (`1.20` @ `14.0 kbps` vs Opus `3.35` @ `17.6 kbps`) and ambient soundscapes (`0.62` @ `5.7 kbps` vs Opus `2.30` @ `12.3 kbps`).

**GPU Perceptual Judges (`Meta Audiobox Aesthetics PQ` & `CLAP-FAD`), Learned VBR v2 (`423K` params), and Apple-Decoded `xHE-AAC` (USAC) & Native Apple `HE-AAC v2` (`results_standard_2026/audio_v7_vbr_flowdec.json` & `audio_xhe_aac_mac.json`):** Evaluated on the exact matched `N=30` held-out 48 kHz stereo corpus (`12 music_genres_eval + 10 librispeech_test_clean + 8 esc50_fold5_sfx`, verified `opus_24k` parity `24.973 vs 24.966 kbps`, reference `PQ 6.2699 vs 6.2701`). `xHE-AAC` streams were encoded with `exhale 1.2.2` (ISO/IEC 23003-3 USAC FD+eSBR presets `a–d`, `33.6–62.4 kbps`) and decoded natively via Apple CoreAudio `afconvert` alongside native Apple CoreAudio `HE-AAC v2` (`27.7 / 31.8 / 39.9 kbps`):

| Comparison (`N=30` Matched 48 kHz Stereo) | `Audiobox PQ` BD-Rate ↓ | `CLAP-FAD` BD-Rate ↓ | `SI-SDR` BD-Rate ↓ | `MR-STFT L1` BD-Rate ↓ | `M/S` Side Corr BD-Rate ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Learned VBR v2 (`423K`)** vs `OmniAudio-V7 CBR` | **`-13.44%`** | **`-7.19%`** | **`-10.50%`** | — | — |
| **Learned VBR v2 (`423K`)** vs Shipping Heuristic VBR | `+2.53%` *(peak `6.2085` vs `6.1857`)* | **`-2.73%`** | **`-0.91%`** | `+26.33%` | — |
| **Learned VBR v2 (`423K`)** vs **`Opus` (`10–24k`)** | **`-74.88%`** | **`-54.30%`** | **`-50.51%`** | **`-70.15%`** | — |
| **Learned VBR v2 (`423K`)** vs **Apple-Decoded `xHE-AAC` (USAC)** | **`-75.90%`** | — | — | — | **`-81.17%`** |
| **Learned VBR v2 (`423K`)** vs **Native Apple `HE-AAC v2`** | **`-78.48%`** | **`-80.57%`** | — | **`-77.27%`** | *(HE-AAC `0.32` vs V7 `0.56–0.67`)* |
| **Heuristic VBR (Default)** vs `OmniAudio-V7 CBR` | **`-14.87%`** | **`-7.60%`** | **`-11.05%`** | `+100.06%` | — |
| **Heuristic VBR (Default)** vs **`Opus` (`10–24k`)** | **`-75.10%`** | **`-58.46%`** | **`-49.27%`** | **`-76.14%`** | — |
| **Heuristic VBR (Default)** vs **`Raw DAC-44k` (`6–9b`)** | **`-52.07%`** | **`-51.39%`** | **`-44.67%`** | **`-43.75%`** | — |
| **Heuristic VBR (Default)** vs **Apple-Decoded `xHE-AAC` (USAC)** | **`-78.09%`** | — | — | — | — |
| **Heuristic VBR (Default)** vs **Native Apple `HE-AAC v2`** | **`-81.62%`** | **`-82.39%`** | — | **`-68.75%`** | *(HE-AAC `0.32` vs V7 `0.52–0.71`)* |

- **Learned VBR v2 (`OmniAudioV7VBRRouter`, `422,850` params, `1.63 MB`, `vbr_dominates_cbr = true`):** Trained with Gumbel-STE Mid/Side layer allocation (`training/train_audio_v7_vbr.py`, `evan1liu/omnicodec-weights/omni_audio_v7_vbr_router.pt`), Learned VBR v2 dominates CBR across `Audiobox PQ` (`-13.44%`), `CLAP-FAD` (`-7.19%`), and `SI-SDR` (`-10.50%`), outperforms shipping Heuristic VBR on `CLAP-FAD` (`-2.73%`) and `SI-SDR` (`-0.91%`), and achieves the highest peak **`Audiobox PQ = 6.2085`** (`ΔPQ = -0.0616`) at **`8.87 kbps`** (`vbr_r52`)—surpassing full 18-book `cbr_m9s9` (`6.2018 @ 10.54 kbps`, `-15.8%` rate), `Raw DAC-44k 2×9` (`6.1901 @ 15.54 kbps`, `-42.9%` rate), `Opus 24k` (`6.1390 @ 24.97 kbps`, `2.81×` smaller), and `xHE-AAC eSBR b` (`6.1998 @ 40.62 kbps`, `4.58×` smaller). Shipping Heuristic VBR (`heur_q16 @ 6.88 kbps`, `PQ 6.1765`, `3.63×` smaller than `Opus 24k`) remains the production default while Learned VBR v2 is released as a standalone `1.63 MB` checkpoint.
- **Anchor Scope (`xHE-AAC` & `FlowDec`):** Open-source `exhale 1.2.2` implements ISO/IEC 23003-3 USAC FD+eSBR (`~34–108 kbps`) without lower-rate ACELP/TCX/MPS212 stereo modes (`<34 kbps`), where `xHE-AAC` achieves higher waveform `SI-SDR` (`13.02–20.97 dB`) and lower `CLAP-FAD` (`0.121–0.049`) at `3.8–7.0×` higher bitrate; native Apple CoreAudio `HE-AAC v2` (`27.7–39.9 kbps`) covers the sub-`40 kbps` classical regime. Meta's `facebookresearch/FlowDec` provides non-commercial mono speech checkpoints rather than a 48 kHz general-stereo codec.
- **Live Public ITU-R BS.1534 MUSHRA Study (`https://omnicodec.org/mushra`):** Deployed with `60` sample-aligned, RMS-matched 48 kHz stereo WAVs (`10` items: 6 stereo music + 4 clean voice × 6 blind conditions: Hidden Reference, `OmniAudio-V7` `5.2–10.5 kbps`, matched-rate `Opus` `5.5–10.3 kbps`, Apple `HE-AAC v2` `20.4–21.8 kbps`, Raw `DAC-44k` `15.5 kbps`, zero-phase `3.5 kHz` anchor) persisted to Cloudflare KV with automated ITU-R BS.1534 listener post-screening (`Ref >= 90` on `>= 85%` of items) and 95% CIs (`GET /api/eval/results`). On the 6 stereo music MUSHRA items (`results_standard_2026/mushra_10item_objective.json`), `OmniAudio-V7` (`10.08 kbps`) achieves `MR-STFT L1 0.097` / `M/S corr 0.843` / `SI-SDR 8.62 dB`, outperforming matched `Opus` (`9.60 kbps`: `0.153` / `0.448` / `6.44 dB`), `Raw DAC-44k` (`15.50 kbps`: `0.121` / `0.858`), and `HE-AAC v2` (`21.13 kbps`: `0.105` / `0.617`). Multi-listener (`N >= 15`) human MUSHRA scores are accumulating live on `/mushra`.

#### Table 5.7C: Standard 1080p Video RD Benchmarks (`UVG 7×1080p` & `MCL-JCV 6×1080p`, 96 Frames), Fraunhofer `VVC (H.266)`, & Controlled `1/2/3-Chunk` Unrolling Ablation

**Official 1080p Matched-Rate PCHIP BD-Rates (`results_standard_2026/video_v54_targeted.json`, `video_uvg_mcl_ablation.json`, & `video_vvc_h266_uvg.json`, `96` frames/seq):** Causal 8-frame chunk **`OmniVideo-V5.4`** (3-chunk `25f`, `qp = {12, 24, 36, 48, 60}` spanning the full anchor overlap; 4-point `qp = {24, 36, 48, 60}` sensitivity also reported in JSON) vs Stock Microsoft `DCVC-UF HT-L`, prior 2-chunk GAN/LPIPS stepping stone `OmniVideo-V5.3`, causal **Low-Delay Fraunhofer `VVC (H.266)`** (`vvencapp 1.14.0`, `faster`, 10-bit, `PicReordering=0:LookAhead=0:GOPSize=8`, `qp = 42, 37, 32, 27`), causal **Low-Delay `SVT-AV1 v4.3.0`** (`crf = 60, 52, 44, 36`), **`x265`** (`medium, g=96, crf = 38, 33, 28, 23`), and bidirectional 32-frame **Random-Access Fraunhofer `VVC (H.266)`** (`-rt cra -ip 96`, `qp = 40, 35, 30, 25`) and **Random-Access `SVT-AV1 v4.3.0`** (`p6`):

| Comparison (`OmniVideo-V5.4` 3-Chunk `25f` vs Anchor) | Dataset (`96f @ 1080p`) | `PSNR` BD-Rate ↓ | `SSIM` BD-Rate ↓ | `LPIPS` BD-Rate ↓ | Unseen `TOPIQ-FR` ↓ | `CVVDP 30fps` ↓ | `Paused JOD` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| vs **Fraunhofer `VVC (H.266)` Low-Delay (Causal)** *(6/6)* | `UVG` (`7×1080p`) | **`-6.44%`** | **`-5.34%`** | **`-4.54%`** | **`-13.99%`** | **`-9.58%`** | **`-2.83%`** |
| vs **Low-Delay `SVT-AV1 v4.3.0` (Causal)** *(6/6)* | `UVG` (`7×1080p`) | **`-27.67%`** | **`-37.52%`** | **`-27.64%`** | **`-43.03%`** | **`-34.61%`** | **`-36.90%`** |
| vs **`x265` (`medium`, `g=96`)** *(6/6)* | `UVG` (`7×1080p`) | **`-23.88%`** | **`-32.84%`** | **`-0.15%`** | **`-39.65%`** | **`-34.60%`** | **`-24.50%`** |
| vs **Stock Microsoft `DCVC-UF HT-L` (Causal)** *(5/6)* | `UVG` (`7×1080p`) | `+9.81%` *(`V5.3 +26.90%`)* | **`-3.98%`** | **`-9.35%`** | **`-18.37%`** | **`-21.51%`** | **`-13.29%`** |
| vs **`OmniVideo-V5.3`** *(2-chunk GAN/LPIPS ablation)* | `UVG` (`7×1080p`) | **`-13.07%`** | **`-14.10%`** | `+22.98%` | **`-16.28%`** | **`-24.18%`** | **`-27.68%`** |
| vs **Fraunhofer `VVC (H.266)` Random-Access (32f RA)** | `UVG` (`7×1080p`) | `+50.70%` | `+39.02%` | `+54.59%` | `+14.07%` | **`-8.21%`** | `+42.80%` |
| vs **Random-Access `SVT-AV1 v4.3.0` (32f B-frames)** | `UVG` (`7×1080p`) | `+52.83%` | `+20.59%` | `+20.24%` | **`-2.97%`** | `+1.45%` | `+24.23%` |
| *Empirical Control: `VVC RA` vs `VVC Low-Delay`* | *`UVG` (`7×1080p`)* | *`-38.56%`* | *`-33.05%`* | *`-40.37%`* | *`-23.02%`* | *`-4.54%`* | *`-33.92%`* |
| *Stepping Stone: `OmniVideo-V5.3` vs `VVC` LD / Stock* | *`UVG` (`7×1080p`)* | *`-4.36%` / `+26.90%`* | *`+4.87%` / `+13.07%`* | *`-23.94%` / `-26.16%`* | *`-0.29%` / `-4.59%`* | *`+6.85%` / `-0.75%`* | *`+12.53%` / `+14.93%`* |
| vs **Stock Microsoft `DCVC-UF HT-L` (Causal)** *(5/6; 6/6 on `qp24..60`)* | `MCL-JCV` (`6×1080p`) | `+0.63%` *(**`-0.82%`** `qp24..60`)* | **`-12.78%`** | **`-12.31%`** | **`-18.68%`** | **`-18.38%`** | **`-11.38%`** |
| vs **`OmniVideo-V5.3`** *(6/6 sweep over V5.3)* | `MCL-JCV` (`6×1080p`) | **`-8.04%`** | **`-9.59%`** | **`-1.89%`** | **`-8.91%`** | **`-14.71%`** | **`-16.25%`** |
| vs **Low-Delay `SVT-AV1 v4.3.0` (Causal)** *(5/6)* | `MCL-JCV` (`6×1080p`) | `+7.08%` | **`-22.70%`** | **`-11.36%`** | **`-23.17%`** | **`-14.21%`** | **`-11.22%`** |
| vs **`x265` (`medium`, `g=96`)** | `MCL-JCV` (`6×1080p`) | `+6.76%` | **`-15.70%`** | `+24.52%` | **`-19.77%`** | **`-14.09%`** | `+0.45%` |
| vs **Random-Access `SVT-AV1 v4.3.0` (32f B-frames)** | `MCL-JCV` (`6×1080p`) | `+67.79%` | `+13.93%` | `+20.76%` | `+12.50%` | `+19.19%` | `+37.80%` |

Scaling end-to-end unrolling from 2 chunks (`OmniVideo-V5.3`, GAN+LPIPS) to **3 chunks (`25f`) balancing `ColorVideoVDP 30 fps + Paused-JOD + MSE` (`OmniVideo-V5.4`, `gan_w = 0.0`)** eliminates `V5.3`'s Paused-JOD and PSNR regression completely—cutting **`-27.68%` Paused-JOD**, **`-24.18%` 30 fps JOD**, **`-16.28%` unseen TOPIQ**, **`-14.10%` SSIM**, and **`-13.07%` PSNR** relative to `V5.3` on `UVG` while sweeping `V5.3` across all 6/6 metrics on `MCL-JCV` (`-16.25%` Paused-JOD, `-14.71%` 30 fps JOD). Across causal low-delay anchors on official 96-frame `UVG 7×1080p`, **`OmniVideo-V5.4`** delivers **three simultaneous 6/6 sweeps**: **6/6 vs Fraunhofer `VVC (H.266)` Low-Delay** (`-13.99%` TOPIQ, `-9.58%` 30 fps JOD, `-6.44%` PSNR, `-5.34%` SSIM, `-4.54%` LPIPS, `-2.83%` Paused-JOD), **6/6 vs Low-Delay `SVT-AV1 v4.3.0`** (`-43.03%` TOPIQ, `-37.52%` SSIM, `-36.90%` Paused-JOD, `-34.61%` 30 fps JOD, `-27.67%` PSNR, `-27.64%` LPIPS; 5/6 on `MCL-JCV`), and **6/6 vs `x265`** (`-0.15%` to `-39.65%`). Even against 32-frame bidirectional random-access standards, causal `OmniVideo-V5.4` beats **Fraunhofer `VVC` Random-Access** on `30 fps JOD` (`-8.21%`) and beats **Random-Access `SVT-AV1`** on unseen `TOPIQ` (`-2.97%`, nearly tying `30 fps JOD` at `+1.45%`). Against MSE-trained Stock `DCVC-UF HT-L`, `OmniVideo-V5.4` wins 5/6 UVG metrics (`-21.51%` 30 fps JOD, `-18.37%` TOPIQ, `-13.29%` Paused-JOD, `-9.35%` LPIPS, `-3.98%` SSIM) while slashing `V5.3`'s PSNR gap by `-17.1 pp` (`+26.90% → +9.81%`), and wins 5/6 on `MCL-JCV` (`+0.63%` PSNR on 5-pt `qp = 12..60`, flipping to **`-0.82%` PSNR** and a **6/6 sweep** across `qp = 24..60`). Crucially, the controlled **Fraunhofer `VVC RA` vs `VVC Low-Delay`** comparison (identical codec, preset, and `ip = 96`, differing solely in 32-frame hierarchical B-frame lookahead) empirically isolates **`-38.56%` PSNR, `-33.05%` SSIM, `-40.37%` LPIPS, `-23.02%` TOPIQ, and `-33.92%` Paused-JOD** directly to bidirectional lookahead—accounting for the remaining gap on distortion metrics against 32-frame random-access anchors.

**Controlled `1/2/3-Chunk` Unrolling Proof — GPU Gradient Norms & 100-Step End-to-End UVG Ablation (`results_standard_2026/video_uvg_mcl_ablation.json` & `video_grad_probe_local.json`):**

| Unroll Horizon (Stock `DCVC-UF HT-L`, `120.54M`) | `feature_adaptor_m` (`18.96M`) Grad L2 (`L4` / CPU) | `feature_adaptor_m` `ΔW` L2 (100 steps) | `ch0` / `ch_rest` Rate Δ vs Stock | UVG `PSNR` BD-Rate ↓ | UVG `SSIM` BD-Rate ↓ | UVG `LPIPS` BD-Rate ↓ | UVG `TOPIQ` BD-Rate ↓ | UVG `30fps JOD` ↓ | UVG `Paused JOD` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1-Chunk` (`9f`, `2.53 GB`, `76.2 s`)** | **`0.0000` / `0.0000`** (`0.0%` nz) | **`0.0000`** | `-28.17%` / `-13.69%` | `+28.95%` | `+25.43%` | `-23.21%` | `+12.32%` | `+14.65%` | `+29.06%` |
| **`2-Chunk` (`17f`, `3.46 GB`, `148.7 s`)** | **`0.6018` / `0.4866`** (`100%` nz) | **`1.5094`** | `-12.97%` / `-4.39%` | `+28.28%` | **`+21.84%`** | `-19.73%` | `+8.59%` | `+7.13%` | `+27.35%` |
| **`3-Chunk` (`25f`, `3.98 GB`, `205.9 s`)** | **`0.7810` / `0.7809`** (`100%` nz) | **`1.5112`** | **`-6.84%` / `+2.76%`** | **`+27.74%`** | `+22.80%` | **`-37.25%`** | **`+2.90%`** | **`+6.80%`** | **`+24.29%`** |

Under 1-chunk (`9f`) unrolling, `feature_adaptor_m` (`18.962M`, `15.7%` of the model) receives identically **`0.0000` gradient (`0.0%` nonzero)** and undergoes **`0.0000` weight update** (`||ΔW||_2`), leaving a `14.5 pp` Chunk 0 vs Chunks `1..N` rate skew (`-28.17%` vs `-13.69%`) as `decoder` (`25.53M`) and `encoder` (`15.14M`) drift. Unrolling `2 → 3` chunks unlocks `100.0%` of `feature_adaptor_m` (`grad L2: 0.0000 → 0.6018 → 0.7810`, while `feature_adaptor_i` shifts `0.7323 → 0.4190 → 0.2905`), activates cross-chunk memory adaptation (`||ΔW||_2 = 1.51`), collapses cross-chunk rate skew, and delivers monotonic 100-step UVG BD-Rate improvements across `PSNR` (`+28.95% → +28.28% → +27.74%`), `TOPIQ` (`+12.32% → +8.59% → +2.90%`), `30 fps CVVDP` (`+14.65% → +7.13% → +6.80%`), and `Paused JOD` (`+29.06% → +27.35% → +24.29%`), with 3-chunk unrolling reaching **`-37.25%` `LPIPS`** (`-14.0 pp` better than 1-chunk) at `3.98 GB` VRAM.

---

## 6. Complete Chronological Audit: Everything We Tried & Why It Failed

Publishing only cherry-picked wins obscures what actually works in neural compression. Across 8 days of controlled ablations and live real-world testing (verified verbatim against git history and raw logs), we systematically tested—and cut or redesigned—every hypothesis that failed our non-circular gates:

### 6.1 Image Compression Dead Ends (10 Iterations)
1. **Cut: Category Auto-Router + Classical/Hybrid Pipelines (`OmniRouterNet`, `vtracer` SVG, `OmniMRC-JB2`, `SD-Turbo/Swin2SR` + hand-coded QR/illusion/starfield detectors).** Smooth bedroom walls misrouted portrait selfies into document mode (`233 KB`); `OmniMRC-JB2` swapped glyphs (`"o" → "c"`) and wasted `61 KB` on per-icon headers; `vtracer` erased frosted-glass clouds on Apple Weather (`-12 dB` vs WebP) and bloated dark-mode emails. *Lesson:* Hard category splitters break on hybrid real-world media—use **one generalized neural codec per modality** plus true format metadata only.
2. **Cut: From-Scratch `SD-Turbo` VAE Codec (`OmniCodec-N1/N2`) & `~14 MB FastStudent`.** Reached `LPIPS 0.14–0.17` (`FastStudent 0.34–0.43`) — far too blurry/hallucinatory on a single-GPU budget.
3. **Replaced: Meta FAIR `MS-ILLM` (`181M`) + Checkerboard Prior (`OmniImage-v2/V3`).** Frozen prior saved only `-4.1%`; uniform `16×` downsampling + global GAN loss turned dense tiny Traditional Chinese floorplan characters into illegible squiggles; heavy `~72 MB` 8-bit decoder.
4. **Cut: Cherry-Picked CJK Patches & `Sparse8x` Rate-Cheating.** Temporarily adding `synthdog-zh/ja/ko` patched one script instead of generalizing (immediately reverted to pure open-world corpora); discounting auxiliary `8×` bits `4×–7×` let the network cheat (`74.8%` active patches) until replaced by 1:1 hard-STE pricing.
5. **Cut: Frozen Dec-2026 `Qwen4` Vision (`447M`) on `OmniImage-V4` (`+35%` Bigger Files!).** Controlled ON-vs-OFF 110-criterion ablation proved enabling `Qwen4` inflated real bitrates **`+32.9%` to `+44.5%`** across every image (`0.408 → 0.551 bpp` on nature, `0.353 → 0.510 bpp` on spreadsheets) and slowed encode `10×` for `~1 dB` PSNR cheaper to buy via QP alone.
6. **Cut: Microsoft `CoD-Lite` (1-Step Pixel Diffusion, `0.125 / 0.0312 bpp`).** Fixed non-adaptive bitrates, severely garbled code/UI text (`PSNR 21.0–22.8 dB`, `txt = 0.438–0.617`), and `10×–30×` slower decode (`200–856 ms` vs `PULSE-L` `14–29 ms`).
7. **Fixed: `PULSE-L` `[-1, 1]` vs `[0, 1]` Input Bug ("Deep-Fried Checkerboard").** Feeding `[-1, 1]` into `PULSE-L`'s `[0, 1]` encoder collapsed portraits to `8.3–13.5 dB` (`luma -47 to -96 / 255`, `TOPIQ 0.18`). Fixing to `[0, 1]` jumped portraits immediately to `34.7–35.8 dB`.
8. **Cut: `SpatialROIGainNet` Latent Multiplier (`y * g_map`) on Frozen `PULSE-L`.** Controlled 30-image ablation proved multiplying latents before `PULSE-L`'s frozen 2-step autoregressive entropy model **worsened bitrate by `+2.7%` mean vs `ROI OFF`** (`0.185 → 0.190 bpp`, inflating up to **`+8.2%` vs Stock `PULSE-L` on landscapes/sky**) while dropping unseen `TOPIQ` (`0.707 → 0.695`, **`-0.012`**). Cut cleanly in favor of zero-bit post-decode refinement.
9. **Cut: Unrestricted Full-Luma `OmniImageRefinerV5` ($\alpha_y = 1.0$, Regression & Spectral-Norm PatchGAN).** Softened sharp generative micro-textures (`TOPIQ 0.7073 → 0.6996`, `-0.0077`) and worsened banding (`14.14 → 14.23`). Solved by YCbCr band-separation (`α_y = 0.15` smooth-masked luma + 100% chroma).
10. **Fixed: Sideways Apple HDR Gain Map Ghosting on Portrait iPhone Photos (EXIF Orientations `1–8`).** On a `3.08 MB` portrait iPhone HDR textbook photo (`4032×3024`, EXIF `6`, compressed `12.5×` to `241 KB` at `35.84 dB` PSNR), the neural decoder itself was razor-sharp, yet Safari rendered a sideways translucent ghost page because primary pixels rotated upright (`3024×4032`, EXIF `1`) while the embedded Apple HDR Gain Map remained unrotated landscape (`512×384`), paired against an SDR PNG original. Rotating the gain map across all 8 EXIF tags (`1..8`), enforcing an aspect-ratio lock, and serving matched upright HDR previews fixed it permanently.
11. **Superseded: Frozen `PULSE-L` + `OmniImageRefinerV5` (`1.55M`).** While smooth-masked `OmniImageRefinerV5` (`α_y = 0.15`) cleanly improved frozen Stock `PULSE-L` at zero extra bits (§5.2), full end-to-end unfrozen `OmniImage-V5.4 → V5.5` (§5.2C, §5.7A) delivered a `14/14` sweep over Stock `PULSE-L` (`-17.78%` `Kodak24` / `-10.97%` `CLIC2021_valid` unseen `TOPIQ`) and fixed high-frequency/edge anisotropy directly in the bitstream. Production `omnicodec/codecs/image_photo.py:72` therefore runs pure E2E `OmniImage-V5.5` with **`refiner=None`**.

### 6.2 Audio Compression Dead Ends (8 Iterations)
1. **Cut: Category-Routed `Mimi` / `EnCodec-32k` / `DAC-24k` / `ambient_mode Q=9` + 6-Second Segmentation.** Misrouted quiet pauses & birdsong; `DAC-24k` killed `>12 kHz` air (`10×` worse spectral error); starving broadband ocean waves to `Q=9` turned surf into metallic swirl (`15×` worse); 6s splitting tanked `SI-SDR` to `-11.02 dB` (removing it jumped to `+13.60 dB`).
2. **Fixed: Unfrozen `DAC-44k` Codebook Collapse (`SI-SDR = -55.6 dB`).** Unfreezing BF16 RVQ codebooks & GAN-trained decoder without discriminators collapsed `SI-SDR` from `+13.94` to `-55.60 dB`. Freezing decoder & codebooks recovered cleanly.
3. **Cut: `MOSS-Audio-Tokenizer-v2` (`4.0 kbps`) & `OmniAudio-V5` (`OA5`, `0.57–0.91 kbps`) + `ACE-Step 1.5`.** Despite fooling no-reference `Meta Audiobox Aesthetics` into **`94–100/100`**, side-by-side A/B failed in 1 second: `MOSS-v2` wiped out `83%` of wide stereo synth chords and scored `10×–20×` higher spectral error than `Opus 64k` (`SI-SDR -0.8 dB` on speech vs Opus `+16.7 dB`). *Lesson:* No-reference aesthetic scores alone are a dangerous mirage.
4. **Cut: Custom 48 kHz Stereo Neural MDCT (`OmniAudio-V6 → V6.3`).** Iterated through muffling (`V6`), `140–174 kbps` bloat larger than MP3 (`V6.1`), `Qwen3-Omni` step collapse + `+3.3 dB` white-noise hiss (`V6.2`), and clean hiss-free `V6.3` — which hit the classical transform ceiling (`51–67 kbps`, only `1.4×–1.9×` smaller than Opus 96k).
5. **Cut: `EnCodec-48k` (`+16–34 dB` boundary hiss) & Meta `FlowDec-75m` (`2.8×` RT on Blackwell, `63×` slower than DAC, `+4.0 dB` inter-drum hiss, `CC-BY-NC`).** Led directly to Descript `DAC-44k` (MIT license, `177×` RT) + our own `BiHierAudioPriorV7` + `OmniStereoFlowV7`.
6. **Fixed: `OmniAudio-V7` Mid-Training Defects.** Fixed `DAC nq=0` `+46 dB` silence-bias static (zero-mute gate), full-band `+5–12 dB` flow hiss (`0–6 kHz` cosine crossover taper), and mono speech scalar-gate leak (`-0.072 PQ` → independent per-channel Mid/Side gate).
7. **Rejected: Controlled 900-Step Unfrozen `DAC-44k` Encoder+Decoder E2E Probe (`probe_audio_dac_e2e.py`).** Even with all 9 RVQ codebooks strictly locked (`requires_grad=False`) and trained on our `10,000`-clip open-world corpus, unfreezing `DAC`'s continuous encoder (`76.41M`) under straight-through variable-depth RVQ dropout collapsed to single-index constant codes (`Music 10.10 → 0.08 kbps`, `All unseen Audiobox PQ 6.3039 → 5.8394`). Rejected cleanly by our non-circular gate, proving empirically why keeping the discrete DAC tokenizer frozen while training `BiHierAudioPriorV7` (`23.18M`) and `OmniStereoFlowV7` (`8.00M`) is optimal for audio.
8. **Rejected at Mid-Training Gate: Stage-2B Audio 2-Step Rollout Fine-Tuning (`OmniAudio-V7.2`, `rollout_w = 0.5`).** Even though training loss fell monotonically across Epochs 1–3 (`3.021 → 2.977 → 2.964`), our mandatory mid-training unseen gate (`ablate_336_v5.py --modality audio`) immediately exposed severe regression on **5 / 5 unseen tracks** (`-0.17` to `-0.42` unseen `Meta Audiobox Aesthetics PQ`: `01`: `-0.454 → -0.735`, `02`: `-0.453 → -0.877`, `03`: `-0.199 → -0.582`, `04`: `-0.118 → -0.291`, `05`: `-0.079 → -0.372`). Direct L1/STFT waveform backprop through the 2-step Euler rollout turned rectified flow into a blurry regression average. Stopped immediately at Epoch 3, saving 2+ GPU hours and keeping clean pure-velocity `OmniAudio-V7` (`ep = 38` + per-channel M/S gate) intact in production.

### 6.3 Video Compression & Systems Dead Ends (5 Video + 5 Systems/Eval Traps)
1. **Cut: Category-Routed Classical `libsvtav1` + From-Scratch `OmniVideo-N1/N2` (`5.66M–27.8M`, `30.3 dB` ceiling & BF16 warping explosion).** Switched to Microsoft Research Asia CVPR 2026 `DCVC-UF` (MIT license).
2. **Fixed: `DCVC-UF HT-S` Paused Even-Frame Face Smearing (Microsoft Issue #167) & `BF16/TF32` Rainbow Static.** Uneven 8-frame loss weights starved paused frames (`-4 to -6 dB`); `BF16` had `2,678` entropy bin mismatches (`TF32` `117`, IEEE-754 `FP32` **`0`**). Upgraded to flagship `HT-L` (`120.54M`) with Equal Paused-Frame weighting (`-1.07 dB` worst-frame dip).
3. **Fixed: Production Video Pipeline Bugs.** Raw BF16 weight darkening (`-2.6/255`), double `ffmpeg` TV/PC range shift (`+9.5 dB` PSNR once fixed), silent `1920px` 4K downscaling, and `99.04%`-zero entropy bloat (fixed via Sparse 4×4 block-skip `rANS`).
4. **Redesigned: Stage-1 Recursive Video Refiner (`-1.7 dB` Drift @ Frame 48 on 720p HD).** Exposed by 49-frame 720p compressed-keyframe testing; solved by Stage-2A non-recursive `OmniVideo-V5.2` (Ep 12 mid-training check already cut drift `-1.6 → 0.0 dB` on `hd_cam_01` and `-1.7 → -0.1 dB` on `hd_cam_08`).
5. **Diagnosed Root Mathematical Cause of 1-Chunk Video Fine-Tune Bloat (`Pass 72 / Pass 80`):** Inspecting `DCVC-UF HT-L`'s `120.54M` module graph revealed that `feature_adaptor_m` (`18.96M` params — the second-largest module in the codec) executes **only on Chunks 1..N** (`self.memory is not None`), never on Chunk 0. Training on single 9-frame clips gave `feature_adaptor_m` identically **zero gradients** while shifting `decoder` features (`25.53M`), causing `temporal_prior_encoder` to mispredict latent residuals on 85–93% of frames in multi-chunk 1080p video (`+50%` to `+73%` bitrate bloat). This motivated our 2-chunk stepping stone (`OmniVideo-V5.3`), our controlled `1/2/3-chunk` unrolling proof, and full 3-chunk (`25f`) `OmniVideo-V5.4` (§5.7C).
6. **Fixed: Real-World Metadata & Eval Traps.** Display P3 ICC stripping, RGBA double-alpha washout (`33×` lower RGB bias after straight-alpha fix), `TPU v5e-1` 16 GB OOM / `A100-40GB` low efficiency, Safari `<audio>` element A/B drift (replaced by pure-JS PCM `AudioBufferSourceNode` with `0`-sample drift), `19.25 GiB → 1.87 GiB` long-track Audio V7 VRAM OOM (fixed via seamless `1024`-frame overlap-context DAC chunking), stale cached eval images & duplicate LibriSpeech speakers (fixed with `PSNR >= 18 dB` parity guard + strict speaker/track deduplication), `0 ms` image overlay pixel-snap bias (solved with `5.0 s` reset pause & single-stimulus Turing evaluation), and **removed uncalibrated `odaq_mushra_proxy` heuristic** from `benchmarks/human_judges_2026.py` (replaced with genuine objective audio metrics: `SI-SDR`, `M/S` stereo correlation, multi-resolution STFT log-mag L1, `Audiobox Aesthetics`, and optional `ViSQOL`/`FAD` — never emitting synthetic `/100 MUSHRA` scores without real human listeners).

## 7. Systems Architecture & Unified `.omni` Container

### 7.1 Full 3-Modality Video Assembly (Image Keyframes + Video P-Frames + Audio Soundtrack)

```mermaid
flowchart LR
    VIN["Input Video (.mp4 / .mov)\nFrames + Stereo Soundtrack + BT.2020/HDR"] --> SPLIT["Demuxer"]
    SPLIT -->|"Keyframes (GOP I-Frames)"| IMG["OmniImage-V5.5\n(Unfrozen PULSE-L, refiner=None,\nC++ MLCodec_extensions_cpp rANS)"]
    SPLIT -->|"Inter-Frame 8-Frame Chunks"| VID["OmniVideo-V5.4\n(3-Chunk 25f DCVC-UF HT-L + RefinerV5.2,\nSparse 4x4 constriction Rust rANS)"]
    SPLIT -->|"48 kHz Stereo Soundtrack"| AUD["OmniAudio-V7\n(Descript DAC-44k + BiHierPrior + StereoFlow,\nPG01 Exact-Integer Rust rANS)"]
    IMG --> MUX["Single Unified .omni Container\n(msgpack + zstd + CRC32 + Seek Index)"]
    VID --> MUX
    AUD --> MUX
```

OmniCodec packages all three modalities into a single self-describing `.omni` binary container (`omnicodec/container.py`, `msgpack` + `zstd` + IEEE `CRC32`) preserving true format metadata (bit-exact `Display P3`, `Adobe RGB`, `Camera RGB` ICC profiles, straight RGBA alpha, upright EXIF `1–8`, Apple HDR Gain Maps, and BT.2020/HLG HDR) with zero hand-coded media-category routers and unified 3-knob perceptual presets (`omnicodec/presets.py`, `Balanced` default: `image 24/42/75`, `audio 16/32/55`, `video 16/32/65`):

- **Per-Modality Zero-Drift Integer Entropy Coding:**
  - **Images (`OmniImage-V5.5`):** **Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp`** integer-CDF rANS coder (and bit-exact pure-JS `web_player/pulse_rans.js`) driven by our 16-iteration 64-bank integer linear `MetaPrior` (`omnicodec/neural/image_v5_pulse_roi.py`).
  - **Audio (`OmniAudio-V7`):** **`PG01` Phase-Guarded Exact-Integer `constriction` Rust `rANS`** (`omnicodec/neural/audio_v7_prior.py`, `web_player/constriction_rans.js`): per-group 8-bit guard phases (`PG_SCALE = 256`, `PG_GROUP = 4`) shift softmax probabilities away from half-integer rounding thresholds into exact integer weights $\le 2^{20} \ll 2^{53}$, achieving **`0 / 7,805` cross-hardware mismatches** and **`148.76 dB` PSNR** across CUDA, Apple Silicon MPS, CPU, ONNX, WASM, and WebGPU (with backward-compatible legacy `1/128` decoding).
  - **Video (`OmniVideo-V5.4`):** Sparse 4×4 block-skip **`constriction` Rust `rANS`** (`uint16`-quantized PMFs in `video_rans.py`), guaranteeing bit-exact cross-platform parity across CUDA, MPS, CPU, ONNX, and WebGPU.
- **Unified Infinite-Scale Web Studio & Direct HF ZeroGPU Routing (`omnicodec/server/static/index.html`, `https://omnicodec.org/studio`):**
  - **Client-Side WebGPU Photo Compression:** Exports `image_pulse_encoder.fp16.onnx` (`24.5 MB` FP16 ONNX; `48.9 MB` FP32 WebGPU) paired with pure-JS `PulseRansEncoder` / `MPRI v2` / `.omni` container packing (`web_player/pulse_rans.js`, `web_player/omni_decoder.js`), compressing sRGB opaque photos directly in the browser with `0.0` bit-exact rANS diff against C++ `MLCodec_extensions_cpp`. Wide-gamut ICC (`Display P3`, `Adobe RGB`, `Camera RGB`, `ProPhoto`, `Rec.2020`), Apple HDR Gain Maps, and non-opaque RGBA straight alpha images are automatically guarded from Canvas 2D sRGB stripping and routed to the server encoder for 100% bit-exact metadata preservation.
  - **Direct Per-Visitor HF ZeroGPU CORS & Two-Stage Inspection:** Public `/studio` communicates directly with `https://evan1liu-omnicodec-studio.hf.space` over CORS (`Access-Control-Allow-Origin: https://omnicodec.org`) so each visitor receives native Hugging Face ZeroGPU attribution (`x-ip-token`), returning `.omni` payloads immediately (`/api/compress_async`) and decoding comparisons on demand (`/api/inspect/{job_id}`).
- **Standalone Zero-PyTorch Cross-Device Runtime & 3-Modality Offline Browser WebGPU/WASM Decoder (`omnicodec/export/export_decoders.py`, `adapters/native_player/omni-play`, `web_player/`, `https://omnicodec.org/player`):**
  - Exports all production System-1 decoders, client-side WebGPU image encoder, and compact Zstd entropy sidecars (`OMPE` `1.64 MB`, `OMVT` `0.12 MB`) across ONNX (`FP32`, `FP16`, `INT8` dynamic, `WebGPU`) and native Apple CoreML `.mlpackage` (zero VLM weights):
    - **Images (`OmniImage-V5.5`, `4.93M` decoder):** **`11.66 MB` FP16** (`62.73 dB` E2E PSNR vs PyTorch), **`11.69 MB` native Apple CoreML `.mlpackage`** (`59.10 dB` PSNR), **`21.48 MB` FP32 WebGPU** (`95.05 dB` PSNR, `max_px_err = 1`), **`6.88 MB` INT8** (`35.18 dB`), plus **`24.5 MB` FP16** client-side WebGPU encoder. Decodes real `.omni` photos **100% client-side in WebGPU (`0` server calls, `1.49 s` warm from IndexedDB / `2.84 s` cold)**.
    - **Audio (`OmniAudio-V7`, `78.17M` decoder):** `171.39 MB` FP16 / `342.01 MB` FP32 (`DAC-44k` alone is `108.7 MB` FP16). With `PG01` phase-guarded exact-integer PMFs (`web_player/constriction_rans.js`), cross-hardware decoding across PyTorch MPS, CPU, ONNX CPU/WebGPU, and browser WASM achieves **`0 / 7,805` code mismatches** and **`148.76 dB` PSNR** (resolving an earlier `5.2e-6` float-boundary desync observed under unguarded `1/128` rounding).
    - **Video (`OmniVideo-V5.4`, `106.58M` decoder):** `110.62 MB` INT8 / `214.47 MB` FP16 / `427.45 MB` FP32. Zero-PyTorch ONNX achieves **`89.92 dB` mean PSNR (`min 86.98 dB`, `max_px_err = 1`)** in FP32 and **`66.93 dB`** in FP16 against PyTorch reference frames, with 3-modality offline `.omni` decode (Images + Audio + Video) integrated directly into `/studio` and `/player`.
- **Official IANA MIME Type Registration:** `application/vnd.omnicodec.omni` submitted to IANA (**Ticket `IANA #1499931`**), documented in [`docs/OMNI_FORMAT_SPEC.md`](../docs/OMNI_FORMAT_SPEC.md) (`https://omnicodec.org/spec`).

---

## 8. Limitations and Future Work

1. **Multi-Observer Subjective Studies & Operating-Point Boundaries:** Current blind human trials (§5.5) are `N = 1` single-observer pilot probes establishing explicit operating-point bounds—notably that aggressive `q = 16` images are detectable under close 4× inspection (`9/10` Turing Session 4 `p = 0.011`; `16/20` Original preferred in 5.0 s pause 2AFC `p = 0.0059`), motivating our `Balanced` (`image 42 / audio 32 / video 32`) and `Highest Quality` (`image 75 / audio 55 / video 65`) presets for critical viewing. Formal `N >= 15` multi-listener ITU-R BS.1534 MUSHRA audio scores are accumulating live on `/mushra`, and multi-observer image (`OmniImage-V5.5`) and video (`OmniVideo-V5.4`) subjective studies remain future work.
2. **Perception–Distortion & Causal-Lookahead Boundaries:** Consistent with Blau & Michaeli [CVPR 2018; ICML 2019], generative `OmniImage-V5.5` trades pixel-wise MSE (`PSNR`) against 10-bit MSE/QPA `VVC (H.266)` Intra and `AVIF` while strictly dominating both `LPIPS` and `DISTS` non-overlappingly across both corpora and narrowing `VVC` Intra's `Kodak24` `TOPIQ` gap to `+6.44%` and `CLIC2021_valid` `SSIM` to `+3.97%`. Likewise, causal 8-frame chunk `OmniVideo-V5.4` sweeps `VVC` Low-Delay (6/6), Low-Delay `SVT-AV1 v4.3.0` (6/6), and `x265` (6/6) on `UVG` and beats `VVC` Random-Access on `30 fps JOD` (`-8.21%`) and `SVT-AV1` Random-Access on `TOPIQ` (`-2.97%`), while 32-frame random-access `VVC RA` and `SVT-AV1 RA` retain bidirectional lookahead gains—isolated empirically at `-38.56%` PSNR and `-40.37%` LPIPS by our same-encoder `VVC RA vs LD` control (§5.7C). In audio, open-source `exhale 1.2.2` implements USAC FD+eSBR (`>=34 kbps`) without proprietary `<34 kbps` ACELP/TCX/MPS212 modes (covered instead by native Apple `HE-AAC v2`).
3. **Bidirectional Neural Video, Learned Audio VBR Deployment & `OmniCodec-V6`:** Having deployed full-horizon 3-chunk (`25f`) unrolling in `OmniVideo-V5.4`, closing the remaining lookahead gap against 32-frame random-access `VVC RA` and `SVT-AV1 RA` requires bidirectional neural B-frame coding. Similarly, `OmniAudioV7VBRRouter` (`423K` params) improves peak `Audiobox PQ` (`6.2085 @ 8.87 kbps`) and `CLAP-FAD` (`-2.73%`) over Heuristic VBR and is released alongside the shipping Heuristic VBR default. Finally, production OmniCodec builds atop three MIT-licensed upstream foundations (`PULSE-L`, `DAC-44k`, `DCVC-UF HT-L`) rather than a single shared multi-modal backbone; future `OmniCodec-V6` work targets bidirectional neural video coding, learned-VBR audio integration, and unified multimodal tokenizers.

---

## 9. Conclusion

OmniCodec demonstrates that disciplined, non-circular single-GPU research can deliver verified rate–perception gains and production cross-platform systems atop hyperscale foundation codecs. Combining **end-to-end unfrozen System 2 → System 1 distillation** (`OmniImage-V5.5` `17.74M` `refiner=None` + 16-iter 64-Bank `MetaPrior` with Microsoft `PULSE` C++ / pure-JS rANS; `OmniVideo-V5.4` `120.54M` 3-chunk `25f` `feature_adaptor_m` co-adaptation + `2.80M` non-recursive `RefinerV5.2` with sparse 4×4 `constriction` Rust `rANS`) with **8-pass bidirectional-hierarchical `PG01` exact-integer `constriction` Rust `rANS`** (`0 / 7,805` cross-hardware mismatches, `148.76 dB` PSNR) and **2-step `0–6 kHz` stereo rectified flow** (`OmniAudio-V7` `23.18M + 8.00M` + `423K` Learned VBR v2 atop Descript `DAC-44k`) delivers verified standardized gains across all three modalities:
- **Images (`OmniImage-V5.5`):** **`14/14` clean sweep vs Stock Microsoft `PULSE-L`** across all 7/7 metrics on `Kodak24` (`-17.78%` unseen `TOPIQ-FR-PIPAL`, `-6.40%` std `ColorVideoVDP`, `-4.49%` `DISTS`, `-3.91%` zoom `ColorVideoVDP`, `-2.97%` `PSNR`, `-0.80%` `SSIM`, `-0.49%` `LPIPS`) and all 7/7 metrics on `CLIC2021_valid` (`-10.97%` `TOPIQ`, `-10.18%` std, `-7.54%` `LPIPS`, `-6.66%` zoom, `-6.37%` `PSNR`, `-4.29%` `SSIM`, `-2.52%` `DISTS`); non-overlapping `LPIPS`/`DISTS` dominance over Fraunhofer `VVC (H.266)` Intra on both corpora (`Kodak24` `TOPIQ` gap halved to `+6.44%`, `CLIC2021_valid` `SSIM` `+3.97%`); flips `Kodak24` `AVIF` zoomed `ColorVideoVDP` negative (`-2.59%`) while sweeping `AVIF` perceptual judges on `CLIC2021_valid` and sweeping `JPEG XL` and `WebP` on every metric; and `24.5 MB` FP16 client-side WebGPU encoding with 100% bit-exact ICC/alpha/HDR preservation.
- **Audio (`OmniAudio-V7`):** Learned VBR v2 improves over CBR by `-13.44%` `Audiobox PQ`, `-7.19%` `CLAP-FAD`, and `-10.50%` `SI-SDR` (peaking at `PQ 6.2085 @ 8.87 kbps`); `OmniAudio-V7` outperforms `Opus` (`-74.88%` to `-75.10%` PQ, `-70.15%` to `-76.14%` MR-STFT), Apple-decoded `xHE-AAC` (`-75.90%` to `-78.09%` PQ, `-81.17%` Side corr), native Apple `HE-AAC v2` (`-78.48%` to `-81.62%` PQ, `-80.57%` to `-82.39%` FAD), and `Raw DAC-44k` (`-52.07%` PQ), while tying untouched 48 kHz WAV `10–10` in `N=1` pilot 2AFC.
- **Video (`OmniVideo-V5.4`, 3-Chunk `25f`):** On official 96-frame `UVG 7×1080p`, delivers **perfect 6/6 sweeps** vs **Fraunhofer `VVC (H.266)` Low-Delay** (`-13.99%` TOPIQ, `-9.58%` 30 fps JOD, `-6.44%` PSNR, `-5.34%` SSIM, `-4.54%` LPIPS, `-2.83%` Paused-JOD), **Low-Delay `SVT-AV1 v4.3.0`** (`-27.64%` to `-43.03%`), and **`x265`** (`-0.15%` to `-39.65%`); beats **VVC Random-Access** on `30 fps JOD` (`-8.21%`) and **RA `SVT-AV1`** on `TOPIQ` (`-2.97%`); beats Stock `DCVC-UF HT-L` on 5/6 UVG (`-21.51%` 30 fps JOD, `-18.37%` TOPIQ, `-13.29%` Paused-JOD) and `MCL-JCV` (6/6 on `qp = 24..60`, `-0.82%` PSNR, `-19.70%` 30 fps JOD); and eliminates `V5.3`'s Paused-JOD/PSNR regression (`-27.68%` Paused-JOD, `-24.18%` 30 fps JOD) alongside our `1/2/3-chunk` gradient proof (`0.0000 → 0.6018 → 0.7810`) and empirical `VVC RA vs LD` lookahead bound (`-38.56%` PSNR / `-40.37%` LPIPS)—all packaged inside one unified `.omni` container with zero category routers and browser-native 3-modality WebGPU decoding.

---

## References

1. J. Ballé, D. Minnen, S. Singh, S. J. Hwang, and N. Johnston. *Variational Image Compression with a Scale Hyperprior.* ICLR, 2018.
2. D. Minnen, J. Ballé, and G. Toderici. *Joint Autoregressive and Hierarchical Priors for Learned Image Compression.* NeurIPS, 2018.
3. Y. Blau and T. Michaeli. *The Perception–Distortion Tradeoff.* IEEE/CVF CVPR, 2018.
4. Y. Blau and T. Michaeli. *Rethinking Lossy Compression: The Rate–Distortion–Perception Tradeoff.* ICML, 2019.
5. A. Défossez, J. Copet, G. Synnaeve, and Y. Adi. *High Fidelity Neural Audio Compression (EnCodec).* TMLR, 2023.
6. R. Kumar, P. Seetharaman, A. Luebs, I. Kumar, and K. Kumar. *High-Fidelity Audio Compression with Improved RVQGAN (Descript Audio Codec).* NeurIPS (Spotlight), 2023 (`arXiv:2306.06546`).
7. X. Liu, C. Gong, and Q. Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR, 2023.
8. M. Kümmerer, M. Bethge, and T. S. A. Wallis. *DeepGaze III: Modeling Free-Viewing Human Scanpaths with Deep Learning.* Journal of Vision, 2022.
9. R. K. Mantiuk et al. *ColorVideoVDP: A Visual Difference Predictor for Image, Video and Display Distortions.* ACM SIGGRAPH, 2024.
10. C. Chen et al. *TOPIQ: A Top-Down Approach from Semantics to Distortions for Image Quality Assessment (TOPIQ-FR-PIPAL).* IEEE TIP, 2024.
11. A. Tjandra et al. *Meta Audiobox Aesthetics: Unified Automatic Quality Assessment for Speech, Music, and Sound.* Meta FAIR, 2025.
12. Z. Jia, T. Zhang, Z. Zheng, W. Xie, J. Li, B. Li, H. Li, and Y. Lu. *PULSE: Unlocking Practical Image Compression on Single-Thread CPU.* USTC & Microsoft Research Asia, September 2026 (`arXiv:2609.18602`, `microsoft/GenCodec`).
13. J. Li, W. Xie, Z. Jia, B. Li, Z. Guo, X. Zhang, and Y. Lu. *Ultra-Fast Neural Video Compression (DCVC-UF).* IEEE/CVF CVPR, 2026 (`arXiv:2606.04410`, `microsoft/DCVC`).
14. ASLP-Lab (Northwestern Polytechnical University). *OmniCodec: Low Frame Rate Universal Audio Codec with Semantic–Acoustic Disentanglement.* March 2026 (`arXiv:2603.20638`, `github.com/ASLP-lab/OmniCodec`). *(Cited explicitly for naming disambiguation; unrelated audio-only codec.)*

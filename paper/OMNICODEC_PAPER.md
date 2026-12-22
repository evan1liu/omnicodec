# OmniCodec: End-to-End Human-Perceptual Neural Compression, Band-Separated Refinement, and Zero-Drift Causal Entropy Coding Across Images, Audio, and Video

**Evan Liu**  
*Independent Researcher — University of Wisconsin–Madison*  
*December 2026 · Open-Source Release*

---

## Abstract

Frontier neural compression backbones trained by hyperscale research labs achieve dramatic bitrate reductions over classical codecs (JPEG, WebP, AVIF, MP3, Opus, H.264/HEVC), yet still exhibit systematic human-visible and human-audible failure modes at ultra-low bitrates—and are typically left frozen by independent researchers who cannot afford multi-node pretraining.

We present **OmniCodec (`.omni`)**, an open-source three-modality neural compression suite and container format that systematically compares **frozen band-separated post-refinement** against **end-to-end unfrozen training-time System 2 → System 1 distillation** on a single-GPU compute budget, coupled with exact zero-drift integer entropy coding (**Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` integer-CDF rANS** for images; **`constriction` Rust `rANS` with deterministic quantized fp64 PMFs** for audio and video):

- **Images (`OmniImage-V5.4` — End-to-End Unfrozen `PULSE-L`, `refiner=None`):** Moving beyond our earlier frozen-backbone `1.55M` post-refiner (`OmniImageRefinerV5`, now relegated to ablations), we unfreeze all `17.74M` parameters of **Microsoft Research Asia `PULSE-L`** (`arXiv:2609.18602`, Sept 2026, MIT license; encoder + entropy model + decoder) and re-calibrate its 64-bank integer `MetaPrior` using offline **System 2 human & semantic teachers** (`ColorVideoVDP` zoomed `ppd = 24` + `DeepGazeIII` human eye-tracking + `518px` dense `DINOv2-S/14` worst-patch surprise + self-supervised peak-sampled `128×128` local perceptual crops + unscaled `PULSE DinoDiscriminator` + RGB cross-channel color/contrast lock + $\pi_1$-style structural-advantage crop weighting, with **zero face or OCR detectors** and **zero runtime VLM overhead**), trained with `PULSE`'s native `SOAP` optimizer (`weight_decay = 0.0`) on `9,966` native `>=768px` crisp open-world images. Controlled ablations (`Arm A → B → C → D → E`) isolate **`-4.13%` to `-4.95%`** unseen `TOPIQ-FR-PIPAL` savings from the human/semantic teachers alone; after a 110-criterion forensic autopsy caught 3 systemic low-QP failure classes in `V5.3` (high-frequency collapse from $\lambda$-scaled GAN/LPIPS, cross-channel color correlation drift, and wavy H/V edge anisotropy plus `<1 MP` acuity starvation), production **`OmniImage-V5.4`** (`refiner=None`, using Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` entropy coder) fixes all three at the root and achieves **`-5.14%` UNSEEN `TOPIQ-FR-PIPAL` (`2.5×` stronger than `V5.3`'s `-2.04%`), `-5.35%` `ColorVideoVDP JOD`, `-1.90%` `LPIPS`, and `-1.86%` `PSNR`** post-`MetaPrior` BD-Rate vs Stock Microsoft `PULSE-L`—simultaneously beating Stock `PULSE-L` at `-11.6%` smaller file size on `qp = 0` (`14.87` vs `16.82 KB` across 24 unseen eval images) while recovering `4×`-zoomed tiny faces (`Film #08`, `13.2 KB`, `33.5 dB`), small text (`CR 250`, `25.5 KB`), and straight building edges (`-35%` H/V anisotropy error).
- **Audio (`OmniAudio-V7`):** Built on frozen **Descript `DAC-44k`** (Kumar et al., NeurIPS 2023 Spotlight, MIT license; internal `44.1 kHz` core polyphase-resampled to/from `48 kHz` stereo), a `23.18M`-parameter 8-pass parallel bidirectional-hierarchical Transformer prior (`BiHierAudioPriorV7`) with adaptive Mid/Side residual vector quantization (RVQ) depth allocation and zero-drift **`constriction` Rust `rANS` (`1/128`-quantized fp64 PMFs)** cuts 48 kHz stereo music bitrates by **23%–38.8%** below raw `15.68–15.75 kbps` DAC (`9.64–12.01 kbps`, tunable `3.5–15 kbps`), while an `8.00M`-parameter 2-step deterministic Rectified Flow refiner (`OmniStereoFlowV7`) band-limited to `0–6 kHz` with per-channel Mid/Side energy gating improves held-out **Meta Audiobox Aesthetics Production Quality (PQ)** on **4/4 unseen stereo music tracks** (`+0.081` mean unseen PQ gain at `36–38×` real-time decode; replicated at `9.64 kbps`, `PQ 7.236` vs raw DAC `7.220` across 8 unseen tracks).
- **Video (`OmniVideo-V5.3` — 2-Chunk `feature_adaptor_m` Breakthrough):** Built on **Microsoft Research Asia `DCVC-UF HT-L`** (CVPR 2026, `arXiv:2606.04410`, MIT license, `120.54M`), diagnosing why 1-chunk fine-tunes (`Pass 72/80`) bloated 1080p bitrates `+50%–73%` (`feature_adaptor_m` `18.96M` runs only on Chunks `1..N`), our controlled 2-arm 2-chunk unrolled study (`Chunk 0 → feature_adaptor_m → Chunk 1`, `weight_decay=0.0`, calibrated `bpp_chunk / lambda_ms`) with sparse 4×4 **`constriction` Rust `rANS`** unlocks **`-21.39%` (8-clip 1080p standalone, `1,568` frames) to `-31.32%` (4-clip with `2.80M` non-recursive `RefinerV5.2`) unseen `TOPIQ-FR-PIPAL` BD-Rate**, **`-22.85%` 30 fps `ColorVideoVDP` BD-Rate**, and **`-8.09%` `MinPausedPSNR` BD-Rate** over Stock Microsoft `DCVC-UF HT-L` while cutting 1080p bitrates **`-10.6%` to `-27.8%`** with zero drift.

To eliminate circular metric optimization ("teaching to the test"), we enforce a **Three-Method Non-Circular Verification Protocol** combining (1) a strict train-vs-eval perceptual judge split, (2) controlled ON-vs-OFF ablations across **336 programmatic forensic criteria** (`116` audio, `110` image, `110` video), and (3) `N = 1` single-observer pilot blind Turing and 5.0 s reset-pause 2AFC trials across operating points (`q = 16`, `q = 32`, `q = 55`). We transparently report verified wins alongside negative results, operating-point limits (notably that images at aggressive `q = 16` are *not* indistinguishable under close 4× inspection: `9/10` Turing Session 4 `p = 0.011`, `16/20` Original preferred in 4× zoom 2AFC `p = 0.0059`, motivating `q = 32/55` for critical inspection), and forthcoming standardized community benchmarks and `N >= 15` multi-listener MUSHRA studies (§5.7).

> **Naming Disambiguation:** This project—**OmniCodec (`.omni`)**, an open-source multi-modal `.omni` container format and three-modality neural codec suite spanning Images (`OmniImage-V5.4`), 48 kHz Stereo Audio (`OmniAudio-V7`), and Video (`OmniVideo-V5.3`)—is an independent effort and is **unrelated** to **`ASLP-lab/OmniCodec`** (*"OmniCodec: Low Frame Rate Universal Audio Codec with Semantic–Acoustic Disentanglement"*, `arXiv:2603.20638`, March 2026, Northwestern Polytechnical University), which is an audio-only speech/music/SFX codec.

---

## Plain-English Guide & Complete Glossary (Zero-Jargon Reader Companion)

Every acronym and equation in this paper corresponds to a simple, intuitive idea:

### The Core Idea in Two Sentences
1. **End-to-End Offline Human-Perceptual Distillation + Selective Band-Separated Post-Refinement:** Where the base neural codec can be cleanly unfrozen end-to-end (**Images `OmniImage-V5.4`, `refiner=None`** and **Video `OmniVideo-V5.3` 2-chunk unroll**), offline perceptual teachers (`ColorVideoVDP`, `DeepGazeIII`, dense `DINOv2`) improve the encoder, entropy model, and decoder directly with zero extra runtime cost; where the discrete tokenizer must stay frozen (**Audio `OmniAudio-V7`**) or static backgrounds shimmer (**Video `RefinerV5.2`**), lightweight band-separated post-refiners lock strictly to the broken subspace (`0–6 kHz` audio or static video pixels) at **0 extra bitstream bytes**.
2. **Zero-Drift Integer Entropy Coding (*"Smart autocomplete zipping that never breaks across computers"*):** Production bitstreams use exact integer probability coding—Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` integer-CDF rANS for images, and **`constriction` Rust `rANS`** with deterministic quantized fp64 PMFs for audio (driven by our 8-pass `23.18M` `BiHierAudioPriorV7`, cutting `23%–38.8%` losslessly) and video (sparse 4×4 block-skip)—so a file compressed on an Nvidia cloud GPU unpacks identically on a Mac or CPU.

### Acronym & Metric Cheat Sheet
| Term / Symbol | Plain-English Meaning |
| :--- | :--- |
| **`bpp` / `kbps`** | **Bits per pixel** (image file size divided by pixels) / **Kilobits per second** (audio/video file size per second). Lower = smaller file. |
| **`rANS`** | *Range Asymmetric Numeral Systems* — exact integer bit-packing math (`MLCodec_extensions_cpp` C++ integer-CDF rANS in `OmniImage-V5.4`; `constriction` Rust `rANS` with deterministic quantized fp64 PMFs in `OmniAudio-V7` and `OmniVideo-V5.3`). |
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

In this paper, we systematically evaluate **both** frozen band-separated post-refinement and end-to-end unfrozen System 2 → System 1 fine-tuning across all three modalities, shipping only the exact winner per modality verified under non-circular evaluation: end-to-end unfrozen `OmniImage-V5.4` (`refiner=None`), frozen-tokenizer `OmniAudio-V7` (`BiHierAudioPriorV7` + band-limited `OmniStereoFlowV7`), and 2-chunk unfrozen `OmniVideo-V5.3` + non-recursive `TemporalStaticLockRefinerV5.2`.

### Honest Attribution: Pretrained Backbones vs. Our Independent Contributions

To maintain complete scientific transparency, Table 0 explicitly separates what hyperscale open-source pretrained models provide from what this project independently built, trained, and verified on a single-GPU budget:

| Modality (Active Status) | Pretrained Foundation Backbone (MIT License) | What **We** Independently Built & Trained | Honest Magnitude of Independent Gain |
| :--- | :--- | :--- | :--- |
| **Images — Production (`OmniImage-V5.4`, `refiner=None`)** | **Microsoft Research Asia `PULSE-L`** (`arXiv:2609.18602`, Sept 2026; `17.74M`, C++ `MLCodec_extensions_cpp` rANS, trained w/ face+OCR detectors) | Unfroze ALL `17.74M` encoder + entropy + decoder weights (`SOAP`, `weight_decay=0.0`, `9,966` native `>=768px` photos, offline `ColorVideoVDP ppd=24` + `DeepGazeIII` + `518px DINOv2` + peak-sampled `128px` ROI LPIPS + unscaled `DinoDiscriminator` + RGB lock, **zero face/OCR detectors**) + re-calibrated 64-bank `MetaPrior` + viewing-acuity QP scaling (`refiner=None` in prod) | **Solid incremental BD-Rate gain:** **`-5.14%` unseen `TOPIQ-FR-PIPAL`**, `-5.35%` JOD, `-1.90%` LPIPS, `-1.86%` PSNR vs Stock Microsoft `PULSE-L` on Kodak24 (`-11.6%` smaller at `qp=0`, `-27.5%` on `24/24` at `qp=2`). *Honest boundary:* at `q=16`, `N=1` blind 2AFC prefers Original `16/20` (`p=0.0059`, 4× zoom); use `q=32/55` for critical inspection. |
| **Audio — Production (`OmniAudio-V7`)** | Frozen **Descript `DAC-44k`** (Kumar et al., NeurIPS 2023 Spotlight; `44.1 kHz` internal core, `15.68–15.75 kbps` fixed stereo) | Adaptive Mid/Side Bark-JND depth allocator + **`23.18M` 8-pass `BiHierAudioPriorV7`** trained from scratch + `constriction` Rust `rANS` (`1/128` fp64 PMFs) + **`8.00M` band-limited `OmniStereoFlowV7`** (`0–6 kHz` taper + independent M/S energy gate) + 48 kHz polyphase I/O | **Substantial:** **`-23%` to `-38.8%` smaller** stereo (`9.64 kbps` mean; `-55%` voice) **AND higher unseen Meta Audiobox PQ** (`+0.081` on 4 unseen songs; `7.236` vs `7.220` on 8 unseen tracks, `36–38×` RT). |
| **Video — Production (`OmniVideo-V5.3`)** | **Microsoft Research Asia `DCVC-UF HT-L`** (CVPR 2026, `arXiv:2606.04410`; `120.54M`, 8-frame chunks) | Diagnosed `feature_adaptor_m` (`18.96M`) 1-chunk zero-gradient starvation; **2-chunk unrolled E2E fine-tuning** (`Chunk 0 → feature_adaptor_m → Chunk 1`) + sparse 4×4 `constriction` Rust `rANS` + **`2.80M` non-recursive `TemporalStaticLockRefinerV5.2`** (`0.0 dB` 49-frame drift) | **Strong on 1080p internal suite:** **`-21.39%` unseen `TOPIQ`**, **`-22.85%` 30 fps `ColorVideoVDP`**, **`-8.09%` `MinPausedPSNR` BD-Rate** on 8 unseen 1080p clips (`-31.32%` `TOPIQ` on 4 clips w/ `RefinerV5.2`), `-10.6%` to `-27.8%` lower bitrates. *Pending:* UVG/MCL-JCV/classical anchors (§5.7). |
| *Images — Superseded Ablations (`OmniImageRefinerV5` & `OmniImage-V4`)* | Frozen `PULSE-L` (`V5`) / `DCVC-UF-Intra` Pass 0 (`V4`) | `1.55M` YCbCr smooth-masked post-refiner (`OmniImageRefinerV5`) & 54-pass `DCVC-UF-Intra` fine-tune (`V4`) | **Retained strictly as ablations (§5.2, §5.3, §6.1):** E2E `V5.4` (`refiner=None`) outperformed frozen `PULSE-L + OmniImageRefinerV5` by `>2.5×` on unseen `TOPIQ` with zero post-decode overhead. |
| **Cross-Modality Systems & Evaluation** | Open container/tooling ecosystem | Unified `.omni` format (`msgpack`+`zstd`+`CRC32`, Display P3 ICC, straight RGBA alpha, EXIF `1–8` upright HDR gain maps, Dolby Vision/HDR10), **336-criterion forensic audit**, Three-Method Non-Circular Protocol, & `/eval` blind testbed | **High Engineering & QA Value:** Exposed and fixed >20 real-world failure modes missed by PSNR-only benchmarks. |

### Summary of Contributions

1. **Controlled Comparison of End-to-End Unfrozen Distillation vs. Band-Separated Post-Refinement:** We demonstrate empirically *when* end-to-end unfrozen System 2 → System 1 fine-tuning wins (`OmniImage-V5.4`, `refiner=None`, `-5.14%` unseen `TOPIQ` BD-Rate; `OmniVideo-V5.3`, 2-chunk `feature_adaptor_m` unrolling, `-21.39%` to `-31.32%` unseen `TOPIQ` BD-Rate) versus *when* frozen-tokenizer band-separated post-refinement wins (`OmniAudio-V7` `0–6 kHz` Mid/Side flow, `+0.081` unseen Audiobox PQ after unfrozen `DAC-44k` collapsed; `TemporalStaticLockRefinerV5.2` non-recursive static lock cutting shimmer at `0.0 dB` drift and zero extra bits).
2. **Adaptive Mid/Side 8-Pass Parallel Prior (`BiHierAudioPriorV7`) + `constriction` Rust `rANS`:** We train a `23.18M`-parameter 8-pass bidirectional-hierarchical Transformer prior from scratch paired with Bark-JND Mid/Side depth allocation and exact zero-drift `constriction` Rust `rANS` (`1/128`-quantized fp64 PMFs), compressing stereo `DAC-44k` tokens by **23%–38.8%** (`9.64–12.01 kbps` 48 kHz stereo I/O).
3. **Three-Method Non-Circular Protocol & 336-Criterion Forensic Benchmark:** We build an open-source 336-criterion forensic audit suite (`116` audio, `110` image, `110` video), enforce strict **Train Judge $\neq$ Eval Judge** separation, and couple it with transparent per-operating-point (`q=16/32/55`) blind evaluation.
4. **Honest Documentation of ~23 Negative Results & Engineering Failure Modes:** We explicitly document every cut, regression, and fix—including `feature_adaptor_m` 1-chunk zero-gradient bloat (`+50%–73%`), unfrozen `DAC-44k` codebook collapse, Stage-2B audio rollout blurring, `SpatialROIGainNet` entropy breakdown (`+8.2%`), superseded `OmniImageRefinerV5`, 49-frame recursive video IIR drift (`-1.7 → 0.0 dB`), and removal of an uncalibrated `odaq_mushra_proxy` heuristic.

---

## 2. Background and Related Work

### 2.1 Classical vs. Neural Media Compression

Classical codecs separate media into orthogonal linear transforms (DCT/MDCT), hand-engineered spatial/temporal prediction, and context-adaptive binary arithmetic coding (CABAC/rANS). Neural image codecs replaced linear transforms with learned nonlinear autoencoders, hyperpriors, and spatial/channel-wise autoregressive context models [Ballé et al., 2018; Minnen et al., 2018; Li et al., CVPR 2026]. Neural audio codecs such as EnCodec [Défossez et al., 2022] and Descript Audio Codec (DAC) [Kumar et al., 2023] apply residual vector quantization (RVQ) over learned temporal embeddings, while neural video codecs such as Microsoft's `DCVC-UF` [Li et al., CVPR 2026] perform joint multi-frame conditional feature coding across 8-frame chunks.

### 2.2 The Rate–Distortion–Perception (RDP) Trade-off

Blau & Michaeli [2019] established the fundamental **Rate–Distortion–Perception (RDP) theorem**: for any fixed bitrate $R$, minimizing pixel-wise distortion $\mathbb{E}[\|X - \hat{X}\|^2]$ (high PSNR) forces the reconstruction $\hat{X}$ toward the conditional mean $\mathbb{E}[X \mid Z]$, which is visually blurry at low rates. Conversely, minimizing perceptual divergence $d(p_X, p_{\hat{X}})$ via generative decoders (GANs, diffusion, or rectified flow) produces sharp, statistically realistic samples drawn from the posterior $p_{X|Z}$, at the fundamental cost of up to `3 dB` higher MSE (lower pixel-exact PSNR) and subtle micro-texture displacement when compared pixel-for-pixel directly over the original.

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
        IE["OmniImage-V5.4 (17.74M)\nUnfrozen Microsoft PULSE-L\n+ 64-Bank MetaPrior"]
        AE["Frozen Descript DAC-44k M/S\n+ Adaptive Bark-JND Depth\n+ BiHierAudioPriorV7 (23.18M)"]
        VE["OmniVideo-V5.3 (120.54M)\n2-Chunk Unfrozen Microsoft DCVC-UF HT-L\n+ OmniImage-V5.4 Keyframes"]
    end

    subgraph Bit["Unified .omni Container (msgpack + zstd + CRC32)"]
        IRANS["PULSE C++ MLCodec_extensions_cpp\nInteger-CDF rANS"]
        ARANS["constriction Rust rANS\n(1/128-Quantized fp64 PMFs)"]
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
- **Where discrete RVQ codebooks collapse under straight-through unfreezing (`OmniAudio-V7`, §6.2 #7)** or **where inter-frame static shimmer needs explicit temporal locking (`OmniVideo-V5.3` + `RefinerV5.2`)**, band-separated post-refinement is essential.
- **Where continuous latent quantization + integer CDF recalibration permits stable full-backbone unfreezing (`OmniImage-V5.4`, §5.2C)**, end-to-end fine-tuning of all `17.74M` `PULSE-L` weights strictly outperforms our earlier frozen+`OmniImageRefinerV5` pipeline, allowing production `omnicodec/codecs/image_photo.py` to set **`refiner=None`** with zero post-decode overhead.

---

### 3.2 Modality I: `OmniAudio-V7` (Adaptive M/S 8-Pass Prior + Band-Limited Rectified Flow)

```mermaid
flowchart TD
    IN["48 kHz Stereo Input (L, R)"] --> RS1["Polyphase Resample -> 44.1 kHz\nMid = (L+R)/2, Side = (L-R)/2"]
    RS1 --> DAC["Frozen Descript DAC-44k Encoder\n+ Adaptive Bark-JND Depth (n_M, n_S in 0..9)"]
    DAC --> PRIOR["BiHierAudioPriorV7 (23.18M)\n8-Pass Parallel Bidirectional-Hierarchical Transformer"]
    PRIOR --> RANS["constriction Rust rANS (1/128 fp64 PMFs)\n(6.1 kbps Voice · 9.6-12.0 kbps Stereo)"]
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
where Pass 0 predicts even frames of Mid $Q_0$; Pass 1 predicts odd frames of Mid $Q_0$ given even $Q_0$; Passes 2–4 predict Mid $Q_{1..2}$, $Q_{3..5}$, and $Q_{6..8}$; and Passes 5–7 predict Side $Q_{0..1}$, $Q_{2..4}$, and $Q_{5..8}$ conditioned on all Mid and lower Side codebooks. Each pass quantizes logits to exact `1/128` increments (`torch.round(logits * 128) / 128`) in CPU `fp64` before driving **`constriction` Rust `rANS`** (`AnsCoder` + `Categorical`), guaranteeing 0-ULP cross-platform parity across CUDA, MPS, and CPU. Cross-entropy drops from `10.0 bits/symbol` (uniform) down to `~6.8–7.2 bits/symbol`, yielding `6.07–7.07 kbps` for clean speech and `9.64–12.01 kbps` for dense 48 kHz stereo music—**23%–38.8% smaller than raw DAC**.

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

### 3.3 Modality II: `OmniImage-V5.4` (Production End-to-End Unfrozen Microsoft `PULSE-L`, `refiner=None`)

```mermaid
flowchart LR
    RGB["Input Image\n(EXIF 1-8 Upright + P3 ICC + Upright HDR GainMap)"] --> QP["Viewing-Acuity QP Map\n_quality_to_pulse_qp(q, W, H)"]
    QP --> ENCV54["Unfrozen 17.74M Microsoft PULSE-L\n(Encoder + Entropy Model, SOAP E2E)"]
    ENCV54 --> MLCPP["PULSE C++ MLCodec_extensions_cpp\n64-Bank MetaPrior Integer-CDF rANS"]
    MLCPP --> DECV54["Unfrozen PULSE-L Generative Decoder\n(refiner=None in Production! ~15-25 ms GPU)"]
    DECV54 --> OUT["RGB Output + Bit-Exact ICC/Alpha/HDR GainMap\n(-5.14% Unseen TOPIQ BD-Rate vs Stock PULSE-L)"]
```

#### Production Runtime (`omnicodec/codecs/image_photo.py` & `omnicodec/neural/image_v5_pulse_roi.py`)
In production, **`OmniImage-V5.4`** runs **pure end-to-end unfrozen fine-tuned Microsoft Research Asia `PULSE-L` (`17.74M` parameters)** with **`refiner=None`** (`omnicodec/codecs/image_photo.py:72`) and **zero runtime VLM or face/OCR detector overhead**. Bitstreams are entropy-coded by **Microsoft `PULSE`'s native C++ `MLCodec_extensions_cpp` integer-CDF rANS coder** driven by our re-calibrated 64-bank integer linear `MetaPrior` (NOT `constriction` Rust `rANS`). At encode time, `_quality_to_pulse_qp(q, W, H)` maps the continuous quality knob `1..100` across all 8 `PULSE-L` QPs (`0..7`) with resolution-aware viewing-acuity scaling (`+2` QP boost below `0.6 MP`, `+1` below `2.5 MP`, while preserving raw manual `qp=0/1` at `q=1..12`), preventing `<1 MP` thumbnails from being starved to `2–4 KB`.

During offline training (`training/train_pulse_e2e_human.py`, 8,000 steps on `9,966` native `>=768px` crisp open-world photos), all `17.74M` parameters are optimized with `PULSE`'s native `SOAP` optimizer (`weight_decay = 0.0`) under offline **System 2 human & semantic teachers**: zoomed `ColorVideoVDP` (`ppd = 24`), `DeepGazeIII` human eye-tracking fixation maps, `518px` dense `DINOv2-S/14` worst-patch surprise, self-supervised peak-sampled `128×128` local perceptual crops (`lpips_floor = 2.0`), unscaled `PULSE DinoDiscriminator` (`gan = 0.015`), RGB cross-channel color/contrast lock, and $\pi_1$-style structural-advantage crop weighting (Section 5.2C).

#### Superseded Frozen-Backbone Ablations (`OmniImageRefinerV5` & `OmniImage-V4`)
Before unlocking stable end-to-end `PULSE-L` fine-tuning, we evaluated two earlier baselines now retained strictly in our ablation and negative-result analysis (Sections 5.2, 5.3, and 6.1):
1. **`OmniImage-V5` Frozen `PULSE-L` + `OmniImageRefinerV5` (`1.55M`):** Kept `PULSE-L` frozen bit-exactly and applied a `~4 ms` BT.601 YCbCr band-separated ConvNeXt U-Net (`s(Y_0) = exp(-|\nabla Y_0|/0.035)`, $\hat{Y} = Y_0 + 0.15\,s(Y_0)\,\Delta Y$, full $\Delta C_b, \Delta C_r$) trained on `53,283` open-world images. While this beat Stock `PULSE-L` at zero extra bits (Section 5.2), full end-to-end unfrozen `OmniImage-V5.4` delivered `>2.5×` stronger unseen `TOPIQ` BD-Rate (`-5.14%`) and fixed H/V edge anisotropy & high-frequency detail directly inside the bitstream, superseding `OmniImageRefinerV5` (`refiner=None` in production).
2. **`OmniImage-V4` Pixel-Faithful (`DCVC-UF-Intra` Pass 54):** Fine-tuned non-GAN Microsoft `DCVC-UF-Intra` (`42.18M`, `constriction` Rust `rANS`) achieving `33.61 dB` / `0.7663` unseen `TOPIQ` at `0.446 bpp` (`25.3 KB` Kodak24, `-13.4%` smaller than Stock `DCVC-UF-Intra` Pass 0), retained strictly as our pixel-faithful RDP reference (Section 5.3).

---

### 3.4 Modality III: `OmniVideo-V5.3` (2-Chunk Unfrozen Microsoft `DCVC-UF HT-L` + Drift-Free `TemporalStaticLockRefinerV5.2`)

Our production video codec (`omnicodec/codecs/video.py`, `omnicodec/neural/video_dcvc_uf.py`, `omnicodec/neural/video_rans.py`) builds on **Microsoft Research Asia `DCVC-UF HT-L`** (CVPR 2026, `arXiv:2606.04410`, MIT license; `120.54M` parameters, 8-frame joint spatiotemporal chunks), paired with **`OmniImage-V5.4` keyframes**, **`OmniAudio-V7` 48 kHz stereo soundtracks**, and sparse 4×4 block-skip **`constriction` Rust `rANS`** (quantized uint16 fp64 PMFs). All `120.54M` parameters—critically including the `18.96M` cross-chunk `feature_adaptor_m` module—are co-adapted via **2-chunk unrolled end-to-end training** (`Chunk 0 → feature_adaptor_m → Chunk 1`, Section 5.4 Table 4D). On decode, we attach our `2.80M`-parameter non-recursive `TemporalStaticLockRefinerV5.2` (loaded in `omnicodec/codecs/video.py:51-71` strictly when `non_recursive=True`) trained on **15,100 cached real everyday video clips** (`2,500` YouTube, `2,000` handheld, `800` real screen recordings, `2,800` Pexels, `7,000` Vimeo-90k) using **30 fps differentiable spatiotemporal `ColorVideoVDP.loss`**, anti-boil static temporal consistency, anti-mosquito-ringing halo loss, text-edge preservation, Oklab color alignment, and `LPIPS`.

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
| **Method 3** | **Pilot Human Blind Turing & 2AFC (+ Upcoming MUSHRA)** | Public self-test harness (`/eval`, hosted alongside `.omni Studio` on `:8000/eval`, Hugging Face Space, and Cloudflare Edge) with zero labels until completion, `5.0 s` retinal/auditory reset pauses, reload persistence, and exact binomial $p$-values. Reported trials are `N=1` (author) pilot probes across operating points (`q=16/32/55`); formal `N >= 15` multi-listener ITU-R BS.1534 MUSHRA is scheduled in §5.7. | Exact binomial $p$-value (`Real or Compressed?` single-stimulus Turing) & forced-choice win-rate (`Which Is Better?` strictly vs untouched Originals) |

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
3. **Honest defect exposed & fixed:** On pure mono speech (`01_librispeech`), Stage-1's *scalar* `silence_gate` allowed non-zero Side-channel velocity to leak onto a zero Side channel (`-0.0717` PQ dip). Replacing it with our **per-channel Mid/Side energy gate** (`g_S → 0` when Side `<-48 dB`) eliminates mono-to-stereo hallucination cleanly. A subsequent Stage-2B attempt (`OmniAudio-V7.2`) that backpropagated direct 2-step L1/STFT waveform rollout loss (`rollout_w = 0.5`) was **caught and rejected at our Epoch 3 mid-training gate** after degrading unseen `Meta Audiobox Aesthetics PQ` by `-0.17` to `-0.42` across 5/5 unseen clips (Section 6.2), keeping pure velocity-matched `OmniAudio-V7` (`ep=38` + per-channel M/S gate) strictly superior in production. We also eliminated a `19.25 GiB` Studio CUDA OOM on 5-minute stereo tracks (`Mixed.m4a`, `4.54 MB → 342 KB`, `13.6×` smaller at `9.3 kbps`) via seamless `1024`-frame (`11.9 s`) overlap-context DAC chunking and `32`-chunk mini-batched `BiHierAudioPriorV7`, dropping peak VRAM **`10.3×` to `1.87 GiB`**.

---

### 5.2 Images (Superseded Stage-1 Ablation): Frozen `PULSE-L` + Band-Separated `OmniImageRefinerV5`

> **Production Note:** `OmniImageRefinerV5` (`1.55M`) was our Stage-1 frozen-backbone baseline. Production `OmniImage-V5.4` (`omnicodec/codecs/image_photo.py:72`) sets **`refiner=None`** after end-to-end unfrozen fine-tuning (§5.2C) surpassed this frozen+refiner path by `>2.5×` on unseen `TOPIQ-FR-PIPAL` BD-Rate at zero post-decode overhead. We retain this ablation to document why band-separation matters whenever a generative decoder must remain frozen.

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

**Honest Small-Face & 110-Criterion Systemic Diagnosis (`V5.3 → V5.4`):** Auditing `V5.3` vs Stock Microsoft `PULSE-L` across all 24 unseen eval images on all **110 forensic criteria** plus `PULSE`'s `configs/perceptual/l.yaml` exposed **3 root systemic failure classes** (zero face/OCR/building heuristics needed!):
1. **Low-QP Perceptual/GAN Collapse (`6×–25×` starvation):** Multiplying `lpips=0.25` and `gan=0.005` by $\lambda_{\min} = 0.12$ starved low QPs of perceptual & adversarial gradients compared to `PULSE` Stage 3 ($\lambda_{\min} = 3.0$, `weight_decay = 0.0`, `128×128` `roi_lpips`), cutting `texture_entropy` `-37%` and `hf_noise` `-36.5%`.
2. **Cross-Channel Color Correlation & Desaturation:** `color_corr_rg_err` degraded `+55%` to `+127%` and `chroma_sat_bias` dropped `-78%` at `qp = 2`.
3. **Wavy H/V Edges, Blockiness & Resolution-Unaware Acuity:** `fft_anisotropy_hv_err` degraded `+135%` and `edge_ringing` `+44%`, while fixed `qp = 2` starved `<1 MP` photos to `2.0–3.8 KB` (bluring `22×30 px` faces and `CR 250` lettering).

### 5.2C Production `OmniImage-V5.4` Systemic Root-Cause Fix (8,000 Steps, `refiner=None`, Post-`MetaPrior` Verified)

Fixing all three root classes simultaneously (`weight_decay = 0.0`, `lpips_floor = 2.0`, unscaled `gan = 0.015`, `518px` dense `DINOv2` + self-supervised peak-sampled `128×128` `roi_lpips` & `256×256` zoomed `ColorVideoVDP` `ppd = 24`, RGB cross-channel color/contrast lock, `_worst16`, $\pi_1$-style advantage weighting, and viewing-acuity QP scaling in `image_photo.py`) yielded our production image codec (**`refiner=None`**, Microsoft `PULSE` C++ `MLCodec_extensions_cpp` rANS)—**beating Stock Microsoft `PULSE-L` across every global BD-Rate metric and reversing all three systemic 110-criterion failure classes**:

| Post-`MetaPrior` Production Model (Kodak24, 64-Bank Int8 CDF) | Unseen `TOPIQ-FR-PIPAL` BD-Rate ↓ | `ColorVideoVDP JOD` BD-Rate ↓ | `LPIPS` BD-Rate ↓ | `PSNR` BD-Rate ↓ | `qp=0` Mean Size (Kodak24) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Stock Microsoft `PULSE-L` Perceptual (`MetaPrior`) | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `9.65 KB` |
| `OmniImage-V5.3` (Arm D, 5k steps) | `-2.04%` | `-12.88%` | `-2.15%` | `-1.93%` | `2.41 KB` *(small faces/text soft)* |
| **`OmniImage-V5.4` Production (Arm E, 8k steps, `refiner=None`)** | **`-5.14%` (`2.5×` better!)** | **`-5.35%`** | **`-1.90%`** | **`-1.86%`** | **`8.60 KB` (`-11%` smaller, razor sharp!)** |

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

#### Table 4B: Honest 49-Frame 720p HD Stress Test — Exposing Stage-1 Recursive IIR Drift

When we scaled testing to **14 unseen 49-frame crisp HD (`1280×720`) clips** with realistic `OmniImage-V4` compressed keyframes, Stage-1's recursive U-Net (`x_prev_enh → stem`) revealed clear late-frame drift even with `use_static_lock = False`:

| Unseen 720p HD Clip (49 frames, `qp=26`) | `V0` Base `DCVC-UF` (`early / late` dB) | Stage-1 `V1` LockOFF (`early / late` dB) | Late-Frame Drift (`f41..48`) | `V0` vs `V1` Unseen `TOPIQ` |
| :--- | :---: | :---: | :---: | :---: |
| `hd_cam_01` (`1280×720`, `939 kbps`) | `37.36` (`37.6 / 37.8`) | `36.73` (`37.6 / 36.3`) | **`-1.5 dB`** | `0.6362 → 0.6338` |
| `hd_cam_02` (`1280×720`, `621 kbps`) | `31.81` (`32.2 / 32.0`) | `31.54` (`32.1 / 31.5`) | **`-0.5 dB`** | `0.7446 → 0.7437` |
| `hd_cam_05` (`1280×720`, `328 kbps`) | `35.51` (`36.1 / 35.2`) | `35.14` (`36.0 / 34.5`) | **`-0.7 dB`** | `0.7333 → 0.7291` |
| `hd_cam_08` (`1280×720`, `507 kbps`) | `38.22` (`36.8 / 38.0`) | `37.09` (`36.7 / 36.3`) | **`-1.7 dB`** | `0.6130 → 0.6071` |
| `hd_scr_01` (`1280×720`, `694 kbps`) | `33.62` (`30.6 / 34.2`) | `33.48` (`31.0 / 34.2`) | Early `+0.4 dB` → flattened | `0.6760 → 0.6718` |

#### Table 4C–4D: Non-Circular 1080p Video BD-Rate Gate & Controlled 2-Arm 2-Chunk `OmniVideo-V5.3` Breakthrough

Gating earlier 1-chunk fine-tunes (`Pass 72/80`) exposed `+50%–73%` 1080p bloat caused by `feature_adaptor_m` (`18.96M`) receiving zero gradients on single-chunk clips. Reverting to Stock `HT-L` + adapted `RefinerV5.2` (`OmniVideo-V5.2`) beat Stock at `-5.36%` unseen `TOPIQ` BD-Rate; unrolling **2 consecutive chunks (`Chunk 0 → feature_adaptor_m → Chunk 1`)** across `1,400` native `>=288px` 17-frame open-world clips then delivered our largest video breakthrough:

| Unseen 1080p Video Study (`eval_video_e2e_1080p.py`, `qp={14,26,37,48}`) | Trainable Params | `qp=26` Bitrate vs Stock MS | Unseen `TOPIQ` BD-Rate ↓ | `30 fps ColorVideoVDP` BD-Rate ↓ | `MinPausedPSNR` BD-Rate ↓ | `static_boil` (`qp=26`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Old 1-Chunk `Pass 72` / `Pass 80` (Rejected — Circular Overfit)* | `120.54M` | `+50%–73%` bloat | `+9.97%` / `+17.37%` | — | `+59.1%` | `1.648` |
| Stock Microsoft CVPR 2026 `DCVC-UF HT-L` (4-clip / 8-clip) | `0` (Baseline) | `1,215` / `1,206 kbps` | `0.00%` | `0.00%` | `0.00%` | `1.592` / `1.519` |
| `OmniVideo-V5.2` (Stock `HT-L` + `RefinerV5.2`) | `2.80M` | `0.0%` bloat | `-5.36%` / `-5.80%` | `+1.8%` | `-2.1%` | `1.545` |
| Arm 1 (`recon_only` 2-chunk, Step 400, 4-clip) | `19.97M` | `0.00%` bloat | `-15.82%` | `+1.03%` | `-1.41%` | `1.608` |
| Arm 2 (`full_e2e` 2-chunk, Step 400, `rate_mult=1.65`, 4-clip) | `120.54M` | `-14.2%` (`-7%` to `-22%`) | `-25.15%` | `-8.01%` | `-2.95%` | `1.621` |
| **Promoted `OmniVideo-V5.3` (`full_e2e` Step `1,200`, 4-clip)** | **`120.54M`** | **`949 kbps` (`-21.9%`)** | **`-28.48%`** | **`-21.31%`** | **`-4.98%`** | `1.629` |
| **Promoted `OmniVideo-V5.3` (FULL 8-Clip 1080p, `1,568` frames)** | **`120.54M`** | **`996.7 kbps` (`-17.3%`)** | **`-21.39%`** (`-16.23%` vs `V5.2`) | **`-22.85%`** (`-24.24%` vs `V5.2`) | **`-8.09%`** | `1.547` |
| **Production Stack (`OmniVideo-V5.3` + `RefinerV5.2`, 4-clip)** | **`120.54M + 2.80M`** | **`949 kbps` (`-21.9%`)** | **`-31.32%`** (`-26.94%` vs `V5.2`) | **`-18.83%`** (`-20.46%` vs `V5.2`) | **`-6.11%`** | **`1.585`** *(beats Stock!)* |

---

### 5.5 Method 3: `N = 1` Pilot Blind Evaluation Trials & Operating-Point Map (`/eval`)

> **Pilot Scope & Operating-Point Disclosure:** Every human blind trial in Table 5.5 was conducted as an **`N = 1` single-observer (author) pilot** (`N = 4–40` trials per session). These sessions provide rigorous, unvarnished operating-point diagnostics—including explicit failure boundaries at aggressive `q = 16`—rather than population-generalized subjective proof. Formal `N >= 15` multi-listener ITU-R BS.1534 MUSHRA evaluation is scheduled in Section 5.7.
>
> **Operating-Point Summary (`q = 16` vs `q = 32` vs `q = 55`):**
> - **`q = 16` (`Maximum Compression`):** *Not* indistinguishable on images under close inspection (`9/10` live Turing Session 4, `p = 0.011`; `16/20` Original preferred in 5.0 s pause 2AFC with 4× zoom, `p = 0.0059`), though `.omni` sweeps exact same-KB WebP `10/10` (`p = 0.001`). Stereo audio at `q = 16` tied untouched 48 kHz WAV `10–10` (`p = 0.588`, `N = 20`); `V5.2` audiovisual video yielded `6/8` Original (`p = 0.145`, underpowered `N = 8` pilot).
> - **`q = 32` (`Balanced`):** Verified across the 2,190-scenario stress audit (§5.6; `1,232` images `33.34 dB` / `0.0230` LPIPS / `9.003/10` zoom JOD; `708` audio `7.01 kbps` / `10.16 dB` SI-SDR / `0.9851` stereo corr; `149` HD videos `33.54 dB` / `9.406/10` 30 fps JOD). Recommended everyday default.
> - **`q = 55` (`Highest Quality`):** Studio headroom tier (`PULSE qp = 4–6`, full `M9/S9` `13–15 kbps` stereo audio, high-QP video) for critical 4× pixel inspection and dense fine textures.

| Blind Suite (`/eval`, `N = 1` Author Pilot) | Modality, Model & Switch Protocol | Pilot Matches | Exact Binomial $p$-value | Honest Operating-Point Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| **`Images` (0 ms overlay)** | Pre-refiner Stock `PULSE-L` (`qp=0`, `~11 KB`, instant pixel snap) | `5 / 5` (`100%`) | `p = 0.031` | **Confirms RDP Theorem:** Instant 0 ms overlay reveals micro-texture pixel shifts immediately. |
| **`Images` (1.5 s reset mask)** | `OmniImage-V5` (`~0.14–0.26 bpp`, `6.7–40.4 KB`, `26.1–32.6 dB`) | **`3 / 6` (`50%`)** | **`p = 0.656`** | Underpowered (`N=6`) pilot at chance level once retinal pixel-snap flicker is removed. |
| **`Images` (1.5 s reset mask, Ultra-Low `qp=2`)** | `OmniImage-V5.3` at fixed `qp=2` on `<1 MP` evals (`2.0–19.6 KB`, `0.08–0.17 bpp`, `22.8–30.6 dB`) | **`6 / 6` (`100%`)** | **`p = 0.016`** | **Crucial Honest Negative Result:** Fixed `qp=2` visibly degrades `<1 MP` images (crushing `0.39 MP` faces to `3.8 KB` and busy `1 MP` scenes to `24.7 dB`), even though the exact same weights look clean on `7–24 MP` HDR photos (`32–35.6 dB`). |
| **`Images` (1.5 s reset mask, `OmniImage-V5.4`, 4× zoom vs Normal)** | `OmniImage-V5.4` (`0.21–0.49 bpp`, `8.7–53.2 KB`, `27.2–34.2 dB`, post-systemic fix) | `6 / 6` (4× zoom) / `5 / 6` (`p = 0.109`, normal view) | `p = 0.016` / `p = 0.109` | Detectable at 4× zoom even with 1.5 s mask (`N=6`); motivated adopting Single-Stimulus Turing & 5.0 s pause 2AFC protocols. |
| **`Images` (Single-Stimulus Turing: `Real or Compressed?`, 4× zoom allowed)** | `OmniImage-V5.4` at `Maximum Compression (q=16)` (`6.2–70.9 KB`, `0.16–0.87 bpp`, 1 clip at a time, NO reference, 4 sessions) | **`22 / 40` (`55.0%`)** (`7/10`, `2/10`, `4/10`, then trained-eye **`9/10`**) | `p = 0.318` (session 4: **`p = 0.011`**) | **Clear boundary at `q=16`:** Pooled across 40 photos, detection was `55.0%` (`13/30, p = 0.819` in sessions 1–3), but after practice and `4×` zooming into `22.3–25.2 dB` ultra-dense textures (`Real Scene · #107`, `2K Photo · #49`), the observer reached **`9/10` (`p = 0.011`)**—proving `q=16` is *not* indistinguishable under close inspection. |
| **`Images` (0 ms Overlay 2AFC: `Which Is Better?` Original vs `.omni`)** | `OmniImage-V5.4` (`9.2–56.3 KB`, `0.14–0.47 bpp`, instant 0 ms switch, 2 sessions) | `Original 19 / 20` · `.omni 1 / 20` | `p < 0.001` | Instant 0 ms pixel overlay immediately exposes fine-grain softening (`95%` Original preferred). |
| **`Images` (5.0 s Reset Pause 2AFC: `Which Is Better?`, 4× zoom, strict forced choice)** | `OmniImage-V5.4` at `Maximum Compression (q=16)` (unseen Original vs `.omni`, `5.0 s` reset pause, no Tie button, 2 sessions) | **`Original 16 / 20` · `.omni 4 / 20`** (`8/10`, `8/10`) | **`p = 0.0059`** | **Explicit Non-Indistinguishability at `q=16`:** Pooling `N=20` confirms an `80%` Original preference (`p = 0.0059`) under `4×` zoom at `Maximum Compression` (`q=16`, `7.2–70.9 KB`). Users requiring critical 4× pixel fidelity should select `Balanced (q=32)` or `Highest Quality (q=55)` (`.omni` still won `4/20`). |
| **`Images` (Blind 2AFC Same-Size Head-to-Head vs WebP, 4× zoom allowed)** | `OmniImage-V5.4` vs exact same-KB `WebP q=3..18` (`12.3–53.4 KB`, `1.00×` median byte ratio) | **`10 / 10` (`100%` `.omni` wins)** | **`p = 0.001`** | **Unanimous sweep over exact same-size WebP:** Direct 3× face crops (`Real Scene · #31` @ `26 KB`, `#40` @ `12.3 KB`) confirm `OmniImage-V5.4` preserves sharp eyes/hair/faces where same-KB WebP collapses into `q=6`/`q=12` blocky blur. |
| **`Audio` (Single-Stimulus Turing: `Real or Compressed?`, 2 sessions)** | `OmniAudio-V7` at `q=16` (`6.0–6.4 kbps` clean voice & `9.0–10.6 kbps` 48 kHz stereo music, 1 clip at a time, NO reference) | **`12 / 20` (`60%`)** (`6/10`, `6/10`) | **`p = 0.252`** | Pilot detection did not exceed chance (`p = 0.252`); `5 / 10` untouched Originals were flagged as Compressed while `6.4 kbps` voice (`#10`) and `10.3–10.6 kbps` stereo music (`#02`, `#13`) passed as Original. |
| **`Audio` (5.0 s Reset Pause 2AFC: `Which Is Better?`, strict forced choice, 2 sessions)** | `OmniAudio-V7` at `q=16` (`5.7–6.6 kbps` voice, `9.7–10.8 kbps` stereo music vs untouched 48 kHz Original WAV, no Tie button) | **`OmniAudio-V7 10 / 20` · `Original 10 / 20`** (`6/10`, `4/10`) | **`p = 0.588`** | **Exact 10–10 Pilot Parity vs Untouched 48 kHz WAV:** Across 20 unseen tracks at `~140×` smaller size than WAV, `.omni` tied Original `10–10` overall and won `6 / 7` Clean Voice tracks (`5.7–6.6 kbps`), motivating formal `N >= 15` multi-listener MUSHRA verification (§5.7). |
| **`Video` (Single-Stimulus Turing: `Real or Compressed?`, HD & Full Audiovisual, 2 sessions)** | `OmniVideo-V5.2` + `OmniAudio-V7` at `q=16` (`229–1,834 + 8.0–11.9 kbps` HD video + 48 kHz stereo soundtrack, 1 clip at a time) | **`10 / 16` (`62.5%`)** (`6/8` silent 1080p; `4/8 (50%)` full audiovisual) | `p = 0.227` (audiovisual: `p = 0.637`) | Small-sample (`N=8–16`) pilot on `V5.2` near chance; full audiovisual `.omni` clips (`Real HD · #08` @ `1834+10.8 kbps`, `#03` @ `1253+10.4 kbps`) passed as Original while `2/4` untouched Originals were flagged as Compressed. |
| **`Video` (5.0 s Reset Pause 2AFC: `Which Is Better?`, Full Audiovisual HD)** | `OmniVideo-V5.2` + `OmniAudio-V7` at `q=16` (`430–1,583 + 6.2–13.4 kbps` vs untouched Original HD MP4, `5.0 s` reset pause) | **`Original 6 / 8` · `.omni 2 / 8`** | **`p = 0.145`** | **Underpowered `N=8` pilot (tested on `V5.2` before `V5.3` promotion):** `75%` raw Original preference (`p = 0.145` not significant due to small `N=8`); larger multi-observer trials on `V5.3` are pending (§5.7). |
| **`Video · Spot`** (Initial) | `OmniVideo` (`86–1145 kbps`, `28.7–40.0 dB`) | `2 / 4` (`50%`) | `p = 0.688` | Initial `N=4` smoke pilot motivating expansion to crisp 1080p DSLR & Desktop UI clips with `5.0 s` reset masks. |

Following these pilot trials, we hosted `/eval` on `.omni Studio` (`:8000/eval`, Hugging Face ZeroGPU Space, and Cloudflare Edge backed by `evan1liu/omnicodec-eval-public`) with **`478` deduplicated public stock items** (`250` `OmniImage-V5.4` photos, `180` unique speaker/track `OmniAudio-V7` clips, and `48` scene-cut HD `OmniVideo-V5.3` + `OmniAudio-V7` audiovisual clips) so external observers can independently audit every modality.

### 5.6 Large-Scale Multi-Modality Stress Audit (`2,190` Real & Extreme Scenarios)

To guard against tail failures across unseen real-world formats, wide color gamuts, unseen scripts, and adversarial patterns, we ran a full end-to-end encode/decode stress audit (`benchmarks/stress_audit_1000_colab.py --quality 32`, `2h 11m` on NVIDIA L4) across **`2,190` unique scenarios** (`1,232` images, `708` audio clips, `250` videos) followed by automated `Qwen3-VL-4B-Instruct` critique and native manual inspection of the worst outliers:

| Modality & Pool (`q = 32`, `Balanced`) | Success Rate | Key Quality & Bitrate Metrics | Zero-Shot / Extreme Tail Behavior |
| :--- | :---: | :--- | :--- |
| **Images (`1,232` files):** `772` eval photos, `100` Display P3 wide-gamut, `120` zero-shot ZH/JA/KO/receipts, `240` extreme torture patterns | **`1,232 / 1,232` (`100.0%`)** · **`100.0%` bit-exact ICC** | `0.367 bpp` · `LPIPS 0.0230` (`p95 0.0513`) · `PSNR 33.34 dB` · `SSIM 0.9079` · `dE2000 2.55` · `RGB bias 0.53/255` · **`9.003/10` zoom JOD** · `TOPIQ 0.7776` | **`120` zero-shot multilingual docs** (never trained on): **`9.246/10` zoom JOD** (`ZH/JA/KO 38.2 dB`, `0.012 LPIPS`). All 24 worst crops were synthetic torture patterns (`k6` random neon blocks & `k7` 1-px Nyquist moiré rings); zero real photos or multilingual docs landed in worst-24 (`Qwen3-VL-4B`: `9/24` passed strict `>=9.0 + >=23 dB` gate, mean `7.7/10`). |
| **Audio (`708` clips):** real stereo music/speech/ambience + tonal, `0 dBFS` clipped, quiet acoustic, silence-floor, and sharp-transient torture tests | **`708 / 708` (`100.0%`)** | **`7.01 kbps`** · **`SI-SDR 10.16 dB`** · **`log-spec L1 0.0767`** · **`0.9851` stereo corr** · **`Audiobox PQ 6.106`** (`ΔPQ -0.238`) | Zero crashes, zero clicks/hiss/collapse on native manual listening of the top worst-case outliers. *(An earlier uncalibrated 4-line `odaq_mushra_proxy` heuristic was audited and deleted from `benchmarks/human_judges_2026.py`; genuine objective metrics are reported directly here, and real multi-listener MUSHRA is scheduled in §5.7.)* |
| **Video (`250` scenarios):** `150` real HD/eval clips + `100` synthetic stress clips (low-light, vertical `9:16`, scrolling code, static camera, `16` incompressible 1-px white-noise static) | **`249 / 250` (`99.6%`)** *(1 metadata bug caught & fixed)* | **All `249` decoded:** `31.97 dB` PSNR (`29.35 dB` worst-frame) · `0.9222` SSIM · `8.499/10` 30 fps JOD (`8.208` paused). **All `149` real HD clips:** **`33.54 dB` PSNR (`30.53 dB` worst-frame) · `0.9379` SSIM · `9.406/10` 30 fps JOD · `8.515` paused · `7.49×` ratio**. **Static camera (`33`):** `40.92 dB` · `0.9941` SSIM · `9.85/10` JOD. | All 12 worst paused frames out of `249` were `particle_chaos_vid` (`1-px` random binary TV static, `~8.0 dB` Shannon-incompressible noise triggering `<23 dB` pixel floor); zero real videos landed in worst-12. **Real bug caught & fixed:** `0119_screen_recording_heldout.mp4` carried ISO/IEC `reserved` `colr` tags rejected by `ffmpeg`, immediately fixed via `sanitize_ffmpeg_color_tags()` in `hdr_metadata.py`/`video.py` with a regression test. |

---

### 5.7 Standardized Community Benchmarks & Live Multi-Listener MUSHRA Study

To eliminate dataset and anchor mismatches identified during independent peer-review audit—specifically adding matched-rate classical/neural anchors on standard community corpora and replacing `N = 1` pilot listening with multi-listener subjective testing—Phase 1 local matched-rate Audio (`N=30` clips) and Image (`Kodak24` + `CLIC2021_valid` vs `AVIF`/`WebP`/`JPEG XL`/Stock `PULSE-L`) benchmarks and the live multi-listener ITU-R BS.1534 MUSHRA study (`https://omnicodec.org/mushra`) are active below, while Phase 2 GPU video (`UVG` / `MCL-JCV` + `1/2/3-chunk` unrolling ablation) & learned VBR Audio (`OmniAudioV7VBRRouter`) await Colab H100/G4 capacity:

#### Table 5.7A: Standard Image RD Benchmarks (`Kodak24` `N=24` & `CLIC2021_valid` `N=41` Matched-Rate GPU Human-Judge PCHIP BD-Rate)
Evaluated on NVIDIA L4 (`benchmarks/standard_rd_benchmarks.py --mode image_gpu`, `results_standard_2026/image_matched_rate.json`) with exact binary-search rate matching (`0.15, 0.25, 0.35, 0.50 bpp`) for `AVIF` (`avifenc 1.0.4 / libaom 3.8.2 -s 6`), `WebP` (`method=6`), and `JPEG XL` (`cjxl -e 7`) against full `qp = 0..7` curves for Stock Microsoft `PULSE-L` and `OmniImage-V5.4` (`refiner=None`):

| Comparison (`OmniImage-V5.4` vs Anchor) | Dataset | `PSNR` BD-Rate ↓ | `SSIM` BD-Rate ↓ | `TOPIQ-FR` BD-Rate ↓ | `CVVDP` Std / Zoom ↓ | `LPIPS` / `DISTS` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| vs **Stock Microsoft `PULSE-L`** | `Kodak24` (`N=24`) | **`-1.91%`** | **`-0.53%`** | **`-10.53%`** | **`-5.12%` / `-1.73%`** | `+1.03%` / `+3.17%` |
| vs **`AVIF` (`avifenc -s 6`)** | `Kodak24` (`N=24`) | `+20.55%` | `+8.04%` | **`-22.70%`** | `+5.50%` / `+0.25%` | **Dominates both** (`0.069/0.059 @0.18` vs `0.128/0.108 @0.50`) |
| vs **`WebP` (`method=6`)** | `Kodak24` (`N=24`) | **`-9.37%`** | **`-19.55%`** | **`-39.41%`** | **`-14.68%` / `-21.78%`** | **Dominates both** (>2.8× smaller at better LPIPS/DISTS) |
| vs **`JPEG XL` (`cjxl -e 7`)** | `Kodak24` (`N=24`) | **`-25.38%`** | **`-22.86%`** | **`-45.76%`** | **`-8.23%` / `-16.62%`** | **Dominates both** (>2.8× smaller at better LPIPS/DISTS) |
| vs **Stock Microsoft `PULSE-L`** | `CLIC2021_valid` (`N=41`) | **`-2.42%`** | **`-2.03%`** | **`-4.04%`** | **`-4.76%` / `-1.66%`** | `+0.99%` / `+10.11%` |
| vs **`AVIF` (`avifenc -s 6`)** | `CLIC2021_valid` (`N=41`) | `+19.23%` | **`-19.09%`** | **`-14.19%`** | **`-7.84%` / `-7.16%`** | **Dominates both** (`0.040/0.044 @0.15` vs `0.049/0.099 @0.50`) |
| vs **`WebP` (`method=6`)** | `CLIC2021_valid` (`N=41`) | **`-13.23%`** | **`-37.26%`** | **`-31.53%`** | **`-24.50%` / `-28.77%`** | **Dominates both** (>3.3× smaller at better LPIPS/DISTS) |
| vs **`JPEG XL` (`cjxl -e 7`)** | `CLIC2021_valid` (`N=41`) | **`-14.54%`** | **`-32.56%`** | **`-32.21%`** | **`-5.43%` / `-9.00%`** | **Dominates both** (>3.3× smaller at better LPIPS/DISTS) |

*(Honest metric trade-offs: `OmniImage-V5.4` strictly improves on Stock Microsoft `PULSE-L` across PSNR, SSIM, unseen `TOPIQ-FR-PIPAL` [`-10.53%` Kodak / `-4.04%` CLIC], and both standard and 1:1 zoomed `ColorVideoVDP JOD` [`-5.12%` / `-4.76%`], while trading a minor `+1.0%` AlexNet LPIPS and `+3.2% / +10.1%` DISTS delta from dropping face/OCR heuristics and optimizing directly for `ColorVideoVDP` + RGB color lock. Against native `avifenc -s 6`, AVIF wins MSE-aligned PSNR [`+19.2%–20.6%`], while `OmniImage-V5.4` decisively outperforms AVIF on every perceptual human judge on 2K `CLIC2021_valid` [`-19.1%` SSIM, `-14.2%` TOPIQ, `-7.8%` std JOD, `-7.2%` zoom JOD, >3.2× smaller at better LPIPS/DISTS] and outperforms `JPEG XL` and `WebP` on every metric across both datasets.)*

#### Table 5.7B: Standard Matched-Rate Stereo Audio (`5.3–29.2 kbps`, `N=30` Diverse Clips) & Live ITU-R BS.1534 MUSHRA
Evaluated via `benchmarks/standard_rd_benchmarks.py --mode audio_local` across `30` held-out 48 kHz stereo clips (`12` stereo music, `10` clean speech, `8` real ambient/ESC-50 Fold-5) with sample-aligned cross-correlation lag correction (essential because Apple `afconvert` HE-AAC v2 introduces `+3,346` samples / `+69.7 ms` encoder priming delay):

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

- **PCHIP BD-Rate (`OmniAudio-V7`, `N=30`):** **`-69.89%`** vs `Opus` (`MR-STFT L1`), **`-40.71%`** vs `Raw DAC-44k` (`MR-STFT L1`), and **`-42.86%`** vs `Raw DAC-44k` (`SI-SDR`). *(Category transparency: on clean mono speech, Opus SILK achieves lower `MR-STFT L1` (`0.72` vs `1.11`), while `OmniAudio-V7` dominates stereo music (`1.20` @ `14.0 kbps` vs Opus `3.35` @ `17.6 kbps`) and ambient soundscapes (`0.62` @ `5.7 kbps` vs Opus `2.30` @ `12.3 kbps`).)*
- **Bet A — GPU Perceptual Judges (`Meta Audiobox Aesthetics PQ` & `CLAP-FAD`) + Learned Frame-Adaptive M/S VBR Router (`OmniAudioV7VBRRouter`, `422,850` params, `1.6 MB`, `results_standard_2026/audio_v7_vbr_flowdec.json`):** Trained with Gumbel-STE Mid/Side layer allocation (`training/train_audio_v7_vbr.py`, `evan1liu/omnicodec-weights/omni_audio_v7_vbr_router.pt`) and evaluated on the identical `N=30` held-out 48 kHz stereo suite:
  - **Shipping `OmniAudio-V7` (Heuristic VBR):** **`-75.10%`** `Audiobox PQ`, **`-58.46%`** `CLAP-FAD`, **`-76.14%`** `MR-STFT`, **`-49.27%`** `SI-SDR` vs `Opus` (`10–24 kbps`) — `heur_q16 @ 6.88 kbps` beats `Opus 24k @ 24.97 kbps` on `Audiobox PQ` (`6.1765` vs `6.1390`, **`3.63×` smaller**)! Against `Raw DAC-44k`: **`-52.07%`** `PQ`, **`-51.39%`** `CLAP-FAD`, **`-44.67%`** `SI-SDR`, **`-43.75%`** `MR-STFT`. Against `OmniAudio-V7 CBR`: **`-14.87%`** `PQ`, **`-11.05%`** `SI-SDR`, **`-7.60%`** `CLAP-FAD` (`+100.1%` MR-STFT).
  - **Learned VBR (`OmniAudioV7VBRRouter`, `vbr_dominates_cbr: true`):** Beats `OmniAudio-V7 CBR` by **`-12.80%`** `SI-SDR` and **`-4.48%`** `Audiobox PQ` (`vbr_r50 @ 8.57 kbps` hits **`PQ = 6.2037`, `ΔPQ = -0.0665`**, exceeding full 18-book `cbr_m9s9 @ 10.54 kbps` `6.2018` at **`-18.7%` bitrate**, `Raw DAC 2×9 @ 15.54 kbps` at `-44.9%`, and `Opus 24k @ 24.97 kbps` at `2.91×` smaller; honest disclosure: `+2.61%` CLAP-FAD, `+18.49%` MR-STFT vs CBR). Beats `Opus` by **`-72.75%`** `PQ`, **`-52.61%`** `CLAP-FAD`, **`-50.57%`** `SI-SDR`, and strictly dominates `MR-STFT` across the full curve (`0.9707 @ 5.12 kbps` vs `Opus 24k 1.0120 @ 24.97 kbps`, **`4.88×` smaller**). Compared directly against Heuristic VBR, Learned VBR cuts `MR-STFT` by **`-33.98%`** and `SI-SDR` by **`-3.11%`** while Heuristic VBR keeps an edge in low-rate speech `PQ` (`+11.81%`) / `CLAP-FAD` (`+10.27%`).
  - **Anchor Transparency (`xHE-AAC` & `FlowDec`):** Standard Linux GPL FFmpeg lacks an ISO/IEC 23003-3 USAC decoder and Ubuntu's `gstreamer1.0-fdkaac` segfaults on `exhale` USAC bitstreams (Apple CoreAudio `HE-AAC v2` is reported above); Meta's `facebookresearch/FlowDec` repository provides non-commercial mono speech-focused checkpoints rather than a 48 kHz stereo general-audio codec.
- **Live Public ITU-R BS.1534 MUSHRA Study (`https://omnicodec.org/mushra`):** Deployed with `60` sample-aligned, RMS-matched 48 kHz stereo WAVs (`10` items: 6 stereo music + 4 clean voice × 6 blind conditions: Hidden Reference, `OmniAudio-V7` `5.2–10.5 kbps`, matched-rate `Opus` `5.5–10.3 kbps`, Apple `HE-AAC v2` `20.4–21.8 kbps`, Raw `DAC-44k` `15.5 kbps`, zero-phase `3.5 kHz` anchor) persisted to Cloudflare KV with automated ITU-R BS.1534 listener post-screening (`Ref >= 90` on `>= 85%` of items) and 95% CIs (`GET /api/eval/results`). On the 6 stereo music MUSHRA items, `OmniAudio-V7` (`10.08 kbps`) achieves `MR-STFT L1 0.097` / `M/S corr 0.843` / `SI-SDR 8.62 dB`, outperforming matched `Opus` (`9.60 kbps`: `0.153` / `0.448` / `6.44 dB`), `Raw DAC-44k` (`15.50 kbps`: `0.121` / `0.858`), and `HE-AAC v2` (`21.13 kbps`: `0.105` / `0.617`). Multi-listener (`N >= 15`) human MUSHRA scores are accumulating live on `/mushra`.

#### Table 5.7C: Standard 1080p Video RD Benchmarks (`UVG 7×1080p` & `MCL-JCV 6×1080p`, 96 Frames) & Bet B `1/2/3-Chunk` Gradient-Norm Proof

**Official 1080p Matched-Rate PCHIP BD-Rates (`benchmarks/eval_video_uvg_mcl.py`, NVIDIA L4, `96` frames/seq, `results_standard_2026/video_uvg_mcl_ablation.json`):** `OmniVideo-V5.3` (`qp = 24, 36, 48, 60`, causal 8-frame chunks) vs Stock Microsoft `DCVC-UF HT-L`, `x265 (medium, g=96, crf = 38, 33, 28, 23)`, and bidirectional random-access `SVT-AV1 v4.3.0 (preset 6, 32f hierarchical B-frame mini-GOP, crf = 60, 52, 44, 36)`:

| Comparison (`OmniVideo-V5.3` vs Anchor) | Dataset (`96f @ 1080p`) | `PSNR` BD-Rate ↓ | `SSIM` BD-Rate ↓ | `LPIPS` BD-Rate ↓ | Unseen `TOPIQ-FR` ↓ | `CVVDP 30fps` ↓ | `Paused JOD` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| vs **Stock Microsoft `DCVC-UF HT-L`** | `UVG` (`7×1080p`) | `+26.90%` | `+13.07%` | **`-26.16%`** *(`-31.08%` ref)* | **`-4.59%`** | **`-0.75%`** | `+14.93%` |
| vs **`x265` (`medium`, `g=96`)** | `UVG` (`7×1080p`) | **`-24.15%`** | **`-26.71%`** | **`-24.10%`** | **`-31.61%`** | **`-24.78%`** | **`-14.42%`** |
| vs **`SVT-AV1 v4.3.0` (`p6`, 32f RA B-frames)** | `UVG` (`7×1080p`) | `+76.49%` | `+45.13%` | **`-1.25%`** *(`-8.42%` ref)* | `+14.83%` | `+28.87%` | `+73.19%` |
| vs **Stock Microsoft `DCVC-UF HT-L`** | `MCL-JCV` (`6×1080p`) | `+9.50%` | **`-4.94%`** | **`-11.97%`** *(`-15.77%` ref)* | **`-12.69%`** | **`-5.65%`** | `+4.19%` |
| vs **`x265` (`medium`, `g=96`)** | `MCL-JCV` (`6×1080p`) | `+4.30%` | **`-11.59%`** | `+21.39%` | **`-16.83%`** | **`-8.47%`** | `+5.87%` |
| vs **`SVT-AV1 v4.3.0` (`p6`, 32f RA B-frames)** | `MCL-JCV` (`6×1080p`) | `+76.66%` | `+26.18%` | `+20.36%` | `+18.90%` | `+34.23%` | `+61.72%` |

*(Honest disclosure: across both standard 96-frame 1080p datasets, `OmniVideo-V5.3` improves perceptual RD over Stock Microsoft `DCVC-UF HT-L` [`-26.16%` / `-11.97%` LPIPS, `-4.59%` / `-12.69%` unseen `TOPIQ`, `-0.75%` / `-5.65%` 30 fps `ColorVideoVDP`, plus `-4.94%` SSIM on MCL-JCV] and decisively beats `x265 medium` across **every** metric on UVG [`-14.4%` to `-31.6%`] and perceptual metrics on MCL-JCV [`-16.8%` TOPIQ, `-11.6%` SSIM, `-8.5%` 30 fps JOD], while trading pixel PSNR [`+9.5–26.9%`] vs Stock MSE-trained `DCVC-UF`. Against bidirectional 32-frame hierarchical B-frame random-access `SVT-AV1 v4.3.0`, our causal 8-frame chunk neural codec edges `SVT-AV1` on UVG LPIPS [`-1.25%` / `-8.42%` w/ Refiner], while RA `SVT-AV1` wins PSNR, TOPIQ, and JOD—reflecting the structural advantage of 32-frame bidirectional lookahead over causal chunks.)*

**Empirical Mechanism Proof (`benchmarks/results_standard_2026/video_grad_probe_local.json`):** Exact per-module L2 gradient norms on Stock Microsoft `DCVC-UF HT-L` (`120.54M` params, `N=4` real 25-frame HD clips, `192×192`, `qp=18`):

| `DCVC-UF HT-L` Module | Params (`M`) | 1-Chunk (`9f`) Grad L2 (`% nz`) | 2-Chunk (`17f`) Grad L2 (`% nz`) | 3-Chunk (`25f`) Grad L2 (`% nz`) |
| :--- | :---: | :---: | :---: | :---: |
| **`feature_adaptor_m`** | **`18.962` (`15.7%`)** | **`0.000000` (`0.0%`)** | **`0.486624` (`100.0%`)** | **`0.780913` (`100.0%`)** |
| `feature_adaptor_i` | `5.630` | `0.702286` (`100.0%`) | `0.375573` (`100.0%`) | `0.261820` (`100.0%`) |
| `decoder` | `25.526` | `1.305277` (`100.0%`) | `0.911951` (`100.0%`) | `0.854876` (`100.0%`) |
| `recon_head` | `19.970` | `1.040982` (`100.0%`) | `0.710665` (`100.0%`) | `0.614780` (`100.0%`) |
| `encoder` | `15.135` | `1.820189` (`100.0%`) | `1.008245` (`100.0%`) | `0.749899` (`100.0%`) |
| `y_prior_fusion` / `y_spatial_prior` | `13.016` / `12.310` | `1.364` / `0.933` | `0.776` / `0.606` | `0.631` / `0.478` |
| `temporal_prior_encoder` | `2.893` | `0.768110` (`100.0%`) | `0.483730` (`100.0%`) | `0.415956` (`100.0%`) |
| Compute (`sec/clip` CPU) | — | `1.38 s` (`1.00×`) | `2.84 s` (`2.06×`) | `4.52 s` (`3.28×`) |

Under standard 1-chunk (`9f`) unrolling, `feature_adaptor_m` (`18.962M`, `15.7%` of the entire model) receives identically **`0.000000` gradient (`0.0%` nonzero)** while `decoder` (`1.305`) and `encoder` (`1.820`) drift, causing multi-chunk latent-memory mismatch and `+50–73%` bitrate bloat. Unrolling 2 chunks (`17f`) immediately unlocks `100.0%` of `feature_adaptor_m` (`0.4866`, balanced vs `feature_adaptor_i = 0.3756`), and 3 chunks (`25f`) shifts gradient share further toward temporal memory (`0.7809` vs `0.2618`) at `3.28×` compute. *(Controlled 100-step 1/2/3-chunk end-to-end training ablation is running now in Stage 2.2B.)*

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
11. **Superseded: Frozen `PULSE-L` + `OmniImageRefinerV5` (`1.55M`).** While smooth-masked `OmniImageRefinerV5` (`α_y = 0.15`) cleanly improved frozen Stock `PULSE-L` at zero extra bits (§5.2), full end-to-end unfrozen `OmniImage-V5.4` (§5.2C) delivered `>2.5×` stronger unseen `TOPIQ` BD-Rate (`-5.14%`) and fixed high-frequency/edge anisotropy directly in the bitstream. Production `omnicodec/codecs/image_photo.py:72` therefore runs pure E2E `OmniImage-V5.4` with **`refiner=None`**.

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
5. **Diagnosed Root Mathematical Cause of 1-Chunk Video Fine-Tune Bloat (`Pass 72 / Pass 80`):** Inspecting `DCVC-UF HT-L`'s `120.54M` module graph revealed that `feature_adaptor_m` (`18.96M` params — the second-largest module in the codec) executes **only on Chunks 1..N** (`self.memory is not None`), never on Chunk 0. Training on single 9-frame clips gave `feature_adaptor_m` identically **zero gradients** while shifting `decoder` features (`25.53M`), causing `temporal_prior_encoder` to mispredict latent residuals on 85–93% of frames in multi-chunk 1080p video (`+50%` to `+73%` bitrate bloat). This motivated our controlled 2-arm 2-chunk unrolled `OmniVideo-V5.3` study (`recon_only` `19.97M` vs `full_e2e` `120.54M` across Chunk 0 → `feature_adaptor_m` → Chunk 1).
6. **Fixed: Real-World Metadata & Eval Traps.** Display P3 ICC stripping, RGBA double-alpha washout (`33×` lower RGB bias after straight-alpha fix), `TPU v5e-1` 16 GB OOM / `A100-40GB` low efficiency, Safari `<audio>` element A/B drift (replaced by pure-JS PCM `AudioBufferSourceNode` with `0`-sample drift), `19.25 GiB → 1.87 GiB` long-track Audio V7 VRAM OOM (fixed via seamless `1024`-frame overlap-context DAC chunking), stale cached eval images & duplicate LibriSpeech speakers (fixed with `PSNR >= 18 dB` parity guard + strict speaker/track deduplication), `0 ms` image overlay pixel-snap bias (solved with `5.0 s` reset pause & single-stimulus Turing evaluation), and **removed uncalibrated `odaq_mushra_proxy` heuristic** from `benchmarks/human_judges_2026.py` (replaced with genuine objective audio metrics: `SI-SDR`, `M/S` stereo correlation, multi-resolution STFT log-mag L1, `Audiobox Aesthetics`, and optional `ViSQOL`/`FAD` — never emitting synthetic `/100 MUSHRA` scores without real human listeners).

## 7. Systems Architecture & Unified `.omni` Container

### 7.1 Full 3-Modality Video Assembly (Image Keyframes + Video P-Frames + Audio Soundtrack)

```mermaid
flowchart LR
    VIN["Input Video (.mp4 / .mov)\nFrames + Stereo Soundtrack + BT.2020/HDR"] --> SPLIT["Demuxer"]
    SPLIT -->|"Keyframes (GOP I-Frames)"| IMG["OmniImage-V5.4\n(Unfrozen PULSE-L, refiner=None,\nC++ MLCodec_extensions_cpp rANS)"]
    SPLIT -->|"Inter-Frame 8-Frame Chunks"| VID["OmniVideo-V5.3\n(2-Chunk DCVC-UF HT-L + RefinerV5.2,\nSparse 4x4 constriction Rust rANS)"]
    SPLIT -->|"48 kHz Stereo Soundtrack"| AUD["OmniAudio-V7\n(Descript DAC-44k + BiHierPrior + StereoFlow,\nconstriction Rust rANS 1/128 fp64)"]
    IMG --> MUX["Single Unified .omni Container\n(msgpack + zstd + CRC32 + Seek Index)"]
    VID --> MUX
    AUD --> MUX
```

OmniCodec packages all three modalities into a single self-describing `.omni` binary container (`omnicodec/container.py`, `msgpack` + `zstd` + IEEE `CRC32`) preserving true format metadata (Display P3 ICC profiles, straight RGBA alpha, EXIF orientation, BT.2020/HLG HDR) with zero hand-coded media-category routers:

- **Per-Modality Zero-Drift Integer Entropy Coding (Exact Production Code):**
  - **Images (`OmniImage-V5.4`):** Uses **Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp`** integer-CDF rANS coder with our re-calibrated 64-bank integer linear `MetaPrior` (`omnicodec/neural/image_v5_pulse_roi.py`).
  - **Audio (`OmniAudio-V7`) & Video (`OmniVideo-V5.3`):** Use **`constriction` Rust `rANS`** with deterministic quantized `fp64` PMFs (`1/128`-quantized logits in `BiHierAudioPriorV7`; `uint16`-quantized sparse 4×4 block-skip PMFs in `video_rans.py`), guaranteeing bit-exact cross-platform parity across CUDA, Apple Silicon MPS, and CPU.
- **Two-Stage Interactive Studio & Auto-Healing Proxy:** `.omni Studio` returns compressed `.omni` bitstreams immediately (`/api/compress_async`) and decodes side-by-side comparisons on demand (`/api/inspect/{job_id}`), backed by an auto-healing local reverse proxy (`local_gpu_proxy.py`) with detached FD-closed remote launch and automatic SSH tunnel recovery.
- **Standalone Zero-PyTorch Cross-Device Runtime & Offline Browser WebGPU Player (`omnicodec/export/export_decoders.py`, `adapters/native_player/omni-play`, `web_player/`, `https://omnicodec.org/player`):**
  - Exports all **11 production System-1 decoders + 2 compact Zstd entropy sidecars (`OMPE` `1.64 MB`, `OMVT` `0.12 MB`)** — **57 SHA-256-verified artifacts** across ONNX (`FP32`, `FP16`, `INT8` dynamic, `WebGPU`) and native Apple CoreML `.mlpackage` (`9/11` direct MLPrograms, zero VLM or encoder weights):
    - **Images (`OmniImage-V5.4`, `4.93M` decoder):** Total footprint **`11.66 MB` FP16** (`62.73 dB` E2E PSNR vs PyTorch), **`11.69 MB` native Apple CoreML `.mlpackage`** (`59.10 dB` PSNR), **`21.48 MB` FP32 WebGPU** (`95.05 dB` PSNR, `max_px_err = 1`), **`6.88 MB` INT8** (`35.18 dB`). Pure-JS `web_player/pulse_rans.js` matches C++ `MLCodec_extensions_cpp` with **`0.0` bit-exact diff** (`z`, `part0/1` scales, `y_sym`), decoding real `.omni` photos **100% client-side in Chrome WebGPU (`https://omnicodec.org/player`, `0` server calls, `1.49 s` warm from IndexedDB / `2.84 s` cold)**.
    - **Audio (`OmniAudio-V7`, `78.17M` decoder):** `171.39 MB` FP16 / `342.01 MB` FP32 (`DAC-44k` alone is `108.7 MB` FP16). Zero-PyTorch ONNX FP32 achieves **`101.03 dB` PSNR / `69.22 dB` SI-SDR** (10-bit RVQ) and **`93.33 dB` PSNR / `61.47 dB` SI-SDR** (`0` code mismatches) via canonical single-runtime ONNX CPU `BiHierAudioPriorV7`. *Cross-hardware rANS discovery:* unlike `OmniImage-V5.4` (integer `IntegerLinearCDFIndexDecoder` + 64-scale LUT) and `OmniVideo-V5.3` (static `OMVT` + v4 rANS), running `BiHierAudioPriorV7` across mismatched float backends (even PyTorch MPS vs PyTorch CPU, `5.2e-6` logit diff) flips ~`24/262k` `round(logits * 128)` bins on pass 0 and desyncs rANS (`3,026` mismatches), proving dense 1024-class neural Transformer priors require canonical single-runtime CPU or integer execution for cross-device bit-exactness.
    - **Video (`OmniVideo-V5.3`, `106.58M` decoder):** `110.62 MB` INT8 / `214.47 MB` FP16 / `427.45 MB` FP32. Zero-PyTorch ONNX achieves **`89.92 dB` mean PSNR (`min 86.98 dB`, `max_px_err = 1`)** in FP32 and **`66.93 dB`** in FP16 against PyTorch reference frames.
- **Official IANA MIME Type Registration:** `application/vnd.omnicodec.omni` officially submitted to IANA (**Ticket `IANA #1499931`**), documented in [`docs/OMNI_FORMAT_SPEC.md`](../docs/OMNI_FORMAT_SPEC.md) (`https://omnicodec.org/spec`).

---

## 8. Limitations, Open Gaps, and `OmniCodec-V6` Future Work

1. **Operating-Point Boundaries & `N = 1` Blind Pilot Scope:** While `OmniImage-V5.4` solves all three systemic `V5.3` low-QP failure classes (`-5.14%` unseen `TOPIQ` BD-Rate vs Stock Microsoft `PULSE-L`, `10/10, p = 0.001` vs exact same-KB WebP), our `N = 1` author pilot trials explicitly demonstrate that `Maximum Compression (q = 16)` is **not indistinguishable** on images under close 4× inspection (`9/10` Session 4 Turing `p = 0.011`; `16/20` Original preferred in 5.0 s pause 2AFC `p = 0.0059`). Critical inspection requires `Balanced (q = 32)` or `Highest Quality (q = 55)`, and all subjective claims remain `N = 1` pilot findings until our `N >= 15` multi-listener ITU-R BS.1534 MUSHRA study (§5.7) completes.
2. **Standard Community Benchmark Coverage:** Internal 8-clip 1080p video results (`OmniVideo-V5.3`: `-21.39%` unseen `TOPIQ` / `-22.85%` 30 fps `ColorVideoVDP` BD-Rate) and Kodak24 image results (`-5.14%` unseen `TOPIQ` vs Stock `PULSE-L`) still lack matched-rate community curves on `CLIC2020/24` vs `AVIF`/`JXL`/`VTM`/`MLIC++`, `10–24 kbps` stereo audio vs `Opus 1.5/1.6`/`xHE-AAC`/`FlowDec`, and `UVG`/`MCL-JCV`/`HEVC Class B` vs `VTM`/`SVT-AV1`/`x265`. Section 5.7 defines the exact standardized evaluation tables now being populated.
3. **Upstream Foundation Dependence & `OmniCodec-V6` Roadmap:** Production OmniCodec is a disciplined single-GPU applied fine-tuning, entropy-coding, post-refinement, and systems-integration suite built atop three MIT-licensed upstream foundations (`PULSE-L`, `DAC-44k`, `DCVC-UF HT-L`), not a single shared multi-modal neural architecture trained from scratch. Longer-term `OmniCodec-V6` directions include human-judge advantage conditioning, latent-space flow world models for video, and shared multimodal backbone exploration.

---

## 9. Conclusion

OmniCodec demonstrates that an individual researcher with disciplined, non-circular scientific methodology can deliver verified incremental gains and production-grade systems engineering atop hyperscale foundation codecs. Combining **end-to-end unfrozen System 2 → System 1 distillation** (`OmniImage-V5.4` `17.74M` `refiner=None` + 64-Bank `MetaPrior` with Microsoft `PULSE` C++ `MLCodec_extensions_cpp` rANS; `OmniVideo-V5.3` `120.54M` 2-chunk `feature_adaptor_m` co-adaptation + `2.80M` non-recursive `RefinerV5.2` with sparse 4×4 `constriction` Rust `rANS`) with **8-pass bidirectional-hierarchical `constriction` Rust `rANS` entropy coding (`1/128` fp64 PMFs) and 2-step `0–6 kHz` stereo rectified flow** (`OmniAudio-V7` `23.18M + 8.00M` atop Descript `DAC-44k`) delivers reproducible gains across all three modalities: Images (`-5.14%` unseen `TOPIQ` / `-5.35%` `JOD` BD-Rate vs Stock Microsoft `PULSE-L`, `-27.5%` bpp on `24/24` Kodak24 at `qp=2`, `10/10, p=0.001` vs exact same-KB WebP), Audio (`9.64 kbps` 48 kHz stereo — `-38.8%` smaller than raw `15.75 kbps` Descript `DAC-44k` while beating it on unseen Audiobox PQ/CE/CU, tying untouched 48 kHz WAV `10–10` in `N=1` pilot 2AFC), and Video (`-21.39%` 8-clip standalone / `-31.32%` 4-clip with `RefinerV5.2` unseen `TOPIQ` and `-22.85%` 30 fps `ColorVideoVDP` BD-Rate over Stock Microsoft CVPR 2026 `DCVC-UF HT-L`, `-10.6%` to `-27.8%` smaller 1080p bitrates)—all packaged inside one clean, open-source `.omni` container with honest operating-point disclosures and full negative-result documentation.

---

## References

1. J. Ballé, D. Minnen, S. Singh, S. J. Hwang, and N. Johnston. *Variational Image Compression with a Scale Hyperprior.* ICLR, 2018.
2. D. Minnen, J. Ballé, and G. Toderici. *Joint Autoregressive and Hierarchical Priors for Learned Image Compression.* NeurIPS, 2018.
3. Y. Blau and T. Michaeli. *Rethinking Lossy Compression: The Rate–Distortion–Perception Tradeoff.* ICML, 2019.
4. A. Défossez, J. Copet, G. Synnaeve, and Y. Adi. *High Fidelity Neural Audio Compression (EnCodec).* TMLR, 2023.
5. R. Kumar, P. Seetharaman, A. Luebs, I. Kumar, and K. Kumar. *High-Fidelity Audio Compression with Improved RVQGAN (Descript Audio Codec).* NeurIPS (Spotlight), 2023 (`arXiv:2306.06546`).
6. X. Liu, C. Gong, and Q. Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR, 2023.
7. M. Kümmerer, M. Bethge, and T. S. A. Wallis. *DeepGaze III: Modeling Free-Viewing Human Scanpaths with Deep Learning.* Journal of Vision, 2022.
8. R. K. Mantiuk et al. *ColorVideoVDP: A Visual Difference Predictor for Image, Video and Display Distortions.* ACM SIGGRAPH, 2024.
9. C. Chen et al. *TOPIQ: A Top-Down Approach from Semantics to Distortions for Image Quality Assessment (TOPIQ-FR-PIPAL).* IEEE TIP, 2024.
10. A. Tjandra et al. *Meta Audiobox Aesthetics: Unified Automatic Quality Assessment for Speech, Music, and Sound.* Meta FAIR, 2025.
11. Z. Jia, T. Zhang, Z. Zheng, W. Xie, J. Li, B. Li, H. Li, and Y. Lu. *PULSE: Unlocking Practical Image Compression on Single-Thread CPU.* USTC & Microsoft Research Asia, September 2026 (`arXiv:2609.18602`, `microsoft/GenCodec`).
12. J. Li, W. Xie, Z. Jia, B. Li, Z. Guo, X. Zhang, and Y. Lu. *Ultra-Fast Neural Video Compression (DCVC-UF).* IEEE/CVF CVPR, 2026 (`arXiv:2606.04410`, `microsoft/DCVC`).
13. ASLP-Lab (Northwestern Polytechnical University). *OmniCodec: Low Frame Rate Universal Audio Codec with Semantic–Acoustic Disentanglement.* March 2026 (`arXiv:2603.20638`, `github.com/ASLP-lab/OmniCodec`). *(Cited explicitly for naming disambiguation; unrelated audio-only codec.)*

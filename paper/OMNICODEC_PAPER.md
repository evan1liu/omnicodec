# OmniCodec: End-to-End Human-Perceptual Neural Compression, Band-Separated Refinement, and Zero-Drift Integer Entropy Coding Across Images, Audio, and Video

**Evan Liu**  
*Independent Researcher — University of Wisconsin–Madison*  
*December 2026 · Technical Report & Open-Source Release*

---

## Abstract

Open-source neural compression backbones trained by industrial research laboratories outperform classical transform codecs across many perceptual regimes, yet exhibit systematic visual and auditory failure modes at low bitrates and are rarely adapted end-to-end or packaged into interoperable cross-platform runtimes on a single-GPU budget. We present **OmniCodec (`.omni`)**, an open-source three-modality neural compression suite, binary container format, and cross-device WebGPU/ONNX/CoreML systems synthesis built atop three MIT-licensed foundation codecs. We systematically compare **frozen-backbone band-separated post-refinement** against **end-to-end unfrozen training-time perceptual teacher distillation** (incurring zero inference-time teacher overhead) paired with cross-hardware integer entropy coding: Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` (and pure-JS) integer-cumulative-distribution-function (CDF) range Asymmetric Numeral Systems (`rANS`) coder for images, **`PG01` phase-guarded exact-integer `constriction` Rust `rANS`** for audio, and sparse 4×4 block-skip **`constriction` Rust `rANS`** for video.

- **Images (`OmniImage-V5.5`, `refiner=None`):** We unfreeze all `18.55M` trainable parameters (`19.29M` total tensors including `0.79M` buffers) of Microsoft Research Asia's `PULSE-L` [12] using offline perceptual and semantic teachers—zoomed `ColorVideoVDP` (24 pixels per degree, `ppd`), `DeepGaze III` fixation maps, `518px` dense `DINOv2-S/14` worst-patch surprise, peak-sampled `128×128` local Learned Perceptual Image Patch Similarity (`LPIPS`) crops, unscaled `PULSE DinoDiscriminator`, RGB cross-channel color/contrast lock, and advantage-weighted crop sampling—without face or optical character recognition (OCR) detectors. Trained with the Shampoo-with-Adam-in-eigenbasis (`SOAP`) optimizer (`weight_decay = 0.0`) on `9,966` native `>=768px` open-world images (`OmniImage-V5.4`), then refined at native `1024px+` with Deep Image Structure and Texture Similarity (`DISTS`) and `LPIPS` plus weight-space model averaging and a 16-iteration 64-bank integer `MetaPrior` calibrated on `3,500` images (`OmniImage-V5.5`), production `OmniImage-V5.5` (`refiner=None`) improves on Stock `PULSE-L` across all 14/14 reported Bjøntegaard Delta Rate (`BD-Rate`) metrics: all 7/7 on `Kodak24` (`-17.78%` `TOPIQ-FR-PIPAL`, `-6.40%` standard `ColorVideoVDP`, `-4.49%` `DISTS`, `-3.91%` zoomed `ColorVideoVDP`, `-2.97%` peak signal-to-noise ratio [`PSNR`], `-0.80%` Structural Similarity [`SSIM`], `-0.49%` `LPIPS`) and all 7/7 on `CLIC2021_valid` (`-10.97%` `TOPIQ-FR-PIPAL`, `-10.18%` standard `ColorVideoVDP`, `-7.54%` `LPIPS`, `-6.66%` zoomed `ColorVideoVDP`, `-6.37%` `PSNR`, `-4.29%` `SSIM`, `-2.52%` `DISTS`). Against Fraunhofer Versatile Video Coding (`VVC` / H.266) Intra, `OmniImage-V5.5` dominates `LPIPS` and `DISTS` non-overlappingly on both corpora while trailing `VVC` Intra on the remaining 5/7 distortion and full-reference metrics (`+50.83% / +47.80%` `PSNR`, `+24.35% / +3.97%` `SSIM`, `+6.44% / +22.47%` `TOPIQ-FR-PIPAL`); it outperforms `AVIF` on all `CLIC2021_valid` perceptual metrics and `Kodak24` zoomed `ColorVideoVDP` (`-2.59%`, while trailing `AVIF` on `PSNR`) and outperforms `JPEG XL` and `WebP` on all overlapping metrics, while preserving wide-gamut International Color Consortium (`ICC`) profiles, straight alpha, Exchangeable Image File Format (`EXIF`) orientations `1–8`, and Apple High Dynamic Range (`HDR`) Gain Maps, with `25.72 MB` FP16 ONNX client-side WebGPU encoding.
- **Audio (`OmniAudio-V7`):** Built on frozen Descript Audio Codec (`DAC-44k`) [6] polyphase-resampled to and from `48 kHz` stereo, we combine adaptive Mid/Side residual vector quantization (`RVQ`) depth allocation (shipping Bark psychoacoustic heuristic default, plus a released `423K`-parameter `1.71 MB` Learned Variable Bitrate [`VBR`] v2 research router), a from-scratch `23.18M`-parameter 8-pass bidirectional-hierarchical Transformer prior (`BiHierAudioPriorV7`) with `PG01` phase-guarded exact-integer `constriction` Rust `rANS` (`0 / 7,805` cross-hardware mismatches, `148.76 dB` ONNX-vs-PyTorch `PSNR`), and an `8.00M`-parameter 2-step deterministic `0–6 kHz` Rectified Flow post-refiner (`OmniStereoFlowV7`) with independent Mid/Side energy gating. Bitrates drop `23%–38.8%` below raw stereo `DAC-44k` (`9.64–12.01 kbps` music; `5.1–9.5 kbps` mean across mixed audio) while raising unseen `Meta Audiobox Aesthetics` Production Quality (`PQ`) on 4/4 unseen stereo tracks (`+0.081` mean flow gain). On a held-out `N = 30` 48 kHz stereo corpus (Set B), Learned VBR v2 improves over constant-bitrate (`CBR`) `OmniAudio-V7` by `-13.44%` `Audiobox PQ`, `-7.19%` Contrastive Language-Audio Pretraining Fréchet Audio Distance (`CLAP-FAD`), and `-10.50%` Scale-Invariant Signal-to-Distortion Ratio (`SI-SDR`) (while `CBR` strictly dominates on multi-resolution short-time Fourier transform [`MR-STFT`] loss). On matched single-platform evaluation, shipping Heuristic VBR outperforms `Opus` (`-75.10%` `PQ`, `-76.14%` `MR-STFT`, `-58.46%` `CLAP-FAD`, `-49.27%` `SI-SDR`) and raw `DAC-44k` (`-52.07%` `PQ`). Against higher-bitrate macOS anchors (`exhale 1.2.2` Unified Speech and Audio Coding [`USAC`] with basic Spectral Band Replication [`SBR`] at `33.6–62.4 kbps` and Apple CoreAudio `HE-AAC v2` at `27.7–39.9 kbps`), raw operating points show `exhale` leading all full-reference/distributional metrics (`SI-SDR`, `CLAP-FAD`, `MR-STFT`, Side correlation) and `HE-AAC v2` leading `MR-STFT` and `SI-SDR` at `3.2–7.0×` higher bitrate, whereas `OmniAudio-V7` operates at `5.1–9.2 kbps` with `6.07–6.21` `Audiobox PQ` and true Mid/Side stereo preservation (`0.52–0.71` vs `0.32` Parametric Stereo).
- **Video (`OmniVideo-V5.4`, `refiner=None` default):** Built on Microsoft Research Asia's `DCVC-UF HT-L` [13] (`120.54M`, 8-frame chunks), we diagnose why 1-chunk fine-tuning inflated 1080p bitrates by `+50%–73%`: the `18.96M`-parameter cross-chunk `feature_adaptor_m` module receives identically `0.0000` gradient on 9-frame clips. A controlled 1/2/3-chunk unrolling ablation demonstrates monotonic gradient activation (`0.0000 → 0.6018 → 0.7810`) and official 96-frame `UVG` BD-Rate improvements. Scaling full 3-chunk (`25`-frame) unrolling (`1,600` steps on `2,032` open-world clips balancing 30 fps and paused `ColorVideoVDP` + `MSE`, `gan_w = 0.0`) eliminates our 2-chunk `OmniVideo-V5.3` stepping stone's paused-frame and `PSNR` regressions (`-27.68%` Paused Just-Objectionable-Difference [`JOD`], `-24.18%` 30 fps `JOD`, `-13.07%` `PSNR` on `UVG`). Evaluated with **`refiner=None`** across a unified 5-point quantization parameter (`qp = {12, 24, 36, 48, 60}`) grid (`TemporalStaticLockRefinerV5.2` is disabled by default in production and opt-in only, as ablation shows it regresses 5/6 `UVG`/`MCL-JCV` metrics), causal 8-frame chunk `OmniVideo-V5.4` outperforms Fraunhofer `VVC` Low-Delay (`vvencapp --preset faster`) on 6/6 `UVG` metrics (`-13.99%` `TOPIQ-FR-PIPAL`, `-9.58%` 30 fps `JOD`, `-6.44%` `PSNR`, `-5.34%` `SSIM`, `-4.54%` `LPIPS`, `-2.83%` Paused-`JOD`), Low-Delay `SVT-AV1 v4.3.0` on 6/6 `UVG` metrics (`-27.64%` to `-43.03%`) and 5/6 `MCL-JCV` metrics, and `x265` on 6/6 `UVG` metrics (`-0.15%` to `-39.65%`; 3/6 on `MCL-JCV`), while improving over Stock `DCVC-UF HT-L` on 5/6 `UVG` metrics (`PSNR +9.81%`) and 5/6 `MCL-JCV` metrics (`-18.68%` `TOPIQ`, `-18.38%` 30 fps `JOD`, `-12.78%` `SSIM`, `-12.31%` `LPIPS`, `-11.38%` Paused-`JOD`, `+0.63%` `PSNR`). Against 32-frame bidirectional anchors, `OmniVideo-V5.4` trails `VVC` Random-Access on 5/6 `UVG` metrics (winning 30 fps `JOD` `-8.21%`) and `SVT-AV1` Random-Access on 5/6 `UVG` and 6/6 `MCL-JCV` metrics; an empirical `VVC` Random-Access vs. Low-Delay control attributes `-38.56%` `PSNR` and `-40.37%` `LPIPS` directly to 32-frame lookahead. We also disclose evaluation shortcuts, `UVG` checkpoint-selection monitoring, 4-point `qp = 24..60` sensitivity, manifest parity status, negative results (§6), and `N = 1` pilot subjective bounds (§5.5).

> **Naming Disambiguation:** This project—**OmniCodec (`.omni`)**, an open-source multi-modal `.omni` container format and three-modality neural codec suite spanning Images (`OmniImage-V5.5`), 48 kHz Stereo Audio (`OmniAudio-V7`), and Video (`OmniVideo-V5.4`)—is an independent effort and is unrelated to **`ASLP-lab/OmniCodec`** (*"OmniCodec: Low Frame Rate Universal Audio Codec with Semantic–Acoustic Disentanglement"*, `arXiv:2603.20638`, March 2026, Northwestern Polytechnical University) [14], which is an audio-only speech/music/SFX codec.

---

## 1. Introduction

Classical transform codecs—JPEG, WebP, AVIF, MP3, Opus [35], H.264, HEVC, AV1, and Versatile Video Coding (`VVC` / H.266) [34]—combine hand-crafted block transforms, linear prediction, and context-adaptive entropy coding. Open-source neural foundation codecs such as Descript Audio Codec (`DAC-44k`) [6], Microsoft Research Asia's `PULSE` [12], and Microsoft Research Asia's `DCVC-UF` [13] demonstrate that learned nonlinear transforms and generative or conditional decoders can substantially reduce bitrates in perceptual regimes.

This creates a focused systems and empirical research question for an independent researcher operating on a single-GPU compute budget: *what verifiable engineering and rate–perception improvements can be achieved atop permissively licensed pretrained neural codecs, and how should those improvements be evaluated without circular proxy overfitting?* Algorithmically, the individual building blocks used in this work adapt established 2023–2026 techniques—second-order `SOAP` optimization [24] and perceptual/semantic loss distillation for learned image compression (`LIC`), variable-bitrate residual vector quantization (`VRVQ`-style straight-through estimation) [15], Transformer entropy coding of discrete audio tokens [5], conditional flow-matching audio post-filtering [18], and multi-chunk temporal unrolling of conditional video codecs [16, 17]. The contribution of **OmniCodec (`.omni`)** is an integrated three-modality systems and applied-compression synthesis: diagnosing and fixing concrete failure modes across all three modalities, introducing phase-guarded exact-integer probability mass function (`PMF`) quantization (`PG01`) for cross-hardware neural audio `rANS`, packaging all three codecs into one metadata-preserving `.omni` container with zero-PyTorch ONNX/CoreML/WebGPU runtimes, and reporting controlled ablations alongside ~23 negative results.

Raw pretrained neural codecs exhibit distinct failure modes under forensic inspection:

1. **Audio:** Fixed-depth `RVQ` tokenizers spend identical bits on empty mono side channels while still exhibiting vocal roughness, metallic transients, stereo pan collapse, and—when paired with naïve full-band generative refiners—`+5` to `+12 dB` of high-frequency hiss in quiet inter-drum gaps.
2. **Images:** Ultra-low-bitrate generative decoders (`~0.19 bpp`) synthesize plausible micro-textures, yet exhibit global color cast (`CIEDE2000 > 3.0`), portrait exposure shifts, sky banding, `2×2` foliage checkerboard artifacts, and—under poorly configured fine-tuning—low-`qp` high-frequency collapse and horizontal/vertical edge anisotropy.
3. **Video:** Neural inter-frame codecs exhibit static-background pixel shimmer ("boil"), exposure flicker, and mosquito ringing; naïve single-chunk fine-tuning starves cross-chunk memory adaptation (`feature_adaptor_m`, `18.96M` parameters) of gradients (`+50%–73%` multi-chunk bitrate bloat), while recurrent temporal post-filters drift over long sequences.

We evaluate both frozen-backbone band-separated post-refinement and end-to-end unfrozen fine-tuning across all three modalities, deploying the stronger verified configuration per modality: end-to-end unfrozen `OmniImage-V5.5` (`refiner=None`), frozen-tokenizer `OmniAudio-V7` (`BiHierAudioPriorV7` + band-limited `OmniStereoFlowV7`), and 3-chunk (`25`-frame) unfrozen `OmniVideo-V5.4` (`refiner=None` default, with non-recursive `TemporalStaticLockRefinerV5.2` available as an opt-in static-scene filter).

### Attribution: Pretrained Backbones vs. Independent Contributions

Table 0 separates upstream MIT-licensed foundations from components independently designed, trained, exported, and evaluated in this work:

| Modality (Active Status) | Pretrained Foundation Backbone (MIT License) | Independent Engineering & Training Contributions | Verified Outcome & Key Tradeoffs |
| :--- | :--- | :--- | :--- |
| **Images — Production (`OmniImage-V5.5`, `refiner=None`)** | Microsoft Research Asia `PULSE-L` [12] (`18.55M` trainable / `19.29M` total tensors, C++ `MLCodec_extensions_cpp` rANS, trained with face+OCR detectors) | Unfroze all `18.55M` trainable parameters (`SOAP`, `weight_decay=0.0`, offline `ColorVideoVDP ppd=24` + `DeepGaze III` + `518px DINOv2-S/14` + peak-sampled `128px` ROI `LPIPS` + unscaled `DinoDiscriminator` + RGB lock, zero face/OCR detectors), then native `1024px+` `DISTS`/`LPIPS` polish (`1,600` steps + model soup) + 16-iter 64-bank `MetaPrior` (`3,500` HR images) + viewing-acuity `qp` scaling (`refiner=None`) + `25.72 MB` FP16 WebGPU encoder | **14/14 BD-Rate wins vs. Stock `PULSE-L`** (`Kodak24` 7/7: `-17.78%` `TOPIQ-FR-PIPAL`, `-6.40%` std `CVVDP`, `-4.49%` `DISTS`, `-2.97%` `PSNR`; `CLIC2021_valid` 7/7: `-10.97%` `TOPIQ`, `-10.18%` std `CVVDP`, `-7.54%` `LPIPS`, `-6.37%` `PSNR`). Dominates `VVC` Intra on `LPIPS`/`DISTS`, while trailing `VVC` Intra on 5/7 metrics (`+50.83% / +47.80%` `PSNR`, `+6.44% / +22.47%` `TOPIQ`). Outperforms `AVIF` on `CLIC2021` perceptual judges and `Kodak24` zoomed `CVVDP` (`-2.59%`), and `JXL`/`WebP` on all overlapping metrics (§5.7A). |
| **Audio — Production (`OmniAudio-V7`)** | Frozen Descript `DAC-44k` [6] (`44.1 kHz` internal core, `15.54–15.75 kbps` fixed stereo) | Adaptive Mid/Side Bark-JND depth allocator (shipping Heuristic VBR default) + `23.18M` 8-pass `BiHierAudioPriorV7` trained from scratch + `PG01` phase-guarded exact-integer `constriction` Rust `rANS` (`0 / 7,805` mismatches, `148.76 dB` `PSNR`) + `8.00M` band-limited `0–6 kHz` `OmniStereoFlowV7` + released `423K` (`1.71 MB`) Learned VBR v2 research router | `-23%` to `-38.8%` lower bitrate than raw `DAC-44k` (`9.64 kbps` music) with higher `Audiobox PQ` (`7.236` vs. `7.220`). Single-platform Set B: Heuristic VBR beats `Opus` (`-75.10%` `PQ`, `-76.14%` `MR-STFT`) and `Raw DAC-44k` (`-52.07%` `PQ`); Learned VBR v2 beats `CBR` on `PQ`/`FAD`/`SI-SDR` (`-13.44% / -7.19% / -10.50%`), while `CBR` dominates `MR-STFT`. Higher-rate macOS `exhale` basic SBR (`33.6–62.4 kbps`) leads all full-reference/distributional metrics; Apple `HE-AAC v2` (`27.7–39.9 kbps`) leads `MR-STFT`/`SI-SDR` (§5.7B). |
| **Video — Production (`OmniVideo-V5.4`, `refiner=None` default)** | Microsoft Research Asia `DCVC-UF HT-L` [13] (`120.54M`, 8-frame joint chunks) | Diagnosed 1-chunk `feature_adaptor_m` (`18.96M`) zero-gradient starvation; 3-chunk (`25`-frame) unrolled E2E fine-tuning (`1,600` steps, `2,032` clips, `ColorVideoVDP 30fps + Paused-JOD + MSE`, `gan_w=0.0`) + controlled 1/2/3-chunk unrolling proof + sparse 4×4 `constriction` Rust `rANS` (`TemporalStaticLockRefinerV5.2`, `2.80M`, opt-in only) | On 5-pt (`qp=12..60`) 96-frame `UVG 7×1080p`: **6/6 vs. `VVC` LD (`faster`)** (`-13.99%` `TOPIQ`, `-9.58%` 30 fps `JOD`, `-6.44%` `PSNR`, `-2.83%` Paused-`JOD`), **6/6 vs. LD `SVT-AV1 v4.3.0`** (`-27.64%` to `-43.03%`), **6/6 vs. `x265`**, **5/6 vs. Stock `DCVC-UF`** (`+9.81%` `PSNR`). On 5-pt `MCL-JCV 6×1080p`: **5/6 vs. Stock** (`+0.63%` `PSNR`), 5/6 vs. LD `SVT-AV1`, 3/6 vs. `x265`. Trails 32-frame `VVC RA` (5/6 `UVG`) and `SVT-AV1 RA` (5/6 `UVG`, 6/6 `MCL-JCV`); 4-pt `qp=24..60` sensitivity noted in §5.7C. |
| *Prior Ablations (`V5.4` Image, `V5.3` Video, `RefinerV5`, `V4`)* | `PULSE-L` / `DCVC-UF` | `OmniImage-V5.4` (`8k`-step E2E), `OmniVideo-V5.3` (2-chunk GAN/LPIPS), `OmniImageRefinerV5` (`1.55M`), `OmniImage-V4` (non-GAN) | Retained as ablations (§5.2–5.4, §5.7, §6.1) isolating `Stock → V5.4 → V5.5` (`-16.85%` `DISTS` on `CLIC2021`) and `Stock → V5.3 → V5.4` (`-27.68%` Paused-`JOD` on `UVG`). |
| **Cross-Modality Systems & Runtime** | Open container/ONNX/WebGPU tooling | Unified `.omni` format (`msgpack` + `zstd` + `CRC32`, bit-exact Display P3 / Adobe RGB / Camera RGB `ICC`, straight RGBA alpha, `EXIF 1–8` upright `HDR` Gain Maps, Dolby Vision/HDR10), 3-knob presets (`omnicodec/presets.py`), 3-modality browser WebGPU/WASM decoder + pure-JS `PULSE`/`constriction` `rANS` + client-side WebGPU photo encoder, 336-criterion forensic audit, `/eval` & `/mushra` testbeds | Verified across `2,190` stress scenarios (`100%` bit-exact `ICC`) and zero-server browser decoding (§5.6, §7). |

### Summary of Contributions

1. **Empirical Comparison of End-to-End Distillation vs. Band-Separated Post-Refinement:** We show empirically where end-to-end unfrozen fine-tuning supersedes post-filtering (`OmniImage-V5.5`, `refiner=None`, 14/14 BD-Rate wins over Stock `PULSE-L`; `OmniVideo-V5.4`, `refiner=None`, 3-chunk `25`-frame unrolling eliminating 2-chunk `V5.3` paused-frame regressions) versus where frozen-tokenizer band-separated refinement remains necessary (`OmniAudio-V7` `0–6 kHz` Mid/Side flow after unfrozen `DAC-44k` collapsed; opt-in `TemporalStaticLockRefinerV5.2` for static-camera shimmer suppression at `0.0 dB` 49-frame drift).
2. **Adaptive Mid/Side 8-Pass Audio Prior (`BiHierAudioPriorV7`), `PG01` Phase-Guarded Exact-Integer `rANS`, and Band-Limited Stereo Flow:** We train a `23.18M`-parameter 8-pass bidirectional-hierarchical Transformer prior from scratch with Bark-JND Mid/Side depth allocation (plus a `423K`-parameter Learned VBR v2 research router), introducing `PG01` phase-guarded PMF quantization (`0 / 7,805` cross-hardware `rANS` mismatches, `148.76 dB` `PSNR`) alongside a `0–6 kHz` cosine-tapered, independently M/S-gated 2-step rectified-flow post-refiner.
3. **Mechanistic Multi-Chunk Video Unrolling Proof & Empirical `VVC` Lookahead Control:** We prove that single-chunk fine-tuning starves `DCVC-UF HT-L`'s `18.96M` `feature_adaptor_m` of gradients (`0.0000 → 0.6018 → 0.7810` across 1/2/3 chunks), scale full 3-chunk (`25`-frame) unrolling to win 6/6 `UVG` metrics against causal `VVC` Low-Delay (`faster`), Low-Delay `SVT-AV1 v4.3.0`, and `x265`, and quantify the `-23%` to `-40%` BD-Rate effect of 32-frame bidirectional lookahead via a same-encoder `VVC` Random-Access vs. Low-Delay control.
4. **Full-Stack Cross-Platform Runtime, Protocol Disclosures & Negative-Result Audit:** We ship pure-JavaScript bit-exact ports of both Microsoft `PULSE`'s `MPRI v2`/rANS coder and Rust `constriction` `rANS` paired with ONNX Runtime WebGPU, document ~23 negative experiments (§6), and disclose all evaluation protocol shortcuts, dataset splits, and runtime manifest caveats (§5.7D, §7).

---

## 2. Background and Related Work

### 2.1 Classical Standards and Neural Media Compression

Classical image, audio, and video standards—including `JPEG`, `WebP`, `AVIF`, `JPEG XL`, `Opus` [35], `HE-AAC v2`, `xHE-AAC` (ISO/IEC 23003-3 `USAC`), `HEVC/x265`, `AV1/SVT-AV1`, and `VVC/H.266` [34]—rely on hand-engineered transforms (DCT/MDCT), spatial/temporal motion prediction, and context-adaptive entropy coding.

In **learned image compression**, variational hyperpriors and spatial/channel-wise autoregressive context models [1, 2] established competitive distortion coding, followed by generative perceptual models such as `MS-ILLM` [21] and practical integerized single-thread architectures such as Microsoft Research Asia's `PULSE` [12], which uses the `SOAP` second-order optimizer [24], integer-linear CDF prediction (`MPRI v2`), and a 64-bank `MetaPrior`. In **neural audio coding**, `EnCodec` [5] paired residual vector quantization (`RVQ`) with a Transformer language model for lossless arithmetic compression, Descript Audio Codec (`DAC`) [6] improved full-band RVQ reconstruction, `Mimi`/`Moshi` [19] and `MOSS-Audio-Tokenizer` [20] explored low-frame-rate semantic-acoustic tokenization, `VRVQ` [15] introduced frame-adaptive variable-bitrate RVQ via straight-through estimation (`STE`) atop `DAC`, and `FlowDec` [18] introduced conditional flow-matching post-filtering for 48 kHz general audio. In **neural video coding**, Microsoft's conditional coding lineage progressed from `DCVC-FM` [16] (feature modulation and refresh) and `DCVC-RT` [17] (real-time model integerization) to `DCVC-UF` [13] (8-frame joint chunk coding). Across all learned codecs, cross-platform entropy coding depends on range Asymmetric Numeral Systems (`rANS`) [23], implemented in libraries such as `constriction` [22] and evaluated via Bjøntegaard Delta Rate (`BD-Rate`) [33] using Piecewise Cubic Hermite Interpolating Polynomial (`PCHIP`) integration.

### 2.2 The Rate–Distortion–Perception (RDP) Trade-off

Blau and Michaeli [3, 4] proved that minimizing pixel-wise distortion $\mathbb{E}[\|X - \hat{X}\|^2]$ (high `PSNR`) forces low-bitrate reconstructions toward the conditional mean $\mathbb{E}[X \mid Z]$, inducing blur. Minimizing perceptual divergence $d(p_X, p_{\hat{X}})$ via adversarial or flow-based decoders recovers sharp posterior textures at the cost of lower pixel-wise `PSNR` and small micro-texture shifts under instant pixel overlays. We quantify this frontier directly by comparing pixel-faithful non-generative coding (`OmniImage-V4`, `~0.45 bpp`) against generative coding (`OmniImage-V5` / `V5.5`, `~0.19–0.26 bpp`) and against 10-bit MSE/QPA `VVC` Intra and `AVIF`.

### 2.3 Perceptual Metrics and Non-Circularity

Optimizing a neural codec directly on a perceptual proxy such as `LPIPS` [26] or `DISTS` [27] and reporting the same metric risks metric gaming. Our training losses combine differentiable `ColorVideoVDP` [9], `DeepGaze III` human fixation maps [8], dense `DINOv2-S/14` patch features [25], `LPIPS`, `DISTS`, and `SSIM` [28], while keeping `TOPIQ-FR-PIPAL` [10] (trained on `PIPAL`'s 1.13M human pairwise ratings [29]), `Meta Audiobox Aesthetics` [11], `CLAP-FAD` [30, 31], and `SI-SDR` [32] strictly outside training gradients. Where `TOPIQ-FR-PIPAL` was monitored during `OmniVideo-V5.4` checkpoint selection on `UVG`, we disclose that explicitly in §5.7D and rely on untouched `MCL-JCV` [37] as the unmonitored video test set alongside `UVG` [36].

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
        IE["OmniImage-V5.5 (18.55M trainable)\nUnfrozen Microsoft PULSE-L\n+ 16-Iter 64-Bank MetaPrior"]
        AE["Frozen Descript DAC-44k M/S\n+ Adaptive Bark-JND Depth\n+ BiHierAudioPriorV7 (23.18M)"]
        VE["OmniVideo-V5.4 (120.54M)\n3-Chunk (25f) Unfrozen DCVC-UF HT-L\n+ OmniImage-V5.5 Keyframes"]
    end

    subgraph Bit["Unified .omni Container (msgpack + zstd + CRC32)"]
        IRANS["PULSE C++ MLCodec_extensions_cpp\nInteger-CDF rANS"]
        ARANS["constriction Rust rANS\n(PG01 Exact-Integer PMFs)"]
        VRANS["Sparse 4x4 constriction Rust rANS\n(Quantized uint16 PMFs)"]
    end

    subgraph Dec["Production Decoders"]
        ID["Direct PULSE-L Decoder\n(refiner=None default)"]
        AR["DAC-44k -> 48 kHz + OmniStereoFlowV7\n(8.00M, 0-6 kHz Taper + M/S Gate)"]
        VR["Direct DCVC-UF Decoder\n(refiner=None default; RefinerV5.2 opt-in)"]
    end

    I --> IE --> IRANS --> ID
    A --> AE --> ARANS --> AR
    V --> VE --> VRANS --> VR
```

### 3.1 When Band-Separated Post-Refinement Wins vs. End-to-End Fine-Tuning

Let $\hat{x}_0 = D_{\text{base}}(E_{\text{base}}(x))$ be the reconstruction of a frozen foundation codec, and let $\mathcal{P}_{\text{err}}$ and $\mathcal{P}_{\text{keep}} = I - \mathcal{P}_{\text{err}}$ separate the subspace with systematic base-codec error from the subspace where $D_{\text{base}}$ preserves accurate structure. An unconstrained post-refiner $\hat{x} = \hat{x}_0 + f_\theta(\hat{x}_0)$ trained with pixel or spectrogram regression averages across high-frequency uncertainty, softening textures in images or damping `>6.5 kHz` air in audio. Constraining the residual via
$$\hat{x} = \hat{x}_0 + \mathcal{G}(\hat{x}_0) \odot \mathcal{P}_{\text{err}}\!\left(f_\theta(\hat{x}_0)\right)$$
targets the error subspace at zero extra bitstream bits while keeping $\mathcal{P}_{\text{keep}}$ untouched. Across our three modalities, a consistent empirical boundary emerges:
- **Frozen-backbone band-separated refinement wins** in audio (`OmniAudio-V7`), where unfreezing `DAC-44k`'s continuous encoder under variable-depth `RVQ` straight-through estimation caused discrete codebook collapse (§6.2).
- **End-to-end unfrozen fine-tuning wins (`refiner=None`)** in images (`OmniImage-V5.5`) and general video (`OmniVideo-V5.4`), where continuous latent quantization and multi-chunk unrolling allow direct joint optimization of rate and perception—surpassing frozen post-refiners at zero extra decode cost. In video, our non-recursive `TemporalStaticLockRefinerV5.2` remains available strictly as an opt-in static-scene post-filter (`refiner=None` by default, §5.7C).

---

### 3.2 Modality I: `OmniAudio-V7` (Adaptive M/S 8-Pass Prior + Band-Limited Rectified Flow)

```mermaid
flowchart TD
    IN["48 kHz Stereo Input (L, R)"] --> RS1["Polyphase Resample -> 44.1 kHz\nMid = (L+R)/2, Side = (L-R)/2"]
    RS1 --> DAC["Frozen Descript DAC-44k Encoder\n+ Adaptive Bark-JND Depth (n_M, n_S in 0..9)"]
    DAC --> PRIOR["BiHierAudioPriorV7 (23.18M)\n8-Pass Parallel Bidirectional-Hierarchical Transformer"]
    PRIOR --> RANS["constriction Rust rANS (PG01 Exact-Integer PMFs)\n(5.1-9.5 kbps Diverse · 9.6-12.0 kbps Music)"]
    RANS --> DEC["DAC-44k Decoder -> 48 kHz Polyphase Resample\n-> Complex M/S STFT y_dac"]
    DEC --> FLOW["OmniStereoFlowV7 (8.00M)\n2-Step Rectified Flow Velocity v_theta"]
    DEC --> GATE["Independent Per-Channel Energy Gate\ng_M (silence) & g_S (pure mono -> 0)"]
    FLOW --> TAPER["0-6 kHz Cosine Crossover Taper w(f)\n(6.5-24 kHz DAC Air Untouched)"]
    GATE --> MIX["x = y_dac + dt * v_theta * g * w(f)"]
    TAPER --> MIX
    DEC --> MIX
    MIX --> OUT["iSTFT -> 48 kHz Stereo Output"]
```

#### Adaptive Mid/Side Depth Allocation, `BiHierAudioPriorV7` (`23.18M`), and `PG01` Exact-Integer `rANS`
Raw 44.1 kHz stereo Descript Audio Codec (`DAC-44k`, MIT license; polyphase-resampled to/from 48 kHz via `scipy.signal.resample_poly`) encodes Left and Right channels independently at 9 `RVQ` codebooks per channel (`86.13 Hz × 18 × 10 bits ≈ 15.54–15.75 kbps`). We transform stereo into Mid/Side components $M = \frac{1}{2}(L + R)$ and $S = \frac{1}{2}(L - R)$ and allocate per-frame `RVQ` depths $(n_M(t), n_S(t)) \in \{0,\dots,9\}^2$ via per-frame energy and `4–16 kHz` Bark spectral-flatness psychoacoustic masking (`omnicodec/neural/audio_v7_codec.py`, shipping Heuristic VBR default). Mono speech naturally assigns $n_S(t) = 0$, whereas wide stereo music allocates higher Side depth.

To losslessly compress discrete tokens $c_{t,q} \in \{0,\dots,1023\}$ across $Q = 18$ codebooks (`0..8` Mid, `9..17` Side) without cross-hardware drift, `BiHierAudioPriorV7` (6-layer, $d = 384$, 6-head bidirectional ConvNeXt + self-attention Transformer, `23.18M` parameters, `omnicodec/neural/audio_v7_prior.py`) models an 8-pass parallel bidirectional-hierarchical factorization over 256-frame (`~2.97 s`) chunks:
$$P(C) = \prod_{k=0}^{7} P_\phi\!\left(C^{(k)} \;\middle|\; C^{(<k)}\right)$$
where Pass 0 predicts even frames of Mid $Q_0$; Pass 1 predicts odd frames of Mid $Q_0$ given even $Q_0$; Passes 2–4 predict Mid $Q_{1..2}$, $Q_{3..5}$, and $Q_{6..8}$; and Passes 5–7 predict Side $Q_{0..1}$, $Q_{2..4}$, and $Q_{5..8}$ conditioned on all Mid and lower Side codebooks.

To avoid integerizing the entire float32 Transformer while preventing floating-point softmax rounding flips across accelerators, each pass writes a **`PG01` Phase-Guarded Exact-Integer PMF trailer** (`PG_SCALE = 256`, `PG_GROUP = 4`, guard margins `1.5e-4` relative / `5e-5` absolute on $u = 256 p$). The encoder selects an 8-bit group phase offset $\phi \in \{0,\dots,255\}/256$ moving probability masses away from half-integer boundaries before mapping quantized counts to exact integer weights $\le 2^{20} \ll 2^{53}$ for `constriction` Rust `rANS` [22]. Within FP32 tolerances (`canonical_cpu=True` in Python; WASM FP32 `forceWasm=true` in browser), `PG01` achieves `0 / 7,805` cross-hardware mismatches across MPS, CPU, perturbed logits (`±5e-5`), and ONNX CPU (`148.76 dB` ONNX-vs-PyTorch `PSNR`; legacy `1/128` streams remain decodable). Cross-entropy drops from `10.0` to `~6.8–7.2 bits/symbol`, reducing 48 kHz stereo bitrates `23%–38.8%` below raw `DAC-44k`.

As an evaluated research router alongside the shipping Heuristic VBR default, we also train `OmniAudioV7VBRRouter` (`422,850` parameters, `1.71 MB` checkpoint, `training/train_audio_v7_vbr.py`) using a `VRVQ`-style [15] **deterministic temperature-annealed sigmoid straight-through estimator (STE)**—`(nm > qi).float() + sm - sm.detach()` with `sm = sigmoid(temp * (dm - (qi + 0.5)))`, using no Gumbel noise—to predict per-frame Mid/Side depths (§5.7B).

#### `OmniStereoFlowV7` (`8.00M`) with Cosine Crossover & Per-Channel M/S Gate
Decoded `DAC-44k` audio (upsampled to 48 kHz) is mapped to a 4-channel power-law compressed complex Mid/Side Short-Time Fourier Transform (`STFT`, `N_FFT = 2048`, `hop = 512`, exponent `0.35`): $y_{\text{dac}} \in \mathbb{R}^{4 \times 1025 \times T}$. An `8.00M`-parameter 2D Time-Frequency ConvNeXt U-Net with bottleneck frequency attention predicts the rectified-flow velocity [7] $v_\theta(x_t, y_{\text{dac}}, t)$. During 2-step deterministic Euler refinement ($\Delta t = \alpha / 2$, $\alpha = 0.35$), updates are masked by:
1. **Cosine Frequency Taper ($w(f)$, crossover `5.5 → 6.5 kHz`):**
   $$w(f) = \frac{1}{2}\!\left(1 + \cos\!\left(\pi \cdot \mathrm{clip}\!\left(\frac{f - 5500}{1000},\, 0,\, 1\right)\right)\right)$$
   restricting refinement to `0–6 kHz` (vocals, bass, harmonics, stereo imaging) while leaving `6.5–24 kHz` DAC studio air untouched and hiss-free.
2. **Independent Mid/Side Energy Gate ($g_M(t), g_S(t)$):**
   $$g_c(t) = \sigma\!\left(\frac{10\log_{10}(\bar{E}_c(t) + 10^{-10}) + \tau_c}{3}\right), \quad c \in \{M, S\},\; \tau_M = 30\text{ dB},\; \tau_S = 36\text{ dB}$$
   ensuring silent gaps ($g_M \to 0$) and pure mono Side channels ($g_S \to 0$) receive zero velocity injection.

---

### 3.3 Modality II: `OmniImage-V5.5` (End-to-End Unfrozen `PULSE-L`, `1024px+` + 16-Iter `MetaPrior`, `refiner=None`)

```mermaid
flowchart LR
    RGB["Input Image\n(EXIF 1-8 Upright + P3 ICC + Upright HDR GainMap)"] --> QP["Viewing-Acuity QP Map\n_quality_to_pulse_qp(q, W, H)"]
    QP --> ENCV55["Unfrozen 18.55M Microsoft PULSE-L\n(SOAP E2E + 1024px+ DISTS/LPIPS Polish)"]
    ENCV55 --> MLCPP["PULSE C++ MLCodec_extensions_cpp\n16-Iter 64-Bank MetaPrior Integer-CDF rANS"]
    MLCPP --> DECV55["Unfrozen PULSE-L Generative Decoder\n(refiner=None default; ~15-25 ms GPU)"]
    DECV55 --> OUT["RGB Output + Bit-Exact ICC/Alpha/HDR GainMap\n(14/14 BD-Rate vs Stock PULSE-L)"]
```

#### Production Runtime (`omnicodec/codecs/image_photo.py`, `omnicodec/neural/image_v5_pulse_roi.py`)
Production `OmniImage-V5.5` runs end-to-end unfrozen fine-tuned Microsoft Research Asia `PULSE-L` (`18.55M` trainable parameters: `12.13M` encoder + `2.71M` entropy model + `3.70M` decoder; `19.29M` total state-dict tensors including `0.79M` buffers) with **`refiner=None`** and zero runtime Vision-Language Model (`VLM`) or face/OCR detector overhead. Bitstreams are entropy-coded by Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` integer-CDF `rANS` coder (and bit-exact pure-JS `web_player/pulse_rans.js`) driven by a 16-iteration 64-bank integer-linear `MetaPrior` calibrated on `3,500` high-resolution images. Resolution-aware viewing-acuity mapping (`_quality_to_pulse_qp(q, W, H)`) maps quality `1..100` across `PULSE-L` `qp ∈ {0..7}` (`+2` `qp` below `0.6 MP`, `+1` below `2.5 MP`, preserving raw manual `qp = 0/1` at `q = 1..12`) so `<1 MP` images are not under-allocated to `2–4 KB`.

During offline training (`training/train_pulse_e2e_human.py`), all `18.55M` trainable parameters are first optimized for `8,000` steps on `9,966` native `>=768px` open-world images (`OmniImage-V5.4`) using `SOAP` [24] (`weight_decay = 0.0`) with zoomed `ColorVideoVDP` (`ppd = 24`), `DeepGaze III` fixation maps, `518px` dense `DINOv2-S/14` worst-patch surprise, peak-sampled `128×128` local `LPIPS` crops (`lpips_floor = 2.0`), unscaled `PULSE DinoDiscriminator` (`gan = 0.015`), RGB cross-channel color/contrast lock, and advantage-weighted crop sampling (§5.2C). Subsequent native `1024px+` `DISTS`/`LPIPS` polishing (`1,600` steps + weight-space model soup, `training/train_image_v55_sweep.py`) followed by 16-iteration 64-bank `MetaPrior` calibration (`3,500` images) yields `OmniImage-V5.5`, eliminating `V5.4`'s residual `+1.0%` `LPIPS` and `+3.2% / +10.1%` `DISTS` shifts (§5.7A).

#### Superseded Frozen-Backbone Ablations (`OmniImageRefinerV5` & `OmniImage-V4`)
Before unlocking end-to-end `PULSE-L` fine-tuning, we evaluated two earlier image configurations retained strictly in ablations (§5.2, §5.3, §6.1):
1. **Frozen `PULSE-L` + `OmniImageRefinerV5` (`1.55M`):** Kept `PULSE-L` bitstreams frozen and applied a `~4 ms` BT.601 YCbCr band-separated ConvNeXt U-Net ($s(Y_0) = \exp(-|\nabla Y_0|/0.035)$, $\hat{Y} = Y_0 + 0.15\,s(Y_0)\,\Delta Y$, unconstrained $\Delta C_b, \Delta C_r$) trained on `53,283` open-world images. While improving over frozen Stock `PULSE-L` at zero extra bits (§5.2), full end-to-end unfrozen `OmniImage-V5.4 → V5.5` achieved substantially larger `TOPIQ-FR-PIPAL` BD-Rate savings without post-decode latency, superseding `OmniImageRefinerV5` (`refiner=None`).
2. **`OmniImage-V4` Pixel-Faithful (`DCVC-UF-Intra`, 54 epochs):** Non-generative fine-tuned `DCVC-UF-Intra` (`42.18M`, `constriction` Rust `rANS`) retained as our pixel-faithful RDP reference (§5.3).

---

### 3.4 Modality III: `OmniVideo-V5.4` (3-Chunk `25f` Unfrozen `DCVC-UF HT-L`, `refiner=None` Default)

Production video coding (`omnicodec/codecs/video.py`, `omnicodec/neural/video_dcvc_uf.py`, `omnicodec/neural/video_rans.py`) builds on Microsoft Research Asia's `DCVC-UF HT-L` [13] (`120.54M` parameters, 8-frame joint chunks), paired with `OmniImage-V5.5` keyframes, `OmniAudio-V7` 48 kHz stereo soundtracks, and sparse 4×4 block-skip `constriction` Rust `rANS` (`uint16`-quantized chunk histograms in `video_rans.py`, trading per-element Gaussian `scales_k` efficiency for 100% BF16/FP16/WebGPU zero-drift determinism). All `120.54M` parameters—including the `18.96M` cross-chunk `feature_adaptor_m` module—are co-adapted from Stock `DCVC-UF HT-L` via **3-chunk (`25`-frame) unrolled end-to-end training** (`Chunk 0 → feature_adaptor_m → Chunk 1 → feature_adaptor_m → Chunk 2`, `training/train_video_v54_3chunk.py`: `1,600` steps, `batch_size = 4`, `crop = 256`, `lr = 3.5e-5`, `weight_decay = 0.0`, `rate_mult = 1.02`, `mse_w = 0.92`, `lpips_w = 0.08`, `gan_w = 0.0` on `2,032` native `>=288px` 25-frame open-world clips, balancing 30 fps `ColorVideoVDP`, zoomed `Paused-JOD` `ppd = 24`, `MSE`, Charbonnier loss, `336px DINOv2`, and anti-boil/flicker temporal consistency).

**Production Default (`refiner=None`) & Opt-In `TemporalStaticLockRefinerV5.2` (`2.80M`):** All `OmniVideo-V5.4` benchmarks in §5.7C were evaluated with **`refiner=None`**. Because our `UVG`/`MCL-JCV` ablation (§5.7C) revealed that attaching `TemporalStaticLockRefinerV5.2` (`2.80M`, trained on `15,100` everyday clips with 30 fps `ColorVideoVDP`, anti-boil, and anti-ringing losses) improves `LPIPS` while regressing the remaining 5/6 standardized BD-Rate metrics (`PSNR`, `SSIM`, `TOPIQ-FR-PIPAL`, 30 fps `JOD`, and Paused-`JOD`), `TemporalStaticLockRefinerV5.2` is **disabled by default in production (`refiner=None`)** and exposed strictly as an opt-in static-scene post-filter.

#### Long-Horizon Stability Analysis of the Opt-In Static Refiner (`V5` Recursive → `V5.2` Non-Recursive)

```mermaid
flowchart LR
    subgraph Bad["Recursive V5 Refiner: IIR Loop (-1.57 dB Drift @ 48f)"]
        D1["x_dec[t]"] --> U1["ConvNeXt U-Net"]
        P1["x_prev_enh[t-1]"] -->|"Feedback into stem"| U1
        U1 --> S1["spatial_enh[t]"]
        S1 --> G1["Step-Only Lock\n|x_dec[t] - x_dec[t-1]|"]
        P1 --> G1
        G1 -->|"Error compounds over 48f"| P1
    end

    subgraph Good["Non-Recursive V5.2 Refiner: Bounded Lock (0.0 dB Drift)"]
        D2["x_dec[t]"] --> U2["Non-Recursive U-Net\n(Identical Dist @ f1..f1M)"]
        DP2["x_dec[t-1]"] -->|"Raw decoded only"| U2
        U2 --> S2["spatial_enh[t]"]
        S2 --> G2["Cumulative-Bounded Lock\nmax(|x_dec_dt|, |enh_t - prev_out|)\ncap <= 0.65, tau = 0.010"]
        PO2["prev_out[t-1]"] --> G2
        G2 --> OUT2["Bounded-Drift Frame[t]"]
    end
```

In our initial recursive post-refiner (`V5`), feeding the previous enhanced frame $\hat{x}_{t-1}$ back into the ConvNeXt U-Net stem formed a nonlinear infinite impulse response (`IIR`) loop:
$$\hat{x}_t = \alpha_t \hat{x}_{t-1} + (1 - \alpha_t)\big(x_t^{\text{dec}} + R_\theta(x_t^{\text{dec}}, \hat{x}_{t-1}, x_t^{\text{dec}} - x_{t-1}^{\text{dec}})\big)$$
Because `V5` trained on 8-frame clips with uncompressed keyframes, over 49-frame 720p HD clips with compressed keyframes this feedback drifted by `-0.5` to `-1.7 dB` by frames `41–48` (§5.4). `TemporalStaticLockRefinerV5.2` eliminates IIR drift by construction:
1. **Non-Recursive U-Net:** Receives only non-recursive decoded frames $[x_t^{\text{dec}}, x_{t-1}^{\text{dec}}, x_t^{\text{dec}} - x_{t-1}^{\text{dec}}, \text{edge}_t, \text{qp}]$, maintaining identical input distribution across arbitrary sequence lengths.
2. **Cumulative-Drift-Bounded Static Lock:** Bounds both single-step motion and cumulative divergence against the locked buffer:
   $$d_t = \max\!\left(\|x_t^{\text{dec}} - x_{t-1}^{\text{dec}}\|_\infty,\; \|\tilde{x}_t - \hat{x}_{t-1}\|_\infty\right), \qquad \alpha_t = 0.65 \cdot \sigma(g_\theta) \cdot \exp\!\left(-\frac{\mathrm{MaxPool}_{3\times 3}(d_t)}{0.010}\right) \cdot \mathbb{1}[\bar{d}_t < 0.08]$$
   suppressing static-background shimmer while bounding slow-pan divergence, trained with realistic compressed keyframes (`qp ∈ [36, 56]`).

---

## 4. Three-Method Verification Protocol & Mid-Training QC Gates

```mermaid
flowchart TD
    TR["Mid-Training Checkpoint\n(DeepGaze III + ColorVideoVDP + LPIPS + STFT)"] --> M1["Method 1: Held-Out Gradient Separation\n(Audio: Audiobox PQ, CLAP-FAD · Image/Video: TOPIQ-FR-PIPAL)"]
    M1 --> M2["Method 2: Controlled ON-vs-OFF Ablations\n336 Forensic Criteria (116 Audio, 110 Image, 110 Video)\n+ Standard RD Corpora & Edge Audits"]
    M2 --> M3["Method 3: Pilot Human Blind Eval (/eval)\n5.0 s Reset Pause · Two-Sided Binomial p-Value\n+ Live Public MUSHRA (/mushra)"]
    M3 --> DEC{"Improves Without\nDefects?"}
    DEC -->|"Yes"| PROMO["Promote Checkpoint -> Weights & Runtime"]
    DEC -->|"No"| CUT["Revert / Diagnose Root Cause\n(e.g., Cut SpatialROI, Disable Video Refiner Default)"]
    CUT --> TR
```

To catch proxy overfitting and deployment defects between training phases, candidate checkpoints pass three verification gates (with full methodological caveats documented in §5.7D):

| Gate | Name | Design & Invariant | Evaluation Judges / Criteria |
| :--- | :--- | :--- | :--- |
| **Method 1** | **Train-vs-Eval Gradient Separation** | Never backpropagate through evaluation judges (`TOPIQ-FR-PIPAL`, `Meta Audiobox Aesthetics`, `CLAP-FAD`). *(Caveat disclosed in §5.7D: `train_video_v54_3chunk.py` monitored `UVG` including `TOPIQ-FR-PIPAL` for checkpoint selection; `MCL-JCV` remained completely unmonitored.)* | **Audio:** `Meta Audiobox Aesthetics` (PQ/PC/CE/CU), `CLAP-FAD`<br>**Images & Video:** `TOPIQ-FR-PIPAL` (1.13M human ratings) |
| **Method 2** | **Controlled ON-vs-OFF Ablation & Standard RD** | Toggle each component ON vs. OFF on identical inputs across **336 programmatic forensic criteria** (`116` audio, `110` image, `110` video; `benchmarks/forensic100/`, `benchmarks/forensic_qc_all_modalities.py`) and standard community RD benchmarks (`Kodak24`, `CLIC2021_valid`, `N=30` stereo audio, `UVG`, `MCL-JCV`). | Bitrate (`kbps`/`bpp`), `CIEDE2000`, `abs_luma_bias`, `band_p99`, `txt_edge`, `panMax`, `static_bg_boil`, `exposure_flicker`, `mosquito_ringing`, PCHIP `BD-Rate` |
| **Method 3** | **Pilot Human Blind Probes & Live MUSHRA** | Public self-test harness (`/eval`) with hidden labels until completion, `5.0 s` reset pauses, and two-sided exact binomial $p$-values (`N=1` author pilot on pre-`V5.5`/`V5.4` models, §5.5), plus a live multi-listener ITU-R BS.1534 [38] Multi-Stimulus with Hidden Reference and Anchor (`MUSHRA`) audio study (`/mushra`, `N >= 15` target). | Two-sided exact binomial $p$-value (Single-Stimulus Turing & Forced-Choice Two-Alternative Forced Choice [`2AFC`] / `ABX`) |

---

## 5. Experimental Results

All measurements below are taken verbatim from committed JSON logs (`benchmarks/results_standard_2026/*.json`, `eval_blind_suites/results.json`) and controlled ablation runs.

### 5.1 Audio: `OmniAudio-V7` Controlled Ablation on 5 Unseen Tracks

Evaluated on an NVIDIA Blackwell RTX PRO 6000 (96 GB) across 1 unseen LibriSpeech voice clip (`16 kHz → 48 kHz` pure mono) and 4 unseen stereo `JamendoMaxCaps` songs (excluded from training):

| Unseen Track (`Orig PQ`) | Config | Bitrate (`kbps`) | Savings vs. `A0` | Unseen `Audiobox PQ` | `ΔPQ` vs. Orig | Matched-Rate Flow Gain (`A3 − A2`)* | Stereo `panMax` (`dB`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`02_jamendo_music`** (`7.1922`) | `A0` Fixed Raw DAC | `15.68` | — | `6.6539` | `-0.5383` | — | `0.61` |
| | `A2` Adapt M/S + Prior (Flow OFF) | `12.01` | `-23.4%` | `6.6490` | `-0.5432` | — | `1.24` |
| | **`A3` Full V7 MaxComp (Flow ON)** | **`12.01`** | **`-23.4%`** | **`6.7065`** | **`-0.4857`** | **`+0.0575`** | `1.19` |
| | `A4` Full V7 Balanced (`q=32`) | `13.78` | `-12.1%` | `6.7368` | `-0.4554` | — | `0.76` |
| **`03_jamendo_music`** (`6.3457`) | `A0` Fixed Raw DAC | `15.68` | — | `6.3380` | `-0.0077` | — | `0.45` |
| | `A2` Adapt M/S + Prior (Flow OFF) | `9.91` | `-36.8%` | `6.3301` | `-0.0156` | — | `2.54` |
| | **`A3` Full V7 MaxComp (Flow ON)** | **`9.91`** | **`-36.8%`** | **`6.4640`** | **`+0.1183`** | **`+0.1339`** | `2.54` |
| | `A4` Full V7 Balanced (`q=32`) | `11.78` | `-24.9%` | `6.4158` | `+0.0701` | — | `0.73` |
| **`04_jamendo_music`** (`8.0495`) | `A0` Fixed Raw DAC | `15.68` | — | `7.9607` | `-0.0888` | — | `0.98` |
| | `A2` Adapt M/S + Prior (Flow OFF) | `11.12` | `-29.1%` | `7.9758` | `-0.0737` | — | `1.52` |
| | **`A3` Full V7 MaxComp (Flow ON)** | **`11.12`** | **`-29.1%`** | **`8.0083`** | **`-0.0412`** | **`+0.0325`** | `1.53` |
| | `A4` Full V7 Balanced (`q=32`) | `12.55` | `-20.0%` | `8.0156` | `-0.0339` | — | `1.37` |
| **`05_jamendo_music`** (`7.2282`) | `A0` Fixed Raw DAC | `15.68` | — | `7.1499` | `-0.0783` | — | `0.93` |
| | `A2` Adapt M/S + Prior (Flow OFF) | `10.00` | `-36.2%` | `7.1570` | `-0.0712` | — | `3.74` |
| | **`A3` Full V7 MaxComp (Flow ON)** | **`10.00`** | **`-36.2%`** | **`7.2554`** | **`+0.0272`** | **`+0.0984`** | `3.77` |
| | `A4` Full V7 Balanced (`q=32`) | `11.36` | `-27.6%` | `7.2378` | `+0.0096` | — | `1.58` |
| *`01_librispeech` (mono 16k→48k)* (`5.2093`) | `A0` Fixed Raw DAC | `15.68` | — | `4.7661` | `-0.4432` | — | `0.02` |
| | `A2` Adapt M/S + Prior (Flow OFF) | `7.07` | `-54.9%` | `4.7454` | `-0.4639` | — | `0.00` |
| | *`A3` Early Flow (scalar gate)* | `7.07` | `-54.9%` | `4.6737` | `-0.5356` | *`-0.0717`* | `0.00` |

*\*Flow Gain (`A3 − A2`) is reported strictly at identical bitrates (`A3` vs. `A2`); `A4` (`q=32`) operates at `+13%–19%` higher bitrate than `A2` and therefore omits `A4 − A2`.*

**Key Findings:**
1. On 4/4 unseen stereo music tracks, `OmniAudio-V7` (`A3`) surpasses raw `15.68 kbps` `DAC-44k` (`A0`) on unseen `Audiobox PQ` at `23.4%–36.8%` lower bitrate (`9.91–12.01 kbps`, `36–38×` real-time flow decode), with `OmniStereoFlowV7` adding `+0.0806` mean `PQ` (`+0.0325` to `+0.1339`) at zero extra bits.
2. **Independent NVIDIA L4 Replication (8 Unseen Public Stereo Tracks):** Replicating the ablation on 8 held-out tracks (`evan1liu/omnicodec-eval-public`) yields consistent trends: `A0` Raw `DAC-44k` (`15.75 kbps`, `PQ 7.220`, `ΔPQ +0.0242`, `CE 6.150`, `CU 7.239`), `A1` Adaptive M/S Flow OFF (`9.66 kbps`, `-38.7%`, `PQ 7.189`), `A2` Adaptive M/S + Prior Flow OFF (`9.64 kbps`, `-38.8%`, `PQ 7.190`), and `A3` Full `OmniAudio-V7` MaxComp (`9.64 kbps`, `-38.8%`, `PQ 7.236`, `ΔPQ +0.0400`, `CE 6.189`, `CU 7.241`; `A4` Balanced `11.84 kbps`: `ΔPQ +0.0136`; `A5` Highest `13.76 kbps`: `ΔPQ +0.0188`).
3. **Mono Leakage & Memory Fixes:** On pure mono speech (`01_librispeech`), an initial scalar silence gate leaked Side velocity onto a zero Side channel (`-0.0717` `PQ`), resolved by independent per-channel Mid/Side energy gating (`g_S → 0` below `-48 dB`). A subsequent 2-step waveform rollout fine-tuning attempt (`rollout_w = 0.5`) was stopped at Epoch 3 after degrading unseen `Audiobox PQ` by `-0.17` to `-0.42` across 5/5 clips (§6.2). Overlap-context `1024`-frame (`11.9 s`) DAC chunking plus 32-chunk mini-batched prior inference reduced 5-minute stereo peak VRAM `10.3×` from `19.25 GiB` to `1.87 GiB`.

---

### 5.2 Images (Superseded Frozen-Backbone Ablation): Frozen `PULSE-L` + `OmniImageRefinerV5`

> **Production Note:** `OmniImageRefinerV5` (`1.55M`) was our frozen-backbone baseline. Production `OmniImage-V5.5` (`omnicodec/codecs/image_photo.py`) sets `refiner=None` after end-to-end unfrozen fine-tuning (§5.2C, §5.7A) substantially outperformed post-refinement at zero extra decode latency.

Evaluated across **30 unseen mixed-resolution images** (`24` `768×512` `Kodak24` + `3` 2K `DIV2K_valid` + `3` WebSight/ScreenQA/ChartQA) at identical frozen `PULSE-L` bitstreams (`0` extra bits). Because the 3 high-resolution 2K images inflate the 30-image mean byte size by `1.15×–1.19×` relative to `768×512` `Kodak24`, both the 30-image mean size and the exact `768×512` `Kodak24`-equivalent `KiB` (`bpp × 393,216 / 8,192`) are reported:

| Variant (`qp = 0`, `0.194 bpp`, `11.1 KB` 30-img mean / `9.31 KiB` Kodak24 eq.) | Unseen `TOPIQ-FR-PIPAL` ↑ | `PSNR` (`dB`) ↑ | `CIEDE2000` ↓ | Abs. Luma Bias (`/255`) ↓ | Smooth Banding `p99` ↓ | Text Edge Ret ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `I0`: Stock Pretrained Microsoft `PULSE-L` (Refiner OFF) | `0.7073` | `29.16` | `3.08` | `0.41` | `14.14` | `0.868` |
| `I1`: `OmniImageRefinerV5` Chroma-Only ($\alpha_y = 0.00$) | `0.7101` (`+0.0028`) | `29.26` (`+0.10`) | `2.93` | `0.41` | `14.15` | `0.866` |
| **`I2a`: `OmniImageRefinerV5` Locked ($\alpha_y = 0.15$)** | **`0.7093` (`+0.0020`)** | **`29.31` (`+0.15`)** | **`2.89` (`-0.19`)** | **`0.31` (`-24%`)** | **`13.96`** | **`0.868`** |
| `I2b`: `OmniImageRefinerV5` Smooth ($\alpha_y = 0.35$) | `0.7073` (`+0.0000`) | `29.35` (`+0.19`) | `2.88` | `0.22` | `13.81` | `0.867` |
| `I3`: Unrestricted Full Refiner ($\alpha_y = 1.00$, no mask) | *`0.6996` (`-0.0077`)* | `29.23` | `2.91` | `0.26` | *`14.23`* | `0.867` |

| Variant (`qp = 1`, `0.241 bpp`, `13.7 KB` 30-img mean / `11.57 KiB` Kodak24 eq.) | Unseen `TOPIQ-FR-PIPAL` ↑ | `PSNR` (`dB`) ↑ | `CIEDE2000` ↓ | Abs. Luma Bias (`/255`) ↓ | Smooth Banding `p99` ↓ | Text Edge Ret ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `I4`: Stock Pretrained Microsoft `PULSE-L` | `0.7273` | `29.98` | `2.85` | `0.39` | `12.95` | `0.895` |
| **`I6a`: `OmniImageRefinerV5` Locked ($\alpha_y = 0.15$)** | **`0.7290` (`+0.0017`)** | **`30.13` (`+0.15`)** | **`2.66` (`-0.19`)** | **`0.31` (`-21%`)** | **`12.78`** | **`0.895`** |

Unrestricted luminance refinement (`I3`, $\alpha_y = 1.00$) degrades unseen `TOPIQ-FR-PIPAL` by `-0.0077` due to high-frequency texture smoothing, whereas locking smooth-masked luminance at $\alpha_y = 0.15$ (`I2a`) improves all six metrics simultaneously and removes `PULSE-L`'s `2×2` foliage checkerboard pattern on 1:1 `DIV2K_valid` crops.

```mermaid
xychart-beta
    title "OmniImageRefinerV5 Band-Separation Sweep on 30 Unseen Images (qp=0, 0.194 bpp)"
    x-axis ["Stock PULSE-L", "y=0.00 Chroma", "y=0.15 Locked", "y=0.35 Smooth", "y=1.00 Full"]
    y-axis "Unseen TOPIQ-FR-PIPAL (Higher is Better)" 0.695 --> 0.713
    bar [0.7073, 0.7101, 0.7093, 0.7073, 0.6996]
    line [0.7073, 0.7101, 0.7093, 0.7073, 0.6996]
```

### 5.2B Images: End-to-End Unfrozen Perceptual Distillation (`OmniImage-V5.3`, Controlled Arms A–D)

To isolate the contribution of offline perceptual teachers without face or OCR detectors, we ran a 4-arm ablation (`training/train_pulse_e2e_human.py`) on `Kodak24` (`N = 24`, keeping `TOPIQ-FR-PIPAL` outside training gradients). Note that pre-`MetaPrior` arms (`A–D`) are measured against the **Stock Gaussian CDF** anchor (`fresh_cdfs=True`), whereas post-`MetaPrior` `OmniImage-V5.3` is measured against the **Stock `MetaPrior`** anchor, and `Arm C → Arm D` jointly upgrades the optimizer (`AdamW → SOAP`) and resolution (`512px` mixed → native `>=768px` HR):

| Training Arm (`18.55M` Trainable `PULSE-L` Unfrozen) | Optimizer & Data | BD-Rate vs. Arm A (`TOPIQ` ↓) | BD-Rate vs. Stock Anchor* (`CVVDP JOD` ↓) | BD-Rate vs. Stock Anchor* (`TOPIQ` ↓) | BD-Rate vs. Stock Anchor* (`LPIPS` / `PSNR` ↓) | Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Arm A`: CV-Only Baseline** (`MSE + LPIPS`, 8k steps) | AdamW, mixed 512px (upscaled 336–480p) | `0.00%` | `+0.37%` | `+9.26%` | `+9.34%` / `+5.1%` | Upscaled low-res inputs + AdamW degrade `PULSE-L`. |
| **`Arm B`: + Human Teachers** (`ColorVideoVDP + DeepGaze III`, no GAN) | Same AdamW, same 512px | **`-4.13%`** | **`-7.24%`** | `+4.8%` | `+10.84%` / — | Human teachers alone save `-4.13%` `TOPIQ` vs. Arm A; omitting GAN hurts `LPIPS`. |
| **`Arm C`: + Dense `DINOv2` Surprise + `DinoDiscriminator`** | Same AdamW, same 512px | **`-4.95%`** | **`-6.53%`** | `+3.9%` | `+2.96%` / — | Adding `DINOv2` + GAN cuts `LPIPS` regression `3.7×` and improves `TOPIQ` to `-4.95%` vs. Arm A. |
| **`Arm D` (`V5.3` Pre-MP):** Full Teachers + `SOAP` + Native HR | `SOAP`, `9,966` native `>=768px` HR | **`-9.54%`** | **`-12.10%`** | **`-1.51%`** | **`-1.52%` / `-1.68%`** | Jointly upgrading to native HR + `SOAP` beats Stock Gaussian CDF on all 4 metrics. |
| **`OmniImage-V5.3` (Post 64-Bank `MetaPrior`)** | 1,000 HR calib, `integer_linear_cdf`, `qp = 0..7` | — | **`-12.88%`** | **`-2.04%`** | **`-2.15%` / `-1.93%`** | Improves over Stock `MetaPrior` on all 4 metrics without face/OCR detectors. |

*\*Anchor definition (`training/train_pulse_e2e_human.py:387-390`): Pre-`MetaPrior` Arms `A–D` use Stock `PULSE-L` with Gaussian CDFs (`fresh_cdfs=True`); Post-`MetaPrior` `OmniImage-V5.3` uses Stock `PULSE-L` with `MetaPrior`.*

#### Post-`MetaPrior` 8-QP Kodak24 Operating Ladder (`V5.3`; Stock `PULSE-L qp=0` = `9.65 KiB`, `JPEG q85` = `98.1 KB`)

| Quality Knob (`1–100`) | `PULSE` `qp` | Kodak24 Mean Size | `bpp` | Size vs. Stock `PULSE-L qp=0` | Size vs. `JPEG q85` | `TOPIQ` ↑ | `ColorVideoVDP JOD` ↑ | `PSNR` (`dB`) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `q = 1..6` | `0` | `2.41 KiB` | `0.0503` | `-75%` (`4.0×` smaller) | `40.7×` smaller | `0.562` | `7.12` | `25.1` |
| `q = 7..12` | `1` | `3.41 KiB` | `0.0710` | `-65%` (`2.8×` smaller) | `28.8×` smaller | `0.618` | `7.75` | `26.2` |
| `q = 16` | `2` | `5.14 KiB` | `0.1070` | `-47%` (`1.9×` smaller) | `19.1×` smaller | `0.663` | `8.30` | `27.3` |
| `q = 32` | `3` | `8.05 KiB` | `0.1677` | `-17%` (`1.2×` smaller) | `12.2×` smaller | `0.701` | `8.74` | `28.5` |
| `q = 55` | `4` | `12.22 KiB` | `0.2545` | `+27%` | `8.0×` smaller | `0.731` | `9.14` | `29.6` |
| `q = 89..100` | `7` | `37.55 KiB` | `0.7823` | `3.9×` | `2.6×` smaller | `0.795` | `9.81` | `34.3` |

#### High-Resolution (`7–24 MP`) vs. Low-Resolution (`<1 MP`) Resolution-Acuity Analysis

Evaluating identical `OmniImage-V5.3` weights (`qp = 2`) across high-resolution smartphone photographs and `<1 MP` benchmark images revealed a strong resolution-acuity effect:

| Image Category & Resolution | Original Size | On-Disk `.omni` (`qp=2`) | Ratio | `bpp` | `PSNR` (`dB`) | Visual Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Smartphone HDR Portrait (`2316×3088`, `7.2 MP`) | `1.25 MB` | `61.3 KB` | `20.93×` | `0.0703` | `35.55 dB` | Clean facial structure (`~4,200` latent vectors on face; `0.14 s` encode) |
| Smartphone HDR Document (`3024×4032`, `12.2 MP`) | `3.43 MB` | `136.7 KB` | `25.73×` | `0.0918` | `32.12 dB` | Legible equations and subscripts, zero hallucinations (`0.24 s` encode) |
| Smartphone HDR Landscape (`5712×4284`, `24.5 MP`) | `4.24 MB` | `236.3 KB` | `18.36×` | `0.0791` | `34.38 dB` | Clean detail across 24.5M pixels |
| `kodak_08` (`768×512`, `0.39 MP`, Beach Portrait) | `~100 KB` JPEG | `3.8 KB` | `~26×` | `0.080` | `29.2 dB` | Failure: `22×30 px` faces (~3 latent cells) visibly blurred |
| `div2k_03` / `kodak_04` (`0.39–1.0 MP`) | — | `8.1–15.2 KB` | — | `0.12–0.17` | `22.8–24.7 dB` | Failure (`6/6` detected in `1.5 s` mask ABX): over-compressed at `qp=2` |

A 110-criterion forensic audit of `V5.3` against Stock `PULSE-L` across 24 unseen images exposed three systemic defects: (1) low-`qp` perceptual/GAN gradient starvation (`6×–25×` weaker when multiplying `lpips` and `gan` by $\lambda_{\min} = 0.12$, reducing `texture_entropy` `-37%` and `hf_noise` `-36.5%`), (2) cross-channel color correlation error (`+55%` to `+127%`) and chroma desaturation (`-78%`), and (3) horizontal/vertical edge anisotropy (`+135%`) plus resolution-unaware `qp` mapping that starved `<1 MP` inputs.

### 5.2C Progression from `OmniImage-V5.4` to Production `OmniImage-V5.5` (`refiner=None`)

Addressing all three systemic defects (`weight_decay = 0.0`, `lpips_floor = 2.0`, unscaled `gan = 0.015`, `518px` dense `DINOv2`, peak-sampled `128×128` `roi_lpips` & `256×256` zoomed `ColorVideoVDP` `ppd = 24`, RGB cross-channel color/contrast lock, advantage-weighted crop sampling, and viewing-acuity `qp` scaling) produced **`OmniImage-V5.4`** (`refiner=None`). A subsequent `1,600`-step native `1024px+` `DISTS`/`LPIPS` polish, weight-space model soup, and 16-iteration 64-bank `MetaPrior` calibration on `3,500` images (`training/train_image_v55_sweep.py`) produced **`OmniImage-V5.5`**, reversing `V5.4`'s `+1.0%` `LPIPS` and `+3.2% / +10.1%` `DISTS` shifts (`-16.85%` `DISTS` and `-10.38%` `LPIPS` vs. `V5.4` on `CLIC2021_valid`) to improve over Stock `PULSE-L` across all 14/14 metrics (`Kodak24` and `CLIC2021_valid`; note that `V5.4 → V5.5` changed resolution, `DISTS` weight, model soup, and 16-iteration `MetaPrior` together rather than isolating each factor individually):

| Post-`MetaPrior` Progression (`Stock → V5.3 → V5.4 → V5.5`, §5.7A) | Dataset | `TOPIQ-FR` ↓ | `CVVDP` Std / Zoom ↓ | `PSNR` / `SSIM` ↓ | `LPIPS` / `DISTS` ↓ | `qp=0` Mean `bpp` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Stock Microsoft `PULSE-L` Perceptual (`MetaPrior`) | `Kodak24` / `CLIC2021` | `0.00%` | `0.00%` / `0.00%` | `0.00%` / `0.00%` | `0.00%` / `0.00%` | `0.2019` / `0.1582` |
| `OmniImage-V5.3` (Arm D, 5k steps) | `Kodak24` (`N=24`) | `-2.04%` | `-12.88%` / — | `-1.93%` / — | `-2.15%` / — | `0.0503` |
| `OmniImage-V5.4` (8k steps, systemic fix ablation) | `Kodak24` (`N=24`) | `-10.53%` | `-5.12%` / `-1.73%` | `-1.91%` / `-0.53%` | `+1.03%` / `+3.17%` | `0.1796` |
| `OmniImage-V5.4` (8k steps, systemic fix ablation) | `CLIC2021_valid` (`N=41`) | `-4.04%` | `-4.76%` / `-1.66%` | `-2.42%` / `-2.03%` | `+0.99%` / `+10.11%` | `0.1522` |
| **`OmniImage-V5.5` Production (`1024px+` + 16-Iter `MetaPrior`, 7/7)** | **`Kodak24` (`N=24`)** | **`-17.78%`** | **`-6.40%` / `-3.91%`** | **`-2.97%` / `-0.80%`** | **`-0.49%` / `-4.49%`** | `0.2641` *(`TOPIQ 0.7753`)* |
| **`OmniImage-V5.5` Production (`1024px+` + 16-Iter `MetaPrior`, 7/7)** | **`CLIC2021_valid` (`N=41`)** | **`-10.97%`** | **`-10.18%` / `-6.66%`** | **`-6.37%` / `-4.29%`** | **`-7.54%` / `-2.52%`** | `0.2124` *(`TOPIQ 0.7795`)* |

#### 110-Criterion Systemic Forensic Autopsy Across 24 Unseen Eval Images (`Stock qp=0` vs. `V5.4`)

| Systemic Forensic Metric (24 Unseen Eval Images) | Stock `PULSE-L` `qp=0` | `V5.4 qp=0` (`-11.6%` smaller) | `V5.4 qp=2` | `V5.4` Prod Acuity (`q=16`) | Direction |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Mean Size (`KB`) / `bpp` | `16.82 KB` (`0.218`) | `14.87 KB` (`0.195`) | `18.72 KB` (`0.245`) | `24.36 KB` (`0.344`) | Smaller ↓ |
| `laplacian_var_ratio` (Micro-Sharpness) | `0.6166` | `0.6383` (`+3.5%`) | `0.6449` | `0.6825` (`+10.7%`) | Higher ↑ |
| `fft_oct3_nyq_db` (Nyquist High-Freq Detail) | `-2.788 dB` | `-2.656 dB` | `-2.595 dB` | `-2.123 dB` | Closer to 0 ↑ |
| `texture_entropy_delta` (Micro-Texture) | `-0.0082` | `-0.0037` (`2.2×` lower err) | `-0.0068` | `-0.0040` | Closer to 0 ↑ |
| `chroma_sat_bias` (Color Saturation Retention) | `-0.4938` | `-0.2646` (`-46%` err) | `-0.2846` | `-0.2805` | Closer to 0 ↑ |
| `fft_anisotropy_hv_err` (Straight Edge Geometry) | `0.1027` | `0.0983` | `0.0889` | `0.0665` (`-35%` err) | Lower ↓ |
| `text_edge_ret_p98` (Fine Text / Edge Retention) | `0.8849` | `0.8793` | `0.9066` | `0.9373` | Higher ↑ |
| `w64_psnr_min` (Worst `64×64` Patch `PSNR`) | `23.06 dB` | `21.86 dB` | `23.12 dB` | `24.88 dB` (`+1.82 dB`) | Higher ↑ |
| `de2000_mean` (Perceptual Color Accuracy) | `3.51` | `3.60` | `3.24` | `2.85` | Lower ↓ |

Cross-GPU replication on NVIDIA L4 across 30 images (`24 Kodak24 + 6 2K DIV2K`) confirms bit-exact parity (`Kodak24`: Stock `qp=0` `0.202 bpp` vs. `V5.4 qp=0` `0.180 bpp` [`-10.9%`]; Stock `qp=2` `0.316 bpp` vs. `V5.4 qp=2` `0.229 bpp` [`-27.5%`]; production acuity `q=16`: `0.363 bpp`, `TOPIQ 0.7578`, `PSNR 31.00 dB`, `CIEDE2000 2.49`, `text_edge_ret_p98 0.935`, `smooth_banding_p99 11.80`). We also corrected a Safari Studio preview mismatch where HDR `.omni` previews (`hdr_gm=True`) were compared against SDR JPEG/WebP baselines by attaching matched Apple HDR Gain Maps to visual previews while reporting unmodified JPEG/WebP byte sizes.

---

### 5.3 Images: Three-Way Rate–Distortion–Perception Benchmark (30 Unseen Images)

```mermaid
xychart-beta
    title "30-Image Mixed-Resolution Mean Size (KB — Lower is Better)"
    x-axis ["OmniImg-V5 qp0", "OmniImg-V5 qp1", "OmniImg-V4 q16", "PULSE-MSE qp4", "DCVC-Intra", "AVIF q63", "WebP q80", "JPEG q85"]
    y-axis "30-Image Mean File Size (KB)" 0 --> 105
    bar [11.1, 13.7, 25.3, 25.3, 29.2, 50.2, 63.6, 98.1]
```

| Codec (Paradigm) | 30-Image Mean KB (`Kodak24` Eq. `KiB`)* | `bpp` | Ratio vs. `JPEG q85` / `AVIF q63` | Unseen `TOPIQ-FR-PIPAL` ↑ | `PSNR` (`dB`) ↑ | Pixel-Overlay Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `OmniImage-V5` (`qp=0`, Generative + RefinerV5) | `11.1 KB` (`9.31 KiB`) | `0.194` | `8.84×` JPEG / `4.52×` AVIF | `0.7093` | `29.31` | Subtle micro-texture synthesis |
| `OmniImage-V5` (`qp=1`, Generative + RefinerV5) | `13.7 KB` (`11.57 KiB`) | `0.241` | `7.13×` JPEG / `3.65×` AVIF | `0.7290` | `30.13` | Subtle micro-texture synthesis |
| Pretrained `PULSE-MSE` (`qp=4`, Non-GAN) | `25.3 KB` (`21.94 KiB`) | `0.457` | `3.87×` JPEG / `1.98×` AVIF | `0.7344` | `33.44` | Pixel-faithful |
| Stock `DCVC-UF-Intra` (`qp=42`, Non-GAN) | `29.2 KB` (`24.62 KiB`) | `0.513` | `3.36×` JPEG / `1.72×` AVIF | `0.7551` | `34.14` | Pixel-faithful |
| `OmniImage-V4` (54-Epoch Fine-Tuned Non-GAN, `q=16`) | `25.3 KB` (`21.41 KiB`) | `0.446` | `3.87×` JPEG (`-13.4%` vs. Stock) | `0.7663` | `33.61` | Pixel-faithful |
| `OmniImage-V4` (54-Epoch Fine-Tuned Non-GAN, `q=55`) | `27.8 KB` (`23.71 KiB`) | `0.494` | `3.53×` JPEG (`-4.8%` vs. Stock) | `0.7737` | `34.27` | Pixel-faithful |

*\*The 30-image pool (`24` `768×512` `Kodak24` + `3` 2K `DIV2K` + `3` UI/chart images) has a `1.15×–1.19×` larger mean byte count than `768×512` `Kodak24` alone (`bpp × 393,216 / 8,192`, shown in parentheses).*

Fine-tuned non-generative `OmniImage-V4` improves over Stock `DCVC-UF-Intra` (`-13.4%` smaller at `+0.0112` higher `TOPIQ-FR-PIPAL`) and `PULSE-MSE` (`+0.0319` `TOPIQ` at identical `25.3 KB`), while generative `OmniImage-V5` reduces bitrate a further `2.3×` to `0.194 bpp` along the RDP frontier.

---

### 5.4 Video: Recursive vs. Non-Recursive Post-Refiner Drift Audit & 2-Chunk Stepping Stone

#### Table 4A: Initial Recursive Static Refiner (`V5`, Ep 30) on 4 Unseen 25-Frame Everyday Clips

| Unseen Clip (`qp=22` / vs. H.264) | Config | Bitrate (`kbps`) | `PSNR` (`dB`) ↑ | Static `boil` (`/255`) ↓ | Flicker `flk` (`/255`) ↓ | Ringing ↓ | `TOPIQ` ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_everyday` (`12.9×` H.264) | `V0` 1-Chunk Fine-Tune (Run A) | `66.0` | `38.85` | `0.791` | `0.217` | `10.6` | `0.797` |
| | `V1` Refiner (Lock OFF) | `66.0` | `40.27` | `0.160` | `0.072` | `9.1` | `0.798` |
| | `V2` Refiner (Lock ON) | `66.0` | `40.54` (`+1.69`) | `0.108` (`-86.3%`) | `0.079` (`-64%`) | `8.7` | `0.797` |
| `02_everyday` (`3.9×` H.264) | `V0` 1-Chunk Fine-Tune (Run A) | `191.4` | `36.43` | `1.835` | `0.386` | `27.9` | `0.696` |
| | `V2` Refiner (Lock ON) | `191.4` | `36.69` (`+0.26`) | `1.198` (`-34.7%`) | `0.356` | `28.2` | `0.695` |
| `03_everyday_b` (`5.2×` H.264) | `V0` 1-Chunk Fine-Tune (Run A) | `125.4` | `38.44` | `0.618` | `0.543` | `30.8` | `0.683` |
| | `V2` Refiner (Lock ON) | `125.4` | `39.09` (`+0.65`) | `0.194` (`-68.6%`) | `0.487` | `29.7` | `0.677` |
| `04_everyday_b` (`4.1×` H.264) | `V0` 1-Chunk Fine-Tune (Run A) | `45.9` | `42.47` | `0.406` | `0.213` | `24.0` | `0.705` |
| | `V2` Refiner (Lock ON) | `45.9` | `44.91` (`+2.44`) | `0.086` (`-78.8%`) | `0.060` (`-72%`) | `23.6` | `0.702` |

#### Table 4B: 49-Frame 720p HD Stress Test — Exposing Recursive IIR Drift

Testing 14 unseen 49-frame `1280×720` clips with realistic compressed keyframes revealed clear late-frame IIR drift in the recursive `V5` refiner even with `use_static_lock = False`:

| Unseen 720p HD Clip (49 frames, `qp=26`) | `V0` Base `DCVC-UF` (`early / late` dB) | Recursive `V1` LockOFF (`early / late` dB) | Late-Frame Drift (`f41..48`) | `V0` vs. `V1` `TOPIQ` |
| :--- | :---: | :---: | :---: | :---: |
| `hd_cam_01` (`1280×720`, `939 kbps`) | `37.36` (`37.6 / 37.8`) | `36.73` (`37.6 / 36.3`) | `-1.5 dB` | `0.6362 → 0.6338` |
| `hd_cam_02` (`1280×720`, `621 kbps`) | `31.81` (`32.2 / 32.0`) | `31.54` (`32.1 / 31.5`) | `-0.5 dB` | `0.7446 → 0.7437` |
| `hd_cam_05` (`1280×720`, `328 kbps`) | `35.51` (`36.1 / 35.2`) | `35.14` (`36.0 / 34.5`) | `-0.7 dB` | `0.7333 → 0.7291` |
| `hd_cam_08` (`1280×720`, `507 kbps`) | `38.22` (`36.8 / 38.0`) | `37.09` (`36.7 / 36.3`) | `-1.7 dB` | `0.6130 → 0.6071` |
| `hd_scr_01` (`1280×720`, `694 kbps`) | `33.62` (`30.6 / 34.2`) | `33.48` (`31.0 / 34.2`) | Early `+0.4 dB` → flat | `0.6760 → 0.6718` |

#### Table 4C: Internal 1080p Stepping-Stone Ablation (1-Chunk Rejection → 2-Chunk `OmniVideo-V5.3`)

Evaluating earlier 1-chunk fine-tunes (`Run A / Run B`) on multi-chunk 1080p sequences revealed `+50%–73%` bitrate bloat caused by zero-gradient starvation of `feature_adaptor_m` (`18.96M`). Unrolling 2 consecutive chunks (`Chunk 0 → feature_adaptor_m → Chunk 1`, `training/train_video_v53_gen.py`) on `1,400` 17-frame open-world clips eliminated the bitrate bloat on internal 1080p clips before 3-chunk (`25`-frame) `OmniVideo-V5.4` resolved `V5.3`'s Paused-`JOD` and `PSNR` regressions on `UVG` and `MCL-JCV` (§5.7C):

| Internal 1080p Video Study (`qp={14,26,37,48}`) | Trainable Params | `qp=26` Bitrate vs. Stock MS | `TOPIQ` BD-Rate ↓ | `30 fps CVVDP` BD-Rate ↓ | `MinPausedPSNR` BD-Rate ↓ | `static_boil` (`qp=26`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Rejected 1-Chunk Fine-Tunes (Run A / Run B)* | `120.54M` | `+50%–73%` bloat | `+9.97%` / `+17.37%` | — | `+59.1%` | `1.648` |
| Stock `DCVC-UF HT-L` (4-clip / 8-clip) | `0` (Baseline) | `1,215` / `1,206 kbps` | `0.00%` | `0.00%` | `0.00%` | `1.592` / `1.519` |
| `OmniVideo-V5.2` (Stock `HT-L` + opt-in `RefinerV5.2`) | `2.80M` | `0.0%` | `-5.36%` / `-5.80%` | `+1.8%` | `-2.1%` | `1.545` |
| Arm 1 (`recon_only` 2-chunk, Step 400, 4-clip) | `19.97M` | `0.00%` | `-15.82%` | `+1.03%` | `-1.41%` | `1.608` |
| Arm 2 (`full_e2e` 2-chunk, Step 400, `rate_mult=1.65`, 4-clip) | `120.54M` | `-14.2%` | `-25.15%` | `-8.01%` | `-2.95%` | `1.621` |
| 2-Chunk `OmniVideo-V5.3` (`full_e2e` Step `1,200`, 4-clip) | `120.54M` | `949 kbps` (`-21.9%`) | `-28.48%` | `-21.31%` | `-4.98%` | `1.629` |
| 2-Chunk `OmniVideo-V5.3` (8-clip 1080p, `1,568` frames) | `120.54M` | `996.7 kbps` (`-17.3%`) | `-21.39%` | `-22.85%` | `-8.09%` | `1.547` |
| 2-Chunk `OmniVideo-V5.3` + opt-in `RefinerV5.2` (4-clip) | `120.54M + 2.80M` | `949 kbps` (`-21.9%`) | `-31.32%` | `-18.83%` | `-6.11%` | `1.585` |

---

### 5.5 Method 3: `N = 1` Pilot Blind Evaluation Trials & Operating-Point Map (`/eval`)

> **Pilot Scope, Model Versions & Statistical Reporting:** All 24 logged sessions in `eval_blind_suites/results.json` were conducted as an **`N = 1` single-observer (author) pilot** (`N = 4–20` trials per session) and **do not constitute population-generalized subjective proof**. Furthermore, Table 5.5 evaluated **pre-`V5.5` image (`V5`/`V5.3`/`V5.4`)** and **pre-`V5.4` video (`V5.2`)** checkpoints (not the v1.0 flagship `OmniImage-V5.5` or `OmniVideo-V5.4`). Every logged session (`[0]` through `[23]`) is accounted for below, and all exact binomial $p$-values are **two-sided** (`H0: p = 0.5`). Formal multi-listener (`N >= 15`) ITU-R BS.1534 MUSHRA audio scores are collecting live on `/mushra` (§5.7B).
>
> **Unified 3-Knob Perceptual Presets (`omnicodec/presets.py`, `Balanced` default):** Production presets map to `Maximum Compression` (`image 24 / audio 16 / video 16`), **`Balanced` (default)** (`image 42 / audio 32 / video 32`), and `Highest Quality` (`image 75 / audio 55 / video 65`). The pilot sessions below probe the lower `q = 16` boundary, confirming that `q = 16` images are distinguishable from untouched Originals under 4× zoom (`16/20` Original preferred, two-sided `p = 0.0118`), whereas `Balanced` (`image 42 / audio 32 / video 32`) serves as the everyday default.

| Logged Session Indices & Suite (`eval_blind_suites/results.json`, `N = 1` Author Pilot) | Evaluated Pre-Flagship Model & Switch Protocol | Pilot Result | Two-Sided Exact Binomial $p$-value | Operating-Point Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| `[0]` `image_abx` (0 ms overlay) | Pre-refiner Stock `PULSE-L` (`qp=0`, instant overlay) | `5 / 5` (`100%`) | `p = 0.0625` | Instant 0 ms overlay reveals RDP micro-texture shifts (`N=5` pilot). |
| `[1]` `video_abx` (initial smoke) | Early `OmniVideo` (`86–1,145 kbps`, `28.7–40.0 dB`) | `2 / 4` (`50%`) | `p = 1.000` | Initial `N=4` smoke test motivating 1080p expansion. |
| `[2]` `image_v5_abx` (initial `V5` ABX) | `OmniImage-V5` (`0.14–0.31 bpp`, `6.7–40.5 KB`, `24.8–33.2 dB`) | `6 / 6` (`100%`) | `p = 0.0312` | Logged initial `V5` ABX session prior to adding the `1.5 s` retinal reset mask. |
| `[3]` `image_v5_abx` (`1.5 s` reset mask) | `OmniImage-V5` (`0.14–0.26 bpp`, `6.7–40.4 KB`, `26.1–32.6 dB`) | `3 / 6` (`50%`) | `p = 1.000` | Underpowered (`N=6`) pilot at chance once pixel-snap flicker is masked. |
| `[4]` `image_v5_abx` (`1.5 s` mask, `qp=2`) | `OmniImage-V5.3` fixed `qp=2` on `<1 MP` (`2.0–19.6 KB`, `0.08–0.17 bpp`) | `6 / 6` (`100%`) | `p = 0.0312` | Confirms fixed `qp=2` over-compresses `<1 MP` images (`22.8–30.6 dB`). |
| `[5], [6]` `image_v5_abx` (`1.5 s` mask, `V5.4`) | `OmniImage-V5.4` (`0.21–0.49 bpp`, `8.7–53.2 KB`, 4× zoom vs. normal view) | `6 / 6` (4×) · `5 / 6` (normal) | `p = 0.0312` / `p = 0.2188` | Detectable at 4× zoom (`N=6`); motivated Single-Stimulus Turing and `5.0 s` pause 2AFC. |
| `[7], [9], [12], [18], [19]` `image_turing` (all 5 sessions, Single-Stimulus, 4× zoom) | `OmniImage-V5.4` (`q=16`, `6.2–70.9 KB`, `0.16–0.87 bpp`, no reference) | **`28 / 50` (`56.0%`)** (`6/10`, `7/10`, `2/10`, `4/10`, **`9/10`**) | **`p = 0.480`** (session `[19]` `9/10`: **`p = 0.0215`**) | Pooled across all 5 logged sessions (`50` trials, including session `[7]` `6/10`), detection is `56.0%`; session `[19]` reached `9/10` (`p = 0.0215`) under 4× inspection on `22.3–25.2 dB` dense textures, confirming `q=16` is detectable at 4× zoom. |
| `[8]` `image_pref` (2AFC vs. matched-KB WebP) | `OmniImage-V5.4` vs. same-KB `WebP q=3..18` (`12.3–53.4 KB`, `1.00×` bytes) | **`10 / 10` `.omni`** | **`p = 0.0020`** | Unanimous `.omni` preference over same-size `WebP` where `WebP` exhibits blocky blur. |
| `[10], [11]` `image_pref` (0 ms overlay 2AFC) | `OmniImage-V5.4` (`9.2–56.3 KB`, `0.14–0.47 bpp`, instant switch vs. Original) | `Original 19 / 20` · `.omni 1 / 20` | `p < 0.001` (`0.00004`) | Instant 0 ms pixel overlay immediately exposes micro-texture shifts (`95%` Original). |
| `[15], [22]` `image_pref` (`5.0 s` pause 2AFC, 4× zoom) | `OmniImage-V5.4` at `q=16` vs. untouched Original (forced choice, 2 sessions) | **`Original 16 / 20` · `.omni 4 / 20`** (`8/10`, `8/10`) | **`p = 0.0118`** | `80%` Original preference under 4× zoom at `q=16`; critical 4× inspection requires `Balanced` (`q=42`) or `Highest Quality` (`q=75`). |
| `[13], [16]` `audio_turing` (Single-Stimulus) | `OmniAudio-V7` at `q=16` (`6.0–10.6 kbps`, 2 sessions) | `12 / 20` (`60%`: `6/10`, `6/10`) | `p = 0.5034` | Pilot detection did not exceed chance (`N=20`). |
| `[17], [23]` `audio_pref` (`5.0 s` pause 2AFC) | `OmniAudio-V7` at `q=16` (`5.7–10.8 kbps`) vs. untouched 48 kHz WAV | **`OmniAudio-V7 10 / 20` · `Original 10 / 20`** (`6/10`, `4/10`) | **`p = 1.000`** | Exact 10–10 pilot tie vs. uncompressed 48 kHz WAV (`N=20`), motivating formal `/mushra` study. |
| `[14], [20]` `video_turing` (Single-Stimulus) | `OmniVideo-V5.2` + `OmniAudio-V7` at `q=16` (`6/8` silent 1080p; `4/8` audiovisual) | `10 / 16` (`62.5%`) | `p = 0.4545` (AV `[20]`: `p = 1.000`) | Small-sample (`N=8–16`) pre-`V5.4` pilot near chance. |
| `[21]` `video_pref` (`5.0 s` pause 2AFC, AV) | `OmniVideo-V5.2` + `OmniAudio-V7` at `q=16` vs. Original HD MP4 | `Original 6 / 8` · `.omni 2 / 8` | `p = 0.2891` | Underpowered (`N=8`) pre-`V5.4` pilot; multi-observer `V5.4` studies remain future work (§8). |

The public `/eval` testbed (`evan1liu/omnicodec-eval-public`) hosts **`478` deduplicated blind-test items** (`250` `OmniImage-V5.5` photos, `180` unique-speaker/track `OmniAudio-V7` clips, `48` HD `OmniVideo` + `OmniAudio-V7` audiovisual clips) plus **`10` MUSHRA audio items** (`488` total items in `eval_blind_suites/manifest.json`).

### 5.6 Large-Scale Multi-Modality Stress Audit (`2,190` Real & Extreme Scenarios)

We executed an end-to-end encode/decode stress audit (`benchmarks/stress_audit_1000_colab.py --quality 32`, `2h 11m` on NVIDIA L4) across **`2,190` scenarios** (`1,232` images, `708` audio clips, `250` videos):

| Modality & Pool (`q = 32`, `Balanced`) | Success Rate | Quality & Bitrate Summary | Tail Behavior & Bugs Fixed |
| :--- | :---: | :--- | :--- |
| **Images (`1,232`):** `772` eval photos, `100` Display P3 wide-gamut, `120` zero-shot ZH/JA/KO/receipts, `240` synthetic stress patterns | `1,232 / 1,232` (`100.0%`), `100.0%` bit-exact `ICC` | `0.367 bpp` · `LPIPS 0.0230` (`p95 0.0513`) · `PSNR 33.34 dB` · `SSIM 0.9079` · `dE2000 2.55` · `9.003/10` zoom `JOD` · `TOPIQ 0.7776` | `120` zero-shot multilingual docs: `9.246/10` zoom `JOD` (`38.2 dB`, `0.012` `LPIPS`). All 24 worst crops were synthetic neon-block or 1-px Nyquist moiré patterns; zero real photos or docs appeared in the worst-24. |
| **Audio (`708`):** stereo music/speech/ambience + tonal, `0 dBFS` clipped, quiet acoustic, silence-floor, and sharp-transient stress tests | `708 / 708` (`100.0%`) | `7.01 kbps` · `SI-SDR 10.16 dB` · `log-spec L1 0.0767` · `0.9851` stereo corr · `Audiobox PQ 6.106` (`ΔPQ -0.238`) | Zero crashes, clicks, or hiss on worst-outlier listening. An earlier uncalibrated `odaq_mushra_proxy` heuristic was deleted from `benchmarks/human_judges_2026.py`. |
| **Video (`250`):** `150` real HD clips + `100` synthetic stress clips (low-light, `9:16`, scrolling code, static camera, `16` random 1-px static noise clips) | `249 / 250` (`99.6%`) *(1 bug fixed)* | All `249`: `31.97 dB` `PSNR` · `0.9222` `SSIM` · `8.499/10` 30 fps `JOD`. `149` real HD: `33.54 dB` `PSNR` · `0.9379` `SSIM` · `9.406/10` 30 fps `JOD` · `8.515` paused · `7.49×` ratio. Static (`33`): `40.92 dB` · `0.9941` `SSIM`. | All 12 worst paused frames were Shannon-incompressible 1-px binary noise (`~8.0 dB`). One clip carried ISO/IEC `reserved` MP4 `colr` tags rejected by `ffmpeg`, resolved via `sanitize_ffmpeg_color_tags()` with a regression test. |

---

### 5.7 Standardized Community Benchmarks, Evaluation Protocol & Live MUSHRA Study

All standardized benchmarks below are logged verbatim in `benchmarks/results_standard_2026/*.json` using PCHIP BD-Rate integration (`benchmarks/standard_rd_benchmarks.py`, `benchmarks/eval_vvc_intra.py`, `benchmarks/eval_vvc_video_uvg.py`, `benchmarks/eval_video_uvg_mcl.py`, `benchmarks/eval_xhe_aac_mac.py`). Section 5.7D discloses all evaluation protocol details and limitations.

#### Table 5.7A: Standard Image RD Benchmarks (`Kodak24` `N=24` & `CLIC2021_valid` `N=41`)
Evaluated across `image_v55_targeted.json`, `image_matched_rate.json`, and `image_vvc_h266.json` with binary-search rate matching (`0.15, 0.25, 0.35, 0.50 bpp`) for Fraunhofer `VVC (H.266)` Intra (`vvencapp 1.14.0` / `vvdecapp 3.3.0`, `--preset medium`, 10-bit `yuv420_10`, perceptual quantization adaptation `qpa=1`, BT.709 full-range verified at `qp=1` with `Y PSNR 64.56–64.89 dB`), `AVIF` (`avifenc 1.0.4` / `libaom 3.8.2 -s 6`), `WebP` (`method=6`), and `JPEG XL` (`cjxl -e 7`) against full `qp = 0..7` curves for Stock `PULSE-L`, `OmniImage-V5.4`, and flagship `OmniImage-V5.5` (`refiner=None`):

| Comparison (`OmniImage-V5.5` vs. Anchor) | Dataset | `PSNR` BD-Rate ↓ | `SSIM` BD-Rate ↓ | `TOPIQ-FR` BD-Rate ↓ | `CVVDP` Std / Zoom ↓ | `LPIPS` / `DISTS` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| vs. **Stock Microsoft `PULSE-L`** *(7/7)* | `Kodak24` (`N=24`) | **`-2.97%`** | **`-0.80%`** | **`-17.78%`** | **`-6.40%` / `-3.91%`** | **`-0.49%` / `-4.49%`** |
| vs. **`OmniImage-V5.4`** *(prior ablation)* | `Kodak24` (`N=24`) | **`-0.78%`** | `+0.31%` | **`-7.64%`** | **`-1.49%` / `-2.27%`** | **`-2.21%` / `-9.62%`** |
| vs. **Fraunhofer `VVC (H.266)` Intra** *(loses 5/7)* | `Kodak24` (`N=24`) | `+50.83%` | `+24.35%` | `+6.44%` *(V5.4 `+12.23%`, Stock `+25.12%`)* | `+23.41%` / `+18.78%` | **Non-overlapping win** (`0.052/0.043 @0.26` vs. `0.123/0.105 @0.49`) |
| vs. **`AVIF` (`libaom 3.8.2 -s 6`)** | `Kodak24` (`N=24`) | `+19.33%` | `+4.68%` | **`-28.40%`** | `+1.57%` / **`-2.59%`** | **Non-overlapping win** (`0.052/0.043 @0.26` vs. `0.128/0.108 @0.50`) |
| vs. **`WebP` (`method=6`)** | `Kodak24` (`N=24`) | **`-9.07%`** | **`-19.80%`** | **`-41.63%`*** | **`-14.71%` / `-21.11%`** | **Non-overlapping win** |
| vs. **`JPEG XL` (`cjxl -e 7`)** | `Kodak24` (`N=24`) | **`-23.19%`** | **`-22.67%`** | **`-46.44%`*** | **`-7.97%` / `-15.30%`** | **Non-overlapping win** |
| vs. **Stock Microsoft `PULSE-L`** *(7/7)* | `CLIC2021_valid` (`N=41`) | **`-6.37%`** | **`-4.29%`** | **`-10.97%`** | **`-10.18%` / `-6.66%`** | **`-7.54%` / `-2.52%`** |
| vs. **`OmniImage-V5.4`** *(7/7)* | `CLIC2021_valid` (`N=41`) | **`-3.38%`** | **`-1.34%`** | **`-7.11%`** | **`-5.53%` / `-5.00%`** | **`-10.38%` / `-16.85%`** |
| vs. **Fraunhofer `VVC (H.266)` Intra** *(loses 5/7)* | `CLIC2021_valid` (`N=41`) | `+47.80%` | `+3.97%` *(V5.4 `+6.71%`)* | `+22.47%` *(V5.4 `+32.13%`, Stock `+37.69%`)* | `+15.46%` / `+19.71%` | **Non-overlapping win** (`0.027/0.032 @0.21` vs. `0.036/0.096 @0.50`) |
| vs. **`AVIF` (`libaom 3.8.2 -s 6`)** | `CLIC2021_valid` (`N=41`) | `+15.76%` | **`-22.49%`** | **`-17.51%`** | **`-13.80%` / `-11.33%`** | **Non-overlapping win** (`0.027/0.032 @0.21` vs. `0.049/0.099 @0.50`) |
| vs. **`WebP` (`method=6`)** | `CLIC2021_valid` (`N=41`) | **`-15.86%`** | **`-39.34%`** | **`-34.68%`** | **`-28.20%` / `-30.61%`** | **Non-overlapping win** |
| vs. **`JPEG XL` (`cjxl -e 7`)** | `CLIC2021_valid` (`N=41`) | **`-16.43%`** | **`-34.99%`** | **`-34.92%`** | **`-10.85%` / `-11.51%`** | **Non-overlapping win** |

*\*`Kodak24` `TOPIQ` overlap caveat (§5.7D): `OmniImage-V5.5` raised its `qp=0` rate floor to `0.264 bpp` (`TOPIQ 0.7753`), exceeding almost the entire `0.15–0.50 bpp` `JPEG XL` (`0.6824–0.7758`, `0.0005` overlap) and `WebP` (`0.6900–0.7795`, `0.0042` overlap) curves; while `V5.5` dominates those points, PCHIP BD-Rates over `<5%` overlaps are mathematically sensitive and higher-bpp classical anchor points (`0.75–1.0 bpp`) are needed for wider overlap.*

`OmniImage-V5.5` improves over Stock `PULSE-L` across all 14/14 metrics on `Kodak24` and `CLIC2021_valid`. Against 10-bit `VVC` Intra, `OmniImage-V5.5` wins `LPIPS` and `DISTS` non-overlappingly on both corpora while losing the other 5/7 metrics (`PSNR`, `SSIM`, standard/zoomed `ColorVideoVDP`, and `TOPIQ-FR-PIPAL`), reflecting the generative RDP trade-off [3, 4] (though narrowing `Kodak24` `TOPIQ` from Stock's `+25.12%` to `+6.44%` and `CLIC2021` `SSIM` to `+3.97%`). Against `AVIF`, `OmniImage-V5.5` wins all `CLIC2021` perceptual metrics (`SSIM -22.49%`, `TOPIQ -17.51%`, `CVVDP -13.80% / -11.33%`) and `Kodak24` `TOPIQ` / zoomed `CVVDP` (`-28.40% / -2.59%`), while trailing `AVIF` on `Kodak24` `PSNR`/`SSIM`/standard `CVVDP` and `CLIC2021` `PSNR`.

#### Table 5.7B: Standard Matched-Rate Stereo Audio (`Set A` and `Set B`, `N = 30` Each) & Live MUSHRA

> **Dataset Split Clarification:** The two sub-tables below evaluate **two distinct `N = 30` 48 kHz stereo test sets**:
> - **Set A (`audio_matched_rate.json`):** `30` local clips from `eval_blind_suites/audio` + `demo_stocks/viral_media` (`ref Audiobox PQ = 6.866`, `Opus 24k = 24.01 kbps`).
> - **Set B (`audio_v7_vbr_flowdec.json` & `audio_xhe_aac_mac.json`):** `30` clips from `evan1liu/omnicodec-datasets` (`12` `music_genres_eval` + `10` LibriSpeech `test-clean` + `8` ESC-50 Fold-5, `ref Audiobox PQ = 6.270`, `Opus 24k = 24.97 kbps`).
>
> **MR-STFT Formula Clarification:** Set A and Set B compute `MR-STFT L1` with `log(|X| + 1e-5)` (scale `~0.72–2.59`), whereas `mushra_10item_objective.json` computes `log1p(|X|)` (scale `~0.01–0.15`). `Mel-FD` denotes a 48-band mel-filterbank Fréchet distance. All codecs are lag-aligned via cross-correlation (correcting Apple `HE-AAC v2`'s `+3,346`-sample encoder priming delay).

##### Sub-Table 5.7B-1: Set A (`eval_blind_suites/audio` + `demo_stocks/viral_media`, `N = 30`, `ref PQ = 6.866`, Local macOS Run)

| Codec (48 kHz Stereo I/O, Set A) | Measured `kbps` ↓ | `SI-SDR` (`dB`) ↑ | `M/S` Mid Corr ↑ | `M/S` Side Corr ↑ | `MR-STFT L1` (`log`) ↓ | `Mel-FD` ↓ | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `OmniAudio-V7` Heuristic (`q=12`) | `5.33` | `5.14` | `0.860` | `0.578` | `1.2395` | `39.49` | Outperforms `Opus 10k` on all metrics at `45%` lower rate |
| `OmniAudio-V7` Heuristic (`q=16`) | `7.13` | `6.73` | `0.893` | `0.649` | `1.1671` | `38.96` | Outperforms `Opus 12k` & `Raw DAC-7b` at `38–41%` lower rate |
| `OmniAudio-V7` Heuristic (`q=32`) | `8.52` | `7.66` | `0.906` | `0.738` | `1.0549` | `38.80` | Matches `Opus 24k` Side/`MR-STFT` at `2.82×` lower rate |
| `OmniAudio-V7` Heuristic (`q=55`) | `9.46` | `7.86` | `0.906` | `0.807` | `1.0159` | `37.69` | Lowest `MR-STFT` & `Mel-FD`, highest Side corr on Set A |
| `Opus` (`libopus`, `10k`) | `9.77` | `4.99` | `0.866` | `0.000` | `2.5909` | `461.21` | Defaults to mono downmix (`Side = 0.000`) |
| `Opus` (`libopus`, `12k`) | `11.45` | `6.71` | `0.905` | `0.000` | `2.5912` | `464.32` | Defaults to mono downmix (`Side = 0.000`) |
| `Opus` (`libopus`, `16k`) | `15.98` | `7.87` | `0.925` | `0.000` | `2.1849` | `206.80` | Defaults to mono downmix (`Side = 0.000`) |
| `Opus` (`libopus`, `24k`) | `24.01` | `10.38` | `0.931` | `0.738` | `1.0507` | `81.14` | First `Opus` rate preserving stereo (`2.54×` V7 `q=55`); higher `SI-SDR` |
| Apple `HE-AAC v2` (`20k`) | `25.09` | `8.33` | `0.943` | `0.287` | `1.2555` | `311.45` | Parametric Stereo limits Side correlation (`0.287`) |
| Apple `HE-AAC v2` (`24k`) | `29.21` | `9.30` | `0.955` | `0.286` | `1.2143` | `309.82` | Higher `SI-SDR`, `3.09×` larger than V7 `q=55` |
| Raw Descript `DAC-44k` (`6b`) | `10.36` | `5.64` | `0.872` | `0.666` | `1.0945` | `40.21` | Fixed-rate stereo baseline |
| Raw Descript `DAC-44k` (`7b`) | `12.09` | `6.52` | `0.890` | `0.697` | `1.0903` | `40.39` | Fixed-rate stereo baseline |
| Raw Descript `DAC-44k` (`9b`) | `15.54` | `8.07` | `0.915` | `0.746` | `1.0654` | `39.70` | `1.64×` V7 `q=55` |

On Set A, shipping `OmniAudio-V7` Heuristic VBR achieves PCHIP BD-Rates of **`-69.89%`** vs. `Opus` (`MR-STFT L1`), **`-40.71%`** vs. `Raw DAC-44k` (`MR-STFT L1`), and **`-42.86%`** vs. `Raw DAC-44k` (`SI-SDR`). On clean mono speech, `Opus` `SILK` achieves lower `MR-STFT L1` (`0.72` vs. `1.11`), while `OmniAudio-V7` leads on stereo music (`1.20 @ 14.0 kbps` vs. `Opus 3.35 @ 17.6 kbps`) and ambient audio (`0.62 @ 5.7 kbps` vs. `Opus 2.30 @ 12.3 kbps`).

##### Sub-Table 5.7B-2: Set B (`evan1liu/omnicodec-datasets`, `N = 30`, `ref PQ = 6.270`) — Intra-Platform BD-Rates & Raw Rate-vs-Quality vs. `xHE-AAC` / `HE-AAC v2`

First, we report **single-platform (Linux CUDA)** PCHIP BD-Rates (`audio_v7_vbr_flowdec.json`) comparing shipping Heuristic VBR, our released `423K`-parameter (`1.71 MB`) Learned VBR v2 research router (`training/train_audio_v7_vbr.py`, not wired into default production), `OmniAudio-V7 CBR`, `Opus`, and `Raw DAC-44k`:

| Single-Platform Comparison (Set B, Linux CUDA, `N = 30`) | `Audiobox PQ` BD-Rate ↓ | `CLAP-FAD` BD-Rate ↓ | `SI-SDR` BD-Rate ↓ | `MR-STFT L1` (`log`) BD-Rate ↓ | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Learned VBR v2 (`423K`, research)** vs. `OmniAudio-V7 CBR` | **`-13.44%`** | **`-7.19%`** | **`-10.50%`** | *CBR dominates* | `CBR` (`0.864–0.971`) strictly outperforms VBR v2 (`1.026–1.075`) on `MR-STFT` (non-overlapping). |
| **Learned VBR v2 (`423K`, research)** vs. Shipping Heuristic VBR | `+2.53%` *(peak `6.2085` vs. `6.1857`)* | **`-2.73%`** | **`-0.91%`** | `+26.33%` | VBR v2 leads `CLAP-FAD`/`SI-SDR` and peak `PQ`; Heuristic leads `MR-STFT` & lower-rate `PQ`. |
| **Learned VBR v2 (`423K`, research)** vs. `Opus` (`10–24k`) | **`-74.88%`*** | **`-54.30%`** | **`-50.51%`** | **`-70.15%`** | *Narrow `0.0099`-PQ overlap (`[6.1291, 6.1390]`); VBR v2 `PQ` is non-monotonic above `8.87 kbps`. |
| **Heuristic VBR (Shipping Default)** vs. `OmniAudio-V7 CBR` | **`-14.87%`** | **`-7.60%`** | **`-11.05%`** | `+100.06%` | `CBR` retains significantly lower `MR-STFT L1` (`0.864–0.971` vs. `0.941–1.086`). |
| **Heuristic VBR (Shipping Default)** vs. `Opus` (`10–24k`) | **`-75.10%`** | **`-58.46%`** | **`-49.27%`** | **`-76.14%`** | `Opus 10–16k` forces mono (`Side = 0.000`); `Opus 24k` leads `SI-SDR` (`9.39` vs. `6.66 dB`). |
| **Heuristic VBR (Shipping Default)** vs. `Raw DAC-44k` (`6–9b`) | **`-52.07%`** | **`-51.39%`** | **`-44.67%`** | **`-43.75%`** | Consistent gain across all 4 metrics at `5.10–8.74` vs. `10.36–15.54 kbps`. |

Second, because `exhale 1.2.2` and Apple CoreAudio `HE-AAC v2` were evaluated on macOS MPS (`audio_xhe_aac_mac.json`, `benchmarks/eval_xhe_aac_mac.py`) where the shared `opus_24k` check exhibits a `+0.0216` `Audiobox PQ` Linux-CUDA vs. macOS-MPS offset (`6.1390` vs. `6.1174`)—wider than Heuristic VBR's `0.0047`-PQ overlap—we **do not report cross-platform BD-Rates** against `xHE-AAC` or `HE-AAC v2`. Instead, we report exact raw rate-vs-quality operating ranges on Set B:

| Codec Family (Set B, `N = 30`, `ref PQ = 6.270`) | Eval Platform | Bitrate Range (`kbps`) | `Audiobox PQ` ↑ | `CLAP-FAD` ↓ | `SI-SDR` (`dB`) ↑ | `MR-STFT L1` (`log`) ↓ | `M/S` Side Corr ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OmniAudio-V7` Heuristic VBR (Default) | Linux CUDA | `5.10 – 8.74` | `6.073 – 6.186` | `0.253 – 0.196` | `3.74 – 6.66` | `1.086 – 0.941` | `0.520 – 0.712` |
| `OmniAudio-V7` Learned VBR v2 (`423K`, Research) | Linux CUDA | `6.11 – 9.18` | `6.129 – 6.209`* | `0.226 – 0.185` | `5.20 – 6.80` | `1.075 – 1.026` | `0.557 – 0.675` |
| `OmniAudio-V7` CBR (`m4s2 .. m9s9`) | Linux CUDA | `3.97 – 10.54` | `5.995 – 6.202` | `0.301 – 0.184` | `1.34 – 6.96` | `0.971 – 0.864` | `0.592 – 0.863` |
| `Opus` (`10k .. 24k`) | Linux CUDA | `10.13 – 24.97` | `5.513 – 6.139` | `0.438 – 0.160` | `3.20 – 9.39` | `2.308 – 1.012` | `0.000` (`10–16k`), `0.637` (`24k`) |
| Apple `HE-AAC v2` (`20k .. 32k`, CoreAudio) | macOS MPS | `27.68 – 39.94` | `6.101 – 6.216` | `0.300 – 0.203` | `8.31 – 11.23` | `0.954 – 0.888` | `0.319 – 0.325` |
| `xHE-AAC` (`exhale 1.2.2` basic SBR `a–d`, CoreAudio dec) | macOS MPS | `33.59 – 62.40` | `6.181 – 6.241` | `0.121 – 0.049` | `13.02 – 20.97` | `0.825 – 0.720` | `0.744 – 0.857` |

*\*Learned VBR v2 `Audiobox PQ` peaks at `6.2085 @ 8.87 kbps` (`vbr_r52`) and dips slightly to `6.2051 @ 9.05 kbps` and `6.2020 @ 9.18 kbps`.*

- **Anchor Scope (`exhale 1.2.2` & `FlowDec`):** Open-source `exhale 1.2.2` implements ISO/IEC 23003-3 `USAC` frequency-domain coding plus **basic SBR** (`~34–108 kbps`) and explicitly omits Enhanced SBR (`eSBR`), Algebraic Code-Excited Linear Prediction (`ACELP`), Transform Coded Excitation (`TCX`), and MPEG Surround 212 (`MPS212`) low-bitrate stereo tools. Consequently, `exhale` operates at `3.7–7.0×` higher bitrate than `OmniAudio-V7` and strictly leads on all full-reference and distributional metrics (`SI-SDR`, `CLAP-FAD`, `MR-STFT`, and Side correlation). Native Apple `HE-AAC v2` (`27.7–39.9 kbps`) strictly leads `OmniAudio-V7` VBR on `MR-STFT` and `SI-SDR` at `3.2–4.5×` higher bitrate, while `OmniAudio-V7` operates at `5.1–9.2 kbps` with true Mid/Side stereo correlation (`0.52–0.71` Heuristic / `0.56–0.67` Learned VBR v2 / `0.59–0.86` CBR vs. `0.32` Parametric Stereo) and lower `CLAP-FAD` (`0.185–0.210` vs. `0.203–0.300`). Meta's `FlowDec` [18] (`ICLR 2025`, `arXiv:2503.01485`) is a **48 kHz full-band mono general-audio** codec (`FlowDec-75m` at `7.5 kbps` for music, speech, and SFX; `FlowDec-25s` for speech); its released checkpoints are non-commercial (`CC-BY-NC`) mono rather than a permissively licensed 48 kHz stereo codec (`flowdec_status.evaluated = false` in `audio_v7_vbr_flowdec.json`; earlier mono evaluation is documented in §6.2).
- **Live Public ITU-R BS.1534 MUSHRA Study (`https://omnicodec.org/mushra`):** Deployed with `60` sample-aligned, RMS-matched 48 kHz stereo WAVs (`10` items: `6` stereo music + `4` clean voice × `6` blind conditions: Hidden Reference, `OmniAudio-V7` `5.2–10.5 kbps`, matched `Opus` `5.5–10.3 kbps`, Apple `HE-AAC v2` `20.4–21.8 kbps`, `Raw DAC-44k` `15.5 kbps`, and `3.5 kHz` low-pass anchor) with automated ITU-R BS.1534 [38] post-screening (`Ref >= 90` on `>= 85%` of items). Objective metrics on the 6 stereo music MUSHRA items (`mushra_10item_objective.json`, using `log1p(|X|)` `MR-STFT`) show: `OmniAudio-V7` (`10.08 kbps`: `MR-STFT 0.097` / `M/S corr 0.843` / `SI-SDR 8.62 dB`), matched `Opus` (`9.60 kbps`: `0.153` / `0.448` / `6.44 dB`), `HE-AAC v2` (`21.13 kbps`: `0.105` / `0.617` / `9.13 dB`), and `Raw DAC-44k` (`15.50 kbps`: `0.121` / `0.858` / `10.08 dB`). `OmniAudio-V7` achieves the lowest `MR-STFT` at the lowest bitrate (`10.08 kbps`), while `Raw DAC-44k` leads `SI-SDR` and `M/S corr` and `HE-AAC v2` leads `SI-SDR`. Multi-listener (`N >= 15`) human MUSHRA scores are collecting live.

#### Table 5.7C: Standard 1080p Video RD Benchmarks (`UVG 7×1080p` & `MCL-JCV 6×1080p`, 96 Frames, Unified 5-Point `qp = 12..60`)

Evaluated across `video_v54_targeted.json`, `video_uvg_mcl_ablation.json`, and `video_vvc_h266_uvg.json` (`96` frames/seq; `benchmarks/eval_video_uvg_mcl.py`, `benchmarks/eval_vvc_video_uvg.py`). All `OmniVideo-V5.4` rows below use **`refiner=None`** and the unified **5-point `qp = {12, 24, 36, 48, 60}`** grid across both `UVG` [36] and `MCL-JCV` [37] (no 4-point/5-point splicing). Anchors: Stock `DCVC-UF HT-L` (evaluated with `OmniImage-V5.4` keyframes and sparse 4×4 `rANS`), 2-chunk `OmniVideo-V5.3` (alone and with opt-in `RefinerV5.2`), causal Low-Delay Fraunhofer `VVC (H.266)` (`vvencapp 1.14.0`, `--preset faster`, 10-bit, `PicReordering=0:LookAhead=0:GOPSize=8`, `qp = 42, 37, 32, 27`), causal Low-Delay `SVT-AV1 v4.3.0` (`pred-struct=1:lookahead=0`, `crf = 60, 52, 44, 36`), `x265` (`medium, g=96, crf = 38, 33, 28, 23`), and bidirectional 32-frame Random-Access `VVC` (`--preset faster`, Clean Random Access `-rt cra -ip 96`, `qp = 40, 35, 30, 25`) and Random-Access `SVT-AV1 v4.3.0` (`preset 6`):

| Comparison (Unified 5-Point `qp=12..60`, `OmniVideo-V5.4` with `refiner=None`) | Dataset (`96f @ 1080p`) | `PSNR` BD-Rate ↓ | `SSIM` BD-Rate ↓ | `LPIPS` BD-Rate ↓ | `TOPIQ-FR` ↓ | `CVVDP 30fps` ↓ | `Paused JOD` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V5.4` vs. **Fraunhofer `VVC (H.266)` Low-Delay (`faster`)** *(6/6)* | `UVG` (`7×1080p`) | **`-6.44%`** | **`-5.34%`** | **`-4.54%`** | **`-13.99%`** | **`-9.58%`** | **`-2.83%`** |
| `V5.4` vs. **Low-Delay `SVT-AV1 v4.3.0`** *(6/6)* | `UVG` (`7×1080p`) | **`-27.67%`** | **`-37.52%`** | **`-27.64%`** | **`-43.03%`** | **`-34.61%`** | **`-36.90%`** |
| `V5.4` vs. **`x265` (`medium`, `g=96`)** *(6/6)* | `UVG` (`7×1080p`) | **`-23.88%`** | **`-32.84%`** | **`-0.15%`** | **`-39.65%`** | **`-34.60%`** | **`-24.50%`** |
| `V5.4` vs. **Stock `DCVC-UF HT-L`** *(5/6)* | `UVG` (`7×1080p`) | `+9.81%` | **`-3.98%`** | **`-9.35%`** | **`-18.37%`** | **`-21.51%`** | **`-13.29%`** |
| `V5.4` vs. **`OmniVideo-V5.3`** *(2-chunk ablation)* | `UVG` (`7×1080p`) | **`-13.07%`** | **`-14.10%`** | `+22.98%` | **`-16.28%`** | **`-24.18%`** | **`-27.68%`** |
| `V5.4` vs. **Fraunhofer `VVC (H.266)` Random-Access (`faster`, 32f)** *(loses 5/6)* | `UVG` (`7×1080p`) | `+50.70%` | `+39.02%` | `+54.59%` | `+14.07%` | **`-8.21%`** | `+42.80%` |
| `V5.4` vs. **Random-Access `SVT-AV1 v4.3.0` (32f)** *(loses 5/6)* | `UVG` (`7×1080p`) | `+52.83%` | `+20.59%` | `+20.24%` | **`-2.97%`** | `+1.45%` | `+24.23%` |
| *Control: `VVC RA` vs. `VVC Low-Delay` (same encoder/preset)* | *`UVG` (`7×1080p`)* | *`-38.56%`* | *`-33.05%`* | *`-40.37%`* | *`-23.02%`* | *`-4.54%`* | *`-33.92%`* |
| *Ablation: `OmniVideo-V5.3` (refiner OFF) vs. Stock `DCVC-UF`* | *`UVG` (`7×1080p`)* | *`+26.90%`* | *`+13.07%`* | *`-26.16%`* | *`-4.59%`* | *`-0.75%`* | *`+14.93%`* |
| *Ablation: `OmniVideo-V5.3 + RefinerV5.2` vs. Stock `DCVC-UF`* | *`UVG` (`7×1080p`)* | *`+33.37%`* | *`+17.78%`* | *`-31.08%`* | *`+2.04%`* | *`+2.08%`* | *`+23.17%`* |
| `V5.4` vs. **Stock `DCVC-UF HT-L`** *(5/6; unmonitored test set)* | `MCL-JCV` (`6×1080p`) | `+0.63%` | **`-12.78%`** | **`-12.31%`** | **`-18.68%`** | **`-18.38%`** | **`-11.38%`** |
| `V5.4` vs. **`OmniVideo-V5.3`** *(6/6)* | `MCL-JCV` (`6×1080p`) | **`-8.04%`** | **`-9.59%`** | **`-1.89%`** | **`-8.91%`** | **`-14.71%`** | **`-16.25%`** |
| `V5.4` vs. **Low-Delay `SVT-AV1 v4.3.0`** *(5/6)* | `MCL-JCV` (`6×1080p`) | `+7.08%` | **`-22.70%`** | **`-11.36%`** | **`-23.17%`** | **`-14.21%`** | **`-11.22%`** |
| `V5.4` vs. **`x265` (`medium`, `g=96`)** *(3/6)* | `MCL-JCV` (`6×1080p`) | `+6.76%` | **`-15.70%`** | `+24.52%` | **`-19.77%`** | **`-14.09%`** | `+0.45%` |
| `V5.4` vs. **Random-Access `SVT-AV1 v4.3.0` (32f)** *(loses 6/6)* | `MCL-JCV` (`6×1080p`) | `+67.79%` | `+13.93%` | `+20.76%` | `+12.50%` | `+19.19%` | `+37.80%` |
| *Ablation: `OmniVideo-V5.3` (refiner OFF) vs. Stock `DCVC-UF`* | *`MCL-JCV` (`6×1080p`)* | *`+9.50%`* | *`-4.94%`* | *`-11.97%`* | *`-12.69%`* | *`-5.65%`* | *`+4.19%`* |
| *Ablation: `OmniVideo-V5.3 + RefinerV5.2` vs. Stock `DCVC-UF`* | *`MCL-JCV` (`6×1080p`)* | *`+11.61%`* | *`-4.31%`* | *`-15.77%`* | *`-11.86%`* | *`-4.61%`* | *`+6.49%`* |

- **Refiner Ablation Justification (`refiner=None` Default):** Comparing `omni_video_v53` vs. `omni_video_v53_refiner` (`video_uvg_mcl_ablation.json`) shows that enabling `TemporalStaticLockRefinerV5.2` improves `LPIPS` (`-26.16% → -31.08%` on `UVG`; `-11.97% → -15.77%` on `MCL-JCV`) while regressing the other 5/6 metrics on both datasets (`UVG` vs. Stock: `PSNR +26.90% → +33.37%`, `SSIM +13.07% → +17.78%`, `TOPIQ -4.59% → +2.04%`, `30 fps JOD -0.75% → +2.08%`, `Paused JOD +14.93% → +23.17%`). Consequently, `OmniVideo-V5.4` is evaluated with `refiner=None` and ships with `RefinerV5.2` disabled by default.
- **4-Point (`qp = 24..60`) Sensitivity Note:** Because `OmniVideo-V5.4`'s `qp = 24` bitrate shifted upward to `0.0169 bpp` on `UVG` (`2.56×` Stock's `0.0066 bpp`; `0.0297` vs. `0.0108 bpp` on `MCL-JCV`), we include `qp = 12` (`0.0095 bpp` `UVG`, `0.0177 bpp` `MCL-JCV`) in the unified 5-point curve to restore low-bitrate anchor overlap. Evaluating strictly on the 4-point `qp = {24, 36, 48, 60}` subset (`bd_rate_pct_4pt_qp24_60`) flips `UVG` vs. `VVC LD` Paused-`JOD` to `+4.18%` (losing 6/6) and `UVG` vs. `x265` `LPIPS` to `+5.88%` (losing 6/6), worsens `MCL-JCV` `PSNR` vs. `x265` (`+14.45%`) and `SVT-AV1 LD` (`+13.75%`), and shifts `MCL-JCV` vs. Stock `PSNR` from `+0.63%` to `-0.82%` (with `TOPIQ -17.18%` and `30 fps JOD -19.70%`). Note also that `V5.3 → V5.4` simultaneously changed unroll horizon (`2 → 3` chunks), loss (`gan_w = 0.0`, `mse_w = 0.92`), clip count (`1,400 → 2,032`), steps (`1,200 → 1,600`), and `rate_mult` (`1.65 → 1.02`).

**Controlled 1/2/3-Chunk Unrolling Proof (`video_uvg_mcl_ablation.json` & `video_grad_probe_local.json`):**

| Unroll Horizon (Stock `DCVC-UF HT-L`, `120.54M`) | `feature_adaptor_m` (`18.96M`) Grad L2 (`L4` / CPU) | `feature_adaptor_m` `ΔW` L2 (100 steps) | Chunk 0 / Chunks 1..N Rate Δ vs. Stock | `UVG` `PSNR` ↓ | `UVG` `SSIM` ↓ | `UVG` `LPIPS` ↓ | `UVG` `TOPIQ` ↓ | `UVG` `30fps JOD` ↓ | `UVG` `Paused JOD` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1-Chunk` (`9f`, `2.53 GB`, `76.2 s`) | `0.0000` / `0.0000` (`0.0%` nz) | `0.0000` | `-28.17%` / `-13.69%` | `+28.95%` | `+25.43%` | `-23.21%` | `+12.32%` | `+14.65%` | `+29.06%` |
| `2-Chunk` (`17f`, `3.46 GB`, `148.7 s`) | `0.6018` / `0.4866` (`100%` nz) | `1.5094` | `-12.97%` / `-4.39%` | `+28.28%` | `+21.84%` | `-19.73%` | `+8.59%` | `+7.13%` | `+27.35%` |
| `3-Chunk` (`25f`, `3.98 GB`, `205.9 s`) | `0.7810` / `0.7809` (`100%` nz) | `1.5112` | `-6.84%` / `+2.76%` | `+27.74%` | `+22.80%` | `-37.25%` | `+2.90%` | `+6.80%` | `+24.29%` |

Under 1-chunk (`9`-frame) training, `feature_adaptor_m` (`15.7%` of model parameters) receives `0.0000` gradient and undergoes zero weight change, creating a `14.5 pp` rate skew between Chunk 0 (frames `1–8`) and subsequent chunks (frames `9–95`). Unrolling 2–3 chunks activates `100%` of `feature_adaptor_m` and yields monotonic 100-step `UVG` BD-Rate improvements on `PSNR`, `TOPIQ`, 30 fps `JOD`, and Paused-`JOD` (`-37.25%` `LPIPS` at 3 chunks, `3.98 GB` VRAM).

#### 5.7D Evaluation Protocol & Methodological Limitations

To ensure transparent interpretation of Tables 5.7A–5.7C, we explicitly disclose five evaluation protocol constraints present in the current benchmark harness:

1. **Resolution Resizing, Temporal Subsampling, and Color Matrix:** In `benchmarks/human_judges_2026.py`, `TOPIQ-FR-PIPAL` resized inputs with $\max(H, W) > 512$ to `384×384` bilinear (affecting `Kodak24`, `CLIC2021_valid`, `UVG`, and `MCL-JCV`; explaining why Stock `PULSE-L` `qp=0` `Kodak24` `TOPIQ` reads `0.7073` at native resolution in §5.2 vs. `0.7504` in §5.7A). In `standard_rd_benchmarks.py` and `eval_video_uvg_mcl.py`, `SSIM` and `LPIPS` ran at `max_side = 1024` on `CLIC2021_valid` and `max_side = 768` across `12` evenly spaced frames on video; `ColorVideoVDP` evaluated a 24-frame slice (`frames[8:32]`) of each 96-frame video sequence; and raw 1080p YUV420 frames were decoded with OpenCV BT.601 (`COLOR_YUV2RGB_I420`). Full-resolution native scoring across all 96 frames with BT.709 YUV decoding is planned for peer-reviewed submission (§8).
2. **Video Checkpoint-Selection Monitoring on `UVG`:** `training/train_video_v54_3chunk.py` evaluated `UVG 7×1080p` (including `TOPIQ-FR-PIPAL`) every 400 steps to select the promoted checkpoint. Gradients never flowed through `TOPIQ-FR-PIPAL`, but `UVG` must be treated as a **monitored validation-test benchmark**, whereas **`MCL-JCV 6×1080p`** remained strictly untouched during model selection.
3. **Video Anchor Presets, Lookahead Asymmetry, and Corpus Coverage:** Video `VVC (H.266)` used `vvencapp --preset faster` rather than `--preset medium`/`slow` or the JVET `VTM` reference encoder (which would strengthen `VVC` LD and RA). `DCVC-UF HT-L` uses 8-frame chunk lookahead—intermediate between 0-frame causal Low-Delay (`VVC LD`, `SVT-AV1 LD`) and 32-frame Random-Access (`VVC RA`, `SVT-AV1 RA`). The Stock `DCVC-UF HT-L` anchor used `OmniImage-V5.4` keyframes and sparse 4×4 `v4` `rANS` to isolate P-frame weight adaptation rather than official Microsoft `DCVC-UF-Intra` + per-element Gaussian arithmetic coding. `MCL-JCV` evaluated `6/30` sequences (with `VVC` omitted on `MCL-JCV`).
4. **Audio Dataset Split & Router Status:** Table 5.7B evaluates two separate `N = 30` audio sets (**Set A** `ref PQ = 6.866` and **Set B** `ref PQ = 6.270`), and Learned VBR v2 (`423K`, `1.71 MB`) is a released research router whereas Heuristic VBR is the shipping production default. Cross-platform Linux-CUDA vs. macOS-MPS BD-Rates against `xHE-AAC`/`HE-AAC v2` are withheld due to the measured `+0.0216` `Audiobox PQ` platform offset.
5. **Image Rate-Floor Shift & Overlap Width:** `OmniImage-V5.5` raised `qp = 0` on `Kodak24` to `0.264 bpp` (`+31%` vs. Stock `0.202 bpp`), yielding very narrow `TOPIQ` overlaps with `JPEG XL` (`0.0005`) and `WebP` (`0.0042`) because `V5.5` `qp = 0` already exceeds nearly the entire `0.15–0.50 bpp` classical range.

---

## 6. Chronological Engineering Audit: Negative Results & Failure Modes

To document empirical boundaries transparently, we summarize ~23 rejected designs, regressions, and bugs encountered across development:

### 6.1 Image Compression Dead Ends (11 Iterations)
1. **Category Auto-Router & Hybrid Classical Pipelines (`OmniRouterNet`, `vtracer` SVG, `OmniMRC-JB2`, hand-coded pattern detectors):** Misrouted smooth portraits into document mode (`233 KB`), swapped glyphs (`"o" → "c"`), and degraded translucent UI (`-12 dB` vs. WebP). Replaced with one generalized neural codec per modality plus container metadata only.
2. **From-Scratch `SD-Turbo` VAE Codec (`OmniCodec-N1/N2`) & `FastStudent`:** Plateaued at `LPIPS 0.14–0.17` (`FastStudent 0.34–0.43`), too blurry on a single-GPU budget.
3. **Meta FAIR `MS-ILLM` (`181M`) + Checkerboard Prior (`OmniImage-v2/V3`):** Frozen prior saved `-4.1%`; uniform `16×` downsampling + global GAN degraded small dense CJK text; `~72 MB` 8-bit decoder.
4. **Language-Specific Synthetic Patches & Auxiliary Rate Discounting:** Adding synthetic CJK patches hurt open-world generalization and was reverted; discounting `8×` residual bits `4×–7×` caused rate-cheating (`74.8%` active patches) until replaced with 1:1 hard-STE pricing.
5. **Frozen `Qwen4` Vision (`447M`) Conditioning on `OmniImage-V4`:** Controlled ON-vs-OFF ablation showed enabling `Qwen4` inflated bitrates `+32.9%` to `+44.5%` (`0.408 → 0.551 bpp` nature, `0.353 → 0.510 bpp` spreadsheets) and slowed encoding `10×` for `~1 dB` `PSNR` achievable cheaper via `qp`.
6. **Microsoft `CoD-Lite` (1-Step Pixel Diffusion, `0.125 / 0.0312 bpp`):** Fixed non-adaptive bitrates, garbled UI text (`PSNR 21.0–22.8 dB`, `txt = 0.438–0.617`), and `10×–30×` slower decode (`200–856 ms` vs. `PULSE-L` `14–29 ms`).
7. **`PULSE-L` `[-1, 1]` vs. `[0, 1]` Normalization Bug:** Feeding `[-1, 1]` into `PULSE-L`'s `[0, 1]` encoder collapsed portraits to `8.3–13.5 dB` (`TOPIQ 0.18`); fixing normalization restored `34.7–35.8 dB`.
8. **`SpatialROIGainNet` Latent Multiplier (`y * g_map`) on Frozen `PULSE-L`:** Controlled 30-image ablation worsened bitrate `+2.7%` mean (up to `+8.2%` vs. Stock on landscapes) while dropping `TOPIQ` (`0.707 → 0.695`, `-0.012`). Cut cleanly.
9. **Unrestricted Full-Luma `OmniImageRefinerV5` ($\alpha_y = 1.0$):** Softened generative textures (`TOPIQ 0.7073 → 0.6996`, `-0.0077`) and worsened banding (`14.14 → 14.23`). Resolved via YCbCr band-separation ($\alpha_y = 0.15$).
10. **Sideways Apple HDR Gain Map Ghosting (`EXIF 1–8`):** Portrait smartphone HDR photos (`4032×3024`, `EXIF 6`) rotated primary pixels upright (`3024×4032`) while leaving the embedded `512×384` Gain Map unrotated. Fixed by synchronizing Gain Map transforms across all 8 `EXIF` orientations with an aspect-ratio lock.
11. **Superseded Frozen `PULSE-L` + `OmniImageRefinerV5` (`1.55M`):** Superseded by end-to-end unfrozen `OmniImage-V5.4 → V5.5` (`refiner=None`, §5.2C, §5.7A).

### 6.2 Audio Compression Dead Ends (8 Iterations)
1. **Category-Routed `Mimi` / `EnCodec-32k` / `DAC-24k` & 6-Second Segmentation:** `DAC-24k` attenuated `>12 kHz` air (`10×` spectral error); starving ambient surf to `Q=9` caused metallic artifacts; 6 s splitting dropped `SI-SDR` to `-11.02 dB` (removing it recovered `+13.60 dB`).
2. **Unfrozen `DAC-44k` Codebook Collapse:** Unfreezing BF16 `RVQ` codebooks and decoder without discriminators collapsed `SI-SDR` from `+13.94` to `-55.60 dB`.
3. **`MOSS-Audio-Tokenizer-v2` (`4.0 kbps`) & `OmniAudio-V5` (`0.57–0.91 kbps`):** Scored `94–100/100` on no-reference `Audiobox Aesthetics` while failing immediate A/B listening (`83%` stereo synth loss, `10×–20×` higher spectral error than `Opus 64k`, speech `SI-SDR -0.8 dB`), illustrating that no-reference aesthetic scores alone cannot substitute for full-reference and human listening checks.
4. **Custom 48 kHz Stereo Neural MDCT (`OmniAudio-V6 → V6.3`):** Hit the classical transform floor (`51–67 kbps`, only `1.4×–1.9×` smaller than `Opus 96k`) after resolving earlier `140–174 kbps` bloat and hiss.
5. **`EnCodec-48k` & Meta `FlowDec-75m`:** `EnCodec-48k` exhibited `+16–34 dB` chunk-boundary hiss; `FlowDec-75m` (48 kHz mono general-audio, `CC-BY-NC`) ran at `2.8×` RT on Blackwell (`63×` slower than `DAC-44k`) with `+4.0 dB` inter-drum hiss on quiet gaps.
6. **`OmniAudio-V7` Mid-Training Defects:** Resolved `DAC nq=0` `+46 dB` silence bias (zero-mute gate), full-band `+5–12 dB` flow hiss (`0–6 kHz` cosine crossover taper), and mono speech scalar-gate leak (`-0.072 PQ` → independent M/S energy gate).
7. **Unfrozen `DAC-44k` Encoder+Decoder E2E Probe (900 Steps):** Even with all 9 `RVQ` codebooks frozen, unfreezing `DAC`'s continuous encoder (`76.41M`) under variable-depth straight-through `RVQ` dropout collapsed to constant single-index codes (`Music 10.10 → 0.08 kbps`, unseen `Audiobox PQ 6.3039 → 5.8394`). Confirmed empirically that keeping `DAC-44k` frozen is essential.
8. **2-Step Audio Waveform Rollout Fine-Tuning (`rollout_w = 0.5`):** Although training loss fell monotonically across Epochs 1–3 (`3.021 → 2.977 → 2.964`), mid-training gating exposed unseen `Audiobox PQ` regression of `-0.17` to `-0.42` on 5/5 clips due to regression averaging; halted at Epoch 3, retaining pure velocity-matched `OmniAudio-V7`.

### 6.3 Video Compression & Systems Dead Ends (6 Iterations)
1. **Classical `libsvtav1` Category Routing & From-Scratch `OmniVideo-N1/N2` (`5.66M–27.8M`):** Capped at `30.3 dB` with BF16 warping instability; replaced with Microsoft `DCVC-UF`.
2. **`DCVC-UF HT-S` Alternating Paused-Frame Smearing & `BF16/TF32` Entropy Mismatches:** Uneven 8-frame loss weights in `HT-S` produced alternating paused-frame dips (`-4` to `-6 dB`), and `BF16`/`TF32` arithmetic caused `2,678`/`117` entropy bin mismatches vs. `0` in IEEE-754 `FP32`. Upgrading to `HT-L` (`120.54M`) with equal paused-frame weighting and quantized `uint16` PMFs resolved both issues.
3. **Production Video Pipeline Bugs:** Fixed BF16 weight darkening (`-2.6/255`), double `ffmpeg` TV/PC range conversion (`+9.5 dB` `PSNR`), silent `1920px` 4K downscaling, and `99.04%`-zero latent entropy bloat (sparse 4×4 block-skip `rANS`).
4. **Recursive Video Refiner Drift & Standard RD Regression:** 49-frame 720p testing exposed `-1.7 dB` IIR drift in the recursive `V5` refiner; non-recursive `RefinerV5.2` eliminated drift (`0.0 dB`), but `UVG`/`MCL-JCV` ablation showed it still regressed 5/6 standardized BD-Rate metrics, leading us to disable it by default (`refiner=None`, opt-in only).
5. **1-Chunk Video Fine-Tune Bitrate Bloat (`+50%–73%`):** Module inspection established that `feature_adaptor_m` (`18.96M`) only executes when `self.memory is not None` (Chunks `1..N`), receiving identically zero gradients on single-chunk clips and misaligning temporal priors on multi-chunk 1080p video. Solved by 3-chunk (`25`-frame) unrolling (`OmniVideo-V5.4`).
6. **Metadata, Streaming & Evaluation Traps:** Fixed Display P3 `ICC` stripping, RGBA straight-alpha washout (`33×` lower RGB bias), Safari `<audio>` A/B drift (replaced by Web Audio `AudioBufferSourceNode`), `19.25 GiB → 1.87 GiB` long-track audio VRAM OOM, speaker deduplication, `0 ms` image pixel-snap bias, and deleted the uncalibrated `odaq_mushra_proxy` heuristic from `benchmarks/human_judges_2026.py`.

---

## 7. Systems Architecture, Runtime Manifest & Compute Budget

### 7.1 Full 3-Modality Video Assembly & Unified `.omni` Container

```mermaid
flowchart LR
    VIN["Input Video (.mp4 / .mov)\nFrames + Stereo Soundtrack + BT.2020/HDR"] --> SPLIT["Demuxer"]
    SPLIT -->|"Keyframes (GOP I-Frames)"| IMG["OmniImage-V5.5 (18.55M)\nUnfrozen PULSE-L, refiner=None\nC++ MLCodec_extensions_cpp rANS"]
    SPLIT -->|"Inter-Frame 8-Frame Chunks"| VID["OmniVideo-V5.4 (120.54M)\n3-Chunk 25f DCVC-UF HT-L, refiner=None\nSparse 4x4 constriction Rust rANS"]
    SPLIT -->|"48 kHz Stereo Soundtrack"| AUD["OmniAudio-V7\nDAC-44k + BiHierPrior + StereoFlow\nPG01 Exact-Integer Rust rANS"]
    IMG --> MUX["Single Unified .omni Container\n(msgpack + zstd + CRC32 + Seek Index)"]
    VID --> MUX
    AUD --> MUX
```

OmniCodec packages all three modalities into a self-describing `.omni` binary container (`omnicodec/container.py`, `msgpack` + `zstd` + IEEE `CRC32`; IANA MIME submission `application/vnd.omnicodec.omni`, Ticket `IANA #1499931`, [`docs/OMNI_FORMAT_SPEC.md`](../docs/OMNI_FORMAT_SPEC.md)) preserving Display P3 / Adobe RGB / Camera RGB `ICC` profiles, straight RGBA alpha, upright `EXIF 1–8`, Apple HDR Gain Maps, and Dolby Vision / HDR10 metadata with zero media-category routers and unified 3-knob presets (`omnicodec/presets.py`).

### 7.2 Cross-Platform Zero-PyTorch Runtime Manifest & Parity Disclosures

All file sizes below use consistent **decimal megabytes (`1 MB = 10^6 bytes`)** reconciled directly against `models/exported_decoders/omni_runtime_manifest.json` (`omni-runtime-v3.1.0`, `2026-12-23T11:42Z`), `omnicodec/export/export_decoders.py`, `adapters/native_player/omni-play`, and `web_player/`:

- **Entropy Sidecars:** `pulse_entropy_tables.bin.zst` (**`OMPE`**, `1.74 MB` / `1,739,924 B`, 64-bank `MetaPrior` + CDF tables) and `video_dcvc_uf_tables.bin.zst` (**`OMVT`**, `0.12 MB` / `122,363 B`).
- **Images (`OmniImage-V5.5`):**
  - *Decoder (`4.93M` = `image_pulse_decoder` + `em_step1` + `em_step2`, plus `1.74 MB` `OMPE`):* **`11.76 MB` FP16** (`11,763,913 B`), **`21.59 MB` FP32** (`21,586,996 B`, component rounded sum `21.58 MB`; `95.05 dB` E2E `PSNR`, `max_px_err = 1`), and **`6.98 MB` INT8** (`6,982,560 B`). No `V5.5` CoreML `.mlpackage` is registered in the current manifest; `image_pulse_em_step2` dynamic INT8 fails strict scalar parity (`29.25 dB`, `passed = false`), so production runtimes use FP16/FP32. All three decoder ONNX graphs pass `webgpu_ops_verified = true` and decode `.omni` photos 100% client-side in WebGPU (`1.49 s` warm from IndexedDB / `2.84 s` cold).
  - *Client-Side WebGPU Encoder (`image_pulse_encoder`, `12.79M`):* **`25.72 MB` FP16** (`25,715,915 B`) / **`51.24 MB` FP32** (`51,237,169 B`), paired with pure-JS `PulseRansEncoder` / `MPRI v2` / `.omni` packing (`web_player/pulse_rans.js`, `0.0` bit-exact `rANS` diff vs. C++). *Parity disclosure:* FP32 passes at `142.44 dB` (`max_abs = 2.55e-5`), whereas FP16 achieves `70.47 dB` `PSNR` with `max_abs = 1.0` on rounded integer symbols (exceeding the manifest's `0.05` strict scalar tolerance, `passed = false`). Wide-gamut `ICC`, Apple HDR Gain Maps, and non-opaque RGBA alpha images are automatically guarded from Canvas 2D sRGB stripping in `/studio` and routed to the server encoder (`evan1liu/omnicodec-studio` direct per-visitor Hugging Face `ZeroGPU` CORS).
- **Audio (`OmniAudio-V7`, `85.27M` total decoder parameters):** `54.09M` `DAC-44k` decoder + `23.18M` `BiHierAudioPriorV7` + `8.00M` `OmniStereoFlowV7` *(note: `7.10M` Prior output-head parameters were registered as buffers in the ONNX export wrapper, causing raw `sum(p.numel())` in the manifest to report `16.08M` for the Prior)*. Exported sizes: **`171.39 MB` FP16** (`DAC-44k` alone `108.66 MB`) / **`342.01 MB` FP32** / **`202.99 MB` INT8** (`omni_audio_v7_vbr_router.pt` research router: `1.71 MB`). *Execution-provider & parity disclosures:* (1) `audio_v7_dac_decoder` CoreML `.mlpackage` currently measures `27.06 dB` `PSNR` (`passed = false`, `max_abs = 0.301`), so macOS CLI runs ONNX CPU/CoreML appropriately (`146.56 dB` FP32 / `91.25 dB` FP16); (2) `audio_v7_prior` (`Mod`) and `audio_v7_stereo_flow` (`Mod`) report `webgpu_ops_verified = false`, and browser decoding intentionally forces `audio_v7_prior` onto WASM FP32 (`forceWasm=true`) to guarantee exact `PG01` `rANS` determinism (`0 / 7,805` mismatches, `148.76 dB` `PSNR`); (3) browser `decodeOav7` (`web_player/omni_decoder.js`) currently omits the optional `0–6 kHz` `audio_v7_stereo_flow` post-filter applied in Python and `omni-play`.
- **Video (`OmniVideo-V5.4`, `103.78M` default decoder; `106.58M` including opt-in `2.80M` refiner):** **`214.47 MB` FP16 / `427.45 MB` FP32 / `110.63 MB` INT8** (all including `0.12 MB` `OMVT` and opt-in refiner). Zero-PyTorch ONNX FP32 achieves `89.92 dB` mean `PSNR` (`min 86.98 dB`, `max_px_err = 1`) and FP16 achieves `66.93 dB` vs. PyTorch. *Parity & WebGPU disclosures:* `video_dcvc_uf_prior` INT8 fails strict parity (`35.94 dB`, `passed = false`); `video_dcvc_uf_prior` (`And`, `Mod`) and opt-in `video_v5_static_refiner` (`MaxPool`, `ReduceMax`) report `webgpu_ops_verified = false` and fall back to WASM for unsupported ops in ONNX Runtime Web.

### 7.3 Compute Budget & Runtime Latency Summary

Table 7.1 summarizes single-GPU training budgets and measured encode/decode latencies recorded in repository scripts and benchmark JSONs:

| Component / Benchmark | Training Hardware & Schedule | Measured Encode / Decode Speed (Verified Repo Runs) |
| :--- | :--- | :--- |
| **`OmniImage-V5.4 → V5.5`** (`18.55M` trainable `PULSE-L`) | Single GPU (`train_pulse_e2e_human.py` `8,000` steps, `batch 8`, `512px`, `~2.2 hr/arm`; `V5.5` `1,600` steps `1024px+` + 16-iter `MetaPrior` on `3,500` images) | GPU decode `14–29 ms` (`Kodak24`); GPU encode `0.14 s` (`7.2 MP`) / `0.24 s` (`12.2 MP`); browser WebGPU `.omni` decode `1.49 s` warm / `2.84 s` cold |
| **`OmniAudio-V7`** (`23.18M` Prior + `8.00M` Flow + `423K` VBR v2) | Single Blackwell RTX PRO 6000 (`train_audio_v7.py`: `10,000` clips, up to `55` Prior / `65` Flow epochs, `<=8.5 hr` cap; `VBR v2` `train_audio_v7_vbr.py`) | GPU `OmniStereoFlowV7`: `36–38×` real-time (RT); `DAC-44k` Blackwell: `177×` RT; Set A CPU/MPS 30-clip full encode+decode (`audio_matched_rate.json`): `250–302 s` (`~8.3–10.1 s/clip`) vs. `Opus` `10–15 s`, `HE-AAC v2` `7.2–7.4 s`, `Raw DAC` `168–236 s` |
| **`OmniVideo-V5.4`** (`120.54M` `DCVC-UF HT-L`, 3-chunk `25f`) | Single GPU (`train_video_v54_3chunk.py`: `1,600` steps, `batch 4`, `crop 256`, `2,032` clips; 100-step 3-chunk probe `205.9 s`, `3.98 GB` VRAM on L4) | Stress audit `2,190` files (`1,232` img + `708` aud + `250` vid): `2h 11m` total on NVIDIA L4; classical `VVC` reference (`image_vvc_h266.json`, 49f 1080p `Beauty`): `vvencapp faster` `2.43 s` enc / `0.48 s` dec vs. `medium` `18.26 s` enc / `0.52 s` dec |

---

## 8. Limitations and Future Work

1. **Full-Resolution, Unmonitored Standardized Evaluation & Strong Anchors:** As detailed in §5.7D, peer-reviewed top-venue submission requires (a) evaluating `TOPIQ-FR-PIPAL` natively without `384×384` aspect-warping, `SSIM`/`LPIPS` at native resolution across all 96 video frames, and `ColorVideoVDP` across all 96 frames using BT.709 YUV decoding; (b) re-selecting `OmniVideo-V5.4` strictly on a validation set disjoint from `UVG` and `TOPIQ-FR-PIPAL`; (c) benchmarking video against `VTM` or `vvencapp --preset medium/slow`, 10-bit `SVT-AV1` (`preset 2–4`), and `x265 veryslow` across all `30` `MCL-JCV` sequences and HEVC Class B–E, using native `DCVC-UF-Intra` keyframes for Stock `DCVC-UF`; (d) extending classical image anchors to `0.75–1.0 bpp` to match `OmniImage-V5.5`'s elevated rate floor and adding competing learned codecs (`JPEG AI`, `ELIC`, `MS-ILLM`, `Mimi`, `FlowDec-75m` dual-mono); and (e) decoupling single-factor ablations for `V5.4 → V5.5` and `V5.3 → V5.4`.
2. **Multi-Observer Subjective Studies:** Table 5.5 consists solely of `N = 1` author pilot trials on pre-`V5.5` image and pre-`V5.4` video models. Completing the live `N >= 15` multi-listener ITU-R BS.1534 MUSHRA study (`/mushra`) for `OmniAudio-V7` and running naïve multi-observer visual studies specifically on `OmniImage-V5.5` and `OmniVideo-V5.4` remain essential.
3. **Architectural & Systems Improvements:** Closing the `-23%` to `-40%` bidirectional lookahead gap against 32-frame `VVC RA` and `SVT-AV1 RA` requires bidirectional neural B-frame coding; replacing `video_rans.py`'s chunk-wide histogram with integerized per-element scales (`DCVC-RT` / `PG01` style) could recover video entropy efficiency; fixing `audio_v7_dac_decoder` CoreML parity (`27.06 dB`), wiring `audio_v7_stereo_flow` into browser `decodeOav7`, and stabilizing Learned VBR v2's high-rate monotonicity before production integration are direct engineering priorities. Finally, OmniCodec currently composes three separate MIT-licensed backbones rather than a unified multimodal backbone.

---

## 9. Conclusion

OmniCodec demonstrates that disciplined single-GPU fine-tuning, cross-platform entropy coding, and transparent systems engineering can deliver verified rate–perception improvements and a working three-modality `.omni` runtime atop open-source foundation codecs:
- **Images (`OmniImage-V5.5`, `18.55M` trainable `PULSE-L`, `refiner=None`):** Improves over Stock `PULSE-L` across all 14/14 BD-Rate metrics (`Kodak24` 7/7: `-17.78%` `TOPIQ-FR-PIPAL`, `-6.40%` std `ColorVideoVDP`, `-4.49%` `DISTS`, `-2.97%` `PSNR`; `CLIC2021_valid` 7/7: `-10.97%` `TOPIQ`, `-10.18%` std `ColorVideoVDP`, `-7.54%` `LPIPS`, `-6.37%` `PSNR`); dominates `VVC` Intra on `LPIPS`/`DISTS` while trading distortion on 5/7 metrics per the RDP frontier; outperforms `AVIF` on `CLIC2021` perceptual metrics and `JXL`/`WebP` across overlapping metrics; preserves wide-gamut `ICC`, alpha, `EXIF 1–8`, and Apple HDR Gain Maps; and supports `25.72 MB` FP16 client-side WebGPU encoding.
- **Audio (`OmniAudio-V7`, `85.27M` decoder):** Cuts 48 kHz stereo bitrates `23%–38.8%` below raw `DAC-44k` via `BiHierAudioPriorV7` (`23.18M`) + `PG01` exact-integer `constriction` Rust `rANS` (`0 / 7,805` cross-hardware mismatches, `148.76 dB` `PSNR`) and `0–6 kHz` `OmniStereoFlowV7` (`8.00M`). On single-platform Set B, shipping Heuristic VBR outperforms `Opus` (`-75.10%` `PQ`, `-76.14%` `MR-STFT`) and `Raw DAC-44k` (`-52.07%` `PQ`), and our `423K` (`1.71 MB`) Learned VBR v2 research router improves over `CBR` on `PQ`, `CLAP-FAD`, and `SI-SDR` (while `CBR` leads `MR-STFT`). Against `3.2–7.0×` higher-bitrate macOS `exhale` basic SBR (`33.6–62.4 kbps`) and Apple `HE-AAC v2` (`27.7–39.9 kbps`), raw operating points clarify that `exhale` leads all full-reference/distributional metrics and `HE-AAC v2` leads `MR-STFT`/`SI-SDR`, whereas `OmniAudio-V7` operates at `5.1–9.2 kbps` with true Mid/Side stereo preservation.
- **Video (`OmniVideo-V5.4`, `120.54M` 3-chunk `25f` `DCVC-UF HT-L`, `refiner=None` default):** Resolves 1-chunk `feature_adaptor_m` zero-gradient starvation (`0.0000 → 0.6018 → 0.7810`) and eliminates `V5.3`'s Paused-`JOD` regression (`-27.68%` on `UVG`). Across the unified 5-point `qp = 12..60` grid, `OmniVideo-V5.4` outperforms `VVC` Low-Delay (`faster`), Low-Delay `SVT-AV1 v4.3.0`, and `x265` across all 6/6 `UVG` metrics, and beats Stock `DCVC-UF HT-L` on 5/6 `UVG` metrics and 5/6 unmonitored `MCL-JCV` metrics (`+0.63%` `PSNR`), while our `VVC RA vs. LD` control isolates `-38.56%` `PSNR` and `-40.37%` `LPIPS` to 32-frame bidirectional lookahead.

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
9. R. K. Mantiuk et al. *ColorVideoVDP: A Visual Difference Predictor for Image, Video and Display Distortions.* ACM Transactions on Graphics (SIGGRAPH), 2024.
10. C. Chen, J. Mo, J. Hou, H. Wu, L. Liao, W. Sun, Q. Yan, and W. Lin. *TOPIQ: A Top-Down Approach from Semantics to Distortions for Image Quality Assessment.* IEEE TIP, 2024.
11. A. Tjandra, Y.-C. Wu, B. Guo, J. Hoffman, B. Ellis, A. Vyas, B. Shi, S. Chen, M. Le, N. Zacharov, C. Wood, A. Lee, and W.-N. Hsu. *Meta Audiobox Aesthetics: Unified Automatic Quality Assessment for Speech, Music, and Sound.* Meta FAIR, 2025 (`arXiv:2502.05139`).
12. Z. Jia, T. Zhang, Z. Zheng, W. Xie, J. Li, B. Li, H. Li, and Y. Lu. *PULSE: Unlocking Practical Image Compression on Single-Thread CPU.* USTC & Microsoft Research Asia, September 2026 (`arXiv:2609.18602`, `microsoft/GenCodec`).
13. J. Li, W. Xie, Z. Jia, B. Li, Z. Guo, X. Zhang, and Y. Lu. *Ultra-Fast Neural Video Compression (DCVC-UF).* IEEE/CVF CVPR, 2026 (`arXiv:2606.04410`, `microsoft/DCVC`).
14. ASLP-Lab (Northwestern Polytechnical University). *OmniCodec: Low Frame Rate Universal Audio Codec with Semantic–Acoustic Disentanglement.* March 2026 (`arXiv:2603.20638`, `github.com/ASLP-lab/OmniCodec`). *(Cited explicitly for naming disambiguation; unrelated audio-only codec.)*
15. Y. Chae, W. Choi, Y. Takida, J. Koo, Y. Ikemiya, Z. Zhong, K. W. Cheuk, M. A. Martínez-Ramírez, K. Lee, W.-H. Liao, and Y. Mitsufuji. *Variable Bitrate Residual Vector Quantization for Audio Coding (VRVQ).* NeurIPS ML Compression Workshop 2024 / IEEE ICASSP 2025 (`arXiv:2410.06016`).
16. J. Li, B. Li, and Y. Lu. *Neural Video Compression with Feature Modulation (DCVC-FM).* IEEE/CVF CVPR, 2024.
17. Z. Jia, B. Li, J. Li, W. Xie, L. Qi, H. Li, and Y. Lu. *Towards Practical Real-Time Neural Video Compression (DCVC-RT).* IEEE/CVF CVPR, 2025.
18. S. Welker, M. Le, R. T. Q. Chen, W.-N. Hsu, T. Gerkmann, A. Richard, and Y.-C. Wu. *FlowDec: A Flow-Based Full-Band General Audio Codec with High Perceptual Quality.* ICLR, 2025 (`arXiv:2503.01485`).
19. A. Défossez, L. Mazaré, M. Orsini, A. Royer, P. Pérez, H. Jégou, E. Grave, and N. Zeghidour. *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue (Mimi Audio Codec).* Kyutai, 2024 (`arXiv:2410.00037`).
20. OpenMOSS Team. *MOSS-Audio-Tokenizer: Unified Neural Audio Tokenization for Speech and General Audio.* OpenMOSS, 2026.
21. M. J. Muckley, A. El-Nouby, K. Ullrich, H. Jégou, and J. Verbeek. *Improving Statistical Fidelity for Neural Image Compression with Implicit Local Likelihood Models (MS-ILLM).* ICML, 2023.
22. R. Bamler. *Understanding Entropy Coding With Asymmetric Numeral Systems (ANS): A Statistician's Perspective (`constriction`).* `arXiv:2201.01741`, 2022.
23. J. Duda. *Asymmetric Numeral Systems: Entropy Coding Combining Speed of Huffman Coding with Compression Rate of Arithmetic Coding.* `arXiv:1311.2540`, 2013.
24. N. Vyas, D. Morwani, R. Zhao, I. Shapira, D. Brandfonbrener, L. Janson, and S. Kakade. *SOAP: Improving and Stabilizing Shampoo Using Adam for Language Modeling.* ICLR, 2025 (`arXiv:2409.11321`).
25. M. Oquab, T. Darcet, T. Moutakanni, H. Vo, M. Szafraniec, V. Khalidov, P. Fernandez, D. Haziza, F. Massa, A. El-Nouby, et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR, 2024.
26. R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS).* IEEE/CVF CVPR, 2018.
27. K. Ding, K. Ma, S. Wang, and E. P. Simoncelli. *Image Quality Assessment: Unifying Structure and Texture Similarity (DISTS).* IEEE TPAMI, 2020.
28. Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity (SSIM).* IEEE TIP, 2004.
29. J. Gu, H. Cai, H. Chen, X. Ye, J. Ren, and C. Dong. *PIPAL: A Large-Scale Image Quality Assessment Dataset for Perceptual Image Restoration.* ECCV, 2020.
30. Y. Wu, K. Chen, T. Zhang, Y. Hui, T. Berg-Kirkpatrick, and S. Dubnov. *Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation (CLAP).* IEEE ICASSP, 2023.
31. K. Kilgour, M. Zuluaga, D. Roblek, and M. Sharifi. *Fréchet Audio Distance: A Metric for Evaluating Music Enhancement Algorithms (FAD).* Interspeech, 2019.
32. J. Le Roux, S. Wisdom, H. Erdogan, and J. R. Hershey. *SDR — Half-Baked or Well Done? (SI-SDR).* IEEE ICASSP, 2019.
33. G. Bjøntegaard. *Calculation of Average PSNR Differences between RD-Curves (BD-Rate).* ITU-T VCEG-M33, 2001.
34. B. Bross, Y.-K. Wang, Y. Ye, S. Liu, J. Chen, G. J. Sullivan, and J.-R. Ohm. *Overview of the Versatile Video Coding (VVC) Standard and Its Applications.* IEEE TCSVT, 2021.
35. J.-M. Valin, K. Vos, and T. Terriberry. *Definition of the Opus Audio Codec.* IETF RFC 6716, 2012.
36. A. Mercat, M. Viitanen, and J. Vanne. *UVG Dataset: 50/120fps 4K Sequences for Video Codec Analysis and Development.* ACM MMSys, 2020.
37. H. Wang, W. Gan, S. Hu, J. Y. Lin, L. Jin, L. Song, P. Wang, I. Katsavounidis, A. Aaron, and C.-C. J. Kuo. *MCL-JCV: A JND-Based H.264/AVC Video Quality Assessment Dataset.* IEEE ICIP, 2016.
38. International Telecommunication Union (ITU-R). *Recommendation BS.1534-3: Method for the Subjective Assessment of Intermediate Quality Level of Audio Systems (MUSHRA).* 2015.

# OmniCodec: End-to-End Human-Perceptual Neural Compression, Band-Separated Refinement, and Zero-Drift Integer Entropy Coding Across Images, Audio, and Video

**Evan Liu**  
*Independent Researcher — University of Wisconsin–Madison*  
*December 2026 · Technical Report & Open-Source Release*

---

## Abstract

Open-source neural compression backbones trained by industrial research laboratories outperform classical transform codecs across many perceptual regimes, yet exhibit systematic visual and auditory failure modes at low bitrates and are rarely adapted end-to-end or packaged into interoperable cross-platform runtimes on a single-GPU budget. We present **OmniCodec (`.omni`)**, an open-source three-modality neural compression suite, binary container format, and cross-device WebGPU/ONNX/CoreML/Tauri desktop systems synthesis built atop three MIT-licensed foundation codecs. We systematically compare **frozen-backbone band-separated post-refinement** against **end-to-end unfrozen training-time perceptual teacher distillation** (incurring zero inference-time teacher overhead) paired with cross-hardware exact-integer range Asymmetric Numeral Systems (`rANS`) entropy coding across all three modalities: Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` (and pure-JS) integer-cumulative-distribution-function (`CDF`) `rANS` for images, **`PG01` phase-guarded exact-integer `constriction` Rust `rANS`** for audio, and **`PGV5` (`OVY5` / `v5`) phase-guarded quantized per-element Gaussian `constriction` Rust `rANS`** (with backwards-compatible `v4` decoding) for video.

- **Images (`OmniImage-V5.5`, `refiner=None`):** We unfreeze all `18.55M` trainable parameters (`19.29M` total tensors including `0.79M` buffers) of Microsoft Research Asia's `PULSE-L` [12] using offline perceptual and semantic teachers—zoomed `ColorVideoVDP` (`24` pixels per degree, `ppd`), `DeepGaze III` fixation maps, `518px` dense `DINOv2-S/14` worst-patch surprise, peak-sampled `128×128` local Learned Perceptual Image Patch Similarity (`LPIPS`) crops, unscaled `PULSE DinoDiscriminator`, RGB cross-channel color/contrast lock, and advantage-weighted crop sampling—without face or optical character recognition (`OCR`) detectors. Trained with the `SOAP` optimizer (`weight_decay = 0.0`) on `9,966` native `>=768px` open-world images (`OmniImage-V5.4`), then refined at native `1024px+` with `DISTS`/`LPIPS`, model averaging, and a 16-iteration 64-bank integer `MetaPrior` calibrated on `3,500` images (`OmniImage-V5.5`), production `OmniImage-V5.5` (`refiner=None`) is evaluated on a single machine at **100% native full resolution** (zero `384×384` `TOPIQ-FR-PIPAL` bilinear warping, zero `max_side = 1024` downscaling) across `Kodak24` (`N = 24`, `768×512`) and `CLIC2021_valid` (`N = 41`, up to `2048×1370`) against 7 neural and classical anchors (`Stock PULSE-L`, Meta `MS-ILLM` [21], `CompressAI mbt2018_mean` [2, 39], Fraunhofer `VVC` Intra [34, 40], extended `AVIF`, `JPEG XL`, and `WebP`). `OmniImage-V5.5` improves over Stock `PULSE-L` on all **14/14** native full-resolution Bjøntegaard Delta Rate (`BD-Rate`) metrics (`Kodak24`: `-14.40%` `TOPIQ-FR-PIPAL`, `-6.42%` `CVVDP ppd=60`, `-4.39%` `DISTS`, `-3.91%` `CVVDP ppd=24`, `-2.96%` `PSNR`, `-0.86%` `LPIPS`, `-0.82%` `SSIM`; `CLIC2021_valid`: `-15.83%` `TOPIQ-FR-PIPAL`, `-10.24%` `CVVDP ppd=60`, `-6.67%` `CVVDP ppd=24`, `-6.35%` `PSNR`, `-4.62%` `SSIM`, `-2.45%` `DISTS`, `-1.17%` `LPIPS`), beats `JPEG XL` and `WebP` on all 14/14 metrics (including non-overlapping `LPIPS`/`DISTS` dominance), beats `AVIF` on 4/5 overlapping metrics on `CLIC2021_valid` (`PSNR +1.07%`) while trailing `AVIF` on `Kodak24` `PSNR`/`CVVDP`, and beats Meta `MS-ILLM` on 5/7 metrics (`PSNR`, `SSIM`, `TOPIQ`, `CVVDP ppd=24`, and marginal-overlap `DISTS`) while **losing to `MS-ILLM` on `LPIPS` (`+2.30% / +6.18%`) and `CVVDP ppd=60` (`+9.36% / +1.77%`)**. Removing `384×384` warping flips `OmniImage-V5.5` vs. `VVC` Intra on `TOPIQ-FR-PIPAL` from `+6.44% / +22.47%` to **`-14.74% / -21.31%`** alongside non-overlapping `LPIPS`/`DISTS` wins, while **`VVC` Intra strictly wins `PSNR` (`+47.80% / +47.78%`), `SSIM` (`+20.27% / +24.36%`), and `CVVDP ppd=60/24` (`+20.70% / +15.88%` Kodak, `+15.43% / +19.69%` CLIC)**, and `mbt2018_mean` wins `PSNR`, `SSIM`, and `Kodak24` `CVVDP ppd=60`.
- **Audio (`OmniAudio-V7`):** Built on frozen Descript Audio Codec (`DAC-44k`) [6] polyphase-resampled to and from `48 kHz` stereo, we combine adaptive Mid/Side residual vector quantization (`RVQ`) depth allocation (shipping Bark psychoacoustic Heuristic VBR default, plus a released `423K`-parameter `1.71 MB` Learned VBR v2 research router), a from-scratch `23.18M`-parameter 8-pass bidirectional-hierarchical Transformer prior (`BiHierAudioPriorV7`) with `PG01` phase-guarded exact-integer `constriction` Rust `rANS` (`0 / 7,805` cross-hardware mismatches, `148.76 dB` ONNX-vs-PyTorch `PSNR`), and an `8.00M`-parameter 2-step deterministic `0–6 kHz` Rectified Flow post-refiner (`OmniStereoFlowV7`) with independent Mid/Side energy gating. Evaluated strictly on a **single macOS machine** (`ref_audiobox_pq = 6.2699`, `N = 30` held-out 48 kHz stereo Set B; zero cross-platform CUDA-vs-MPS drift) against `Meta EnCodec 48 kHz Stereo` [5], `Kyutai Mimi` [19] (24 kHz mono and `2×` dual-mono stereo), `Meta NDAC-75` and `Meta FlowDec-75m` [18] (ICLR 2025 official `step=800000.ckpt` EMA, 48 kHz, `6` NFE), `Raw DAC-44k`, `Opus` [35], Apple `HE-AAC v2`, and `exhale 1.2.2` `xHE-AAC` (basic SBR), shipping `OmniAudio-V7` Heuristic VBR (`3.65–8.89 kbps`) outperforms `EnCodec 48k Stereo` on all 5/5 BD-Rate metrics (`-75.42%` `PQ`, `-82.65%*` `FAD`, `-29.92%` `MR-STFT`, `-36.20%` `SI-SDR`, `-32.85%` `Side`), `NDAC-75 2× Stereo` (`-51.69%` `PQ`, `-27.35%` `MR-STFT`, `-71.46%` `SI-SDR`, `-30.09%` `Side`), `Raw DAC-44k` (`-46.44%` `PQ`, `-48.58%` `FAD`, `-26.07%` `MR-STFT`, `-43.79%` `SI-SDR`, `-32.19%` `Side`), `Opus` (`-74.01%` `PQ`, `-63.56%` `FAD`, `-82.25%*` `MR-STFT`, `-51.26%` `SI-SDR`), and `FlowDec-75m` (`nq = 10` direct comparison: `V7 q = 16` at `7.05 kbps` beats `FlowDec-75m 2×` at `15.02 kbps` across all 6 metrics). Explicit losses are documented alongside wins: **`Kyutai Mimi` beats `V7 CBR` on sub-5 kbps `Audiobox PQ` (`+17.95%` `2×` stereo, `+115.09%` mono; `+67.29%` vs. Heuristic in mono)** despite 12 kHz Nyquist bandwidth and negative `SI-SDR`; **`exhale xHE-AAC` (`33.6–62.4 kbps`) and Apple `HE-AAC v2` (`27.7–39.9 kbps`) strictly dominate high-bitrate waveform/spectral fidelity (`SI-SDR`, `xHE-AAC` `CLAP-FAD`/`MR-STFT`/`Mel-FD`)**; `EnCodec 24.3k` reaches higher peak `SI-SDR` (`+7.47 dB`) and lower `Mel-FD` (`19.5` vs. `33.4–40.4`); and **`V7 Learned VBR v2` loses `MR-STFT` (`+149.45%`) and `Side` (`+67.72%`) to `V7 CBR`** (and `MR-STFT +23.11%` to Heuristic VBR).
- **Video (`OmniVideo-V5.4`, `refiner=None` default, shipped `PGV5`/`OVY5` `v5` `rANS`):** Built on Microsoft Research Asia's `DCVC-UF HT-L` [13] (`120.54M`, 8-frame chunks), we diagnose why 1-chunk fine-tuning inflated 1080p bitrates (`+50%–73%`): the `18.96M`-parameter cross-chunk `feature_adaptor_m` module receives identically `0.0000` gradient on 9-frame clips (`0.0000 → 0.6018 → 0.7810` across 1/2/3 chunks). Full 3-chunk (`25`-frame) unrolling (`1,600` steps on `2,032` open-world clips, `gan_w = 0.0`, `refiner=None`) is paired with **`PGV5` (`OVY5` / `v5`)** zero-drift quantized per-element Gaussian `scales_k` `rANS` (`64` log-spaced bins `[0.11, 16.0]`, `group_size = 512`, centered dyadic zig-zag phase step `7/2048`, exact 24-bit integer Gaussian weights, IEEE-754 FP32-pinned causal loop with `max|Δu| = 0.000108` MPS↔CPU vs. `0.046` in FP16), cutting P-chunk bytes `-25.09%` to `-30.61%` on real `320×192` 17-frame video at `0.0` pixel difference (`1,413 B` Zstd phase trailer, `43.1 ms` encode / `100.0 ms` decode at `1080p`, `0` MPS↔CPU/NumPy/JS mismatches, `max_abs = 1/255` / `94.48–96.56 dB` end-to-end over 33 frames / 4 chunks across PyTorch, zero-PyTorch ORT, and Node.js WASM). On our **full-rigor benchmark** (exact ITU-R BT.709 YUV, full 96-frame `ColorVideoVDP`, native 1080p `TOPIQ`/`SSIM`/`LPIPS`, consistent 5-point curves across 12 codecs including `VVenC` `VVC --preset medium` LD/RA [40], `DCVC-RT` CVPR 2025 [17], and Clean `Stock DCVC-UF + Native-Intra`), legacy flat-histogram **`v4` loses 6/6 to Clean Stock and 5/6 to `VVC medium LD` and `DCVC-RT`**, whereas upgrading to **`v5` (`PGV5`)** saves `-21.6%` to `-21.9%` on `UVG` (`-17.92%` net total with `PG01` `gs = 256` trailer, `0 / 2,088,960` CPU↔CUDA mismatches) and beats `DCVC-RT` **6/6**, Clean `Stock DCVC-UF + Native-Intra` **4/4 perceptual** (`LPIPS -20.77%`, `TOPIQ -9.09%`, `CVVDP30 -9.45%`, `Paused -4.64%`; losing `PSNR +23.44%`, `SSIM +12.52%`), and `VVC medium LD` / `SVT-AV1 LD` / `x265 medium` **5/6**. Three concrete weaknesses remain and are disclosed prominently: **(1)** full 96-frame 30 fps temporal `ColorVideoVDP` regression against `VVC medium LD` across all tested neural video codecs (`+88.36%` `V5.4 v5`, `+95.16%` Stock `DCVC-UF`, `+132.69%` `DCVC-RT`) due to chunk-boundary temporal flicker; **(2)** 32-frame bidirectional `VVC --preset medium RA` beating every low-delay neural codec on **6/6** metrics; and **(3)** on strictly-unseen `MCL-JCV` (`videoSRC01` + `videoSRC05`), while `v5` cuts `-22.6%` to `-24.4%` vs. `v4` and wins `LPIPS` (`-50.29%` vs. Stock, `-35.14%` vs. `VVC medium LD`), `OmniVideo-V5.4` over-allocated `4.4×` Stock's bitrate at `q = 12` on high-motion textured `videoSRC05` and **lost `PSNR`/`SSIM`/`TOPIQ`/`CVVDP` even with `v5`**, exposing `UVG` validation overfitting and perceptual rate inflation.

> **Naming Disambiguation:** This project—**OmniCodec (`.omni`)**, an open-source multi-modal `.omni` container format and three-modality neural codec suite spanning Images (`OmniImage-V5.5`), 48 kHz Stereo Audio (`OmniAudio-V7`), and Video (`OmniVideo-V5.4`)—is an independent effort and is unrelated to **`ASLP-lab/OmniCodec`** (*"OmniCodec: Low Frame Rate Universal Audio Codec with Semantic–Acoustic Disentanglement"*, `arXiv:2603.20638`, March 2026, Northwestern Polytechnical University) [14], which is an audio-only speech/music/SFX codec.

---

## 1. Introduction

Classical transform codecs—`JPEG`, `WebP`, `AVIF`, `JPEG XL`, `Opus` [35], `HE-AAC v2`, `xHE-AAC` (ISO/IEC 23003-3 `USAC`), `HEVC/x265`, `AV1/SVT-AV1`, and Versatile Video Coding (`VVC` / H.266) [34, 40]—combine hand-crafted block transforms, linear prediction, and context-adaptive entropy coding. Open-source neural foundation codecs such as Descript Audio Codec (`DAC-44k`) [6], Microsoft Research Asia's `PULSE` [12], and Microsoft Research Asia's `DCVC-UF` [13] demonstrate that learned nonlinear transforms and generative or conditional decoders can substantially reduce bitrates in perceptual regimes.

This creates a focused systems and empirical research question for an independent researcher operating on a single-GPU compute budget: *what verifiable engineering and rate–perception improvements can be achieved atop permissively licensed pretrained neural codecs, where do those improvements break down under rigorous full-resolution and cross-domain evaluation, and how can all three modalities be delivered in zero-drift cross-platform runtimes?* Algorithmically, the individual components used in this work build on established 2023–2026 techniques—second-order `SOAP` optimization [24] and perceptual/semantic loss distillation for learned image compression, variable-bitrate residual vector quantization (`VRVQ`-style straight-through estimation) [15], Transformer entropy coding of discrete audio tokens [5], conditional flow-matching audio post-filtering [18], and multi-chunk temporal unrolling of conditional video codecs [16, 17]. The contribution of **OmniCodec (`.omni`)** is an integrated three-modality systems and empirical compression study: diagnosing and fixing concrete failure modes across all three modalities, introducing phase-guarded exact-integer entropy coding (`PG01` for audio and `PGV5` / `OVY5` for video) to achieve zero-drift cross-hardware decoding across Python, NumPy, and browser WebGPU/WASM, shipping a native Tauri v2 desktop `OmniPlayer` alongside zero-PyTorch ONNX/CoreML/WebGPU runtimes, and reporting rigorous full-resolution external neural/classical benchmarks alongside negative results and explicit losses (§5–§6).

Raw pretrained neural codecs exhibit distinct failure modes under forensic inspection:

1. **Images:** Ultra-low-bitrate generative decoders (`~0.19 bpp`) synthesize plausible micro-textures, yet exhibit global color cast (`CIEDE2000 > 3.0`), portrait exposure shifts, sky banding, `2×2` foliage checkerboard artifacts, and—under poorly configured fine-tuning—low-`qp` high-frequency collapse and horizontal/vertical edge anisotropy.
2. **Audio:** Fixed-depth `RVQ` tokenizers spend identical bits on empty mono side channels while exhibiting vocal roughness, metallic transients, stereo pan collapse, and—when paired with unconstrained full-band generative refiners—`+5` to `+12 dB` of high-frequency hiss in quiet inter-drum gaps.
3. **Video:** Neural inter-frame codecs exhibit static-background pixel shimmer ("boil"), exposure flicker, chunk-boundary temporal flicker, and mosquito ringing; naïve single-chunk fine-tuning starves cross-chunk memory adaptation (`feature_adaptor_m`, `18.96M` parameters) of gradients (`+50%–73%` multi-chunk bitrate bloat), chunk-wide flat-histogram entropy coding forfeits `20%–30%` of per-element Gaussian `scales_k` efficiency, and recurrent temporal post-filters drift over long sequences.

### Attribution: Pretrained Backbones vs. Independent Contributions

Table 0 separates upstream MIT-licensed foundations from components independently designed, trained, exported, and evaluated in this work:

| Modality (Active Status) | Pretrained Foundation Backbone (MIT License) | Independent Engineering & Training Contributions | Verified Outcome & Explicit Tradeoffs (Primary Benchmarks §5.1–§5.3) |
| :--- | :--- | :--- | :--- |
| **Images — Production (`OmniImage-V5.5`, `refiner=None`)** | Microsoft Research Asia `PULSE-L` [12] (`18.55M` trainable / `19.29M` total tensors, C++ `MLCodec_extensions_cpp` rANS, trained with face+OCR detectors) | Unfroze all `18.55M` trainable parameters (`SOAP`, `weight_decay=0.0`, offline `ColorVideoVDP ppd=24` + `DeepGaze III` + `518px DINOv2-S/14` + peak-sampled `128px` ROI `LPIPS` + unscaled `DinoDiscriminator` + RGB lock, zero face/OCR detectors), then native `1024px+` `DISTS`/`LPIPS` polish (`1,600` steps + model soup) + 16-iter 64-bank `MetaPrior` (`3,500` HR images) + viewing-acuity `qp` scaling (`refiner=None`) + `25.72 MB` FP16 WebGPU encoder | **14/14 native full-res BD-Rate wins vs. Stock `PULSE-L`** (`Kodak24` `-14.40%` `TOPIQ`, `-6.42%` `CVVDP60`, `-4.39%` `DISTS`, `-2.96%` `PSNR`; `CLIC2021` `-15.83%` `TOPIQ`, `-10.24%` `CVVDP60`, `-6.35%` `PSNR`, `-1.17%` `LPIPS`). Beats `MS-ILLM` 5/7 (`-19.79% / -21.26%` `TOPIQ`, losing `LPIPS` & `CVVDP60`); beats `VVC` Intra on `TOPIQ` (`-14.74% / -21.31%`) and non-overlapping `LPIPS`/`DISTS` while **losing `PSNR`, `SSIM`, `CVVDP60/24`**; beats `AVIF` 4/5 overlapping on `CLIC2021` (losing `Kodak24` `PSNR`/`CVVDP`), and `JXL`/`WebP` 14/14 (§5.1). |
| **Audio — Production (`OmniAudio-V7`)** | Frozen Descript `DAC-44k` [6] (`44.1 kHz` internal core, `15.54–15.75 kbps` fixed stereo) | Adaptive Mid/Side Bark-JND depth allocator (shipping Heuristic VBR default) + `23.18M` 8-pass `BiHierAudioPriorV7` trained from scratch + `PG01` phase-guarded exact-integer `constriction` Rust `rANS` (`0 / 7,805` mismatches, `148.76 dB` `PSNR`) + `8.00M` band-limited `0–6 kHz` `OmniStereoFlowV7` + released `423K` (`1.71 MB`) Learned VBR v2 research router | Single-machine macOS Set B (`N=30`, `ref_PQ=6.2699`): Heuristic VBR beats `EnCodec 48k Stereo` 5/5 (`-75.42%` `PQ`, `-29.92%` `MR-STFT`), `NDAC-75 2×` (`-51.69%` `PQ`), `Raw DAC-44k` 5/5 (`-46.44%` `PQ`), `Opus` (`-74.01%` `PQ`, `-51.26%` `SI-SDR`), and `FlowDec-75m` (`nq=10` direct comparison). **Losses:** `Mimi` beats `V7 CBR` on sub-5k `PQ` (`+17.95%` stereo, `+115.09%` mono); `xHE-AAC` & `HE-AAC v2` dominate high-rate `SI-SDR`/`MR-STFT`; `EnCodec 24.3k` leads peak `SI-SDR`/`Mel-FD`; Learned VBR v2 loses `MR-STFT` (`+149.45%`) & `Side` (`+67.72%`) to `CBR` (§5.2). |
| **Video — Production (`OmniVideo-V5.4`, `refiner=None`, `PGV5` `v5` `rANS`)** | Microsoft Research Asia `DCVC-UF HT-L` [13] (`120.54M`, 8-frame joint chunks) | Diagnosed 1-chunk `feature_adaptor_m` (`18.96M`) zero-gradient starvation; 3-chunk (`25`-frame) unrolled E2E fine-tuning (`1,600` steps, `2,032` clips, `gan_w=0.0`, `refiner=None` default; `2.80M` `RefinerV5.2` opt-in only) + shipped **`PGV5` (`OVY5` / `v5`)** quantized per-element Gaussian `rANS` (`64` bins, `gs=512`, zig-zag phase step `7/2048`, FP32-pinned causal loop, `-25.09%` to `-30.61%` P-chunk savings, `0.0` px diff) | Full-rigor BT.709 96f `UVG`: `v4` flat-hist loses 6/6 to Clean Stock and 5/6 to `VVC medium LD`/`DCVC-RT`; upgrading to **`v5` (`PGV5`)** beats `DCVC-RT` **6/6**, Clean Stock **4/4 perceptual** (losing `PSNR`/`SSIM`), and `VVC medium LD`/`SVT-AV1 LD`/`x265 medium` **5/6**. **Losses:** all neural codecs lose 96f 30 fps `CVVDP` (`+88.36%` `V5.4 v5` vs `VVC medium LD`) and lose 6/6 to 32f `VVC medium RA`; on unseen `MCL-JCV` (`videoSRC01`+`05`), `V5.4` over-allocates `4.4×` Stock rate on `videoSRC05` (`q=12`) and loses 5/6 even with `v5` (winning `LPIPS -50.29%` / `-35.14%`) (§5.3). |
| **Cross-Modality Systems & Desktop/Web Runtimes** | Open ONNX/WebGPU/Tauri tooling | Unified `.omni` container (`msgpack` + `zstd` + `CRC32`, bit-exact Display P3 / Adobe RGB / Camera RGB `ICC`, straight RGBA alpha, `EXIF 1–8` upright `HDR` Gain Maps, BT.2020/HLG/PQ), 3-knob presets (`omnicodec/presets.py`), native **OmniPlayer** Tauri v2 desktop app (macOS `.dmg` + Windows `.exe`/`.msi`, `.omni` OS file association, offline photo encoding, multi-file batch encode/decode), zero-PyTorch `decode_standalone.py`, browser WebGPU/WASM `v4`/`v5` decoders + pure-JS `PULSE`/`constriction` `rANS`, `/eval` & `/mushra` testbeds | Verified across `2,190` stress scenarios (`100%` bit-exact `ICC`), `0` cross-hardware `rANS` mismatches across Python/NumPy/JS (`PG01` & `PGV5`), and zero-server offline desktop/browser decoding (§4, §7). |

### Summary of Contributions

1. **Empirical Comparison of End-to-End Distillation vs. Band-Separated Post-Refinement:** We establish where end-to-end unfrozen fine-tuning supersedes post-filtering (`OmniImage-V5.5`, `refiner=None`, 14/14 native full-resolution BD-Rate wins over Stock `PULSE-L`; `OmniVideo-V5.4`, `refiner=None`, 3-chunk `25`-frame unrolling eliminating 2-chunk `V5.3` paused-frame regressions) versus where frozen-tokenizer band-separated refinement remains necessary (`OmniAudio-V7` `0–6 kHz` Mid/Side flow after unfrozen `DAC-44k` collapsed; opt-in `TemporalStaticLockRefinerV5.2` for static-camera shimmer suppression at `0.0 dB` 49-frame drift).
2. **Phase-Guarded Exact-Integer Cross-Hardware `rANS` (`PG01` Audio & `PGV5` / `OVY5` Video):** We introduce phase-guarded quantization trailers for floating-point neural entropy models without integerizing the entire network: `PG01` (`0 / 7,805` cross-hardware mismatches, `148.76 dB` ONNX-vs-PyTorch `PSNR`) atop `BiHierAudioPriorV7` (`23.18M`), and shipped `PGV5` (`OVY5` / `v5`, `64` log-spaced bins `[0.11, 16.0]`, `group_size = 512`, centered dyadic zig-zag phase step `7/2048`, 24-bit integer Gaussian weights, FP32-pinned causal loop) recovering `-25.09%` to `-30.61%` P-chunk video bytes at `0.0` pixel difference and `0` MPS↔CPU/NumPy/JS mismatches.
3. **Full-Resolution, Single-Machine, and Full-Rigor External Baseline Audits:** We replace downscaled/warped and cross-machine comparisons with native full-resolution `Kodak24`/`CLIC2021` image benchmarks (`MS-ILLM`, `mbt2018_mean`, `VVC` Intra, extended `AVIF`/`JXL`/`WebP`), single-machine macOS `N = 30` 48 kHz stereo audio benchmarks (`EnCodec 48k`, `Mimi`, `NDAC-75`, `FlowDec-75m`, `Raw DAC-44k`, `Opus`, `HE-AAC v2`, `xHE-AAC`), and full-rigor exact-BT.709 96-frame 1080p video benchmarks (`VVC --preset medium` LD/RA, `DCVC-RT`, Clean `Stock DCVC-UF + Native-Intra`, `SVT-AV1 LD/RA`, `x265 medium`)—quantifying both methodological sensitivities (e.g., `384×384` `TOPIQ` warp inversion) and genuine codec weaknesses.
4. **Full-Stack Cross-Platform Delivery & Negative-Result Audit:** We ship the native Tauri v2 `OmniPlayer` desktop application (macOS `.dmg`, Windows `.exe`/`.msi`, `.omni` OS file association, local offline photo encoding, multi-file batch encode/decode), zero-PyTorch `decode_standalone.py`, WebGPU/WASM `v4`/`v5` browser decoding, and a chronological audit of ~25 negative results (§6).

---

## 2. Background and Related Work

### 2.1 Classical Standards and Neural Media Compression

Classical image, audio, and video standards—`JPEG`, `WebP`, `AVIF`, `JPEG XL`, `Opus` [35], `HE-AAC v2`, `xHE-AAC` (ISO/IEC 23003-3 `USAC`), `HEVC/x265`, `AV1/SVT-AV1`, and Versatile Video Coding (`VVC` / H.266) [34] implemented via Fraunhofer `VVenC` [40]—rely on hand-engineered transforms (DCT/MDCT), spatial/temporal motion prediction, and context-adaptive entropy coding.

In **learned image compression**, variational hyperpriors [1] and joint autoregressive/hierarchical context models (`mbt2018_mean` [2], distributed via `CompressAI` [39]) established strong distortion coding, followed by generative statistical-fidelity codecs such as Meta's `MS-ILLM` [21] and practical integerized single-thread architectures such as Microsoft Research Asia's `PULSE` [12], which combines the `SOAP` second-order optimizer [24], integer-linear CDF prediction (`MPRI v2`), and a 64-bank `MetaPrior`. In **neural audio coding**, `EnCodec` [5] paired residual vector quantization (`RVQ`) with a Transformer language model (`facebook/encodec_48khz` for 48 kHz stereo), Descript Audio Codec (`DAC`) [6] improved full-band RVQ reconstruction, Kyutai's `Mimi` (`Moshi`) [19] and `MOSS-Audio-Tokenizer` [20] explored low-frame-rate semantic-acoustic tokenization, `VRVQ` [15] introduced frame-adaptive variable-bitrate RVQ via straight-through estimation (`STE`) atop `DAC`, and Meta's `FlowDec` [18] (`ICLR 2025`) combined `NDAC-75` with conditional flow-matching post-filtering for 48 kHz general audio. In **neural video coding**, Microsoft's conditional coding lineage progressed from `DCVC-FM` [16] (feature modulation and refresh) and `DCVC-RT` [17] (`CVPR 2025`, real-time model integerization) to `DCVC-UF` [13] (`CVPR 2026`, 8-frame joint chunk coding). Across learned codecs, cross-platform entropy coding relies on range Asymmetric Numeral Systems (`rANS`) [23], implemented in libraries such as `constriction` [22] and evaluated via Bjøntegaard Delta Rate (`BD-Rate`) [33] using Pareto-monotone Piecewise Cubic Hermite Interpolating Polynomial (`PCHIP`) integration.

### 2.2 The Rate–Distortion–Perception (RDP) Trade-off

Blau and Michaeli [3, 4] proved that minimizing pixel-wise distortion $\mathbb{E}[\|X - \hat{X}\|^2]$ (high `PSNR`) forces low-bitrate reconstructions toward the conditional mean $\mathbb{E}[X \mid Z]$, inducing blur. Minimizing perceptual divergence $d(p_X, p_{\hat{X}})$ via adversarial or flow-based decoders recovers sharp posterior textures at the cost of lower pixel-wise `PSNR` and small micro-texture shifts under instant pixel overlays. Our native full-resolution image benchmarks (§5.1) directly map this frontier across generative neural (`OmniImage-V5.5`, `Stock PULSE-L`, `MS-ILLM`), MSE-optimized neural (`CompressAI mbt2018_mean`, `OmniImage-V4`), and classical (`VVC` Intra, `AVIF`, `JPEG XL`, `WebP`) codecs.

### 2.3 Perceptual Metrics, Native Resolution, and Non-Circularity

Optimizing a neural codec on a perceptual proxy such as `LPIPS` [26] or `DISTS` [27] and reporting only that metric risks proxy gaming; equally critical, evaluating perceptual judges on resized or aspect-warped images can invert codec rankings (§5.1). Our training losses combine differentiable `ColorVideoVDP` [9], `DeepGaze III` human fixation maps [8], dense `DINOv2-S/14` patch features [25], `LPIPS`, `DISTS`, and `SSIM` [28], while keeping `TOPIQ-FR-PIPAL` [10] (trained on `PIPAL`'s 1.13M human pairwise ratings [29]), `Meta Audiobox Aesthetics` [11], `CLAP-FAD` [30, 31], and `SI-SDR` [32] strictly outside training gradients. Where `TOPIQ-FR-PIPAL` was monitored during `OmniVideo-V5.4` checkpoint selection on `UVG` [36], we disclose that explicitly and evaluate strictly unmonitored `MCL-JCV` [37] alongside `UVG` (§5.3).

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
        VRANS["PGV5 (OVY5/v5) Quantized-Scale\nGaussian constriction Rust rANS"]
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
targets the error subspace at zero extra bitstream bits while keeping $\mathcal{P}_{\text{keep}}$ untouched. Across our three modalities, an empirical boundary emerges:
- **Frozen-backbone band-separated refinement wins** in audio (`OmniAudio-V7`), where unfreezing `DAC-44k`'s continuous encoder under variable-depth `RVQ` straight-through estimation caused discrete codebook collapse (§6.2).
- **End-to-end unfrozen fine-tuning wins (`refiner=None`)** in images (`OmniImage-V5.5`) and general video (`OmniVideo-V5.4`), where continuous latent quantization and multi-chunk unrolling allow direct joint optimization of rate and perception—surpassing frozen post-refiners at zero extra decode cost. In video, non-recursive `TemporalStaticLockRefinerV5.2` remains strictly an opt-in static-scene filter (`refiner=None` default, §5.3).

---

### 3.2 Modality I: `OmniImage-V5.5` (End-to-End Unfrozen `PULSE-L`, `1024px+` + 16-Iter `MetaPrior`, `refiner=None`)

```mermaid
flowchart LR
    RGB["Input Image\n(EXIF 1-8 Upright + P3 ICC + Upright HDR GainMap)"] --> QP["Viewing-Acuity QP Map\n_quality_to_pulse_qp(q, W, H)"]
    QP --> ENCV55["Unfrozen 18.55M Microsoft PULSE-L\n(SOAP E2E + 1024px+ DISTS/LPIPS Polish)"]
    ENCV55 --> MLCPP["PULSE C++ MLCodec_extensions_cpp\n16-Iter 64-Bank MetaPrior Integer-CDF rANS"]
    MLCPP --> DECV55["Unfrozen PULSE-L Generative Decoder\n(refiner=None default; ~15-25 ms GPU)"]
    DECV55 --> OUT["RGB Output + Bit-Exact ICC/Alpha/HDR GainMap\n(14/14 Native Full-Res BD-Rate vs Stock PULSE-L)"]
```

#### Production Runtime (`omnicodec/codecs/image_photo.py`, `omnicodec/neural/image_v5_pulse_roi.py`)
Production `OmniImage-V5.5` runs end-to-end unfrozen fine-tuned Microsoft Research Asia `PULSE-L` (`18.55M` trainable parameters: `12.13M` encoder + `2.71M` entropy model + `3.70M` decoder; `19.29M` total state-dict tensors including `0.79M` buffers) with **`refiner=None`** and zero runtime Vision-Language Model (`VLM`) or face/OCR detector overhead. Bitstreams are entropy-coded by Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` integer-CDF `rANS` coder (and bit-exact pure-JS `web_player/pulse_rans.js`) driven by a 16-iteration 64-bank integer-linear `MetaPrior` calibrated on `3,500` high-resolution images. Resolution-aware viewing-acuity mapping (`_quality_to_pulse_qp(q, W, H)`) maps quality `1..100` across `PULSE-L` `qp ∈ {0..7}` (`+2` `qp` below `0.6 MP`, `+1` below `2.5 MP`, preserving raw manual `qp = 0/1` at `q = 1..12`) so `<1 MP` images are not under-allocated to `2–4 KB`.

During offline training (`training/train_pulse_e2e_human.py`), all `18.55M` trainable parameters are first optimized for `8,000` steps on `9,966` native `>=768px` open-world images (`OmniImage-V5.4`) using `SOAP` [24] (`weight_decay = 0.0`) with zoomed `ColorVideoVDP` (`ppd = 24`), `DeepGaze III` fixation maps, `518px` dense `DINOv2-S/14` worst-patch surprise, peak-sampled `128×128` local `LPIPS` crops (`lpips_floor = 2.0`), unscaled `PULSE DinoDiscriminator` (`gan = 0.015`), RGB cross-channel color/contrast lock, and advantage-weighted crop sampling. Subsequent native `1024px+` `DISTS`/`LPIPS` polishing (`1,600` steps + weight-space model soup, `training/train_image_v55_sweep.py`) followed by 16-iteration 64-bank `MetaPrior` calibration (`3,500` images) yields `OmniImage-V5.5`, eliminating `V5.4`'s residual `LPIPS` and `DISTS` shifts (§5.1). Earlier frozen-backbone `OmniImageRefinerV5` (`1.55M`) and non-generative `OmniImage-V4` (`42.18M`) remain documented strictly as ablations (§5.1, §6.1).

---

### 3.3 Modality II: `OmniAudio-V7` (Adaptive M/S 8-Pass Prior + `PG01` Exact-Integer `rANS` + Band-Limited Rectified Flow)

```mermaid
flowchart TD
    IN["48 kHz Stereo Input (L, R)"] --> RS1["Polyphase Resample -> 44.1 kHz\nMid = (L+R)/2, Side = (L-R)/2"]
    RS1 --> DAC["Frozen Descript DAC-44k Encoder\n+ Adaptive Bark-JND Depth (n_M, n_S in 0..9)"]
    DAC --> PRIOR["BiHierAudioPriorV7 (23.18M)\n8-Pass Parallel Bidirectional-Hierarchical Transformer"]
    PRIOR --> RANS["constriction Rust rANS (PG01 Exact-Integer PMFs)\n(3.65-8.89 kbps Heuristic · 2.96-10.79 kbps CBR)"]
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
Raw 44.1 kHz stereo Descript Audio Codec (`DAC-44k`, MIT license; polyphase-resampled to/from 48 kHz via `scipy.signal.resample_poly`) encodes Left and Right channels independently at 9 `RVQ` codebooks per channel (`86.13 Hz × 18 × 10 bits ≈ 15.54–15.75 kbps`). We transform stereo into Mid/Side components $M = \frac{1}{2}(L + R)$ and $S = \frac{1}{2}(L - R)$ and allocate per-frame `RVQ` depths $(n_M(t), n_S(t)) \in \{0,\dots,9\}^2$ via per-frame energy and `4–16 kHz` Bark spectral-flatness psychoacoustic masking (`omnicodec/neural/audio_v7_codec.py`, shipping Heuristic VBR default). Mono speech assigns $n_S(t) = 0$, whereas wide stereo music allocates higher Side depth.

To losslessly compress discrete tokens $c_{t,q} \in \{0,\dots,1023\}$ across $Q = 18$ codebooks (`0..8` Mid, `9..17` Side) without cross-hardware drift, `BiHierAudioPriorV7` (6-layer, $d = 384$, 6-head bidirectional ConvNeXt + self-attention Transformer, `23.18M` parameters, `omnicodec/neural/audio_v7_prior.py`) models an 8-pass parallel bidirectional-hierarchical factorization over 256-frame (`~2.97 s`) chunks:
$$P(C) = \prod_{k=0}^{7} P_\phi\!\left(C^{(k)} \;\middle|\; C^{(<k)}\right)$$
where Pass 0 predicts even frames of Mid $Q_0$; Pass 1 predicts odd frames of Mid $Q_0$ given even $Q_0$; Passes 2–4 predict Mid $Q_{1..2}$, $Q_{3..5}$, and $Q_{6..8}$; and Passes 5–7 predict Side $Q_{0..1}$, $Q_{2..4}$, and $Q_{5..8}$ conditioned on all Mid and lower Side codebooks.

To avoid integerizing the float32 Transformer while preventing floating-point softmax rounding flips across accelerators, each pass writes a **`PG01` Phase-Guarded Exact-Integer PMF trailer** (`PG_SCALE = 256`, `PG_GROUP = 4`, guard margins `1.5e-4` relative / `5e-5` absolute on $u = 256 p$). The encoder selects an 8-bit group phase offset $\phi \in \{0,\dots,255\}/256$ shifting probability masses away from half-integer boundaries before mapping quantized counts to exact integer weights $\le 2^{20} \ll 2^{53}$ for `constriction` Rust `rANS` [22]. Within FP32 tolerances (`canonical_cpu=True` in Python; WASM FP32 `forceWasm=true` in browser), `PG01` achieves `0 / 7,805` cross-hardware mismatches across MPS, CPU, perturbed logits (`±5e-5`), and ONNX CPU (`148.76 dB` ONNX-vs-PyTorch `PSNR`).

Alongside the shipping Heuristic VBR default, we release `OmniAudioV7VBRRouter` (`422,850` parameters, `1.71 MB` checkpoint, `training/train_audio_v7_vbr.py`) trained with a `VRVQ`-style [15] deterministic temperature-annealed sigmoid straight-through estimator (`STE`) without Gumbel noise (§5.2).

#### `OmniStereoFlowV7` (`8.00M`) with Cosine Crossover & Per-Channel M/S Gate
Decoded `DAC-44k` audio (upsampled to 48 kHz) is mapped to a 4-channel power-law compressed complex Mid/Side Short-Time Fourier Transform (`STFT`, `N_FFT = 2048`, `hop = 512`, exponent `0.35`): $y_{\text{dac}} \in \mathbb{R}^{4 \times 1025 \times T}$. An `8.00M`-parameter 2D Time-Frequency ConvNeXt U-Net with bottleneck frequency attention predicts the rectified-flow velocity [7] $v_\theta(x_t, y_{\text{dac}}, t)$. During 2-step deterministic Euler refinement ($\Delta t = \alpha / 2$, $\alpha = 0.35$), updates are masked by a `5.5 → 6.5 kHz` cosine frequency taper $w(f)$ (preserving `6.5–24 kHz` DAC studio air untouched) and independent Mid/Side energy gates $g_M(t), g_S(t)$ ($\tau_M = 30\text{ dB}$, $\tau_S = 36\text{ dB}$) so silent gaps and pure mono Side channels receive zero velocity injection.

---

### 3.4 Modality III: `OmniVideo-V5.4` (3-Chunk `25f` Unfrozen `DCVC-UF HT-L`, `refiner=None` Default) & Shipped `PGV5` (`OVY5` / `v5`) Gaussian `rANS`

Production video coding (`omnicodec/codecs/video.py`, `omnicodec/neural/video_dcvc_uf.py`, `omnicodec/neural/video_rans.py`) builds on Microsoft Research Asia's `DCVC-UF HT-L` [13] (`120.54M` parameters, 8-frame joint chunks), paired with `OmniImage-V5.5` keyframes and `OmniAudio-V7` 48 kHz stereo soundtracks. All `120.54M` parameters—including the `18.96M` cross-chunk `feature_adaptor_m` module—are co-adapted from Stock `DCVC-UF HT-L` via **3-chunk (`25`-frame) unrolled end-to-end training** (`Chunk 0 → feature_adaptor_m → Chunk 1 → feature_adaptor_m → Chunk 2`, `training/train_video_v54_3chunk.py`: `1,600` steps, `batch_size = 4`, `crop = 256`, `lr = 3.5e-5`, `weight_decay = 0.0`, `rate_mult = 1.02`, `mse_w = 0.92`, `lpips_w = 0.08`, `gan_w = 0.0` on `2,032` native `>=288px` 25-frame open-world clips, balancing 30 fps `ColorVideoVDP`, zoomed `Paused-JOD` `ppd = 24`, `MSE`, Charbonnier loss, `336px DINOv2`, and anti-boil/flicker temporal consistency).

#### `PGV5` (`OVY5` / `v5`) Zero-Drift Quantized Per-Element Gaussian `rANS`
Earlier `v4` video streams (`encode_zd_video_y_v4` in `omnicodec/neural/video_rans.py`) replaced `DCVC-UF`'s per-element predicted Gaussian standard deviations `scales_k` with a chunk-wide sparse 4×4 block-skip empirical histogram to guarantee BF16/FP16 determinism. While `v4` achieved zero drift, our full-rigor audit (§5.3) showed that discarding per-element `scales_k` cost `21%–30%` bitrate, causing `OmniVideo-V5.4 (v4)` to lose 6/6 to Clean `Stock DCVC-UF + Native-Intra` and 5/6 to `VVC --preset medium LD` and `DCVC-RT`.

To recover per-element Gaussian `scales_k` efficiency with strict cross-hardware determinism across Python, NumPy, and browser WebGPU/WASM, we designed and shipped **`PGV5` (`OVY5` / `v5`)** across `omnicodec/neural/video_rans.py`, `omnicodec/neural/video_dcvc_uf.py`, `adapters/native_player/audio_video_numpy.py`, `adapters/native_player/decode_standalone.py`, `web_player/constriction_rans.js`, and `web_player/omni_decoder.js` (keeping 100% backwards-compatible `v4` decoding). We distinguish cleanly between our audit prototype and the shipping production codec:

1. **Full-Rigor Part C `PG01` Audit (`benchmarks/eval_video_fullrigor_baselines.py` / `video_fullrigor_vvc_medium_neural.json`):** Maps each causal-step element's `scales_k` to continuous log-bin coordinate $u \in [0, L-1]$ over $[0.11, 16.0]$ ($L = 64$, `group_size = 256`, `margin = 0.002`, unilateral phase offset $k / 256$). Across all `7×1080p` `UVG` sequences (`qp = 12..60`), ideal per-element quantized Gaussian `rANS` (`g128`) saves `20.91%` mean total bitrate (`24.43%` P-chunk, `<=0.07%` from Shannon entropy), and `pg64_fp32` saves **`17.92%` net total UVG bitrate** (`16.28%–19.67%`, trailer `1.90%–5.83%`, `1,828 B` with `0` overrides on the `2,088,960`-element drift probe) with **`0 / 2,088,960` CPU↔CUDA FP32 mismatches** (`max|Δu_64| = 0.000118`, `p99.9 = 4.5e-5`) on identical `v4` decoded pixels. By contrast, running the causal prior in CUDA FP16 (`max|Δu_64| = 0.080039`, `3,828` mismatches) or BF16 (`max|Δu_64| = 1.052446`, `37,548` mismatches) violates guard margins—proving that IEEE-754 FP32 pinning of the causal entropy loop is mandatory.
2. **Shipped Production `PGV5` (`OVY5` / `v5`, commit `b34c0a0`):** Refines `PG01` for production bitstreams and cross-platform decoders (`omnicodec/neural/video_rans.py`):
   - **64 Log-Spaced Scale Bins & Exact 24-Bit Integer Gaussian Weights:** `PGV5_NUM_BINS = 64` over `[0.11, 16.0]`, 255 symbols (`-127..+127`), and fixed 24-bit integer discrete Gaussian weights summing to $2^{24} - 255 = 16,776,961$ so `constriction` `Categorical` scale is identically `1.0` with zero-diff CDF tables across Python, NumPy, and JavaScript.
   - **Centered Dyadic Zig-Zag Phase Offsets & Larger Groups:** Uses `PGV5_GROUP_SIZE = 512`, `PGV5_MARGIN = 0.002` (`17×` observed FP32 drift), and a signed zig-zag phase LUT $\phi_k = s_k \cdot (7/2048)$ ($s_k \in \{0, +1, -1, +2, -2, \dots\}$, $|\phi_k| \le 0.4375$), avoiding boundary jumps at $u = 0$ and shrinking the Zstd phase trailer to **`1,413 B`** at 1080p (with exact delta-coded `ov_idx` / `ov_bins` fallback overrides if any group cannot clear the margin, plus a 26-byte all-zero fast path `OVY5`).
   - **FP32-Pinned Causal Loop & Unquantized Keyframe-to-Memory Invariant (`omnicodec/neural/video_dcvc_uf.py`, `omnicodec/codecs/video.py`, `adapters/native_player/decode_standalone.py`, `web_player/omni_decoder.js`):** Pins the temporal-memory adaptors, 4-step causal entropy prior, and decoder strictly to IEEE-754 FP32 (`max|Δu| = 0.000108` MPS↔CPU vs. `0.046` in FP16), and passes unquantized IEEE-754 FP32 `rgb01` directly from `PULSE-L` (`image_pulse_decoder`, pinned to FP32/CPU/WASM for `OVY5`) into `set_keyframe_rgb` / `video_dcvc_uf_mem_init`. End-to-end cross-runtime testing revealed that even though PyTorch and ORT `PULSE-L` FP32 outputs match to `4.77e-7`, rounding keyframes to `uint8` before temporal memory amplifies half-integer pixel flips by `8,225×` (`±1/255`) into `|Δu| = 0.0371` (`18.5×` above `PGV5_MARGIN`), desynchronizing `rANS` by Chunk 1; removing the pre-memory `uint8` round-trip reduces `scales_0` drift `167×` to `2.22e-4` (`9×` below margin). Across real `OmniVideo-V5.4` clips (`02_nature_action.mp4`, `320×192`, `QP = 24/36/48`), `OVY5` saves **`-25.09%` to `-30.61%` P-chunk bytes** at **`0.0` pixel difference** vs. `v4`, runs in **`43.1 ms` encode / `100.0 ms` decode** at `1080p` (`2,088,960` elements/chunk), and achieves end-to-end **`max_abs = 1/255` (`PSNR = 94.48–96.56 dB`)** with **`0` `rANS` mismatches** over 33 frames (4 consecutive `OVY5` chunks) across PyTorch MPS, zero-PyTorch Standalone ORT FP32 (`decode_standalone.py`), and Node.js/Browser ORT Web WASM (`web_player/omni_decoder.js`, verified in `tests/test_video_dcvc_uf.py`).

**Production Default (`refiner=None`) & Opt-In `TemporalStaticLockRefinerV5.2` (`2.80M`):** All `OmniVideo-V5.4` benchmarks in §5.3 use **`refiner=None`**. Because our `UVG`/`MCL-JCV` ablation (§5.3) showed that attaching `TemporalStaticLockRefinerV5.2` (`2.80M`, non-recursive U-Net + cumulative-drift-bounded static lock $\alpha_t \le 0.65$, $\tau = 0.010$, eliminating the `-1.7 dB` 49-frame IIR drift of the earlier recursive `V5` refiner) improves `LPIPS` while regressing 5/6 standardized BD-Rate metrics, `TemporalStaticLockRefinerV5.2` is **disabled by default (`refiner=None`)** and exposed strictly as an opt-in static-scene post-filter.

```mermaid
flowchart LR
    subgraph Bad["Recursive V5 Refiner: IIR Loop (-1.7 dB Drift @ 49f)"]
        D1["x_dec[t]"] --> U1["ConvNeXt U-Net"]
        P1["x_prev_enh[t-1]"] -->|"Feedback into stem"| U1
        U1 --> S1["spatial_enh[t]"]
        S1 --> G1["Step-Only Lock\n|x_dec[t] - x_dec[t-1]|"]
        P1 --> G1
        G1 -->|"Error compounds over 49f"| P1
    end

    subgraph Good["Non-Recursive V5.2 Refiner: Bounded Lock (0.0 dB Drift, Opt-In)"]
        D2["x_dec[t]"] --> U2["Non-Recursive U-Net\n(Identical Dist @ f1..f1M)"]
        DP2["x_dec[t-1]"] -->|"Raw decoded only"| U2
        U2 --> S2["spatial_enh[t]"]
        S2 --> G2["Cumulative-Bounded Lock\nmax(|x_dec_dt|, |enh_t - prev_out|)\ncap <= 0.65, tau = 0.010"]
        PO2["prev_out[t-1]"] --> G2
        G2 --> OUT2["Bounded-Drift Frame[t]"]
    end
```

---

## 4. Verification Protocol, Cross-Platform Runtimes & Native Desktop `OmniPlayer`

### 4.1 Three-Method Verification Protocol & Mid-Training QC Gates

```mermaid
flowchart TD
    TR["Mid-Training Checkpoint\n(DeepGaze III + ColorVideoVDP + LPIPS + STFT)"] --> M1["Method 1: Held-Out Gradient Separation\n(Audio: Audiobox PQ, CLAP-FAD · Image/Video: TOPIQ-FR-PIPAL)"]
    M1 --> M2["Method 2: Full-Res / Single-Machine / Full-Rigor Benchmarks\n336 Forensic Criteria + Native-Res Image + Single-Mac Audio + BT.709 96f Video"]
    M2 --> M3["Method 3: Pilot Human Blind Eval (/eval)\n5.0 s Reset Pause · Two-Sided Binomial p-Value\n+ Live Public MUSHRA (/mushra)"]
    M3 --> DEC{"Improves Without\nDefects?"}
    DEC -->|"Yes"| PROMO["Promote Checkpoint -> Weights & Runtimes"]
    DEC -->|"No"| CUT["Revert / Diagnose Root Cause\n(e.g., Cut SpatialROI, Disable Video Refiner Default)"]
    CUT --> TR
```

Candidate checkpoints pass three verification gates (with full methodological caveats documented in §5.1–§5.3):

| Gate | Name | Design & Invariant | Evaluation Judges / Criteria |
| :--- | :--- | :--- | :--- |
| **Method 1** | **Train-vs-Eval Gradient Separation** | Never backpropagate through evaluation judges (`TOPIQ-FR-PIPAL`, `Meta Audiobox Aesthetics`, `CLAP-FAD`). *(Disclosure: `train_video_v54_3chunk.py` monitored `UVG` including `TOPIQ-FR-PIPAL` for checkpoint selection; `MCL-JCV` remained strictly unseen and exposed overfitting in §5.3.)* | **Audio:** `Meta Audiobox Aesthetics` (PQ/PC/CE/CU), `CLAP-FAD`<br>**Images & Video:** `TOPIQ-FR-PIPAL` (native full resolution, 1.13M human ratings) |
| **Method 2** | **Controlled ON-vs-OFF Ablations & Full-Rigor RD** | Toggle each component ON vs. OFF across **336 forensic criteria** (`116` audio, `110` image, `110` video; `benchmarks/forensic100/`, `benchmarks/forensic_qc_all_modalities.py`) plus native full-res image (`Kodak24`, `CLIC2021_valid`), single-machine macOS audio (`N = 30` Set B), and exact-BT.709 96f 1080p video (`UVG`, `MCL-JCV`) with Pareto-monotone PCHIP `BD-Rate` (`overlap_frac >= 0.05`). | Bitrate (`kbps`/`bpp`), `PSNR`, `SSIM`, `LPIPS`, `DISTS`, native `TOPIQ-FR-PIPAL`, `ColorVideoVDP` (`ppd=60/24`, 96f 30 fps), `Audiobox PQ`, `CLAP-FAD`, `MR-STFT`, `SI-SDR`, `M/S Side` |
| **Method 3** | **Pilot Human Blind Probes & Live MUSHRA** | Public self-test harness (`/eval`) with hidden labels until completion, `5.0 s` reset pauses, and two-sided exact binomial $p$-values (`N = 1` author pilot on pre-`V5.5`/`V5.4` models, §5.4), plus a live multi-listener ITU-R BS.1534 [38] `MUSHRA` audio study (`/mushra`, `N >= 15` target). | Two-sided exact binomial $p$-value (Single-Stimulus Turing & Forced-Choice `2AFC` / `ABX`) |

### 4.2 Cross-Platform Runtimes: Desktop `OmniPlayer`, Zero-PyTorch CLI & WebGPU/WASM

Beyond Python/PyTorch training and CLI workflows (`omni compress` / `decompress` / `inspect` / `serve`), OmniCodec ships three zero-PyTorch deployment surfaces backed by one unified `.omni` binary container (`omnicodec/container.py`, `msgpack` + `zstd` + IEEE `CRC32`; IANA submission `application/vnd.omnicodec.omni`, `IANA #1499931`, [`docs/OMNI_FORMAT_SPEC.md`](../docs/OMNI_FORMAT_SPEC.md)):

1. **Native Cross-Platform `OmniPlayer` Desktop App (`apps/omni_player/`, Tauri v2):** Lightweight desktop application packaged for **macOS (`.dmg`, minimum macOS 12)** and **Windows (NSIS `.exe` + `.msi`)** with native **`.omni` OS file association** (`org.omnicodec.omni` UTI on macOS Finder and Windows Explorer double-click launch). Bundles the verified `web_player/` zero-drift `rANS` coders (`pulse_rans.js`, `constriction_rans.js`, `omni_decoder.js`) and local `onnxruntime-web` (WebGPU + WASM SIMD) for **100% offline local decoding** across Images, 48 kHz Stereo Audio, and Video (+ soundtrack), **local offline photo encoding** (`25.72 MB` FP16 ONNX `PULSE-L` encoder + pure-JS `PulseRansEncoder`), and **multi-file batch encode/decode** workflows with cached ONNX weights (`~/Library/Caches/org.omnicodec.player/exported_decoders` on macOS, `%LOCALAPPDATA%\org.omnicodec.player\exported_decoders` on Windows, or user-selected `OMNI_MODELS_DIR`).
2. **Zero-PyTorch Standalone CLI (`adapters/native_player/decode_standalone.py`, `adapters/native_player/omni-play`):** Decodes production `.omni` Images (`OI5P`), 48 kHz Stereo Audio (`OAV7`, including `0–6 kHz` flow), and Video (`omni_video_dcvc_uf`, both `v4` and `v5` `OVY5` `PGV5` bitstreams via `VideoV5YDecoderNumpy` in `adapters/native_player/audio_video_numpy.py`) using only `onnxruntime`, `numpy`, `constriction`, `msgpack`, `zstandard`, and `Pillow` with zero `torch` dependency.
3. **Browser WebGPU/WASM Studio (`/studio`) & Offline Player (`/player`):** Supports 100% client-side WebGPU `PULSE-L` photo encoding (`25.72 MB` FP16 ONNX) with automatic wide-gamut `ICC`/HDR/alpha guard, and 3-modality offline `.omni` WebGPU/WASM decoding covering both `v4` and `v5` (`OVY5`) video streams (`web_player/constriction_rans.js`, `web_player/omni_decoder.js`). Full runtime sizes, execution-provider parity disclosures, and the reproducible artifact manifest appear in §7.

---

## 5. Experimental Results

All primary numbers below are extracted directly from the four authoritative JSON logs in `benchmarks/results_standard_2026/`:
- **Images (§5.1):** `image_fullres_neural_baselines.json` (single-machine macOS MPS, 100% native full resolution).
- **Audio (§5.2):** `audio_neural_baselines.json` + `audio_xhe_aac_mac.json` (single-machine macOS MPS, `ref_audiobox_pq = 6.2699`, `N = 30` Set B).
- **Video (§5.3):** `video_fullrigor_vvc_medium_neural.json` (exact ITU-R BT.709, full 96-frame `ColorVideoVDP`, native 1080p `TOPIQ`/`SSIM`/`LPIPS`, consistent 5-point curves across 12 codecs) + `PGV5` (`OVY5` / `v5`) production verification (`omnicodec/neural/video_rans.py`, `tests/test_video_dcvc_uf.py`).

Across all BD-Rate tables, **negative values (`↓`) indicate bitrate savings** by the test codec relative to the anchor, computed via Pareto-monotone PCHIP integration with an explicit minimum overlap guard (`overlap_frac >= 0.05`). Overlap fractions (`ov`) are reported inline; marginal `5%–10%` overlaps are flagged with **`*`**, and non-overlapping dominance (`ov < 0.05` where the test codec's lowest-bitrate operating point already surpasses the anchor's highest-bitrate operating point) is marked **`†`**.

---

### 5.1 Images: Native Full-Resolution Benchmark (`Table 5.1`) & Ablation Progression

#### Primary Evaluation (`benchmarks/results_standard_2026/image_fullres_neural_baselines.json`, `benchmarks/eval_neural_baselines_img_audio.py`)
Evaluated on a single machine (`macOS-27.2.1-arm64`, MPS) at **100% native full resolution** across all 7 metrics—`PSNR`, `SSIM`, `LPIPS` (AlexNet), `DISTS`, native `TOPIQ-FR-PIPAL` (`CFANet ResNet50` with `test_img_size = None`, zero `384×384` bilinear warping), and `ColorVideoVDP` (`ppd = 60` standard and `ppd = 24` zoomed; zero `max_side = 1024` downscaling)—on `Kodak24` (`N = 24`, native `768×512`) and `CLIC2021_valid` (`N = 41`, native up to `2048×1370`). We compare `OmniImage-V5.5` (`qp = 0..7`, `refiner=None`) against `Stock PULSE-L` (`qp = 0..7`), Meta `MS-ILLM` [21] (`q = 1..6`, ICML 2023), `CompressAI mbt2018_mean` [2, 39] (`q = 1..6`), Fraunhofer `VVC (H.266)` Intra (`vvencapp 1.14.0 --preset medium`, 10-bit `yuv420_10`, `qpa = 1`; `0.15–0.99 bpp` on Kodak, `0.15–0.50 bpp` on CLIC), extended `AVIF` (`libaom 3.8.2 -s 6`, `0.10–1.00 bpp`), extended `JPEG XL` (`cjxl -e 7`, `0.12–1.00 bpp`), and extended `WebP` (`method = 6`, `0.14–1.00 bpp`).

##### Table 5.1: Native Full-Resolution Image BD-Rate (`OmniImage-V5.5` vs. 7 Neural & Classical Anchors, ↓ = Better)

| Anchor (`OmniImage-V5.5` vs. Anchor; `bpp` range) | Dataset | `PSNR` (`ov`) ↓ | `SSIM` (`ov`) ↓ | `LPIPS` (`ov`) ↓ | `DISTS` (`ov`) ↓ | `TOPIQ-FR` (`ov`) ↓ | `CVVDP ppd=60` (`ov`) ↓ | `CVVDP ppd=24` (`ov`) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock `PULSE-L`** (`0.20–0.82`) *(7/7 wins)* | `Kodak24` | **`-2.96%`** (`0.89`) | **`-0.82%`** (`0.82`) | **`-0.86%`** (`0.74`) | **`-4.39%`** (`0.62`) | **`-14.40%`** (`0.58`) | **`-6.42%`** (`0.72`) | **`-3.91%`** (`0.81`) |
| **Meta `MS-ILLM`** (`0.04–0.71`) *(5/7; loses LPIPS, CVVDP60)* | `Kodak24` | **`-13.97%`** (`0.46`) | **`-9.48%`** (`0.33`) | `+2.30%` (`0.24`) | **`-48.48%*`** (`0.09`) | **`-19.79%`** (`0.14`) | `+9.36%` (`0.33`) | **`-3.32%`** (`0.42`) |
| **`mbt2018_mean`** (`0.12–0.91`) *(4/7; loses PSNR/SSIM/CV60)* | `Kodak24` | `+23.04%` (`0.74`) | `+8.16%` (`0.66`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`-36.67%`** (`0.21`) | `+2.09%` (`0.56`) | **`-6.50%`** (`0.61`) |
| **`VVC` Intra** (`0.15–0.99`) *(3/7; loses PSNR/SSIM/CV60/24)* | `Kodak24` | `+47.80%` (`0.82`) | `+20.27%` (`0.82`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`-14.74%`** (`0.38`) | `+20.70%` (`0.76`) | `+15.88%` (`0.79`) |
| **Extended `AVIF`** (`0.10–1.00`) *(4/7; loses PSNR/CV60/24)* | `Kodak24` | `+5.96%` (`0.73`) | **`-0.05%`** (`0.57`) | **`†`** (`0.03`) | **`†`** (`0.00`) | **`-37.82%`** (`0.20`) | `+11.22%` (`0.51`) | `+2.46%` (`0.59`) |
| **Extended `JPEG XL`** (`0.15–1.00`) *(7/7 wins)* | `Kodak24` | **`-22.88%`** (`0.62`) | **`-27.85%`** (`0.48`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`-54.94%`** (`0.13`) | **`-17.09%`** (`0.43`) | **`-20.84%`** (`0.51`) |
| **Extended `WebP`** (`0.16–1.00`) *(7/7 wins)* | `Kodak24` | **`-10.56%`** (`0.73`) | **`-21.47%`** (`0.56`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`-51.19%`** (`0.16`) | **`-14.94%`** (`0.49`) | **`-20.65%`** (`0.55`) |
| **Stock `PULSE-L`** (`0.16–0.68`) *(7/7 wins)* | `CLIC2021` | **`-6.35%`** (`0.84`) | **`-4.62%`** (`0.78`) | **`-1.17%`** (`0.72`) | **`-2.45%`** (`0.62`) | **`-15.83%`** (`0.55`) | **`-10.24%`** (`0.64`) | **`-6.67%`** (`0.77`) |
| **Meta `MS-ILLM`** (`0.04–0.56`) *(5/7; loses LPIPS, CVVDP60)* | `CLIC2021` | **`-13.12%`** (`0.44`) | **`-10.79%`** (`0.32`) | `+6.18%` (`0.26`) | **`-52.12%*`** (`0.07`) | **`-21.26%`** (`0.14`) | `+1.77%` (`0.27`) | **`-9.02%`** (`0.36`) |
| **`mbt2018_mean`** (`0.09–0.68`) *(5/7; loses PSNR/SSIM)* | `CLIC2021` | `+29.37%` (`0.73`) | `+21.30%` (`0.69`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`-48.52%`** (`0.15`) | **`-10.19%`** (`0.44`) | **`-13.04%`** (`0.54`) |
| **`VVC` Intra** (`0.15–0.50`) *(3/7; loses PSNR/SSIM/CV60/24)* | `CLIC2021` | `+47.78%` (`1.00`) | `+24.36%` (`1.00`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`-21.31%`** (`0.39`) | `+15.43%` (`0.91`) | `+19.69%` (`0.93`) |
| **Extended `AVIF`** (`0.11–1.00`) *(6/7; beats AVIF 4/5 ov.)* | `CLIC2021` | `+1.07%` (`0.69`) | **`-8.94%`** (`0.62`) | **`†`** (`0.03`) | **`†`** (`0.00`) | **`-39.97%`** (`0.22`) | **`-6.32%`** (`0.47`) | **`-6.66%`** (`0.60`) |
| **Extended `JPEG XL`** (`0.12–1.00`) *(7/7 wins)* | `CLIC2021` | **`-17.38%`** (`0.69`) | **`-27.89%`** (`0.56`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`-53.77%`** (`0.18`) | **`-20.54%`** (`0.43`) | **`-18.11%`** (`0.56`) |
| **Extended `WebP`** (`0.14–1.00`) *(7/7 wins)* | `CLIC2021` | **`-17.11%`** (`0.73`) | **`-29.98%`** (`0.59`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`-57.24%`** (`0.17`) | **`-28.73%`** (`0.44`) | **`-29.98%`** (`0.54`) |

*\*Marginal `5%–10%` overlap (`DISTS` vs. `MS-ILLM`: `ov = 0.0902` on `Kodak24`, `ov = 0.0677` on `CLIC2021_valid`); treat exact BD-Rate magnitudes with caution, though `V5.5` reaches lower `DISTS` (`0.0426 @ 0.264 bpp` Kodak, `0.0323 @ 0.212 bpp` CLIC) across the entire rate range (`MS-ILLM` best `DISTS` is `0.0335 @ 0.707 bpp` Kodak, `0.0268 @ 0.563 bpp` CLIC).*  
*`†`Non-overlapping dominance (`ov < 0.05`, micro-overlap rejected): `OmniImage-V5.5`'s lowest-bitrate point (`qp = 0`: `0.264 bpp` Kodak `LPIPS 0.0515 / DISTS 0.0426`; `0.212 bpp` CLIC `LPIPS 0.0462 / DISTS 0.0323`) already matches or beats the anchor's highest-bitrate point (`0.50–1.00 bpp`: e.g., `VVC` Intra `0.0512 / 0.0577 @ 0.995 bpp` Kodak and `0.1104 / 0.0961 @ 0.502 bpp` CLIC; `mbt2018_mean` `0.0788 / 0.0747 @ 0.914 bpp` Kodak and `0.1279 / 0.1045 @ 0.679 bpp` CLIC; `AVIF` `0.0419 / 0.0535 @ 1.001 bpp` Kodak and `0.0360 / 0.0448 @ 1.002 bpp` CLIC).*

**Key Findings & Native-Resolution Methodological Audit:**
1. **Effect of Removing `384×384` `TOPIQ` Warping and `max_side = 1024` Downscaling:** In our earlier evaluation harness (`benchmarks/human_judges_2026.py`, `image_v55_targeted.json`), `TOPIQ-FR-PIPAL` bilinearly warped inputs with $\max(H, W) > 512$ to `384×384`, and `SSIM`/`LPIPS` downscaled `CLIC2021_valid` to `max_side = 1024`. Removing `384×384` warping **flipped `OmniImage-V5.5` vs. `VVC` Intra on `TOPIQ-FR-PIPAL` from `+6.44%` (Kodak) / `+22.47%` (CLIC) losses under 384px warp to `-14.74%` / `-21.31%` wins at native full resolution**, because `384×384` downsampling erased high-frequency texture advantages while smoothing transform-block artifacts. Conversely, removing `max_side = 1024` downscaling on `CLIC2021_valid` **shrank `OmniImage-V5.5` vs. Stock `PULSE-L` `LPIPS` BD-Rate from `-7.54%` to `-1.17%`** (and shifted `Kodak24` `TOPIQ` vs. Stock from `-17.78%` to `-14.40%` while widening `CLIC2021` `TOPIQ` vs. Stock from `-10.97%` to `-15.83%`). All primary image claims therefore rely exclusively on `image_fullres_neural_baselines.json`.
2. **Explicit Losses & Rate–Distortion–Perception Boundaries:**
   - **vs. Meta `MS-ILLM` (ICML 2023):** `OmniImage-V5.5` wins `PSNR` (`-13.97% / -13.12%`), `SSIM` (`-9.48% / -10.79%`), `TOPIQ-FR-PIPAL` (`-19.79% / -21.26%`), `CVVDP ppd=24` (`-3.32% / -9.02%`), and marginal-overlap `DISTS` (`-48.48%* / -52.12%*`), while **`MS-ILLM` wins `LPIPS` (`+2.30%` Kodak, `+6.18%` CLIC) and standard `CVVDP ppd=60` (`+9.36%` Kodak, `+1.77%` CLIC)** and covers ultra-low bitrates down to `0.04 bpp` (whereas `V5.5` `qp = 0` starts at `0.21–0.26 bpp`).
   - **vs. Fraunhofer `VVC` Intra (`--preset medium`):** `V5.5` wins native `TOPIQ-FR-PIPAL` (`-14.74% / -21.31%`) and dominates `LPIPS`/`DISTS` non-overlappingly (`†`), while **`VVC` Intra strictly wins `PSNR` (`+47.80% / +47.78%`), `SSIM` (`+20.27% / +24.36%`), `CVVDP ppd=60` (`+20.70% / +15.43%`), and `CVVDP ppd=24` (`+15.88% / +19.69%`)**.
   - **vs. `CompressAI mbt2018_mean`:** `V5.5` wins `TOPIQ-FR-PIPAL` (`-36.67% / -48.52%`), `CVVDP ppd=24` (`-6.50% / -13.04%`), `CLIC2021` `CVVDP ppd=60` (`-10.19%`), and `LPIPS`/`DISTS` (`†`), while **`mbt2018_mean` wins `PSNR` (`+23.04% / +29.37%`), `SSIM` (`+8.16% / +21.30%`), and `Kodak24` `CVVDP ppd=60` (`+2.09%`)**.
   - **vs. Extended `AVIF` (`0.10–1.00 bpp`):** On `CLIC2021_valid`, `V5.5` beats `AVIF` on **4/5 overlapping metrics** (`SSIM -8.94%`, `TOPIQ -39.97%`, `CVVDP60 -6.32%`, `CVVDP24 -6.66%`; losing `PSNR +1.07%`) plus `LPIPS`/`DISTS` (`†`). On `Kodak24`, **`AVIF` wins `PSNR` (`+5.96%`), `CVVDP ppd=60` (`+11.22%`), and `CVVDP ppd=24` (`+2.46%`)** while `V5.5` ties `SSIM` (`-0.05%`) and wins `TOPIQ` (`-37.82%`) and `LPIPS`/`DISTS` (`†`).

#### Secondary Image Ablations: End-to-End Distillation (`Arms A–D`, `V5.3 → V5.4 → V5.5`) & Superseded Post-Refiner

To isolate why end-to-end unfrozen fine-tuning (`refiner=None`) superseded frozen post-refinement, we summarize our controlled training ablations (recorded on `Kodak24` and a 30-image mixed pool in prior sweeps; `image_v55_targeted.json` for `V5.4 → V5.5`):

1. **Frozen `PULSE-L` + `OmniImageRefinerV5` (`1.55M`, superseded):** On 30 unseen mixed images (`qp = 0`, `0.194 bpp`), unrestricted luminance refinement ($\alpha_y = 1.00$) degraded unseen `TOPIQ-FR-PIPAL` (`0.7073 → 0.6996`, `-0.0077`) and worsened banding (`14.14 → 14.23`), whereas locking smooth-masked luminance at $\alpha_y = 0.15$ improved all six metrics (`TOPIQ 0.7093`, `PSNR 29.16 → 29.31 dB`, `CIEDE2000 3.08 → 2.89`, luma bias `0.41 → 0.31`, banding `14.14 → 13.96`). Full end-to-end unfrozen `OmniImage-V5.5` achieved far larger gains at zero post-decode latency, superseding `OmniImageRefinerV5` (`refiner=None`).
2. **Controlled Teacher Arms `A–D` (`training/train_pulse_e2e_human.py`, `Kodak24`, pre-`MetaPrior` vs. Stock Gaussian CDF):** CV-only `MSE + LPIPS` with `AdamW` on mixed `512px` inputs (`Arm A`) degraded Stock (`TOPIQ +9.26%`, `LPIPS +9.34%`). Adding `ColorVideoVDP + DeepGaze III` (`Arm B`) saved `-4.13%` `TOPIQ` vs. `Arm A` (`CVVDP -7.24%` vs. Stock); adding dense `DINOv2` surprise + `DinoDiscriminator` (`Arm C`) cut `LPIPS` regression `3.7×` (`+10.84% → +2.96%`) and improved `TOPIQ` to `-4.95%` vs. `Arm A`; jointly upgrading to `SOAP` + `9,966` native `>=768px` HR images (`Arm D` / `V5.3`) beat Stock on all 4 metrics (`-12.10%` `CVVDP`, `-1.51%` `TOPIQ`, `-1.52%` `LPIPS`, `-1.68%` `PSNR`; post-`MetaPrior` `-12.88% / -2.04% / -2.15% / -1.93%`).
3. **Systemic Forensic Fixes (`V5.3 → V5.4 → V5.5`):** A 110-criterion forensic audit of `V5.3` uncovered low-`qp` perceptual/GAN gradient starvation (`6×–25×` weaker via $\lambda_{\min} = 0.12$), chroma desaturation (`-78%`), and H/V edge anisotropy (`+135%`). Fixing these (`weight_decay = 0.0`, `lpips_floor = 2.0`, unscaled `gan = 0.015`, `518px DINOv2`, peak-sampled `128px` ROI `LPIPS`, RGB color/contrast lock, and viewing-acuity `qp` scaling) produced `OmniImage-V5.4`, which reduced `V5.3`'s defects (`chroma_sat_bias` error `-46%`, `texture_entropy_delta` `2.2×` lower, `fft_anisotropy_hv_err` `-35%` at production acuity) while leaving slight `LPIPS` (`+1.0%`) and `DISTS` (`+3.2% / +10.1%`) regressions vs. Stock. Subsequent `1,600`-step `1024px+` `DISTS`/`LPIPS` polishing + model soup + 16-iter 64-bank `MetaPrior` (`V5.5`, `image_v55_targeted.json`) improved over `V5.4` by `-16.85%` `DISTS` and `-10.38%` `LPIPS` on `CLIC2021_valid` (`-9.62%` `DISTS` on `Kodak24`), achieving all 14/14 native full-resolution wins over Stock `PULSE-L` (Table 5.1). *(Note: `V5.4 → V5.5` jointly changed crop resolution, `DISTS` weight, model soup, and 16-iteration `MetaPrior`.)*
4. **Pixel-Faithful RDP Reference (`OmniImage-V4`, 30-image pool):** Non-generative fine-tuned `DCVC-UF-Intra` (`0.446 bpp`, `33.61 dB`, `TOPIQ 0.7663`) improved `-13.4%` rate and `+0.0112` `TOPIQ` over Stock `DCVC-UF-Intra` (`0.513 bpp`, `34.14 dB`, `0.7551`) and `+0.0319` `TOPIQ` over `PULSE-MSE` (`0.457 bpp`), illustrating the `~2×` rate cost of non-generative pixel fidelity vs. `OmniImage-V5.5`.

---

### 5.2 Audio: Single-Machine 48 kHz Stereo Benchmark (`Table 5.2`) & Component Ablations

#### Primary Evaluation (`benchmarks/results_standard_2026/audio_neural_baselines.json` & `audio_xhe_aac_mac.json`)
To eliminate cross-platform evaluator drift (our earlier Linux-CUDA vs. macOS-MPS audit measured a `+0.0216` `Audiobox PQ` platform offset on identical `opus_24k` audio), **every single audio codec and baseline below was evaluated on ONE machine (`macOS-27.2.1-arm64`, MPS, `single_machine_eval = True`)** with identical `LocalAudiobox` (`ref_audiobox_pq = 6.2699`), `LocalCLAP`, `MR-STFT` (`log(|X| + 1e-5)`), 48-band `Mel-FD`, and lag-aligned `SI-SDR` / `M/S` correlation evaluators on the held-out `N = 30` 48 kHz stereo Set B (`12` `music_genres_eval` + `10` LibriSpeech `test-clean` + `8` ESC-50 Fold-5, `evan1liu/omnicodec-datasets`). All 11 shared classical codec points are byte-identical (`0.0000` diff) between `audio_neural_baselines.json` and `audio_xhe_aac_mac.json`.

##### Table 5.2A: Single-Machine Operating Ranges Across 14 Audio Curves (`N = 30` Held-Out 48 kHz Stereo Set B, `ref PQ = 6.2699`)

| Codec Family (Single-Machine macOS MPS) | Operating Points | Bitrate (`kbps`) | `Audiobox PQ` ↑ | `CLAP-FAD` ↓ | `MR-STFT` (`log`) ↓ | `Mel-FD` ↓ | `SI-SDR` (`dB`) ↑ | `M/S Side` ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OmniAudio-V7` Heuristic VBR *(Default)*** | 5 tiers (`q=8,12,16,32,55`*) | `3.65 – 8.89` | `5.976 – 6.201` | `0.331 – 0.210` | `1.191 – 0.946` | `36.8 – 34.9` | `1.28 – 6.68` | `0.445 – 0.712` |
| **`OmniAudio-V7` Learned VBR v2 (`423K` research)** | 5 tiers (`r=0.12..0.92`) | `6.29 – 9.31` | `6.132 – 6.209` | `0.243 – 0.197` | `1.075 – 1.009` | `35.6 – 33.4` | `5.23 – 6.80` | `0.557 – 0.675` |
| **`OmniAudio-V7` CBR (`m3s1..m9s9`)** | 6 fixed M/S pairs | `2.96 – 10.79` | `5.794 – 6.211` | `0.421 – 0.196` | `1.044 – 0.881` | `40.4 – 34.3` | `-0.86 – 6.96` | `0.426 – 0.864` |
| **Meta `EnCodec 48 kHz Stereo`** [5] | 4 rates (`3/6/12/24k`) | `3.10 – 24.32` | `5.663 – 6.061` | `0.669 – 0.312` | `1.124 – 1.044` | **`21.3 – 19.5`** | `-0.79 – `**`7.47`** | `0.410 – 0.678` |
| **Kyutai `Mimi` Mono** [19] (`24 kHz`, `12 kHz` Nyq.) | 4 depths (`q=8..32`) | `1.13 – 4.46` | `5.867 – 6.073` | `0.655 – 0.456` | `2.342 – 2.290` | `258.6 – 250.3` | `-7.33 – -2.87` | `0.000` |
| **Kyutai `Mimi` `2×` Dual-Mono Stereo** [19] | 4 depths (`q=8..32`) | `2.24 – 8.89` | `5.796 – 6.038` | `0.666 – 0.467` | `1.638 – 1.575` | `258.4 – 250.5` | `-6.35 – -1.65` | `0.354 – 0.533` |
| **Meta `NDAC-75` Mono** [18] (`48 kHz`) | 4 depths (`q=4..10`) | `3.02 – 7.52` | `5.934 – 6.153` | `0.800 – 0.593` | `1.867 – 1.822` | `158.1 – 147.5` | `-3.40 – 0.10` | `0.000` |
| **Meta `NDAC-75` `2×` Dual-Mono Stereo** [18] | 4 depths (`q=4..10`) | `6.02 – 15.02` | `5.912 – 6.146` | `0.792 – 0.588` | `1.078 – 1.022` | `159.1 – 148.4` | `-2.21 – 2.07` | `0.527 – 0.667` |
| **Meta `FlowDec-75m` Mono** [18] (`step=800000` EMA, `6` NFE) | Flagship `nq=10` (1 pt) | `7.52` | `6.109` | `0.375` | `2.226` | `288.3` | `-0.98` | `0.000` |
| **Meta `FlowDec-75m` `2×` Stereo** [18] (`6` NFE) | Flagship `nq=10` (1 pt) | `15.02` | `6.144` | `0.358` | `1.542` | `301.6` | `0.71` | `0.558` |
| **Raw Descript `DAC-44k`** [6] (`2×4..2×9`) | 6 fixed stereo depths | `6.92 – 15.54` | `5.967 – 6.196` | `0.334 – 0.205` | `1.047 – 0.971` | `39.7 – 37.7` | `1.72 – 7.07` | `0.550 – 0.667` |
| **`Opus`** (`libopus`, `10k..24k`) [35] | 4 target rates | `10.10 – 24.97` | `5.498 – 6.117` | `0.470 – 0.152` | `2.374 – 1.063` | `454.1 – 83.1` | `2.84 – 9.37` | `0.000` (`10–16k`), `0.639` (`24k`) |
| **Apple `HE-AAC v2`** (`CoreAudio`, `20k..32k`) | 3 target rates | `27.68 – 39.94` | `6.101 – 6.216` | `0.300 – 0.203` | `0.954 – 0.888` | **`13.6 – 7.0`** | **`8.31 – 11.23`** | `0.319 – 0.325` |
| **`exhale 1.2.2` `xHE-AAC`** (`USAC` + basic SBR `a–d`) | 4 presets (`a–d`) | `33.59 – 62.40` | `6.181 – 6.241` | **`0.121 – 0.049`** | **`0.825 – 0.720`** | **`7.8 – 6.8`** | **`13.02 – 20.97`** | `0.744 – 0.857` |

*\*`OmniAudio-V7` Heuristic `q = 75` maps identically to `q = 55`, so BD-Rates use the 5 distinct tiers `q = (8, 12, 16, 32, 55)`. For `FlowDec-75m` (single `nq = 10` flagship point, so BD-Rate is `null`), direct operating-point comparison shows shipping `OmniAudio-V7` Heuristic `q = 16` at `7.05 kbps` (`2.13×` lower bitrate than `FlowDec-75m 2×` at `15.02 kbps`) outperforms `FlowDec-75m 2×` on every reported metric: `PQ 6.1775` vs. `6.1435`, `CLAP-FAD 0.2226` vs. `0.3578`, `MR-STFT 1.0145` vs. `1.5416`, `Mel-FD 36.66` vs. `301.64`, `SI-SDR +5.58` vs. `+0.71 dB`, and `Side 0.6049` vs. `0.5580`.*

##### Table 5.2B: Single-Machine Pareto-Monotone Audio BD-Rates (`overlap_frac >= 0.05`, ↓ = Better)

| Test vs. Anchor (Single-Machine macOS Set B, `N = 30`) | `Audiobox PQ` (`ov`) ↓ | `CLAP-FAD` (`ov`) ↓ | `MR-STFT` (`ov`) ↓ | `SI-SDR` (`ov`) ↓ | `M/S Side` (`ov`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Heuristic VBR (Default)** vs. `EnCodec 48k Stereo` | **`-75.42%`** (`0.21`) | **`-82.65%*`** (`0.05`) | **`-29.92%`** (`1.00`) | **`-36.20%`** (`0.65`) | **`-32.85%`** (`0.87`) |
| **Heuristic VBR (Default)** vs. `Kyutai Mimi 2× Stereo` | **`-22.86%`** (`0.25`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`-27.34%`** (`0.49`) |
| **Heuristic VBR (Default)** vs. `Kyutai Mimi Mono` | `+67.29%` (`0.47`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`†`** (`0.00`) |
| **Heuristic VBR (Default)** vs. `NDAC-75 2× Stereo` | **`-51.69%`** (`0.73`) | **`†`** (`0.00`) | **`-27.35%`** (`1.00`) | **`-71.46%`** (`0.18`) | **`-30.09%`** (`1.00`) |
| **Heuristic VBR (Default)** vs. `Raw DAC-44k` | **`-46.44%`** (`0.96`) | **`-48.58%`** (`0.94`) | **`-26.07%`** (`1.00`) | **`-43.79%`** (`0.93`) | **`-32.19%`** (`1.00`) |
| **Heuristic VBR (Default)** vs. `Opus` (`10–24k`) | **`-74.01%`** (`0.23`) | **`-63.56%`** (`0.38`) | **`-82.25%*`** (`0.10`) | **`-51.26%`** (`0.59`) | — *(0.00 @ 10–16k)* |
| **Heuristic VBR (Default)** vs. Apple `HE-AAC v2` | **`-80.20%`** (`0.87`) | **`-81.62%`** (`0.93`) | **`-68.10%`** (`0.11`) | *HE-AAC v2 dominates* | **`†`** (`0.00`) |
| **Heuristic VBR (Default)** vs. `exhale xHE-AAC` (SBR) | **`-79.03%`** (`0.34`) | *xHE-AAC dominates* | *xHE-AAC dominates* | *xHE-AAC dominates* | *xHE-AAC dominates* |
| **Heuristic VBR (Default)** vs. `OmniAudio-V7 CBR` *(5-pt)* | **`-11.95%`** (`0.96`) | **`-9.17%`** (`0.89`) | `+92.49%` (`0.40`) | **`-11.97%`** (`0.95`) | `+45.45%` (`0.44`) |
| **`OmniAudio-V7 CBR`** (`2.96–10.79k`) vs. `EnCodec 48k` | **`-63.95%`** (`0.67`) | **`-75.13%`** (`0.31`) | **`†`** (`0.00`) | **`-23.14%`** (`0.94`) | **`-53.20%`** (`0.94`) |
| **`OmniAudio-V7 CBR`** vs. `Kyutai Mimi 2× Stereo` | `+17.95%` (`1.00`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`-45.66%`** (`0.60`) |
| **`OmniAudio-V7 CBR`** vs. `Kyutai Mimi Mono` | `+115.09%` (`1.00`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`†`** (`0.00`) | **`†`** (`0.00`) |
| **`OmniAudio-V7 CBR`** vs. `Raw DAC-44k` | **`-39.53%`** (`1.00`) | **`-43.15%`** (`1.00`) | **`-62.16%`** (`0.96`) | **`-35.95%`** (`0.98`) | **`-56.80%`** (`1.00`) |
| **`OmniAudio-V7 CBR`** vs. `exhale xHE-AAC` (SBR) | **`-76.55%`** (`0.51`) | *xHE-AAC dominates* | *xHE-AAC dominates* | *xHE-AAC dominates* | **`-79.28%`** (`1.00`) |
| **Learned VBR v2 (`423K`)** vs. `OmniAudio-V7 CBR` | **`-15.03%`** (`0.18`) | **`-3.67%`** (`0.20`) | `+149.45%` (`0.21`) | **`-11.11%`** (`0.20`) | `+67.72%` (`0.27`) |
| **Learned VBR v2 (`423K`)** vs. Heuristic VBR | **`-2.84%`** (`0.31`) | `+1.49%` (`0.27`) | `+23.11%` (`0.27`) | **`-0.75%`** (`0.27`) | `+7.67%` (`0.44`) |
| **Learned VBR v2 (`423K`)** vs. `Raw DAC-44k` | **`-48.54%`** (`0.28`) | **`-47.35%`** (`0.29`) | **`-0.92%`** (`0.50`) | **`-43.22%`** (`0.29`) | **`-28.16%`** (`0.94`) |

*(Rows vs. `FlowDec-75m` have BD-Rate `null` because `FlowDec-75m` was evaluated at its single flagship `nq = 10` point; see Table 5.2A note. Heuristic vs. 5-pt CBR is from `audio_xhe_aac_mac.json` on identical single-machine curves.)*

**Explicit Audio Losses & Tradeoffs:**
1. **Sub-5 kbps `Audiobox PQ` vs. `Kyutai Mimi`:** `Mimi` beats `OmniAudio-V7 CBR` on `Audiobox PQ` by **`+17.95%`** (`2×` stereo) and **`+115.09%`** (mono), and beats Heuristic VBR in mono (`+67.29%`). However, `Mimi` is band-limited to `12 kHz` Nyquist (`24 kHz` sample rate) and incurs severe full-reference losses (`SI-SDR -7.33` to `-1.65 dB`, `MR-STFT 1.57–2.34`, `CLAP-FAD 0.456–0.666`, `Mel-FD 250–259`).
2. **High-Bitrate Waveform/Spectral Dominance of `xHE-AAC` & `HE-AAC v2`:** Open-source `exhale 1.2.2` implements ISO/IEC 23003-3 `USAC` frequency-domain coding + basic SBR (`33.6–62.4 kbps`, omitting `<34 kbps` `ACELP`/`TCX`/`MPS212`) and strictly dominates `SI-SDR` (`13.0–21.0 dB`), `CLAP-FAD` (`0.049–0.121`), `MR-STFT` (`0.720–0.825`), and `Mel-FD` (`6.8–7.8`) at `3.8–7.0×` higher bitrate. Apple CoreAudio `HE-AAC v2` (`27.7–39.9 kbps`) strictly dominates `SI-SDR` (`8.31–11.23 dB`) and `Mel-FD` (`7.0–13.6`) while trailing `V7` on `Audiobox PQ`, `CLAP-FAD`, and stereo Side correlation (`0.319–0.325` Parametric Stereo vs. `0.445–0.864` true M/S).
3. **Peak `SI-SDR` & `Mel-FD` vs. `EnCodec 48 kHz Stereo`:** Although `V7` beats `EnCodec` across all overlapping BD-Rates, `EnCodec 24.32 kbps` achieves higher peak `SI-SDR` (`+7.47 dB` vs. `V7` `6.68–6.96 dB`) and substantially lower `Mel-FD` (`19.5` vs. `33.4–40.4`).
4. **Internal VBR vs. CBR Tradeoff:** `V7 Learned VBR v2` (`423K`) saves `-15.03%` `PQ` and `-11.11%` `SI-SDR` vs. `CBR`, but **loses `MR-STFT` (`+149.45%`) and `Side` (`+67.72%`) to `CBR`** and **loses `MR-STFT` (`+23.11%`), `Side` (`+7.67%`), and `CLAP-FAD` (`+1.49%`) to shipping Heuristic VBR** (which itself loses `MR-STFT +92.49%` and `Side +45.45%` to `CBR`), keeping Heuristic VBR as the shipping default.

#### Secondary Audio Ablations & Live MUSHRA Study
- **Matched-Rate `OmniStereoFlowV7` ON-vs-OFF Ablation (Unseen Stereo Music):** Across 4 unseen `JamendoMaxCaps` stereo tracks on RTX PRO 6000, `OmniAudio-V7` (`9.91–12.01 kbps`, `-23.4%` to `-36.8%` vs. `15.68 kbps` raw `DAC-44k`) surpassed raw `DAC-44k` on unseen `Audiobox PQ` on 4/4 tracks, with `OmniStereoFlowV7` adding `+0.0806` mean `PQ` (`+0.0325` to `+0.1339`) at identical bitrates (`36–38×` real-time). Independent L4 replication on 8 public stereo tracks (`evan1liu/omnicodec-eval-public`) yielded `9.64 kbps` (`-38.8%` vs. `15.75 kbps` raw DAC) with higher `PQ` (`7.236` vs. `7.220` raw DAC / `7.190` Flow OFF). An initial scalar silence gate leaked Side velocity on pure mono speech (`-0.0717 PQ`), fixed by independent per-channel M/S energy gating (`g_S → 0`). Overlap-context `1024`-frame DAC chunking cut 5-minute stereo peak VRAM `10.3×` (`19.25 → 1.87 GiB`).
- **Supplementary Local Set A (`audio_matched_rate.json`, `N = 30`, `ref PQ = 6.866`) & Live MUSHRA (`/mushra`):** On local Set A, shipping Heuristic VBR (`5.33–9.46 kbps`) achieved BD-Rates of `-69.89%` vs. `Opus` (`MR-STFT`) and `-40.71% / -42.86%` vs. `Raw DAC-44k` (`MR-STFT / SI-SDR`), while `Opus` `SILK` retained lower `MR-STFT` on clean mono speech (`0.72` vs. `1.11`). Our public ITU-R BS.1534 [38] MUSHRA study (`https://omnicodec.org/mushra`, `10` items × `6` conditions; `mushra_10item_objective.json`, `log1p(|X|)` `MR-STFT`) shows on its 6 stereo music items: `OmniAudio-V7` (`10.08 kbps`: `MR-STFT 0.097` / `M/S 0.843` / `SI-SDR 8.62 dB`), matched `Opus` (`9.60 kbps`: `0.153 / 0.448 / 6.44 dB`), `HE-AAC v2` (`21.13 kbps`: `0.105 / 0.617 / 9.13 dB`), and `Raw DAC-44k` (`15.50 kbps`: `0.121 / 0.858 / 10.08 dB`); multi-listener (`N >= 15`) human MUSHRA scores are collecting live.

---

### 5.3 Video: Full-Rigor BT.709 96-Frame Benchmark (`Table 5.3`) & Multi-Chunk Unrolling Proof

#### Primary Evaluation (`benchmarks/results_standard_2026/video_fullrigor_vvc_medium_neural.json`, `benchmarks/eval_video_fullrigor_baselines.py`)
To remove every shortcut from our earlier video harness (`eval_video_uvg_mcl.py`), we built a full-rigor 1080p benchmark on Tesla T4 (Linux x86_64) enforcing:
- **Exact ITU-R BT.709 YUV→RGB decoding** (`ffmpeg accurate_rnd+full_chroma_int`; our audit on `UVG Beauty` showed OpenCV BT.601 introduced `max_abs = 25.0`, `mean_abs = 2.18`, `PSNR = 39.00 dB` color-matrix error),
- **Full 96-frame (`0..95`) 30 fps `ColorVideoVDP`** (exact reference-pyramid cache verified to `0.000001 JOD` vs. unmodified `pycvvdp.predict`), `12`-frame zoomed Paused-`JOD` (`ppd = 24`), native `1920×1080` `SSIM`/`LPIPS` (`16` frames across `0..95`), and native `1920×1080` `TOPIQ-FR-PIPAL` (`8` frames across `0..95`, zero `384×384` warp),
- **Consistent 5-point curves across all 12 codecs** on `UVG 7×1080p` (`96` frames/seq): `OmniVideo-V5.4 (v4 flat-hist)` and `OmniVideo-V5.4 (v5 PGV5 / Gauss rANS)` (`qp = {12, 24, 36, 48, 60}`, `refiner=None`), Clean `Stock DCVC-UF HT-L + Native-Intra` (official Microsoft intra + per-element Gaussian `rANS`, plus `v4` and `Omni-KF` controls), Microsoft `DCVC-RT` (CVPR 2025 [17], real `MLCodec_extensions_cpp` bitstreams), Fraunhofer `VVC (H.266)` **`--preset medium`** (`vvencapp 1.14.0`, LD `qp = {44,39,34,29,24}`, RA `qp = {42,37,32,27,22}`), `SVT-AV1 v4.3.0` LD/RA (`crf = {62,55,48,41,34}`), and `x265 medium` (`crf = {40,35,30,25,20}`). *(Partial `DCVC-FM` CVPR 2024 [16] was run on 4 QPs of `UVG Beauty`—`0.0012–0.0110 bpp`, `31.92–34.16 dB`—before stopping to preserve the `10.00 CU` compute reserve floor, ending at `10.12 CUs`, `0.00/hr`.)*

##### Table 5.3A: Full-Rigor `UVG 7×1080p` BD-Rates (`96f`, Exact BT.709, Full 96f `CVVDP`, Native 1080p `TOPIQ`/`SSIM`/`LPIPS`, ↓ = Better)

| Test vs. Anchor (`UVG 7×1080p`, 5-pt curves, `refiner=None`) | `PSNR` (`ov`) ↓ | `SSIM` (`ov`) ↓ | `LPIPS` (`ov`) ↓ | `TOPIQ-FR` (`ov`) ↓ | `CVVDP 30fps` (`ov`) ↓ | `Paused JOD` (`ov`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V5.4 (v4 flat-hist)`** vs. Clean `Stock DCVC-UF + Native-Intra` *(loses 6/6)* | `+58.12%` (`0.58`) | `+44.27%` (`0.49`) | `+1.79%` (`0.37`) | `+16.71%` (`0.39`) | `+16.23%` (`0.35`) | `+22.38%` (`0.48`) |
| **`V5.4 (v4 flat-hist)`** vs. `VVC --preset medium LD` *(loses 5/6)* | `+3.44%` (`0.52`) | `+25.48%` (`0.54`) | **`-25.55%`** (`0.43`) | `+15.33%` (`0.52`) | `+141.07%` (`0.73`) | `+22.39%` (`0.53`) |
| **`V5.4 (v4 flat-hist)`** vs. `DCVC-RT` (CVPR 2025) *(loses 5/6)* | `+22.76%` (`0.55`) | `+12.36%` (`0.48`) | **`-33.54%`** (`0.34`) | `+0.74%` (`0.41`) | `+4.31%` (`0.33`) | `+4.11%` (`0.51`) |
| **`V5.4 (v5 PGV5)`** vs. `V5.4 (v4 flat-hist)` *(entropy gain, 0 px diff)* | **`-21.61%`** (`1.00`) | **`-21.67%`** (`1.00`) | **`-21.67%`** (`1.00`) | **`-21.73%`** (`1.00`) | **`-21.87%`** (`1.00`) | **`-21.57%`** (`1.00`) |
| **`V5.4 (v5 PGV5)`** vs. **`DCVC-RT` (CVPR 2025)** *(6/6 wins)* | **`-3.77%`** (`0.55`) | **`-11.98%`** (`0.48`) | **`-48.26%`** (`0.34`) | **`-21.19%`** (`0.41`) | **`-18.50%`** (`0.33`) | **`-18.41%`** (`0.51`) |
| **`V5.4 (v5 PGV5)`** vs. **Clean `Stock DCVC-UF + Native-Intra`** *(4/4 perc.)* | `+23.44%` (`0.58`) | `+12.52%` (`0.49`) | **`-20.77%`** (`0.37`) | **`-9.09%`** (`0.39`) | **`-9.45%`** (`0.35`) | **`-4.64%`** (`0.48`) |
| **`V5.4 (v5 PGV5)`** vs. **`VVC --preset medium LD`** *(5/6; loses 30f CVVDP)* | **`-18.92%`** (`0.52`) | **`-1.71%`** (`0.54`) | **`-41.69%`** (`0.43`) | **`-9.73%`** (`0.52`) | `+88.36%` (`0.73`) | **`-4.01%`** (`0.53`) |
| **`V5.4 (v5 PGV5)`** vs. **`SVT-AV1 v4.3.0 LD`** *(5/6; loses 30f CVVDP)* | **`-42.88%`** (`0.55`) | **`-31.71%`** (`0.55`) | **`-33.09%`** (`0.48`) | **`-30.38%`** (`0.52`) | `+65.45%` (`0.74`) | **`-33.46%`** (`0.58`) |
| **`V5.4 (v5 PGV5)`** vs. **`x265 medium`** *(5/6; loses 30f CVVDP)* | **`-46.77%`** (`0.49`) | **`-33.01%`** (`0.45`) | **`-14.31%`** (`0.35`) | **`-23.54%`** (`0.48`) | `+48.21%` (`0.63`) | **`-31.13%`** (`0.49`) |
| **`V5.4 (v5 PGV5)`** vs. **`VVC --preset medium RA`** (32f) *(loses 6/6)* | `+40.05%` (`0.55`) | `+54.42%` (`0.61`) | `+4.68%` (`0.52`) | `+31.90%` (`0.57`) | `+164.87%` (`0.78`) | `+42.83%` (`0.59`) |
| **`V5.4 (v5 PGV5)`** vs. **`SVT-AV1 v4.3.0 RA`** (32f) *(loses 5/6)* | `+3.53%` (`0.71`) | `+11.88%` (`0.73`) | `+5.79%` (`0.66`) | **`-14.19%`** (`0.56`) | `+134.43%` (`0.85`) | `+3.13%` (`0.72`) |
| *Control: Clean `Stock DCVC-UF` vs. `VVC medium LD`* | *`-39.96%`* (`0.76`) | *`-20.95%`* (`0.80`) | *`-35.62%`* (`0.79`) | *`-8.15%`* (`0.82`) | *`+95.16%`* (`0.72`) | *`-9.59%`* (`0.71`) |
| *Control: `DCVC-RT` (CVPR 2025) vs. `VVC medium LD`* | *`-17.37%`* (`0.85`) | *`+9.51%`* (`0.88`) | *`+3.73%`* (`0.81`) | *`+15.41%`* (`0.91`) | *`+132.69%`* (`0.86`) | *`+15.91%`* (`0.82`) |
| *Control: `VVC medium RA` vs. `VVC medium LD` (32f lookahead)* | *`-42.11%`* (`0.92`) | *`-37.38%`* (`0.88`) | *`-45.47%`* (`0.82`) | *`-32.77%`* (`0.91`) | *`-26.20%`* (`0.94`) | *`-33.12%`* (`0.90`) |

*(Note: `omni_video_v54_gauss_rans` in `video_fullrigor_vvc_medium_neural.json` uses ideal 128-bin per-element Gaussian `rANS` on `v4` decoded latents [`-20.91%` mean total UVG rate]; adding the `PG01` `gs = 256` phase trailer yields `-17.92%` net total saving, while shipped `OVY5` `gs = 512` trims trailer overhead further to `1,413 B` per 1080p chunk.)*

##### Table 5.3B: Strictly-Unseen `MCL-JCV` (`2×1080p`: `videoSRC01` + `videoSRC05`, Exact BT.709, Full 96f `CVVDP`)

Due to the strict `10.00 CU` Colab reserve floor (`10.12 CUs` remaining at stop; classical bitstreams for 14–15 `MCL-JCV` sequences were encoded during the CPU stage), GPU full-rigor scoring completed on 2 strictly-unseen sequences (`videoSRC01_1920x1080_30` and `videoSRC05_1920x1080_25`, 6 full 5-point curves each):

| Test vs. Anchor (Strictly-Unseen `MCL-JCV 2×1080p`, `96f`) | `PSNR` (`ov`) ↓ | `SSIM` (`ov`) ↓ | `LPIPS` (`ov`) ↓ | `TOPIQ-FR` (`ov`) ↓ | `CVVDP 30fps` (`ov`) ↓ | `Paused JOD` (`ov`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V5.4 (v5 PGV5)`** vs. `V5.4 (v4 flat-hist)` *(entropy gain)* | **`-23.57%`** (`1.00`) | **`-23.29%`** (`1.00`) | **`-22.61%`** (`1.00`) | **`-23.44%`** (`1.00`) | **`-24.38%`** (`1.00`) | **`-23.13%`** (`1.00`) |
| **`V5.4 (v5 PGV5)`** vs. Clean `Stock DCVC-UF + Native-Intra` *(loses 5/6)* | `+30.84%` (`0.48`) | `+29.07%` (`0.48`) | **`-50.29%`** (`0.14`) | `+5.10%` (`0.34`) | `+21.06%` (`0.31`) | `+12.30%` (`0.45`) |
| **`V5.4 (v5 PGV5)`** vs. `VVC --preset medium LD` *(loses 5/6)* | `+62.61%` (`0.42`) | `+64.10%` (`0.52`) | **`-35.14%`** (`0.30`) | `+33.80%` (`0.42`) | `+55.82%` (`0.42`) | `+38.03%` (`0.53`) |
| **`V5.4 (v5 PGV5)`** vs. `VVC --preset medium RA` *(loses 6/6)* | `+110.07%` (`0.42`) | `+135.45%` (`0.55`) | `+16.47%` (`0.34`) | `+77.51%` (`0.42`) | `+87.75%` (`0.40`) | `+98.70%` (`0.55`) |
| *`V5.4 (v4 flat-hist)` vs. Clean `Stock DCVC-UF + Native-Intra`* | *`+71.90%`* (`0.48`) | *`+69.40%`* (`0.48`) | *`-33.71%`* (`0.14`) | *`+38.76%`* (`0.34`) | *`+60.56%`* (`0.31`) | *`+47.82%`* (`0.45`) |
| *Control: Clean `Stock DCVC-UF` vs. `VVC medium LD`* | *`+4.81%`* (`0.70`) | *`+14.66%`* (`0.79`) | *`-14.96%`* (`0.82`) | *`+4.36%`* (`0.82`) | *`+13.23%`* (`0.88`) | *`+11.10%`* (`0.78`) |

**Three Real Video Weaknesses Exposed by Full-Rigor Evaluation:**
1. **Full 96-Frame 30 fps Temporal `ColorVideoVDP` Flicker:** Measuring all 96 frames (`0..95`) rather than a 24-frame slice exposed a severe temporal `ColorVideoVDP` deficit across *every* low-delay neural video codec against `VVC --preset medium LD`: **`+88.36%`** (`OmniVideo-V5.4 v5`), **`+95.16%`** (Clean Stock `DCVC-UF`), and **`+132.69%`** (`DCVC-RT`), caused by P-frame and 8-frame chunk-boundary temporal flicker that classical motion-compensated loop filters suppress cleanly.
2. **Bidirectional 32-Frame Random-Access (`VVC RA`) Dominance:** `VVC --preset medium RA` (32-frame B-frame lookahead) beats every low-delay neural codec on **6/6** `UVG` metrics (`V5.4 v5 +4.68%` to `+164.87%`; Stock `DCVC-UF +7.84%` to `+185.25%`; `DCVC-RT +45.87%` to `+224.31%`). Our same-encoder control (`VVC medium RA` vs. `VVC medium LD`) attributes `-42.11%` `PSNR`, `-45.47%` `LPIPS`, and `-26.20%` 30 fps `CVVDP` directly to 32-frame bidirectional lookahead.
3. **Unseen `MCL-JCV` Perceptual Rate Inflation & `UVG` Overfitting:** Because `train_video_v54_3chunk.py` monitored `UVG` during checkpoint selection and trained with a perceptual/LPIPS objective, `OmniVideo-V5.4` shifted its rate floor upward (`UVG q = 12`: `0.0079` `v5` / `0.0100` `v4` vs. `0.0021 bpp` Stock). On strictly-unseen high-motion textured `videoSRC05`, `OmniVideo-V5.4` over-allocated **`4.4×`** Stock's bitrate at `q = 12` (2-sequence mean `0.0106` `v5` / `0.0142` `v4` vs. `0.0025 bpp` Stock), losing `PSNR`, `SSIM`, `TOPIQ`, and `CVVDP` to both Clean Stock and `VVC medium LD` even with `v5` (winning only `LPIPS -50.29%` / `-35.14%`).

##### Table 5.3C: `PG01` Audit vs. Shipped `PGV5` (`OVY5` / `v5`) Cross-Precision Drift & Real Savings

| Configuration / Probe | Precision & Hardware | `max|Δu_64|` | Mismatches | Trailer Size | Verified Bitrate Saving (vs. `v4`, `0.0` px diff) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Part C Audit: `PG01` `L=64, gs=256`** (`2,088,960` elems) | CUDA FP32 ↔ CPU FP32 | `0.000118` | **`0 / 2,088,960`** | `1,828 B` (`0` ov.) | **`-17.92%`** net total `UVG` (`-20.91%` ideal `g128`) |
| *Part C Audit: `PG01` `L=64, gs=256` (Negative Control)* | *CUDA FP32 ↔ CUDA FP16* | *`0.080039`* | *`3,828`* | *`24,607 B`* *(fp16)* | *Fails zero-drift → FP32 causal pinning required* |
| *Part C Audit: `PG01` `L=64, gs=256` (Negative Control)* | *CUDA FP32 ↔ CUDA BF16* | *`1.052446`* | *`37,548`* | — | *Fails zero-drift → BF16 incompatible with per-element `scales_k`* |
| **Shipped `PGV5` (`OVY5` / `v5`, `b34c0a0`): `L=64, gs=512`, zig-zag `7/2048`** | FP32-pinned MPS ↔ CPU / NumPy / JS | **`0.000108`** *(vs `0.046` FP16)* | **`0`** *(all 4 runtimes)* | **`1,413 B`** *(1080p Zstd)* | **`-25.09%` to `-30.61%`** P-chunk bytes (`02_nature_action.mp4`, `43.1 ms` enc / `100.0 ms` dec @ 1080p) |

#### Secondary Video Ablations: Controlled 1/2/3-Chunk Unrolling Proof & Refiner Audit

1. **Controlled 1/2/3-Chunk Unrolling Proof (`video_uvg_mcl_ablation.json` & `video_grad_probe_local.json`):** Under 1-chunk (`9`-frame) training, `feature_adaptor_m` (`18.96M`, `15.7%` of `DCVC-UF HT-L`) receives **`0.0000`** gradient (`0.0%` nonzero, `ΔW = 0.0000`), creating a `14.5 pp` rate skew between Chunk 0 and Chunks `1..N`. Unrolling 2 chunks (`17f`, `3.46 GB`) activates `100%` of `feature_adaptor_m` (`grad L2 = 0.6018` L4 / `0.4866` CPU, `ΔW = 1.5094`); unrolling 3 chunks (`25f`, `3.98 GB`, `205.9 s`) increases gradient L2 to `0.7810` (`ΔW = 1.5112`) and monotonically improves 100-step `UVG` BD-Rates across `PSNR`, `TOPIQ`, `30fps JOD`, and `Paused JOD` (`LPIPS -37.25%`). Scaling 3-chunk unrolling (`OmniVideo-V5.4`) eliminated 2-chunk `V5.3`'s `Paused JOD` and `PSNR` regressions (`-27.68%` `Paused JOD`, `-24.18%` `30fps JOD`, `-13.07%` `PSNR` on `UVG` in `video_v54_targeted.json`).
2. **Recursive vs. Non-Recursive Post-Refiner & `refiner=None` Justification:** On 14 unseen 49-frame 720p clips with compressed keyframes, the initial recursive `V5` refiner drifted `-0.5` to `-1.7 dB` by frames `41–48`. Non-recursive `TemporalStaticLockRefinerV5.2` eliminated long-horizon IIR drift (`0.0 dB` over 49f), yet controlled `UVG`/`MCL-JCV` ablation (`video_uvg_mcl_ablation.json`) showed enabling `RefinerV5.2` improved `LPIPS` (`-26.16% → -31.08%` UVG, `-11.97% → -15.77%` MCL) while regressing the other 5/6 standardized BD-Rate metrics (`UVG` `Paused JOD +14.93% → +23.17%`, `PSNR +26.90% → +33.37%`). Production therefore sets **`refiner=None`** by default.

---

### 5.4 `N = 1` Pilot Blind Evaluation Trials (`/eval`) & 2,190-Scenario Stress Audit

#### Pilot Subjective Bounds (`eval_blind_suites/results.json`, `N = 1` Author Pilot)
> **Pilot Scope & Model Versions:** All 24 logged sessions in `eval_blind_suites/results.json` were conducted as an **`N = 1` single-observer (author) pilot** (`N = 4–20` trials/session) on **pre-`V5.5` image (`V5`/`V5.3`/`V5.4`)** and **pre-`V5.4` video (`V5.2`)** models, and **do not constitute population-generalized subjective proof**. All exact binomial $p$-values are **two-sided** (`H0: p = 0.5`). Unified production presets (`omnicodec/presets.py`) map to `Maximum Compression` (`24 / 16 / 16`), **`Balanced` (default)** (`42 / 32 / 32`), and `Highest Quality` (`75 / 55 / 65`).

| Logged Session Indices & Suite (`N = 1` Author Pilot) | Evaluated Model & Protocol | Pilot Result | Two-Sided $p$-value | Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| `[0]`, `[1]` initial smoke (`image_abx`, `video_abx`) | Stock `PULSE-L` (`0 ms`) / early video | `5/5` img · `2/4` vid | `0.0625` / `1.000` | Instant `0 ms` overlay reveals RDP texture shifts. |
| `[2]`, `[3]`, `[4]` `image_v5_abx` | `V5` (no mask / `1.5 s` mask) & `V5.3 qp=2` `<1 MP` | `6/6` · `3/6` · `6/6` | `0.0312` / `1.000` / `0.0312` | Fixed `qp=2` over-compressed `<1 MP` inputs. |
| `[5], [6]` `image_v5_abx` (`1.5 s` mask, `V5.4`) | `V5.4` (`0.21–0.49 bpp`, 4× zoom vs. normal) | `6/6` (4×) · `5/6` (norm) | `0.0312` / `0.2188` | Detectable at 4× zoom; motivated `5.0 s` 2AFC. |
| `[7],[9],[12],[18],[19]` `image_turing` (all 5, 4×) | `V5.4` (`q=16`, no ref) | **`28 / 50` (`56.0%`)** (sess `[19]`: **`9/10`**) | **`0.480`** (`[19]`: **`0.0215`**) | Pooled near chance, but `[19]` (`9/10`, `p=0.0215`) confirms `q=16` is detectable at 4× zoom. |
| `[8]` `image_pref` (2AFC vs. matched-KB `WebP`) | `V5.4` vs. `WebP q=3..18` (`1.00×` bytes) | **`10 / 10` `.omni`** | **`0.0020`** | Unanimous preference over same-size `WebP`. |
| `[10],[11]` `image_pref` (`0 ms` overlay vs. Orig) | `V5.4` (`0.14–0.47 bpp`) | `Orig 19/20` · `.omni 1/20` | `<0.001` | Instant `0 ms` pixel-snap exposes micro-textures. |
| `[15],[22]` `image_pref` (`5.0 s` pause 2AFC, 4×) | `V5.4` (`q=16`) vs. untouched Original | **`Orig 16/20` · `.omni 4/20`** | **`0.0118`** | `80%` Original preference at 4× zoom for `q=16`; critical 4× inspection requires `Balanced` (`q=42`) or `Highest Quality` (`q=75`). |
| `[13],[16]` `audio_turing` / `[17],[23]` `audio_pref` | `OmniAudio-V7` (`q=16`, `5.7–10.8 kbps`) | `12/20` Turing · **`10–10` 2AFC tie** | `0.5034` / **`1.000`** | Exact 10–10 pilot tie vs. 48 kHz WAV (`N=20`); formal `/mushra` study collecting live. |
| `[14],[20]` `video_turing` / `[21]` `video_pref` | `OmniVideo-V5.2` + `OmniAudio-V7` (`q=16`) | `10/16` Turing · `Orig 6/8` 2AFC | `0.4545` / `0.2891` | Underpowered pre-`V5.4` pilot; multi-observer `V5.4` studies remain future work (§8). |

The public `/eval` testbed (`evan1liu/omnicodec-eval-public`) hosts **`478` deduplicated blind-test items** (`250` `OmniImage-V5.5`, `180` `OmniAudio-V7`, `48` `OmniVideo`+`OmniAudio-V7`) plus **`10` MUSHRA items** (`488` total in `eval_blind_suites/manifest.json`).

#### 2,190-Scenario Multi-Modality Stress Audit (`benchmarks/stress_audit_1000_colab.py --quality 32`, NVIDIA L4, `2h 11m`)

| Modality & Pool (`q = 32`, `Balanced`) | Success Rate | Quality & Bitrate Summary | Tail Behavior & Bugs Fixed |
| :--- | :---: | :--- | :--- |
| **Images (`1,232`):** `772` eval photos, `100` Display P3, `120` zero-shot ZH/JA/KO/receipts, `240` synthetic | `1,232 / 1,232` (`100.0%`), `100.0%` bit-exact `ICC` | `0.367 bpp` · `LPIPS 0.0230` (`p95 0.0513`) · `PSNR 33.34 dB` · `SSIM 0.9079` · `dE2000 2.55` · `9.003/10` zoom `JOD` · `TOPIQ 0.7776` | `120` zero-shot multilingual docs: `9.246/10` zoom `JOD` (`38.2 dB`, `0.012` `LPIPS`). All 24 worst crops were synthetic neon-block or 1-px Nyquist moiré patterns. |
| **Audio (`708`):** stereo music/speech/ambience + tonal, `0 dBFS` clipped, quiet acoustic, silence, sharp transients | `708 / 708` (`100.0%`) | `7.01 kbps` · `SI-SDR 10.16 dB` · `log-spec L1 0.0767` · `0.9851` stereo corr · `Audiobox PQ 6.106` (`ΔPQ -0.238`) | Zero crashes, clicks, or hiss on worst-outlier listening. Deleted earlier uncalibrated `odaq_mushra_proxy` heuristic from `benchmarks/human_judges_2026.py`. |
| **Video (`250`):** `150` real HD + `100` synthetic (low-light, `9:16`, code, static, `16` 1-px random static noise) | `249 / 250` (`99.6%`) *(1 bug fixed)* | All `249`: `31.97 dB` · `0.9222` `SSIM` · `8.499/10` 30 fps `JOD`. `149` real HD: `33.54 dB` · `0.9379` `SSIM` · `9.406/10` 30 fps `JOD` · `7.49×` ratio. | All 12 worst paused frames were Shannon-incompressible 1-px noise (`~8.0 dB`). Fixed ISO `reserved` MP4 `colr` tag rejection via `sanitize_ffmpeg_color_tags()` with regression test. |

---

## 6. Chronological Engineering Audit: Negative Results & Failure Modes

To document empirical boundaries transparently, we summarize ~25 rejected designs, regressions, and bugs encountered across development:

### 6.1 Image Compression Dead Ends (12 Iterations)
1. **Category Auto-Router & Hybrid Classical Pipelines (`OmniRouterNet`, `vtracer` SVG, `OmniMRC-JB2`):** Misrouted smooth portraits (`233 KB`), swapped glyphs (`"o" → "c"`), and degraded translucent UI (`-12 dB` vs. WebP). Replaced with one generalized neural codec per modality plus container metadata only.
2. **From-Scratch `SD-Turbo` VAE Codec (`OmniCodec-N1/N2`) & `FastStudent`:** Plateaued at `LPIPS 0.14–0.17` (`FastStudent 0.34–0.43`).
3. **Early `MS-ILLM` (`181M`) + Checkerboard Prior (`OmniImage-v2/V3`):** Frozen prior saved only `-4.1%`; uniform `16×` downsampling degraded small dense CJK text; `~72 MB` 8-bit decoder.
4. **Language-Specific Synthetic Patches & Auxiliary Rate Discounting:** Synthetic CJK patches hurt open-world generalization and were reverted; discounting `8×` residual bits `4×–7×` caused rate-cheating (`74.8%` active patches) until replaced with 1:1 hard-STE pricing.
5. **Frozen `Qwen4` Vision (`447M`) Conditioning on `OmniImage-V4`:** Inflated bitrates `+32.9%` to `+44.5%` and slowed encoding `10×` for `~1 dB` `PSNR`.
6. **Microsoft `CoD-Lite` (1-Step Pixel Diffusion, `0.125 / 0.0312 bpp`):** Fixed bitrates, garbled UI text (`21.0–22.8 dB`), and `10×–30×` slower decode (`200–856 ms`).
7. **`PULSE-L` `[-1, 1]` vs. `[0, 1]` Normalization Bug:** Collapsed portraits to `8.3–13.5 dB` (`TOPIQ 0.18`); fixing normalization restored `34.7–35.8 dB`.
8. **`SpatialROIGainNet` Latent Multiplier (`y * g_map`) on Frozen `PULSE-L`:** Worsened bitrate `+2.7%` mean (up to `+8.2%`) while dropping `TOPIQ` (`0.707 → 0.695`). Cut cleanly.
9. **Unrestricted Full-Luma `OmniImageRefinerV5` ($\alpha_y = 1.0$):** Softened textures (`TOPIQ -0.0077`) and worsened banding (`14.14 → 14.23`).
10. **Sideways Apple HDR Gain Map Ghosting (`EXIF 1–8`):** Portrait HDR photos rotated primary pixels while leaving Gain Maps unrotated; fixed across all 8 EXIF orientations.
11. **Superseded Frozen `PULSE-L` + `OmniImageRefinerV5` (`1.55M`):** Superseded by end-to-end unfrozen `OmniImage-V5.4 → V5.5` (`refiner=None`).
12. **`384×384` `TOPIQ-FR-PIPAL` Warping & `max_side = 1024` Evaluation Shortcut:** Bilinear warping to `384×384` inverted `OmniImage-V5.5` vs. `VVC` Intra (`+6.44% / +22.47%` → `-14.74% / -21.31%` at native resolution), while `max_side = 1024` overstated `CLIC2021` `LPIPS` gain vs. Stock (`-7.54%` → `-1.17%`). Replaced with 100% native full-resolution evaluation (§5.1).

### 6.2 Audio Compression Dead Ends (8 Iterations)
1. **Category-Routed `Mimi` / `EnCodec-32k` / `DAC-24k` & 6-Second Segmentation:** `DAC-24k` attenuated `>12 kHz` air (`10×` spectral error); 6 s splitting dropped `SI-SDR` to `-11.02 dB` (removing it recovered `+13.60 dB`).
2. **Unfrozen `DAC-44k` Codebook Collapse:** Unfreezing BF16 `RVQ` codebooks and decoder collapsed `SI-SDR` from `+13.94` to `-55.60 dB`.
3. **`MOSS-Audio-Tokenizer-v2` (`4.0 kbps`) & `OmniAudio-V5` (`0.57–0.91 kbps`):** Scored `94–100/100` on no-reference `Audiobox Aesthetics` while failing immediate A/B listening (`83%` stereo synth loss, `10×–20×` higher spectral error than `Opus 64k`).
4. **Custom 48 kHz Stereo Neural MDCT (`OmniAudio-V6 → V6.3`):** Hit the classical transform floor (`51–67 kbps`, `1.4×–1.9×` smaller than `Opus 96k`).
5. **`EnCodec-48k` Chunk Hiss & `FlowDec-75m` Speed/Hiss:** `EnCodec-48k` exhibited chunk-boundary hiss; `FlowDec-75m` (`CC-BY-NC`, 48 kHz mono) ran at `2.8×` RT on Blackwell (`63×` slower than `DAC-44k`) with `+4.0 dB` inter-drum hiss on quiet gaps and high `Mel-FD` (`288–302` in Table 5.2A).
6. **`OmniAudio-V7` Mid-Training Defects:** Resolved `DAC nq=0` `+46 dB` silence bias (zero-mute gate), full-band `+5–12 dB` flow hiss (`0–6 kHz` cosine crossover taper), and mono speech scalar-gate leak (`-0.072 PQ` → independent M/S energy gate).
7. **Unfrozen `DAC-44k` Encoder+Decoder E2E Probe (900 Steps):** Even with frozen `RVQ` codebooks, unfreezing `DAC`'s continuous encoder (`76.41M`) under variable-depth `STE` collapsed to constant single-index codes (`10.10 → 0.08 kbps`, unseen `PQ 6.3039 → 5.8394`).
8. **2-Step Audio Waveform Rollout Fine-Tuning (`rollout_w = 0.5`):** Training loss fell across Epochs 1–3 (`3.021 → 2.964`) while unseen `Audiobox PQ` regressed `-0.17` to `-0.42` on 5/5 clips; halted at Epoch 3. Also documented: `Learned VBR v2` (`423K`) trades `MR-STFT` (`+149.45%`) and `Side` (`+67.72%`) against `CBR` (§5.2).

### 6.3 Video Compression & Systems Dead Ends (8 Iterations)
1. **Classical `libsvtav1` Category Routing & From-Scratch `OmniVideo-N1/N2` (`5.66M–27.8M`):** Capped at `30.3 dB` with BF16 warping instability; replaced with Microsoft `DCVC-UF`.
2. **`DCVC-UF HT-S` Alternating Paused-Frame Smearing & `BF16/TF32` Entropy Mismatches:** Uneven 8-frame loss weights in `HT-S` caused `-4` to `-6 dB` alternating paused-frame dips, and `BF16`/`TF32` arithmetic caused `2,678`/`117` entropy mismatches; upgrading to `HT-L` (`120.54M`) and FP32-pinned causal loops resolved both.
3. **Production Video Pipeline Bugs:** Fixed BF16 weight darkening (`-2.6/255`), double `ffmpeg` TV/PC range conversion (`+9.5 dB` `PSNR`), silent `1920px` 4K downscaling, and OpenCV BT.601 vs. ITU-R BT.709 color-matrix evaluation drift (`39.00 dB` `PSNR` error on `UVG Beauty`).
4. **Chunk-Wide Flat-Histogram `v4` Entropy Penalty:** `v4` sparse 4×4 `rANS` forfeited `21%–30%` bitrate, causing `V5.4 (v4)` to lose 6/6 to Clean Stock and 5/6 to `VVC medium LD` / `DCVC-RT`. Solved by shipped `PGV5` (`OVY5` / `v5`) with mandatory FP32 causal pinning (FP16/BF16 probes failed with `3,828` / `37,548` mismatches; §5.3).
5. **Recursive Video Refiner Drift & Standard RD Regression:** 49-frame 720p testing exposed `-1.7 dB` IIR drift in recursive `V5`; non-recursive `RefinerV5.2` eliminated drift (`0.0 dB`), but `UVG`/`MCL-JCV` ablation showed it regressed 5/6 BD-Rate metrics, leading us to set `refiner=None` by default.
6. **1-Chunk Video Fine-Tune Bitrate Bloat (`+50%–73%`):** `feature_adaptor_m` (`18.96M`) only executes on Chunks `1..N`, receiving `0.0000` gradient on 9-frame clips; solved via 3-chunk (`25`-frame) unrolling (`OmniVideo-V5.4`).
7. **Unseen `MCL-JCV` Rate Inflation & 96f 30 fps Temporal `CVVDP` Flicker:** Full-rigor 96-frame evaluation exposed (a) `+88.36%` to `+132.69%` 30 fps `ColorVideoVDP` temporal flicker across all tested neural codecs vs. `VVC medium LD`, and (b) `4.4×` rate over-allocation at `q = 12` on strictly-unseen `videoSRC05`, revealing `UVG` checkpoint-selection overfitting (§5.3, §8).
8. **Metadata, Streaming & Evaluation Traps:** Fixed Display P3 `ICC` stripping, RGBA straight-alpha washout (`33×` lower RGB bias), Safari `<audio>` A/B drift (Web Audio `AudioBufferSourceNode`), `19.25 GiB → 1.87 GiB` long-track audio VRAM OOM, cross-machine CUDA-vs-MPS `Audiobox PQ` drift (`+0.0216`), and deleted the uncalibrated `odaq_mushra_proxy` heuristic.

---

## 7. Runtime Manifest, Artifact Manifest & Compute Budget

### 7.1 Full 3-Modality Video Assembly & Unified `.omni` Container

```mermaid
flowchart LR
    VIN["Input Video (.mp4 / .mov)\nFrames + Stereo Soundtrack + BT.2020/HDR"] --> SPLIT["Demuxer"]
    SPLIT -->|"Keyframes (GOP I-Frames)"| IMG["OmniImage-V5.5 (18.55M)\nUnfrozen PULSE-L, refiner=None\nC++ MLCodec_extensions_cpp rANS"]
    SPLIT -->|"Inter-Frame 8-Frame Chunks"| VID["OmniVideo-V5.4 (120.54M)\n3-Chunk 25f DCVC-UF HT-L, refiner=None\nPGV5 (OVY5/v5) Gaussian Rust rANS"]
    SPLIT -->|"48 kHz Stereo Soundtrack"| AUD["OmniAudio-V7\nDAC-44k + BiHierPrior + StereoFlow\nPG01 Exact-Integer Rust rANS"]
    IMG --> MUX["Single Unified .omni Container\n(msgpack + zstd + CRC32 + Seek Index)"]
    VID --> MUX
    AUD --> MUX
```

OmniCodec packages all three modalities into one self-describing `.omni` binary container (`omnicodec/container.py`, `msgpack` + `zstd` + IEEE `CRC32`; IANA MIME submission `application/vnd.omnicodec.omni`, Ticket `IANA #1499931`, [`docs/OMNI_FORMAT_SPEC.md`](../docs/OMNI_FORMAT_SPEC.md)) preserving Display P3 / Adobe RGB / Camera RGB `ICC` profiles, straight RGBA alpha, upright `EXIF 1–8`, Apple HDR Gain Maps, and Dolby Vision / HDR10 metadata with zero media-category routers and unified 3-knob presets (`omnicodec/presets.py`).

### 7.2 Cross-Platform Zero-PyTorch Runtime Manifest & Parity Disclosures

All file sizes below use consistent **decimal megabytes (`1 MB = 10^6 bytes`)** reconciled directly against `models/exported_decoders/omni_runtime_manifest.json` (`omni-runtime-v3.1.0`, `2026-12-23T11:42Z`), `omnicodec/export/export_decoders.py`, `adapters/native_player/decode_standalone.py`, `apps/omni_player/`, and `web_player/`:

- **Entropy Sidecars:** `pulse_entropy_tables.bin.zst` (**`OMPE`**, `1.74 MB` / `1,739,924 B`, 64-bank `MetaPrior` + CDF tables) and `video_dcvc_uf_tables.bin.zst` (**`OMVT`**, `0.12 MB` / `122,363 B`).
- **Images (`OmniImage-V5.5`):**
  - *Decoder (`4.93M` = `image_pulse_decoder` + `em_step1` + `em_step2`, plus `1.74 MB` `OMPE`):* **`11.76 MB` FP16** (`11,763,913 B`), **`21.59 MB` FP32** (`21,586,996 B`; `95.05 dB` E2E `PSNR`, `max_px_err = 1`), and **`6.98 MB` INT8** (`6,982,560 B`). `image_pulse_em_step2` dynamic INT8 fails strict scalar parity (`29.25 dB`), so production runtimes use FP16/FP32. All three decoder ONNX graphs pass `webgpu_ops_verified = true` and decode `.omni` photos 100% client-side in WebGPU (`1.49 s` warm / `2.84 s` cold) and in desktop `OmniPlayer`.
  - *Client-Side WebGPU / Desktop Offline Encoder (`image_pulse_encoder`, `12.79M`):* **`25.72 MB` FP16** (`25,715,915 B`) / **`51.24 MB` FP32** (`51,237,169 B`), paired with pure-JS `PulseRansEncoder` / `MPRI v2` / `.omni` packing (`web_player/pulse_rans.js`, `0.0` bit-exact `rANS` diff vs. C++). *Parity disclosure:* FP32 passes at `142.44 dB` (`max_abs = 2.55e-5`), whereas FP16 achieves `70.47 dB` `PSNR` with `max_abs = 1.0` on rounded integer symbols. Wide-gamut `ICC`, Apple HDR Gain Maps, and non-opaque RGBA alpha images are automatically guarded from Canvas 2D sRGB stripping in `/studio` and routed to the server encoder (`evan1liu/omnicodec-studio` direct Hugging Face `ZeroGPU` CORS).
- **Audio (`OmniAudio-V7`, `85.27M` total decoder parameters):** `54.09M` `DAC-44k` decoder + `23.18M` `BiHierAudioPriorV7` + `8.00M` `OmniStereoFlowV7` *(note: `7.10M` Prior output-head parameters were registered as buffers in the ONNX export wrapper, causing raw `sum(p.numel())` in the manifest to report `16.08M` for the Prior)*. Exported sizes: **`171.39 MB` FP16** (`DAC-44k` alone `108.66 MB`) / **`342.01 MB` FP32** / **`202.99 MB` INT8** (`omni_audio_v7_vbr_router.pt` research router: `1.71 MB`). *Disclosures:* (1) `audio_v7_dac_decoder` CoreML `.mlpackage` measures `27.06 dB` `PSNR` (`passed = false`), so macOS CLI uses ONNX CPU/FP32 (`146.56 dB` FP32 / `91.25 dB` FP16); (2) browser decoding intentionally forces `audio_v7_prior` onto WASM FP32 (`forceWasm = true`) to guarantee exact `PG01` `rANS` determinism (`0 / 7,805` mismatches, `148.76 dB` `PSNR`); (3) browser `decodeOav7` (`web_player/omni_decoder.js`) omits the optional `0–6 kHz` `audio_v7_stereo_flow` post-filter applied in Python and `decode_standalone.py`.
- **Video (`OmniVideo-V5.4`, `103.78M` default decoder; `106.58M` including opt-in `2.80M` refiner):** **`214.47 MB` FP16 / `427.45 MB` FP32 / `110.63 MB` INT8** (including `0.12 MB` `OMVT` and opt-in refiner). Zero-PyTorch ONNX FP32 achieves `89.92 dB` mean `PSNR` (`min 86.98 dB`, `max_px_err = 1`) and FP16 achieves `66.93 dB`. `omnicodec/export/export_decoders.py` exports the 4-step causal `v5` (`OVY5` / `PGV5`) prior wrappers (`OmniVideoDCVCUFPriorV5CommonWrapper`, `AdaptorWrapper`, `SpatialWrapper`), decoded across Python, `adapters/native_player/audio_video_numpy.py`, `adapters/native_player/decode_standalone.py`, `web_player/constriction_rans.js`, `web_player/omni_decoder.js`, and desktop `OmniPlayer` (`apps/omni_player/`) alongside full `v4` backwards compatibility (`video_dcvc_uf_prior` INT8 fails strict parity at `35.94 dB` and is not used).

### 7.3 Reproducible Benchmark & Code Artifact Manifest

Every script, JSON result log, runtime module, and desktop/web player component cited in this report is verified on disk:

| Artifact Category | Verified Repository Paths | Role / Coverage |
| :--- | :--- | :--- |
| **Primary Image Benchmark** | `benchmarks/eval_neural_baselines_img_audio.py`, `benchmarks/results_standard_2026/image_fullres_neural_baselines.json` | Native full-resolution `Kodak24` (`N=24`) + `CLIC2021_valid` (`N=41`) across 8 codecs (`V5.5`, `PULSE-L`, `MS-ILLM`, `mbt2018_mean`, `VVC` Intra, `AVIF`, `JXL`, `WebP`) |
| **Primary Audio Benchmark** | `benchmarks/eval_neural_baselines_img_audio.py`, `benchmarks/eval_xhe_aac_mac.py`, `benchmarks/results_standard_2026/audio_neural_baselines.json`, `benchmarks/results_standard_2026/audio_xhe_aac_mac.json` | Single-machine macOS (`ref_PQ=6.2699`, `N=30` Set B) across 14 curves (`V7` Heur/VBRv2/CBR, `EnCodec 48k`, `Mimi`, `NDAC-75`, `FlowDec-75m`, `Raw DAC-44k`, `Opus`, `HE-AAC v2`, `xHE-AAC`) |
| **Primary Video Benchmark** | `benchmarks/eval_video_fullrigor_baselines.py`, `benchmarks/results_standard_2026/video_fullrigor_vvc_medium_neural.json` | Exact ITU-R BT.709, full 96f `ColorVideoVDP`, native 1080p `TOPIQ`/`SSIM`/`LPIPS`, 5-pt curves across 12 codecs (`V5.4 v4`/`v5`, Clean Stock, `DCVC-RT`, `VVC medium` LD/RA, `SVT-AV1`, `x265`) + Part C `PG01` audit |
| **Supporting Ablations & Audits** | `benchmarks/standard_rd_benchmarks.py`, `benchmarks/eval_vvc_intra.py`, `benchmarks/eval_vvc_video_uvg.py`, `benchmarks/eval_video_uvg_mcl.py`, `benchmarks/stress_audit_1000_colab.py`, `benchmarks/forensic_qc_all_modalities.py`, `benchmarks/forensic100`, `benchmarks/human_judges_2026.py`, `benchmarks/results_standard_2026/image_v55_targeted.json`, `benchmarks/results_standard_2026/audio_matched_rate.json`, `benchmarks/results_standard_2026/mushra_10item_objective.json`, `benchmarks/results_standard_2026/video_uvg_mcl_ablation.json`, `benchmarks/results_standard_2026/video_grad_probe_local.json` | `V5.4 → V5.5` image sweep, Set A audio, MUSHRA 10-item objective check, 1/2/3-chunk video gradient/unroll proof, `RefinerV5.2` ablation, 2,190-scenario stress audit, 336 forensic criteria |
| **Production Codecs & Entropy Coders** | `omnicodec/codecs/image_photo.py`, `omnicodec/neural/image_v5_pulse_roi.py`, `omnicodec/neural/audio_v7_codec.py`, `omnicodec/neural/audio_v7_prior.py`, `omnicodec/codecs/video.py`, `omnicodec/neural/video_dcvc_uf.py`, `omnicodec/neural/video_rans.py`, `omnicodec/container.py`, `omnicodec/presets.py`, `tests/test_video_dcvc_uf.py` | `OmniImage-V5.5`, `OmniAudio-V7` (`PG01`), `OmniVideo-V5.4` (`PGV5`/`OVY5` `v5` + `v4` compat), `.omni` container, 3-knob presets, cross-hardware `rANS` tests |
| **Training Scripts** | `training/train_pulse_e2e_human.py`, `training/train_image_v55_sweep.py`, `training/train_audio_v7.py`, `training/train_audio_v7_vbr.py`, `training/train_video_v53_gen.py`, `training/train_video_v54_3chunk.py` | End-to-end `PULSE-L` (`V5.4`/`V5.5`), `BiHierAudioPriorV7` + `OmniStereoFlowV7` + Learned VBR v2, 2-chunk `V5.3` and 3-chunk `V5.4` video training |
| **Desktop, Standalone & Web Runtimes** | `apps/omni_player/README.md`, `apps/omni_player/src-tauri/tauri.conf.json`, `adapters/native_player/decode_standalone.py`, `adapters/native_player/audio_video_numpy.py`, `adapters/native_player/pulse_entropy_numpy.py`, `adapters/native_player/omni-play`, `omnicodec/export/export_decoders.py`, `models/exported_decoders/omni_runtime_manifest.json`, `web_player/omni_decoder.js`, `web_player/pulse_rans.js`, `web_player/constriction_rans.js`, `docs/OMNI_FORMAT_SPEC.md`, `eval_blind_suites/manifest.json`, `eval_blind_suites/results.json` | Native Tauri v2 `OmniPlayer` (macOS `.dmg` + Windows `.exe`/`.msi`), zero-PyTorch CLI decoder, ONNX export & manifest, browser WebGPU/WASM `v4`/`v5` decoders, `.omni` IANA spec, blind-eval logs |

### 7.4 Compute Budget & Runtime Latency Summary

| Component / Benchmark | Training Hardware & Schedule | Measured Encode / Decode Speed (Verified Repo Runs) |
| :--- | :--- | :--- |
| **`OmniImage-V5.4 → V5.5`** (`18.55M` trainable `PULSE-L`) | Single GPU (`train_pulse_e2e_human.py` `8,000` steps, `batch 8`, `512px`, `~2.2 hr/arm`; `V5.5` `1,600` steps `1024px+` + 16-iter `MetaPrior` on `3,500` images) | GPU decode `14–29 ms` (`Kodak24`); GPU encode `0.14 s` (`7.2 MP`) / `0.24 s` (`12.2 MP`); browser WebGPU `.omni` decode `1.49 s` warm / `2.84 s` cold |
| **`OmniAudio-V7`** (`23.18M` Prior + `8.00M` Flow + `423K` VBR v2) | Single Blackwell RTX PRO 6000 (`train_audio_v7.py`: `10,000` clips, up to `55` Prior / `65` Flow epochs, `<=8.5 hr` cap; `VBR v2` `train_audio_v7_vbr.py`) | GPU `OmniStereoFlowV7`: `36–38×` real-time (RT); `DAC-44k` Blackwell: `177×` RT; single-machine macOS Set B full benchmark (`audio_neural_baselines.json`): `11,182.2 s` total across 14 curves |
| **`OmniVideo-V5.4`** (`120.54M` `DCVC-UF HT-L`, 3-chunk `25f` + `PGV5`) | Single GPU (`train_video_v54_3chunk.py`: `1,600` steps, `batch 4`, `crop 256`, `2,032` clips; 100-step 3-chunk probe `205.9 s`, `3.98 GB` VRAM on L4) | Shipped `PGV5` (`OVY5` / `v5`) 1080p chunk entropy coding: **`43.1 ms` encode / `100.0 ms` decode**; classical `VVC --preset medium` LD (`MCL-JCV` 96f 1080p): `216.6–1,120.4 s` enc / `0.68–2.73 s` dec |

---

## 8. Limitations and Future Work

1. **Video Temporal Flicker, Bidirectional Lookahead & `MCL-JCV` Generalization:** Full-rigor 96-frame evaluation revealed three open video bottlenecks: (a) **96-frame 30 fps `ColorVideoVDP` temporal flicker** (`+88.36%` `V5.4 v5`, `+95.16%` Stock `DCVC-UF`, `+132.69%` `DCVC-RT` vs. `VVC medium LD`), requiring explicit multi-chunk temporal-flicker regularization across chunk boundaries; (b) **32-frame bidirectional `VVC --preset medium RA` dominance** (beating every tested low-delay neural codec 6/6), requiring bidirectional neural B-frame architectures to close the `-26%` to `-45%` lookahead gap; and (c) **strictly-unseen `MCL-JCV` generalization** (`4.4×` rate over-allocation at `q = 12` on `videoSRC05`, losing 5/6 even with `v5`), requiring validation splits strictly disjoint from `UVG`, tighter rate-floor control during perceptual fine-tuning, and completing GPU evaluation across all 15–30 `MCL-JCV` sequences and HEVC Class B–E once additional compute budget is available (plus full `UVG` `DCVC-FM` coverage and decoupled single-factor ablations for `V5.4 → V5.5` and `V5.3 → V5.4`).
2. **Image & Audio Perceptual–Distortion Gaps:** In images (§5.1), `OmniImage-V5.5` still trails Meta `MS-ILLM` on `LPIPS` (`+2.30% / +6.18%`) and `CVVDP ppd=60` (`+9.36% / +1.77%`), trails `VVC` Intra on `PSNR`/`SSIM`/`CVVDP` and `mbt2018_mean` on `PSNR`/`SSIM`, and has an elevated `qp = 0` rate floor (`0.21–0.26 bpp`) that omits `<0.15 bpp` operation; extending `VVC` Intra on `CLIC2021_valid` to `0.75–1.00 bpp` would also widen high-rate overlap. In audio (§5.2), `Kyutai Mimi` outperforms `V7 CBR` on sub-5 kbps `Audiobox PQ`, `xHE-AAC` and `HE-AAC v2` strictly dominate high-rate waveform fidelity (`SI-SDR`, `xHE-AAC` `FAD`/`MR-STFT`/`Mel-FD`), `EnCodec 24.3k` leads peak `SI-SDR` and `Mel-FD`, `FlowDec-75m` was evaluated at its single flagship `nq = 10` operating point (`nq = 4, 6, 8` multi-rate curves remain future work), and `Learned VBR v2` regresses `MR-STFT` and `Side` correlation vs. `CBR` and Heuristic VBR.
3. **Multi-Observer Subjective Studies:** Table 5.4 consists solely of `N = 1` author pilot trials on pre-`V5.5` image and pre-`V5.4` video checkpoints. Completing the live `N >= 15` multi-listener ITU-R BS.1534 MUSHRA study (`/mushra`) for `OmniAudio-V7` and running naïve multi-observer visual studies on `OmniImage-V5.5` and `OmniVideo-V5.4` (`v5`) remain essential.
4. **Runtime Parity & Architectural Unification:** Fixing `audio_v7_dac_decoder` CoreML parity (`27.06 dB`), wiring optional `0–6 kHz` `audio_v7_stereo_flow` into browser `decodeOav7`, and unifying OmniCodec's three MIT-licensed backbones remain direct engineering priorities.

---

## 9. Conclusion

OmniCodec demonstrates that disciplined single-GPU fine-tuning, phase-guarded exact-integer cross-hardware entropy coding, and rigorous full-resolution/single-machine evaluation yield verifiable improvements while clarifying exact performance boundaries across all three media modalities:
- **Images (`OmniImage-V5.5`, `18.55M` trainable `PULSE-L`, `refiner=None`):** Achieves **14/14 native full-resolution BD-Rate wins** over Stock `PULSE-L` (`Kodak24` `-14.40%` `TOPIQ`, `-6.42%` `CVVDP60`, `-4.39%` `DISTS`, `-2.96%` `PSNR`; `CLIC2021_valid` `-15.83%` `TOPIQ`, `-10.24%` `CVVDP60`, `-6.35%` `PSNR`, `-1.17%` `LPIPS`), beats `JPEG XL` and `WebP` 14/14, beats `AVIF` 4/5 overlapping on `CLIC2021` (losing `Kodak24` `PSNR`/`CVVDP`), beats `MS-ILLM` 5/7 (losing `LPIPS` & `CVVDP60`), and—once `384×384` warping is removed—beats `VVC` Intra on `TOPIQ` (`-14.74% / -21.31%`) and non-overlapping `LPIPS`/`DISTS` while losing `PSNR`, `SSIM`, and `CVVDP` to `VVC` Intra and `PSNR`/`SSIM` to `mbt2018_mean`.
- **Audio (`OmniAudio-V7`, `85.27M` decoder, `PG01` `rANS`):** On single-machine macOS evaluation (`ref_PQ = 6.2699`, `N = 30` Set B), shipping Heuristic VBR (`3.65–8.89 kbps`) outperforms `EnCodec 48k Stereo` (5/5), `NDAC-75 2×`, `Raw DAC-44k` (5/5), `Opus`, and `FlowDec-75m` (`nq = 10` direct operating-point comparison), while `Mimi` leads sub-5 kbps `PQ` (at 12 kHz Nyquist and negative `SI-SDR`), `xHE-AAC` and `HE-AAC v2` dominate high-bitrate waveform/spectral fidelity, `EnCodec 24.3k` leads peak `SI-SDR`/`Mel-FD`, and `Learned VBR v2` trades `MR-STFT`/`Side` against `CBR`.
- **Video (`OmniVideo-V5.4`, `120.54M` 3-chunk `25f` `DCVC-UF HT-L`, `refiner=None`, shipped `PGV5`/`OVY5` `v5` `rANS`):** Resolving 1-chunk `feature_adaptor_m` gradient starvation (`0.0000 → 0.6018 → 0.7810`) and replacing `v4` flat histograms with FP32-pinned `PGV5` (`OVY5` / `v5`) quantized per-element Gaussian `rANS` (`-25.09%` to `-30.61%` real P-chunk savings, `0.0` pixel diff, `0` MPS↔CPU/NumPy/JS mismatches) turns `v4`'s losses on full-rigor exact-BT.709 `UVG` into **6/6 wins over `DCVC-RT`**, **4/4 perceptual wins over Clean `Stock DCVC-UF + Native-Intra`**, and **5/6 wins over `VVC --preset medium LD`, `SVT-AV1 LD`, and `x265 medium`**, while honestly exposing 96-frame 30 fps `ColorVideoVDP` temporal flicker, 32-frame `VVC medium RA` dominance, and `MCL-JCV` `videoSRC05` rate inflation as concrete targets for future work.

---

## References

1. J. Ballé, D. Minnen, S. Singh, S. J. Hwang, and N. Johnston. *Variational Image Compression with a Scale Hyperprior.* ICLR, 2018.
2. D. Minnen, J. Ballé, and G. Toderici. *Joint Autoregressive and Hierarchical Priors for Learned Image Compression (`mbt2018`).* NeurIPS, 2018.
3. Y. Blau and T. Michaeli. *The Perception–Distortion Tradeoff.* IEEE/CVF CVPR, 2018.
4. Y. Blau and T. Michaeli. *Rethinking Lossy Compression: The Rate–Distortion–Perception Tradeoff.* ICML, 2019.
5. A. Défossez, J. Copet, G. Synnaeve, and Y. Adi. *High Fidelity Neural Audio Compression (`EnCodec`).* TMLR, 2023.
6. R. Kumar, P. Seetharaman, A. Luebs, I. Kumar, and K. Kumar. *High-Fidelity Audio Compression with Improved RVQGAN (Descript Audio Codec).* NeurIPS (Spotlight), 2023 (`arXiv:2306.06546`).
7. X. Liu, C. Gong, and Q. Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR, 2023.
8. M. Kümmerer, M. Bethge, and T. S. A. Wallis. *DeepGaze III: Modeling Free-Viewing Human Scanpaths with Deep Learning.* Journal of Vision, 2022.
9. R. K. Mantiuk et al. *ColorVideoVDP: A Visual Difference Predictor for Image, Video and Display Distortions.* ACM Transactions on Graphics (SIGGRAPH), 2024.
10. C. Chen, J. Mo, J. Hou, H. Wu, L. Liao, W. Sun, Q. Yan, and W. Lin. *TOPIQ: A Top-Down Approach from Semantics to Distortions for Image Quality Assessment.* IEEE TIP, 2024.
11. A. Tjandra, Y.-C. Wu, B. Guo, J. Hoffman, B. Ellis, A. Vyas, B. Shi, S. Chen, M. Le, N. Zacharov, C. Wood, A. Lee, and W.-N. Hsu. *Meta Audiobox Aesthetics: Unified Automatic Quality Assessment for Speech, Music, and Sound.* Meta FAIR, 2025 (`arXiv:2502.05139`).
12. Z. Jia, T. Zhang, Z. Zheng, W. Xie, J. Li, B. Li, H. Li, and Y. Lu. *PULSE: Unlocking Practical Image Compression on Single-Thread CPU.* USTC & Microsoft Research Asia, September 2026 (`arXiv:2609.18602`, `microsoft/GenCodec`).
13. J. Li, W. Xie, Z. Jia, B. Li, Z. Guo, X. Zhang, and Y. Lu. *Ultra-Fast Neural Video Compression (`DCVC-UF`).* IEEE/CVF CVPR, 2026 (`arXiv:2606.04410`, `microsoft/DCVC`).
14. ASLP-Lab (Northwestern Polytechnical University). *OmniCodec: Low Frame Rate Universal Audio Codec with Semantic–Acoustic Disentanglement.* March 2026 (`arXiv:2603.20638`, `github.com/ASLP-lab/OmniCodec`). *(Cited explicitly for naming disambiguation; unrelated audio-only codec.)*
15. Y. Chae, W. Choi, Y. Takida, J. Koo, Y. Ikemiya, Z. Zhong, K. W. Cheuk, M. A. Martínez-Ramírez, K. Lee, W.-H. Liao, and Y. Mitsufuji. *Variable Bitrate Residual Vector Quantization for Audio Coding (`VRVQ`).* NeurIPS ML Compression Workshop 2024 / IEEE ICASSP 2025 (`arXiv:2410.06016`).
16. J. Li, B. Li, and Y. Lu. *Neural Video Compression with Feature Modulation (`DCVC-FM`).* IEEE/CVF CVPR, 2024.
17. Z. Jia, B. Li, J. Li, W. Xie, L. Qi, H. Li, and Y. Lu. *Towards Practical Real-Time Neural Video Compression (`DCVC-RT`).* IEEE/CVF CVPR, 2025.
18. S. Welker, M. Le, R. T. Q. Chen, W.-N. Hsu, T. Gerkmann, A. Richard, and Y.-C. Wu. *FlowDec: A Flow-Based Full-Band General Audio Codec with High Perceptual Quality.* ICLR, 2025 (`arXiv:2503.01485`).
19. A. Défossez, L. Mazaré, M. Orsini, A. Royer, P. Pérez, H. Jégou, E. Grave, and N. Zeghidour. *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue (`Mimi` Audio Codec).* Kyutai, 2024 (`arXiv:2410.00037`).
20. OpenMOSS Team. *MOSS-Audio-Tokenizer: Unified Neural Audio Tokenization for Speech and General Audio.* OpenMOSS, 2026.
21. M. J. Muckley, A. El-Nouby, K. Ullrich, H. Jégou, and J. Verbeek. *Improving Statistical Fidelity for Neural Image Compression with Implicit Local Likelihood Models (`MS-ILLM`).* ICML, 2023.
22. R. Bamler. *Understanding Entropy Coding With Asymmetric Numeral Systems (ANS): A Statistician's Perspective (`constriction`).* `arXiv:2201.01741`, 2022.
23. J. Duda. *Asymmetric Numeral Systems: Entropy Coding Combining Speed of Huffman Coding with Compression Rate of Arithmetic Coding.* `arXiv:1311.2540`, 2013.
24. N. Vyas, D. Morwani, R. Zhao, I. Shapira, D. Brandfonbrener, L. Janson, and S. Kakade. *SOAP: Improving and Stabilizing Shampoo Using Adam for Language Modeling.* ICLR, 2025 (`arXiv:2409.11321`).
25. M. Oquab, T. Darcet, T. Moutakanni, H. Vo, M. Szafraniec, V. Khalidov, P. Fernandez, D. Haziza, F. Massa, A. El-Nouby, et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR, 2024.
26. R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (`LPIPS`).* IEEE/CVF CVPR, 2018.
27. K. Ding, K. Ma, S. Wang, and E. P. Simoncelli. *Image Quality Assessment: Unifying Structure and Texture Similarity (`DISTS`).* IEEE TPAMI, 2020.
28. Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity (`SSIM`).* IEEE TIP, 2004.
29. J. Gu, H. Cai, H. Chen, X. Ye, J. Ren, and C. Dong. *PIPAL: A Large-Scale Image Quality Assessment Dataset for Perceptual Image Restoration.* ECCV, 2020.
30. Y. Wu, K. Chen, T. Zhang, Y. Hui, T. Berg-Kirkpatrick, and S. Dubnov. *Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation (`CLAP`).* IEEE ICASSP, 2023.
31. K. Kilgour, M. Zuluaga, D. Roblek, and M. Sharifi. *Fréchet Audio Distance: A Metric for Evaluating Music Enhancement Algorithms (`FAD`).* Interspeech, 2019.
32. J. Le Roux, S. Wisdom, H. Erdogan, and J. R. Hershey. *SDR — Half-Baked or Well Done? (`SI-SDR`).* IEEE ICASSP, 2019.
33. G. Bjøntegaard. *Calculation of Average PSNR Differences between RD-Curves (`BD-Rate`).* ITU-T VCEG-M33, 2001.
34. B. Bross, Y.-K. Wang, Y. Ye, S. Liu, J. Chen, G. J. Sullivan, and J.-R. Ohm. *Overview of the Versatile Video Coding (`VVC`) Standard and Its Applications.* IEEE TCSVT, 2021.
35. J.-M. Valin, K. Vos, and T. Terriberry. *Definition of the Opus Audio Codec.* IETF RFC 6716, 2012.
36. A. Mercat, M. Viitanen, and J. Vanne. *UVG Dataset: 50/120fps 4K Sequences for Video Codec Analysis and Development.* ACM MMSys, 2020.
37. H. Wang, W. Gan, S. Hu, J. Y. Lin, L. Jin, L. Song, P. Wang, I. Katsavounidis, A. Aaron, and C.-C. J. Kuo. *MCL-JCV: A JND-Based H.264/AVC Video Quality Assessment Dataset.* IEEE ICIP, 2016.
38. International Telecommunication Union (ITU-R). *Recommendation BS.1534-3: Method for the Subjective Assessment of Intermediate Quality Level of Audio Systems (`MUSHRA`).* 2015.
39. J. Bégaint, F. Racapé, S. Feltman, and A. Pushparaja. *CompressAI: A PyTorch Library and Evaluation Platform for End-to-End Compression Research.* `arXiv:2011.03029`, 2020.
40. A. Wieckowski, J. Brandenburg, T. Hinz, C. Bartnik, V. George, G. Hege, C. Helmrich, A. Henkel, C. Lehmann, C. Stoffers, I. Zupancic, B. Bross, and D. Marpe. *VVenC: An Open and Optimized VVC Encoder Implementation.* IEEE ICIP, 2021.

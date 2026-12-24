# PhaseGuard: Zero-Retraining Cross-Hardware Deterministic Neural Entropy Coding via Phase-Guarded Quantization Trailers

**Evan Liu**  
*Independent Researcher — University of Wisconsin–Madison*  
*December 2026*

---

## Abstract

Floating-point non-determinism across heterogeneous hardware blocks interoperable deployment of neural media codecs. When encoder and decoder neural entropy priors run on distinct backends (CUDA, Apple Silicon MPS, x86-64/ARM64 CPU, ONNX Runtime, or browser WebAssembly), IEEE-754 FP32 discrepancies of $10^{-4}$ can flip a single probability-bin assignment, triggering catastrophic range Asymmetric Numeral Systems (`rANS`) desynchronization across tens of thousands of symbols. Prior remedies impose a three-way trade-off: integerizing or post-training quantizing (PTQ) the entropy model (requiring calibration corpora and backend-specific integer kernels), discarding per-element priors (`18%–30%` bitrate loss), or transmitting per-element coordinate overrides (`CIT`) at heavy side-information overhead.

We introduce **PhaseGuard**, a **zero-retraining**, encoder-only mechanism equipping unmodified pretrained FP32 entropy priors with provable cross-hardware determinism via compact group phase-alignment trailers. We instantiate PhaseGuard for continuous scalar priors (**`PGV5`/`OVY5`**: log-scale bins, centered dyadic zig-zag phases, sparse delta-coded overrides) and categorical simplex priors (**`PG01`**: tail-collapsed exact-integer PMFs, adaptive margins, max-clearance fallback). Whenever runtime divergence remains strictly below margin $\delta$, both guarantee bit-exact CDF parity across Python, Rust, NumPy, and JS/WASM decoders without altering weights or architectures. We also derive a closed-form occupancy model predicting override onset via $2\delta G$ and isolate a $5{,}483\times$–$8{,}225\times$ pre-memory `uint8` keyframe rounding amplification in stateful video decoders.

Across three modalities—unmodified `CompressAI mbt2018_mean` (`144` Kodak24 bitstreams, `51.90M` symbols), 1080p `DCVC-UF HT-L` (`46` CUDA$\to$CPU chunks: 1 full 96f `Beauty QP=36` + 34 Chunk-0 checks, `96.09M` elements), and 48 kHz stereo `BiHierAudioPriorV7` (`60` real CUDA$\to$CPU clip-QPs, `224,403` rows / `229.8M` entries; `410,663` symbols across 4 QPs)—PhaseGuard yields **zero mismatches** (`0/239` tested streams/chunks vs. `15%–100%` unguarded) at `+1.91%`, `+3.04%` (`+1.49%` at `QP=60`), and `+3.00%` (`+1.82%` at `q=55`) mean overhead. Against per-element `CIT` (`K=1`) at identical $\delta=0.002$, group phase alignment (`K=256`) cuts trailers by **`-80.5%`** on Kodak24 and **`4.72×–6.33×`** (`-71.3%` to `-84.0%`) on 1080p video—beating coordinate-indexed `CIT`'s active-element Shannon lower bound by **`2.31×–3.24×`**—and achieves `max_abs=1/255` (`92.77–96.56 dB`) video parity (up to `1080p`) and `0/3,897`-mismatch audio parity across PyTorch CPU, standalone ONNX Runtime FP32, and Node.js WASM.

---

## 1. Introduction

Learned image, audio, and video codecs [1, 2, 17, 19, 22] increasingly rival classical transform standards across rate–distortion and perceptual metrics. Yet cross-platform deployment—encoding on cloud CUDA GPUs while decoding on x86-64/ARM64 CPUs, standalone ONNX Runtime (`ORT`) binaries, or browser WebAssembly (`WASM`)—exposes a fatal numerical fragility. Unlike integer-defined `CABAC`, neural codecs predict per-element probability parameters (Gaussian scales $\sigma_i$ or categorical PMFs $p_i\in\Delta^{V-1}$) via floating-point networks executed independently at encoder and decoder.

Even with identical FP32 weights and deterministic kernels (`allow_tf32=False`), FMA contraction, convolution tiling, and reduction-order differences induce divergences of $1.4\times 10^{-4}$ to $3.6\times 10^{-4}$ in normalized quantization-bin coordinates (§4). Because `rANS` [15, 16] couples all symbols into one integer state, a single 1-bin flip permanently desynchronizes the remaining stream (`~36,920` symbols in a 1080p chunk; §4.5). On unmodified `CompressAI mbt2018_mean` [2, 14] (CUDA$\to$CPU FP32, `Kodak24`), native C++ `rANS` fails on **`106/144` (`73.61%`)** bitstreams (`97` NaN/Inf + `9` finite desyncs), while unguarded `g128` and `g64` scale grids fail on **`72/144` (`50.0%`)** and **`37/144` (`25.7%`)** (§4.2).

Prior remedies span a three-way landscape:
1. **Integerization, PTQ, & Architecture Redesign:** Integer-only training [3, 4], calibration-based post-training quantization (`PTQ`) [5, 7, 9, 10, 11], and integerized or hyperprior-transmitted codecs (`DCVC-RT` [18], `PULSE` [20], `MLVC` [13], `JPEG AI` [29], `Cool-Chic` [30]) avoid trailers (`0%–1.5%` BD-rate cost), but require retraining, calibration sets, weight modification, or bit-exact integer GEMM kernels unsupported across standard `WASM`/ONNX/CoreML runtimes. (Conversely, dropping per-element priors for flat empirical histograms forfeits `18%–30%` bitrate; §4.3.)
2. **Per-Element Calibration Overrides (`CIT`):** Tian et al. [8] proposed training-free Calibration Information Transmitting (`CIT`), flagging boundary-prone parameters at the encoder and sending their coordinates/overrides. Without phase alignment (`K=1`), signaling every boundary coordinate scales with active density and $\delta$, adding `+8.44%` mean overhead (`+5.08%` with tight varint+1bit coding) on `Kodak24` and `+18.2%–50.0%` on 1080p video $y$-streams (§4.2–§4.3).
3. **Group Phase Alignment (`PhaseGuard`):** Our key observation is that cross-hardware FP32 drift is tiny, merely unaligned with fixed rounding thresholds. Partitioning coordinates into groups of $G$ elements, **PhaseGuard** searches $K=256$ compact phase shifts $\phi_g$ at the encoder to push *every* active element at least $\delta>\epsilon_{\text{hw}}$ clear of rounding boundaries simultaneously, falling back to sparse overrides only on rare dense collisions. Because one compressible phase byte clears hundreds of elements at once, PhaseGuard cuts trailer size `4.7×–6.3×` below `CIT` and `2.7×–3.5×` below `CIT`'s per-element Shannon lower bound (Figure 1).

We make four falsifiable contributions:
1. **Zero-Retraining `PGV5` (`OVY5`) & `PG01` (§3.1–§3.2):** Group phase-guarded trailers for continuous scalar priors (`PGV5`: log-scale bins, centered dyadic zig-zag phases $\Delta_\phi=7/2048$, exact 24-bit integer Gaussian weights, sparse overrides) and categorical simplex priors (`PG01`: tail-collapsed exact-integer PMFs, adaptive margins, max-clearance fallback), sufficiency proofs (Theorems 1–2), and a closed-form occupancy model linking override onset to $\lambda=2\delta G$ and spatial sparsity $G_{\text{eff}}\ll G$.
2. **Three-Modality Cross-Hardware Validation & `CIT` Ablation (§4.2–§4.4):** Real CUDA$\to$CPU FP32 verification of **`0/239` failing bitstreams/chunks** (`148.4M+` elements) across `CompressAI mbt2018_mean`, 96f 1080p `DCVC-UF HT-L`, and 48 kHz stereo `BiHierAudioPriorV7` (`224,403` rows / `229.8M` entries, `0/56,302` fallback groups), plus direct `CIT (K=1)` vs. `PGV5 (K=256)` ablations establishing `-71.3%` to `-84.0%` trailer cuts (`2.31×–3.24×` below coordinate-indexed `CIT`'s active-element Shannon bound).
3. **64-Config Sensitivity & Phase-Transition Study (§4.5):** Sweeping `(L,G,δ)` across six perturbation levels confirms `224/224` zero-error compliance for $|\Delta u|\le\delta$, a sharp `~36,920`-symbol cliff above $\delta$ (`160/160`), and an override surge (`0`$\to$`9,404` at $\lambda=20.48$) matching $(1-2\delta)^{G_{\text{eff}}}$ theory.
4. **Pre-Memory Keyframe Rounding Discovery & Multi-Runtime Parity (§3.3, §4.6):** Reproducible isolation of a $5{,}483\times$ (CPU$\leftrightarrow$ORT; $8{,}225\times$ MPS$\leftrightarrow$ORT) rounding amplification where `uint8` keyframe rounding inflates $7.15\times 10^{-7}$ drift to $|\Delta u_{64}|=0.01556>\delta$ (`2,281` errors, `16.64 dB`); unquantized FP32 keyframe handoffs restore `0`-mismatch parity across PyTorch CPU, standalone ORT FP32 (including `1080p` at `92.77 dB`), and Node.js WASM (`93.50–96.56 dB` video; `0/3,897` audio).

---

## 2. Related Work

**Integerization, PTQ, and Cross-Platform Architectures.** Ballé et al. [3] first identified cross-platform floating-point desynchronization and trained integer-only hyperpriors with fixed LUTs; Sun et al. [4] extended fixed-point arithmetic to full image codecs. Removing full retraining, post-training quantization (`PTQ`) pipelines calibrate pretrained FP32 checkpoints on small datasets: He et al. [5] and Koyuncu et al. [7] calibrated static INT8 entropy subnetworks, Shi, Lu, & Ma (`RDO-PTQ`) [9] introduced rate–distortion-aware PTQ, Koyuncu et al. [10] achieved deterministic `W16A16` decoding at `0.5%` BD-rate loss (`7.9%` at `W8A16`), and Zhang (`HAMP-LIC`) [11] proposed Hessian-aware mixed-precision PTQ. For video, Conceição et al. [12] statically quantized Scale-Space Flow hyperpriors, Arunruangsirilert, Sun, & Katto [31] studied mixed-precision FP16/FP32 streaming, and Pärnamaa et al. (`MLVC`) [13] transmitted scale parameters via the hyperprior for NPU portability. Production and standardized codecs—`DCVC-RT` [18], `PULSE` [20] (`INT8`/`INT32` `MPRI v2`), `JPEG AI` (ISO/IEC 6048) [29], and overfitted `Cool-Chic` with integerized `IFCE` [30]—embed deterministic integer arithmetic into the codec architecture. While eliminating trailers, these approaches require calibration data, weight modification, or bit-exact integer kernels absent across portable FP32 `WASM`/ONNX pipelines.

**Per-Element Calibration Information Transmitting (`CIT`).** Closest to PhaseGuard is Tian et al. [8], whose training-free `CIT` flags boundary-prone entropy coordinates at the encoder and transmits their overrides in an auxiliary stream (optionally combined with piecewise-Gaussian training regularization). In our formalism, zero-retraining `CIT` is the $K=1$ ($\phi_g\equiv 0$) boundary case of `PGV5`. PhaseGuard strictly generalizes `CIT` via **group phase alignment** ($K=256$), clearing entire blocks of $G=512$ coordinates per phase byte and breaking `CIT`'s per-element Shannon lower bound (§4.2–§4.3).

**Neural Media Codecs & Portable `rANS`.** Modern codecs span continuous mean-scale image priors (`mbt2018_mean` [2, 14], `ELIC` [6], `Contextformer` [32]), stateful 4-step autoregressive video codecs (`DCVC-FM` [17], `DCVC-RT` [18], `DCVC-UF` [19]), and discrete RVQ audio tokenizers (`EnCodec` [21], `DAC` [22], `Mimi` [23], `FlowDec` [24]) modeled by categorical Transformers ($V=1024$). Portable `rANS` [15] via `constriction` [16] additionally demands bit-exact fixed-precision integer CDFs across Rust, Python, and JS/WASM—ensured by `PGV5`'s 24-bit and `PG01`'s 20-bit exact-integer weight constructions (§3.1–§3.2).

---

## 3. Problem Formulation & The `PhaseGuard` Method

Let an entropy coder encode discrete latent symbols $y=(y_0,\dots,y_{N-1})$ conditioned on quantized prior parameters derived from continuous neural outputs $\theta^{\text{enc}}$ and $\theta^{\text{dec}}$. In normalized quantization-bin coordinates $u\in[0,L-1]^N$, cross-hardware IEEE-754 FP32 execution induces a bounded divergence:

$$|u^{\text{enc}}_i - u^{\text{dec}}_i| \le \epsilon_{\text{hw}}, \qquad \forall i\in\{0,\dots,N-1\}.$$

Nearest-bin quantization $q_L(u)=\operatorname{clip}(\lfloor u+\tfrac{1}{2}\rfloor,0,L-1)$ is discontinuous at every half-integer $\mathbb{Z}+\tfrac{1}{2}$. For roughly uniform fractional parts $\operatorname{frac}(u_i)=u_i-\lfloor u_i\rfloor$, encoder and decoder straddle a boundary with probability $\approx \mathbb{E}[|u^{\text{enc}}_i-u^{\text{dec}}_i|]\sim O(\epsilon_{\text{hw}})$, inducing tens to hundreds of bin flips across $N\sim 10^6\text{–}10^8$ latents. Because `rANS` inverts one coupled state $X\leftarrow\lfloor X/2^{24}\rfloor f(s)+(X\bmod 2^{24})-\operatorname{CDF}(s)$, a single 1-bin flip permanently desynchronizes all downstream symbols (`~36,920` corrupted symbols in a 1080p chunk; §4.5).

```mermaid
flowchart LR
    subgraph Enc["Encoder (CUDA / CPU FP32)"]
        P1["Unmodified FP32 Prior"] -->|"u_enc"| PG["PhaseGuard Search\nphi_g clearance >= delta\n+ sparse overrides O"]
        PG -->|"Exact bins q_i"| ERANS["24-bit Exact-Integer\nCategorical rANS"]
        PG -->|"Zstd(phi) + Zstd(O)"| TR["Trailer (1.5-3.0%)"]
    end
    subgraph Dec["Any FP32 Decoder (CPU / ORT / WASM)"]
        P2["Unmodified FP32 Prior"] -->|"u_dec (|du| < delta)"| QDEC["Apply phi_g + O\nq_dec == q_enc"]
        QDEC -->|"Bit-exact bins q_i"| DRANS["24-bit Exact-Integer\nCategorical rANS"]
    end
    ERANS -->|"OVY5 / PG01"| DRANS
    TR -->|"OVY5 / PG01"| QDEC
```

### 3.1 `PGV5` (`OVY5`) for Continuous Scalar-Parameter Priors

Implemented in `omnicodec/neural/video_rans.py` and `web_player/constriction_rans.js`, **`PGV5`** (`OVY5` bitstream) guards continuous Gaussian scale priors $\sigma_i>0$.

**Log-Scale Mapping & Centered Dyadic Zig-Zag Phases.** Scales are clipped to $[\sigma_{\min},\sigma_{\max}]$ (`[0.11,16.0]` for `DCVC-UF`; `[0.11,256.0]` for `mbt2018_mean`) and mapped to $u_i\in[0,L-1]$ ($L=64$ default):

$$u(\sigma)=\frac{\ln(\operatorname{clip}(\sigma,\sigma_{\min},\sigma_{\max}))-\ln\sigma_{\min}}{\ln\sigma_{\max}-\ln\sigma_{\min}}(L-1), \qquad q_L(u;\phi)=\operatorname{clip}\!\left(\left\lfloor u+\phi+\tfrac{1}{2}\right\rfloor,0,L-1\right).$$

Each group of $G$ elements (`G=512`) stores a 1-byte index $k\in\{0,\dots,255\}$ into a **centered dyadic zig-zag LUT** with step $\Delta_\phi=7/2048$:

$$s_k=\begin{cases}0,&k=0,\\ (k+1)/2,&k\text{ odd},\\ -k/2,&k>0\text{ even},\end{cases}\qquad \phi_k=s_k\cdot\frac{7}{2048}\in[-0.434082,\,+0.4375].$$

This provides: (i) **0-ULP binary representation** across Python/Rust/JS ($7\cdot 2^{-11}$); (ii) **floor-element immunity**, since $|\phi_k|\le 0.4375<0.5-\delta$ keeps clamped floor scales ($u_i=0$, up to `84.7%` of latents at low QP) strictly inside bin $0$; and (iii) **Zstd compressibility**, as searching $k=0,1,\dots,255$ prefers $k=0$ and early-skips groups with $\max_{i\in g}u_i\le\max(0,0.5-\delta)$.

**Group Search, Sparse Overrides, & 24-Bit Integer Gaussian CDFs.** Concatenated causal-step elements form $N_g=\lceil N/G\rceil$ groups. Group $g$ selects the smallest $k$ satisfying $|\operatorname{frac}(u_i+\phi_k)-\tfrac{1}{2}|\ge\delta$ ($\delta=0.002$) for all valid $i\in g$. Any unresolved group keeps $k_g=0$ and appends *only* its colliding elements ($|\operatorname{frac}(u_i)-\tfrac{1}{2}|<\delta$) to a sparse override list $O=\{(i,q_L(u_i;0))\}$, delta-coded as `<u4` gaps plus `uint8` bins (`zstd` level 6). The `OVY5` container packs a 26-byte header (`>4sBBHHIIII`, all-zero fast-path `0x10`), Zstd phases, Zstd overrides, and bin-grouped `rANS` bytes. *(Extending the 26-byte header by 10 bytes to carry $\sigma_{\min},\sigma_{\max},M_{\text{sym}}$ makes arbitrary checkpoints self-describing.)*

Each bin $b\in\{0,\dots,L-1\}$ precomputes 32-point midpoint-integrated discrete Gaussian weights over $N_{\text{sym}}=2M_{\text{sym}}+1$ symbols ($M_{\text{sym}}=127$ video, $1023$ image) rounded to exact integers summing to $W_{\text{free}}=2^{24}-N_{\text{sym}}$ (`16,776,961` for $N_{\text{sym}}=255$, residual absorbed into $s=0$). Thus `constriction`'s `Categorical(perfect=False)` scale is identically `1.0`. Direct audit of the shipped `64×255` table (`16,320` entries; `phaseguard_multiruntime_parity.json`) verifies minimum half-integer distance **`3.160×10^-5`** (`2.715×10^5` ULPs, bin `52`, symbol `±7`), yielding **`0` weight diff and `0` CDF diff** across Python, Rust, and JS (`exp()` recomputation). General `(L, M_sym)` tables should either verify half-integer clearance at build time or serialize exact integer LUTs. Within each step, elements are stably sorted by bin (`argsort(bins, kind="stable")`) and coded against the $L$ static tables.

> **Theorem 1 (Deterministic Zero-Drift Sufficiency for `PGV5`).** *Let $(\{\phi_{k_g}\},O)$ be generated by `PGV5` with margin $\delta\in(0,\tfrac{1}{2})$ from $u^{\text{enc}}\in[0,L-1]^N$. If $|u^{\text{enc}}_i-u^{\text{dec}}_i|<\delta$ (in exact arithmetic; strictly $\delta-2\epsilon_{\text{f64}}$ accounting for IEEE-754 float64 addition rounding $\epsilon_{\text{f64}}\sim 10^{-14}\ll\delta$) for every $i\notin O$, then $q^{\text{dec}}_i=q^{\text{enc}}_i$ for all $i\in\{0,\dots,N-1\}$, guaranteeing bit-exact `rANS` recovery $y^{\text{dec}}=y^{\text{enc}}$.*

*Proof.* For $i\in O$, the override supplies $q^{\text{dec}}_i=q^{\text{enc}}_i$. For $i\notin O$, since $\delta\in(0,\tfrac{1}{2})$, intervals $[m-\tfrac{1}{2}+\delta,\,m+\tfrac{1}{2}-\delta]$ are nonempty and disjoint across integers $m=\lfloor v^{\text{enc}}_i+\tfrac{1}{2}\rfloor$. Guard clearance ensures $v^{\text{enc}}_i=u^{\text{enc}}_i+\phi_{k_{g(i)}}\in[m-\tfrac{1}{2}+\delta,\,m+\tfrac{1}{2}-\delta]$. Since $|v^{\text{dec}}_i-v^{\text{enc}}_i|=|u^{\text{dec}}_i-u^{\text{enc}}_i|<\delta$ (up to $\epsilon_{\text{f64}}\sim 10^{-14}$), $v^{\text{dec}}_i\in(m-\tfrac{1}{2},m+\tfrac{1}{2})$, so $\lfloor v^{\text{dec}}_i+\tfrac{1}{2}\rfloor=m$ and $q^{\text{dec}}_i=\operatorname{clip}(m,0,L-1)=q^{\text{enc}}_i$. Identical bins invoke identical 24-bit integer CDFs, recovering $y^{\text{dec}}=y^{\text{enc}}$. $\square$

**Closed-Form Occupancy Phase-Transition Model.** For a group with $G_{\text{eff}}\le G$ active coordinates ($u_i>0.5-\delta$) having approximately i.i.d. uniform fractional parts, single-phase clearance probability is $P_1(G_{\text{eff}},\delta)=(1-2\delta)^{G_{\text{eff}}}\approx e^{-2\delta G_{\text{eff}}}$. Across phase span $\Phi_{\text{span}}=255\cdot\tfrac{7}{2048}\approx 0.8716$, neighboring phases within $2\delta$ overlap, giving $K_{\text{eff}}\approx\min(K,\Phi_{\text{span}}/\max(2\delta,\Delta_\phi))$ effectively independent trials and clearance probability:

$$P_K(G_{\text{eff}},\delta)\approx 1-\left(1-(1-2\delta)^{G_{\text{eff}}}\right)^{K_{\text{eff}}}.$$

Under worst-case uniform occupancy ($G_{\text{eff}}=G$), crowding $\lambda=2\delta G$ predicts a sharp transition: shipped `OVY5` ($G=512,\delta=0.002\implies\lambda=2.05$, $P_1=0.1285$, $K_{\text{eff}}\approx 217.9$, $1-P_K\approx 9.7\times 10^{-14}$) yields zero overrides; at $\lambda=10.24$, $P_1$ drops to `3.39×10^-5` for $(1024,0.005, K_{\text{eff}}\approx 87.2)$ and `3.22×10^-5` for $(512,0.01, K_{\text{eff}}\approx 43.6)$; and at $\lambda=20.48$ $(1024,0.01)$, $P_1=1.04\times 10^{-9}$ ($P_K\approx 4.5\times 10^{-8}$). Crucially, because neural latents are spatially sparse (`40%–85%` clamped floor elements), real groups have heterogeneous $G_{\text{eff}}\ll G$ (mean $\approx 0.25G\text{–}0.62G$): at $\lambda=10.24$, only the densest tail of groups hits $G_{\text{eff}}\approx G$, explaining why `(64,1024,0.005)` produces a mild `41` overrides rather than full collapse, while `(64,512,0.01)` produces `685` overrides at the same $\lambda$ because halving $K_{\text{eff}}$ (`87.2`$\to$`43.6`) doubles dense-group failure (§4.5, Figure 2a).

```text
Algorithm 1: PGV5 (OVY5) Encoder & Incremental Decoder (omnicodec/neural/video_rans.py)
---------------------------------------------------------------------------------------
ENCODE(y_steps[0..S-1], scales_steps[0..S-1]; L=64, G=512, delta=0.002):
 1. If all y_steps == 0: return 26B OVY5 header (FLAG_ALL_ZERO=0x10).
 2. u <- scales_to_u(concat(scales_steps), L); pad to (N_g, G) with valid mask V.
 3. ph[0..N_g-1] <- 0; rem[g] <- any(V[g] and u[g] > max(0, 0.5 - delta))
 4. For k = 0..255 while any(rem):
 5.   For g with rem[g]: if all_valid(|frac(u[g]+LUT[k])-0.5| >= delta): ph[g]<-k; rem[g]<-False
 6. v_all <- u + repeat(LUT[ph], G)[:N]; bins <- clip(floor(v_all + 0.5), 0, L-1)
 7. O_idx <- {i : rem[floor(i/G)] and |frac(v_all[i])-0.5| < delta}; O_bins <- bins[O_idx]
 8. coder <- AnsCoder(); for s = S-1..0: stable-sort step by bins; encode_reverse bins L-1..0
 9. Return OVY5_Hdr + Zstd(ph) + Zstd(delta_u32(O_idx)||O_bins) + coder.bytes()

DECODE_STEP(scales_step, pos, ph, O_idx, O_bins, coder):
 1. u <- scales_to_u(scales_step, L); bins <- clip(floor(u + LUT[ph[(pos+i)//G]] + 0.5), 0, L-1)
 2. Binary-search O_idx in [pos, pos+n) and overwrite bins[O_idx - pos] <- O_bins
 3. order <- stable_argsort(bins); decode counts[b] symbols from static C[b] for b=0..L-1
 4. out[order] <- syms - M_sym; pos += n; return out
---------------------------------------------------------------------------------------
```

### 3.2 `PG01` for Categorical Simplex Priors

For discrete RVQ audio transformers (`BiHierAudioPriorV7`, $V=1024$; `omnicodec/neural/audio_v7_prior.py`), guarding all $V$ entries of $p_r=\operatorname{softmax}(z_r)\in\Delta^{V-1}$ would crowd boundaries with tiny tail entries. **`PG01`** resolves this via **tail-collapsed exact-integer simplex quantization**.

Let $S=256$, $G_{\text{aud}}=4$ rows ($4{,}096$ entries/group), $u_{r,j}=S\cdot p_{r,j}$, and adaptive margin $m_{r,j}=\max(\delta_{\text{abs}},\delta_{\text{rel}}u_{r,j})$ ($\delta_{\text{abs}}=5\times 10^{-5}$, $\delta_{\text{rel}}=1.5\times 10^{-4}$). By exact softmax sensitivity, for logit perturbation $\|\Delta z\|_\infty=\varepsilon$, $e^{-2\varepsilon}p_j\le p'_j\le e^{2\varepsilon}p_j$, so

$$|\Delta p_j| \le \left(e^{2\|\Delta z\|_\infty}-1\right) p_j.$$

Hence $\delta_{\text{rel}}=1.5\times 10^{-4}$ strictly certifies $\|\Delta z\|_\infty < \tfrac{1}{2}\ln(1+1.5\times 10^{-4})\approx 7.5\times 10^{-5}$—comfortably **`2.14×`** above our real CUDA$\to$CPU FP32 maximum (`3.51×10^-5`; §4.4). For $\phi_k=k/256$ ($k\in\{0,\dots,255\}$) and $v_{r,j}=u_{r,j}+\phi_k$, counts $<2$ collapse to zero:

$$q_{r,j}=\begin{cases}\lfloor v_{r,j}+\tfrac{1}{2}\rfloor,&\lfloor v_{r,j}+\tfrac{1}{2}\rfloor\ge 2,\\ 0,&\text{otherwise.}\end{cases}$$

Since all $v_{r,j}<1.5$ map identically to $0$, discontinuities occur *only* at $1.5,2.5,\dots$, restricting guards to active head entries $v_{r,j}\ge 1.5-m_{r,j}$ (typically $15\text{–}45$/row). If all $256$ phases fail on a rare group, a **max-clearance fallback** selects $k^*=\arg\max_k\min_{v_{r,j}(k)\ge 1.5-m_{r,j}}|\operatorname{frac}(v_{r,j}(k))-\tfrac{1}{2}|/m_{r,j}$ (`0 / 56,302` triggered in CUDA$\to$CPU tests; §4.4). With $n_{\text{tail}}(r)=\max(1,\sum_j\mathbb{I}[q_{r,j}=0])$ and $\text{rem}_2(r)=\max(1,2(S-\sum_j q_{r,j}))$, `PG01` forms exact integer weights:

$$w_{r,j}=\begin{cases}2\,q_{r,j}\,n_{\text{tail}}(r),&q_{r,j}\ge 2,\\ \text{rem}_2(r),&q_{r,j}=0.\end{cases}$$

Whenever $\sum_j q_{r,j}<S$, $\sum_j w_{r,j}=2Sn_{\text{tail}}\le 2^{19}<2^{20}\ll 2^{53}$, assigning $q_{r,j}/S$ to head tokens and uniform residual mass across $n_{\text{tail}}$ tail tokens; phase bytes are `zlib`-compressed in a `PG01` trailer. Three engineering points merit noting: (i) `PG01` relies on identical float64 integer summation ($<2^{20}\ll 2^{53}$) without FMA reordering between Rust `constriction` and V8/JS (`0/3,897` mismatches verified in §4.6); (ii) asymmetric phases $\phi_k\in[0,255/256]$ hit $\sum_j q_{r,j}=256$ on `1.759%` of rows (clamping $\text{rem}_2=1$; `0.000%` exceed $256$, §4.4); and (iii) adding centered phases or optional sparse overrides (as in `PGV5`) is a direct extension if denser vocabularies ever trigger fallbacks.

> **Theorem 2 (Zero-Drift Simplex Quantization Sufficiency for `PG01`).** *For any group $g$ cleared by `PG01` with phase $\phi_{k_g}$ and $m_{r,j}\in(0,\tfrac{1}{2})$, if $|u^{\text{dec}}_{r,j}-u^{\text{enc}}_{r,j}|<m_{r,j}$ (strictly $m_{r,j}-2\epsilon_{\text{f64}}$ accounting for IEEE-754 float64 addition) for all $(r,j)\in g$, then $q^{\text{dec}}_{r,j}=q^{\text{enc}}_{r,j}$ and $w^{\text{dec}}_{r,j}=w^{\text{enc}}_{r,j}$ hold identically for all $j\in\{0,\dots,V-1\}$. Under identical IEEE-754 non-FMA float64 CDF scaling in `constriction` (or normalizing weights directly to $W_{\text{free}}=2^{24}-V$ as in `PGV5`), this yields bit-exact `rANS` decoding.*

*Proof.* Let $v^{\text{enc}}=u^{\text{enc}}_{r,j}+\phi_{k_g}$ and $v^{\text{dec}}=u^{\text{dec}}_{r,j}+\phi_{k_g}$ with $|v^{\text{dec}}-v^{\text{enc}}|<m_{r,j}$ (up to $\epsilon_{\text{f64}}\sim 10^{-14}$). If $v^{\text{enc}}\le 1.5-m_{r,j}$, the strict inequality $|v^{\text{dec}}-v^{\text{enc}}|<m_{r,j}$ forces $v^{\text{dec}}<1.5$, giving $q^{\text{dec}}_{r,j}=0=q^{\text{enc}}_{r,j}$. Otherwise $v^{\text{enc}}>1.5-m_{r,j}$; guard clearance $|\operatorname{frac}(v^{\text{enc}})-\tfrac{1}{2}|\ge m_{r,j}$ excludes $(1.5-m_{r,j},1.5+m_{r,j})$, forcing $v^{\text{enc}}\ge 1.5+m_{r,j}$ and $v^{\text{enc}}\in[n-\tfrac{1}{2}+m_{r,j},\,n+\tfrac{1}{2}-m_{r,j}]$ for $n=\lfloor v^{\text{enc}}+\tfrac{1}{2}\rfloor\ge 2$. Thus $v^{\text{dec}}\in(n-\tfrac{1}{2},n+\tfrac{1}{2})$ and $q^{\text{dec}}_{r,j}=n=q^{\text{enc}}_{r,j}$, hence identical integer weights $w_{r,j}$ ($\sum_j w_{r,j}\le 2^{19}\ll 2^{53}$ whenever $\sum_j q_{r,j}<S$). Because `constriction::Categorical(perfect=False)` computes `trunc(cum * (W_free / norm))` with identical non-FMA float64 evaluation across Rust and V8/JS (`0` CDF diffs across 51,200 symbols), both runtimes construct bit-exact 24-bit `rANS` CDFs (normalizing `PG01` directly to $W_{\text{free}}$ eliminates this float64 evaluation-order assumption entirely). $\square$

```text
Algorithm 2: PG01 Categorical Simplex Guard (omnicodec/neural/audio_v7_prior.py)
--------------------------------------------------------------------------------
FIND_GUARD_PHASES(logits[0..N-1, 0..V-1]; S=256, G_aud=4, d_abs=5e-5, d_rel=1.5e-4):
 1. u <- S * softmax_fp64(logits); m <- max(d_abs, d_rel * u); unres[0..N_g-1] <- True
 2. For k = 0..255 while any(unres):
 3.   For g with unres[g]: v <- u[g] + k/256
 4.     If not any((v >= 1.5 - m[g]) and (|frac(v)-0.5| < m[g])): ph[g]<-k; unres[g]<-False
 5. For remaining unres[g]: ph[g] <- argmax_k min_{v>=1.5-m[g]} (|frac(v)-0.5| / m[g])
 6. Return ph

LOGITS_TO_PG_PMFS(logits, ph):
 1. p <- softmax_fp64(logits); q <- floor(S*p + repeat(ph/256, G_aud)[:N, None] + 0.5)
 2. q <- where(q >= 2, q, 0); n_tail <- max(1, sum(q==0, -1)); rem2 <- max(1, 2*(S-sum(q, -1)))
 3. Return where(q >= 2, 2 * q * n_tail, rem2)  # exact integer weights <= 2^20 << 2^53
--------------------------------------------------------------------------------
```

### 3.3 Systems Discovery: Pre-Memory Keyframe Rounding Amplification

Theorem 1 holds *iff* $|u^{\text{enc}}_i-u^{\text{dec}}_i|<\delta$. While FP32-pinned causal loops hold prior drift to $1.4\text{–}2.9\times 10^{-4}\ll\delta=0.002$, cross-runtime testing of `DCVC-UF` [19] exposed an upstream discontinuity.

In `DCVC-UF`, GOP temporal memory is initialized from the decoded `PULSE-L` [20] keyframe via `video_dcvc_uf_mem_init`. Standard pipelines round decoded keyframes to `uint8` (`round(rgb01*255)/255`) before memory initialization. Although PyTorch CPU and standalone ORT FP32 keyframes agree to **`7.15×10^-7`** (`mean_abs=6.46×10^-8`), any pixel within `7.15×10^-7` of $\frac{k+0.5}{255}$ can round oppositely across runtimes, injecting a $\pm 1/255=3.92\times 10^{-3}$ jump—a **`5,483×` rounding amplification**. On `02_nature_action.mp4` (`320×192`, `QP=36`; `phaseguard_multiruntime_parity.json`), **3 flipped pixels** inflate `mem_init` drift to `3.44×10^-3` and `scales_0` to **`max|Δu_64|=0.01556`** (`7.8×` above $\delta$), cascading to `45.49` and causing **`2,281/61,440` symbol errors** and **`16.64 dB`** corruption (`max_abs=255`). *(On Apple Silicon MPS$\leftrightarrow$ORT, tighter `4.77×10^-7` agreement yields an `8,225×` jump and `max|Δu_64|=0.0371`, `18.5×` above $\delta$.)*

**Fix:** Propagating unquantized FP32 `rgb01` keyframes directly (`decompress_rgb_float01`, `decode_image_oi5p_float01`, `rgbChw01ToYcbcrUnshuffle8`) into `video_dcvc_uf_mem_init` cuts `mem_init` drift **`740×`** (`4.65×10^-6`), `scales_0` drift **`109×`** (`1.43×10^-4`, `14×` below $\delta$; `167×` to `2.22×10^-4` on MPS$\leftrightarrow$ORT), restoring **`0/61,440`** mismatches and **`94.90 dB`** (`max_abs=1/255`) parity (§4.6).

---

## 4. Experiments

### 4.1 Experimental Setup & System Definitions

We evaluate across five backends—Tesla T4 CUDA FP32 (`allow_tf32=False`), x86-64 Linux CPU FP32, Apple Silicon `Darwin-arm64` CPU FP32 (`OMP_NUM_THREADS=2`), zero-PyTorch Standalone ORT FP32 (`CPUExecutionProvider`), and Node.js `onnxruntime-web` WASM FP32 + `constriction_rans.js`—under **all-inclusive bit accounting** (every header, trailer, and override byte counted in `bpp`/`kbps`), with scripts and JSONs archived under `benchmarks/` and `benchmarks/results_standard_2026/`:

1. **Zero-Shot Image:** Unmodified `CompressAI mbt2018_mean` [2, 14] (`q=1..6`) on `Kodak24` (`144` bitstreams, `51,904,512` symbols), comparing `PGV5 (K=256)` vs. `CIT (K=1)` and unguarded baselines (`phaseguard_compressai_zeroshot.json`, `phaseguard_cit_and_pg01_audit.json`).
2. **Autoregressive 1080p Video:** Shipped `OVY5` (`L=64, G=512, δ=0.002`, commit `b34c0a0`) in **`OmniVideo-V5.4`** (a perceptually tuned `DCVC-UF HT-L` [19] codec pairing **`PULSE-L`** [20] integerized keyframes with `OVY5` P-chunks) and Stock `DCVC-UF+OmniKF` on all 7 96-frame 1080p `UVG` sequences [27] in BT.709 across `QP ∈ {12,24,36,48,60}` (`70` runs; `46` CUDA$\to$CPU chunks, `96,092,160` elements; `video_ovy5_uvg_exact.json`, `video_pg64_bdrates.json`). BD-Rates [28] use Pareto-monotone PCHIP (`min_overlap_frac=0.05`) over `PSNR`, `SSIM` [36], `LPIPS` [35], native 1080p `TOPIQ-FR-PIPAL` [34], matched-anchor `ColorVideoVDP` 30 fps [33], and paused JOD.
3. **Categorical Audio:** Shipped `PG01` in **`BiHierAudioPriorV7`** (`23.18M`-parameter 8-pass bidirectional ConvNeXt+Transformer RVQ prior, $V=1024$, over frozen `DAC-44k` [22] M/S stereo tokens) on **`Set B`** (`N=30` held-out 48 kHz stereo clips: 12 music, 10 LibriSpeech, 8 ESC-50) for real CUDA$\to$CPU FP32 verification (`q ∈ {16,32}`, `60` bitstreams, `224,403` rows / `229.8M` entries) and 4-QP decomposition (`q ∈ {8,16,32,55}`, `410,663` symbols; `pgv5_pg01_verified_microbench.json`).
4. **Sensitivity, `CIT` Sweep, & Multi-Runtime Parity:** 64-config `(L,G,δ)` sweep (`phaseguard_sensitivity_ablation.json`) and PyTorch CPU$\leftrightarrow$ORT$\leftrightarrow$WASM parity + 1080p `CIT` $\delta$-sweeps (`phaseguard_multiruntime_parity.json`).

### 4.2 Zero-Shot Generalization & `CIT` Ablation on `CompressAI mbt2018_mean`

We wrap unmodified stock `CompressAI mbt2018_mean` (`q=1..6`) with `PGV5` (`L=64, G=512, δ=0.002`, $\sigma\in[0.11,256.0]$, $M_{\text{sym}}=1023$) and **`CIT (K=1, Overrides-Only)`** at identical $\delta=0.002$ (under both the matched `OVY5` Zstd container and a tight ULEB128 varint+1bit sign override coder), encoding on Tesla T4 CUDA FP32 and decoding on x86-64 CPU FP32 (hyperlatent $z$ verified identical via `torch.equal`).

**Table 1: Zero-shot `PGV5` vs. `CIT (K=1)` and unguarded baselines on unmodified `CompressAI mbt2018_mean` (`Kodak24`, CUDA$\to$CPU FP32, `144` bitstreams, `51,904,512` symbols).**

| `q` | `max\|Δu_64\|` | Native* (Desync/PSNR) | `g64` / `g128` | `CIT (K=1)` (`ov` / Match / Comp) | **`PGV5 (K=256)`** (Desync/`ov`/Tr.) | **`PGV5`** vs.`g128` (Nat) | Tr. Cut vs.`CIT` (M / C) | Enc/Dec (`ms`) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `1` | `1.54e-4` | `24/24` (`16.06`) | `2` / `3` | `4,582` / `+10.21%` / `+6.11%` | **`0/24`** / `0` / `4,381B` | **`+3.04%`** (`+3.50%`) | **`-70.6%` / `-50.7%`** | `17.4/20.6` |
| `2` | `1.88e-4` | `24/24` (`19.33`) | `2` / `9` | `7,191` / `+9.67%` / `+5.79%` | **`0/24`** / `0` / `5,591B` | **`+2.46%`** (`+2.70%`) | **`-75.1%` / `-58.2%`** | `19.1/20.0` |
| `3` | `1.44e-4` | `13/24` (`23.58`) | `5` / `15` | `10,631` / `+8.85%` / `+5.33%` | **`0/24`** / `0` / `6,661B` | **`+1.91%`** (`+2.03%`) | **`-79.1%` / `-65.1%`** | `22.3/20.2` |
| `4` | `2.33e-4` | `7/24` (`28.50`) | `11` / `9` | `15,071` / `+8.08%` / `+4.83%` | **`0/24`** / `0` / `7,511B` | **`+1.46%`** (`+1.42%`) | **`-82.7%` / `-70.9%`** | `24.3/20.3` |
| `5` | `3.54e-4` | `14/24` (`25.57`) | `7` / `20` | `20,400` / `+7.44%` / `+4.52%` | **`0/24`** / `0` / `10,747B` | **`+1.44%`** (`+1.44%`) | **`-81.3%` / `-69.1%`** | `37.5/33.9` |
| `6` | `3.64e-4` | `24/24` (`12.68`) | `10` / `16` | `24,809` / `+6.42%` / `+3.88%` | **`0/24`** / `0` / `11,689B` | **`+1.14%`** (`+1.05%`) | **`-83.0%` / `-71.6%`** | `43.9/35.4` |
| **All** | **`3.64e-4`** | **`106/144`** (`73.6%`) | **`37` / `72`** | **`82,684` / `+8.44%` / `+5.08%`** | **`0/144` / `0` / `46,580B`** | **`+1.91%`** (`+2.03%`) | **`-80.5%` / `-67.5%`** | **`27.4/25.1`** |

*\*NaN-fixed detector (`not isfinite(x_hat) or max|x_hat-x_gt|>0.02`): native `CompressAI` C++ `rANS` produces `97` NaN/Inf bitstreams + `9` finite desyncs (`106/144 = 73.61%`), collapsing CPU PSNR to `12.68–28.50 dB` vs. `27.70–36.88 dB` GT (`PGV5` matches GT to `0.00 dB`, `≤1/255` cross-HW diff). Both `CIT (K=1)` and `PGV5` yield `0/144` desyncs.*

![Figure 1: CIT (K=1) vs. PhaseGuard PGV5 (K=256) Pareto frontier on 1080p video and cross-modality overhead reduction](figures/fig1_cit_vs_phaseguard_pareto.png)  
*Figure 1: **(a)** Real 1080p (`2.09M` elements, `QP=36`) trailer payload size vs. guard margin $\delta$ on texture-dense `h_alpine_peaks` (solid, `54.4%` active) and `UVG Beauty` (dashed, `26.6%` active). At shipped $\delta=0.002$, `PGV5 (K=256, G=512)` reduces trailers `6.33×`/`4.72×` vs. `CIT (K=1)` matched and `3.24×`/`2.31×` below coordinate-indexed `CIT`'s active-element Shannon lower bound. **(b)** Overhead vs. ideal `g128` across `Kodak24 mbt2018_mean` (`144` bitstreams) and `UVG Beauty 1080p` (`QP=12/36/60`), showing `-71.3%` to `-84.0%` trailer cuts.*

Under strict FP32 (`max|Δu_64|=3.64×10^-4`, `5.5×` below $\delta$), native `CompressAI` fails on **`73.61%`** (`106/144`), unguarded `g128` on **`50.0%`** (`72/144`; `4.27M` symbol errors), and `g64` on **`25.7%`** (`37/144`; `2.32M` errors). Both `CIT (K=1)` and `PGV5` reach `0/144` failures, but `CIT` emits **`82,684` overrides** (`238,829 B` matched, `+8.44%`; `143,162 B` compact varint+1bit, `+5.08%`), whereas `PGV5` eliminates every override (`0` ov, `46,580 B` trailers), cutting trailers by **`-80.50%`** (matched) and **`-67.46%`** (compact) to **`+1.91%`** vs. `g128` (`+2.03%` vs. native, `27.4/25.1 ms` CPU). As a negative control, CUDA FP16 (`max|Δu_64|=0.274`) and BF16 (`2.514`) violate Theorem 1, causing `2,573–14,591` FP16 mismatches ($\delta=0.002$) and `13,615–80,930` BF16 mismatches even at $(\delta=0.025,G=128)$.

**Context vs. Zero-Retraining PTQ.** Published zero-retraining PTQ baselines on `Kodak24 mbt2018_mean`—He et al. [5], `RDO-PTQ` [9], Koyuncu et al. [10] (`W16A16`: `0.5%` BD-rate; `W8A16`: `7.9%`), and `HAMP-LIC` [11]—incur `~0.5%–1.5%` BD-rate with zero trailer, slightly lower than `PGV5` (`+1.91%` mean, `+1.14%` at `q=6`), but require calibration corpora, quantized weights, and integer GEMM kernels. `PGV5` serves the complementary zero-calibration, unmodified-FP32, portable-runtime regime.

### 4.3 Full 96-Frame 1080p Autoregressive Video (`DCVC-UF HT-L` on `UVG`)

Table 2 audits shipped `OVY5` (`G=512`) in `OmniVideo-V5.4` across all 7 96-frame 1080p `UVG` sequences (`QP=12..60`), verifying `46` CUDA$\to$CPU chunks (`96,092,160` elements, including all `12` chunks of `Beauty QP=36`), alongside direct 1080p `CIT (K=1)` vs. `PGV5 (K=256)` ablations.

**Table 2: Shipped `OVY5` (`G=512`) rate audit & CUDA$\to$CPU verification on 96f 1080p `UVG` (`OmniVideo-V5.4`, `46` chunks / `96.09M` elems), plus 1080p `CIT (K=1)` vs. `PGV5 (K=256)` ablation.**

|`QP`|`v4`(`bpp`)|`g128`(`bpp`)|**`OVY5`**(`bpp`)|vs.`v4`|vs.`g128`|Trailer/96f(`%`)|`ph=0`|`ov`|Mis.(`OVY5`/`g64`/`g128`)|`max\|Δu_64\|`|Enc(`ms`)|
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
|`12`|`0.009961`|`0.007851`|**`0.008253`**|`-17.15%`|`+5.12%`|`9,929B`(`4.84%`)|`82.25%`|**`0`**|**`0`**/`30`/`50`|`1.88e-4`|`114.2`|
|`24`|`0.017436`|`0.013488`|**`0.014018`**|`-19.60%`|`+3.93%`|`13,044B`(`3.74%`)|`73.28%`|**`0`**|**`0`**/`32`/`74`|`1.59e-4`|`121.2`|
|`36`|`0.030896`|`0.023980`|**`0.024639`**|`-20.25%`|`+2.75%`|`16,179B`(`2.64%`)|`62.89%`|**`0`**|**`0`**/`81`/`170`|`2.30e-4`|`129.6`|
|`48`|`0.051857`|`0.041331`|**`0.042113`**|`-18.79%`|`+1.89%`|`19,137B`(`1.83%`)|`52.29%`|**`0`**|**`0`**/`58`/`124`|`2.51e-4`|`142.9`|
|`60`|`0.075367`|`0.061756`|**`0.062678`**|`-16.84%`|`+1.49%`|`22,450B`(`1.44%`)|`40.31%`|**`0`**|**`0`**/`63`/`152`|`2.89e-4`|`162.9`|
|**Mean**|—|—|—|**`-18.53%`**|**`+3.04%`**|—|**`62.20%`**|**`0`**(`0/70`)|**`0`/`264`/`570`**|**`2.89e-4`**|**`134.1`**|

*Direct 1080p `CIT (K=1)` vs. `PGV5 (K=256)` Ablation (`2,088,960` elems/chunk, $\delta=0.002$, `0` mismatches for both):*

|1080p Sequence / `QP`|`g128` $y$(`B`)|`CIT` `ov`|`CIT` Matched (`B`/Ovh.)|`CIT` Compact (`B`/Ovh.)|`CIT` LB(`B`)|**`PGV5`** Tr.(`B`/Ovh.)|**`PGV5` Cut** (M/C/LB)|
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
|`UVG Beauty` `QP=12`(CUDA$\to$CPU)|`6,152`|`1,078`|`3,071`(`+49.98%`)|`2,016`(`+32.84%`)|—|**`883`**(`+14.42%`)|**`-71.25%`/`-56.20%`**|
|`UVG Beauty` `QP=36`(CUDA$\to$CPU)|`23,596`|`2,452`|`6,587`(`+27.97%`)|`4,229`(`+17.97%`)|—|**`1,394`**(`+5.96%`)|**`-78.84%`/`-67.04%`**|
|`UVG Beauty` `QP=60`(CUDA$\to$CPU)|`67,068`|`4,789`|`12,149`(`+18.16%`)|`7,628`(`+11.42%`)|—|**`1,945`**(`+2.94%`)|**`-83.99%`/`-74.50%`**|
|`UVG Beauty` `QP=36`(CPU sweep)|`22,892`*|`2,575`|`6,839`(`6,813` pay)|`4,430`(pay)|`3,281`†|**`1,449`**(`1,423` pay)|**`4.72×`/`3.11×`/`2.31×`**|
|`h_alpine_peaks` `QP=36`(CPU)|`90,396`*|`4,898`|`12,486`(`12,460` pay)|`7,749`(pay)|`6,305`†|**`1,974`**(`1,948` pay)|**`6.33×`/`3.98×`/`3.24×`**|

*\*Matched `L=64` `rANS` payload bytes on CPU $\delta$-sweep chunks; ratios compare total trailers vs. `CIT` Matched (`4.72×`/`6.33×`) and payload bytes vs. `CIT` Compact (`3.11×`/`3.98×`) and active-element coordinate-indexed `CIT` Shannon LB (`2.31×`/`3.24×`). †Computed over active elements $N_{\text{act}}$ ($555{,}873$ / $1{,}136{,}812$); the JSON's full-tensor $N$-element bound (`3,897`/`6,843 B`, `2.74×`/`3.51×`) includes clamped floors.*

**Why `PGV5` Beats Coordinate-Indexed `CIT`'s Shannon Lower Bound.** Any explicit coordinate-indexed per-element override coder (`K=1`) must signal at least $N_{\text{act}} H_2(p_{\text{ov}}) + N_{\text{ov}}$ bits to identify the $N_{\text{ov}}\approx 2\delta N_{\text{act}}$ active boundary-zone coordinates plus a 1-bit rounding direction per collision, scaling as $\Theta(N_{\text{act}}\delta\log(1/\delta))$ bits regardless of entropy coding efficiency (distinct from non-explicit Slepian-Wolf syndrome coding conditioned on decoder side information $u^{\text{dec}}$, which scales as $H(q^{\text{enc}}\mid u^{\text{dec}})\lesssim 2\delta N_{\text{act}}$ bits). By shifting entire blocks of $G=512$ coordinates simultaneously with one Zstd-compressed group phase byte, `PGV5` breaks coordinate-indexed `CIT`'s active-element Shannon bound cleanly whenever crowding $\lambda=2\delta G\ll 10$ (`0` overrides), only converging toward `CIT` at extreme $\delta=0.01$ ($\lambda=10.24$, Figure 1a) where overrides re-emerge.

`OVY5` records **`0` mismatches** across `96.09M` elements (`46` chunks: all 12 chunks of 96f `Beauty QP=36` plus Chunk 0 across the remaining 34 seq-QP pairs, `0/35` failing vs. `35/35=100.0%` under `g128` [`570` flips] and `34/35=97.1%` under `g64` [`264` flips]; `max|Δu_64|=2.89×10^-4`, `6.9×` below $\delta$), **`0` overrides across all 70 UVG runs**, and `0.0000 dB` pixel parity vs. `v4`. Across the 1080p `CIT` ablation (Table 2 & Figure 1), `PGV5` cuts trailers by **`-71.25%` to `-83.99%`** vs. matched `CIT` (`-56.20%` to `-74.50%` vs. compact), and beats coordinate-indexed `CIT`'s active-element Shannon lower bound by **`2.31×`** (`UVG Beauty`, `26.6%` active) and **`3.24×`** (`h_alpine_peaks`, `54.4%` active) at $\delta=0.002$. On Stock `DCVC-UF+OmniKF`, `OVY5` saves `6.66%–18.64%` vs. `v4` at `+1.97%–6.27%` vs. `g128`.

Table 3 reports focused BT.709 `UVG` BD-Rates with exact `OVY5` trailers included, strictly using `bd_rate_pct_matched_anchor_jod30` (matched identical-pixel `ColorVideoVDP` preset, `9.12–9.80 JOD`).

**Table 3: Focused BT.709 `UVG` (`7×1080p`, `96f`) BD-Rate (`%`, negative = `OmniVideo-V5.4 OVY5` saves bits, `bd_rate_pct_matched_anchor_jod30`).**

|Reference Anchor|`PSNR`|`SSIM`|`LPIPS`|`TOPIQ-FR`|`CVVDP 30fps`|`CVVDP Paused`|Role|
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
|`OmniVideo-V5.4 (v4 flat-hist)`|**`-19.18%`**|**`-19.19%`**|**`-19.21%`**|**`-19.17%`**|**`-19.16%`**|**`-19.18%`**|Neural prior gain (**6/6**)|
|`OmniVideo-V5.4 (PG64 G=256)`|**`-0.80%`**|**`-0.81%`**|**`-0.81%`**|**`-0.83%`**|**`-0.87%`**|**`-0.79%`**|`G=512` vs.`G=256` exact|
|`OmniVideo-V5.4 (ideal g128)`|`+3.10%`|`+3.16%`|`+3.14%`|`+3.28%`|`+3.47%`|`+3.05%`|Determinism cost|
|`Stock DCVC-UF+OmniKF (OVY5)`|`+6.66%`|`+0.59%`|**`-6.07%`**|**`-10.90%`**|**`-18.66%`**|**`-4.23%`**|Matched-`OVY5` tuning|
|`DCVC-RT` (CVPR 2025) [18]|**`-0.78%`**|**`-9.20%`**|**`-46.44%`**|**`-18.59%`**|**`-15.68%`**|**`-15.90%`**|Integerized NVC (**6/6**)|
|`VVC --preset medium LD` [25, 26]|**`-16.40%`**|`+1.39%`|**`-39.86%`**|**`-6.77%`**|`+94.89%`|**`-1.08%`**|Classical LD ref.(**4/6**)|

`OVY5` recovers **`-19.18%` BD-rate** over `v4` at `+3.05%–3.47%` determinism cost vs. ideal `g128`, while raising group size from `G=256` (`video_pg64_bdrates.json`) to shipped `G=512` saves an exact **`-0.79%` to `-0.87%` BD-rate**. With full trailers included, `OmniVideo-V5.4` beats integerized `DCVC-RT` 6/6 and `VVC medium LD` 4/6 (trailing `VVC LD` on `SSIM` `+1.39%` and 96f temporal `CVVDP` `+94.89%`, and bidirectional `VVC RA` 0/6).

### 4.4 Real Cross-Hardware Audio Audit & Overhead Decomposition (`PG01`)

Table 4 leads with a **real Tesla T4 CUDA FP32 $\to$ x86-64 CPU FP32 audit** of `PG01` across all `30` `Set B` clips at `q ∈ {16,32}` (`60` bitstreams, `224,403` rows, `229,788,672` entries, `56,302` groups; `phaseguard_cit_and_pg01_audit.json`), followed by the 4-QP (`410,663`-symbol) overhead decomposition (`pgv5_pg01_verified_microbench.json`).

**Table 4: Real CUDA$\to$CPU FP32 audit (`60` bitstreams, `224,403` rows, `56,302` groups) and 4-QP bitrate decomposition (`410,663` symbols) for `PG01` on `BiHierAudioPriorV7` (`Set B`, `N=30`).**

*(a) Real Cross-Hardware CUDA FP32 $\to$ CPU FP32 Verification:*

|`q`|Rows/Groups|`\|\|Δz\|\|_∞` (Med/p99/Max)|`max\|Δu\|`(`max/m`)|Fallback|`ph=0`|`Σq=256`/`>256`|Raw FP64 (`sym`)|QPMF (`sym`)|**`PG01`**(`sym`)|
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
|`16`|`103,574`/`25,987`|`3.7e-6`/`1.43e-5`/`3.51e-5`|`7.97e-4`(`0.1991`)|**`0`**(`0%`)|`94.59%`|`1,974`(`1.91%`)/`0`|`30/30`(`100,652`)|`4/30`(`13,928`)|**`0/30`**(**`0`**)|
|`32`|`120,829`/`30,315`|`3.2e-6`/`1.43e-5`/`3.51e-5`|`7.97e-4`(`0.1991`)|**`0`**(`0%`)|`95.34%`|`1,974`(`1.63%`)/`0`|`30/30`(`117,923`)|`5/30`(`19,273`)|**`0/30`**(**`0`**)|
|**All**|**`224,403`/`56,302`**|**Max `3.51e-5`**(`2.14×`)|**`7.97e-4`**(**`5.02×`**)|**`0/56,302`**|`94.99%`|**`3,948`(`1.759%`)/`0`**|**`60/60`(`100%`,`218,575`)**|**`9/60`(`15%`,`33,201`)**|**`0/60`(`0%`,`0`)**|

*(b) Full 4-QP Bitrate Decomposition vs. Float64 Softmax Oracle:*

|`q`|Symbols|Unguarded(`kbps`)|**`PG01`**(`kbps`)|vs.Shannon|Tail-Collapse|Phase Trailer|**Total Ovh.**|Exact/`±1e-4` Mis.|
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
|`8`|`52,836`|`3.4552`|**`3.6534`**|`+0.163%`|`+1.778%`|`+3.903%`|**`+5.681%`**|**`0/0`**|
|`16`|`103,574`|`6.8760`|**`7.0498`**|`+0.091%`|`+0.247%`|`+2.247%`|**`+2.494%`**|**`0/0`**|
|`32`|`120,829`|`8.0585`|**`8.2235`**|`+0.063%`|`+0.062%`|`+1.952%`|**`+2.014%`**|**`0/0`**|
|`55`|`133,424`|`8.7268`|**`8.8891`**|`+0.063%`|**`-0.065%`**|`+1.888%`|**`+1.823%`**|**`0/0`**|
|**Mean/Sum**|**`410,663`**|—|—|**`+0.095%`**|**`+0.505%`**|**`+2.498%`**|**`+3.003%`**|**`0/0`**|

Under real CUDA$\to$CPU FP32 execution, raw FP64 softmax desynchronizes **`100.0%`** (`60/60`, `218,575` corrupted symbols) and unguarded quantized PMFs ($\phi\equiv 0$) desynchronize **`15.0%`** (`9/60`, `33,201` symbols). Shipped `PG01` achieves **`0/60` desyncs** (`0` PMF/symbol mismatches) with **`5.02×` margin headroom** (`max(|Δu|/m)=0.19914`; max $\|\Delta z\|_\infty=3.51\times 10^{-5}$, `2.14×` below the $7.5\times 10^{-5}$ strict bound), **`0/56,302` (`0.000%`) fallback groups**, `94.59%–95.34%` zero-phase groups, **`3,948/224,403` (`1.759%`)** identical GPU/CPU rows at $\sum_j q_{r,j}=256$, and **`0/224,403` (`0.000%`)** rows exceeding $256$. Across all 4 QPs, mean overhead is **`+3.003%`** (`+1.823%` at `q=55`: `+2.498%` phase trailers + `+0.505%` tail-collapse, `-0.065%` gain at `q=55`).

### 4.5 64-Configuration Sensitivity & Occupancy Phase-Transition Ablation

We sweep all `64` combinations of $L\in\{16,32,64,128\}$, $G\in\{128,256,512,1024\}$, and $\delta\in\{5\times 10^{-4},2\times 10^{-3},5\times 10^{-3},10^{-2}\}$ (plus 4 unguarded $\delta=0$ baselines) across six perturbation amplitudes $|\Delta u|\in\{2\times 10^{-4},5\times 10^{-4},1.9\times 10^{-3},4\times 10^{-3},6\times 10^{-3},1.2\times 10^{-2}\}$ (`384` tests per grid) on real `320×192` (`368,640` elems) and block-bootstrapped `1080p` (`2,088,960` elems) chunks.

![Figure 2: Occupancy phase transition and sharp boundary-crossing cliff across 64 PGV5 hyperparameter configurations](figures/fig2_phase_transition_ablation.png)  
*Figure 2: **(a)** Sparse overrides vs. crowding parameter $\lambda=2\delta G$ across all 64 `(L,G,δ)` configs on `1080p` (`2.09M` elems), overlaid with theoretical group failure $1-P_K$ under uniform ($G_{\text{eff}}=G$) and spatially sparse ($G_{\text{eff}}=0.62G$) occupancy: `0` overrides at shipped $\lambda=2.05$, onset at $\lambda=10.24$ (`41`/`685`), and explosion to `9,404` at $\lambda=20.48$. **(b)** Decoded `rANS` symbol mismatches across all `384` perturbation tests (`64×6`), showing `224/224 = 0` errors for $|\Delta u|\le\delta$ and an instantaneous `~36,920`-symbol cliff on `160/160` tests once $|\Delta u|>\delta$.*

**Table 5: Curated slice of the 64-config `PGV5` ablation (`1080p`, `2,088,960` elems, ideal `L=128` `rANS=14,152 B`, ARM64 CPU).** *All `64/64` configs obey Theorem 1 (`224/224 = 0` err for $|\Delta u|\le\delta$).*

|Config `(L,G,δ)`|$2\delta G$|`rANS`(B)|Trailer(B)|Overrides(`ov_z`)|vs.`L=128`|`ph=0`|Enc/Dec(`ms`)|Mis@`1.9e-3`|Mis@`4e-3`|Mis@`1.2e-2`|
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
|Unguarded `(16,—,0)`|`0.00`|`14,412`|`44`|`0`(`0`)|`+1.84%`*| `100%`|`42.0/66.5`|`37,424`|`37,286`|`37,336`|
|Unguarded `(64,—,0)`|`0.00`|`14,172`|`44`|`0`(`0`)|`+0.14%`*| `100%`|`38.7/65.8`|`36,949`|`36,841`|`36,912`|
|Unguarded `(128,—,0)`|`0.00`|`14,152`|`44`|`0`(`0`)|`0.00%`*| `100%`|`39.0/66.4`|`37,164`|`36,778`|`36,723`|
|`(64,128,0.002)`|`0.51`|`14,172`|`2,647`|`0`(`0`)|`+18.85%`|`83.9%`|`49.6/79.1`|**`0`**|`36,788`|`36,825`|
|`(64,256,0.002)`|`1.02`|`14,172`|`1,965`|`0`(`0`)|`+14.03%`|`70.4%`|`46.4/74.9`|**`0`**|`36,803`|`36,816`|
|`(64,512,0.0005)`|`0.51`|`14,172`|`706`|`0`(`0`)|`+5.13%`|`83.0%`|`42.1/67.6`|`36,891`|`36,799`|`36,853`|
|**`(64,512,0.002)` [Ship]**|**`2.05`**|**`14,172`**|**`1,439`**|**`0`(`0`)**|**`+10.31%`**|**`49.7%`**|**`44.8/66.3`**|**`0`**|**`36,920`**|**`36,849`**|
|`(64,512,0.005)`|`5.12`|`14,172`|`2,366`|`0`(`0`)|`+16.86%`|`22.1%`|`64.4/66.8`|**`0`**|**`0`**|`36,729`|
|`(64,512,0.010)`|`10.24`|`14,176`|`5,436`|`685`(`1,815`)|`+38.58%`|`9.0%`|`251.8/72.5`|**`0`**|**`0`**|`36,842`|
|`(64,1024,0.002)`|`4.10`|`14,172`|`999`|`0`(`0`)|`+7.20%`|`23.4%`|`51.6/67.4`|**`0`**|`36,931`|`36,801`|
|`(64,1024,0.005)`|`10.24`|`14,176`|`1,933`|`41`(`151`)|`+13.83%`|`4.9%`|`206.6/74.2`|**`0`**|**`0`**|`36,665`|
|`(64,1024,0.010)`|`20.48`|`14,176`|`21,637`|**`9,404`**(`20,534`)|**`+153.06%`**|`68.8%`†|`891.4/67.8`|**`0`**|**`0`**|`36,844`|
|`(128,1024,0.002)` [Par.]|`4.10`|`14,152`|`989`|`0`(`0`)|`+6.99%`|`25.3%`|`49.3/65.2`|**`0`**|`36,904`|`36,896`|
|`(32,1024,0.0005)` [Par.]|`1.02`|`14,196`|`437`|`0`(`0`)|`+3.40%`|`80.0%`|`51.4/84.2`|`37,194`|`36,856`|`37,106`|

*\*Unguarded rows already fail at `Δu=2×10^-4` (`125/151/166` flips; `37,363/36,859/36,808` errors). †`ph=0` rebounds at `(64,1024,0.01)` as unresolved groups revert to `ph=0` + overrides (Algorithm 1).*

Figure 2 confirms `224/224 = 0` errors for $|\Delta u|\le\delta$ across all `64` configs, jumping instantaneously to `~36,920`-symbol cascades on `160/160` tests once $|\Delta u|>\delta$. Overrides track $\lambda=2\delta G$ and spatial sparsity $G_{\text{eff}}$: `0` for $\lambda\le 5.12$ (save `2` isolated overrides at `G=256,δ=0.01`), onset at $\lambda=10.24$ (`41` at `1024,0.005`; `685` at `512,0.01` due to halved $K_{\text{eff}}$), and explosion to **`9,404` overrides** (`+153.06%`, `891.4 ms`; `10,072` at `L=128`) at $\lambda=20.48$. Shipped `OVY5` (`64,512,0.002`, $\lambda=2.05$) trades `470 B` vs. Pareto-best `(128,1024,0.002)` for $2\times$ occupancy headroom, half the CDF footprint, and `+0.141%` bin loss vs. `L=128`. (The `+10.31%` reflects the sparse bootstrapped payload; on real `UVG Beauty QP=36`, the `1,449 B` trailer is `6.33%` of $y$ and `2.64%` of 96f rate.)

### 4.6 End-to-End Multi-Runtime Interoperability & Microbenchmarks

Table 6 and Figure 3 report all archived cross-runtime parity tests (`phaseguard_multiruntime_parity.json`, `pgv5_pg01_verified_microbench.json`) across PyTorch CPU FP32, Standalone ORT FP32 (`decode_standalone.py`, `torch_imported=false`), and Node.js ORT Web WASM FP32 (`web_player/omni_decoder.js`).

![Figure 3: Cross-hardware drift vs. guard margin headroom and real CUDA-to-CPU desynchronization rates across all three modalities](figures/fig3_cross_hw_drift_and_8225x.png)  
*Figure 3: **(a)** Measured cross-hardware drift normalized by guard margin ($|\Delta u|/\delta$ for `PGV5`; $|\Delta u|/m$ for `PG01`) on log scale across all three modalities: real FP32 pipelines maintain `5.0×–10.6×` headroom, whereas pre-fix `uint8` keyframe rounding (`7.8×–18.5×` above $\delta$) and FP16/BF16 negative controls (`137×`/`1,257×`) violate Theorems 1–2. **(b)** Real CUDA$\to$CPU FP32 bitstream desynchronization rates across Kodak24 (`144`), UVG 1080p (`35` seq-QP), and Set B Audio (`60`): unguarded baselines fail on `15.0%–100.0%`, while PhaseGuard achieves `0.0%` (`0/239`) across `148.4M+` verified elements.*

**Table 6: Reproducible end-to-end multi-runtime parity (`PyTorch CPU`$\leftrightarrow$`Standalone ORT FP32`$\leftrightarrow$`Node.js WASM`), full-`1080p` parity, audio parity, LUT audit, and CPU microbenchmarks.**

|Benchmark / Runtime Pair|Setting & Payload|`max\|Δu_64\|`|`rANS` Mis.|`max_abs`|`PSNR`(dB)|Rate / Latency / Audit Summary|
|:---|:---|:---:|:---:|:---:|:---:|:---|
|**Pre-Fix (`u8` KF)** `PT`$\leftrightarrow$`ORT`|`320×192 17f`, `QP=36`, Ch.1|`0.01556`(`5,483×`)*|**`2,281/61,440`**|`255/255`|**`16.64`**|`3` flipped px; cascades to `45.49`|
|**Post-Fix (FP32)** `PT`$\leftrightarrow$`ORT`|`320×192 17f`(`2`ch,`8,163B`)|`1.51e-4`(`13.2×`)|**`0/122,880`**|**`1/255`**|**`94.17`**|Ch.1 `1.43e-4`(`109×`$\downarrow$,`94.90dB`); `torch=false`|
|**Post-Fix (FP32)** `PT`$\leftrightarrow$`WASM`|`320×192 17f`(`8,163B`,`5.34×`)|`<2.0e-4`|**`0/122,880`**|**`1/255`**|**`93.50`**|Pure-JS `VideoV5YDecoder`, CRC OK|
|**Post-Fix (FP32)** `ORT`$\leftrightarrow$`WASM`|`320×192 17f`(`8,163B`)|`<2.0e-4`|**`0/122,880`**|**`1/255`**|**`96.56`**|Native ORT$\leftrightarrow$Browser WASM|
|**Post-Fix (FP32)** `3-Way` `33f`|**`320×192 33f`(`4`ch,`8,890B`,`8.45×`)**|`2.30e-4`(`8.7×`)|**`0/245,760`**|**`1/255`**|**`94.18–96.29`**|`PT↔ORT 94.33`,`PT↔WASM 94.18`,`ORT↔WASM 96.29`|
|**Full `1080p`** `PT`$\leftrightarrow$`ORT`†|**`1920×1080 9f`(`h_alpine`,`236,716B`)**|**`1.89e-4`**(`10.6×`)|**`0/2,088,960`**|**`1/255`**|**`92.77`**|`1,970B` tr,`0` ov; `8.32s`/`56.56s` CPU|
|**Audio `PG01`** `3-Way` `48kHz`|`3.0s`(`q=32`,`5,391B`,`118B` tr)|`0` PMF diff|**`0/3,897`**|`7.75e-7`‡|**`136.60`/`136.72`**|`112.10dB` w/flow; `77.14dB` polyphase‡|
|**`PGV5` LUT Audit** `Py`/`JS`/`Rust`|`L=64,M=127`(`16,320` entries)|`min_d 3.16e-5`|**`0`**(`0` diff)|`0`|Exact|`2.715×10^5` ULPs clearance (bin `52`,`±7`)|
|**`UVG Beauty 1080p`** (`G=512`/`256`)|`2.09M` elems(`24,341B` vs.`32,293B`)|Pert.`±5e-4`|**`0`**(`0` ov)|`0/255`|`∞`|**`-24.62%`** $y$-save; `1,449B`(`0.7691×`); `44.5/66.7ms`|

*\*Archived CPU$\leftrightarrow$ORT anchor (`7.15e-7`$\to$`0.01556`, `5,483×`); earlier MPS$\leftrightarrow$ORT showed `4.77e-7`$\to$`0.0371` (`8,225×`). †Single-threaded Node.js WASM at `1080p` skipped under 60s CPU budget; WASM end-to-end parity verified on `17f`/`33f` + `0`-diff Python$\leftrightarrow$JS `64×255` LUT parity. ‡`omni_decoder.js` omits `stereo_flow` and uses a 12-tap Hann sinc 44.1$\to$48 kHz resampler vs. `scipy.signal.resample_poly`: RVQ symbols are `0/3,897` bit-exact across all 3 runtimes, matched-sinc parity is `136.72 dB` (`7.75e-7`), and polyphase-vs-Hann difference is `77.14 dB`.*

Across `17f`, `33f` (`4` stateful chunks, zero memory resets), and full `1080p` (`2,088,960` elems), every pair achieves **`0` `rANS` errors** and **`max_abs=1/255`** (`92.77–96.56 dB`), while audio `PG01` achieves **`0/3,897`** bit-exact RVQ parity across all three runtimes. On real `UVG Beauty 1080p` (`QP=36`), `OVY5` (`G=512`) cuts $y$-bytes **`-24.62%`** vs. `v4` with a `1,449 B` trailer (`0.7691×` of `G=256`) in **`44.46/66.65 ms`** on two ARM64 CPU threads.

---

## 5. Limitations, Scope & Broader Impact

1. **No Cross-Precision (FP16/BF16/INT8) Guarantee & Stateful FP32 Pinning Cost:** Theorems 1–2 require $|\Delta u|<\delta$. CUDA FP16 (`max|Δu_64|=0.080–0.274`) and BF16 (`1.052–2.514`) exceed $\delta=0.002$ by `40×–1,257×` (Figure 3a, `2,573–80,930` errors). PhaseGuard requires IEEE-754 FP32 (`allow_tf32=False`) for entropy priors; while stateless image synthesis (`mbt2018_mean`) remains unconstrained, stateful video decoders (`DCVC-UF`) also pin keyframe and synthesis modules feeding recurrent memory to FP32 (`56.56 s` 9f 1080p standalone ORT CPU; `11.7×` `OVY5` vs. `v4` entropy-decode CPU cost due to full-tensor `argsort` and decoding all `2.09M` symbols, `66.65 ms` vs. `5.72 ms`).
2. **Ultra-Low-Bitrate Overhead:** Because trailers scale with $N/G$, relative cost rises at ultra-low rates (`+3.04%` Kodak `q=1`, `+5.12%` UVG `QP=12`, `+5.68%` audio `q=8`) vs. higher rates (`+1.14%`, `+1.49%`, `+1.82%`). Purpose-trained integer codecs or calibrated PTQ remain preferable when eliminating `1%–3%` side information justifies calibration data and integer kernels.
3. **Upstream Discontinuities & Portability Extensions:** Stateful pipelines must preserve continuous FP32 state handoffs (§3.3) and periodic GOP resets. General `(L,M_sym)` `PGV5` tables should check half-integer clearance at build time (or serialize integer LUTs) and record `σ_min,σ_max,M_sym` in the header; `PG01` admits straightforward sparse-override or centered-phase extensions for denser vocabularies.
4. **Hardware Coverage & Impact:** Tested across Tesla T4 CUDA FP32, Apple Silicon ARM64 CPU/MPS, x86-64 CPU, ONNX Runtime, and Node.js WASM; ROCm, Intel XPU, and mobile NPUs remain future targets. Zero-retraining cross-platform FP32 determinism lowers barriers to reproducible neural codec research and open browser/desktop media interoperability without proprietary integer-runtime lock-in.

---

## 6. Conclusion

**PhaseGuard** reframes cross-hardware deterministic neural entropy coding as lightweight, zero-retraining group phase alignment. Shifting continuous scale coordinates (`PGV5`/`OVY5`) or tail-collapsed simplex probabilities (`PG01`) clear of rounding boundaries by $\delta>\epsilon_{\text{hw}}$ and using exact-integer 24-bit `rANS` CDFs guarantees bit-exact symbol recovery across heterogeneous FP32 runtimes without modifying weights or architectures. Across `148.4M+` verified elements (`0/239` failing bitstreams/chunks vs. `15%–100%` unguarded) spanning `CompressAI mbt2018_mean`, 1080p `DCVC-UF HT-L`, and 48 kHz stereo `BiHierAudioPriorV7`, PhaseGuard achieves zero mismatches at `+1.91%–3.04%` mean overhead (`+1.14%–1.82%` at higher rates), cuts trailers `4.72×–6.33×` vs. `CIT` (`2.31×–3.24×` below coordinate-indexed `CIT`'s active-element Shannon lower bound), confirms a closed-form occupancy phase transition across 64 configs, and—with FP32 keyframe handoffs—delivers `max_abs=1/255` (`92.77–96.56 dB`) video and `0/3,897`-mismatch audio parity across PyTorch CPU, standalone ONNX Runtime FP32, and Node.js WASM.

---

## References

1. J. Ballé et al. *Variational Image Compression with a Scale Hyperprior.* ICLR, 2018.
2. D. Minnen, J. Ballé, and G. Toderici. *Joint Autoregressive and Hierarchical Priors for Learned Image Compression.* NeurIPS, 2018.
3. J. Ballé, N. Johnston, and D. Minnen. *Integer Networks for Data Compression with Latent-Variable Models.* ICLR, 2019.
4. H. Sun, L. Yu, and J. Katto. *Learned Image Compression with Fixed-point Arithmetic.* IEEE PCS, 2021.
5. D. He et al. *Post-Training Quantization for Cross-Platform Learned Image Compression.* `arXiv:2202.07513`, 2022.
6. D. He et al. *ELIC: Efficient Learned Image Compression with Unevenly Grouped Space-Channel Contextual Adaptive Coding.* CVPR, 2022.
7. E. Koyuncu et al. *Device Interoperability for Learned Image Compression with Weights and Activations Quantization.* IEEE PCS, 2022.
8. K. Tian, Y. Guan, J. Xiang, J. Zhang, X. Han, and W. Yang. *Towards Real-Time Neural Video Codec for Cross-Platform Application Using Calibration Information (`CIT`).* ACM MM, 2023 (`arXiv:2309.11276`).
9. J. Shi, M. Lu, and Z. Ma. *Rate-Distortion Optimized Post-Training Quantization for Learned Image Compression (`RDO-PTQ`).* IEEE TCSVT, 2023 (`arXiv:2211.02854`).
10. E. Koyuncu, T. Solovyev, J. Sauer, E. Alshina, and A. Kaup. *Quantized Decoder in Learned Image Compression for Deterministic Reconstruction.* IEEE ICASSP, 2024 (`arXiv:2312.11209`).
11. Y. Zhang. *HAMP-LIC: Hessian-Aware Mixed-Precision Post-Training Quantization for Learned Image Compression.* `arXiv:2608.12239`, 2026.
12. R. A. da Conceição et al. *Cross-Platform Neural Video Coding: A Case Study.* IEEE ISCAS, 2025 (`arXiv:2410.20145`).
13. T. Pärnamaa, M. Lumiste, A. Loot, E. Indenbom, A. Znobishchev, and A. Saabas. *MLVC: A Multi-platform Learned Video Codec for Real-World Deployment.* ECCV, 2026 (`arXiv:2606.28027`).
14. J. Bégaint et al. *CompressAI: A PyTorch Library and Evaluation Platform for End-to-End Compression Research.* `arXiv:2011.03029`, 2020.
15. J. Duda. *Asymmetric Numeral Systems: Entropy Coding Combining Speed of Huffman Coding with Compression Rate of Arithmetic Coding.* `arXiv:1311.2540`, 2013.
16. R. Bamler. *Understanding Entropy Coding With Asymmetric Numeral Systems (ANS): A Statistician's Perspective (`constriction`).* `arXiv:2201.01741`, 2022.
17. J. Li, B. Li, and Y. Lu. *Neural Video Compression with Feature Modulation (`DCVC-FM`).* CVPR, 2024.
18. Z. Jia et al. *Towards Practical Real-Time Neural Video Compression (`DCVC-RT`).* CVPR, 2025.
19. J. Li et al. *Ultra-Fast Neural Video Compression (`DCVC-UF`).* CVPR, 2026 (`arXiv:2606.04410`).
20. Z. Jia et al. *PULSE: Unlocking Practical Image Compression on Single-Thread CPU.* `arXiv:2609.18602`, 2026.
21. A. Défossez et al. *High Fidelity Neural Audio Compression (`EnCodec`).* TMLR, 2023.
22. R. Kumar et al. *High-Fidelity Audio Compression with Improved RVQGAN (`DAC`).* NeurIPS, 2023.
23. A. Défossez et al. *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue (`Mimi`).* `arXiv:2410.00037`, 2024.
24. S. Welker et al. *FlowDec: A Flow-Based Full-Band General Audio Codec with High Perceptual Quality.* ICLR, 2025.
25. B. Bross et al. *Overview of the Versatile Video Coding (`VVC`) Standard and Its Applications.* IEEE TCSVT, 2021.
26. A. Wieckowski et al. *VVenC: An Open and Optimized VVC Encoder Implementation.* IEEE ICIP, 2021.
27. A. Mercat, M. Viitanen, and J. Vanne. *UVG Dataset: 50/120fps 4K Sequences for Video Codec Analysis and Development.* ACM MMSys, 2020.
28. G. Bjøntegaard. *Calculation of Average PSNR Differences between RD-Curves (`BD-Rate`).* ITU-T VCEG-M33, 2001.
29. J. Ascenso, E. Alshina, and T. Ebrahimi. *The JPEG AI Standard: Providing Efficient Human and Machine Visual Data Consumption (ISO/IEC 6048).* IEEE MultiMedia, 2023.
30. T. Ladune, P. Philippe, F. Henry, G. Clare, and T. Leguay. *COOL-CHIC: Coordinate-based Low Complexity Hierarchical Image Codec.* ICCV, 2023.
31. K. Arunruangsirilert, H. Sun, and J. Katto. *Streamable Neural Video Compression: A Mixed Precision Approach for Cross-Platform Deployment.* `arXiv:2608.00483`, 2026.
32. A. B. Koyuncu et al. *Contextformer: A Transformer with Spatio-Channel Attention for Context Modeling in Learned Image Compression.* ECCV, 2022.
33. R. K. Mantiuk et al. *ColorVideoVDP: A Visual Difference Predictor for Image, Video and Display Distortions.* ACM Trans. Graph. (SIGGRAPH), 2024.
34. C. Chen et al. *TOPIQ: A Top-Down Approach from Semantics to Distortions for Image Quality Assessment.* IEEE TIP, 2024.
35. R. Zhang et al. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (`LPIPS`).* CVPR, 2018.
36. Z. Wang et al. *Image Quality Assessment: From Error Visibility to Structural Similarity (`SSIM`).* IEEE TIP, 2004.

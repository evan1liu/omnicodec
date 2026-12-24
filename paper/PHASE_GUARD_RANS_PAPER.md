# PhaseGuard: Zero-Retraining Cross-Hardware Deterministic Neural Entropy Coding via Phase-Guarded Quantization Trailers

**Evan Liu**  
*Independent Researcher — University of Wisconsin–Madison*  
*December 2026*

---

## Abstract

Floating-point non-determinism across heterogeneous hardware blocks interoperable deployment of neural media codecs. When encoder and decoder neural entropy priors run on distinct backends (CUDA, Apple Silicon MPS, x86-64/ARM64 CPU, ONNX Runtime, or browser WebAssembly), IEEE-754 FP32 discrepancies of $10^{-4}$ can shift a single coordinate across a probability-bin boundary, triggering catastrophic range Asymmetric Numeral Systems (`rANS`) desynchronization across tens of thousands of symbols. Prior remedies require integer-only retraining, architecture-specific post-training quantization (PTQ), or discarding per-element priors at heavy bitrate loss.

We introduce **PhaseGuard**, a **zero-retraining**, encoder-only mechanism equipping unmodified pretrained FP32 neural entropy models with provable cross-hardware determinism via compact phase-guarded quantization trailers. We instantiate PhaseGuard for two prior families: **`PGV5` (`OVY5`)** for continuous scalar-parameter priors (log-scale quantization, centered dyadic zig-zag group phases, sparse delta-coded overrides) and **`PG01`** for categorical simplex priors (tail-collapsed exact-integer PMFs, adaptive margins, max-clearance fallback). Whenever runtime divergence remains strictly below margin $\delta$, both guarantee bit-exact CDF parity across Python, Rust, NumPy, and JavaScript/WASM decoders without altering weights or architectures. We also derive a closed-form occupancy model predicting override onset at $2\delta G=O(1)$ and isolate an $8{,}225\times$ pre-memory `uint8` keyframe rounding amplification in stateful video decoders.

Across three modalities and architectures—unmodified `CompressAI mbt2018_mean` (`144` Kodak24 bitstreams, `51.90M` symbols), 1080p `DCVC-UF HT-L` (`46` CUDA$\to$CPU chunks, `96.09M` elements), and 48 kHz stereo `BiHierAudioPriorV7` (`30` clips, `410,663` symbols)—PhaseGuard yields **zero mismatches** at `+1.91%`, `+3.04%` (`+1.49%` at `QP=60`), and `+3.00%` (`+1.82%` at `q=55`) mean overhead, enabling `max_abs=1/255` (`94.48–96.56 dB`) end-to-end parity across PyTorch MPS, ONNX Runtime FP32, and Node.js WASM.

---

## 1. Introduction

Learned image, audio, and video codecs [1, 2, 13, 15, 18] increasingly rival or surpass classical transform standards across rate–distortion and perceptual regimes. Yet cross-platform deployment—encoding on cloud CUDA GPUs or Apple Silicon MPS while decoding on x86-64/ARM64 CPUs, standalone ONNX Runtime binaries, or browser WebAssembly (`WASM`)—exposes a critical numerical failure mode. Unlike classical `CABAC` engines defined purely in integer arithmetic, neural codecs derive per-element probability parameters (Gaussian scales $\sigma_i$ or categorical PMFs $p_i\in\Delta^{V-1}$) from floating-point neural priors executed independently at encoder and decoder.

Even with identical FP32 weights and deterministic kernels (`allow_tf32=False`), differences in FMA contraction, convolution tiling, reduction order, and math libraries create small divergences—empirically $1.1\times 10^{-4}$ to $3.6\times 10^{-4}$ in normalized quantization-bin coordinates across CUDA, MPS, CPU, and ONNX Runtime (§4). Because `rANS` [11, 12] couples all symbols into one integer state, a single 1-bin flip permanently desynchronizes the remaining stream, corrupting $\approx 36{,}920$ symbols in a 1080p video chunk (§4.5). On unmodified `CompressAI mbt2018_mean` [2, 10] (CUDA FP32 $\to$ CPU FP32, `Kodak24`), unguarded 128-bin and 64-bin scale quantization desynchronize `72/144` and `37/144` bitstreams, respectively (§4.2).

Existing remedies impose severe trade-offs. Integerizing the entropy network—via integer-only training [3, 4], PTQ calibration [5, 7, 9], or bespoke integer-linear architectures (`DCVC-RT` [14], `PULSE` [16])—avoids side-information trailers, but cannot retrofit off-the-shelf pretrained FP32 checkpoints without retraining or calibration, risks accuracy degradation on sensitive layers, and relies on bit-exact integer GEMM kernels lacking uniform support across browser `WASM`/WebGPU and CoreML backends. Conversely, abandoning per-element neural priors for chunk-wide empirical histograms guarantees hardware independence even in BF16/FP16, but forfeits `18%–30%` bitrate (§4.3).

Our key observation is that cross-hardware FP32 divergence is small, merely unaligned with fixed rounding thresholds. Nearly every prior coordinate lies safely inside its quantization bin; desynchronization occurs exclusively on the small fraction ($\approx 2\epsilon_{\text{hw}}$) landing near a half-integer boundary. **PhaseGuard** resolves this strictly at the encoder without modifying model weights or decoder networks: coordinates are grouped into blocks of size $G$, and the encoder selects one compact **phase shift** $\phi_g$ per group that pushes every active coordinate at least $\delta>\epsilon_{\text{hw}}$ away from all quantization boundaries. Any residual colliding element in dense groups is stored in a sparse delta-coded override list, and phases plus overrides are compressed into a lightweight trailer.

We make four falsifiable contributions:
1. **Zero-Retraining `PGV5` (`OVY5`) & `PG01` (§3.1–§3.2):** Phase-guarded quantization trailers for continuous scalar priors (`PGV5`: log-scale bins, dyadic zig-zag phases $\Delta_\phi=7/2048$, exact 24-bit integer Gaussian weights, sparse overrides) and categorical simplex priors (`PG01`: tail-collapsed exact-integer PMFs, adaptive margins, max-clearance fallback), deterministic sufficiency proofs (Theorems 1–2), and a closed-form occupancy model predicting override onset via $2\delta G$.
2. **Three-Modality Validation (§4.2–§4.4):** Zero-retraining verification of `0` mismatches across `148.4M+` elements spanning unmodified `CompressAI mbt2018_mean` (`0/144` desyncs), 96f 1080p `DCVC-UF HT-L` (`0` mismatches on `96.09M` elements; `-19.18%` BD-rate vs. `v4` flat-histogram rANS), and `BiHierAudioPriorV7` (`0/410,663` symbols).
3. **64-Configuration Sensitivity Ablation (§4.5):** Sweeping `(L,G,δ)` across six perturbation levels verifies `64/64` exact compliance for $|\Delta u|<\delta$, sharp $\approx 36{,}920$-symbol cascades above $\delta$, and an override explosion (`0`$\to$`9,404` at $G=1024,\delta=0.01$) matching $(1-2\delta)^G$ theory.
4. **Pre-Memory Keyframe Rounding Discovery (§3.3, §4.6):** Isolation of an $8{,}225\times$ amplification where intermediate `uint8` rounding of decoded keyframes inflates $4.77\times 10^{-7}$ FP32 drift to $|\Delta u_{64}|=0.0371>\delta$, corrupting Chunk 1; propagating unquantized FP32 keyframes cuts drift $167\times$ to $2.22\times 10^{-4}$ and restores `max_abs=1/255` (`94.48–96.56 dB`) parity across PyTorch MPS, ONNX Runtime FP32, and Node.js WASM over 33 frames (4 chunks).

---

## 2. Related Work

**Deterministic Neural Entropy Coding & Integer Arithmetic.** Ballé et al. [3] first identified cross-platform floating-point desynchronization in latent-variable compression and introduced integer-only hyperprior networks trained with integer arithmetic and fixed lookup tables. Sun et al. [4] extended fixed-point inference to full learned image codecs. To remove full retraining requirements, He et al. [5] and Koyuncu et al. [7] developed post-training quantization (PTQ) pipelines using calibration datasets and activation observers to produce integer-arithmetic-only entropy models. Extending this analysis to video, Conceição et al. [9] audited floating-point hyperprior mismatches in Scale-Space Flow and applied static observer-guided quantization to the hyperprior decoding path. Recent production codecs—`DCVC-RT` [14] (integerized video inference) and `PULSE` [16] (INT8/INT32 `MPRI v2` linear CDF prediction)—build integerized entropy modules directly into their architectures. While integer networks eliminate side-information trailers, they tie determinism tightly to quantized weights, calibration distributions, and integer operator parity across target hardware—preventing drop-in deployment of arbitrary pretrained FP32 checkpoints and failing when dynamic INT8 breaks scalar parity in ONNX/WebGPU runtimes. PhaseGuard takes a strictly orthogonal path: **encoder-only phase selection plus sparse overrides** guarantees determinism on unmodified pretrained FP32 networks at a `1.5%–3.0%` trailer cost and zero decoder architectural changes.

**Neural Image, Audio, and Video Codecs.** Learned image compression combines scale or mean-scale hyperpriors [1, 2, 10] with spatial/channel autoregressive context models (`ELIC` [6], `Contextformer` [8]). Neural video codecs (`DCVC-FM` [13], `DCVC-RT` [14], `DCVC-UF` [15]) condition 4-step spatial-causal entropy priors on recurrent temporal memory across multi-frame chunks. Neural audio tokenizers (`EnCodec` [17], `DAC` [18], `Mimi` [19], `FlowDec` [20]) map waveforms into discrete RVQ codes modeled by categorical Transformers over large vocabularies ($V=1024$). PhaseGuard covers both continuous scalar-parameter priors (`PGV5`) and high-cardinality categorical simplex priors (`PG01`).

**Quantized-CDF `rANS` & Portable Browser/Edge Decoding.** Range ANS [11] achieves near-Shannon lossless coding with single-word stack renormalization, standardized in libraries like `constriction` [12]. True cross-platform interoperability across Rust, Python/NumPy, and browser JavaScript (`ONNX Runtime Web` WASM) requires bit-exact fixed-precision integer CDF tables in addition to identical model indices. Both `PGV5` and `PG01` construct exact integer weights ($\le 2^{24}$ and $\le 2^{20}$, strictly below IEEE-754 float64's $2^{53}$ exact-integer threshold), ensuring 0-ULP identical 24-bit `constriction` CDF tables across native Rust and pure-JS (`constriction_rans.js`) decoders.

---

## 3. Problem Formulation & The `PhaseGuard` Method

Let an entropy coder encode discrete latent symbols $y=(y_0,\dots,y_{N-1})$ conditioned on quantized prior parameters derived from continuous neural outputs $\theta^{\text{enc}}$ (encoder) and $\theta^{\text{dec}}$ (decoder). In normalized quantization-bin coordinates $u\in[0,L-1]^N$, cross-hardware IEEE-754 FP32 execution induces a bounded divergence:

$$|u^{\text{enc}}_i - u^{\text{dec}}_i| \le \epsilon_{\text{hw}}, \qquad \forall i\in\{0,\dots,N-1\}.$$

Standard nearest-bin quantization $q_L(u)=\operatorname{clip}(\lfloor u+\tfrac{1}{2}\rfloor,0,L-1)$ exhibits discontinuities at every half-integer $\mathbb{Z}+\tfrac{1}{2}$. For approximately uniform fractional parts $\operatorname{frac}(u_i)=u_i-\lfloor u_i\rfloor$, encoder and decoder straddle a boundary with probability $\approx \mathbb{E}[|u^{\text{enc}}_i-u^{\text{dec}}_i|]\sim O(\epsilon_{\text{hw}})$, yielding tens to hundreds of index flips across $N\sim 10^6\text{–}10^8$ latents. Because `rANS` inverts a single coupled integer state $X\leftarrow\lfloor X/2^{24}\rfloor f(s)+(X\bmod 2^{24})-\operatorname{CDF}(s)$, even a single 1-bin flip permanently desynchronizes all remaining symbols (`~36,920` corrupted symbols in one 1080p chunk; §4.5).

```mermaid
flowchart LR
    subgraph Enc["Encoder (CUDA / MPS FP32)"]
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

Each group of $G$ elements (`G=512`) stores a 1-byte phase index $k\in\{0,\dots,255\}$ indexing a **centered dyadic zig-zag LUT** with step $\Delta_\phi=7/2048$:

$$s_k=\begin{cases}0,&k=0,\\ (k+1)/2,&k\text{ odd},\\ -k/2,&k>0\text{ even},\end{cases}\qquad \phi_k=s_k\cdot\frac{7}{2048}\in[-0.434082,\,+0.4375].$$

This construction provides: (i) **0-ULP binary representation** across Python/Rust/JS ($7/2048=7\cdot 2^{-11}$); (ii) **floor-element immunity**, since $|\phi_k|\le 0.4375<0.5-\delta$ ensures clamped floor scales ($u_i=0$, up to `84.7%` of latents at low QP) never cross $\pm 0.5$ and always quantize to bin $0$; and (iii) **Zstd compressibility**, as searching $k=0,1,\dots,255$ prefers $k=0$ and early-skips any group with $\max_{i\in g}u_i\le\max(0,0.5-\delta)$ straight to $k_g=0$.

**Group Search, Sparse Overrides, & 24-Bit Integer Gaussian CDFs.** Concatenated causal-step elements are partitioned into $N_g=\lceil N/G\rceil$ groups. Group $g$ selects the smallest $k$ satisfying $|\operatorname{frac}(u_i+\phi_k)-\tfrac{1}{2}|\ge\delta$ ($\delta=0.002$) for all valid $i\in g$. Any unresolved group keeps $k_g=0$ and appends *only* its colliding elements ($|\operatorname{frac}(u_i)-\tfrac{1}{2}|<\delta$) to a sparse override list $O=\{(i,q_L(u_i;0))\}$, delta-coded as `<u4` gaps plus `uint8` bins (`zstd` level 6). The `OVY5` bitstream packs a 26-byte header (`>4sBBHHIIII`, with all-zero fast-path flag `0x10`), Zstd phases, Zstd overrides, and bin-grouped `rANS` bytes. Each bin $b\in\{0,\dots,L-1\}$ uses precomputed 32-point midpoint-integrated discrete Gaussian weights over $N_{\text{sym}}=2M_{\text{sym}}+1$ symbols ($M_{\text{sym}}=127$ video, $1023$ image) quantized to exact integers summing to $W_{\text{free}}=2^{24}-N_{\text{sym}}$ (`16,776,961` for $N_{\text{sym}}=255$, residual absorbed into $s=0$). Thus `constriction`'s `Categorical(perfect=False)` scale is identically `1.0` with 0-ULP CDF parity across Rust and JS. Within each causal step, elements are stably sorted by bin (`argsort(bins, kind="stable")`) and coded against the $L$ static tables.

> **Theorem 1 (Deterministic Zero-Drift Sufficiency for `PGV5`).** *Let $(\{\phi_{k_g}\},O)$ be generated by `PGV5` with margin $\delta>0$ from $u^{\text{enc}}\in[0,L-1]^N$. If $|u^{\text{enc}}_i-u^{\text{dec}}_i|<\delta$ for every $i\notin O$, then $q^{\text{dec}}_i=q^{\text{enc}}_i$ for all $i\in\{0,\dots,N-1\}$, guaranteeing bit-exact `rANS` recovery $y^{\text{dec}}=y^{\text{enc}}$.*

*Proof.* For $i\in O$, the override list supplies $q^{\text{dec}}_i=q^{\text{enc}}_i$. For $i\notin O$, $v^{\text{enc}}_i=u^{\text{enc}}_i+\phi_{k_{g(i)}}$ satisfies $|\operatorname{frac}(v^{\text{enc}}_i)-\tfrac{1}{2}|\ge\delta$, so $v^{\text{enc}}_i\in[m-\tfrac{1}{2}+\delta,\,m+\tfrac{1}{2}-\delta]$ where $m=\lfloor v^{\text{enc}}_i+\tfrac{1}{2}\rfloor$. Since $|v^{\text{dec}}_i-v^{\text{enc}}_i|=|u^{\text{dec}}_i-u^{\text{enc}}_i|<\delta$, we obtain $v^{\text{dec}}_i\in(m-\tfrac{1}{2},m+\tfrac{1}{2})$, hence $\lfloor v^{\text{dec}}_i+\tfrac{1}{2}\rfloor=m$ and $q^{\text{dec}}_i=\operatorname{clip}(m,0,L-1)=q^{\text{enc}}_i$. Identical bin indices invoke identical exact-integer 24-bit `rANS` CDF sequences, recovering $y^{\text{dec}}=y^{\text{enc}}$. $\square$

**Closed-Form Occupancy Phase-Transition Model.** For a group with $G_{\text{eff}}\le G$ active coordinates ($u_i>0.5-\delta$) having approximately i.i.d. uniform fractional parts, single-phase clearance probability is $P_1(G_{\text{eff}},\delta)=(1-2\delta)^{G_{\text{eff}}}\approx e^{-2\delta G_{\text{eff}}}$. Over phase span $\Phi_{\text{span}}=255\cdot\tfrac{7}{2048}\approx 0.8716$, neighboring phases closer than $2\delta$ overlap, giving $K_{\text{eff}}\approx\min(K,\Phi_{\text{span}}/\max(2\delta,\Delta_\phi))$ effectively independent trials and clearance probability:

$$P_K(G_{\text{eff}},\delta)\approx 1-\left(1-(1-2\delta)^{G_{\text{eff}}}\right)^{K_{\text{eff}}}.$$

The crowding parameter $\lambda=2\delta G$ predicts a sharp transition: shipped `OVY5` ($G=512,\delta=0.002\implies\lambda=2.05$, $P_1=0.1285$, $1-P_K<10^{-12}$) yields zero overrides; $\lambda=10.24$ ($G=1024,\delta=0.005$ or $G=512,\delta=0.01\implies P_1=3.0\times 10^{-5}$) triggers override onset; and $\lambda=20.48$ ($G=1024,\delta=0.01\implies P_1=9.5\times 10^{-10}$, $P_K<10^{-7}$) forces dense groups to exhaust all 256 phases and explode overrides (§4.5).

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

For discrete RVQ audio transformers (`BiHierAudioPriorV7`, $V=1024$; `omnicodec/neural/audio_v7_prior.py`), guarding all $V$ entries of $p_r=\operatorname{softmax}(z_r)\in\Delta^{V-1}$ would crowd the boundary zone with hundreds of tiny tail entries. **`PG01`** prevents tail crowding via **tail-collapsed exact-integer simplex quantization**.

Let $S=256$ (`PG_SCALE=256`), group size $G_{\text{aud}}=4$ rows ($4\times 1024=4{,}096$ entries/group), $u_{r,j}=S\cdot p_{r,j}$, and adaptive margin $m_{r,j}=\max(\delta_{\text{abs}},\delta_{\text{rel}}u_{r,j})$ ($\delta_{\text{abs}}=5\times 10^{-5}$, $\delta_{\text{rel}}=1.5\times 10^{-4}$, matching softmax sensitivity $|\Delta p_j|\le 2p_j\|\Delta z\|_\infty$). For phase $\phi_k=k/256$ ($k\in\{0,\dots,255\}$) and $v_{r,j}=u_{r,j}+\phi_k$, we collapse counts $<2$ to zero:

$$q_{r,j}=\begin{cases}\lfloor v_{r,j}+\tfrac{1}{2}\rfloor,&\lfloor v_{r,j}+\tfrac{1}{2}\rfloor\ge 2,\\ 0,&\text{otherwise.}\end{cases}$$

Because every $v_{r,j}<1.5$ maps identically to $0$, discontinuities exist *only* at half-integers $1.5,2.5,3.5,\dots$, so `PG01` guards only active entries with $v_{r,j}\ge 1.5-m_{r,j}$ (bounded by $\sum_j u_{r,j}=256$ to at most $\le 256$, typically $15\text{–}45$ head entries/row). If all $256$ phases fail on a rare group, a deterministic **max-clearance fallback** chooses $k^*=\arg\max_k\min_{v_{r,j}(k)\ge 1.5-m_{r,j}}|\operatorname{frac}(v_{r,j}(k))-\tfrac{1}{2}|/m_{r,j}$.

With $n_{\text{tail}}(r)=\max(1,\sum_j\mathbb{I}[q_{r,j}=0])$ and $\text{rem}_2(r)=\max(1,2(S-\sum_j q_{r,j}))$, `PG01` constructs exact integer `rANS` weights:

$$w_{r,j}=\begin{cases}2\,q_{r,j}\,n_{\text{tail}}(r),&q_{r,j}\ge 2,\\ \text{rem}_2(r),&q_{r,j}=0.\end{cases}$$

Whenever $\sum_j q_{r,j}<S$, $\sum_j w_{r,j}=2Sn_{\text{tail}}\le 2^{19}<2^{20}\ll 2^{53}$, assigning exact probability $q_{r,j}/S$ to head tokens and uniform residual mass across $n_{\text{tail}}$ tail tokens with 0-ULP identical sums across Python, Rust, and JS. Phase bytes are `zlib`-compressed in a `PG01` trailer.

> **Theorem 2 (Zero-Drift Simplex Quantization Sufficiency for `PG01`).** *For any group $g$ cleared by `PG01` with phase $\phi_{k_g}$, if $|u^{\text{dec}}_{r,j}-u^{\text{enc}}_{r,j}|<m_{r,j}$ for all $(r,j)\in g$, then $q^{\text{dec}}_{r,j}=q^{\text{enc}}_{r,j}$ and $w^{\text{dec}}_{r,j}=w^{\text{enc}}_{r,j}$ hold identically for all $j\in\{0,\dots,V-1\}$, yielding bit-exact `rANS` decoding.*

*Proof.* Let $v^{\text{enc}}=u^{\text{enc}}_{r,j}+\phi_{k_g}$, $v^{\text{dec}}=u^{\text{dec}}_{r,j}+\phi_{k_g}$ with $|v^{\text{dec}}-v^{\text{enc}}|<m_{r,j}$. If $v^{\text{enc}}<1.5-m_{r,j}$, then $v^{\text{dec}}<1.5$ and $q^{\text{dec}}_{r,j}=0=q^{\text{enc}}_{r,j}$. Otherwise $v^{\text{enc}}\ge 1.5-m_{r,j}$; clearing the guard forces $|\operatorname{frac}(v^{\text{enc}})-\tfrac{1}{2}|\ge m_{r,j}$, so $v^{\text{enc}}\ge 1.5+m_{r,j}$ and $v^{\text{enc}}\in[n-\tfrac{1}{2}+m_{r,j},\,n+\tfrac{1}{2}-m_{r,j}]$ for $n=\lfloor v^{\text{enc}}+\tfrac{1}{2}\rfloor\ge 2$. Thus $v^{\text{dec}}\in(n-\tfrac{1}{2},n+\tfrac{1}{2})$, giving $q^{\text{dec}}_{r,j}=n=q^{\text{enc}}_{r,j}$. Exact integer weights below $2^{53}$ produce bit-exact identical 24-bit `rANS` CDFs. $\square$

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

Theorem 1 holds *iff* $|u^{\text{enc}}_i-u^{\text{dec}}_i|<\delta$. While FP32-pinned causal loops hold per-layer prior drift to $1\text{–}3\times 10^{-4}\ll\delta=0.002$, cross-runtime testing of `DCVC-UF` [15] across PyTorch MPS, standalone ONNX Runtime FP32, and Node.js WASM revealed an upstream discontinuity.

In `DCVC-UF`, GOP temporal memory is initialized by passing the decoded `PULSE-L` [16] keyframe into `video_dcvc_uf_mem_init`. Although PyTorch and ONNX Runtime FP32 keyframe tensors agree to `4.77×10^-7`, standard pipelines round keyframes to `uint8` (`round(rgb01*255)/255`) before memory initialization. Any pixel within `4.77×10^-7` of $\frac{k+0.5}{255}$ can round oppositely across runtimes, creating a $\pm 1/255=3.92\times 10^{-3}$ jump—an **$8{,}225\times$ rounding amplification**. On `02_nature_action.mp4` (`320×192`, `QP=36`), just **3 flipped pixels** amplified through `feature_adaptor_i`, `temporal_prior_encoder`, and `y_prior_fusion` to $|\Delta u_{64}|=0.0371$ (`18.5×` above $\delta=0.002$), desynchronizing Chunk 1.

**Fix:** Propagating unquantized IEEE-754 FP32 `rgb01` keyframes directly (`decompress_rgb_float01`, `decode_image_oi5p_float01`, `rgbChw01ToYcbcrUnshuffle8`) into `video_dcvc_uf_mem_init` eliminates the discontinuity, reducing Chunk 1 `scales_0` drift **`167×`** to `2.22×10^-4` (`9×` below $\delta$) and restoring multi-runtime parity (§4.6).

---

## 4. Experiments

### 4.1 Experimental Setup

We evaluate PhaseGuard across five backends—NVIDIA Tesla T4 CUDA FP32 (`allow_tf32=False`), x86-64 Linux CPU FP32, Apple Silicon `Darwin-arm64` MPS/CPU FP32 (`OMP_NUM_THREADS=2`), zero-PyTorch Standalone ONNX Runtime FP32 (`CPUExecutionProvider`), and Node.js `onnxruntime-web` WASM FP32 + `constriction_rans.js`—under **all-inclusive bit accounting** (every header, trailer, and override byte counted in `bpp`/`kbps`):
1. **Zero-Shot Image:** Unmodified `CompressAI mbt2018_mean` [2, 10] (`q=1..6`, zero retraining) on `Kodak24` (`N=24`, `144` bitstreams, `51,904,512` symbols).
2. **Autoregressive 1080p Video:** Shipped `OVY5` (`L=64, G=512, δ=0.002`, commit `b34c0a0`) in `DCVC-UF HT-L` [15] (`OmniVideo-V5.4` & Stock `DCVC-UF+OmniKF`, `refiner=None`) on all 7 96-frame 1080p `UVG` sequences [23] in exact ITU-R BT.709 across `QP ∈ {12,24,36,48,60}` (`70` runs; `46` CUDA$\to$CPU chunks, `96,092,160` elements). BD-Rates [24] use Pareto-monotone PCHIP (`min_overlap_frac=0.05`) over `PSNR`, `SSIM` [28], `LPIPS` [27], native 1080p `TOPIQ-FR-PIPAL` [26], `ColorVideoVDP` 30 fps [25], and paused JOD.
3. **Categorical Audio:** Shipped `PG01` in 8-pass `BiHierAudioPriorV7` (`23.18M`, frozen `DAC-44k` [18] M/S RVQ) on `N=30` held-out 48 kHz stereo clips (`Set B`, `q ∈ {8,16,32,55}`, `410,663` symbols).
4. **Sensitivity & Multi-Runtime Parity:** Pure-CPU 64-config `(L,G,δ)` sweep on real `320×192` (`368,640` elements) and block-bootstrapped `1080p` (`2,088,960` elements) chunks, anchored on real `UVG Beauty 1080p` (`QP=36`) and `17f`/`33f` PyTorch MPS$\leftrightarrow$ORT$\leftrightarrow$WASM runs.

### 4.2 Zero-Shot Generalization on `CompressAI mbt2018_mean`

We wrap unmodified stock `CompressAI mbt2018_mean` (`q=1..6`) with `PGV5` (`L=64, G=512, δ=0.002`, $\sigma\in[0.11,256.0]$, $M_{\text{sym}}=1023$), encoding on Tesla T4 CUDA FP32 and decoding on x86-64 CPU FP32 (hyperlatent $z$ verified identical via `torch.equal`).

**Table 1: Zero-shot `PGV5` on unmodified `CompressAI mbt2018_mean` (`Kodak24`, CUDA FP32$\to$CPU FP32, `144` bitstreams, `51,904,512` symbols).**

| `q` | `max\|Δu_64\|` | `g64` (`idx`/PSNR) | `g128` (`idx`/PSNR) | Native* (PSNR) | **`PGV5`** (`ov`/PSNR) | GT PSNR | vs.`g128` | vs.Native | Enc/Dec (`ms`) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `1` | `1.54e-4` | `2/24`(`2`/`26.41`) | `3/24`(`4`/`26.05`) | `2/24`(`16.06`) | **`0/24`**(`0`/`27.70`) | `27.70` | `+3.04%` | `+3.50%` | `17.4/20.6` |
| `2` | `1.88e-4` | `2/24`(`2`/`28.38`) | `9/24`(`10`/`24.76`) | `2/24`(`19.33`) | **`0/24`**(`0`/`29.35`) | `29.35` | `+2.46%` | `+2.70%` | `19.1/20.0` |
| `3` | `1.44e-4` | `5/24`(`6`/`28.05`) | `15/24`(`21`/`21.75`) | `2/24`(`23.58`) | **`0/24`**(`0`/`31.12`) | `31.12` | `+1.91%` | `+2.03%` | `22.3/20.2` |
| `4` | `2.33e-4` | `11/24`(`15`/`24.93`) | `9/24`(`11`/`26.16`) | `2/24`(`28.50`) | **`0/24`**(`0`/`32.94`) | `32.94` | `+1.46%` | `+1.42%` | `24.3/20.3` |
| `5` | `3.54e-4` | `7/24`(`13`/`30.22`) | `20/24`(`37`/`19.57`) | `1/24`(`25.57`) | **`0/24`**(`0`/`34.95`) | `34.95` | `+1.44%` | `+1.44%` | `37.5/33.9` |
| `6` | `3.64e-4` | `10/24`(`21`/`27.85`) | `16/24`(`36`/`23.61`) | `0/24`*(`12.68`) | **`0/24`**(`0`/`36.88`) | `36.88` | `+1.14%` | `+1.05%` | `43.9/35.4` |
| **All** | **`3.64e-4`** | **`37/144`**(`59`) | **`72/144`**(`119`) | **`9/144`*** | **`0/144`**(`0` sym,`0` ov) | — | **`+1.91%`** | **`+2.03%`** | **`27.4/25.1`** |

*\*Native `CompressAI` counts `9/144` exceptions or finite `max|x_hat-x_gt|>0.02`, yet mean CPU PSNR collapses to `12.68–28.50 dB` (vs. `27.70–36.88 dB` GT, including `12.68 dB` at `q=6` with `0/24` flagged)—showing `9/144` is a conservative lower bound as `NaN` C++ rANS failures bypass `nan>0.02` while casting to zero in `uint8`.*

Even under strict FP32 (`max|Δu_64|=3.64×10^-4`), unguarded `g128` desynchronizes **50.0%** (`72/144`; `4,274,114` symbol errors) and `g64` desynchronizes **25.7%** (`37/144`; `2,316,192` errors), losing up to `-15.39 dB`. `PGV5` achieves **`0/144` desyncs**, `0` overrides, `0.0/255` same-decoder pixel diff, and `≤1/255` cross-hardware diff at **`+1.91%`** mean overhead vs. `g128` (`+2.03%` vs. native, `1.07%–2.90%` trailer share) and **`27.4/25.1 ms`** median CPU encode/decode time. As a negative control, CUDA FP16 (`max|Δu_64|=0.274`) and BF16 (`2.514`) violate Theorem 1, causing `2,573–14,591` FP16 mismatches ($\delta=0.002$) and `13,615–80,930` BF16 mismatches even at $(\delta=0.025,G=128)$.

### 4.3 Full 96-Frame 1080p Autoregressive Video (`DCVC-UF HT-L` on `UVG`)

Table 2 audits shipped `OVY5` (`G=512`) inside `OmniVideo-V5.4` across all 7 full 96-frame 1080p `UVG` sequences (`QP=12..60`), verifying `46` chunks (`96,092,160` elements, including all `12` chunks of `Beauty QP=36`) from CUDA FP32 to CPU FP32 (median chunk encode times on Tesla T4 host CPU).

**Table 2: Shipped `OVY5` (`G=512`) rate audit & CUDA$\to$CPU FP32 verification on 96f 1080p `UVG` (`OmniVideo-V5.4`, `46` chunks / `96,092,160` elements).**

| `QP` | `v4` (`bpp`) | `g128` (`bpp`) | **`OVY5`** (`bpp`) | vs.`v4` | vs.`g128` | Trailer/96f (`%`) | `ph=0` | `ov` | Mis.(`OVY5`/`g64`/`g128`) | `max\|Δu_64\|` | Enc (`ms`) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `12` | `0.009961` | `0.007851` | **`0.008253`** | `-17.15%` | `+5.12%` | `9,929B`(`4.84%`) | `82.25%` | **`0`** | **`0`**/`30`/`50` | `1.88e-4` | `114.2` |
| `24` | `0.017436` | `0.013488` | **`0.014018`** | `-19.60%` | `+3.93%` | `13,044B`(`3.74%`) | `73.28%` | **`0`** | **`0`**/`32`/`74` | `1.59e-4` | `121.2` |
| `36` | `0.030896` | `0.023980` | **`0.024639`** | `-20.25%` | `+2.75%` | `16,179B`(`2.64%`) | `62.89%` | **`0`** | **`0`**/`81`/`170` | `2.30e-4` | `129.6` |
| `48` | `0.051857` | `0.041331` | **`0.042113`** | `-18.79%` | `+1.89%` | `19,137B`(`1.83%`) | `52.29%` | **`0`** | **`0`**/`58`/`124` | `2.51e-4` | `142.9` |
| `60` | `0.075367` | `0.061756` | **`0.062678`** | `-16.84%` | `+1.49%` | `22,450B`(`1.44%`) | `40.31%` | **`0`** | **`0`**/`63`/`152` | `2.89e-4` | `162.9` |
| **Mean/Sum** | — | — | — | **`-18.53%`** | **`+3.04%`** | — | **`62.20%`** | **`0`** (`0/70`) | **`0`**/**`264`**/**`570`** | **`2.89e-4`** | **`134.1`** |

`OVY5` achieves **`0` mismatches** across `96.09M` elements (vs. `264` `g64` and `570` `g128` flips; `max|Δu_64|=0.000289`), **`0` overrides across all 70 UVG runs** (`35` `V5.4` + `35` Stock `DCVC-UF+OmniKF`), and `0.0000 dB` pixel parity vs. `v4`. On Stock `DCVC-UF+OmniKF`, `OVY5` saves `6.66%–18.64%` vs. `v4` at `+1.97%–6.27%` vs. `g128`.

Table 3 reports BT.709 `UVG` BD-Rates with exact `OVY5` trailers included. Per `cvvdp_video_jod_30fps_evaluator_audit` in `video_ovy5_uvg_exact.json`, `CVVDP 30fps` uses `bd_rate_pct_matched_anchor_jod30` (matching the anchor evaluator's identical-pixel display preset, `9.12–9.80 JOD`).

**Table 3: Full-rigor BT.709 `UVG` (`7×1080p`, `96f`) BD-Rate (`%`, negative = `OmniVideo-V5.4 OVY5` saves bits, `bd_rate_pct_matched_anchor_jod30`).**

| Reference Anchor | `PSNR` | `SSIM` | `LPIPS` | `TOPIQ-FR` | `CVVDP 30fps` | `CVVDP Paused` | Wins/6 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `OmniVideo-V5.4 (v4 flat-hist)` | **`-19.18%`** | **`-19.19%`** | **`-19.21%`** | **`-19.17%`** | **`-19.16%`** | **`-19.18%`** | **6/6** |
| `OmniVideo-V5.4 (ideal g128)` | `+3.10%` | `+3.16%` | `+3.14%` | `+3.28%` | `+3.47%` | `+3.05%` | *(det. cost)* |
| `DCVC-RT` (CVPR 2025) [14] | **`-0.78%`** | **`-9.20%`** | **`-46.44%`** | **`-18.59%`** | **`-15.68%`** | **`-15.90%`** | **6/6** |
| `SVT-AV1 LD` | **`-41.02%`** | **`-29.51%`** | **`-30.99%`** | **`-28.07%`** | `+71.19%` | **`-31.38%`** | **5/6** |
| `x265 medium` | **`-45.12%`** | **`-30.90%`** | **`-11.62%`** | **`-21.03%`** | `+53.35%` | **`-29.03%`** | **5/6** |
| `VVC --preset medium LD` [21, 22] | **`-16.40%`** | `+1.39%` | **`-39.86%`** | **`-6.77%`** | `+94.89%` | **`-1.08%`** | **4/6** |
| `Stock DCVC-UF+OmniKF (OVY5)` | `+6.66%` | `+0.59%` | **`-6.07%`** | **`-10.90%`** | **`-18.66%`** | **`-4.23%`** | **4/6** (4/4 perc.) |
| `VVC --preset medium RA` *(32f)* | `+44.39%` | `+59.30%` | `+7.97%` | `+36.23%` | `+174.06%` | `+47.19%` | **0/6** |

`OVY5` recovers **`-19.18%` BD-rate** over `v4` at `+3.05%–3.47%` over ideal `g128`, winning 6/6 vs. `DCVC-RT`, 5/6 vs. `SVT-AV1 LD` and `x265 medium`, and 4/6 vs. `VVC medium LD` (while trailing `VVC medium LD` on `SSIM` `+1.39%` and 96f temporal `CVVDP` `+94.89%`, and bidirectional `VVC RA` 0/6). Increasing group size from `G=256` (`video_pg64_bdrates.json`) to shipped `G=512` saves an extra **`-0.86%` to `-0.98%` BD-rate**.

### 4.4 Categorical Autoregressive Audio (`PG01` on `BiHierAudioPriorV7`)

Table 4 decomposes `PG01` overhead vs. an unguarded float64 softmax oracle on `BiHierAudioPriorV7` (`N=30` held-out 48 kHz stereo clips, `410,663` RVQ symbols).

**Table 4: `PG01` bitrate decomposition & noise immunity on `BiHierAudioPriorV7` (`N=30` 48 kHz stereo clips, `410,663` symbols).**

| `q` | Symbols | Unguarded (`kbps`) | **`PG01`** (`kbps`) | vs.Shannon | Tail-Collapse | Phase Trailer | **Total Ovh.** | Exact/`±1e-4` Mis. |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `8` | `52,836` | `3.4552` | **`3.6534`** | `+0.163%` | `+1.778%` | `+3.903%` | **`+5.681%`** | **`0/0`** |
| `16` | `103,574` | `6.8760` | **`7.0498`** | `+0.091%` | `+0.247%` | `+2.247%` | **`+2.494%`** | **`0/0`** |
| `32` | `120,829` | `8.0585` | **`8.2235`** | `+0.063%` | `+0.062%` | `+1.952%` | **`+2.014%`** | **`0/0`** |
| `55` | `133,424` | `8.7268` | **`8.8891`** | `+0.063%` | **`-0.065%`** | `+1.888%` | **`+1.823%`** | **`0/0`** |
| **Mean/Sum** | **`410,663`** | — | — | **`+0.095%`** | **`+0.505%`** | **`+2.498%`** | **`+3.003%`** | **`0/0`** |

Mean total overhead is **`+3.003%`** (`+1.823%` at `q=55`), comprising `+2.498%` `zlib` phase trailers (`+0.16–0.20 kbps`) and `+0.505%` tail-collapsing cost (which slightly *reduces* `rANS` bytes by `-0.065%` at `q=55` by regularizing noisy long-tail logits). All `410,663` symbols decode with **`0` mismatches** identically and under `±10^-4` uniform FP32 logit noise, and verify MPS$\leftrightarrow$CPU$\leftrightarrow$ONNX CPU parity (`0/7,805` test mismatches, `148.76 dB` PSNR in `tests/test_audio_rans_cross_device.py`).

### 4.5 64-Configuration Sensitivity & Occupancy Phase-Transition Ablation

We sweep all `64` combinations of $L\in\{16,32,64,128\}$, $G\in\{128,256,512,1024\}$, and $\delta\in\{5\times 10^{-4},2\times 10^{-3},5\times 10^{-3},10^{-2}\}$ (plus 4 unguarded $\delta=0$ baselines) across six perturbation amplitudes $|\Delta u|\in\{2\times 10^{-4},5\times 10^{-4},1.9\times 10^{-3},4\times 10^{-3},6\times 10^{-3},1.2\times 10^{-2}\}$ on real `320×192` chunks (`368,640` elements) and block-bootstrapped `1080p` chunks (`2,088,960` elements).

**Table 5: Curated slice of the 64-config `PGV5` sensitivity ablation (`1080p`, `2,088,960` elements, ideal `L=128` `rANS=14,152 B`, pure ARM64 CPU).** *All `64/64` configs on both `320×192` and `1080p` achieved `0` mismatches whenever $|\Delta u|<\delta$.*

| Config `(L,G,δ)` | $2\delta G$ | `rANS`(B) | Trailer(B) | Overrides (`ov_z`) | vs.`L=128` | `ph=0` | Enc/Dec(`ms`) | Mis@`1.9e-3` | Mis@`4e-3` | Mis@`1.2e-2` |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Unguarded `(16,—,0)` | `0.00` | `14,412` | `44` | `0`(`0`) | `+1.84%`* | `100%` | `42.0/66.5` | `37,424` | `37,286` | `37,336` |
| Unguarded `(64,—,0)` | `0.00` | `14,172` | `44` | `0`(`0`) | `+0.14%`* | `100%` | `38.7/65.8` | `36,949` | `36,841` | `36,912` |
| Unguarded `(128,—,0)` | `0.00` | `14,152` | `44` | `0`(`0`) | `0.00%`* | `100%` | `39.0/66.4` | `37,164` | `36,778` | `36,723` |
| `(64,128,0.002)` | `0.51` | `14,172` | `2,647` | `0`(`0`) | `+18.85%` | `83.9%` | `49.6/79.1` | **`0`** | `36,788` | `36,825` |
| `(64,256,0.002)` | `1.02` | `14,172` | `1,965` | `0`(`0`) | `+14.03%` | `70.4%` | `46.4/74.9` | **`0`** | `36,803` | `36,816` |
| `(64,512,0.0005)` | `0.51` | `14,172` | `706` | `0`(`0`) | `+5.13%` | `83.0%` | `42.1/67.6` | `36,891` | `36,799` | `36,853` |
| **`(64,512,0.002)` [Ship]** | **`2.05`** | **`14,172`** | **`1,439`** | **`0`(`0`)** | **`+10.31%`** | **`49.7%`** | **`44.8/66.3`** | **`0`** | **`36,920`** | **`36,849`** |
| `(64,512,0.005)` | `5.12` | `14,172` | `2,366` | `0`(`0`) | `+16.86%` | `22.1%` | `64.4/66.8` | **`0`** | **`0`** | `36,729` |
| `(64,512,0.010)` | `10.24` | `14,176` | `5,436` | `685`(`1,815`) | `+38.58%` | `9.0%` | `251.8/72.5` | **`0`** | **`0`** | `36,842` |
| `(64,1024,0.002)` | `4.10` | `14,172` | `999` | `0`(`0`) | `+7.20%` | `23.4%` | `51.6/67.4` | **`0`** | `36,931` | `36,801` |
| `(64,1024,0.005)` | `10.24` | `14,176` | `1,933` | `41`(`151`) | `+13.83%` | `4.9%` | `206.6/74.2` | **`0`** | **`0`** | `36,665` |
| `(64,1024,0.010)` | `20.48` | `14,176` | `21,637` | **`9,404`**(`20,534`) | **`+153.06%`** | `68.8%`† | `891.4/67.8` | **`0`** | **`0`** | `36,844` |
| `(128,1024,0.002)` [Par.] | `4.10` | `14,152` | `989` | `0`(`0`) | `+6.99%` | `25.3%` | `49.3/65.2` | **`0`** | `36,904` | `36,896` |
| `(32,1024,0.0005)` [Par.] | `1.02` | `14,196` | `437` | `0`(`0`) | `+3.40%` | `80.0%` | `51.4/84.2` | `37,194` | `36,856` | `37,106` |

*\*Unguarded rows show rANS-only overhead vs. `L=128`, and already fail at `Δu=2×10^-4` (`125/151/166` bin flips; `37,363/36,859/36,808` symbol errors). †`ph=0` rebounds at `(64,1024,0.01)` because unresolved groups revert to `ph=0` + overrides (Algorithm 1).*

All `64/64` configs obey Theorem 1 without exception, jumping from `0` errors below $\delta$ to `~36,920`-symbol cascades above $\delta$. Overrides track $2\delta G$ sharply: `0` for $2\delta G\le 5.12$, onset at $2\delta G=10.24$ (`41` and `685`), and explosion to **`9,404` overrides** (`+153.06%`, `891.4 ms` enc; `10,072` at `L=128`) at $2\delta G=20.48$. Shipped `OVY5` (`64,512,0.002`) trades `470 B` vs. Pareto-best `(128,1024,0.002)` for $2\times$ occupancy headroom ($2\delta G=2.05$ vs. $4.10$), half the CDF footprint, and `+0.141%` bin loss vs. `L=128`. (The `+10.31%` reflects the sparse bootstrapped payload; on real full-HD `UVG Beauty QP=36`, the `1,449 B` trailer is `6.33%` of $y$ and `2.64%` of 96f total rate.)

### 4.6 End-to-End Multi-Runtime Interoperability & Microbenchmarks

Table 6 verifies full `.omni` container interoperability across PyTorch MPS, zero-PyTorch Standalone ORT FP32 (`decode_standalone.py`), and Node.js ORT Web WASM (`web_player/omni_decoder.js`), alongside Apple Silicon ARM64 CPU (2-thread) microbenchmarks (`pgv5_pg01_verified_microbench.json`).

**Table 6: End-to-end `OVY5` cross-runtime parity (`17f`/`33f`) and pure-CPU 1080p microbenchmarks.**

| Benchmark / Runtime Pair | Setting & Payload | `max\|Δu_64\|` | `rANS` Mis. | `max_abs` (`u8`) | `mean_abs` (`u8`) | `PSNR` (dB) | Rate / Latency Summary |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **Pre-Fix (`u8` KF)** `PyTorch`$\leftrightarrow$`ORT` | `17f` (`2` ch, `320×192`, `QP=36`) | `0.0371`(`8,225×`) | **Desync (Ch.1)** | Corrupt | — | Failed | Violates `\|Δu\|<0.002` |
| **Post-Fix (FP32)** `PyTorch`$\leftrightarrow$`ORT` | `17f` (`2` ch, `8,163 B`, `5.34×`) | `2.22e-4`(`167×`$\downarrow$) | **`0`** | **`1/255`** | `0.000016` | **`96.02`** | `torch_imported=false` |
| **Post-Fix (FP32)** `PyTorch`$\leftrightarrow$`WASM` | `17f` (`2` ch, `8,163 B`) | `<2.5e-4` | **`0`** | **`1/255`** | `0.000019` | **`95.31`** | Pure-JS `VideoV5YDecoder` |
| **Post-Fix (FP32)** `ORT`$\leftrightarrow$`WASM` | `17f` (`2` ch, `8,163 B`) | `<2.5e-4` | **`0`** | **`1/255`** | `0.000014` | **`96.56`** | Native$\leftrightarrow$Browser |
| **Post-Fix (FP32)** `PyTorch`$\leftrightarrow$`ORT` | **`33f` (`4` ch, `8,893 B`, `8.45×`)** | `<2.5e-4` | **`0`** | **`1/255`** | `0.000023` | **`94.48`** | All 33f `≤1/255` |
| **Post-Fix (FP32)** `PyTorch`$\leftrightarrow$`WASM` | **`33f` (`4` ch, `8,893 B`)** | `<2.5e-4` | **`0`** | **`1/255`** | `0.000022` | **`94.64`** | All 33f `≤1/255` |
| **Post-Fix (FP32)** `ORT`$\leftrightarrow$`WASM` | **`33f` (`4` ch, `8,893 B`)** | `<2.5e-4` | **`0`** | **`1/255`** | `0.000015` | **`96.29`** | All 33f `≤1/255` |
| **Real `UVG Beauty 1080p` (`G=512`)** | `2,088,960` elems (`24,341 B` vs.`v4 32,293 B`) | Pert.`±5e-4` | **`0`**(`0` ov) | `0/255` vs.`v4` | `0.0` | `∞` | **`-24.62%`** $y$-save; `1,449 B` tr; `44.5/66.7 ms` |
| **Real `UVG Beauty 1080p` (`G=256`)** | `2,088,960` elems (`24,776 B`, `1,884 B` tr) | Pert.`±5e-4` | **`0`**(`0` ov) | `0/255` vs.`v4` | `0.0` | `∞` | `G=512` tr=**`0.7691×`**; `40.4/66.0 ms` |
| **Real `02_nature_action` (`320×192`)** | `17f`, `QP=24/36/48`, `2` P-chunks | Exact CPU | **`0`**(`0` ov) | `0/255` vs.`v4` | `0.0` | `∞` | **`-28.93%`** P-chunk (`-31.02%` $y$-save) |

Over 33 consecutive frames (4 stateful `OVY5` chunks with zero memory resets), all three runtime pairs agree within **`1/255`** worst-case pixel error (**`94.48–96.56 dB`** PSNR, `0.0014%–0.0023%` 1-LSB rounding pixels) with zero `rANS` errors. On real `UVG Beauty 1080p` (`QP=36`), `OVY5` (`G=512`) cuts $y$-bytes by **`-24.62%`** over `v4` with a `1,449 B` trailer (`0.7691×` of `G=256`) in **`44.46 ms` encode / `66.65 ms` decode** on two ARM64 CPU threads.

---

## 5. Limitations, Scope & Broader Impact

PhaseGuard's guarantees are strictly bounded by its hypotheses:

1. **No Cross-Precision (FP16/BF16/INT8) Guarantee:** Theorems 1–2 require $|\Delta u|<\delta$. Running the entropy prior in CUDA FP16 (`max|Δu_64|=0.080` on `DCVC-UF`, `0.274` on `mbt2018_mean`) or BF16 (`1.052–2.514`) violates $\delta=0.002$ by orders of magnitude (`3,828–80,930` mismatches). PhaseGuard therefore requires IEEE-754 FP32 execution (`allow_tf32=False`) for the entropy prior (and recurrent video memory), while leaving non-causal encoder/synthesis transforms unconstrained.
2. **Ultra-Low-Bitrate Trailer Cost:** Because trailer size scales with $N/G$ rather than symbol entropy, relative overhead rises at ultra-low rates (`+3.04%` Kodak `q=1`, `+5.12%` UVG `QP=12`, `+5.68%` audio `q=8`) versus moderate/high rates (`+1.14%`, `+1.49%`, `+1.82%`). Purpose-trained integer codecs remain preferable when zero side-information overhead justifies full retraining and custom integer kernels.
3. **Upstream Discontinuities in Stateful Decoders:** PhaseGuard protects quantization at the prior boundary, not non-continuous operations upstream of recurrent states. As shown by our $8{,}225\times$ keyframe `uint8` rounding discovery (§3.3), stateful cross-runtime pipelines must preserve continuous FP32 state handoffs and retain periodic GOP resets over arbitrarily long streams.
4. **Hardware Coverage & Broader Impact:** Empirical validation covers NVIDIA Tesla T4 (CUDA FP32), Apple Silicon (ARM64 MPS/CPU), x86-64 CPU, ONNX Runtime CPU EP, and Node.js WASM; AMD ROCm, Intel XPU, and mobile NPUs remain future validation targets. Enabling zero-retraining cross-platform decoding of open FP32 neural codecs lowers engineering barriers to reproducible compression research and open browser/desktop media interoperability without proprietary integer-runtime lock-in.

---

## 6. Conclusion

We presented **PhaseGuard**, a zero-retraining, encoder-only framework reframing cross-hardware deterministic neural entropy coding as lightweight group phase alignment. By shifting continuous scale coordinates (`PGV5`/`OVY5`) or tail-collapsed simplex probabilities (`PG01`) clear of rounding boundaries by $\delta>\epsilon_{\text{hw}}$ and building exact-integer 24-bit `rANS` CDFs, PhaseGuard guarantees bit-exact symbol recovery across heterogeneous FP32 runtimes without modifying weights or architectures. Across `148.4M+` verified elements spanning `CompressAI mbt2018_mean`, 1080p `DCVC-UF HT-L`, and 48 kHz stereo `BiHierAudioPriorV7`, PhaseGuard achieves zero mismatches at `+1.91%–3.04%` mean overhead (`+1.14%–1.82%` at higher rates), confirms a closed-form occupancy phase transition across 64 hyperparameter configs, and—with unquantized FP32 keyframe handoffs—delivers `max_abs=1/255` (`94.48–96.56 dB`) parity across PyTorch MPS, standalone ONNX Runtime FP32, and Node.js WASM.

---

## References

1. J. Ballé et al. *Variational Image Compression with a Scale Hyperprior.* ICLR, 2018.
2. D. Minnen, J. Ballé, and G. Toderici. *Joint Autoregressive and Hierarchical Priors for Learned Image Compression.* NeurIPS, 2018.
3. J. Ballé, N. Johnston, and D. Minnen. *Integer Networks for Data Compression with Latent-Variable Models.* ICLR, 2019.
4. H. Sun, L. Yu, and J. Katto. *Learned Image Compression with Fixed-point Arithmetic.* IEEE PCS, 2021.
5. D. He et al. *Post-Training Quantization for Cross-Platform Learned Image Compression.* `arXiv:2202.07513`, 2022.
6. D. He et al. *ELIC: Efficient Learned Image Compression with Unevenly Grouped Space-Channel Contextual Adaptive Coding.* CVPR, 2022.
7. E. Koyuncu et al. *Device Interoperability for Learned Image Compression with Weights and Activations Quantization.* IEEE PCS, 2022.
8. A. B. Koyuncu et al. *Contextformer: A Transformer with Spatio-Channel Attention for Context Modeling in Learned Image Compression.* ECCV, 2022.
9. R. A. da Conceição et al. *Cross-Platform Neural Video Coding: A Case Study.* IEEE ISCAS, 2025 (`arXiv:2410.20145`).
10. J. Bégaint et al. *CompressAI: A PyTorch Library and Evaluation Platform for End-to-End Compression Research.* `arXiv:2011.03029`, 2020.
11. J. Duda. *Asymmetric Numeral Systems: Entropy Coding Combining Speed of Huffman Coding with Compression Rate of Arithmetic Coding.* `arXiv:1311.2540`, 2013.
12. R. Bamler. *Understanding Entropy Coding With Asymmetric Numeral Systems (ANS): A Statistician's Perspective (`constriction`).* `arXiv:2201.01741`, 2022.
13. J. Li, B. Li, and Y. Lu. *Neural Video Compression with Feature Modulation (`DCVC-FM`).* CVPR, 2024.
14. Z. Jia et al. *Towards Practical Real-Time Neural Video Compression (`DCVC-RT`).* CVPR, 2025.
15. J. Li et al. *Ultra-Fast Neural Video Compression (`DCVC-UF`).* CVPR, 2026 (`arXiv:2606.04410`).
16. Z. Jia et al. *PULSE: Unlocking Practical Image Compression on Single-Thread CPU.* `arXiv:2609.18602`, 2026.
17. A. Défossez et al. *High Fidelity Neural Audio Compression (`EnCodec`).* TMLR, 2023.
18. R. Kumar et al. *High-Fidelity Audio Compression with Improved RVQGAN (`DAC`).* NeurIPS, 2023.
19. A. Défossez et al. *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue (`Mimi`).* `arXiv:2410.00037`, 2024.
20. S. Welker et al. *FlowDec: A Flow-Based Full-Band General Audio Codec with High Perceptual Quality.* ICLR, 2025.
21. B. Bross et al. *Overview of the Versatile Video Coding (`VVC`) Standard and Its Applications.* IEEE TCSVT, 2021.
22. A. Wieckowski et al. *VVenC: An Open and Optimized VVC Encoder Implementation.* IEEE ICIP, 2021.
23. A. Mercat, M. Viitanen, and J. Vanne. *UVG Dataset: 50/120fps 4K Sequences for Video Codec Analysis and Development.* ACM MMSys, 2020.
24. G. Bjøntegaard. *Calculation of Average PSNR Differences between RD-Curves (`BD-Rate`).* ITU-T VCEG-M33, 2001.
25. R. K. Mantiuk et al. *ColorVideoVDP: A Visual Difference Predictor for Image, Video and Display Distortions.* ACM Trans. Graph. (SIGGRAPH), 2024.
26. C. Chen et al. *TOPIQ: A Top-Down Approach from Semantics to Distortions for Image Quality Assessment.* IEEE TIP, 2024.
27. R. Zhang et al. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (`LPIPS`).* CVPR, 2018.
28. Z. Wang et al. *Image Quality Assessment: From Error Visibility to Structural Similarity (`SSIM`).* IEEE TIP, 2004.

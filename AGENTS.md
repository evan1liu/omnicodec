# OmniCodec (`omni_codec`) Engineering & Training Rules

## 1. Google Colab CLI (`colab`) Operational Rules
- **Always authenticate with ADC:** use `colab --auth adc ...` (never trigger interactive OAuth unless ADC fails).
- **ALWAYS keep a persistent SSH keepalive connection open to any training/serving Colab VM** before or immediately after creating it:
  ```bash
  while true; do
    ssh -N -i ~/.ssh/badger_oracle -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
      -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
      -o ProxyCommand="colab --auth adc ssh --proxy-mode -s <SESSION> -i ~/.ssh/badger_oracle.pub" \
      root@<SESSION>
    sleep 2
  done
  ```
  **Why:** Headless `colab exec` closes its Jupyter WebSocket when the script returns, and Colab immediately reclaims idle VMs (~60s -> `404/401`) even if a detached `nohup` process is running. An active SSH session keeps the VM alive reliably for multi-hour training.
- **Keep uploads lightweight:** upload code-only tarballs (`<500 KB`, excluding `models/`), and download checkpoints/datasets directly on Colab's 10 Gbps network.
- **Stop sessions cleanly when done** (`colab --auth adc stop --all`) and monitor `colab --auth adc usage` to stay strictly within the **75% monthly compute-unit budget (`1,869 CUs` max / hard watchdog auto-stop at `1,858 CUs`, leaving zero productive budget unused)**, maxing out training scale across Images, Audio, and Video.
- **High-TFLOPS/CU GPU Policy (Rule `R189`):** Never settle for `A100-40GB` (`32.5 TFLOPS/CU`) or `L4` / `TPU v5e-1` when `H100-80GB` (`83.7 TFLOPS/CU`, 2.57× more compute/CU) or `G4` (`96 GB` Blackwell) are temporarily out of capacity; run `training/wait_for_colab_gpu.py` at `0 CU/hr` until `H100` or `G4` is acquired!
- **Pure Open-World Data Policy (Rule `R188`):** Never cherry-pick language-specific (`synthdog-zh/ja/ko`, `cord-v2`) or synthetic edge-case patches into training data. Train strictly on broad open-world real corpora (`DIV2K`, `COCO`, `Flickr2K`, `HuggingFaceM4/FineVision`, broad real web/audio/video) and keep specific scripts/edge cases strictly as held-out ZERO-SHOT evaluations!

## 2. Core Quality, Speed & Engineering Invariants
- **99% Human-Indistinguishable Law:** Quality first, maximum compression strictly inside the 99% human-indistinguishable envelope. Never sacrifice visible/audible quality just to beat a crushed low-bitrate baseline.
- **Zero Fake Fallbacks & Honest Metrics:** Always report `Ratio (vs original file)` primarily alongside any `vs Raw WAV` / `vs PNG` context. Never misrepresent baselines.
- **No `mode="reflect"` padding:** Always use `mode="replicate"` in neural image and video padding (`image_dcvc_uf.py`, `video_dcvc_uf.py`, `vision_qwen4.py`) so small edge tiles or tiny images never crash PyTorch.
- **Two-Stage Studio UX:** `/api/compress` returns encoded `.omni` immediately (`include_preview=false`), and `/api/inspect/{job_id}` decodes & builds A/B comparisons on demand (capping browser audio preview at 60s for multi-hour files).
- **Native Multimodal Verification:** Always inspect actual decoded images (including 1:1 pixel zoom crops), audio WAVs, and video MP4s via `read_file` — never rely on logs alone.
- **Strict Zero-Legacy 2026 Frontier Architecture (Zero Edge-Case Short-Fixes):** Use ONLY our pure 2026 frontier trio — ONE generalized neural codec per modality with Universal Zero-Drift Rust `rANS`:
  - **Images (`OmniImage-V4`):** Microsoft CVPR 2026 `DCVC-UF-Intra` (`42.2M`, `~21 MB` 8-bit decoder) + frozen encoder-only Dec-2026 Alibaba `Qwen4-35B-A3B` Vision Tower (`446.6M`, `omnicodec/neural/vision_qwen4.py`, NEVER loaded on decode) + `SpatialImportanceController` + `Sparse8xDetailResidual` (`omnicodec/neural/image_dcvc_uf.py`).
  - **Audio (`OmniAudio-V4`):** April 2026 OpenMOSS `MOSS-Audio-Tokenizer-v2` (48 kHz Native Stereo, 12.5 Hz, 32-layer RLFQ, Apache 2.0) + pretrained causal audio predictor `OmniAudioPredictorV4` initialized from `MOSS-TTS-Nano-100M` (`omnicodec/neural/audio_moss_v4.py`).
  - **Video (`OmniVideo-V4`):** Microsoft CVPR 2026 `DCVC-UF HT-L` (`120.54M` flagship with Equal Paused-Frame Fix eliminating Issue #167) + Dec-2026 `Qwen4` 3D Vision + `OmniImage-V4` keyframes + `OmniAudio-V4` 48 kHz stereo soundtracks (`omnicodec/neural/video_dcvc_uf.py`).
  - **2025-2026 Human Perceptual Judges & Benchmarks (`benchmarks/human_judges_2026.py`):**
    * Images: `ColorVideoVDP` (normal `ppd=60` + zoomed 1:1 `ppd=24`, JPEG AIC2026 JND proxy), `A-FINE` / `DiffIQA` (CVPR 2025), `VisualQuality-R1` (`TianheWu/VisualQuality-R1-7B`, NeurIPS 2025 Spotlight), `DeQA-Score` (`zhiyuanyou/DeQA-Score-Mix3`, CVPR 2025), `TOPIQ-FR-PIPAL`, `DeepGazeIIE -> Qwen4` fixations, `JPEG AIC2026` / `VPA-JND`, `Qwen/Qwen4-35B-A3B` critic.
    * Audio: `Meta Audiobox Aesthetics` (`facebook/audiobox-aesthetics`, 2025 PQ/PC/CE/CU), `Fraunhofer-IIS ODAQ` (lab MUSHRA human listening), `SongEval` (2025-2026), `Qwen3-Omni` / `AudioJudge`.
    * Video: `ColorVideoVDP` (30 fps + paused frames), `FineVD` / `FineVQ` (`IntMeGroup/FineVQ_score`, CVPR 2025 Highlight), `KVQ` / `LPVQ` (CVPR 2025), `Qwen/Qwen4-35B-A3B` paused-frame critic.
  - NEVER add hand-coded category splitters or edge-case patch fixes (QR/pixel-art/illusion/starfield/CJK/tier/tonal/silence/AV1-scene routers); keep ONLY true container format metadata (ICC Display P3, RGBA straight alpha, EXIF orientation, BT.2020/HLG HDR).
- **Regular Git Commits & Privacy Guard:** Commit and push clean code regularly to `https://github.com/evan1liu/omnicodec` after every meaningful milestone. **STRICT PRIVACY:** NEVER copy personal test media into `demo_stocks/`, NEVER stage/commit personal files or large model/training caches into git, and NEVER include personal media in public demo videos.

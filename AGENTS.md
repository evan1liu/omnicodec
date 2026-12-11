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
- **Stop sessions cleanly when done** (`colab --auth adc stop --all`) and monitor `colab --auth adc usage` to stay strictly within the **75% monthly compute-unit budget (`1,869 CUs` max / hard watchdog auto-stop at `1,810 CUs`)**, maxing out training scale across Images, Audio, and Video.
- **High-TFLOPS/CU GPU Policy (Rule `R189`):** Never settle for `A100-40GB` (`32.5 TFLOPS/CU`) or `L4` / `TPU v5e-1` when `H100-80GB` (`83.7 TFLOPS/CU`, 2.57× more compute/CU) or `G4` (`96 GB` Blackwell) are temporarily out of capacity; run `training/wait_for_colab_gpu.py` at `0 CU/hr` until `H100` or `G4` is acquired!
- **Pure Open-World Data Policy (Rule `R188`):** Never cherry-pick language-specific (`synthdog-zh/ja/ko`, `cord-v2`) or synthetic edge-case (`edge_hard_crops`, `micro_stress`) patches into training data. Train strictly on broad open-world real corpora (`DIV2K`, `COCO`, `HuggingFaceM4/FineVision`, broad real web/audio/video) and keep specific scripts/edge cases strictly as held-out ZERO-SHOT evaluations!

## 2. Core Quality, Speed & Engineering Invariants
- **99% Human-Indistinguishable Law:** Quality first, maximum compression strictly inside the 99% human-indistinguishable envelope. Never sacrifice visible/audible quality just to beat a crushed low-bitrate baseline.
- **Zero Fake Fallbacks & Honest Metrics:** Always report `Ratio (vs original file)` primarily alongside any `vs Raw WAV` / `vs PNG` context. Never misrepresent baselines.
- **No `mode="reflect"` padding:** Always use `mode="replicate"` in neural image padding (`msillm.py`, `omni_image_v3.py`, `video_n1.py`) so small edge tiles or tiny images never crash PyTorch.
- **Two-Stage Studio UX:** `/api/compress` returns encoded `.omni` immediately (`include_preview=false`), and `/api/inspect/{job_id}` decodes & builds A/B comparisons on demand (capping browser audio preview at 60s for multi-hour files).
- **Native Multimodal Verification:** Always inspect actual decoded images (including 1:1 pixel zoom crops), audio WAVs, and video MP4s via `read_file` — never rely on logs alone.
- **Option B Bitter-Lesson Dual-System Neural Architecture (Zero Edge-Case Short-Fixes):** Use ONE generalized Dual-System neural architecture per modality (System 2 pretrained open-world foundation encoder `SigLIP-2 NaFlex` / `WavLM` at encode time ONLY + fast zero-VLM System 1 spatially-adaptive neural codec & sparse `8x` detail residual), trained end-to-end with real human-labeled perceptual models & 2026 frontier VLMs (`ColorVideoVDP`, `DeepGaze`, `TOPIQ-FR-PIPAL`, `CDPAM`, `Qwen3-VL` / `SigLIP-2`, `OpenMuQ`). NEVER add hand-coded category splitters or edge-case patch fixes (QR/pixel-art/illusion/starfield/CJK/tier/tonal/silence/AV1-scene routers); keep ONLY true container format metadata (ICC Display P3, RGBA straight alpha, EXIF orientation, BT.2020/HLG HDR).
- **Regular Git Commits & Privacy Guard:** Commit and push clean code regularly to `https://github.com/evan1liu/omnicodec` after every meaningful milestone. **STRICT PRIVACY:** NEVER copy personal test media into `demo_stocks/`, NEVER stage/commit personal files or large model/training caches into git, and NEVER include personal media in public demo videos.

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
- **Stop sessions cleanly when done** (`colab --auth adc stop --all`) and monitor `colab --auth adc usage` to stay strictly under the compute-unit budget.

## 2. Core Quality, Speed & Engineering Invariants
- **99% Human-Indistinguishable Law:** Quality first, maximum compression strictly inside the 99% human-indistinguishable envelope. Never sacrifice visible/audible quality just to beat a crushed low-bitrate baseline.
- **Zero Fake Fallbacks & Honest Metrics:** Always report `Ratio (vs original file)` primarily alongside any `vs Raw WAV` / `vs PNG` context. Never misrepresent baselines.
- **No `mode="reflect"` padding:** Always use `mode="replicate"` in neural image padding (`msillm.py`, `codec_n2.py`, `codec_n1.py`) so small edge tiles or tiny images never crash PyTorch.
- **Two-Stage Studio UX:** `/api/compress` returns encoded `.omni` immediately (`include_preview=false`), and `/api/inspect/{job_id}` decodes & builds A/B comparisons on demand (capping browser audio preview at 60s for multi-hour files).
- **Native Multimodal Verification:** Always inspect actual decoded images (including 1:1 pixel zoom crops), audio WAVs, and video MP4s via `read_file` — never rely on logs alone.
- **Unified End-to-End Neural Architecture:** Route everyday photos, screenshots, hybrid frosted-glass UI, slides, posters, and artwork through ONE Unified End-to-End Neural codec (with Hardest-Region Worst-Tile Quality Gating) rather than brittle heuristic category splitters. Keep only deterministic mathematical guards (lossless RGBA alpha, scannable QR patches, exact discrete pixel art, optical-illusion Nyquist moiré, and pure <=24-color geometric vectors).
- **Regular Git Commits & Privacy Guard:** Commit and push clean code regularly to `https://github.com/evan1liu/omnicodec` after every meaningful milestone. **STRICT PRIVACY:** NEVER copy personal test media into `demo_stocks/`, NEVER stage/commit personal files or large model/training caches into git, and NEVER include personal media in public demo videos.

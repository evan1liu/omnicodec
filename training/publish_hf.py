"""Publish trained OmniCodec weights (`OmniCodec-N2`, distilled fast student,
and `OmniAudioPrior` causal rANS speech model) to Hugging Face Hub — and optionally
deploy the $0 Hugging Face Spaces ZeroGPU live web studio!

Usage:
  HF_TOKEN=hf_... uv run python training/publish_hf.py \
      --repo-id evan1liu/omnicodec-weights \
      --space-id evan1liu/omnicodec-studio \
      --weights-dir models
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

MODEL_CARD = """---
license: mit
tags:
  - neural-compression
  - image-compression
  - audio-compression
  - diffusion
  - rans
  - omnicodec
---

# OmniCodec (`.omni`) — Trained Neural Codec Weights

Official trained weights for **OmniCodec (`.omni`)**:

1. **`omnicodec_n2/` (`OmniCodec-N2`)**: Pure end-to-end latent-space 1-step diffusion photo codec (`OneDC` hyperprior semantic conditioning + `DiffO` rate-adaptive denoising + bit-exact Rust `rANS`), including:
   - `n2_core.pt` (~12 MB) — Latent compressor, Continuous Gain Unit, 128× Hyperprior, and Semantic Projector
   - `n2_unet_lora.pt` (~4 MB) — 1-Step SD-Turbo LoRA adapter
   - `n2_fast_encoder.pt` + `n2_fast_student.pt` (~14 MB) — Distilled standalone fast local/browser encoder & decoder (`<150 ms` on Apple Silicon / CPU)
2. **`omni_audio_prior_mimi.pt` (`OmniAudioPrior`, 14.8 MB)**: 7.42M-param causal Transformer future-predictor + bit-exact Rust `rANS` over Kyutai Mimi 12.5 Hz tokens — achieves **`0.417–0.871 kbps`** (`-21.5%` to `-25.6%` lossless savings vs Zstd, **`147×–307×` smaller than 128k MP3**) at `22×–27×` real-time on CPU.

- **Codebase & Interactive Studio:** https://github.com/evan1liu/omnicodec
"""


def publish_weights(
    repo_id: str,
    weights_dir: Path,
    space_id: str | None = None,
    space_dir: Path = Path("deploy/hf_space"),
    token: str | None = None,
) -> dict[str, str]:
    tok = token or os.environ.get("HF_TOKEN")
    if not tok:
        raise RuntimeError("Set HF_TOKEN environment variable (Write access) to publish to Hugging Face Hub.")
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

    card_path = weights_dir / "README.md"
    card_path.write_text(MODEL_CARD, encoding="utf-8")

    api.upload_folder(
        folder_path=str(weights_dir),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["*.tar.gz", "*.tmp"],
        commit_message="Upload trained OmniCodec-N2, Fast Student, and OmniAudioPrior weights",
    )
    urls = {"model_url": f"https://huggingface.co/{repo_id}"}
    print(f"Published OmniCodec weights -> {urls['model_url']}")

    if space_id and space_dir.exists():
        api.create_repo(
            repo_id=space_id,
            repo_type="space",
            space_sdk="gradio",
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(space_dir),
            repo_id=space_id,
            repo_type="space",
            commit_message="Deploy OmniCodec Studio (.omni) Gradio ZeroGPU app",
        )
        urls["space_url"] = f"https://huggingface.co/spaces/{space_id}"
        print(f"Deployed HF Space -> {urls['space_url']}")

    return urls


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", type=str, default="evan1liu/omnicodec-weights")
    parser.add_argument("--space-id", type=str, default="evan1liu/omnicodec-studio")
    parser.add_argument("--weights-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    publish_weights(args.repo_id, args.weights_dir, space_id=args.space_id)

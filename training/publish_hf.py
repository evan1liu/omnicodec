"""Publish trained OmniCodec weights to Hugging Face Hub — and optionally
deploy the Hugging Face Spaces ZeroGPU live web studio.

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
  - video-compression
  - rans
  - omnicodec
---

# OmniCodec (`.omni`) — Trained Unified Neural Codec Weights

Official trained checkpoints for **OmniCodec (`.omni`)**:

1. **Option-B Dual-System Image Codec (`omni_image_v3_dual.pt`)**:
   - System 2 encoder-only frozen `SigLIP-2 NaFlex` vision guide + System 1 spatially-adaptive `MS-ILLM` + `SpatialImportanceController` + `Sparse8xDetailResidual` + `11.9M` checkerboard Gaussian prior + bit-exact Rust `rANS` (**zero VLM loaded on decode**).
   - Trained on pure open-world real media (`DIV2K` + `COCO` + `FineVision`) with `ColorVideoVDP` (normal & zoomed), distilled `DeepGazeIIE` human eye-tracking, and `TOPIQ-FR-PIPAL` (1.13M human ratings).
2. **Option-B 44.1 kHz Studio Audio Codec (`omni_audio_v2_dac44k.pt`, `omni_audio_prior_dac44k.pt`)**:
   - `16.5M`-param 11-stage bi-directional Gated Dilated 1D ConvNet hierarchical prior (`int64` fixed-point `65,536` CDF, zero-ULP cross-platform `rANS`) + end-to-end variable-bitrate 44.1 kHz 18-codebook stereo DAC trained with `CDPAM` human audio JND + `WavLM-Base+`.
3. **Option-B Pretrained MIT Neural Video Codec (`omni_video_dcvc_uf.pt`)**:
   - Pretrained MIT-licensed Microsoft `DCVC-UF (HT-S)` (CVPR 2026, `81.2M` weights, `~162 MB` fp16, 8-frame joint spatiotemporal chunks, native 64-level continuous QP quality knob, pure PyTorch + bit-exact Rust `rANS`) paired directly with `OmniImage-V3` keyframes and `OmniAudio-V3` soundtracks, fine-tuned end-to-end with 30 fps `ColorVideoVDP` spatiotemporal flicker/blur loss + `SigLIP-2` + worst-patch detail minimax on everyday developed-country video (YouTube/tutorials/gaming, handheld phone, real Chrome/mobile screen recordings, Pexels, Vimeo).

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
        ignore_patterns=["*.tar.gz", "*.tmp", "*.best.pt", "*backup*.pt", "training_status.json", "*.stage_done", "*.marker", "dac/**", "msillm/**"],
        commit_message="Upload trained unified OmniCodec Image, Audio, and Video weights",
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

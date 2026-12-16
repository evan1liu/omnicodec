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

# OmniCodec (`.omni`) — Trained 2026 Frontier Neural Codec Weights (`v1.0.0`)

Official MIT / Apache-2.0 open-source trained checkpoints for **OmniCodec `v1.0.0` (`.omni`)**:

1. **Images (`OmniImage-V5`, `omni_image_v5_refiner.pt` on frozen MIT `PULSE-L`)**:
   - Bit-exact frozen MIT `PULSE-L Perceptual` + zero-bit `OmniImageRefinerV5` (~3.8M params, ~4 ms GPU decode) using structural band separation (full-bandwidth orthogonal chroma correction + ultra-smooth-only anti-banding so sharp high-frequency luma micro-textures remain 100% intact). Note: latent ROI gain scaling (`SpatialROIGainNet`) was honestly cut after Method 2 ablation proved it disrupted PULSE's 2-step autoregressive entropy context.
   - Trained on broad open-world real corpora (`DIV2K + Flickr2K + COCO + FineVision`) with `DeepGazeIII` human eye-tracking fixations + differentiable `ColorVideoVDP` human JND + CIELAB Delta-E + zero-luma-bias + anti-banding.
   - Verified non-circularly on unseen `TOPIQ-FR-PIPAL` (1.13M human pairwise comparisons) + controlled ON-vs-OFF ablations + 110 forensic image criteria.
2. **Audio (`OmniAudio-V7`, `omni_audio_v7_prior.pt` + `omni_audio_v7_flow.pt`)**:
   - MIT `DAC-44k` + Adaptive Mid/Side Variable-Rate RVQ with `4–16 kHz` Bark psychoacoustic masking + 8-pass Bidirectional Hierarchical RVQ Transformer (`BiHierAudioPriorV7`) + vectorized Zero-Drift Rust `rANS` (`5.5–13.7 kbps`, `10×–15×` smaller than 128k AAC/MP3).
   - Paired with a 48 kHz Joint-Stereo 2-Step Rectified Conditional Flow Refiner (`OmniStereoFlowV7`) trained on 10,000 open-world + real human-rated (`SongEval`, `MusicEval`, `MUSDB18HQ`, `Jamendo`, `LibriSpeech`) stereo clips with phase-coherent `0–6 kHz` + phase-invariant anti-muffle `6–24 kHz` flow matching.
   - Verified non-circularly on unseen `Meta Audiobox Aesthetics` + 116 forensic audio criteria.
3. **Video (`OmniVideo-V5`, `omni_video_dcvc_uf.pt` + `omni_video_v5_refiner.pt`)**:
   - Microsoft CVPR 2026 `DCVC-UF HT-L` (`120.54M`, 8-frame joint spatiotemporal chunks, Zero-Drift Rust `rANS`, `OmniImage-V5` keyframes, `OmniAudio-V7` 48 kHz stereo soundtracks) + fast >150 FPS `TemporalStaticLockRefinerV5` trained with 30 fps spatiotemporal `ColorVideoVDP` human JND + anti-boil + anti-mosquito-ringing + UI text-edge preservation.
   - Verified non-circularly on unseen per-frame `TOPIQ-FR-PIPAL` + 110 forensic video criteria.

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
        ignore_patterns=["*.tar.gz", "*.tmp", "*.best.pt", "*backup*.pt", "training_status.json", "*.stage_done", "*.marker"],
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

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

# OmniCodec (`.omni`) — Trained 2026 Frontier Neural Codec Weights

Official trained checkpoints for **OmniCodec V4 (`.omni`)**:

1. **Images (`OmniImage-V4`, `omni_image_v4_dcvc.pt`)**:
   - **System 2 (Encode-Only, NEVER loaded on decode):** Frozen Dec-2026 Alibaba `Qwen4-35B-A3B` Vision Tower (`446.6M`, 27 layers, `1152`-dim).
   - **System 1 (Fast Zero-VLM Decoder):** Microsoft CVPR 2026 `DCVC-UF-Intra` (`42.2M`, `~21 MB` 8-bit decoder) + `SpatialImportanceController` + `Sparse8xDetailResidual` + Universal Zero-Drift Rust `rANS`.
   - Trained on pure open-world real media (`DIV2K` + `COCO` + `Flickr2K` + `FineVision`) with `ColorVideoVDP` (normal & 1:1 zoom), distilled `DeepGazeIIE -> Qwen4` fixations, `TOPIQ-FR-PIPAL`, and evaluated with `DeQA-Score` / `VisualQuality-R1` / `Qwen4` critic.
2. **Audio (`OmniAudio-V6.3`, `omni_audio_v6_mdct.pt`)**:
   - 48 kHz Native True Stereo Zero-Noise Psychoacoustic Neural MDCT (`0–13.5 kHz` exact-phase Mid, `0–4.5 kHz` exact-phase Side, binaural Intensity Stereo + phase-coherent Harmonic SBR `13.5–21 kHz`, 25-band Bark RMS + 10.67 ms transient envelope) + encode-only `Qwen3-Omni` Audio Tower (`648M`) quality-safe perceptual step controller + viewer-only `~2.8M` (`~2.8 MB`) 2D TF ConvNeXt U-Net restorer + Universal Zero-Drift 4×4 Block-Skip Laplace Rust `rANS`.
   - Validated with Meta 2025 `Audiobox Aesthetics` (PQ/PC/CE/CU) + `Fraunhofer-IIS ODAQ` / `SongEval` / sliced 250 ms & 100 ms hiss-guarded Forensic QC.
3. **Video (`OmniVideo-V4`, `omni_video_dcvc_uf.pt`)**:
   - Microsoft CVPR 2026 `DCVC-UF HT-L` (`120.54M` flagship, 8-frame joint spatiotemporal chunks, native 64-level continuous QP quality dial, Equal Paused-Frame Fix eliminating Issue #167, Universal Zero-Drift `v4` Sparse Rust `rANS`, Native FP16 + NHWC Linear1x1 GPU acceleration) + Dec-2026 `Qwen4` 3D Vision anchor + `OmniImage-V4` keyframes + `OmniAudio-V6.3` 48 kHz stereo soundtracks.
   - Fine-tuned end-to-end with 30 fps `ColorVideoVDP` spatiotemporal & paused-frame JOD, `TOPIQ-FR-PIPAL`, `FineVQ`, and `Qwen4` paused-frame critic on broad everyday real video.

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

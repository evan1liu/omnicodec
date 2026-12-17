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

1. **Images (`OmniImage-V5.4`, `omni_image_v5_pulse/` — End-to-End Unfrozen `17.74M` `PULSE-L` + 64-Bank `MetaPrior`)**:
   - All `17.74M` parameters (encoder + entropy model + decoder) unfrozen end-to-end with MIT `SOAP` (`weight_decay=0.0`) on `9,966` native `>=768px` open-world images, guided offline by `ColorVideoVDP` (`ppd=24`), `DeepGazeIII` human eye-tracking, `518px` dense `DINOv2-S/14` worst-patch surprise + peak-sampled `128×128` local perceptual crops, unscaled `DinoDiscriminator`, and RGB cross-channel color/contrast lock (ZERO face/OCR detectors, ZERO runtime VLM overhead).
   - Verified non-circularly on unseen `TOPIQ-FR-PIPAL` (`-5.14%` BD-Rate vs Stock MIT) + 110 forensic image criteria + live blind human tests (`13/30 = 43.3%, p = 0.819` Turing pass; `Original 8 / .omni 2, p = 0.055` strict 5s-pause 2AFC; `10/10, p = 0.001` sweep vs exact same-size WebP).
2. **Audio (`OmniAudio-V7`, `omni_audio_v7_prior.pt` + `omni_audio_v7_flow.pt`)**:
   - MIT `DAC-44k` + Adaptive Mid/Side Variable-Rate RVQ with `4–16 kHz` Bark psychoacoustic masking + 8-pass Bidirectional Hierarchical RVQ Transformer (`BiHierAudioPriorV7`, `23.18M`) + vectorized Zero-Drift Rust `rANS` (`9.9–12.0 kbps` stereo music, `7.1 kbps` voice, tunable `3.5–15 kbps`, overlap-chunked `1.87 GiB` peak VRAM).
   - Paired with `8.00M` 48 kHz Joint-Stereo 2-Step Rectified Conditional Flow (`OmniStereoFlowV7`, `0–6 kHz` cosine crossover + per-channel Mid/Side energy gate), verified non-circularly on unseen `Meta Audiobox Aesthetics` (`+0.081` mean PQ on `4/4` songs) + 116 forensic audio criteria + live blind Turing pass (`6/10 = 60%, p = 0.377`).
3. **Video (`OmniVideo-V5.2`, `omni_video_dcvc_uf.pt` + `omni_video_v5_refiner.pt`)**:
   - Microsoft CVPR 2026 `DCVC-UF HT-L` (`120.54M`, 8-frame joint spatiotemporal chunks, Zero-Drift Rust `rANS`, `OmniImage` keyframes, `OmniAudio-V7` 48 kHz stereo soundtracks) + drift-free non-recursive `TemporalStaticLockRefinerV5.2` (`2.80M`) trained with 30 fps spatiotemporal `ColorVideoVDP`.
   - Verified non-circularly on unseen 1080p per-frame `TOPIQ-FR-PIPAL` (`-5.36%` BD-Rate across all 4 QPs vs Stock MS `HT-L`) + 110 forensic video criteria + live blind Turing pass (`6/8 = 75%, p = 0.145`).
4. **Cross-Device Runtimes (`exported_v5_runtime/`):** `48/48` verified ONNX (FP32/FP16/INT8-dynamic/INT8-static), WebGPU, and CoreML artifacts with SHA-256 parity manifest (`omni-runtime-v1.0.0`).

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
        ignore_patterns=[
            "*.tar.gz", "*.pth.tar", "*.tmp", "*.best.pt", "*backup*.pt", "*_bak.pt",
            "base_weights/**", "omni_image_v5_pulse_e2e_*.pt", "omni_image_v5_pulse_v*/**",
            "omni_image_v5_pulse_new/**", "omni_video_dcvc_uf_e2e*", "omni_video_v5_refiner_s2*",
            "omni_audio_v4_predictor*", "omni_audio_v5_hyper*", "omni_audio_v6_mdct*",
            "omni_audio_v7_flow_s2*", "training_status.json", "*.stage_done", "*.marker",
        ],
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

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

1. **Images (`OmniImage-V5.4`, `omni_image_v5_pulse/` — End-to-End Unfrozen `17.74M` Microsoft Research Asia `PULSE-L` + 64-Bank `MetaPrior`, `refiner=None`)**:
   - All `17.74M` parameters (encoder + entropy model + decoder) unfrozen end-to-end with `PULSE`'s `SOAP` optimizer (`weight_decay=0.0`) on `9,966` native `>=768px` open-world images, guided offline by `ColorVideoVDP` (`ppd=24`), `DeepGazeIII` human eye-tracking, `518px` dense `DINOv2-S/14` worst-patch surprise + peak-sampled `128×128` local perceptual crops, unscaled `DinoDiscriminator`, and RGB cross-channel color/contrast lock (ZERO face/OCR detectors, ZERO runtime VLM overhead; uses Microsoft `PULSE`'s C++ `MLCodec_extensions_cpp` integer-CDF entropy coder).
   - Verified non-circularly on unseen `TOPIQ-FR-PIPAL` (`-5.14%` BD-Rate vs Stock Microsoft `PULSE-L`) + 110 forensic image criteria + `N=1` pilot blind tests (`22/40 = 55.0%, p = 0.318` pooled Turing, `9/10, p = 0.011` trained-observer Session 4; `Original 16 / .omni 4, p = 0.0059` strict 5s-pause 2AFC at `q=16` under 4× zoom; `10/10, p = 0.001` sweep vs exact same-size WebP).
2. **Audio (`OmniAudio-V7`, `omni_audio_v7_prior.pt` + `omni_audio_v7_flow.pt`)**:
   - Descript `DAC-44k` (MIT license) + Adaptive Mid/Side Variable-Rate RVQ with `4–16 kHz` Bark psychoacoustic masking + 8-pass Bidirectional Hierarchical RVQ Transformer (`BiHierAudioPriorV7`, `23.18M`) + vectorized Zero-Drift `constriction` Rust `rANS` (`1/128` fp64 PMFs) (`9.64 kbps` mean stereo music, `-38.8%` smaller than raw `15.75 kbps` DAC, `~140×` smaller than WAV, overlap-chunked `1.87 GiB` peak VRAM).
   - Paired with `8.00M` 48 kHz Joint-Stereo 2-Step Rectified Conditional Flow (`OmniStereoFlowV7`, `0–6 kHz` cosine crossover + per-channel Mid/Side energy gate), verified non-circularly on unseen `Meta Audiobox Aesthetics` (`PQ 7.236` vs raw DAC `7.220` across 8 unseen tracks) + 116 forensic audio criteria + `N=1` pilot blind tests (`12/20 = 60%, p = 0.252` Turing; exact `10/20` vs `10/20`, `p = 0.588` 5s-pause 2AFC parity vs untouched 48 kHz WAV).
3. **Video (`OmniVideo-V5.3`, `omni_video_dcvc_uf.pt` + `omni_video_v5_refiner.pt`)**:
   - All `120.54M` parameters of Microsoft Research Asia `DCVC-UF HT-L` (CVPR 2026, MIT license) unfrozen end-to-end with 2-chunk unrolling (`Chunk 0 → feature_adaptor_m → Chunk 1`, solving multi-chunk bloat), paired with `constriction` Rust `rANS`, `TemporalStaticLockRefinerV5.2`, `OmniImage-V5.4` keyframes, and `OmniAudio-V7` 48 kHz stereo soundtracks.
   - Verified non-circularly on 8 unseen 1080p clips (`1,568` frames): **`-21.39%` unseen `TOPIQ-FR-PIPAL`**, **`-22.85%` 30fps `ColorVideoVDP`**, and **`-8.09%` `MinPausedPSNR` BD-Rate** standalone vs Stock Microsoft `DCVC-UF HT-L` (`-31.32%` `TOPIQ` on 4 clips with `RefinerV5.2`), plus `N=1` pilot blind tests on `V5.2` (`4/8 = 50.0%, p = 0.637` Turing; `Original 6/8, p = 0.145` 2AFC).
4. **Cross-Device Runtimes (`exported_v5_runtime/`):** ONNX/WebGPU/CoreML export manifest (`omni-runtime-v1.0.0`).
5. **2,190-Scenario Stress Audit (`q=32`):** `1,232/1,232` images (`0` err, `100%` ICC, `0.0230` LPIPS, `9.00/10` zoom JOD, `9.25/10` on `120` zero-shot ZH/JA/KO/receipts), `708/708` audio (`0` err, `7.01 kbps`, `SI-SDR 10.16 dB`, `log-spec L1 0.0767`, `0.985` stereo corr, `Audiobox PQ 6.106` / `ΔPQ -0.238`), and `249/250` videos (`33.54 dB` / `9.41/10` JOD / `7.49×` across `149` real HD clips; single ISO `reserved` MP4 tag error caught & fixed).

*Naming Disambiguation:* This multi-modal `.omni` container and neural codec suite is unrelated to `ASLP-lab/OmniCodec` (`arXiv:2603.20638`, March 2026, an audio-only codec from Northwestern Polytechnical University).

- **Official Website, Live Studio & Blind Test:** https://omnicodec.org · https://omnicodec.org/studio · https://omnicodec.org/eval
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

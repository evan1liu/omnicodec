"""Master Colab GPU Pipeline: Runs all OmniCodec v2 training stages + 1,000+ Empirical Audit sequentially.

Saves checkpoints & .metrics.json after EVERY stage so local/Studio can hot-sync live!
Skips any stage whose final output artifact already exists (100% resumable!).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

STAGES: list[tuple[str, Path, list[str]]] = [
    (
        "Stage 1A: OmniAudioPrior-DAC44k (16.5M 11-stage bi-directional rANS prior)",
        Path("models/omni_audio_prior_dac44k.pt"),
        [sys.executable, "-u", "training/train_audio_prior_dac44k.py"],
    ),
    (
        "Stage 1B: Scaled OmniAudio-v2 (Joint E2E VBR 44.1 kHz Studio DAC + Prior, 10k clips, 14 ep)",
        Path("models/omni_audio_v2_dac44k.pt"),
        [sys.executable, "-u", "training/train_audio_v2_e2e.py", "--epochs", "14", "--max-clips", "10000", "--lambda-rate", "0.50"],
    ),
    (
        "Stage 2A-14: Scaled OmniPhotoPrior-MSILLM 0.14bpp (11.9M 5-slice checkerboard, ~12k real multi-domain, 14 ep)",
        Path("models/omni_photo_prior_msillm_0.14bpp.pt"),
        [sys.executable, "-u", "training/train_photo_v2_e2e.py", "--stage", "prior", "--tier", "0.14bpp", "--epochs-prior", "14"],
    ),
    (
        "Stage 2A-30: Scaled OmniPhotoPrior-MSILLM 0.30bpp (11.9M 5-slice checkerboard, ~12k real multi-domain, 12 ep)",
        Path("models/omni_photo_prior_msillm_0.3bpp.pt"),
        [sys.executable, "-u", "training/train_photo_v2_e2e.py", "--stage", "prior", "--tier", "0.3bpp", "--epochs-prior", "12"],
    ),
    (
        "Stage 2B-14: Scaled Unified OmniImage-v2 0.14bpp (Joint E2E Unfrozen MS-ILLM + PatchGAN, 384px, 10 ep)",
        Path("models/omni_photo_v2_0.14bpp.pt"),
        [sys.executable, "-u", "training/train_photo_v2_e2e.py", "--stage", "e2e", "--tier", "0.14bpp", "--epochs-e2e", "10", "--lambda-rate", "0.22"],
    ),
    (
        "Stage 2B-30: Scaled Unified OmniImage-v2 0.30bpp (Joint E2E Unfrozen MS-ILLM + PatchGAN, 384px, 8 ep)",
        Path("models/omni_photo_v2_0.3bpp.pt"),
        [sys.executable, "-u", "training/train_photo_v2_e2e.py", "--stage", "e2e", "--tier", "0.3bpp", "--epochs-e2e", "8", "--lambda-rate", "0.18"],
    ),
    (
        "Stage 3: Scaled OmniVideo-N2 (7.2M DCVC Neural Contextual Video Codec, FP32+TF32 4-frame BPTT, 20 ep)",
        Path("models/omni_video_n1.pt"),
        [sys.executable, "-u", "training/train_video_n1.py", "--epochs", "20"],
    ),
    (
        "Stage 4: OmniRouter-Net (<2ms Image CNN + Audio Spectrogram CNN)",
        Path("models/omni_router_net.pt"),
        [sys.executable, "-u", "training/train_router_net.py"],
    ),
    (
        "Stage 5: Massive 1,000+ Scenario Multi-Modality Empirical Failure-Discovery Audit",
        Path("benchmark_results/stress_audit_1000.json"),
        [sys.executable, "-u", "benchmarks/stress_audit_1000_colab.py"],
    ),
]


def main() -> None:
    t_all = time.perf_counter()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path.cwd()) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for name, marker, cmd in STAGES:
        done_flag = marker.with_suffix(marker.suffix + ".stage_done")
        if done_flag.exists() and marker.exists() and marker.stat().st_size > 50_000:
            print(f"\n>>> [SKIP - ALREADY COMPLETE] {name} ({marker} = {marker.stat().st_size/1e6:.2f} MB)", flush=True)
            continue
        print(f"\n{'='*76}\n>>> [START] {name}\n>>> CMD: {' '.join(cmd)}\n{'='*76}", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.run(cmd, env=env).returncode
        dt = time.perf_counter() - t0
        if rc != 0:
            print(f"!!! [WARN/ERROR] {name} exited with rc={rc} after {dt:.1f}s — continuing to next stage!", flush=True)
        else:
            sz = marker.stat().st_size / 1e6 if marker.exists() else 0.0
            if marker.exists() and marker.stat().st_size > 1_000:
                done_flag.write_text(f"done {time.time():.0f}\n")
            print(f">>> [DONE] {name} in {dt/60:.1f} min | artifact={marker} ({sz:.2f} MB)", flush=True)
    print(f"\n>>> MASTER COLAB PIPELINE FINISHED ALL STAGES in {(time.perf_counter()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

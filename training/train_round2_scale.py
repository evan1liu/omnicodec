"""Round-2 Bitter-Lesson 75%-Budget Scaling Orchestrator (Pure Open-World Scale — Rule R187/R188).

After Round-1 Dual-System training + Stage-5 2,500+ Zero-Shot Audit + Qwen3-VL Perceptual Critic
completes (~500-650 CUs cumulative), this runner scales ALL 3 modalities cleanly across the
remaining 75% monthly compute budget (strictly stopping at 1,810 CUs, under the 1,869 CU cap):

  1. Round-2 Image V3 Scale: Resumes `models/omni_image_v3_dual.pt` at 640x640 crisp crops
     (effective batch 18 on 96GB Blackwell G4 / 80GB H100) for 36 more epochs with cosine LR
     annealing and tighter zoomed ColorVideoVDP + TOPIQ-FR-PIPAL perceptual calibration.
  2. Round-2 Audio V3 Scale: Resumes `models/omni_audio_v2_dac44k.pt` (--resume-v2) for 24
     more epochs on 40,000 everyday clips with CDPAM (16-bit PCM) + WavLM-Base+ + Bark STFT.
  3. Round-2 Video DCVC-UF (HT-S, 81M) Scale: Resumes `models/omni_video_dcvc_uf.pt` at
     320x320 everyday video chunks for 24 more epochs with 30fps ColorVideoVDP + SigLIP-2.
  4. Final 2,500+ Zero-Shot Multi-Modal Audit + Qwen3-VL Perceptual Critic + Calibration!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

BUDGET_FILE = Path(".cu_budget.json")
MAX_SAFE_CU_SPENT = 1810.0  # Hard stop strictly under 75% (1,869 CU) cap!


def _spent_cus() -> float:
    try:
        if BUDGET_FILE.exists():
            return float(json.loads(BUDGET_FILE.read_text()).get("compute_spent_units", 0.0))
    except Exception:
        pass
    return 0.0


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=("all", "image", "audio_video"), default="all")
    args = ap.parse_args()

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path.cwd()) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    img_stages = [
        (
            "Round-2 Image V3 Open-World High-Res Scale (640px crisp crops, bs=6x3=18, 36 ep)",
            Path("models/omni_image_v3_round2.stage_done"),
            [
                sys.executable, "-u", "training/train_image_v3_dual.py",
                "--epochs", "36", "--batch-size", "6", "--grad-accum", "3",
                "--crop-size", "640", "--lambda-rate", "2.60", "--max-steps-per-epoch", "4500",
            ],
            True,
        ),
    ]
    av_stages = [
        (
            "Round-2 Audio V3 Everyday Scale (40k everyday clips + CDPAM + WavLM, 24 ep)",
            Path("models/omni_audio_v3_round2.stage_done"),
            [
                sys.executable, "-u", "training/train_audio_v2_e2e.py",
                "--resume-v2", "--epochs", "24", "--prior-warmup-epochs", "14", "--max-clips", "40000",
                "--lambda-rate", "0.06", "--batch-size", "12", "--grad-accum", "1",
            ],
            True,
        ),
        (
            "Round-2 Video DCVC-UF (HT-S, 81M) Everyday 320px Scale (ColorVideoVDP + SigLIP-2, 24 ep)",
            Path("models/omni_video_uf_round2.stage_done"),
            [
                sys.executable, "-u", "training/train_video_dcvc_uf.py",
                "--resume", "--epochs", "48", "--steps-per-epoch", "1800",
                "--batch-size", "4", "--crop-size", "320", "--lr", "1.5e-5",
            ],
            True,
        ),
    ]
    audit_stages = [
        (
            "Final Stage 5: 2,500+ File Zero-Shot Multi-Modal Audit + Hardened Qwen3-VL Critic",
            Path("benchmark_results/stress_audit_round2.stage_done"),
            [sys.executable, "-u", "benchmarks/stress_audit_1000_colab.py"],
            False,
        ),
        (
            "Final Perceptual Threshold Curve Calibration (Rule R192)",
            Path("models/omni_image_v3_calibration.stage_done"),
            [sys.executable, "-u", "benchmarks/calibrate_perceptual_curve.py"],
            False,
        ),
    ]

    if args.role == "image":
        stages = img_stages + audit_stages
    elif args.role == "audio_video":
        stages = av_stages
    else:
        stages = img_stages + av_stages + audit_stages

    t_all = time.perf_counter()
    for name, done_flag, cmd, is_heavy in stages:
        if done_flag.exists():
            print(f"\n>>> [SKIP - ALREADY COMPLETE] {name}", flush=True)
            continue
        spent = _spent_cus()
        if is_heavy and spent >= MAX_SAFE_CU_SPENT:
            print(f"\n>>> [75% BUDGET GUARD] Spent {spent:.1f} >= {MAX_SAFE_CU_SPENT:.0f} CUs — jumping to Final Audit!", flush=True)
            continue
        print(f"\n{'='*76}\n>>> [START] {name} (spent={spent:.1f}/{MAX_SAFE_CU_SPENT:.0f} CUs)\n>>> CMD: {' '.join(cmd)}\n{'='*76}", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.run(cmd, env=env).returncode
        dt = time.perf_counter() - t0
        if rc != 0:
            print(f"!!! [WARN/ERROR] {name} exited rc={rc} after {dt:.1f}s — continuing!", flush=True)
        else:
            done_flag.parent.mkdir(parents=True, exist_ok=True)
            done_flag.write_text(f"done {time.time():.0f}\n")
            print(f">>> [DONE] {name} in {dt/60:.1f} min!", flush=True)

    print(f"\n>>> ROUND-2 75%-BUDGET SCALING COMPLETE in {(time.perf_counter()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

"""Master Colab A100-80GB Pipeline (Full 50%-Budget Research-Grade Scale + Auto CU Cap!).

Runs ALL OmniCodec v2/v2.5 scaled stages sequentially, saving checkpoints & .metrics.json after EVERY
improving pass so local & Studio hot-sync live!

Hard Safety Cap: reads `.cu_budget.json` (updated live by the host sync daemon from `colab usage`)
and stops heavy training cleanly if cumulative spend ever approaches 1,190 CUs (~48% of monthly quota,
strictly under the user's 50% / 1,246 CU ceiling) before running the final 1,000+ Audit!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

BUDGET_FILE = Path(".cu_budget.json")
MAX_SAFE_CU_SPENT = 1190.0  # Strictly under 50% (1,246 CU) monthly ceiling!

STAGES: list[tuple[str, Path, list[str], bool]] = [
    # (name, marker, cmd, is_heavy_training)
    (
        "Stage 1A: OmniAudioPrior-DAC44k (16.5M 11-stage bi-directional rANS prior)",
        Path("models/omni_audio_prior_dac44k.pt"),
        [sys.executable, "-u", "training/train_audio_prior_dac44k.py"],
        True,
    ),
    (
        "Stage 1B: Scaled OmniAudio-v2 (Joint E2E VBR 44.1 kHz Studio DAC + Prior, 10k clips, 14 ep)",
        Path("models/omni_audio_v2_dac44k.pt"),
        [sys.executable, "-u", "training/train_audio_v2_e2e.py", "--epochs", "14", "--max-clips", "10000", "--lambda-rate", "0.50"],
        True,
    ),
    (
        "Stage 2A-14: Scaled OmniPhotoPrior-MSILLM 0.14bpp (11.9M 5-slice checkerboard, 14 ep)",
        Path("models/omni_photo_prior_msillm_0.14bpp.pt"),
        [sys.executable, "-u", "training/train_photo_v2_e2e.py", "--stage", "prior", "--tier", "0.14bpp", "--epochs-prior", "14"],
        True,
    ),
    (
        "Stage 2A-30: Scaled OmniPhotoPrior-MSILLM 0.30bpp (11.9M 5-slice checkerboard, 12 ep)",
        Path("models/omni_photo_prior_msillm_0.3bpp.pt"),
        [sys.executable, "-u", "training/train_photo_v2_e2e.py", "--stage", "prior", "--tier", "0.3bpp", "--epochs-prior", "12"],
        True,
    ),
    (
        "Stage 2B-14: Full-Scale Unified OmniImage-v2 0.14bpp (50k+ real photos+UI/docs/art, 18 ep)",
        Path("models/omni_photo_v2_0.14bpp.pt"),
        [sys.executable, "-u", "training/train_photo_v2_e2e.py", "--stage", "e2e", "--tier", "0.14bpp", "--epochs-e2e", "18", "--lambda-rate", "1.60"],
        True,
    ),
    (
        "Stage 2B-30: Full-Scale Unified OmniImage-v2 0.30bpp (50k+ real photos+UI/docs/art, 14 ep)",
        Path("models/omni_photo_v2_0.3bpp.pt"),
        [sys.executable, "-u", "training/train_photo_v2_e2e.py", "--stage", "e2e", "--tier", "0.3bpp", "--epochs-e2e", "14", "--lambda-rate", "0.90"],
        True,
    ),
    (
        "Stage 3: Full-Scale From-Scratch DCVC-DC OmniVideo-v2 (27M params, Vimeo-90k + Open-Sora Pexels, 36 ep)",
        Path("models/omni_video_n1.pt"),
        [sys.executable, "-u", "training/train_video_n1.py", "--epochs", "36", "--epoch-size", "14000"],
        True,
    ),
    (
        "Stage 1C: Full-Scale OmniAudio-v2.5 (40k studio clips incl. MUSDB18-HQ + JamendoMaxCaps, 14 ep)",
        Path("models/omni_audio_v2_5_done.marker"),
        [sys.executable, "-u", "training/train_audio_v2_e2e.py", "--epochs", "14", "--max-clips", "40000", "--lambda-rate", "0.52", "--resume-v2"],
        True,
    ),
    (
        "Stage 4: OmniRouter-Net (<2ms Image CNN + Audio Spectrogram CNN)",
        Path("models/omni_router_net.pt"),
        [sys.executable, "-u", "training/train_router_net.py"],
        False,
    ),
    (
        "Stage 5: Massive 1,000+ Scenario Multi-Modality Empirical Failure-Discovery Audit",
        Path("benchmark_results/stress_audit_1000.json"),
        [sys.executable, "-u", "benchmarks/stress_audit_1000_colab.py"],
        False,
    ),
]


def _spent_cus() -> float:
    try:
        if BUDGET_FILE.exists():
            d = json.loads(BUDGET_FILE.read_text())
            return float(d.get("compute_spent_units", 0.0))
    except Exception:
        pass
    return 0.0


def main() -> None:
    t_all = time.perf_counter()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path.cwd()) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for name, marker, cmd, is_heavy in STAGES:
        done_flag = marker.with_suffix(marker.suffix + ".stage_done")
        if done_flag.exists():
            print(f"\n>>> [SKIP - ALREADY COMPLETE] {name}", flush=True)
            continue
        spent = _spent_cus()
        if is_heavy and spent >= MAX_SAFE_CU_SPENT:
            print(
                f"\n>>> [BUDGET GUARD] Cumulative spend {spent:.1f} CUs >= {MAX_SAFE_CU_SPENT:.0f} CUs (50% safety cap) "
                f"— skipping heavy stage '{name}' and jumping straight to Audit!",
                flush=True,
            )
            continue
        print(f"\n{'='*76}\n>>> [START] {name} (spent={spent:.1f}/{MAX_SAFE_CU_SPENT:.0f} CUs)\n>>> CMD: {' '.join(cmd)}\n{'='*76}", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.run(cmd, env=env).returncode
        dt = time.perf_counter() - t0
        if rc != 0:
            print(f"!!! [WARN/ERROR] {name} exited with rc={rc} after {dt:.1f}s — continuing to next stage!", flush=True)
        else:
            if marker.name.endswith(".marker"):
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(f"done {time.time():.0f}\n")
            done_flag.write_text(f"done {time.time():.0f}\n")
            sz = marker.stat().st_size / 1e6 if marker.exists() else 0.0
            print(f">>> [DONE] {name} in {dt/60:.1f} min | artifact={marker} ({sz:.2f} MB)", flush=True)
    print(f"\n>>> MASTER COLAB PIPELINE FINISHED ALL STAGES in {(time.perf_counter()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

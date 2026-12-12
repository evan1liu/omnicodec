"""Master Colab Pipeline — Option B Dual-System VLM + Human-Judge Training (75% Monthly CU Budget!).

Trains ALL 3 modalities cleanly under Evan's Bitter-Lesson Option B architecture:
  1. Stage 2C: OmniImage-V3 Dual-System (System 2 SigLIP-2 NaFlex encoder + System 1 Spatially-Adaptive
     MS-ILLM + Sparse 8x Residual, ZERO VLM on decode) trained with ColorVideoVDP (std + 2.5x zoom),
     DeepGazeIIE human eye-tracking, TOPIQ-FR-PIPAL (1.13M human ratings), SigLIP-2 semantic patch loss,
     and Top-5% worst-32px-patch minimax on 65k+ universal real images (photos + UI + docs + CJK/JA/KO)!
  2. Stage 3: Pretrained MIT Microsoft DCVC-UF (HT-S, 81M, CVPR 2026) 8-frame chunk neural video
     paired with OmniImage-V3 keyframes & OmniAudio-V3 audio, fine-tuned with 30 fps ColorVideoVDP
     spatiotemporal JOD/flicker + SigLIP-2 + worst-patch minimax on everyday developed-country video.
  3. Stage 1C: OmniAudio-V3 Option B (44.1 kHz studio DAC + Prior trained on 40k clips with CDPAM human
     audio JND + WavLM-Base+ + Bark psychoacoustic STFT + Top-10% transient minimax).
  4. Stage 5: Massive 2,500+ File Rigorous Multi-Modality Audit.

Hard Safety Cap: reads `.cu_budget.json` (updated live by host sync daemon from `colab usage`)
and stops heavy training cleanly at 1,810 CUs (strictly under the 75% / 1,869 CU ceiling) before Audit!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

BUDGET_FILE = Path(".cu_budget.json")
MAX_SAFE_CU_SPENT = 1810.0  # Strictly under 75% (1,869 CU) monthly ceiling!

def _detect_vram_gb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / (1024**3)
    except Exception:
        pass
    return 40.0


def _build_stages() -> list[tuple[str, Path, list[str], bool]]:
    vram_gb = _detect_vram_gb()
    # H100-80GB / G4-96GB high-scale config: 512x512 crisp crops + effective batch 16!
    img_crop = "512" if vram_gb >= 72.0 else "384"
    img_bs = "8"
    img_ga = "2" if vram_gb >= 72.0 else "1"
    img_ep = "24" if vram_gb >= 72.0 else "20"
    aud_bs = "8" if vram_gb >= 72.0 else "4"
    aud_ga = "1" if vram_gb >= 72.0 else "2"
    return [
        (
            f"Stage 2C: OmniImage-V3 Option B Open-World (SigLIP-2 + Sparse 8x + ColorVideoVDP/DeepGaze/PIPAL, crop={img_crop}, {img_ep} ep)",
            Path("models/omni_image_v3_dual.pt"),
            [
                sys.executable,
                "-u",
                "training/train_image_v3_dual.py",
                "--epochs",
                img_ep,
                "--batch-size",
                img_bs,
                "--grad-accum",
                img_ga,
                "--crop-size",
                img_crop,
                "--lambda-rate",
                "2.80",
                "--max-steps-per-epoch",
                "4500",
            ],
            True,
        ),
        (
            "Stage 1C: OmniAudio-V3 Option B (40k studio clips + CDPAM Human JND + WavLM + Bark STFT, 18 ep)",
            Path("models/omni_audio_v3_done.marker"),
            [
                sys.executable,
                "-u",
                "training/train_audio_v2_e2e.py",
                "--epochs",
                "18",
                "--max-clips",
                "40000",
                "--lambda-rate",
                "0.22",
                "--batch-size",
                aud_bs,
                "--grad-accum",
                aud_ga,
            ],
            True,
        ),
        (
            "Stage 3: Pretrained DCVC-UF (HT-S, 81M) Option-B Everyday Video Fine-Tune (ColorVideoVDP + SigLIP-2, 24 ep)",
            Path("models/omni_video_dcvc_uf.pt"),
            [sys.executable, "-u", "training/train_video_dcvc_uf.py", "--epochs", "24", "--steps-per-epoch", "1800", "--batch-size", "4"],
            True,
        ),
        (
            "Stage 5: Massive 2,500+ File Rigorous Multi-Modality Zero-Shot Audit",
            Path("benchmark_results/stress_audit_1000.json"),
            [sys.executable, "-u", "benchmarks/stress_audit_1000_colab.py"],
            False,
        ),
    ]


STAGES: list[tuple[str, Path, list[str], bool]] = _build_stages()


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
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    for name, marker, cmd, is_heavy in STAGES:
        done_flag = marker.with_suffix(marker.suffix + ".stage_done")
        if done_flag.exists():
            print(f"\n>>> [SKIP - ALREADY COMPLETE] {name}", flush=True)
            continue
        spent = _spent_cus()
        if is_heavy and spent >= MAX_SAFE_CU_SPENT:
            print(
                f"\n>>> [BUDGET GUARD] Cumulative spend {spent:.1f} CUs >= {MAX_SAFE_CU_SPENT:.0f} CUs (75% safety cap) "
                f"— skipping heavy stage '{name}' and jumping straight to Audit!",
                flush=True,
            )
            continue
        print(
            f"\n{'='*76}\n>>> [START] {name} (spent={spent:.1f}/{MAX_SAFE_CU_SPENT:.0f} CUs)\n>>> CMD: {' '.join(cmd)}\n{'='*76}",
            flush=True,
        )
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

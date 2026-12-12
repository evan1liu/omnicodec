"""Parallel 2nd-GPU Runner (H100 / G4 Blackwell): Option-B Audio V3 -> Option-B Video N2.

Runs on `omni-train-2` whenever a 2nd H100/G4 slot opens up so Audio V3 and Video N2 train
in parallel alongside Image V3 on `omni-train`, cutting total wall-clock time in half while
strictly obeying the shared 75% (1,810 CU hard-stop / 1,869 CU cap) monthly compute budget.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

BUDGET_FILE = Path(".cu_budget.json")
MAX_SAFE_CU_SPENT = 1810.0


def _spent_cus() -> float:
    try:
        if BUDGET_FILE.exists():
            return float(json.loads(BUDGET_FILE.read_text()).get("compute_spent_units", 0.0))
    except Exception:
        pass
    return 0.0


def main() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path.cwd()) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    stages = [
        (
            "Stage 1C: OmniAudio-V3 Option B (40k studio clips + CDPAM Human JND + WavLM + Bark STFT, 18 ep)",
            Path("models/omni_audio_v3_done.marker"),
            [
                sys.executable, "-u", "training/train_audio_v2_e2e.py",
                "--epochs", "18", "--max-clips", "40000", "--lambda-rate", "0.22",
                "--batch-size", "8", "--grad-accum", "1",
            ],
        ),
        (
            "Stage 3: Pretrained DCVC-UF (HT-S, 81M) Option-B Everyday Video Fine-Tune (ColorVideoVDP + SigLIP-2, 24 ep)",
            Path("models/omni_video_dcvc_uf.pt"),
            [
                sys.executable, "-u", "training/train_video_dcvc_uf.py",
                "--epochs", "24", "--steps-per-epoch", "1800", "--batch-size", "4",
            ],
        ),
    ]

    t_all = time.perf_counter()
    for name, marker, cmd in stages:
        done_flag = marker.with_suffix(marker.suffix + ".stage_done")
        if done_flag.exists():
            print(f"\n>>> [SKIP - ALREADY COMPLETE] {name}", flush=True)
            continue
        spent = _spent_cus()
        if spent >= MAX_SAFE_CU_SPENT:
            print(f"\n>>> [BUDGET GUARD] Spent {spent:.1f} >= {MAX_SAFE_CU_SPENT:.0f} CUs — stopping cleanly!", flush=True)
            break
        print(f"\n{'='*76}\n>>> [START] {name} (spent={spent:.1f}/{MAX_SAFE_CU_SPENT:.0f} CUs)\n>>> CMD: {' '.join(cmd)}\n{'='*76}", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.run(cmd, env=env).returncode
        dt = time.perf_counter() - t0
        if rc != 0:
            print(f"!!! [WARN/ERROR] {name} exited rc={rc} after {dt:.1f}s — continuing!", flush=True)
        else:
            if marker.name.endswith(".marker"):
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(f"done {time.time():.0f}\n")
            done_flag.write_text(f"done {time.time():.0f}\n")
            print(f">>> [DONE] {name} in {dt/60:.1f} min!", flush=True)

    print(f"\n>>> PARALLEL AUDIO+VIDEO PIPELINE FINISHED in {(time.perf_counter()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

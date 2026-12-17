"""Compute-Unit safety floor helper for long Blackwell training runs.

Reads an optional watchdog stop-flag file written by the local orchestrator
(which polls `colab --auth adc usage`) AND checks wall-clock budget caps so no
training job ever runs past the safety floor or loses a checkpoint mid-save.
"""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path

import numpy as np

STOP_FLAG_PATH = Path("/workspace/CU_STOP_FLAG")


def _seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _bd_rate(r1: list[float], q1: list[float], r2: list[float], q2: list[float]) -> float | None:
    """Exact cubic BD-Rate (% bitrate change of curve 2 vs curve 1 at equal quality; negative = smaller!)."""
    p1, p2 = sorted(zip(q1, r1)), sorted(zip(q2, r2))
    qa, ra = np.array([x[0] for x in p1], float), np.log(np.maximum(1e-6, [x[1] for x in p1]))
    qb, rb = np.array([x[0] for x in p2], float), np.log(np.maximum(1e-6, [x[1] for x in p2]))
    lo, hi = max(float(qa.min()), float(qb.min())), min(float(qa.max()), float(qb.max()))
    if hi <= lo + 1e-6 or len(qa) < 4 or len(qb) < 4:
        return None
    deg = min(3, len(qa) - 1, len(qb) - 1)
    i1, i2 = np.polyint(np.polyfit(qa, ra, deg)), np.polyint(np.polyfit(qb, rb, deg))
    diff = ((np.polyval(i2, hi) - np.polyval(i2, lo)) - (np.polyval(i1, hi) - np.polyval(i1, lo))) / (hi - lo)
    return float((math.exp(diff) - 1.0) * 100.0)


def _sync_hf_checkpoint(path: Path, repo_id: str = "evan1liu/omnicodec-weights") -> None:
    """Non-fatal HF Hub backup so a Colab VM disconnect NEVER loses trained weights."""
    try:
        tok = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
        if not tok or not path.exists():
            return
        from huggingface_hub import HfApi

        HfApi(token=tok).upload_file(
            path_or_fileobj=str(path), path_in_repo=path.name, repo_id=repo_id, repo_type="model",
            commit_message=f"Auto-backup {path.name}",
        )
        print(f"    >>> Backed up {path.name} ({path.stat().st_size/1e6:.1f} MB) -> HF {repo_id}", flush=True)
    except Exception as exc:
        print(f"    >>> HF backup skipped ({exc})", flush=True)


class BudgetGuard:
    """Enforces wall-clock budget caps and external CU safety-floor stops."""

    def __init__(self, max_hours: float, cu_rate_per_hr: float = 12.35, name: str = "train") -> None:
        self.t0 = time.monotonic()
        self.max_seconds = float(max_hours) * 3600.0
        self.cu_rate = float(cu_rate_per_hr)
        self.name = name

    def elapsed_hours(self) -> float:
        return (time.monotonic() - self.t0) / 3600.0

    def est_cu_used(self) -> float:
        return self.elapsed_hours() * self.cu_rate

    def should_stop(self) -> tuple[bool, str]:
        if STOP_FLAG_PATH.exists():
            reason = STOP_FLAG_PATH.read_text(errors="replace").strip() or "CU_STOP_FLAG present"
            return True, f"CU safety floor triggered ({reason})"
        env_flag = os.environ.get("OMNI_CU_STOP", "")
        if env_flag == "1":
            return True, "OMNI_CU_STOP=1"
        if (time.monotonic() - self.t0) >= self.max_seconds:
            return True, f"{self.name} reached phase budget cap ({self.max_seconds / 3600.0:.2f}h, ~{self.est_cu_used():.1f} CUs)"
        return False, ""
